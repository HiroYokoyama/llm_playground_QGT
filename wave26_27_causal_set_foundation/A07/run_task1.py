import subprocess
import json
import math
import os
import csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.stats import gaussian_kde, skew, kurtosis

PT_BIN = "./pt_2d"
OUT_DIR = "results_task1"
os.makedirs(OUT_DIR, exist_ok=True)

def parse_pt_output(stdout_text):
    rows = []
    lines = stdout_text.strip().splitlines()
    header = None
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        if header is None:
            header = line.split(",")
        else:
            vals = line.split(",")
            row = {}
            for k, v in zip(header, vals):
                if k == "n_samp":
                    row[k] = int(v)
                else:
                    row[k] = float(v)
            rows.append(row)
    return rows

def run_pt(N, eps, lam2, bmin, bmax, n_rep, n_burn, n_meas, seed, hist_file="-", sign_mode=1):
    cmd = [
        PT_BIN, str(N), f"{eps:.6f}", f"{lam2:.6f}",
        f"{bmin:.6f}", f"{bmax:.6f}",
        str(n_rep), str(n_burn), str(n_meas), str(seed),
        hist_file, str(sign_mode)
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return parse_pt_output(res.stdout)

def analyze_histogram(hist_file, target_beta):
    if not os.path.exists(hist_file):
        return {"bc": float("nan"), "n_peaks": 0, "valley_ratio": float("nan"), "peak_sep": float("nan")}
    best_line = None
    best_diff = 1e30
    with open(hist_file, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 20:
                continue
            b = float(parts[0])
            if abs(b - target_beta) < best_diff:
                best_diff = abs(b - target_beta)
                best_line = parts
    if best_line is None:
        return {"bc": float("nan"), "n_peaks": 0, "valley_ratio": float("nan"), "peak_sep": float("nan")}
    samples = np.array([float(x) for x in best_line[1:]], dtype=float)
    std = np.std(samples)
    if std < 1e-12:
        return {"bc": 0.0, "n_peaks": 1, "valley_ratio": 1.0, "peak_sep": 0.0, "skew": 0.0, "kurt_raw": 3.0}
    sk = float(skew(samples))
    ku_raw = float(kurtosis(samples, fisher=False))
    bc = (sk * sk + 1.0) / ku_raw  # Sarle's bimodality coefficient (> 0.555 suggests bimodal)

    # KDE peak analysis
    xs = np.linspace(samples.min(), samples.max(), 256)
    kde = gaussian_kde(samples, bw_method="scott")
    ys = kde(xs)
    peaks = []
    for i in range(1, len(ys) - 1):
        if ys[i] > ys[i - 1] and ys[i] > ys[i + 1]:
            peaks.append((ys[i], xs[i], i))
    peaks.sort(reverse=True)
    n_peaks = len(peaks)
    if n_peaks >= 2:
        p1, p2 = peaks[0], peaks[1]
        i1, i2 = min(p1[2], p2[2]), max(p1[2], p2[2])
        valley = float(np.min(ys[i1:i2+1]))
        valley_ratio = valley / min(p1[0], p2[0])
        peak_sep = abs(p1[1] - p2[1])
    else:
        valley_ratio = 1.0
        peak_sep = 0.0
    return {
        "beta_hist": float(best_line[0]),
        "n_samples": int(len(samples)),
        "skew": sk,
        "kurt_raw": ku_raw,
        "bc": float(bc),
        "n_peaks": int(n_peaks),
        "valley_ratio": float(valley_ratio),
        "peak_sep": float(peak_sep),
        "S_p5": float(np.percentile(samples, 5)),
        "S_p50": float(np.percentile(samples, 50)),
        "S_p95": float(np.percentile(samples, 95)),
    }

def guess_beta_range(N, eps):
    # Empirically at eps=0.10: beta_c(24)~9.3, beta_c(64)~2.8
    # And S_BD ~ 4*eps*(N - 2*eps*...) so beta_c ~ 1/eps roughly (actually steeper at larger eps)
    b0 = 9.3 * (N / 24.0) ** (-1.20) * (0.10 / eps) ** 0.85
    return max(0.05, b0 * 0.25), max(1.0, b0 * 2.2)

def process_point(job):
    tag, N, eps, seed = job
    # Step 1: coarse bracket scan
    bmin_c, bmax_c = guess_beta_range(N, eps)
    coarse = run_pt(N, eps, 0.0, bmin_c, bmax_c, 16, 1000, 2000, seed, "-", 1)
    # Find chi_S max in coarse
    best_c = max(coarse, key=lambda r: r["chi_S"])
    bc = best_c["beta"]
    # Expand if peak is at boundary
    if bc >= bmax_c * 0.92:
        bmin_c, bmax_c = bmax_c * 0.5, bmax_c * 2.8
        coarse = run_pt(N, eps, 0.0, bmin_c, bmax_c, 16, 1000, 2000, seed + 1, "-", 1)
        best_c = max(coarse, key=lambda r: r["chi_S"])
        bc = best_c["beta"]
    elif bc <= bmin_c * 1.08:
        bmin_c, bmax_c = max(0.01, bmin_c * 0.2), bmin_c * 2.0
        coarse = run_pt(N, eps, 0.0, bmin_c, bmax_c, 16, 1000, 2000, seed + 2, "-", 1)
        best_c = max(coarse, key=lambda r: r["chi_S"])
        bc = best_c["beta"]

    # Step 2: fine PT-MCMC zoom around bc
    # Use wider window for small N, tighter for large N
    hw = max(0.35, 0.45 * bc)
    bmin_f = max(0.05, bc - hw)
    bmax_f = bc + hw
    n_rep = 24 if N >= 48 else 20
    n_burn = 2500 if N <= 48 else 3000
    n_meas = 6000 if N <= 48 else 6000

    hist_file = os.path.join(OUT_DIR, f"hist_{tag}_N{N}_e{eps:.4f}.csv")
    fine = run_pt(N, eps, 0.0, bmin_f, bmax_f, n_rep, n_burn, n_meas, seed + 1000, hist_file, 1)

    best_chi = max(fine, key=lambda r: r["chi_S"])
    best_var = max(fine, key=lambda r: r["var_S"])
    min_u4 = min(fine, key=lambda r: r["U4_cent"])
    min_bs = min(fine, key=lambda r: r["B_S_unc"])
    min_swap = min(r["swap_rate"] for r in fine[:-1])
    hist_info = analyze_histogram(hist_file, best_chi["beta"])

    summary = {
        "tag": tag,
        "N": N,
        "eps": eps,
        "beta_c": best_chi["beta"],
        "chi_S_max": best_chi["chi_S"],
        "chi_S_max_over_N": best_chi["chi_S"] / N,
        "var_S_max": best_var["var_S"],
        "var_S_max_over_N2": best_var["var_S"] / (N * N),
        "U4_cent_min": min_u4["U4_cent"],
        "beta_U4_min": min_u4["beta"],
        "B_S_unc_min": min_bs["B_S_unc"],
        "beta_BS_min": min_bs["beta"],
        "d_MM_at_bc": best_chi["d_MM"],
        "d_MM_low": fine[0]["d_MM"],
        "d_MM_high": fine[-1]["d_MM"],
        "f_KR_at_bc": best_chi["f_KR"],
        "f_KR_high": fine[-1]["f_KR"],
        "height_at_bc": best_chi["height_mean"],
        "height_high": fine[-1]["height_mean"],
        "f_is3_high": fine[-1]["f_is3"],
        "S_mean_low": fine[0]["S_mean"],
        "S_mean_high": fine[-1]["S_mean"],
        "min_swap_rate": min_swap,
        "hist": hist_info,
        "curve": fine,
    }
    return summary

def fit_power_law(Ns, Ys):
    x = np.log(np.array(Ns, dtype=float))
    y = np.log(np.array(Ys, dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-30)
    return float(slope), float(np.exp(intercept)), float(r2)

def main():
    jobs = []
    seed = 10000
    Ns = [24, 36, 48, 64]

    # Fixed epsilon grid
    for eps in [0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:
        for N in Ns:
            jobs.append((f"fixed_e{eps:.2f}", N, eps, seed))
            seed += 10

    # Scaling epsilon(N) = eps0 * (N/24)^(-alpha)
    for alpha, eps0 in [(0.25, 0.20), (0.50, 0.20), (0.50, 0.30)]:
        for N in Ns:
            eps = eps0 * ((N / 24.0) ** (-alpha))
            jobs.append((f"scale_a{alpha:.2f}_e0{eps0:.2f}", N, eps, seed))
            seed += 10

    print(f"Running {len(jobs)} PT-MCMC points across 2 workers...")
    results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(process_point, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            h = res["hist"]
            print(f"[{res['tag']}] N={res['N']:2d} eps={res['eps']:.4f} | "
                  f"bc={res['beta_c']:.3f} chi_max={res['chi_S_max']:.1f} "
                  f"U4min={res['U4_cent_min']:.3f} BSmin={res['B_S_unc_min']:.3f} "
                  f"BC={h['bc']:.3f} peaks={h['n_peaks']} val={h['valley_ratio']:.2f} "
                  f"dMM={res['d_MM_low']:.2f}->{res['d_MM_high']:.2f} fKR={res['f_KR_high']:.3f} "
                  f"swp={res['min_swap_rate']:.2f}", flush=True)

    # Sort and compute power-law fits per tag
    by_tag = {}
    for r in results:
        by_tag.setdefault(r["tag"], []).append(r)
    fits = {}
    for tag, rows in sorted(by_tag.items()):
        rows.sort(key=lambda x: x["N"])
        Ns_t = [x["N"] for x in rows]
        bc_fit = fit_power_law(Ns_t, [x["beta_c"] for x in rows])
        chi_fit = fit_power_law(Ns_t, [x["chi_S_max"] for x in rows])
        var_fit = fit_power_law(Ns_t, [x["var_S_max"] for x in rows])
        fits[tag] = {
            "beta_c_exp": bc_fit[0], "beta_c_r2": bc_fit[2],
            "chi_S_max_exp": chi_fit[0], "chi_S_max_r2": chi_fit[2],
            "var_S_max_exp": var_fit[0], "var_S_max_r2": var_fit[2],
            "U4_cent_mins": [x["U4_cent_min"] for x in rows],
            "B_S_unc_mins": [x["B_S_unc_min"] for x in rows],
            "BCs": [x["hist"]["bc"] for x in rows],
            "n_peaks": [x["hist"]["n_peaks"] for x in rows],
            "valley_ratios": [x["hist"]["valley_ratio"] for x in rows],
        }

    # Save summary CSV
    csv_path = os.path.join(OUT_DIR, "task1_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "N", "eps", "beta_c", "chi_S_max", "chi_S_max_over_N",
                    "var_S_max", "U4_cent_min", "B_S_unc_min", "BC", "n_peaks",
                    "valley_ratio", "peak_sep", "d_MM_low", "d_MM_at_bc", "d_MM_high",
                    "f_KR_at_bc", "f_KR_high", "height_high", "f_is3_high", "min_swap_rate"])
        for tag in sorted(by_tag.keys()):
            for r in by_tag[tag]:
                h = r["hist"]
                w.writerow([tag, r["N"], f"{r['eps']:.5f}", f"{r['beta_c']:.4f}",
                            f"{r['chi_S_max']:.3f}", f"{r['chi_S_max_over_N']:.3f}",
                            f"{r['var_S_max']:.3f}", f"{r['U4_cent_min']:.4f}",
                            f"{r['B_S_unc_min']:.4f}", f"{h['bc']:.4f}", h["n_peaks"],
                            f"{h['valley_ratio']:.4f}", f"{h['peak_sep']:.4f}",
                            f"{r['d_MM_low']:.3f}", f"{r['d_MM_at_bc']:.3f}", f"{r['d_MM_high']:.3f}",
                            f"{r['f_KR_at_bc']:.4f}", f"{r['f_KR_high']:.4f}",
                            f"{r['height_high']:.3f}", f"{r['f_is3_high']:.4f}", f"{r['min_swap_rate']:.3f}"])

    # Save JSON without full curves for compactness, plus separate curves JSON
    compact = []
    for r in sorted(results, key=lambda x: (x["tag"], x["N"])):
        c = {k: v for k, v in r.items() if k != "curve"}
        compact.append(c)
    with open(os.path.join(OUT_DIR, "task1_summary.json"), "w") as f:
        json.dump({"fits": fits, "points": compact}, f, indent=2)

    print("\n=== TASK 1 POWER-LAW FITS SUMMARY ===")
    for tag, ft in sorted(fits.items()):
        print(f"{tag:22s} | beta_c~N^({ft['beta_c_exp']:+.3f}) (R2={ft['beta_c_r2']:.3f}) | "
              f"chi_max~N^({ft['chi_S_max_exp']:+.3f}) (R2={ft['chi_S_max_r2']:.3f}) | "
              f"var_max~N^({ft['var_S_max_exp']:+.3f}) | "
              f"BS_min={ft['B_S_unc_mins']} | BC={ft['BCs']} | peaks={ft['n_peaks']}")

if __name__ == "__main__":
    main()
