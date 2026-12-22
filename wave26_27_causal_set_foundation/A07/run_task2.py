import os
import json
import csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from run_task1 import run_pt, analyze_histogram, fit_power_law

OUT_DIR = "results_task2"
os.makedirs(OUT_DIR, exist_ok=True)

def process_lam2(job):
    N, eps, lam2, seed = job
    # Coarse scan first
    b0 = 9.35 * ((N / 24.0) ** (-1.20))
    bmin_c = max(0.05, b0 * 0.20)
    bmax_c = b0 * (2.5 + 0.8 * lam2)
    coarse = run_pt(N, eps, lam2, bmin_c, bmax_c, 16, 1000, 2000, seed, "-", 1)
    best_c = max(coarse, key=lambda r: r["chi_S"])
    bc = best_c["beta"]

    # If peak is near upper bound, expand once
    if bc >= bmax_c * 0.90:
        bmin_c = bc * 0.4
        bmax_c = bmax_c * 2.2
        coarse = run_pt(N, eps, lam2, bmin_c, bmax_c, 16, 1000, 2000, seed + 1, "-", 1)
        best_c = max(coarse, key=lambda r: r["chi_S"])
        bc = best_c["beta"]

    # Fine zoom
    hw = max(0.5, 0.55 * bc)
    bmin_f = max(0.05, bc - hw)
    bmax_f = bc + hw
    n_rep = 24 if N >= 48 else 20
    n_burn = 2500
    n_meas = 6000
    hist_file = os.path.join(OUT_DIR, f"hist_N{N}_l2_{lam2:.2f}.csv")
    fine = run_pt(N, eps, lam2, bmin_f, bmax_f, n_rep, n_burn, n_meas, seed + 100, hist_file, 1)

    best_chi = max(fine, key=lambda r: r["chi_S"])
    best_var = max(fine, key=lambda r: r["var_S"])
    min_u4 = min(fine, key=lambda r: r["U4_cent"])
    min_bs = min(fine, key=lambda r: r["B_S_unc"])
    min_swap = min(r["swap_rate"] for r in fine[:-1])
    hist_info = analyze_histogram(hist_file, best_chi["beta"])

    return {
        "N": N,
        "eps": eps,
        "lambda2": lam2,
        "beta_c": best_chi["beta"],
        "chi_S_max": best_chi["chi_S"],
        "chi_S_max_over_N": best_chi["chi_S"] / N,
        "var_S_max": best_var["var_S"],
        "U4_cent_min": min_u4["U4_cent"],
        "B_S_unc_min": min_bs["B_S_unc"],
        "S_mean_low": fine[0]["S_mean"],
        "S_mean_at_bc": best_chi["S_mean"],
        "S_mean_high": fine[-1]["S_mean"],
        "S_star_theory": -N / (2.0 * lam2) if lam2 > 0 else float("-inf"),
        "d_MM_low": fine[0]["d_MM"],
        "d_MM_at_bc": best_chi["d_MM"],
        "d_MM_high": fine[-1]["d_MM"],
        "f_KR_at_bc": best_chi["f_KR"],
        "f_KR_high": fine[-1]["f_KR"],
        "height_at_bc": best_chi["height_mean"],
        "min_swap_rate": min_swap,
        "hist": hist_info,
    }

def main():
    eps = 0.10
    Ns = [24, 36, 48, 64]
    lam2_list = [0.0, 0.25, 0.50, 1.0, 2.0, 4.0, 8.0]
    jobs = []
    seed = 30000
    for lam2 in lam2_list:
        for N in Ns:
            jobs.append((N, eps, lam2, seed))
            seed += 10

    print(f"Running {len(jobs)} Task 2 curvature-squared stabilizer runs (eps={eps})...")
    results = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(process_lam2, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            h = r["hist"]
            print(f"[lam2={r['lambda2']:.2f}] N={r['N']:2d} | "
                  f"bc={r['beta_c']:.3f} chi_max={r['chi_S_max']:.1f} "
                  f"U4min={r['U4_cent_min']:.3f} BSmin={r['B_S_unc_min']:.3f} "
                  f"BC={h['bc']:.3f} pk={h['n_peaks']} val={h['valley_ratio']:.2f} "
                  f"dMM={r['d_MM_at_bc']:.2f}({r['d_MM_low']:.2f}->{r['d_MM_high']:.2f}) "
                  f"fKR={r['f_KR_at_bc']:.3f}->{r['f_KR_high']:.3f} "
                  f"swp={r['min_swap_rate']:.2f}", flush=True)

    by_lam = {}
    for r in results:
        by_lam.setdefault(r["lambda2"], []).append(r)
    fits = {}
    for lam2, rows in sorted(by_lam.items()):
        rows.sort(key=lambda x: x["N"])
        Ns_t = [x["N"] for x in rows]
        bc_fit = fit_power_law(Ns_t, [x["beta_c"] for x in rows])
        chi_fit = fit_power_law(Ns_t, [x["chi_S_max"] for x in rows])
        var_fit = fit_power_law(Ns_t, [x["var_S_max"] for x in rows])
        fits[f"{lam2:.2f}"] = {
            "lambda2": lam2,
            "beta_c_exp": bc_fit[0], "beta_c_r2": bc_fit[2],
            "chi_S_max_exp": chi_fit[0], "chi_S_max_r2": chi_fit[2],
            "var_S_max_exp": var_fit[0], "var_S_max_r2": var_fit[2],
            "U4_cent_mins": [round(x["U4_cent_min"], 4) for x in rows],
            "B_S_unc_mins": [round(x["B_S_unc_min"], 4) for x in rows],
            "BCs": [round(x["hist"]["bc"], 3) for x in rows],
            "n_peaks": [x["hist"]["n_peaks"] for x in rows],
            "d_MM_at_bc": [round(x["d_MM_at_bc"], 3) for x in rows],
        }

    with open(os.path.join(OUT_DIR, "task2_summary.json"), "w") as f:
        json.dump({"fits": fits, "points": sorted(results, key=lambda x: (x["lambda2"], x["N"]))}, f, indent=2)

    csv_path = os.path.join(OUT_DIR, "task2_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lambda2", "N", "beta_c", "chi_S_max", "chi_S_max_over_N",
                    "var_S_max", "U4_cent_min", "B_S_unc_min", "BC", "n_peaks",
                    "valley_ratio", "d_MM_low", "d_MM_at_bc", "d_MM_high",
                    "f_KR_at_bc", "f_KR_high", "S_mean_at_bc", "S_star_theory", "min_swap_rate"])
        for lam2 in sorted(by_lam.keys()):
            for r in by_lam[lam2]:
                h = r["hist"]
                w.writerow([f"{lam2:.2f}", r["N"], f"{r['beta_c']:.4f}",
                            f"{r['chi_S_max']:.3f}", f"{r['chi_S_max_over_N']:.3f}",
                            f"{r['var_S_max']:.3f}", f"{r['U4_cent_min']:.4f}",
                            f"{r['B_S_unc_min']:.4f}", f"{h['bc']:.4f}", h["n_peaks"],
                            f"{h['valley_ratio']:.4f}", f"{r['d_MM_low']:.3f}",
                            f"{r['d_MM_at_bc']:.3f}", f"{r['d_MM_high']:.3f}",
                            f"{r['f_KR_at_bc']:.4f}", f"{r['f_KR_high']:.4f}",
                            f"{r['S_mean_at_bc']:.3f}", f"{r['S_star_theory']:.3f}",
                            f"{r['min_swap_rate']:.3f}"])

    print("\n=== TASK 2 CURVATURE-SQUARED STABILIZER SUMMARY ===")
    for k, ft in sorted(fits.items(), key=lambda kv: float(kv[0])):
        print(f"lam2={k:4s} | bc~N^({ft['beta_c_exp']:+.3f}) R2={ft['beta_c_r2']:.3f} | "
              f"chi~N^({ft['chi_S_max_exp']:+.3f}) R2={ft['chi_S_max_r2']:.3f} | "
              f"var~N^({ft['var_S_max_exp']:+.3f}) | "
              f"BSmin={ft['B_S_unc_mins']} | U4min={ft['U4_cent_mins']} | "
              f"BC={ft['BCs']} | pk={ft['n_peaks']} | dMM_bc={ft['d_MM_at_bc']}")

if __name__ == "__main__":
    main()
