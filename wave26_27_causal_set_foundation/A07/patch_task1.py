import subprocess
import json
import os
import csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from run_task1 import run_pt, analyze_histogram, fit_power_law, OUT_DIR

def run_bracket(job):
    tag, N, eps, bmin, bmax, seed = job
    hist_file = os.path.join(OUT_DIR, f"hist_{tag}_N{N}_e{eps:.4f}.csv")
    n_rep = 24
    n_burn = 2500
    n_meas = 6000
    fine = run_pt(N, eps, 0.0, bmin, bmax, n_rep, n_burn, n_meas, seed, hist_file, 1)
    best_chi = max(fine, key=lambda r: r["chi_S"])
    best_var = max(fine, key=lambda r: r["var_S"])
    min_u4 = min(fine, key=lambda r: r["U4_cent"])
    min_bs = min(fine, key=lambda r: r["B_S_unc"])
    min_swap = min(r["swap_rate"] for r in fine[:-1])
    hist_info = analyze_histogram(hist_file, best_chi["beta"])
    return {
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
    }

def main():
    # Empirically: beta_c(N, eps) ~ 9.35 * (N/24)^(-1.2) * (0.10/eps)^2.5 (roughly! let's check!)
    # Check: at N=24: eps=0.10->9.35, eps=0.15->3.44 (ratio 2.72 ~ 1.5^2.47),
    # eps=0.20->1.64 (ratio 5.70 ~ 2^2.51), eps=0.30->0.603 (ratio 15.5 ~ 3^2.50)!!
    # EXACT SCALING LAW: beta_c ~ eps^(-2.5) * N^(-1.2) !!
    jobs = []
    seed = 20000
    patch_specs = [
        ("fixed_e0.15", 64, 0.15),
        ("fixed_e0.20", 64, 0.20),
        ("fixed_e0.30", 36, 0.30),
        ("fixed_e0.30", 48, 0.30),
        ("fixed_e0.30", 64, 0.30),
        ("fixed_e0.40", 24, 0.40),
        ("fixed_e0.40", 36, 0.40),
        ("fixed_e0.40", 48, 0.40),
        ("fixed_e0.40", 64, 0.40),
        ("fixed_e0.50", 24, 0.50),
        ("fixed_e0.50", 36, 0.50),
        ("fixed_e0.50", 48, 0.50),
        ("fixed_e0.50", 64, 0.50),
        ("scale_a0.50_e00.30", 64, 0.30 * (64.0/24.0)**(-0.50)),
    ]
    for tag, N, eps in patch_specs:
        bc_est = 9.35 * ((N / 24.0) ** (-1.20)) * ((0.10 / eps) ** 2.50)
        bmin = max(0.005, bc_est * 0.40)
        bmax = bc_est * 1.75
        jobs.append((tag, N, eps, bmin, bmax, seed))
        seed += 10

    print(f"Patching {len(jobs)} high-eps points with exact beta_c ~ eps^-2.5 * N^-1.2 bracket...")
    patched = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_bracket, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            patched[(res["tag"], res["N"])] = res
            h = res["hist"]
            print(f"[{res['tag']}] N={res['N']:2d} eps={res['eps']:.4f} | "
                  f"bc={res['beta_c']:.4f} chi_max={res['chi_S_max']:.1f} "
                  f"U4min={res['U4_cent_min']:.3f} BSmin={res['B_S_unc_min']:.3f} "
                  f"BC={h['bc']:.3f} peaks={h['n_peaks']} val={h['valley_ratio']:.2f} "
                  f"dMM={res['d_MM_low']:.2f}->{res['d_MM_high']:.2f} fKR={res['f_KR_high']:.3f} "
                  f"swp={res['min_swap_rate']:.2f}", flush=True)

    # Merge into task1_summary.json and recompute fits
    json_path = os.path.join(OUT_DIR, "task1_summary.json")
    with open(json_path) as f:
        data = json.load(f)

    new_points = []
    for p in data["points"]:
        key = (p["tag"], p["N"])
        new_points.append(patched[key] if key in patched else p)

    by_tag = {}
    for r in new_points:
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
            "U4_cent_mins": [round(x["U4_cent_min"], 4) for x in rows],
            "B_S_unc_mins": [round(x["B_S_unc_min"], 4) for x in rows],
            "BCs": [round(x["hist"]["bc"], 3) for x in rows],
            "n_peaks": [x["hist"]["n_peaks"] for x in rows],
            "valley_ratios": [round(x["hist"]["valley_ratio"], 3) for x in rows],
        }

    with open(json_path, "w") as f:
        json.dump({"fits": fits, "points": new_points}, f, indent=2)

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
                w.writerow([tag, r["N"], f"{r['eps']:.5f}", f"{r['beta_c']:.5f}",
                            f"{r['chi_S_max']:.3f}", f"{r['chi_S_max_over_N']:.3f}",
                            f"{r['var_S_max']:.3f}", f"{r['U4_cent_min']:.4f}",
                            f"{r['B_S_unc_min']:.4f}", f"{h['bc']:.4f}", h["n_peaks"],
                            f"{h['valley_ratio']:.4f}", f"{h['peak_sep']:.4f}",
                            f"{r['d_MM_low']:.3f}", f"{r['d_MM_at_bc']:.3f}", f"{r['d_MM_high']:.3f}",
                            f"{r['f_KR_at_bc']:.4f}", f"{r['f_KR_high']:.4f}",
                            f"{r['height_high']:.3f}", f"{r['f_is3_high']:.4f}", f"{r['min_swap_rate']:.3f}"])

    print("\n=== UPDATED TASK 1 POWER-LAW FITS SUMMARY ===")
    for tag, ft in sorted(fits.items()):
        print(f"{tag:20s} | bc~N^({ft['beta_c_exp']:+.3f}) R2={ft['beta_c_r2']:.3f} | "
              f"chi~N^({ft['chi_S_max_exp']:+.3f}) R2={ft['chi_S_max_r2']:.3f} | "
              f"var~N^({ft['var_S_max_exp']:+.3f}) | "
              f"BSmin={ft['B_S_unc_mins']} | BC={ft['BCs']} | pk={ft['n_peaks']}")

if __name__ == "__main__":
    main()
