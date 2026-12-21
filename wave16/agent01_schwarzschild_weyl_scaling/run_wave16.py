"""Wave 16 Agent 1: Zero-Shear Schwarzschild Discrete Weyl Detector & Kasner Finite-Size Scaling.

Runs:
  (A) N=3000, M=40 each: Minkowski + Schwarzschild (r0=1.0, tau=1.0, M/r0 in {0.05, 0.10, 0.15, 0.20})
  (B) Kasner (t_c=0.60, K=18.290, tau=1.0) vs Minkowski across N in {1500, 3000, 5000} (M>=30 each)
Saves per-realization data to wave16_results.csv and summary stats to wave16_summary.json.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import json
import time
from multiprocessing import Pool
import numpy as np
from scipy import stats

from weyl_wave16 import (
    sample_minkowski_diamond,
    sample_schwarzschild_diamond,
    sample_kasner_diamond,
    compute_observables,
    myrheim_meyer_r,
    invert_myrheim_meyer,
)


def _worker(task):
    spacetime, param, N, rep, seed = task
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    if spacetime == "minkowski":
        _, C = sample_minkowski_diamond(N, rng, tau=1.0)
        K_val = 0.0
    elif spacetime == "schwarzschild":
        r0 = 1.0
        M = param * r0
        _, C = sample_schwarzschild_diamond(N, rng, M_over_r0=param, r0=r0, tau=1.0)
        r_areal = r0 * (1.0 + M / (2.0 * r0)) ** 2
        K_val = 48.0 * M * M / (r_areal ** 6)
    elif spacetime == "kasner":
        _, C = sample_kasner_diamond(N, rng, tc=param, tau=1.0)
        K_val = 64.0 / (27.0 * (param ** 4))
    else:
        raise ValueError(spacetime)
    obs = compute_observables(C)
    elapsed = time.perf_counter() - t0
    row = {
        "spacetime": spacetime,
        "param": float(param),
        "N": int(N),
        "rep": int(rep),
        "seed": int(seed),
        "K": float(K_val),
        "sqrt_K": float(np.sqrt(K_val)),
        "elapsed_s": round(elapsed, 3),
    }
    row.update(obs)
    return row


def welch_t(x, y):
    nx, ny = len(x), len(y)
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    se = np.sqrt(vx / nx + vy / ny)
    if se <= 0:
        return 0.0, 1.0
    t = (mx - my) / se
    # Welch-Satterthwaite df
    df = ((vx / nx + vy / ny) ** 2) / (((vx / nx) ** 2) / (nx - 1) + ((vy / ny) ** 2) / (ny - 1))
    p = 2.0 * stats.t.sf(abs(t), df)
    return float(t), float(p)


def link_residualize(y_curv, l_curv, y_ref, l_ref):
    """Residualize observable y against n_links using linear fit on pooled reference+curved or reference only.

    Uses OLS slope fit on the pooled (ref + curved) samples? No, better: fit slope on reference (Minkowski)
    to avoid absorbing real curvature into the link nuisance regression! Also compute pooled-fit residual for check.
    """
    # Fit on reference ensemble only (strict nuisance control under H0)
    slope, intercept = np.polyfit(l_ref, y_ref, 1)
    res_curv = y_curv - (slope * l_curv + intercept)
    res_ref = y_ref - (slope * l_ref + intercept)
    return res_curv, res_ref, float(slope)


def compare_groups(curv_rows, ref_rows, metrics):
    out = {}
    l_c = np.array([r["n_links"] for r in curv_rows], dtype=np.float64)
    l_r = np.array([r["n_links"] for r in ref_rows], dtype=np.float64)
    for m in metrics:
        yc = np.array([r[m] for r in curv_rows], dtype=np.float64)
        yr = np.array([r[m] for r in ref_rows], dtype=np.float64)
        t_raw, p_raw = welch_t(yc, yr)
        mw_raw = float(stats.mannwhitneyu(yc, yr, alternative="two-sided").pvalue)
        # Residualize against n_links (fit on Minkowski reference)
        rc, rr, slope = link_residualize(yc, l_c, yr, l_r)
        t_res, p_res = welch_t(rc, rr)
        mw_res = float(stats.mannwhitneyu(rc, rr, alternative="two-sided").pvalue)
        # Also Cohen's d
        pooled_sd = np.sqrt(0.5 * (np.var(yc, ddof=1) + np.var(yr, ddof=1)))
        d_raw = float((np.mean(yc) - np.mean(yr)) / pooled_sd) if pooled_sd > 0 else 0.0
        pooled_sd_r = np.sqrt(0.5 * (np.var(rc, ddof=1) + np.var(rr, ddof=1)))
        d_res = float((np.mean(rc) - np.mean(rr)) / pooled_sd_r) if pooled_sd_r > 0 else 0.0
        out[m] = {
            "mean_curv": float(np.mean(yc)),
            "std_curv": float(np.std(yc, ddof=1)),
            "mean_ref": float(np.mean(yr)),
            "std_ref": float(np.std(yr, ddof=1)),
            "delta_raw": float(np.mean(yc) - np.mean(yr)),
            "t_raw": t_raw,
            "p_raw": p_raw,
            "mw_p_raw": mw_raw,
            "cohen_d_raw": d_raw,
            "t_link_res": t_res,
            "p_link_res": p_res,
            "mw_p_link_res": mw_res,
            "cohen_d_res": d_res,
            "link_slope_ref": slope,
        }
    return out


def main():
    t_start = time.perf_counter()
    print(f"Sanity check Myrheim-Meyer: r(4.0)={myrheim_meyer_r(4.0):.6f}, invert(0.10)={invert_myrheim_meyer(0.10):.6f}")

    tasks = []
    base_seed = 160000
    idx = 0

    # (A) N=3000: Minkowski (M=40) + Schwarzschild M/r0 in {0.05, 0.10, 0.15, 0.20} (M=40 each)
    for rep in range(40):
        tasks.append(("minkowski", 0.0, 3000, rep, base_seed + idx)); idx += 1
    for mr in [0.05, 0.10, 0.15, 0.20]:
        for rep in range(40):
            tasks.append(("schwarzschild", mr, 3000, rep, base_seed + idx)); idx += 1

    # (B) Kasner finite-size scaling: tc=0.60, N in {1500, 3000, 5000}, M=30 each
    # Minkowski N=1500 (M=30), N=5000 (M=30); N=3000 reuses the M=40 from (A)!
    for rep in range(30):
        tasks.append(("minkowski", 0.0, 1500, rep, base_seed + idx)); idx += 1
    for rep in range(30):
        tasks.append(("kasner", 0.60, 1500, rep, base_seed + idx)); idx += 1
    for rep in range(30):
        tasks.append(("kasner", 0.60, 3000, rep, base_seed + idx)); idx += 1
    for rep in range(30):
        tasks.append(("minkowski", 0.0, 5000, rep, base_seed + idx)); idx += 1
    for rep in range(30):
        tasks.append(("kasner", 0.60, 5000, rep, base_seed + idx)); idx += 1

    print(f"Total realizations scheduled: {len(tasks)} on 2 CPU workers.")
    rows = []
    done = 0
    with Pool(processes=2) as pool:
        for res in pool.imap_unordered(_worker, tasks, chunksize=1):
            rows.append(res)
            done += 1
            if done % 25 == 0 or done == len(tasks):
                elapsed = time.perf_counter() - t_start
                print(f"  Progress: {done}/{len(tasks)} done ({elapsed:.1f}s elapsed)")

    # Sort deterministically and save CSV
    rows.sort(key=lambda r: (r["spacetime"], r["N"], r["param"], r["rep"]))
    fieldnames = list(rows[0].keys())
    with open("wave16_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved wave16_results.csv ({len(rows)} rows).")

    # Group helper
    def grp(st, N, param=None):
        return [r for r in rows if r["spacetime"] == st and r["N"] == N and (param is None or abs(r["param"] - param) < 1e-9)]

    metrics = [
        "spec_past_l1_l3",
        "spec_past_top3_cv",
        "spec_past_l1_mean23",
        "spec_fut_l1_l3",
        "spec_sym_l1_l3",
        "spec_pf_diff_l1_l3",
        "n_links",
        "r_global",
        "d_mm_global",
        "a_mid_size",
    ]

    summary = {"schwarzschild_N3000": {}, "kasner_scaling": {}, "runtime_s": time.perf_counter() - t_start}

    mink_3000 = grp("minkowski", 3000)
    print("\n=== SCHWARZSCHILD (N=3000, r0=1.0, tau=1.0, M=40 each vs Minkowski M=40) ===")
    for mr in [0.05, 0.10, 0.15, 0.20]:
        sc = grp("schwarzschild", 3000, mr)
        K_val = sc[0]["K"]
        comp = compare_groups(sc, mink_3000, metrics)
        summary["schwarzschild_N3000"][f"{mr:.2f}"] = {"K": K_val, "sqrt_K": float(np.sqrt(K_val)), "comparisons": comp}
        print(f"\nM/r0={mr:.2f} (K={K_val:.4f}, sqrt(K)={np.sqrt(K_val):.4f}):")
        for m in metrics:
            c = comp[m]
            print(f"  {m:20s} | mean={c['mean_curv']:.4f} (ref {c['mean_ref']:.4f}) | t_raw={c['t_raw']:+.2f} (MW p={c['mw_p_raw']:.2e}) | t_res={c['t_link_res']:+.2f} (MW p={c['mw_p_link_res']:.2e})")

    # Linear scaling vs sqrt(K) across Minkowski + Schwarzschild strengths
    print("\n=== SCHWARZSCHILD SCALING vs sqrt(K) (N=3000) ===")
    summary["schwarzschild_sqrtK_fits"] = {}
    all_sw = mink_3000 + [r for mr in [0.05, 0.10, 0.15, 0.20] for r in grp("schwarzschild", 3000, mr)]
    x_sqrtK_all = np.array([r["sqrt_K"] for r in all_sw], dtype=np.float64)
    # Also group means fit
    mean_x = np.array([0.0] + [summary["schwarzschild_N3000"][f"{mr:.2f}"]["sqrt_K"] for mr in [0.05, 0.10, 0.15, 0.20]])
    for m in ["spec_past_l1_l3", "spec_past_top3_cv", "spec_past_l1_mean23", "spec_sym_l1_l3", "spec_pf_diff_l1_l3", "n_links", "r_global", "d_mm_global"]:
        y_all = np.array([r[m] for r in all_sw], dtype=np.float64)
        slope_a, int_a, r_a, p_a, _ = stats.linregress(x_sqrtK_all, y_all)
        mean_y = np.array([summary["schwarzschild_N3000"]["0.05"]["comparisons"][m]["mean_ref"]] + [summary["schwarzschild_N3000"][f"{mr:.2f}"]["comparisons"][m]["mean_curv"] for mr in [0.05, 0.10, 0.15, 0.20]])
        slope_m, int_m, r_m, p_m, _ = stats.linregress(mean_x, mean_y)
        summary["schwarzschild_sqrtK_fits"][m] = {
            "ind_slope": float(slope_a), "ind_R2": float(r_a**2), "ind_p": float(p_a),
            "mean_slope": float(slope_m), "mean_R2": float(r_m**2), "mean_p": float(p_m),
        }
        print(f"  {m:20s} | ind: R2={r_a**2:.4f} (p={p_a:.2e}, slope={slope_a:+.4f}) | means: R2={r_m**2:.4f} (p={p_m:.2e})")

    print("\n=== KASNER FINITE-SIZE SCALING (t_c=0.60, K=18.290, tau=1.0) ===")
    for N in [1500, 3000, 5000]:
        kas = grp("kasner", N, 0.60)
        mnk = grp("minkowski", N)
        comp = compare_groups(kas, mnk, metrics)
        summary["kasner_scaling"][str(N)] = {"M_kas": len(kas), "M_mink": len(mnk), "comparisons": comp}
        print(f"\nN={N} (Kasner M={len(kas)} vs Minkowski M={len(mnk)}):")
        for m in metrics:
            c = comp[m]
            print(f"  {m:20s} | mean={c['mean_curv']:.4f} (ref {c['mean_ref']:.4f}) | t_raw={c['t_raw']:+.2f} (MW p={c['mw_p_raw']:.2e}) | t_res={c['t_link_res']:+.2f} (MW p={c['mw_p_link_res']:.2e})")

    # Fit SNR(N) ~ N^beta using |t_raw| and |t_link_res|
    print("\n=== FINITE-SIZE SCALING EXPONENT beta: |SNR(N)| ~ N^beta ===")
    summary["kasner_beta_fits"] = {}
    Ns = np.array([1500.0, 3000.0, 5000.0])
    logN = np.log(Ns)
    for m in ["spec_past_l1_l3", "spec_past_top3_cv", "spec_past_l1_mean23", "spec_sym_l1_l3", "spec_pf_diff_l1_l3", "n_links", "r_global", "d_mm_global"]:
        t_raw_vals = np.array([abs(summary["kasner_scaling"][str(int(n))]["comparisons"][m]["t_raw"]) for n in Ns])
        t_res_vals = np.array([abs(summary["kasner_scaling"][str(int(n))]["comparisons"][m]["t_link_res"]) for n in Ns])
        d_raw_vals = np.array([abs(summary["kasner_scaling"][str(int(n))]["comparisons"][m]["cohen_d_raw"]) for n in Ns])
        b_raw, _, r_raw, p_raw, se_raw = stats.linregress(logN, np.log(np.maximum(t_raw_vals, 1e-6)))
        b_res, _, r_res, p_res, se_res = stats.linregress(logN, np.log(np.maximum(t_res_vals, 1e-6)))
        b_d, _, r_d, _, se_d = stats.linregress(logN, np.log(np.maximum(d_raw_vals, 1e-6)))
        summary["kasner_beta_fits"][m] = {
            "beta_t_raw": float(b_raw), "se_t_raw": float(se_raw), "R2_t_raw": float(r_raw**2),
            "beta_t_res": float(b_res), "se_t_res": float(se_res), "R2_t_res": float(r_res**2),
            "beta_cohen_d_raw": float(b_d), "se_cohen_d_raw": float(se_d),
            "t_raw": [float(v) for v in t_raw_vals],
            "t_res": [float(v) for v in t_res_vals],
        }
        print(f"  {m:20s} | beta_raw={b_raw:+.3f}±{se_raw:.3f} (R2={r_raw**2:.3f}) | beta_res={b_res:+.3f}±{se_res:.3f} (R2={r_res**2:.3f}) | |t_raw|={[round(v,2) for v in t_raw_vals]} | |t_res|={[round(v,2) for v in t_res_vals]}")

    with open("wave16_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved wave16_summary.json. Total runtime: {summary['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
