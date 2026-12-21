"""Analyze Wave 16 Agent 1 CSV outputs: Schwarzschild zero-shear Weyl & Kasner finite-size scaling."""
import csv
import json
import numpy as np
from scipy import stats


def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                if k == "spacetime":
                    out[k] = v
                elif k in ("N", "rep", "seed"):
                    out[k] = int(v)
                else:
                    out[k] = float(v)
            rows.append(out)
    return rows


def welch_t(x, y):
    nx, ny = len(x), len(y)
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    se = np.sqrt(vx / nx + vy / ny)
    if se <= 0:
        return 0.0, 1.0
    t = (mx - my) / se
    df = ((vx / nx + vy / ny) ** 2) / (((vx / nx) ** 2) / (nx - 1) + ((vy / ny) ** 2) / (ny - 1))
    p = 2.0 * stats.t.sf(abs(t), df)
    return float(t), float(p)


def compare_groups(curv_rows, ref_rows, metrics):
    out = {}
    l_c = np.array([r["n_links"] for r in curv_rows], dtype=np.float64)
    l_r = np.array([r["n_links"] for r in ref_rows], dtype=np.float64)
    l_pool = np.concatenate([l_r, l_c])
    for m in metrics:
        yc = np.array([r[m] for r in curv_rows], dtype=np.float64)
        yr = np.array([r[m] for r in ref_rows], dtype=np.float64)
        t_raw, p_raw = welch_t(yc, yr)
        mw_raw = float(stats.mannwhitneyu(yc, yr, alternative="two-sided").pvalue)

        # Residualize against n_links using Minkowski-reference slope (strict H0 nuisance control)
        slope_ref, int_ref = np.polyfit(l_r, yr, 1)
        rc_ref = yc - (slope_ref * l_c + int_ref)
        rr_ref = yr - (slope_ref * l_r + int_ref)
        t_res, p_res = welch_t(rc_ref, rr_ref)
        mw_res = float(stats.mannwhitneyu(rc_ref, rr_ref, alternative="two-sided").pvalue)

        # Also pooled-OLS residualization as sensitivity check
        y_pool = np.concatenate([yr, yc])
        slope_p, int_p = np.polyfit(l_pool, y_pool, 1)
        rc_p = yc - (slope_p * l_c + int_p)
        rr_p = yr - (slope_p * l_r + int_p)
        t_res_p, p_res_p = welch_t(rc_p, rr_p)

        sd_raw = np.sqrt(0.5 * (np.var(yc, ddof=1) + np.var(yr, ddof=1)))
        d_raw = float((np.mean(yc) - np.mean(yr)) / sd_raw) if sd_raw > 0 else 0.0
        sd_res = np.sqrt(0.5 * (np.var(rc_ref, ddof=1) + np.var(rr_ref, ddof=1)))
        d_res = float((np.mean(rc_ref) - np.mean(rr_ref)) / sd_res) if sd_res > 0 else 0.0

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
            "t_res_ref": t_res,
            "p_res_ref": p_res,
            "mw_p_res_ref": mw_res,
            "cohen_d_res": d_res,
            "t_res_pool": t_res_p,
            "p_res_pool": p_res_p,
            "link_slope_ref": float(slope_ref),
        }
    return out


def main():
    sw_rows = load_csv("wave16_schwarzschild.csv")
    kas_rows = load_csv("wave16_kasner.csv")
    all_rows = sw_rows + kas_rows

    def grp(st, N, param=None):
        return [r for r in all_rows if r["spacetime"] == st and r["N"] == N and (param is None or abs(r["param"] - param) < 1e-9)]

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

    summary = {"schwarzschild_N3000": {}, "schwarzschild_sqrtK_fits": {}, "kasner_scaling": {}, "kasner_beta_fits": {}}

    mink_3000 = grp("minkowski", 3000)
    print(f"Loaded {len(sw_rows)} Part A rows, {len(kas_rows)} Part B rows. Total={len(all_rows)}.")

    print("\n=== (A) SCHWARZSCHILD ZERO-SHEAR TIDAL DIAMONDS (N=3000, r0=1.0, tau=1.0, M=40 each vs Minkowski M=40) ===")
    for mr in [0.05, 0.10, 0.15, 0.20]:
        sc = grp("schwarzschild", 3000, mr)
        K_val = sc[0]["K"]
        comp = compare_groups(sc, mink_3000, metrics)
        summary["schwarzschild_N3000"][f"{mr:.2f}"] = {"K": K_val, "sqrt_K": float(np.sqrt(K_val)), "comparisons": comp}
        print(f"\nM/r0={mr:.2f} | K={K_val:.6f} | sqrt(K)={np.sqrt(K_val):.4f} | M_sc={len(sc)} vs M_mink={len(mink_3000)}")
        for m in metrics:
            c = comp[m]
            print(f"  {m:20s} | {c['mean_curv']:.4f}+/-{c['std_curv']:.4f} (ref {c['mean_ref']:.4f}+/-{c['std_ref']:.4f}) | "
                  f"t_raw={c['t_raw']:+6.2f} (p={c['p_raw']:.2e}, MW={c['mw_p_raw']:.2e}) | "
                  f"t_res={c['t_res_ref']:+6.2f} (p={c['p_res_ref']:.2e}, MW={c['mw_p_res_ref']:.2e}) | d={c['cohen_d_raw']:+.2f}")

    print("\n=== SCHWARZSCHILD SCALING vs sqrt(K) (N=3000, Minkowski + 4 strengths, n=200 diamonds) ===")
    sw_all = mink_3000 + [r for mr in [0.05, 0.10, 0.15, 0.20] for r in grp("schwarzschild", 3000, mr)]
    x_ind = np.array([r["sqrt_K"] for r in sw_all], dtype=np.float64)
    x_mean = np.array([0.0] + [summary["schwarzschild_N3000"][f"{mr:.2f}"]["sqrt_K"] for mr in [0.05, 0.10, 0.15, 0.20]])
    for m in metrics[:-1]:
        y_ind = np.array([r[m] for r in sw_all], dtype=np.float64)
        sl_i, ic_i, r_i, p_i, se_i = stats.linregress(x_ind, y_ind)
        rho_i, prho_i = stats.spearmanr(x_ind, y_ind)
        y_mean = np.array([summary["schwarzschild_N3000"]["0.05"]["comparisons"][m]["mean_ref"]] +
                          [summary["schwarzschild_N3000"][f"{mr:.2f}"]["comparisons"][m]["mean_curv"] for mr in [0.05, 0.10, 0.15, 0.20]])
        sl_m, ic_m, r_m, p_m, se_m = stats.linregress(x_mean, y_mean)
        summary["schwarzschild_sqrtK_fits"][m] = {
            "ind_slope": float(sl_i), "ind_se": float(se_i), "ind_R2": float(r_i**2), "ind_p": float(p_i),
            "ind_spearman_r": float(rho_i), "ind_spearman_p": float(prho_i),
            "mean_slope": float(sl_m), "mean_R2": float(r_m**2), "mean_p": float(p_m),
        }
        print(f"  {m:20s} | ind slope={sl_i:+.4f}+/-{se_i:.4f} R2={r_i**2:.4f} (p={p_i:.2e}, rho={rho_i:+.3f}) | means R2={r_m**2:.4f} (p={p_m:.2e})")

    print("\n=== (B) KASNER FINITE-SIZE SCALING (t_c=0.60, K=18.290, sqrt(K)=4.277, tau=1.0) ===")
    for N in [1500, 3000, 5000]:
        kas = grp("kasner", N, 0.60)
        mnk = grp("minkowski", N)
        comp = compare_groups(kas, mnk, metrics)
        summary["kasner_scaling"][str(N)] = {"M_kas": len(kas), "M_mink": len(mnk), "comparisons": comp}
        print(f"\nN={N} (Kasner M={len(kas)} vs Minkowski M={len(mnk)}):")
        for m in metrics:
            c = comp[m]
            print(f"  {m:20s} | {c['mean_curv']:.4f}+/-{c['std_curv']:.4f} (ref {c['mean_ref']:.4f}+/-{c['std_ref']:.4f}) | "
                  f"t_raw={c['t_raw']:+6.2f} (p={c['p_raw']:.2e}, MW={c['mw_p_raw']:.2e}) | "
                  f"t_res={c['t_res_ref']:+6.2f} (p={c['p_res_ref']:.2e}, MW={c['mw_p_res_ref']:.2e}) | d={c['cohen_d_raw']:+.2f}")

    print("\n=== KASNER FINITE-SIZE SCALING EXPONENT beta: |SNR(N)| ~ N^beta ===")
    Ns = np.array([1500.0, 3000.0, 5000.0])
    logN = np.log(Ns)
    for m in metrics[:-1]:
        t_raw_vals = np.array([abs(summary["kasner_scaling"][str(int(n))]["comparisons"][m]["t_raw"]) for n in Ns])
        t_res_vals = np.array([abs(summary["kasner_scaling"][str(int(n))]["comparisons"][m]["t_res_ref"]) for n in Ns])
        d_raw_vals = np.array([abs(summary["kasner_scaling"][str(int(n))]["comparisons"][m]["cohen_d_raw"]) for n in Ns])
        d_res_vals = np.array([abs(summary["kasner_scaling"][str(int(n))]["comparisons"][m]["cohen_d_res"]) for n in Ns])
        b_raw, _, r_raw, p_raw, se_raw = stats.linregress(logN, np.log(np.maximum(t_raw_vals, 1e-6)))
        b_res, _, r_res, p_res, se_res = stats.linregress(logN, np.log(np.maximum(t_res_vals, 1e-6)))
        b_dr, _, r_dr, _, se_dr = stats.linregress(logN, np.log(np.maximum(d_raw_vals, 1e-6)))
        b_ds, _, r_ds, _, se_ds = stats.linregress(logN, np.log(np.maximum(d_res_vals, 1e-6)))
        summary["kasner_beta_fits"][m] = {
            "beta_t_raw": float(b_raw), "se_t_raw": float(se_raw), "R2_t_raw": float(r_raw**2),
            "beta_t_res": float(b_res), "se_t_res": float(se_res), "R2_t_res": float(r_res**2),
            "beta_d_raw": float(b_dr), "se_d_raw": float(se_dr), "R2_d_raw": float(r_dr**2),
            "beta_d_res": float(b_ds), "se_d_res": float(se_ds), "R2_d_res": float(r_ds**2),
            "t_raw": [float(v) for v in t_raw_vals],
            "t_res_ref": [float(v) for v in t_res_vals],
            "d_raw": [float(v) for v in d_raw_vals],
        }
        print(f"  {m:20s} | beta_t_raw={b_raw:+.3f}+/-{se_raw:.3f} (R2={r_raw**2:.3f}) | "
              f"beta_t_res={b_res:+.3f}+/-{se_res:.3f} (R2={r_res**2:.3f}) | "
              f"|t_raw|={[round(v,2) for v in t_raw_vals]} | |t_res|={[round(v,2) for v in t_res_vals]}")

    with open("wave16_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved wave16_summary.json.")


if __name__ == "__main__":
    main()
