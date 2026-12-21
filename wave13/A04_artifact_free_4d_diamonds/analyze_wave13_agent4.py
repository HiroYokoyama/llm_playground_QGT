"""Analyze Part 1 and Part 2 results for Wave 13 Agent 4."""
import json
import numpy as np
from scipy import stats

def summarize_pair(name_a, a, name_b, b):
    diff = float(a.mean() - b.mean())
    se_a = float(a.std(ddof=1) / np.sqrt(len(a)))
    se_b = float(b.std(ddof=1) / np.sqrt(len(b)))
    se_diff = float(np.sqrt(se_a ** 2 + se_b ** 2))
    t_res = stats.ttest_ind(a, b, equal_var=False)
    u_res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "pair": f"{name_a} vs {name_b}",
        "diff": diff,
        "se_diff": se_diff,
        "welch_t": float(t_res.statistic),
        "welch_df": float(t_res.df),
        "welch_p": float(t_res.pvalue),
        "mwu_u": float(u_res.statistic),
        "mwu_p": float(u_res.pvalue),
    }

def main():
    with open("part1_mink_ds.json") as f:
        p1 = json.load(f)
    with open("part2_kasner.json") as f:
        p2 = json.load(f)

    data = {
        "Minkowski": p1["results"]["Minkowski"],
        "dS_4": p1["results"]["dS_4"],
        "Kasner": p2["results_k"],
    }
    params = p1["params"]
    ks_b2 = p2["kasner_b2"]
    V_mink = p1["volumes"]["V_mink"]
    V_ds4 = p1["volumes"]["V_ds4"]
    V_ks = ks_b2["V_kasner"]

    print("=== EXPERIMENT 1: BRIDGE 2 PURE RICCI VS WEYL (EXACT PROPER-TIME-MATCHED DIAMONDS) ===")
    print(f"Params: N={params['N']}, M={params['M']}, K={params['K']}, eps={params['eps']}, tau={params['tau']}, eval_rel=[{params['ev_lo']}, {params['ev_hi']}] (past depth >= {0.5+params['ev_lo']:.2f}*tau)")
    print(f"Volumes: V_Mink={V_mink:.6f}, V_dS4={V_ds4:.6f} ({V_ds4/V_mink:.4f}x), V_Kasner={V_ks:.6f} ({V_ks/V_mink:.4f}x)")
    print(f"Kasner: t_c={ks_b2['t_c']:.2f} [{ks_b2['t_p']:.2f}, {ks_b2['t_q']:.2f}], R=0, K(t_c)={ks_b2['K_tc']:.3f}, <K>_D={ks_b2['K_avg']:.3f}")
    print(f"dS_4  : H={params['H_ds']:.2f}, R=12.000, K=24.000, C^2=0.000")

    out_e1 = {}
    for est_key, label in [("ts_K", f"ThinSplit K={params['K']}"), ("rb_inf", "Rao-Blackwell K->inf (DG exact)")]:
        print(f"\n--- {label} (eps={params['eps']}) ---")
        out_e1[est_key] = {"geoms": {}, "pairs": []}
        for g in ["Minkowski", "dS_4", "Kasner"]:
            arr = np.array(data[g][est_key], dtype=np.float64)
            n_ev = np.array(data[g]["n_eval"], dtype=np.float64)
            mean = float(arr.mean())
            sd = float(arr.std(ddof=1))
            se = float(sd / np.sqrt(len(arr)))
            target = 12.0 if g == "dS_4" else 0.0
            t1, p1_v = stats.ttest_1samp(arr, target)
            t0, p0_v = stats.ttest_1samp(arr, 0.0)
            out_e1[est_key]["geoms"][g] = {
                "mean": mean, "std": sd, "se": se, "n_eval_mean": float(n_ev.mean()),
                "target": target, "t_vs_target": float(t1), "p_vs_target": float(p1_v),
                "t_vs_0": float(t0), "p_vs_0": float(p0_v),
            }
            print(f"  {g:10s}: R_hat = {mean:+7.3f} +/- {se:5.3f} (SD={sd:6.3f}, <n_eval>={n_ev.mean():5.1f}) | vs 0: t={t0:+6.2f}, p={p0_v:.4g} | vs {target:+.0f}: t={t1:+6.2f}, p={p1_v:.4g}")

        pairs = [
            summarize_pair("dS_4", np.array(data["dS_4"][est_key]), "Minkowski", np.array(data["Minkowski"][est_key])),
            summarize_pair("dS_4", np.array(data["dS_4"][est_key]), "Kasner", np.array(data["Kasner"][est_key])),
            summarize_pair("Kasner", np.array(data["Kasner"][est_key]), "Minkowski", np.array(data["Minkowski"][est_key])),
        ]
        out_e1[est_key]["pairs"] = pairs
        for pr in pairs:
            print(f"  {pr['pair']:22s}: diff={pr['diff']:+7.3f} +/- {pr['se_diff']:5.3f} | Welch t={pr['welch_t']:+6.2f} (df={pr['welch_df']:.1f}, p={pr['welch_p']:.4g}) | MWU U={pr['mwu_u']:.1f}, p={pr['mwu_p']:.4g}")

    print("\n--- Ordering fractions r(tau) in Experiment 1 diamonds (N=4000, M=30) ---")
    r_e1 = {}
    for g in ["Minkowski", "dS_4", "Kasner"]:
        arr = np.array(data[g]["r_ord"], dtype=np.float64)
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
        t0, p0_v = stats.ttest_1samp(arr, 0.1)
        r_e1[g] = {"mean": mean, "se": se, "dr": mean - 0.1, "dr_over_rM": (mean - 0.1) / 0.1, "t_vs_01": float(t0), "p_vs_01": float(p0_v)}
        print(f"  {g:10s}: r = {mean:.6f} +/- {se:.6f} | dr/rM = {(mean-0.1)/0.1:+.4f} +/- {se/0.1:.4f} (t={t0:+.2f}, p={p0_v:.4g})")

    print("\n=== EXPERIMENT 2: ARTIFACT-FREE MYRHEIM-MEYER O(tau^4 K) WEYL SCALING TEST ===")
    mm = p2["mm"]
    r_mink = np.array(mm["r_mink_mm"], dtype=np.float64)
    rm_mean, rm_se = float(r_mink.mean()), float(r_mink.std(ddof=1) / np.sqrt(len(r_mink)))
    tm, pm = stats.ttest_1samp(r_mink, 0.1)
    print(f"  Minkowski ctrl (N={mm['N_mm']}, M={mm['M_mm']}): r={rm_mean:.6f} +/- {rm_se:.6f} | dr/rM={(rm_mean-0.1)/0.1:+.4f} +/- {rm_se/0.1:.4f} (t={tm:+.2f}, p={pm:.4g})")

    reg_summary = []
    for rg in mm["regimes"]:
        arr = np.array(rg["r_vals"], dtype=np.float64)
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
        dr = mean - 0.1
        rel = dr / 0.1
        rel_se = se / 0.1
        t0, p0_v = stats.ttest_1samp(arr, 0.1)
        u_res = stats.mannwhitneyu(arr, r_mink, alternative="two-sided")
        t_m = stats.ttest_ind(arr, r_mink, equal_var=False)
        item = {
            "t_c": rg["t_c"], "t_p": rg["t_p"], "t_q": rg["t_q"],
            "V_ratio": rg["V_ratio"], "K_tc": rg["K_tc"], "K_avg": rg["K_avg"],
            "r_mean": mean, "r_se": se, "dr": dr, "dr_over_rM": rel, "se_over_rM": rel_se,
            "t_vs_01": float(t0), "p_vs_01": float(p0_v),
            "welch_t_vs_mink": float(t_m.statistic), "welch_p_vs_mink": float(t_m.pvalue),
            "mwu_p_vs_mink": float(u_res.pvalue),
        }
        reg_summary.append(item)
        print(f"  t_c={rg['t_c']:.2f} [{rg['t_p']:.2f},{rg['t_q']:.2f}] V/VM={rg['V_ratio']:.5f} K(tc)={rg['K_tc']:6.3f} <K>={rg['K_avg']:7.3f} | r={mean:.6f} +/- {se:.6f} | dr/rM={rel:+.4f} +/- {rel_se:.4f} (vs 0.1: t={t0:+.2f}, p={p0_v:.4g}; vs Mink: t={t_m.statistic:+.2f}, MWU p={u_res.pvalue:.4g})")

    y = np.array([d["dr_over_rM"] for d in reg_summary])
    sy = np.array([d["se_over_rM"] for d in reg_summary])
    w = 1.0 / (sy ** 2)
    fits = {}
    for x_key in ["K_tc", "K_avg"]:
        x = np.array([d[x_key] for d in reg_summary])
        denom = np.sum(w * x * x)
        c4_0 = float(np.sum(w * x * y) / denom)
        se_0 = float(np.sqrt(1.0 / denom))
        chi2_0 = float(np.sum(w * ((y - c4_0 * x) ** 2)))
        z_0 = c4_0 / se_0
        p_0 = float(2.0 * (1.0 - stats.norm.cdf(abs(z_0))))
        ub95_0 = float(abs(c4_0) + 1.96 * se_0)

        W = np.sum(w)
        Wx = np.sum(w * x)
        Wy = np.sum(w * y)
        Wxx = np.sum(w * x * x)
        Wxy = np.sum(w * x * y)
        det = W * Wxx - Wx * Wx
        a_1 = float((Wxx * Wy - Wx * Wxy) / det)
        c4_1 = float((W * Wxy - Wx * Wy) / det)
        se_a = float(np.sqrt(Wxx / det))
        se_c4 = float(np.sqrt(W / det))
        chi2_1 = float(np.sum(w * ((y - a_1 - c4_1 * x) ** 2)))
        z_1 = c4_1 / se_c4
        p_1 = float(2.0 * (1.0 - stats.norm.cdf(abs(z_1))))
        fits[x_key] = {
            "zero_int": {"c4": c4_0, "se": se_0, "z": z_0, "p": p_0, "chi2_dof3": chi2_0, "abs_ub95": ub95_0},
            "with_int": {"a": a_1, "se_a": se_a, "c4": c4_1, "se_c4": se_c4, "z_c4": z_1, "p_c4": p_1, "chi2_dof2": chi2_1},
        }
        print(f"\n  WLS Fit dr/rM vs tau^4 * {x_key}:")
        print(f"    Zero-intercept: c4 = {c4_0:+.3e} +/- {se_0:.3e} (z={z_0:+.2f}, p={p_0:.4g}, chi2={chi2_0:.2f}/3, 95% CL |c4| <= {ub95_0:.3e})")
        print(f"    With-intercept: a = {a_1:+.4f} +/- {se_a:.4f} (z_a={a_1/se_a:+.2f}), c4 = {c4_1:+.3e} +/- {se_c4:.3e} (z={z_1:+.2f}, p={p_1:.4g}, chi2={chi2_1:.2f}/2)")

    out = {
        "params": params, "volumes": {"V_mink": V_mink, "V_ds4": V_ds4, "V_kasner": V_ks},
        "kasner_b2": ks_b2, "experiment1": out_e1, "e1_r_ord": r_e1,
        "experiment2": {"N_mm": mm["N_mm"], "M_mm": mm["M_mm"], "mink_ctrl": {"mean": rm_mean, "se": rm_se, "t_vs_01": float(tm), "p_vs_01": float(pm)}, "regimes": reg_summary, "fits": fits},
    }
    with open("wave13_agent4_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved wave13_agent4_results.json")

if __name__ == "__main__":
    main()
