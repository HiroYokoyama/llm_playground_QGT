#!/usr/bin/env python3
"""
Statistical analysis for Wave 15 4D Discrete Weyl Curvature Detector.
Computes raw and link-residualized Welch t, Mann-Whitney p, Cohen's d,
and scaling with Kretschmann scalar K = 64/(27 t_c^4).
"""

import csv
import numpy as np
from scipy.stats import ttest_ind, mannwhitneyu, spearmanr, linregress, norm

def load_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    meta_cols = ["ensemble", "t_c", "K", "seed"]
    obs_cols = [c for c in rows[0].keys() if c not in meta_cols]
    data = {}
    for ens in sorted(set(r["ensemble"] for r in rows)):
        sub = [r for r in rows if r["ensemble"] == ens]
        data[ens] = {
            "K": float(sub[0]["K"]),
            "t_c": float(sub[0]["t_c"]),
            "n": len(sub),
            "vals": {c: np.array([float(r[c]) for r in sub], dtype=np.float64) for c in obs_cols},
        }
    return data, obs_cols

def residualize_on_links(y_mink, l_mink, y_kas, l_kas):
    """Fit linear trend y = a + b * n_links on Minkowski; return residuals for both."""
    lm = np.mean(l_mink)
    ym = np.mean(y_mink)
    dl = l_mink - lm
    denom = np.sum(dl * dl)
    b = np.sum(dl * (y_mink - ym)) / denom if denom > 1e-12 else 0.0
    a = ym - b * lm
    return y_mink - (a + b * l_mink), y_kas - (a + b * l_kas), b

def stats_pair(y0, y1):
    t_stat, p_t = ttest_ind(y1, y0, equal_var=False)
    u_stat, p_u = mannwhitneyu(y1, y0, alternative="two-sided")
    # Cohen's d
    sp = np.sqrt(0.5 * (np.var(y0, ddof=1) + np.var(y1, ddof=1)))
    d = (np.mean(y1) - np.mean(y0)) / sp if sp > 1e-15 else 0.0
    return float(t_stat), float(p_t), float(p_u), float(d)

def main():
    data, obs_cols = load_csv("wave15_weyl_results.csv")
    ens_order = ["minkowski", "kasner_tc1.5", "kasner_tc1.0", "kasner_tc0.7", "kasner_tc0.6"]
    mink = data["minkowski"]
    l_mink = mink["vals"]["n_links"]

    print("=== 1. ENSEMBLE SUMMARY & CONTROL MATCHING ===")
    print(f"{'Ensemble':14s} {'t_c':>5s} {'K':>7s} {'M':>3s} {'n_links mean±sd':>20s} {'r_global mean±sd':>20s} {'d_mm mean±sd':>16s} {'BD_norm mean±sd':>20s}")
    for e in ens_order:
        d = data[e]
        nl = d["vals"]["n_links"]
        rg = d["vals"]["r_global"]
        dm = d["vals"]["d_mm_global"]
        bd = d["vals"]["bd_action_norm"]
        tc_s = "inf" if d["t_c"] < 0 else f"{d['t_c']:.2f}"
        print(f"{e:14s} {tc_s:>5s} {d['K']:7.3f} {d['n']:3d} "
              f"{nl.mean():9.1f}±{nl.std():6.1f}   "
              f"{rg.mean():8.5f}±{rg.std():7.5f}  "
              f"{dm.mean():6.3f}±{dm.std():5.3f}  "
              f"{bd.mean():8.1f}±{bd.std():6.1f}")

    # Collect all K and observable values for global scaling
    all_K = np.concatenate([np.full(data[e]["n"], data[e]["K"]) for e in ens_order])
    all_l = np.concatenate([data[e]["vals"]["n_links"] for e in ens_order])

    print("\n=== 2. CONTROL COMPARISON VS MINKOWSKI (Welch t, raw & link-res) ===")
    for e in ens_order[1:]:
        d = data[e]
        print(f"\n--- {e} (t_c={d['t_c']:.2f}, K={d['K']:.3f}) ---")
        for c in ["n_links", "n_rel", "r_global", "link_frac", "d_mm_global", "bd_action_norm"]:
            t_raw, p_raw, pu_raw, d_raw = stats_pair(mink["vals"][c], d["vals"][c])
            print(f"  {c:18s}: Δ={d['vals'][c].mean()-mink['vals'][c].mean():+10.5g} | t_raw={t_raw:+6.2f} (p={p_raw:.3g}, MW p={pu_raw:.3g})")

    # Compute full comparison table for every observable at strongest K (tc=0.6) and scaling with K
    rows_tc06 = []
    k06 = data["kasner_tc0.6"]
    for c in obs_cols:
        y0 = mink["vals"][c]
        y1 = k06["vals"][c]
        t_raw, p_raw, pu_raw, d_raw = stats_pair(y0, y1)
        r0, r1, slope_l = residualize_on_links(y0, l_mink, y1, k06["vals"]["n_links"])
        if c == "n_links":
            t_res, p_res, pu_res, d_res = 0.0, 1.0, 1.0, 0.0
        else:
            t_res, p_res, pu_res, d_res = stats_pair(r0, r1)

        # Scaling with K across all 5 ensembles (both raw and link-residualized using Minkowski fit)
        all_y = np.concatenate([data[e]["vals"][c] for e in ens_order])
        lm = np.mean(l_mink)
        ym = np.mean(y0)
        b_l = slope_l
        all_y_res = all_y - (ym + b_l * (all_l - lm)) if c != "n_links" else all_y * 0.0
        rho_raw, p_rho_raw = spearmanr(all_K, all_y)
        rho_res, p_rho_res = spearmanr(all_K, all_y_res) if c != "n_links" else (0.0, 1.0)
        lr = linregress(all_K, all_y_res) if c != "n_links" else None
        t_slope_K = float(lr.slope / lr.stderr) if (lr and lr.stderr > 1e-15) else 0.0

        # Check all 4 Kasner ensembles for |t_res|
        t_res_all = {}
        t_raw_all = {}
        for e in ens_order[1:]:
            yy = data[e]["vals"][c]
            tr, _, _, _ = stats_pair(y0, yy)
            _, rr, _ = residualize_on_links(y0, l_mink, yy, data[e]["vals"]["n_links"])
            tres = 0.0 if c == "n_links" else stats_pair(r0, rr)[0]
            t_raw_all[e] = tr
            t_res_all[e] = tres

        rows_tc06.append({
            "obs": c,
            "t_raw_06": t_raw, "p_raw_06": p_raw, "pu_raw_06": pu_raw, "d_raw_06": d_raw,
            "t_res_06": t_res, "p_res_06": p_res, "pu_res_06": pu_res, "d_res_06": d_res,
            "rho_raw": float(rho_raw), "rho_res": float(rho_res),
            "p_rho_res": float(p_rho_res), "t_slope_K": t_slope_K,
            "t_raw_all": t_raw_all, "t_res_all": t_res_all,
            "mean_mink": float(y0.mean()), "std_mink": float(y0.std()),
            "mean_06": float(y1.mean()), "std_06": float(y1.std()),
        })

    # Benjamini-Hochberg FDR for p_res_06
    pvals = np.array([r["p_res_06"] for r in rows_tc06])
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        idx = order[i]
        q = min(prev, pvals[idx] * m / (i + 1))
        qvals[idx] = q
        prev = q
    for i, r in enumerate(rows_tc06):
        r["q_res_06"] = float(qvals[i])

    # Sort by |t_res_06|
    rows_sorted = sorted(rows_tc06, key=lambda r: abs(r["t_res_06"]), reverse=True)

    print("\n=== 3. TOP 30 OBSERVABLES AT STRONGEST KASNER (t_c=0.60, K=18.29) BY |t_res| ===")
    print(f"{'Observable':24s} {'t_raw':>7s} {'t_res':>7s} {'MW_p_res':>9s} {'d_res':>6s} {'q_FDR':>8s} {'rho_res':>8s} {'t_Kslope':>8s} | {'t1.5':>5s} {'t1.0':>5s} {'t0.7':>5s} {'t0.6':>5s}")
    for r in rows_sorted[:30]:
        ta = r["t_res_all"]
        print(f"{r['obs']:24s} {r['t_raw_06']:+7.2f} {r['t_res_06']:+7.2f} {r['pu_res_06']:9.3g} {r['d_res_06']:+6.2f} {r['q_res_06']:8.3g} {r['rho_res']:+8.3f} {r['t_slope_K']:+8.2f} | "
              f"{ta['kasner_tc1.5']:+5.2f} {ta['kasner_tc1.0']:+5.2f} {ta['kasner_tc0.7']:+5.2f} {ta['kasner_tc0.6']:+5.2f}")

    # Count >3 sigma and FDR<0.05 hits
    hits_3s = [r for r in rows_sorted if abs(r["t_res_06"]) >= 3.0]
    hits_fdr = [r for r in rows_sorted if r["q_res_06"] < 0.05]
    hits_bonf = [r for r in rows_sorted if r["p_res_06"] < 0.05 / len(rows_sorted)]
    print(f"\n=== 4. HIT COUNTS (out of {len(rows_sorted)} observables, t_c=0.60, K=18.29, link-residualized) ===")
    print(f"  |t_res| >= 3.0 : {len(hits_3s)}")
    print(f"  FDR q < 0.05   : {len(hits_fdr)}")
    print(f"  Bonferroni p   : {len(hits_bonf)} (threshold p < {0.05/len(rows_sorted):.3g})")

    # Also print top 15 by |rho_res| (monotonic scaling with K)
    rows_rho = sorted(rows_tc06, key=lambda r: abs(r["rho_res"]), reverse=True)
    print("\n=== 5. TOP 15 OBSERVABLES BY MONOTONIC SCALING WITH K (Spearman |rho_res|) ===")
    print(f"{'Observable':24s} {'rho_raw':>8s} {'rho_res':>8s} {'p_rho':>9s} {'t_Kslope':>8s} | {'t1.5':>5s} {'t1.0':>5s} {'t0.7':>5s} {'t0.6':>5s}")
    for r in rows_rho[:15]:
        ta = r["t_res_all"]
        print(f"{r['obs']:24s} {r['rho_raw']:+8.3f} {r['rho_res']:+8.3f} {r['p_rho_res']:9.3g} {r['t_slope_K']:+8.2f} | "
              f"{ta['kasner_tc1.5']:+5.2f} {ta['kasner_tc1.0']:+5.2f} {ta['kasner_tc0.7']:+5.2f} {ta['kasner_tc0.6']:+5.2f}")

if __name__ == "__main__":
    main()
