"""
Strict < 1.0% link-density-matched verification for Wave 14 Agent 8 Experiment 1.
Tunes R_geom on fresh calibration (n_cal=200) and evaluates M=120 Haar RTNs per geometry
(N_bdy=8, N_bulk=6, chi=3, peak_legs <= 11) for Minkowski, dS_4, and Ricci-flat Kasner.
"""
import json, math, time
import numpy as np
from scipy import stats
import wave14_agent8_bridge4_rtn as w

def main():
    t0 = time.time()
    N_BDY, N_BULK, CHI, MAX_PEAK = 8, 6, 3, 11
    GEOMS = ["minkowski", "ds4", "kasner"]
    # Refined R* values from our calibration + M=100 measurement (slope ~ -18 to -23 links/unit R):
    # Minkowski: R=0.3367 -> 19.980 => keep 0.336
    # dS_4:      R=0.2857 -> 20.560 => increase to 0.306 (down ~0.55)
    # Kasner:    R=0.3273 -> 19.400 => decrease to 0.295 (up ~0.60)
    R_strict = {
        "minkowski": 0.3360,
        "ds4":       0.3060,
        "kasner":    0.2950,
    }
    M = 120
    open_nodes = list(range(N_BDY))
    open_dims = {u: CHI for u in open_nodes}
    data = {g: [] for g in GEOMS}

    print(f"Running strict <1.0% link-density-matched Exp 1 (M={M}/geom, chi={CHI}, peak<={MAX_PEAK})")
    for gi, g in enumerate(GEOMS):
        rng = np.random.default_rng(555140 + gi * 777)
        attempts = 0
        peaks = []
        while len(data[g]) < M and attempts < M * 25:
            attempts += 1
            adj, _, nl = w.sprinkle_causal_set(g, N_BDY, N_BULK, R_strict[g], rng)
            if not w.is_connected(adj):
                continue
            peak, _, _, steps = w.find_contraction_order(adj, open_nodes, max_peak_legs=MAX_PEAK, n_trials=20, rng=rng)
            if peak > MAX_PEAK:
                continue
            psi = w.contract_rtn(adj, open_nodes, open_dims, CHI, steps, rng)
            if psi is None:
                continue
            obs = w.compute_exp1_observables(psi, adj, N_BDY, CHI)
            topo = w.graph_topology_metrics(adj, N_BDY)
            rec = {**obs, **{k: v for k, v in topo.items() if k != "min_d_bulk"}, "peak_legs": peak}
            data[g].append(rec)
            peaks.append(peak)
        ml = np.mean([r["n_links"] for r in data[g]])
        sl = np.std([r["n_links"] for r in data[g]], ddof=1)
        print(f"  [{g:9s}] R*={R_strict[g]:.4f} | M={len(data[g])}/{M} (attempts={attempts}) | <n_links>={ml:.4f} +/- {sl:.4f} | max_peak={max(peaks)}")

    link_means = {g: float(np.mean([r["n_links"] for r in data[g]])) for g in GEOMS}
    print("\nStrict Link-Density Match Check:")
    max_pct = 0.0
    for i in range(3):
        for j in range(i+1, 3):
            g1, g2 = GEOMS[i], GEOMS[j]
            m1, m2 = link_means[g1], link_means[g2]
            pct = 100.0 * abs(m1 - m2) / (0.5 * (m1 + m2))
            max_pct = max(max_pct, pct)
            _, pt, pm, _ = w.pairwise_tests([r["n_links"] for r in data[g1]], [r["n_links"] for r in data[g2]])
            print(f"  {g1} vs {g2}: {m1:.4f} vs {m2:.4f} | rel_diff={pct:.3f}% | p_t={pt:.4f} | p_MWU={pm:.4f}")
    print(f"  MAX pairwise rel_diff = {max_pct:.3f}% (target < 1.0%)")

    metrics_ent = ["S1", "S2", "I11_adj", "I11_opp", "I22_adj", "I22_opp", "I3", "RT_slope", "RT_R2"]
    metrics_topo = ["deg_var", "clustering", "asp", "diam", "mean_d_bulk"]
    print(f"\nMean +/- SD (Strict Matched Ensembles, M={M}/geom):")
    print(f"  {'Metric':14s} | {'Minkowski':>18s} | {'dS_4':>18s} | {'Kasner':>18s}")
    print("  " + "-" * 76)
    for k in ["n_links"] + metrics_ent + metrics_topo:
        vals = []
        for g in GEOMS:
            arr = np.array([r[k] for r in data[g]], dtype=float)
            vals.append(f"{np.mean(arr):7.4f} +/- {np.std(arr, ddof=1):6.4f}")
        print(f"  {k:14s} | {vals[0]:>18s} | {vals[1]:>18s} | {vals[2]:>18s}")

    all_links = np.concatenate([[r["n_links"] for r in data[g]] for g in GEOMS])
    n_sig_ent_raw = 0
    n_sig_ent_res = 0
    n_sig_topo_raw = 0
    print("\nPairwise Tests (alpha_3sigma = 0.0027 on BOTH Welch t & MWU):")
    rows = []
    for k in metrics_ent + metrics_topo:
        is_ent = k in metrics_ent
        all_y = np.concatenate([[r[k] for r in data[g]] for g in GEOMS])
        res_all, r2_link = w.residualize_against(all_y, all_links)
        res_g = {}
        idx = 0
        for g in GEOMS:
            res_g[g] = res_all[idx:idx+M]
            idx += M
        for i in range(3):
            for j in range(i+1, 3):
                g1, g2 = GEOMS[i], GEOMS[j]
                _, pt_r, pm_r, d_r = w.pairwise_tests([r[k] for r in data[g1]], [r[k] for r in data[g2]])
                _, pt_x, pm_x, d_x = w.pairwise_tests(res_g[g1], res_g[g2])
                sig_r = (pt_r < 0.0027) and (pm_r < 0.0027)
                sig_x = (pt_x < 0.0027) and (pm_x < 0.0027)
                if is_ent:
                    if sig_r: n_sig_ent_raw += 1
                    if sig_x: n_sig_ent_res += 1
                else:
                    if sig_r: n_sig_topo_raw += 1
                if sig_r or sig_x:
                    print(f"  {k:12s} {g1:9s}-{g2:9s} | R2_link={r2_link:.3f} | "
                          f"raw: d={d_r:+.2f} pt={pt_r:.2e} pm={pm_r:.2e} {'*3s*' if sig_r else '    '} | "
                          f"res: d={d_x:+.2f} pt={pt_x:.2e} pm={pm_x:.2e} {'*3s*' if sig_x else '    '}")
                    rows.append({
                        "metric": k, "pair": f"{g1}-{g2}", "r2_link": r2_link,
                        "d_raw": d_r, "pt_raw": pt_r, "pm_raw": pm_r, "sig_raw": sig_r,
                        "d_res": d_x, "pt_res": pt_x, "pm_res": pm_x, "sig_res": sig_x,
                    })
    print(f"\nSUMMARY: ent >3sig raw={n_sig_ent_raw}/27, link-resid={n_sig_ent_res}/27 | topo >3sig raw={n_sig_topo_raw}/15")
    print(f"Elapsed: {time.time()-t0:.1f}s")
    with open("/working_dir/c_8cc0c7a6525c8d65/wave14_agent8_strict_exp1.json", "w") as f:
        json.dump({
            "R_strict": R_strict, "M": M, "link_means": link_means,
            "max_link_pct_diff": max_pct,
            "n_sig_ent_raw": n_sig_ent_raw, "n_sig_ent_res": n_sig_ent_res,
            "n_sig_topo_raw": n_sig_topo_raw, "sig_rows": rows,
        }, f, indent=2)

if __name__ == "__main__":
    main()
