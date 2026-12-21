"""
Wave 20 Agent 7 — Enhancement B (N_sub=16, chi=2, d in {0, 1, 2, 4})
+ High-Power M=400/cosmo Asymptotic Benchmark (exact min-cut chi->inf & static chi=2 RTN)
to definitively test 5-sigma (Rad-Mink) and Bonferroni (Mat-Rad) thresholds.
"""
import json
import time
import numpy as np
from w20_a7_flrw_bridge4_common import (
    COSMOS,
    generate_exact_link_matched_ensemble,
    greedy_contract_rtn,
    bipartition_entropies,
    haar_unitary,
    apply_2site_gate,
    full_stats,
)


def run_n16_chi2_brickwork(per_bin=20, seed=202613):
    N_sub, N_bdry, chi = 16, 8, 2
    link_bins = [9, 10, 11, 12, 13]
    depths = [0, 1, 2, 4]
    M = len(link_bins) * per_bin
    print(f"\n{'='*78}", flush=True)
    print(f"ENHANCEMENT B: N_sub={N_sub}, chi={chi}, exact link bins={link_bins}, M={M}/cosmo, depths={depths}", flush=True)
    print(f"{'='*78}", flush=True)
    t0 = time.time()
    ens = generate_exact_link_matched_ensemble(N_sub, N_bdry, link_bins, per_bin, H0_tau=0.85, seed=seed)
    print(f"Generated exact link-matched ensemble in {time.time()-t0:.2f}s", flush=True)

    n1_dict = {c: np.array([x["n1"] for x in ens[c]]) for c in COSMOS}
    n2_dict = {c: np.array([x["n2"] for x in ens[c]]) for c in COSMOS}
    mc_dict = {c: np.array([x["min_cut"] for x in ens[c]], dtype=float) for c in COSMOS}
    print("Link-count check (exact-matched):",
          " | ".join(f"{c[:4]} n1={n1_dict[c].mean():.3f}±{n1_dict[c].std():.3f}, n2={n2_dict[c].mean():.3f}" for c in COSMOS),
          flush=True)

    bdry_nodes = list(range(N_bdry // 2)) + list(range(N_sub - N_bdry // 2, N_sub))
    half = N_sub // 2
    ln_chi = np.log(chi)
    max_d = max(depths)
    s1_by_d = {d: {c: [] for c in COSMOS} for d in depths}
    s2_by_d = {d: {c: [] for c in COSMOS} for d in depths}

    # d=0 static RTN
    t1 = time.time()
    rng0 = np.random.default_rng(seed + 1000)
    for c in COSMOS:
        for item in ens[c]:
            psi0, _, _ = greedy_contract_rtn(item["edges"], N_sub, bdry_nodes, chi, rng0, max_open_legs=12)
            s1, s2 = bipartition_entropies(psi0, N_bdry // 2, chi)
            s1_by_d[0][c].append(s1 / ln_chi)
            s2_by_d[0][c].append(s2 / ln_chi)
    print(f"  [d=0 static RTN] computed in {time.time()-t1:.2f}s", flush=True)

    # d=1,2,4 causal Haar-brickwork
    rng_bw = np.random.default_rng(seed + 2000)
    for c in COSMOS:
        tc = time.time()
        for item in ens[c]:
            edges = item["edges"]
            psi = np.zeros((chi,) * N_sub, dtype=np.complex128)
            psi[(0,) * N_sub] = 1.0
            for layer in range(1, max_d + 1):
                for (u, v) in edges:
                    g = haar_unitary(chi * chi, rng_bw)
                    psi = apply_2site_gate(psi, g, u, v, N_sub, chi)
                if layer in [1, 2, 4]:
                    s1, s2 = bipartition_entropies(psi, half, chi)
                    s1_by_d[layer][c].append(s1 / ln_chi)
                    s2_by_d[layer][c].append(s2 / ln_chi)
        print(f"  [d=1..4 Haar-BW] {c:10s} done in {time.time()-tc:.2f}s", flush=True)

    out = {"N_sub": N_sub, "N_bdry": N_bdry, "chi": chi, "M": M, "depth_results": {}}
    for d in depths:
        s1_arr = {c: np.array(s1_by_d[d][c]) for c in COSMOS}
        s2_arr = {c: np.array(s2_by_d[d][c]) for c in COSMOS}
        st1 = full_stats(s1_arr, n1_dict, n2_dict, n_perm=10000, seed=seed + 30 * d + 1)
        st2 = full_stats(s2_arr, n1_dict, n2_dict, n_perm=10000, seed=seed + 30 * d + 2)
        out["depth_results"][str(d)] = {"S1_over_ln_chi": st1, "S2_over_ln_chi": st2}
        tag = "static RTN" if d == 0 else f"Haar-BW d={d}"
        print(f"\n[{tag:12s} | chi={chi}, N_sub={N_sub}]", flush=True)
        for mname, st in [("S1/ln(chi)", st1), ("S2/ln(chi)", st2)]:
            print(f"  {mname:11s} | raw: Mink={st['raw_mean']['minkowski']:.3f} Mat={st['raw_mean']['matter']:.3f} Rad={st['raw_mean']['radiation']:.3f} "
                  f"| mono_raw={st['mono_raw']} mono_resid={st['mono_resid']}", flush=True)
            for pair in ["Rad-Mink", "Mat-Mink", "Mat-Rad"]:
                p = st[pair]
                print(f"     {pair:8s}: t={p['t']:+6.3f}  p_welch={p['p_welch']:.3e}  p_perm={p['p_perm']:.3e}  "
                      f"Bonf={p['bonf_sig']}  5sig={p['five_sigma']}", flush=True)
    return out


def run_high_power_mincut_and_chi2(per_bin=80, seed=202699):
    N_sub, N_bdry = 16, 8
    link_bins = [9, 10, 11, 12, 13]
    M = len(link_bins) * per_bin
    print(f"\n{'='*78}", flush=True)
    print(f"HIGH-POWER ASYMPTOTIC CHECK: N_sub={N_sub}, N_bdry={N_bdry}, exact link bins={link_bins}, M={M}/cosmo", flush=True)
    print(f"{'='*78}", flush=True)
    t0 = time.time()
    ens = generate_exact_link_matched_ensemble(N_sub, N_bdry, link_bins, per_bin, H0_tau=0.85, seed=seed)
    print(f"Generated exact link-matched ensemble in {time.time()-t0:.2f}s", flush=True)

    n1_dict = {c: np.array([x["n1"] for x in ens[c]]) for c in COSMOS}
    n2_dict = {c: np.array([x["n2"] for x in ens[c]]) for c in COSMOS}
    mc_dict = {c: np.array([x["min_cut"] for x in ens[c]], dtype=float) for c in COSMOS}
    print("Link-count check (exact-matched):",
          " | ".join(f"{c[:4]} n1={n1_dict[c].mean():.3f}±{n1_dict[c].std():.3f}, n2={n2_dict[c].mean():.3f}" for c in COSMOS),
          flush=True)

    st_mc = full_stats(mc_dict, n1_dict, n2_dict, n_perm=10000, seed=seed + 1)
    print(f"\n[chi -> inf | exact min_cut(past|fut) | M={M}/cosmo] "
          f"raw: Mink={st_mc['raw_mean']['minkowski']:.3f} Mat={st_mc['raw_mean']['matter']:.3f} Rad={st_mc['raw_mean']['radiation']:.3f} "
          f"mono={st_mc['mono_resid']}", flush=True)
    for pair in ["Rad-Mink", "Mat-Mink", "Mat-Rad"]:
        p = st_mc[pair]
        print(f"   {pair:8s}: t={p['t']:+6.3f}  p_welch={p['p_welch']:.3e}  p_perm={p['p_perm']:.3e}  "
              f"Bonf={p['bonf_sig']}  5sig={p['five_sigma']}", flush=True)

    # Also chi=2 static RTN on the same M=400/cosmo ensemble
    bdry_nodes = list(range(N_bdry // 2)) + list(range(N_sub - N_bdry // 2, N_sub))
    rng0 = np.random.default_rng(seed + 500)
    ln2 = np.log(2.0)
    s1_d, s2_d = {c: [] for c in COSMOS}, {c: [] for c in COSMOS}
    t1 = time.time()
    for c in COSMOS:
        for item in ens[c]:
            psi0, _, _ = greedy_contract_rtn(item["edges"], N_sub, bdry_nodes, 2, rng0, max_open_legs=12)
            s1, s2 = bipartition_entropies(psi0, N_bdry // 2, 2)
            s1_d[c].append(s1 / ln2)
            s2_d[c].append(s2 / ln2)
    s1_arr = {c: np.array(s1_d[c]) for c in COSMOS}
    s2_arr = {c: np.array(s2_d[c]) for c in COSMOS}
    st1 = full_stats(s1_arr, n1_dict, n2_dict, n_perm=10000, seed=seed + 2)
    st2 = full_stats(s2_arr, n1_dict, n2_dict, n_perm=10000, seed=seed + 3)
    print(f"\n[chi=2 static RTN | M={M}/cosmo | elapsed={time.time()-t1:.2f}s]", flush=True)
    for mname, st in [("S1/ln(2)", st1), ("S2/ln(2)", st2)]:
        print(f"  {mname:11s} | raw: Mink={st['raw_mean']['minkowski']:.3f} Mat={st['raw_mean']['matter']:.3f} Rad={st['raw_mean']['radiation']:.3f} "
              f"| mono_raw={st['mono_raw']} mono_resid={st['mono_resid']}", flush=True)
        for pair in ["Rad-Mink", "Mat-Mink", "Mat-Rad"]:
            p = st[pair]
            print(f"     {pair:8s}: t={p['t']:+6.3f}  p_welch={p['p_welch']:.3e}  p_perm={p['p_perm']:.3e}  "
                  f"Bonf={p['bonf_sig']}  5sig={p['five_sigma']}", flush=True)

    return {"N_sub": N_sub, "N_bdry": N_bdry, "M": M, "min_cut": st_mc, "chi2_S1": st1, "chi2_S2": st2}


def main():
    out = {}
    out["N16_chi2_brickwork"] = run_n16_chi2_brickwork(per_bin=20, seed=202613)
    out["N16_high_power_M400"] = run_high_power_mincut_and_chi2(per_bin=80, seed=202699)
    with open("w20_a7_enhB_n16_power_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved w20_a7_enhB_n16_power_results.json", flush=True)


if __name__ == "__main__":
    main()
