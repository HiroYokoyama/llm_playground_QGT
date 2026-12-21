"""
Wave 20 Agent 7 — Enhancement B: Dynamical Haar-Brickwork Depth d in {0, 1, 2, 4}
Layers of local 2-site Haar-random unitary gates along causal Hasse links at chi=2, 3.
Exact link-density matching + joint (n1, n2) OLS residualization + Welch & perm tests.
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


def run_brickwork_suite(N_sub, N_bdry, link_bins, per_bin, chi, depths, seed=202610):
    M = len(link_bins) * per_bin
    print(f"\n{'='*78}", flush=True)
    print(f"ENHANCEMENT B: N_sub={N_sub}, chi={chi}, exact link bins={link_bins}, M={M}/cosmo, depths={depths}", flush=True)
    print(f"{'='*78}", flush=True)
    t0 = time.time()
    ens = generate_exact_link_matched_ensemble(N_sub, N_bdry, link_bins, per_bin, H0_tau=0.85, seed=seed)
    print(f"Generated exact link-matched ensemble in {time.time()-t0:.2f}s", flush=True)

    n1_dict = {c: np.array([x["n1"] for x in ens[c]]) for c in COSMOS}
    n2_dict = {c: np.array([x["n2"] for x in ens[c]]) for c in COSMOS}
    print("Link-count check (exact-matched):",
          " | ".join(f"{c[:4]} n1={n1_dict[c].mean():.3f}±{n1_dict[c].std():.3f}, n2={n2_dict[c].mean():.3f}" for c in COSMOS),
          flush=True)

    bdry_nodes = list(range(N_bdry // 2)) + list(range(N_sub - N_bdry // 2, N_sub))
    half = N_sub // 2
    ln_chi = np.log(chi)
    out = {"N_sub": N_sub, "N_bdry": N_bdry, "chi": chi, "M": M, "depth_results": {}}

    # Initialize S1/S2 containers for every depth
    max_d = max(depths)
    s1_by_d = {d: {c: [] for c in COSMOS} for d in depths}
    s2_by_d = {d: {c: [] for c in COSMOS} for d in depths}
    kept_n1_0 = {c: [] for c in COSMOS}
    kept_n2_0 = {c: [] for c in COSMOS}

    # d=0 static Bridge 4 RTN baseline
    if 0 in depths:
        t1 = time.time()
        rng0 = np.random.default_rng(seed + 1000)
        for c in COSMOS:
            for item in ens[c]:
                psi0, _, _ = greedy_contract_rtn(item["edges"], N_sub, bdry_nodes, chi, rng0, max_open_legs=12)
                if psi0 is None:
                    continue
                s1, s2 = bipartition_entropies(psi0, N_bdry // 2, chi)
                s1_by_d[0][c].append(s1 / ln_chi)
                s2_by_d[0][c].append(s2 / ln_chi)
                kept_n1_0[c].append(item["n1"])
                kept_n2_0[c].append(item["n2"])
        print(f"  [d=0 static RTN] computed in {time.time()-t1:.2f}s", flush=True)

    # d >= 1 causal Haar-brickwork evolution along Hasse links in conformal-time order
    dyn_depths = sorted(d for d in depths if d >= 1)
    if dyn_depths:
        t2 = time.time()
        rng_bw = np.random.default_rng(seed + 2000)
        dim_gate = chi * chi
        for c in COSMOS:
            tc = time.time()
            for item in ens[c]:
                edges = item["edges"]  # already sorted in causal (eta_u, eta_v) order
                psi = np.zeros((chi,) * N_sub, dtype=np.complex128)
                psi[(0,) * N_sub] = 1.0
                for layer in range(1, max_d + 1):
                    for (u, v) in edges:
                        g = haar_unitary(dim_gate, rng_bw)
                        psi = apply_2site_gate(psi, g, u, v, N_sub, chi)
                    if layer in dyn_depths:
                        s1, s2 = bipartition_entropies(psi, half, chi)
                        s1_by_d[layer][c].append(s1 / ln_chi)
                        s2_by_d[layer][c].append(s2 / ln_chi)
            print(f"  [d=1..{max_d} Haar-BW] {c:10s} done in {time.time()-tc:.2f}s", flush=True)
        print(f"  [d=1..{max_d} Haar-BW] total {time.time()-t2:.2f}s", flush=True)

    # Compute full stats for every depth
    for d in depths:
        s1_arr = {c: np.array(s1_by_d[d][c]) for c in COSMOS}
        s2_arr = {c: np.array(s2_by_d[d][c]) for c in COSMOS}
        kn1 = {c: np.array(kept_n1_0[c]) for c in COSMOS} if d == 0 else n1_dict
        kn2 = {c: np.array(kept_n2_0[c]) for c in COSMOS} if d == 0 else n2_dict
        st1 = full_stats(s1_arr, kn1, kn2, n_perm=10000, seed=seed + 30 * d + 1)
        st2 = full_stats(s2_arr, kn1, kn2, n_perm=10000, seed=seed + 30 * d + 2)
        out["depth_results"][str(d)] = {"S1_over_ln_chi": st1, "S2_over_ln_chi": st2}
        tag = "static RTN" if d == 0 else f"Haar-BW d={d}"
        print(f"\n[{tag:12s} | chi={chi}, N_sub={N_sub}]", flush=True)
        for mname, st in [("S1/ln(chi)", st1), ("S2/ln(chi)", st2)]:
            print(f"  {mname:11s} | raw: Mink={st['raw_mean']['minkowski']:.3f} Mat={st['raw_mean']['matter']:.3f} Rad={st['raw_mean']['radiation']:.3f} "
                  f"| mono_raw={st['mono_raw']} mono_resid={st['mono_resid']} | corr=({st['corr_n1']:+.1e},{st['corr_n2']:+.1e})", flush=True)
            for pair in ["Rad-Mink", "Mat-Mink", "Mat-Rad"]:
                p = st[pair]
                print(f"     {pair:8s}: t={p['t']:+6.3f}  p_welch={p['p_welch']:.3e}  p_perm={p['p_perm']:.3e}  "
                      f"Bonf={p['bonf_sig']}  5sig={p['five_sigma']}", flush=True)
    return out


def main():
    results = {}
    # 1. N_sub=12, chi=2, M=120/cosmo, d in {0, 1, 2, 4}
    results["N12_chi2"] = run_brickwork_suite(
        N_sub=12, N_bdry=6, link_bins=[5, 6, 7, 8, 9], per_bin=24,
        chi=2, depths=[0, 1, 2, 4], seed=202611
    )
    # 2. N_sub=12, chi=3, M=80/cosmo, d in {0, 1, 2, 4}
    results["N12_chi3"] = run_brickwork_suite(
        N_sub=12, N_bdry=6, link_bins=[5, 6, 7, 8, 9], per_bin=16,
        chi=3, depths=[0, 1, 2, 4], seed=202612
    )
    # 3. N_sub=16, chi=2, M=100/cosmo, d in {0, 1, 2, 4}
    results["N16_chi2"] = run_brickwork_suite(
        N_sub=16, N_bdry=8, link_bins=[9, 10, 11, 12, 13], per_bin=20,
        chi=2, depths=[0, 1, 2, 4], seed=202613
    )
    with open("w20_a7_enhB_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved w20_a7_enhB_results.json", flush=True)


if __name__ == "__main__":
    main()
