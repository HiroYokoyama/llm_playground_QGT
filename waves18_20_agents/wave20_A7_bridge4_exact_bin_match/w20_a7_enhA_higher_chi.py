"""
Wave 20 Agent 7 — Enhancement A: Higher Bond Dimension chi in {2, 3, 4}
Static Bridge 4 RTN on exact link-matched 4D FLRW causal diamonds.
Tests convergence toward the Ryu-Takayanagi large-chi min-cut limit.
"""
import json
import time
import numpy as np
from w20_a7_flrw_bridge4_common import (
    COSMOS, ALPHA_BONF, P_5SIGMA,
    generate_exact_link_matched_ensemble,
    greedy_contract_rtn, bipartition_entropies,
    full_stats,
)


def run_config(N_sub, N_bdry, link_bins, per_bin, chis, seed=2026, max_legs_by_chi=None):
    if max_legs_by_chi is None:
        max_legs_by_chi = {2: 12, 3: 9, 4: 8}
    M = len(link_bins) * per_bin
    print(f"\n{'='*78}", flush=True)
    print(f"ENHANCEMENT A: N_sub={N_sub}, N_bdry={N_bdry}, exact link bins={link_bins}, M={M}/cosmo", flush=True)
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

    # First report exact chi -> inf graph min-cut ceiling
    st_mc = full_stats(mc_dict, n1_dict, n2_dict, n_perm=10000, seed=seed + 1)
    print(f"\n[chi -> inf | exact min_cut(past|fut)] "
          f"raw: Mink={st_mc['raw_mean']['minkowski']:.3f} Mat={st_mc['raw_mean']['matter']:.3f} Rad={st_mc['raw_mean']['radiation']:.3f} "
          f"mono={st_mc['mono_resid']}", flush=True)
    for pair in ["Rad-Mink", "Mat-Mink", "Mat-Rad"]:
        p = st_mc[pair]
        print(f"   {pair:8s}: t={p['t']:+6.3f}  p_welch={p['p_welch']:.3e}  p_perm={p['p_perm']:.3e}  "
              f"Bonf={p['bonf_sig']}  5sig={p['five_sigma']}", flush=True)

    bdry_nodes = list(range(N_bdry // 2)) + list(range(N_sub - N_bdry // 2, N_sub))
    out = {"N_sub": N_sub, "N_bdry": N_bdry, "M": M, "min_cut": st_mc, "chi_results": {}}

    for chi in chis:
        t1 = time.time()
        max_open_legs = max_legs_by_chi[chi]
        rng = np.random.default_rng(seed + 100 * chi)
        S1_norm = {c: [] for c in COSMOS}
        S2_norm = {c: [] for c in COSMOS}
        kept_n1 = {c: [] for c in COSMOS}
        kept_n2 = {c: [] for c in COSMOS}
        skipped = 0
        max_peak = 0
        ln_chi = np.log(chi)

        for c in COSMOS:
            for item in ens[c]:
                # Quick initial-degree guard before tensor allocation
                deg = {}
                for u, v in item["edges"]:
                    deg[u] = deg.get(u, 0) + 1
                    deg[v] = deg.get(v, 0) + 1
                for b in bdry_nodes:
                    deg[b] = deg.get(b, 0) + 1
                if max(deg.values(), default=0) > max_open_legs:
                    skipped += 1
                    continue

                psi, _, peak = greedy_contract_rtn(
                    item["edges"], N_sub, bdry_nodes, chi, rng, max_open_legs=max_open_legs
                )
                if psi is None:
                    skipped += 1
                    continue
                max_peak = max(max_peak, peak)
                s1, s2 = bipartition_entropies(psi, N_bdry // 2, chi)
                S1_norm[c].append(s1 / ln_chi)
                S2_norm[c].append(s2 / ln_chi)
                kept_n1[c].append(item["n1"])
                kept_n2[c].append(item["n2"])

        s1_d = {c: np.array(S1_norm[c]) for c in COSMOS}
        s2_d = {c: np.array(S2_norm[c]) for c in COSMOS}
        kn1 = {c: np.array(kept_n1[c]) for c in COSMOS}
        kn2 = {c: np.array(kept_n2[c]) for c in COSMOS}
        dt = time.time() - t1

        st1 = full_stats(s1_d, kn1, kn2, n_perm=10000, seed=seed + 10 * chi + 1)
        st2 = full_stats(s2_d, kn1, kn2, n_perm=10000, seed=seed + 10 * chi + 2)
        out["chi_results"][str(chi)] = {
            "elapsed_s": round(dt, 2),
            "skipped": skipped,
            "max_open_legs_cap": max_open_legs,
            "max_peak_legs": int(max_peak),
            "n_kept": {c: len(S1_norm[c]) for c in COSMOS},
            "S1_over_ln_chi": st1,
            "S2_over_ln_chi": st2,
        }
        print(f"\n[chi={chi} | elapsed={dt:.2f}s | kept={sum(len(S1_norm[c]) for c in COSMOS)}/{3*M} | skipped={skipped} | max_peak={max_peak}/{max_open_legs}]", flush=True)
        for mname, st in [("S1/ln(chi)", st1), ("S2/ln(chi)", st2)]:
            print(f"  {mname:11s} | raw: Mink={st['raw_mean']['minkowski']:.3f} Mat={st['raw_mean']['matter']:.3f} Rad={st['raw_mean']['radiation']:.3f} "
                  f"| mono_raw={st['mono_raw']} mono_resid={st['mono_resid']} | corr(n1,n2)=({st['corr_n1']:+.1e},{st['corr_n2']:+.1e})", flush=True)
            for pair in ["Rad-Mink", "Mat-Mink", "Mat-Rad"]:
                p = st[pair]
                print(f"     {pair:8s}: t={p['t']:+6.3f}  p_welch={p['p_welch']:.3e}  p_perm={p['p_perm']:.3e}  "
                      f"Bonf={p['bonf_sig']}  5sig={p['five_sigma']}", flush=True)
    return out


def main():
    results = {}
    # 1. N_sub=12, N_bdry=6, exact links in [5,6,7,8,9], M=120/cosmo, chi=2,3,4
    results["N12_Nb6"] = run_config(
        N_sub=12, N_bdry=6, link_bins=[5, 6, 7, 8, 9], per_bin=24,
        chis=[2, 3, 4], seed=202601, max_legs_by_chi={2: 12, 3: 9, 4: 8}
    )
    # 2. N_sub=16, N_bdry=8, exact links in [9,10,11,12,13], M=100/cosmo, chi=2,3,4
    results["N16_Nb8"] = run_config(
        N_sub=16, N_bdry=8, link_bins=[9, 10, 11, 12, 13], per_bin=20,
        chis=[2, 3, 4], seed=202602, max_legs_by_chi={2: 12, 3: 8, 4: 7}
    )
    with open("w20_a7_enhA_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved w20_a7_enhA_results.json", flush=True)


if __name__ == "__main__":
    main()
