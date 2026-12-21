#!/usr/bin/env python3
"""
Wave 19 Agent 9 (Run 2): Non-degenerate N_sub=16, N_bdry=8, chi=2 Haar RTN
on connected causal-set subgraphs extracted from 4D Matter-FLRW, Radiation-FLRW,
and Minkowski causal diamonds with tight link-count matching.

Fixes the N_bdry=6 identity I_22_adj == S_2 by moving to N_bdry=8 (dim=256),
making both I_22_adj and I_3 genuinely independent holographic observables.
Also uses exact 4D causal-diamond sprinkling at N_sub=16 (with minimum
connectivity requirement) so subgraphs have rich link density.
"""
import json
import time
from itertools import combinations
import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from wave19_bridge4_flrw_rtn import (
    sample_flrw_diamond,
    causal_and_bd4,
    contract_haar_rtn,
    ee_from_psi,
    graph_mincut,
    ols_residualize,
    pairwise_stats,
)


def extract_connected_flrw_subposet(rng, eta, xyz, C, N_sub=16, N_bdry=8, target_n1=None, tol=None):
    """
    Extract a stratified boundary+bulk causal-set subgraph of size N_sub from
    a parent diamond (sorted in conformal time). If target_n1 and tol are given,
    rejection-sample subposet choices within the same diamond to tightly match
    link count n1 (no geometry bias introduced since we only condition on n1).
    """
    N = len(eta)
    h = N_bdry // 2
    k_end = max(h, int(0.18 * N))
    early_pool = np.arange(0, k_end)
    late_pool = np.arange(N - k_end, N)
    bulk_pool = np.arange(k_end, N - k_end)

    max_tries = 25 if target_n1 is not None else 1
    best = None
    best_diff = 1e9
    for _ in range(max_tries):
        idx_early = rng.choice(early_pool, size=h, replace=False)
        idx_late = rng.choice(late_pool, size=h, replace=False)
        idx_bulk = rng.choice(bulk_pool, size=N_sub - N_bdry, replace=False)
        sel = np.sort(np.concatenate([idx_early, idx_bulk, idx_late]))

        C_sub = C[np.ix_(sel, sel)]
        Ci = C_sub.astype(np.int32)
        K = Ci @ Ci
        L_sub = C_sub & (K == 0)
        sn1 = int(np.sum(L_sub))
        sn2 = int(np.sum(C_sub & (K == 1)))
        if target_n1 is None:
            bdry_idx = list(range(h)) + list(range(N_sub - h, N_sub))
            return C_sub, L_sub, sn1, sn2, bdry_idx
        diff = abs(sn1 - target_n1)
        if diff < best_diff:
            best_diff = diff
            best = (C_sub, L_sub, sn1, sn2)
        if tol is not None and diff <= tol:
            break

    C_sub, L_sub, sn1, sn2 = best
    bdry_idx = list(range(h)) + list(range(N_sub - h, N_sub))
    return C_sub, L_sub, sn1, sn2, bdry_idx


def compute_rtn_observables_n8(psi, L_sub, bdry_idx, chi=2):
    """
    Exact entanglement observables for N_bdry=8 pure state:
    - S_1: mean 1-site EE
    - S_2: mean adjacent 2-site EE
    - I_22_adj: mean I(A:B) for adjacent disjoint 2-site intervals (NON-degenerate: S_2+S_2-S_4!)
    - I_3: mean tripartite info I_3(A:B:C) for 3 disjoint adjacent 2-site intervals
           (union size 6 < 8, genuinely nontrivial!)
    - RT_slope, RT_R2: OLS regression of S(A) vs exact graph min-cut over all 127
      inequivalent proper bipartitions (sizes 1, 2, 3, and half of 4).
    """
    n_bdry = len(bdry_idx)
    adj = (L_sub | L_sub.T).astype(np.int32)

    S_map = {}
    cuts = []
    entropies = []
    for k in range(1, n_bdry // 2 + 1):
        for comb in combinations(range(n_bdry), k):
            s_val = ee_from_psi(psi, comb, chi, n_bdry)
            S_map[comb] = s_val
            comp = tuple(i for i in range(n_bdry) if i not in comb)
            S_map[comp] = s_val
            if k < n_bdry // 2 or 0 in comb:
                c_val = graph_mincut(adj, bdry_idx, comb)
                cuts.append(c_val)
                entropies.append(s_val)

    S_1 = float(np.mean([S_map[(i,)] for i in range(n_bdry)]))
    S_2 = float(np.mean([S_map[tuple(sorted((i, (i + 1) % n_bdry)))] for i in range(n_bdry)]))

    i22_vals = []
    for i in range(n_bdry):
        A = tuple(sorted((i, (i + 1) % n_bdry)))
        B = tuple(sorted(((i + 2) % n_bdry, (i + 3) % n_bdry)))
        AB = tuple(sorted(A + B))
        i22_vals.append(S_map[A] + S_map[B] - S_map[AB])
    I_22_adj = float(np.mean(i22_vals))

    i3_vals = []
    for i in range(n_bdry):
        A = tuple(sorted((i, (i + 1) % n_bdry)))
        B = tuple(sorted(((i + 2) % n_bdry, (i + 3) % n_bdry)))
        C = tuple(sorted(((i + 4) % n_bdry, (i + 5) % n_bdry)))
        AB = tuple(sorted(A + B))
        AC = tuple(sorted(A + C))
        BC = tuple(sorted(B + C))
        ABC = tuple(sorted(A + B + C))
        i3_vals.append(
            S_map[A] + S_map[B] + S_map[C]
            - S_map[AB] - S_map[AC] - S_map[BC]
            + S_map[ABC]
        )
    I_3 = float(np.mean(i3_vals))

    cuts = np.asarray(cuts, dtype=float)
    entropies = np.asarray(entropies, dtype=float)
    if np.std(cuts) < 1e-12:
        rt_slope, rt_r2 = 0.0, 0.0
    else:
        res = stats.linregress(cuts, entropies)
        rt_slope = float(res.slope)
        rt_r2 = float(res.rvalue ** 2)

    return {
        'S_1': S_1,
        'S_2': S_2,
        'I_22_adj': I_22_adj,
        'I_3': I_3,
        'RT_slope': rt_slope,
        'RT_R2': rt_r2,
    }


def run_regime(rng, H0_tau, M=80, N_parent=400, N_sub=16, N_bdry=8, target_n1=22, tol=2):
    geoms = ['minkowski', 'matter', 'radiation']
    obs_names = ['S_1', 'S_2', 'I_22_adj', 'I_3', 'RT_slope', 'RT_R2']
    data = {g: {
        'parent_n1': [], 'parent_n2': [], 'parent_bd4': [],
        'sub_n1': [], 'sub_n2': [],
        **{k: [] for k in obs_names},
    } for g in geoms}

    print(f"\n=== Regime H0*tau={H0_tau:.2f} | N_parent={N_parent}, N_sub={N_sub}, "
          f"N_bdry={N_bdry}, chi=2, M={M}/geom, target_n1={target_n1}+/-{tol} ===")

    for g in geoms:
        tg = time.time()
        count = 0
        while count < M:
            eta, xyz, R0 = sample_flrw_diamond(rng, N_parent, g, tau=1.0, H0_tau=H0_tau)
            C, L, pn1, pn2, pn3, pn4, pbd4 = causal_and_bd4(eta, xyz)
            _, L_sub, sn1, sn2, bdry_idx = extract_connected_flrw_subposet(
                rng, eta, xyz, C, N_sub=N_sub, N_bdry=N_bdry,
                target_n1=target_n1, tol=tol
            )
            psi = contract_haar_rtn(rng, L_sub, bdry_idx, chi=2)
            if psi is None:
                continue
            obs = compute_rtn_observables_n8(psi, L_sub, bdry_idx, chi=2)
            data[g]['parent_n1'].append(pn1)
            data[g]['parent_n2'].append(pn2)
            data[g]['parent_bd4'].append(pbd4)
            data[g]['sub_n1'].append(sn1)
            data[g]['sub_n2'].append(sn2)
            for k in obs_names:
                data[g][k].append(obs[k])
            count += 1
        print(f"  [{g:9s}] M={M} in {time.time()-tg:.2f}s | "
              f"sub_n1={np.mean(data[g]['sub_n1']):.2f}+/-{np.std(data[g]['sub_n1']):.2f}, "
              f"sub_n2={np.mean(data[g]['sub_n2']):.2f}+/-{np.std(data[g]['sub_n2']):.2f}, "
              f"BD4={np.mean(data[g]['parent_bd4']):.1f}+/-{np.std(data[g]['parent_bd4']):.1f}")

    pairs = [('matter', 'minkowski'), ('matter', 'radiation'), ('radiation', 'minkowski')]
    alpha_bonf = 0.05 / (len(obs_names) * len(pairs))
    out = {'H0_tau': H0_tau, 'means': {}, 'bd4_baseline': {}, 'rtn_tests': {}}

    for g in geoms:
        out['means'][g] = {
            'sub_n1_mean': float(np.mean(data[g]['sub_n1'])),
            'sub_n1_std': float(np.std(data[g]['sub_n1'], ddof=1)),
            'sub_n2_mean': float(np.mean(data[g]['sub_n2'])),
            'parent_bd4_mean': float(np.mean(data[g]['parent_bd4'])),
            'parent_bd4_std': float(np.std(data[g]['parent_bd4'], ddof=1)),
            **{k: {'mean': float(np.mean(data[g][k])), 'std': float(np.std(data[g][k], ddof=1))}
               for k in obs_names}
        }

    print(f"\n  [4D BD Baseline, N_parent={N_parent}]")
    for g1, g2 in pairs:
        key = f"{g1}_vs_{g2}"
        st = pairwise_stats(
            np.array(data[g1]['parent_bd4'], float), np.array(data[g2]['parent_bd4'], float),
            np.array(data[g1]['parent_n1'], float), np.array(data[g2]['parent_n1'], float),
            np.array(data[g1]['parent_n2'], float), np.array(data[g2]['parent_n2'], float),
        )
        out['bd4_baseline'][key] = st
        print(f"    {key:22s}: d={st['d_raw']:+.3f} | raw t={st['t_raw']:+.2f} (p={st['p_raw']:.2e}) | "
              f"n1-res t={st['t_n1']:+.2f} (p={st['p_n1']:.2e})")

    print(f"\n  [Bridge 4 Haar RTN, N_sub={N_sub}, N_bdry={N_bdry}, chi=2, Bonf alpha={alpha_bonf:.4e}]")
    for g1, g2 in pairs:
        key = f"{g1}_vs_{g2}"
        out['rtn_tests'][key] = {}
        print(f"  Pair: {key}")
        for obs in obs_names:
            st = pairwise_stats(
                np.array(data[g1][obs], float), np.array(data[g2][obs], float),
                np.array(data[g1]['sub_n1'], float), np.array(data[g2]['sub_n1'], float),
                np.array(data[g1]['sub_n2'], float), np.array(data[g2]['sub_n2'], float),
            )
            out['rtn_tests'][key][obs] = st
            flag = ""
            if st['p_n12'] < alpha_bonf:
                flag = " ***BONF(n12)***"
            elif st['p_n1'] < alpha_bonf:
                flag = " **BONF(n1)**"
            elif st['p_n1'] < 0.05 or st['p_n12'] < 0.05:
                flag = " *nom*"
            print(f"    {obs:9s}: m1={st['m1']:+.4f} m2={st['m2']:+.4f} | "
                  f"raw t={st['t_raw']:+.2f} (p={st['p_raw']:.2e}) | "
                  f"n1-res t={st['t_n1']:+.2f} (p={st['p_n1']:.2e}) | "
                  f"n12-res t={st['t_n12']:+.2f} (p={st['p_n12']:.2e}){flag}")
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261222)
    results = {}
    for h0 in [0.75, 0.85]:
        results[f"H0tau_{h0:.2f}"] = run_regime(
            rng, H0_tau=h0, M=80, N_parent=400, N_sub=16, N_bdry=8,
            target_n1=22, tol=2
        )
    out_path = "wave19_bridge4_flrw_n16_chi2_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}. Total elapsed: {time.time()-t0:.2f}s")


if __name__ == '__main__':
    main()
