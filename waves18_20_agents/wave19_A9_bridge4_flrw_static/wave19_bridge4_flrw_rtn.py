#!/usr/bin/env python3
"""
Wave 19 Agent 9: Static Link-Matched Bridge 4 Haar RTN on Non-Vacuum
Matter-FLRW & Radiation-FLRW vs Minkowski 4D Causal Sets.

Pure local Python (numpy / scipy only). No network calls.
Computes exact Haar RTN contractions on N_sub=12 (N_bdry=6) causal-set link graphs
extracted cleanly from 4D FLRW causal diamonds (tau=1.0, H0*tau=f=0.75) for
chi=2 and chi=3 with M=80 realizations per geometry, alongside exact 4D BD
scalar curvature baseline on the same parent diamonds (N_parent=400).
"""
import json
import time
from collections import deque
import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow


# ---------------------------------------------------------------------------
# 1. Exact 4D FLRW Causal Diamond Sprinkling
# ---------------------------------------------------------------------------
def sample_flrw_diamond(rng, N, geom, tau=1.0, H0_tau=0.75):
    if geom == 'minkowski':
        eta_minus, eta_plus = 0.0, tau
        def a_of_eta(e):
            return np.ones_like(e)
        R0 = 0.0
    elif geom == 'matter':
        # Einstein-de Sitter dust (w=0): a(t)=(t/t0)^(2/3), H0=2/(3*t0), R0=3*H0^2
        t0 = 2.0 * tau / (3.0 * H0_tau)
        t_minus = t0 - 0.5 * tau
        t_plus = t0 + 0.5 * tau
        if t_minus <= 0.0:
            raise ValueError(f"Matter t_minus <= 0: {t_minus}")
        eta_minus = 3.0 * (t0 ** (2.0 / 3.0)) * (t_minus ** (1.0 / 3.0))
        eta_plus = 3.0 * (t0 ** (2.0 / 3.0)) * (t_plus ** (1.0 / 3.0))
        def a_of_eta(e):
            return (e / (3.0 * t0)) ** 2
        R0 = 3.0 * (H0_tau / tau) ** 2
    elif geom == 'radiation':
        # Radiation-dominated (w=1/3): a(t)=(t/t0)^(1/2), H0=1/(2*t0), R0=0 identically
        t0 = tau / (2.0 * H0_tau)
        t_minus = t0 - 0.5 * tau
        t_plus = t0 + 0.5 * tau
        if t_minus <= 0.0:
            raise ValueError(f"Radiation t_minus <= 0: {t_minus}")
        eta_minus = 2.0 * (t0 ** 0.5) * (t_minus ** 0.5)
        eta_plus = 2.0 * (t0 ** 0.5) * (t_plus ** 0.5)
        def a_of_eta(e):
            return e / (2.0 * t0)
        R0 = 0.0
    else:
        raise ValueError(f"Unknown geometry: {geom}")

    grid = np.linspace(eta_minus, eta_plus, 4096)
    r_max_grid = np.minimum(grid - eta_minus, eta_plus - grid)
    pdf = (a_of_eta(grid) ** 4) * (r_max_grid ** 3)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]

    eta = np.interp(rng.random(N), cdf, grid)
    r_max = np.minimum(eta - eta_minus, eta_plus - eta)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))

    vec = rng.normal(size=(N, 3))
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    xyz = (vec / norms) * r[:, None]

    order = np.argsort(eta)
    return eta[order], xyz[order], R0


def causal_and_bd4(eta, xyz):
    dt = eta[None, :] - eta[:, None]
    diff = xyz[None, :, :] - xyz[:, None, :]
    dr2 = np.sum(diff * diff, axis=2)
    C = (dt > 0.0) & (dt * dt > dr2)
    Ci = C.astype(np.int32)
    K = Ci @ Ci
    N = C.shape[0]
    L = C & (K == 0)
    n1 = int(np.sum(L))
    n2 = int(np.sum(C & (K == 1)))
    n3 = int(np.sum(C & (K == 2)))
    n4 = int(np.sum(C & (K == 3)))
    bd4 = N - n1 + 9 * n2 - 16 * n3 + 8 * n4
    return C, L, n1, n2, n3, n4, bd4


def extract_subposet(rng, eta, xyz, C, N_sub=12, N_bdry=6):
    """
    Extract a stratified boundary+bulk causal-set subgraph of size N_sub
    from the parent diamond (ordered in conformal time).
    - Earliest N_bdry//2 and latest N_bdry//2 sampled from the bottom/top 20%
      of the diamond (boundary regions).
    - Remaining N_sub - N_bdry sampled uniformly from the interior (bulk).
    Returns induced causal matrix, link matrix (transitive reduction),
    sub_n1, sub_n2, and boundary indices (always [0,1,2, N_sub-3,N_sub-2,N_sub-1]).
    """
    N = len(eta)
    k_end = max(N_bdry // 2, int(0.15 * N))
    early_pool = np.arange(0, k_end)
    late_pool = np.arange(N - k_end, N)
    bulk_pool = np.arange(k_end, N - k_end)

    h = N_bdry // 2
    idx_early = rng.choice(early_pool, size=h, replace=False)
    idx_late = rng.choice(late_pool, size=h, replace=False)
    idx_bulk = rng.choice(bulk_pool, size=N_sub - N_bdry, replace=False)
    sel = np.sort(np.concatenate([idx_early, idx_bulk, idx_late]))

    C_sub = C[np.ix_(sel, sel)]
    Ci = C_sub.astype(np.int32)
    K = Ci @ Ci
    L_sub = C_sub & (K == 0)
    sub_n1 = int(np.sum(L_sub))
    sub_n2 = int(np.sum(C_sub & (K == 1)))
    bdry_idx = list(range(h)) + list(range(N_sub - h, N_sub))
    return C_sub, L_sub, sub_n1, sub_n2, bdry_idx


# ---------------------------------------------------------------------------
# 2. Exact Haar Random Tensor Network (Bridge 4) Contraction
# ---------------------------------------------------------------------------
def contract_haar_rtn(rng, L_sub, bdry_idx, chi):
    """
    Build and EXACTLY contract a Haar-random tensor network on the undirected
    link graph of L_sub with bond dimension chi and open boundary legs at bdry_idx.
    Returns exact normalized boundary pure state psi of shape (chi,)*N_bdry.
    """
    N = L_sub.shape[0]
    A = (L_sub | L_sub.T).astype(np.int32)
    bdry_set = set(bdry_idx)
    bdry_pos = {v: i for i, v in enumerate(bdry_idx)}

    # Assign unique integer label to each edge (u < v)
    edges = []
    vertex_labels = [[] for _ in range(N)]
    edge_id = 0
    for u in range(N):
        for v in range(u + 1, N):
            if A[u, v]:
                edges.append((u, v))
                vertex_labels[u].append(edge_id)
                vertex_labels[v].append(edge_id)
                edge_id += 1

    # Boundary open legs get labels edge_id .. edge_id + N_bdry - 1
    bdry_labels = {}
    for i, v in enumerate(bdry_idx):
        lbl = edge_id + i
        bdry_labels[v] = lbl
        vertex_labels[v].append(lbl)

    # Create Haar-random tensors (normalized complex Gaussian)
    tensors = []
    for v in range(N):
        lbls = vertex_labels[v]
        rank = len(lbls)
        shape = (chi,) * rank
        size = chi ** rank
        t = rng.normal(size=size) + 1j * rng.normal(size=size)
        t /= np.linalg.norm(t)
        tensors.append([t.reshape(shape), list(lbls)])

    # Greedy contraction minimizing resulting tensor rank
    while len(tensors) > 1:
        # Find pair sharing at least one label with smallest merged rank
        best = None
        best_cost = None
        n_t = len(tensors)
        for i in range(n_t):
            li = set(tensors[i][1])
            for j in range(i + 1, n_t):
                lj = set(tensors[j][1])
                shared = li & lj
                if not shared:
                    continue
                merged_rank = len(li) + len(lj) - 2 * len(shared)
                if best_cost is None or merged_rank < best_cost:
                    best_cost = merged_rank
                    best = (i, j, shared)

        if best is None:
            # Disconnected components: outer product
            t1, l1 = tensors.pop()
            t2, l2 = tensors.pop()
            out = np.tensordot(t1, t2, axes=0)
            tensors.append([out, l1 + l2])
        else:
            i, j, shared = best
            t2, l2 = tensors.pop(j)
            t1, l1 = tensors.pop(i)
            shared_list = list(shared)
            ax1 = [l1.index(x) for x in shared_list]
            ax2 = [l2.index(x) for x in shared_list]
            out = np.tensordot(t1, t2, axes=(ax1, ax2))
            new_l1 = [x for k, x in enumerate(l1) if k not in set(ax1)]
            new_l2 = [x for k, x in enumerate(l2) if k not in set(ax2)]
            # Keep intermediate tensor well-scaled to avoid underflow
            nrm = np.linalg.norm(out)
            if nrm > 0:
                out /= nrm
            tensors.append([out, new_l1 + new_l2])

    psi, lbls = tensors[0]
    target_lbls = [bdry_labels[v] for v in bdry_idx]
    perm = [lbls.index(x) for x in target_lbls]
    psi = np.transpose(psi, perm)
    nrm = np.linalg.norm(psi)
    if nrm == 0.0:
        # Degenerate zero-amplitude projection (rare); return None
        return None
    psi /= nrm
    return psi


def ee_from_psi(psi, subset, chi, n_bdry):
    """Exact von Neumann entropy (nats) of subsystem subset from pure state psi."""
    comp = [i for i in range(n_bdry) if i not in subset]
    perm = list(subset) + comp
    mat = np.transpose(psi, perm).reshape(chi ** len(subset), chi ** len(comp))
    sv = np.linalg.svd(mat, compute_uv=False)
    p = sv * sv
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)))


def graph_mincut(adj, bdry_idx, subset_pos):
    """
    Exact undirected graph min-cut between boundary nodes in subset_pos
    and the remaining boundary nodes using super-source and super-sink.
    """
    N = adj.shape[0]
    src = N
    snk = N + 1
    cap = np.zeros((N + 2, N + 2), dtype=np.int32)
    cap[:N, :N] = adj
    sub_set = set(subset_pos)
    INF = 1000
    for pos, v in enumerate(bdry_idx):
        if pos in sub_set:
            cap[src, v] = INF
        else:
            cap[v, snk] = INF
    flow = maximum_flow(csr_matrix(cap), src, snk)
    return int(flow.flow_value)


def compute_rtn_observables(psi, L_sub, bdry_idx, chi):
    n_bdry = len(bdry_idx)
    adj = (L_sub | L_sub.T).astype(np.int32)

    # All distinct proper nonempty subsets of size 1, 2, 3 (half of size 3)
    from itertools import combinations
    S_map = {}
    cuts = []
    entropies = []
    for k in range(1, n_bdry // 2 + 1):
        for comb in combinations(range(n_bdry), k):
            s_val = ee_from_psi(psi, comb, chi, n_bdry)
            S_map[comb] = s_val
            # Store complement too (pure state symmetry)
            comp = tuple(i for i in range(n_bdry) if i not in comb)
            S_map[comp] = s_val
            # Avoid double-counting bipartitions at k == n_bdry//2
            if k < n_bdry // 2 or 0 in comb:
                c_val = graph_mincut(adj, bdry_idx, comb)
                cuts.append(c_val)
                entropies.append(s_val)

    # S_1: mean single-site EE
    S_1 = float(np.mean([S_map[(i,)] for i in range(n_bdry)]))

    # S_2: mean adjacent 2-site EE
    S_2 = float(np.mean([S_map[tuple(sorted((i, (i + 1) % n_bdry)))] for i in range(n_bdry)]))

    # I_22_adj: mean mutual info between adjacent disjoint 2-site intervals
    i22_vals = []
    for i in range(n_bdry):
        A = tuple(sorted((i, (i + 1) % n_bdry)))
        B = tuple(sorted(((i + 2) % n_bdry, (i + 3) % n_bdry)))
        AB = tuple(sorted(A + B))
        i22_vals.append(S_map[A] + S_map[B] - S_map[AB])
    I_22_adj = float(np.mean(i22_vals))

    # I_3: mean tripartite info over 3 contiguous 1-site regions (union size 3 < 6)
    i3_vals = []
    for i in range(n_bdry):
        a = (i,)
        b = ((i + 1) % n_bdry,)
        c = ((i + 2) % n_bdry,)
        ab = tuple(sorted(a + b))
        ac = tuple(sorted(a + c))
        bc = tuple(sorted(b + c))
        abc = tuple(sorted(a + b + c))
        i3_vals.append(
            S_map[a] + S_map[b] + S_map[c]
            - S_map[ab] - S_map[ac] - S_map[bc]
            + S_map[abc]
        )
    I_3 = float(np.mean(i3_vals))

    # RT min-cut linear scaling: S(A) ~ slope * cut(A) + intercept
    cuts = np.asarray(cuts, dtype=float)
    entropies = np.asarray(entropies, dtype=float)
    if np.std(cuts) < 1e-12:
        rt_slope = 0.0
        rt_r2 = 0.0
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


# ---------------------------------------------------------------------------
# 3. Statistical Analysis with Strict OLS Residualization
# ---------------------------------------------------------------------------
def ols_residualize(y, X):
    """Residualize y against columns of X plus intercept via OLS."""
    n = len(y)
    A = np.column_stack([np.ones(n), X])
    beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def pairwise_stats(v1, v2, x1_n1, x2_n1, x1_n2, x2_n2):
    # Raw
    t_raw, p_raw = stats.ttest_ind(v1, v2, equal_var=False)
    _, p_mwu = stats.mannwhitneyu(v1, v2, alternative='two-sided')
    sd = np.sqrt(0.5 * (np.var(v1, ddof=1) + np.var(v2, ddof=1)))
    d_raw = float((np.mean(v1) - np.mean(v2)) / sd) if sd > 0 else 0.0

    # Link-density (n1) residualized
    y = np.concatenate([v1, v2])
    n1 = np.concatenate([x1_n1, x2_n1])
    n2 = np.concatenate([x1_n2, x2_n2])
    k = len(v1)

    r1 = ols_residualize(y, n1[:, None])
    t_n1, p_n1 = stats.ttest_ind(r1[:k], r1[k:], equal_var=False)

    # Joint (n1, n2) residualized
    r12 = ols_residualize(y, np.column_stack([n1, n2]))
    t_n12, p_n12 = stats.ttest_ind(r12[:k], r12[k:], equal_var=False)

    return {
        'm1': float(np.mean(v1)), 'sd1': float(np.std(v1, ddof=1)),
        'm2': float(np.mean(v2)), 'sd2': float(np.std(v2, ddof=1)),
        'd_raw': d_raw,
        't_raw': float(t_raw), 'p_raw': float(p_raw), 'p_mwu': float(p_mwu),
        't_n1': float(t_n1), 'p_n1': float(p_n1),
        't_n12': float(t_n12), 'p_n12': float(p_n12),
    }


def run_experiment():
    t_start = time.time()
    rng = np.random.default_rng(20261221)

    N_parent = 400
    N_sub = 12
    N_bdry = 6
    M = 80
    tau = 1.0
    H0_tau = 0.75  # f = 0.75
    geoms = ['minkowski', 'matter', 'radiation']
    chis = [2, 3]
    obs_names = ['S_1', 'S_2', 'I_22_adj', 'I_3', 'RT_slope', 'RT_R2']

    print(f"=== Wave 19 Agent 9: Bridge 4 Haar RTN on FLRW 4D Causal Sets ===")
    print(f"N_parent={N_parent}, N_sub={N_sub}, N_bdry={N_bdry}, M={M}/geom, "
          f"tau={tau}, H0*tau={H0_tau}, chis={chis}")

    data = {g: {
        'parent_n1': [], 'parent_n2': [], 'parent_bd4': [],
        'sub_n1': [], 'sub_n2': [], 'R0': [],
        'chi2': {k: [] for k in obs_names},
        'chi3': {k: [] for k in obs_names},
    } for g in geoms}

    skipped = {g: 0 for g in geoms}

    for g in geoms:
        tg = time.time()
        count = 0
        while count < M:
            eta, xyz, R0 = sample_flrw_diamond(rng, N_parent, g, tau=tau, H0_tau=H0_tau)
            C, L, pn1, pn2, pn3, pn4, pbd4 = causal_and_bd4(eta, xyz)
            C_sub, L_sub, sn1, sn2, bdry_idx = extract_subposet(rng, eta, xyz, C, N_sub=N_sub, N_bdry=N_bdry)

            # Contract chi=2 and chi=3 on the exact same causal-set graph
            psi2 = contract_haar_rtn(rng, L_sub, bdry_idx, chi=2)
            psi3 = contract_haar_rtn(rng, L_sub, bdry_idx, chi=3)
            if psi2 is None or psi3 is None:
                skipped[g] += 1
                continue

            o2 = compute_rtn_observables(psi2, L_sub, bdry_idx, chi=2)
            o3 = compute_rtn_observables(psi3, L_sub, bdry_idx, chi=3)

            data[g]['parent_n1'].append(pn1)
            data[g]['parent_n2'].append(pn2)
            data[g]['parent_bd4'].append(pbd4)
            data[g]['sub_n1'].append(sn1)
            data[g]['sub_n2'].append(sn2)
            data[g]['R0'].append(R0)
            for k in obs_names:
                data[g]['chi2'][k].append(o2[k])
                data[g]['chi3'][k].append(o3[k])
            count += 1
        print(f"  [{g:9s}] done M={M} (skipped={skipped[g]}) in {time.time()-tg:.2f}s | "
              f"parent_n1={np.mean(data[g]['parent_n1']):.1f}, "
              f"sub_n1={np.mean(data[g]['sub_n1']):.2f}+/-{np.std(data[g]['sub_n1']):.2f}, "
              f"sub_n2={np.mean(data[g]['sub_n2']):.2f}, "
              f"BD4={np.mean(data[g]['parent_bd4']):.1f}+/-{np.std(data[g]['parent_bd4']):.1f}")

    # Convert to numpy arrays
    pairs = [
        ('matter', 'minkowski'),
        ('matter', 'radiation'),
        ('radiation', 'minkowski'),
    ]

    summary = {'config': {
        'N_parent': N_parent, 'N_sub': N_sub, 'N_bdry': N_bdry,
        'M': M, 'tau': tau, 'H0_tau': H0_tau, 'chis': chis,
        'skipped': skipped, 'elapsed_s': round(time.time() - t_start, 2),
    }, 'means': {}, 'bd4_baseline': {}, 'rtn_tests': {}}

    print("\n--- Geometry Summary Means ---")
    for g in geoms:
        summary['means'][g] = {
            'R0': float(data[g]['R0'][0]),
            'parent_n1_mean': float(np.mean(data[g]['parent_n1'])),
            'parent_n1_std': float(np.std(data[g]['parent_n1'], ddof=1)),
            'parent_n2_mean': float(np.mean(data[g]['parent_n2'])),
            'parent_bd4_mean': float(np.mean(data[g]['parent_bd4'])),
            'parent_bd4_std': float(np.std(data[g]['parent_bd4'], ddof=1)),
            'sub_n1_mean': float(np.mean(data[g]['sub_n1'])),
            'sub_n1_std': float(np.std(data[g]['sub_n1'], ddof=1)),
            'sub_n2_mean': float(np.mean(data[g]['sub_n2'])),
            'sub_n2_std': float(np.std(data[g]['sub_n2'], ddof=1)),
        }
        for chi in chis:
            ck = f'chi{chi}'
            summary['means'][g][ck] = {
                k: {'mean': float(np.mean(data[g][ck][k])), 'std': float(np.std(data[g][ck][k], ddof=1))}
                for k in obs_names
            }

    print("\n--- 4D BD Scalar Curvature Baseline (Parent N_parent=400) ---")
    for g1, g2 in pairs:
        key = f"{g1}_vs_{g2}"
        st = pairwise_stats(
            np.array(data[g1]['parent_bd4'], dtype=float),
            np.array(data[g2]['parent_bd4'], dtype=float),
            np.array(data[g1]['parent_n1'], dtype=float),
            np.array(data[g2]['parent_n1'], dtype=float),
            np.array(data[g1]['parent_n2'], dtype=float),
            np.array(data[g2]['parent_n2'], dtype=float),
        )
        summary['bd4_baseline'][key] = st
        print(f"  {key:22s}: d={st['d_raw']:+.3f} | raw t={st['t_raw']:+.2f} (p={st['p_raw']:.3e}) | "
              f"n1-res t={st['t_n1']:+.2f} (p={st['p_n1']:.3e}) | "
              f"(n1,n2)-res t={st['t_n12']:+.2f} (p={st['p_n12']:.3e})")

    alpha_bonf = 0.05 / (len(obs_names) * len(pairs))
    print(f"\n--- Bridge 4 Haar RTN Results (Bonferroni alpha={alpha_bonf:.4e} per chi) ---")
    for chi in chis:
        ck = f'chi{chi}'
        summary['rtn_tests'][ck] = {}
        print(f"\n[chi = {chi}] (ln(chi)={np.log(chi):.4f})")
        for g1, g2 in pairs:
            key = f"{g1}_vs_{g2}"
            summary['rtn_tests'][ck][key] = {}
            print(f"  Pair: {key}")
            for obs in obs_names:
                st = pairwise_stats(
                    np.array(data[g1][ck][obs], dtype=float),
                    np.array(data[g2][ck][obs], dtype=float),
                    np.array(data[g1]['sub_n1'], dtype=float),
                    np.array(data[g2]['sub_n1'], dtype=float),
                    np.array(data[g1]['sub_n2'], dtype=float),
                    np.array(data[g2]['sub_n2'], dtype=float),
                )
                summary['rtn_tests'][ck][key][obs] = st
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

    out_path = "wave19_bridge4_flrw_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved results to {out_path}. Total elapsed: {time.time()-t_start:.2f}s")


if __name__ == '__main__':
    run_experiment()
