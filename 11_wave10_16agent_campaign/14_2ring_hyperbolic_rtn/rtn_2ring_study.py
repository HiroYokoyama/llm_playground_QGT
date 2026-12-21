"""
Wave 10B Agent 14: Exact 2-Ring Hyperbolic Haar Random Tensor Network (RTN) Analysis.

Geometries tested at bond dimension chi = 2:
  1. 2-ring hyperbolic RTN (N_bdy = 12): Layer 0 center (1) -> Layer 1 ring (3) -> Layer 2 ring (6) -> 12 bdy.
  2. 2-layer tree RTN (N_bdy = 12): Same radial structure, lateral ring edges removed.
  3. 1-ring hyperbolic RTN baseline (N_bdy = 10): Layer 0 center (1) -> Layer 1 ring (5) -> 10 bdy.

Exact statevector contraction and exact SVD entanglement entropy (in bits, log2)
averaged over M independent Haar-random realizations.
"""

import time
import numpy as np
from itertools import product


# ---------------------------------------------------------------------------
# Graph / RTN definition
# ---------------------------------------------------------------------------

class RTNGraph:
    def __init__(self, name, n_bdy, bulk_nodes, internal_edges, bdy_attachments, bulk_legs):
        """
        name: str
        n_bdy: int, number of boundary qubits (indexed 0 .. n_bdy - 1)
        bulk_nodes: list[str], vertex labels
        internal_edges: list[tuple[str, str]], undirected edges between bulk nodes
        bdy_attachments: dict[int, str], maps boundary qubit index -> bulk node label
        bulk_legs: dict[str, str], maps bulk leg name (e.g. 'b0', 'b1') -> bulk node label
        """
        self.name = name
        self.n_bdy = n_bdy
        self.bulk_nodes = bulk_nodes
        self.node_to_idx = {n: i for i, n in enumerate(bulk_nodes)}
        self.internal_edges = internal_edges
        self.bdy_attachments = bdy_attachments
        self.bulk_legs = bulk_legs

        # Build leg list per node: each leg is (leg_type, leg_id)
        #   ('int', edge_idx), ('bdy', bdy_idx), ('bulk', bulk_leg_name)
        self.node_legs = {n: [] for n in bulk_nodes}
        for e_idx, (u, v) in enumerate(internal_edges):
            self.node_legs[u].append(('int', e_idx))
            self.node_legs[v].append(('int', e_idx))
        for b_idx in range(n_bdy):
            self.node_legs[bdy_attachments[b_idx]].append(('bdy', b_idx))
        for bname, u in bulk_legs.items():
            self.node_legs[u].append(('bulk', bname))

    def min_cut(self, bdy_subset_A):
        """
        Exact minimal cut |gamma_A| separating boundary subset A from A^c.
        Enumerates all 2^|V_bulk| bulk vertex partitions (exact, fast for |V_bulk| <= 12).
        """
        A_set = set(bdy_subset_A)
        n_v = len(self.bulk_nodes)
        int_edge_idx = [(self.node_to_idx[u], self.node_to_idx[v]) for u, v in self.internal_edges]
        bdy_node_idx = [(self.node_to_idx[self.bdy_attachments[i]], i in A_set) for i in range(self.n_bdy)]

        best = self.n_bdy + len(self.internal_edges) + 1
        # Bitmask s: bit v == 1 means bulk vertex v is on side A
        for s in range(1 << n_v):
            cut = 0
            for u, v in int_edge_idx:
                if ((s >> u) & 1) != ((s >> v) & 1):
                    cut += 1
            if cut >= best:
                continue
            for v, in_A in bdy_node_idx:
                if bool((s >> v) & 1) != in_A:
                    cut += 1
            if cut < best:
                best = cut
        return best

    def min_cut_with_bulk(self, bdy_subset_A, bulk_leg_name, bulk_side_A=False):
        """
        Minimal cut with a bulk leg pinned to side A (if bulk_side_A=True) or side A^c (False).
        """
        A_set = set(bdy_subset_A)
        n_v = len(self.bulk_nodes)
        int_edge_idx = [(self.node_to_idx[u], self.node_to_idx[v]) for u, v in self.internal_edges]
        bdy_node_idx = [(self.node_to_idx[self.bdy_attachments[i]], i in A_set) for i in range(self.n_bdy)]
        b_node = self.node_to_idx[self.bulk_legs[bulk_leg_name]]

        best = self.n_bdy + len(self.internal_edges) + 2
        for s in range(1 << n_v):
            cut = 0
            for u, v in int_edge_idx:
                if ((s >> u) & 1) != ((s >> v) & 1):
                    cut += 1
            if cut >= best:
                continue
            for v, in_A in bdy_node_idx:
                if bool((s >> v) & 1) != in_A:
                    cut += 1
            if bool((s >> b_node) & 1) != bulk_side_A:
                cut += 1
            if cut < best:
                best = cut
        return best


def build_2ring_hyperbolic():
    """2-ring hyperbolic graph with N_bdy = 12."""
    bulk_nodes = ['T0', 'L1_0', 'L1_1', 'L1_2'] + [f'L2_{j}' for j in range(6)]
    internal_edges = []
    # Layer 0 <-> Layer 1 (radial)
    for k in range(3):
        internal_edges.append(('T0', f'L1_{k}'))
    # Layer 1 ring (lateral triangle)
    for k in range(3):
        internal_edges.append((f'L1_{k}', f'L1_{(k + 1) % 3}'))
    # Layer 1 <-> Layer 2 (radial, 2 children each)
    for j in range(6):
        internal_edges.append((f'L1_{j // 2}', f'L2_{j}'))
    # Layer 2 ring (lateral hexagon)
    for j in range(6):
        internal_edges.append((f'L2_{j}', f'L2_{(j + 1) % 6}'))
    # Boundary qubits: 2 per Layer-2 tensor
    bdy_attachments = {i: f'L2_{i // 2}' for i in range(12)}
    bulk_legs = {'b0': 'T0', 'b1': 'L1_0'}
    return RTNGraph('2-Ring Hyperbolic (N=12)', 12, bulk_nodes, internal_edges, bdy_attachments, bulk_legs)


def build_2layer_tree():
    """2-layer tree (no lateral ring edges) with N_bdy = 12."""
    bulk_nodes = ['T0', 'L1_0', 'L1_1', 'L1_2'] + [f'L2_{j}' for j in range(6)]
    internal_edges = []
    for k in range(3):
        internal_edges.append(('T0', f'L1_{k}'))
    for j in range(6):
        internal_edges.append((f'L1_{j // 2}', f'L2_{j}'))
    bdy_attachments = {i: f'L2_{i // 2}' for i in range(12)}
    bulk_legs = {'b0': 'T0', 'b1': 'L1_0'}
    return RTNGraph('2-Layer Tree (N=12)', 12, bulk_nodes, internal_edges, bdy_attachments, bulk_legs)


def build_1ring_baseline():
    """1-ring hyperbolic baseline with N_bdy = 10 (matches Wave 9)."""
    bulk_nodes = ['T0'] + [f'L1_{k}' for k in range(5)]
    internal_edges = []
    for k in range(5):
        internal_edges.append(('T0', f'L1_{k}'))
    for k in range(5):
        internal_edges.append((f'L1_{k}', f'L1_{(k + 1) % 5}'))
    bdy_attachments = {i: f'L1_{i // 2}' for i in range(10)}
    bulk_legs = {'b0': 'T0'}
    return RTNGraph('1-Ring Baseline (N=10)', 10, bulk_nodes, internal_edges, bdy_attachments, bulk_legs)


# ---------------------------------------------------------------------------
# Exact RTN sampling and contraction
# ---------------------------------------------------------------------------

def sample_haar_tensors(graph, rng, chi=2):
    """Sample independent Haar-random statevectors (normalized complex Gaussian) per node."""
    tensors = {}
    for n in graph.bulk_nodes:
        deg = len(graph.node_legs[n])
        shape = (chi,) * deg
        z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        z /= np.linalg.norm(z)
        tensors[n] = z
    return tensors


def contract_rtn(graph, tensors, open_bulk_leg=None, bulk_proj_idx=0):
    """
    Contract the RTN sequentially using greedy minimum-intermediate-size tensordot.
    - All bulk legs except `open_bulk_leg` are projected onto |bulk_proj_idx>.
    - Returns statevector reshaped as (2,) * n_out and list of leg labels.
      If open_bulk_leg is None, n_out = n_bdy, leg labels = [('bdy', 0), ..., ('bdy', n_bdy-1)].
      If open_bulk_leg is given, leg labels = [('bulk', open_bulk_leg), ('bdy', 0), ..., ('bdy', n_bdy-1)].
    """
    # Prepare list of (tensor_array, leg_list)
    active = []
    for n in graph.bulk_nodes:
        arr = tensors[n]
        legs = list(graph.node_legs[n])
        # Project closed bulk legs to |bulk_proj_idx>
        keep_axes = []
        slices = []
        new_legs = []
        for ax, leg in enumerate(legs):
            if leg[0] == 'bulk' and leg[1] != open_bulk_leg:
                slices.append(bulk_proj_idx)
            else:
                slices.append(slice(None))
                new_legs.append(leg)
        arr = arr[tuple(slices)]
        active.append((arr, new_legs))

    # Greedy contraction: always contract the pair sharing internal edges that yields smallest output ndim
    while len(active) > 1:
        best_pair = None
        best_score = (10**9, 10**9)
        for i in range(len(active)):
            legs_i = set(active[i][1])
            for j in range(i + 1, len(active)):
                legs_j = set(active[j][1])
                shared = legs_i & legs_j
                if not shared:
                    continue
                out_dim = len(legs_i) + len(legs_j) - 2 * len(shared)
                score = (out_dim, len(legs_i) + len(legs_j))
                if score < best_score:
                    best_score = score
                    best_pair = (i, j, list(shared))
        i, j, shared = best_pair
        arr_i, legs_i = active[i]
        arr_j, legs_j = active[j]
        axes_i = [legs_i.index(s) for s in shared]
        axes_j = [legs_j.index(s) for s in shared]
        new_arr = np.tensordot(arr_i, arr_j, axes=(axes_i, axes_j))
        new_legs = [l for l in legs_i if l not in shared] + [l for l in legs_j if l not in shared]
        # Remove j then i
        active.pop(j)
        active.pop(i)
        active.append((new_arr, new_legs))

    arr, legs = active[0]
    target_legs = ([('bulk', open_bulk_leg)] if open_bulk_leg is not None else []) + [('bdy', b) for b in range(graph.n_bdy)]
    perm = [legs.index(tl) for tl in target_legs]
    arr = np.transpose(arr, perm)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr


def entanglement_entropy_bits(psi_tensor, subsys_axes):
    """Exact von Neumann entropy S(A) in bits via SVD of reshaped statevector."""
    n = psi_tensor.ndim
    sub = list(subsys_axes)
    if len(sub) == 0 or len(sub) == n:
        return 0.0
    comp = [i for i in range(n) if i not in sub]
    perm = sub + comp
    dim_a = 1 << len(sub)
    dim_b = 1 << len(comp)
    mat = np.transpose(psi_tensor, perm).reshape(dim_a, dim_b)
    # Use smaller Gram matrix for speed if asymmetric
    if dim_a <= dim_b:
        vals = np.linalg.eigvalsh(mat @ mat.conj().T)
    else:
        vals = np.linalg.eigvalsh(mat.conj().T @ mat)
    vals = vals[vals > 1e-15]
    vals = vals / vals.sum()
    return float(-np.sum(vals * np.log2(vals)))


# ---------------------------------------------------------------------------
# Analysis routines
# ---------------------------------------------------------------------------

def mean_se(arr):
    arr = np.asarray(arr, dtype=float)
    m = np.mean(arr)
    se = np.std(arr, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return float(m), float(se)


def run_geometry_analysis(graph, M=40, seed=42):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n = graph.n_bdy

    # Precompute min cuts for contiguous intervals (all cyclic starts to catch non-uniformity)
    rt_contig = {}
    for L in range(1, n // 2 + 1):
        cuts = [graph.min_cut([(s + k) % n for k in range(L)]) for s in range(n)]
        rt_contig[L] = cuts

    # Sample M realizations
    all_tensors = [sample_haar_tensors(graph, rng) for _ in range(M)]
    psi_list = [contract_rtn(graph, t, open_bulk_leg=None) for t in all_tensors]

    # 1. Contiguous interval S(A)
    contig_stats = {}
    for L in range(1, n // 2 + 1):
        per_real_mean = []
        for psi in psi_list:
            s_vals = [entanglement_entropy_bits(psi, [(s + k) % n for k in range(L)]) for s in range(n)]
            per_real_mean.append(np.mean(s_vals))
        m_s, se_s = mean_se(per_real_mean)
        m_rt = float(np.mean(rt_contig[L]))
        min_rt = int(np.min(rt_contig[L]))
        max_rt = int(np.max(rt_contig[L]))
        dev = m_rt - m_s
        contig_stats[L] = {
            'S_mean': m_s, 'S_se': se_s,
            'RT_mean': m_rt, 'RT_min': min_rt, 'RT_max': max_rt,
            'deviation': dev, 'rel_dev': dev / m_rt if m_rt > 0 else 0.0
        }

    # 2. Disjoint Mutual Information I(A:B) for intervals of size k vs gap d
    mi_stats = {}
    for k in [2, 3]:
        mi_stats[k] = {}
        max_d = (n - 2 * k) // 2
        for d in range(1, max_d + 1):
            # Test all cyclic starts
            rt_vals = []
            for s in range(n):
                A = [(s + i) % n for i in range(k)]
                B = [(s + k + d + i) % n for i in range(k)]
                rt_vals.append(graph.min_cut(A) + graph.min_cut(B) - graph.min_cut(A + B))
            per_real_mi = []
            for psi in psi_list:
                mis = []
                for s in range(n):
                    A = [(s + i) % n for i in range(k)]
                    B = [(s + k + d + i) % n for i in range(k)]
                    sa = entanglement_entropy_bits(psi, A)
                    sb = entanglement_entropy_bits(psi, B)
                    sab = entanglement_entropy_bits(psi, A + B)
                    mis.append(sa + sb - sab)
                per_real_mi.append(np.mean(mis))
            m_mi, se_mi = mean_se(per_real_mi)
            mi_stats[k][d] = {
                'I_mean': m_mi, 'I_se': se_mi,
                'RT_mean': float(np.mean(rt_vals)),
                'RT_min': int(np.min(rt_vals)),
                'RT_max': int(np.max(rt_vals)),
            }

    # 3. Tripartite Mutual Information I_3(A:B:C) = I(A:B) + I(A:C) - I(A:BC)
    #    = S(A) + S(B) + S(C) - S(AB) - S(AC) - S(BC) + S(ABC)
    #    Partition boundary into 4 contiguous blocks (a, b, c, d)
    if n == 12:
        partitions = [
            ('3-3-3-3 (eq)', (3, 3, 3, 3)),
            ('2-2-2-6 (asym)', (2, 2, 2, 6)),
            ('2-3-2-5', (2, 3, 2, 5)),
        ]
    else:
        partitions = [
            ('2-2-2-4', (2, 2, 2, 4)),
            ('2-3-2-3', (2, 3, 2, 3)),
        ]
    i3_stats = {}
    for label, (la, lb, lc, ld) in partitions:
        per_real_i3 = []
        rt_i3_vals = []
        for s in range(n):
            A = [(s + i) % n for i in range(la)]
            B = [(s + la + i) % n for i in range(lb)]
            C = [(s + la + lb + i) % n for i in range(lc)]
            rt_i3 = (graph.min_cut(A) + graph.min_cut(B) + graph.min_cut(C)
                     - graph.min_cut(A + B) - graph.min_cut(A + C) - graph.min_cut(B + C)
                     + graph.min_cut(A + B + C))
            rt_i3_vals.append(rt_i3)
        for psi in psi_list:
            vals = []
            for s in range(n):
                A = [(s + i) % n for i in range(la)]
                B = [(s + la + i) % n for i in range(lb)]
                C = [(s + la + lb + i) % n for i in range(lc)]
                i3 = (entanglement_entropy_bits(psi, A)
                      + entanglement_entropy_bits(psi, B)
                      + entanglement_entropy_bits(psi, C)
                      - entanglement_entropy_bits(psi, A + B)
                      - entanglement_entropy_bits(psi, A + C)
                      - entanglement_entropy_bits(psi, B + C)
                      + entanglement_entropy_bits(psi, A + B + C))
                vals.append(i3)
            per_real_i3.append(np.mean(vals))
        m_i3, se_i3 = mean_se(per_real_i3)
        i3_stats[label] = {
            'I3_mean': m_i3, 'I3_se': se_i3,
            'RT_mean': float(np.mean(rt_i3_vals)),
        }

    # 4. Radial Subregion Duality: Coherent information I_c(R > A) = S(A) - S(RA)
    ci_stats = {}
    for bname in sorted(graph.bulk_legs.keys()):
        psi_r_list = [contract_rtn(graph, t, open_bulk_leg=bname) for t in all_tensors]
        # Note: in psi_r, axis 0 is R, axes 1..n are boundary qubits 0..n-1
        ci_by_L_avg = {}
        ci_by_L_best = {}
        # For L1_0, its direct boundary footprint is qubits {0, 1, 2, 3} (center around 1.5)
        # Check centered starts: for b1 centered around L1_0 (s chosen so interval is centered on {0,1,2,3})
        for L in range(1, n):
            # Cyclic average
            per_real_avg = []
            # Centered on footprint {0,1,2,3} (midpoint index 1.5 -> start = (2 - L//2) % n)
            # Also find best-start RT cut for reference
            best_s = max(
                range(n),
                key=lambda s: (
                    graph.min_cut_with_bulk([(s + k) % n for k in range(L)], bname, bulk_side_A=False)
                    - graph.min_cut_with_bulk([(s + k) % n for k in range(L)], bname, bulk_side_A=True)
                )
            )
            per_real_best = []
            for psi_r in psi_r_list:
                c_vals = []
                for s in range(n):
                    A_bdy = [(s + k) % n for k in range(L)]
                    A_axes = [x + 1 for x in A_bdy]
                    RA_axes = [0] + A_axes
                    ic = entanglement_entropy_bits(psi_r, A_axes) - entanglement_entropy_bits(psi_r, RA_axes)
                    c_vals.append(ic)
                per_real_avg.append(np.mean(c_vals))

                A_best = [(best_s + k) % n for k in range(L)]
                A_axes = [x + 1 for x in A_best]
                RA_axes = [0] + A_axes
                per_real_best.append(
                    entanglement_entropy_bits(psi_r, A_axes) - entanglement_entropy_bits(psi_r, RA_axes)
                )
            m_avg, se_avg = mean_se(per_real_avg)
            m_best, se_best = mean_se(per_real_best)
            # Exact RT prediction for I_c(R>A) at best_s:
            # S(A) = min(cut_0, cut_1), S(RA) = min(cut_0 + 1, cut_1) -> wait: R is on side A!
            # Actually R is attached to b_node:
            # If b_node on side A: cut(A) has +1 from b_node if closed, cut(RA) has +0 from R!
            # Better: compute min_cut_with_bulk directly
            A_best = [(best_s + k) % n for k in range(L)]
            rt_sA = min(
                graph.min_cut_with_bulk(A_best, bname, False) - 1,  # bulk leg closed so ignore it
                graph.min_cut_with_bulk(A_best, bname, True)
            )
            # Exact: for S(A) bulk leg is ignored (unpinned); for S(RA) bulk leg is pinned to side A
            rt_sA_exact = graph.min_cut(A_best)
            rt_sRA_exact = graph.min_cut_with_bulk(A_best, bname, bulk_side_A=True)
            rt_ic_best = rt_sA_exact - rt_sRA_exact

            ci_by_L_avg[L] = (m_avg, se_avg)
            ci_by_L_best[L] = (m_best, se_best, best_s, rt_ic_best)

        ci_stats[bname] = {'avg': ci_by_L_avg, 'best': ci_by_L_best}

    elapsed = time.time() - t0
    return {
        'name': graph.name,
        'n_bdy': n,
        'M': M,
        'elapsed': elapsed,
        'contig': contig_stats,
        'mi': mi_stats,
        'i3': i3_stats,
        'ci': ci_stats,
    }


def print_results(res):
    print(f"\n{'='*78}")
    print(f"GEOMETRY: {res['name']} | M = {res['M']} Haar realizations | runtime = {res['elapsed']:.2f}s")
    print(f"{'='*78}")

    print("\n[1] Contiguous Interval Entanglement Entropy S(A) vs Exact RT Min-Cut |gamma_A| (bits):")
    print(f"  {'|A|':>3} | {'RT_mean':>7} (min..max) | {'S(A) mean +/- SE':>20} | {'Delta = RT - S':>14} | {'RelDev%':>8}")
    print("  " + "-" * 68)
    for L, d in res['contig'].items():
        print(f"  {L:>3} | {d['RT_mean']:>7.3f} ({d['RT_min']}..{d['RT_max']})   | "
              f"{d['S_mean']:>8.4f} +/- {d['S_se']:.4f}  | {d['deviation']:>14.4f} | {100*d['rel_dev']:>7.2f}%")

    print("\n[2] Disjoint Interval Mutual Information I(A:B) vs Gap d (bits):")
    for k, ddict in res['mi'].items():
        print(f"  --- Interval size |A|=|B|={k} ---")
        print(f"  {'gap d':>5} | {'RT_mean':>7} (min..max) | {'I(A:B) mean +/- SE':>20}")
        for d, v in ddict.items():
            print(f"  {d:>5} | {v['RT_mean']:>7.3f} ({v['RT_min']}..{v['RT_max']})   | "
                  f"{v['I_mean']:>8.4f} +/- {v['I_se']:.4f}")

    print("\n[3] Tripartite Mutual Information I_3(A:B:C) (Monogamy test: I_3 < 0):")
    print(f"  {'Partition':>16} | {'RT_I3':>7} | {'I_3 mean +/- SE':>20}")
    for lbl, v in res['i3'].items():
        print(f"  {lbl:>16} | {v['RT_mean']:>7.3f} | {v['I3_mean']:>8.4f} +/- {v['I3_se']:.4f}")

    print("\n[4] Radial Subregion Duality: Coherent Information I_c(R > A) (bits):")
    bnames = sorted(res['ci'].keys())
    header = f"  {'|A|':>3}"
    for b in bnames:
        header += f" | {b} avg +/- SE       | {b} best +/- SE (RT)"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for L in range(1, res['n_bdy']):
        row = f"  {L:>3}"
        for b in bnames:
            ma, sea = res['ci'][b]['avg'][L]
            mb, seb, bs, rt_ic = res['ci'][b]['best'][L]
            row += f" | {ma:>+7.4f} +/- {sea:.4f} | {mb:>+7.4f} +/- {seb:.4f} ({rt_ic:+d})"
        print(row)


def main():
    M = 40
    seed = 20261221
    graphs = [
        build_2ring_hyperbolic(),
        build_2layer_tree(),
        build_1ring_baseline(),
    ]
    all_res = []
    for i, g in enumerate(graphs):
        res = run_geometry_analysis(g, M=M, seed=seed + i * 1000)
        print_results(res)
        all_res.append(res)

    # Summary of thresholds |A|_c where I_c(R>A) > 0
    print("\n" + "=" * 78)
    print("RECONSTRUCTION THRESHOLDS |A|_c (smallest |A| with I_c(R>A) > 0):")
    for res in all_res:
        print(f"  {res['name']}:")
        for b in sorted(res['ci'].keys()):
            ac_avg = next((L for L in range(1, res['n_bdy']) if res['ci'][b]['avg'][L][0] > 0), None)
            ac_best = next((L for L in range(1, res['n_bdy']) if res['ci'][b]['best'][L][0] > 0), None)
            print(f"    {b}: |A|_c (cyclic avg) = {ac_avg}, |A|_c (best-aligned) = {ac_best}")


if __name__ == '__main__':
    main()
