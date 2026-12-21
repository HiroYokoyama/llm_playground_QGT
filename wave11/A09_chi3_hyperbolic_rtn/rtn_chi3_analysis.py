#!/usr/bin/env python3
"""
Wave 11 Agent 9: Higher-Bond-Dimension chi=3 2-Ring Hyperbolic RTN Analysis.
Exact sequential tensordot contraction + exact SVD in complex64 (with complex128 precision check).
Compares chi=2 vs chi=3 on the exact 2-ring hyperbolic RTN (inner 3-ring + outer 6-ring, N_bdy=12)
and its 2-layer tree counterpart (1->3->6, N_bdy=12).
"""

import time
import json
import numpy as np


# ---------------------------------------------------------------------------
# Graph definitions (N_bdy = 12)
# ---------------------------------------------------------------------------
def build_2ring_hyperbolic():
    """
    2-ring hyperbolic RTN:
      - Layer 0 (inner 3-ring): nodes 0, 1, 2 forming a triangle.
      - Layer 1 (outer 6-ring): nodes 3, 4, 5, 6, 7, 8 forming a hexagon.
      - Radial edges: inner node i (0..2) connects to outer nodes 3+2i and 3+2i+1.
      - Boundary legs: outer node 3+j (j=0..5) owns boundary legs (2j, 2j+1).
    Total: 9 bulk tensors, 15 internal edges, 12 boundary legs.
    """
    n_bulk = 9
    edges = (
        [(0, 1), (1, 2), (2, 0)]                       # inner 3-ring
        + [(3 + i, 3 + (i + 1) % 6) for i in range(6)] # outer 6-ring
        + [(i // 2, 3 + i) for i in range(6)]          # radial edges
    )
    bdy_owner = [3 + i // 2 for i in range(12)]
    return n_bulk, edges, bdy_owner


def build_2layer_tree():
    """
    2-layer tree RTN:
      - Root: node 0
      - Layer 1: nodes 1, 2, 3 connected to root 0
      - Layer 2: nodes 4..9, each inner node i (1..3) connects to 2 outer nodes
      - Boundary legs: outer node 4+j (j=0..5) owns boundary legs (2j, 2j+1).
    Total: 10 bulk tensors, 9 internal edges, 12 boundary legs.
    """
    n_bulk = 10
    edges = (
        [(0, 1), (0, 2), (0, 3)]
        + [(1 + i // 2, 4 + i) for i in range(6)]
    )
    bdy_owner = [4 + i // 2 for i in range(12)]
    return n_bulk, edges, bdy_owner


# ---------------------------------------------------------------------------
# Exact min-cut (RT prediction)
# ---------------------------------------------------------------------------
def min_cut_exact(n_bulk, edges, bdy_owner, A_set, forced_bulk=None):
    """Exact graph min-cut by enumerating all 2^n_bulk Ising spin configurations."""
    A_set = set(A_set)
    adj = {}
    for u, v in edges:
        a, b = (u, v) if u < v else (v, u)
        adj[(a, b)] = adj.get((a, b), 0) + 1
    e_list = [(u, v, w) for (u, v), w in adj.items()]
    best = 10**9
    for mask in range(1 << n_bulk):
        if forced_bulk is not None:
            ok = True
            for node, val in forced_bulk.items():
                if ((mask >> node) & 1) != val:
                    ok = False
                    break
            if not ok:
                continue
        cut = 0
        for i, owner in enumerate(bdy_owner):
            if (1 if i in A_set else 0) != ((mask >> owner) & 1):
                cut += 1
        for u, v, w in e_list:
            if ((mask >> u) & 1) != ((mask >> v) & 1):
                cut += w
        if cut < best:
            best = cut
    return best


# ---------------------------------------------------------------------------
# Exact Haar RTN contraction
# ---------------------------------------------------------------------------
def random_haar_tensor(shape, rng, dtype=np.complex64):
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z /= np.linalg.norm(z)
    return z.astype(dtype, copy=False)


def contract_rtn(n_bulk, edges, bdy_owner, chi, rng, dtype=np.complex64, bulk_leg_node=None):
    """
    Contract a Haar-random RTN exactly via sequential tensordot.
    If bulk_leg_node is specified (e.g. 0 for L0, 3 for L1), attach an extra open
    bulk/ancilla leg 'R' of dimension chi to that node (equivalent to a maximally
    entangled ancilla R of dimension chi attached to that bulk tensor).
    Returns normalized statevector of shape (chi,)*N_bdy (or (chi,)*(N_bdy+1) with R at axis 0).
    """
    adj = [[] for _ in range(n_bulk)]
    for idx, (u, v) in enumerate(edges):
        adj[u].append((v, f"e{idx}"))
        adj[v].append((u, f"e{idx}"))
    bdy_for_node = [[] for _ in range(n_bulk)]
    for b, u in enumerate(bdy_owner):
        bdy_for_node[u].append(f"b{b}")

    tensors = []
    labels = []
    for u in range(n_bulk):
        labs = [lbl for _, lbl in adj[u]] + bdy_for_node[u]
        if bulk_leg_node is not None and u == bulk_leg_node:
            labs.append("R")
        shape = (chi,) * len(labs)
        tensors.append(random_haar_tensor(shape, rng, dtype=dtype))
        labels.append(labs)

    # Greedy contraction minimizing output rank (tie-break by smaller intermediate node degree)
    cur_t = tensors[0]
    cur_l = list(labels[0])
    remaining = set(range(1, n_bulk))
    while remaining:
        best_u = None
        best_key = (10**9, 10**9)
        for u in remaining:
            shared = set(cur_l) & set(labels[u])
            if not shared:
                continue
            new_rank = len(cur_l) + len(labels[u]) - 2 * len(shared)
            key = (new_rank, -len(shared))
            if key < best_key:
                best_key = key
                best_u = u
        if best_u is None:
            best_u = next(iter(remaining))
        u = best_u
        remaining.remove(u)
        shared = [x for x in cur_l if x in labels[u]]
        ax1 = [cur_l.index(x) for x in shared]
        ax2 = [labels[u].index(x) for x in shared]
        new_l = [x for x in cur_l if x not in shared] + [x for x in labels[u] if x not in shared]
        cur_t = np.tensordot(cur_t, tensors[u], axes=(ax1, ax2))
        cur_l = new_l

    target_labels = (["R"] if bulk_leg_node is not None else []) + [f"b{i}" for i in range(len(bdy_owner))]
    perm = [cur_l.index(lbl) for lbl in target_labels]
    psi = np.transpose(cur_t, perm).astype(dtype, copy=False)
    norm = np.linalg.norm(psi.astype(np.complex128))
    psi = (psi / norm).astype(dtype, copy=False)
    return psi


def entanglement_entropy_logchi(psi, A, chi, use_svd=True):
    """
    Compute von Neumann entanglement entropy S(A) / log2(chi) for pure state psi.
    Always transposes so the smaller subsystem is on the rows.
    """
    n = psi.ndim
    A_set = set(A)
    if len(A_set) == 0 or len(A_set) == n:
        return 0.0
    if len(A_set) <= n - len(A_set):
        rows = sorted(A_set)
        cols = [i for i in range(n) if i not in A_set]
    else:
        rows = [i for i in range(n) if i not in A_set]
        cols = sorted(A_set)
    dim_r = chi ** len(rows)
    dim_c = chi ** len(cols)
    mat = np.transpose(psi, rows + cols).reshape(dim_r, dim_c)
    if use_svd:
        s = np.linalg.svd(mat, compute_uv=False)
        p = s.astype(np.float64) ** 2
    else:
        rho = mat @ mat.conj().T
        p = np.linalg.eigvalsh(rho).astype(np.float64)
    p = p[p > 1e-18]
    p /= p.sum()
    s_bits = float(-np.sum(p * np.log2(p)))
    return s_bits / np.log2(chi)


# ---------------------------------------------------------------------------
# Main experiments
# ---------------------------------------------------------------------------
def run_precision_check():
    print("=== [0] Precision Check: complex64 vs complex128 at chi=3 (1 realization) ===")
    n_bulk, edges, bdy = build_2ring_hyperbolic()
    rng1 = np.random.default_rng(12345)
    t0 = time.perf_counter()
    psi64 = contract_rtn(n_bulk, edges, bdy, 3, rng1, dtype=np.complex64)
    t_c64 = time.perf_counter() - t0

    rng2 = np.random.default_rng(12345)
    t0 = time.perf_counter()
    psi128 = contract_rtn(n_bulk, edges, bdy, 3, rng2, dtype=np.complex128)
    t_c128 = time.perf_counter() - t0

    t0 = time.perf_counter()
    s64 = entanglement_entropy_logchi(psi64, list(range(6)), 3, use_svd=True)
    t_svd6 = time.perf_counter() - t0
    s128 = entanglement_entropy_logchi(psi128, list(range(6)), 3, use_svd=True)

    diff_s6 = abs(s64 - s128)
    max_amp_diff = float(np.max(np.abs(psi64.astype(np.complex128) - psi128)))
    print(f"  Contraction time: complex64 = {t_c64*1000:.1f} ms | complex128 = {t_c128*1000:.1f} ms")
    print(f"  SVD |A|=6 (729x729) time (complex64): {t_svd6*1000:.1f} ms")
    print(f"  Statevector size: {psi64.size} amplitudes ({psi64.nbytes/1e6:.2f} MB in complex64)")
    print(f"  max |psi64 - psi128| = {max_amp_diff:.3e}")
    print(f"  S(|A|=6)/log2(3): c64={s64:.8f}, c128={s128:.8f}, |diff|={diff_s6:.3e}")
    return {
        "t_contract_c64_ms": t_c64 * 1000,
        "t_contract_c128_ms": t_c128 * 1000,
        "t_svd_6_c64_ms": t_svd6 * 1000,
        "max_amp_diff": max_amp_diff,
        "s6_abs_diff": diff_s6,
    }


def run_rt_and_monogamy(name, n_bulk, edges, bdy, chi, M, seed, all_shifts=True):
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    # Precompute exact minimal cuts for contiguous |A|=1..6
    shifts_cont = list(range(12)) if all_shifts else [0, 1]
    rt_cont = {}
    for k in range(1, 7):
        rt_cont[k] = [min_cut_exact(n_bulk, edges, bdy, [(s + j) % 12 for j in range(k)]) for s in shifts_cont]

    s_cont = {k: [] for k in range(1, 7)}
    # Track |A|=6 split by even (|gamma|=5) vs odd (|gamma|=6)
    s6_by_gamma = {}

    # Disjoint mutual info I(A:B)/log2(chi) for |A|=|B|=2 at separation d = 0,1,2,3,4
    # A = [s, s+1], B = [s+2+d, s+3+d]
    # Note d=4 is antipodal (distance 4 on each side).
    i_ab = {d: [] for d in range(5)}
    rt_i_ab = {}
    for d in range(5):
        vals = []
        for s in shifts_cont:
            A = [(s + j) % 12 for j in range(2)]
            B = [(s + 2 + d + j) % 12 for j in range(2)]
            sa = min_cut_exact(n_bulk, edges, bdy, A)
            sb = min_cut_exact(n_bulk, edges, bdy, B)
            sab = min_cut_exact(n_bulk, edges, bdy, A + B)
            vals.append(sa + sb - sab)
        rt_i_ab[d] = float(np.mean(vals))

    i3_3333 = []
    i3_2226 = []
    # Use 4 shifts (0,1,2,3) for 3-3-3-3 and 2-2-2-6 (already captures full symmetry period 2)
    shifts_i3 = [0, 1] if chi == 3 else [0, 1, 2, 3]

    for m in range(M):
        psi = contract_rtn(n_bulk, edges, bdy, chi, rng, dtype=np.complex64)
        # Cache entropies (and their complements) within this realization to avoid duplicate eigvalsh
        cache = {}
        all_bdy = frozenset(range(12))
        def S(sub):
            key = frozenset(sub)
            if key not in cache:
                val = entanglement_entropy_logchi(psi, key, chi, use_svd=False)
                cache[key] = val
                cache[all_bdy - key] = val
            return cache[key]

        # 1. Contiguous intervals |A|=1..6
        for k in range(1, 7):
            for idx_s, s in enumerate(shifts_cont):
                val = S([(s + j) % 12 for j in range(k)])
                s_cont[k].append(val)
                if k == 6:
                    g = rt_cont[6][idx_s]
                    s6_by_gamma.setdefault(g, []).append(val)

        # 2. Disjoint mutual info |A|=|B|=2, d=0..4
        # Average over 2 shifts (even/odd) for speed at chi=3, or all shifts
        shifts_mi = [0, 1] if chi == 3 else shifts_cont
        for d in range(5):
            for s in shifts_mi:
                A = [(s + j) % 12 for j in range(2)]
                B = [(s + 2 + d + j) % 12 for j in range(2)]
                i_ab[d].append(S(A) + S(B) - S(A + B))

        # 3. I3(3-3-3-3)
        for s in shifts_i3:
            A = [(s + j) % 12 for j in range(3)]
            B = [(s + 3 + j) % 12 for j in range(3)]
            C = [(s + 6 + j) % 12 for j in range(3)]
            i3_3333.append(S(A) + S(B) + S(C) - S(A + B) - S(B + C) - S(A + C) + S(A + B + C))

        # 4. I3(2-2-2-6)
        for s in shifts_i3:
            A = [(s + j) % 12 for j in range(2)]
            B = [(s + 2 + j) % 12 for j in range(2)]
            C = [(s + 4 + j) % 12 for j in range(2)]
            i3_2226.append(S(A) + S(B) + S(C) - S(A + B) - S(B + C) - S(A + C) + S(A + B + C))

        if (m + 1) % 6 == 0 or (m + 1) == M:
            print(f"  [{name} chi={chi}] realization {m+1}/{M} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    elapsed = time.perf_counter() - t_start

    # Aggregate stats (per-realization average for SEM so shifts aren't double-counted)
    res = {
        "name": name,
        "chi": chi,
        "M": M,
        "elapsed_s": elapsed,
        "contiguous": {},
        "s6_by_gamma": {},
        "mutual_info_2_2": {},
        "i3_3333": {},
        "i3_2226": {},
    }
    n_sc = len(shifts_cont)
    for k in range(1, 7):
        arr = np.array(s_cont[k]).reshape(M, n_sc).mean(axis=1)
        g_avg = float(np.mean(rt_cont[k]))
        mean = float(arr.mean())
        sem = float(arr.std(ddof=1) / np.sqrt(M))
        deficit_abs = g_avg - mean
        deficit_pct = 100.0 * deficit_abs / g_avg
        res["contiguous"][str(k)] = {
            "gamma_avg": g_avg,
            "S_mean": mean,
            "S_sem": sem,
            "deficit_abs": deficit_abs,
            "deficit_pct": deficit_pct,
        }
    for g, vals in sorted(s6_by_gamma.items()):
        arr = np.array(vals).reshape(M, -1).mean(axis=1)
        mean = float(arr.mean())
        sem = float(arr.std(ddof=1) / np.sqrt(M))
        res["s6_by_gamma"][str(g)] = {
            "S_mean": mean,
            "S_sem": sem,
            "deficit_pct": 100.0 * (g - mean) / g,
        }
    n_smi = len([0, 1] if chi == 3 else shifts_cont)
    for d in range(5):
        arr = np.array(i_ab[d]).reshape(M, n_smi).mean(axis=1)
        res["mutual_info_2_2"][str(d)] = {
            "rt": rt_i_ab[d],
            "mean": float(arr.mean()),
            "sem": float(arr.std(ddof=1) / np.sqrt(M)),
        }
    for label, raw in [("i3_3333", i3_3333), ("i3_2226", i3_2226)]:
        arr = np.array(raw).reshape(M, len(shifts_i3)).mean(axis=1)
        res[label] = {
            "mean": float(arr.mean()),
            "sem": float(arr.std(ddof=1) / np.sqrt(M)),
        }

    print(f"Done: {name} chi={chi} M={M} in {elapsed:.2f}s")
    return res


def run_radial_subregion_duality(chi, M, seed):
    """
    Exact radial subregion duality with ancilla R of dimension d_R = chi
    maximally entangled with a bulk leg on:
      - Layer 0 (inner 3-ring): node 0
      - Layer 1 (outer 6-ring): node 3 (owns boundary legs 0, 1)
    Compute I_c(R > A) / log2(chi) = (S(A) - S(A_bar)) / log2(chi) for A = {0..k-1}, k=1..11.
    Also compute exact RT prediction: min_cut(A, R in A_bar) - min_cut(A, R in A)
    Wait: S(A)_RT = min_cut(A, bulk_R in A_bar) and S(A_bar)_RT = min_cut(A_bar, bulk_R in A_bar)
    """
    n_bulk, edges, bdy = build_2ring_hyperbolic()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    results = {}
    for layer_name, node in [("L0", 0), ("L1", 3)]:
        ic_mat = np.zeros((M, 11), dtype=np.float64)
        # Exact RT coherent info: with R as an extra open leg attached to `node`,
        # S_RT(A) = min_cut where R is fixed to A_bar side (0)
        # S_RT(A_bar) = min_cut where R is fixed to A side (1)? Wait:
        # In the cut with R attached to `node`:
        #   S(A) = min_cut(A : R U A_bar) = min over spins with R=0 (penalty +1 if spin[node]==1)
        #   S(RA) = S(A_bar) = min_cut(A_bar : R U A) = min over spins with R=0 (penalty +1 if spin[node]==1) for A_bar!
        # Let's compute both directly with an extra "boundary" leg R attached to `node`:
        edges_ext = list(edges)
        bdy_ext = list(bdy) + [node]  # index 12 is ancilla R
        rt_ic = []
        for k in range(1, 12):
            A = list(range(k))
            Abar = list(range(k, 12))
            sa = min_cut_exact(n_bulk, edges_ext, bdy_ext, A)
            sabar = min_cut_exact(n_bulk, edges_ext, bdy_ext, Abar)
            rt_ic.append(sa - sabar)

        for m in range(M):
            psi = contract_rtn(n_bulk, edges, bdy, chi, rng, dtype=np.complex64, bulk_leg_node=node)
            # Axis 0 is R, axes 1..12 are boundary legs 0..11
            for k in range(1, 12):
                A_axes = list(range(1, 1 + k))
                Abar_axes = list(range(1 + k, 13))
                sa = entanglement_entropy_logchi(psi, A_axes, chi, use_svd=False)
                sabar = entanglement_entropy_logchi(psi, Abar_axes, chi, use_svd=False)
                ic_mat[m, k - 1] = sa - sabar
            if (m + 1) % 5 == 0 or (m + 1) == M:
                print(f"  [Radial {layer_name} chi={chi}] realization {m+1}/{M} ({time.perf_counter()-t0:.1f}s)", flush=True)

        mean = ic_mat.mean(axis=0)
        sem = ic_mat.std(axis=0, ddof=1) / np.sqrt(M)
        results[layer_name] = {
            "node": node,
            "rt_ic": rt_ic,
            "ic_mean": [float(x) for x in mean],
            "ic_sem": [float(x) for x in sem],
        }

    elapsed = time.perf_counter() - t0
    print(f"Done: Radial duality chi={chi} M={M} (statevector {chi**13} amps) in {elapsed:.2f}s")
    results["elapsed_s"] = elapsed
    results["chi"] = chi
    results["M"] = M
    return results


def main():
    t_all = time.perf_counter()
    prec = run_precision_check()

    n_h, e_h, b_h = build_2ring_hyperbolic()
    n_t, e_t, b_t = build_2layer_tree()

    # Exact RT values for I3
    rt_i3_3333_h = float(np.mean([
        min_cut_exact(n_h, e_h, b_h, [(s+j)%12 for j in range(3)])
        + min_cut_exact(n_h, e_h, b_h, [(s+3+j)%12 for j in range(3)])
        + min_cut_exact(n_h, e_h, b_h, [(s+6+j)%12 for j in range(3)])
        - min_cut_exact(n_h, e_h, b_h, [(s+j)%12 for j in range(6)])
        - min_cut_exact(n_h, e_h, b_h, [(s+3+j)%12 for j in range(6)])
        - min_cut_exact(n_h, e_h, b_h, [(s+j)%12 for j in range(3)] + [(s+6+j)%12 for j in range(3)])
        + min_cut_exact(n_h, e_h, b_h, [(s+j)%12 for j in range(9)])
        for s in range(12)
    ]))
    rt_i3_2226_h = float(np.mean([
        min_cut_exact(n_h, e_h, b_h, [(s+j)%12 for j in range(2)])
        + min_cut_exact(n_h, e_h, b_h, [(s+2+j)%12 for j in range(2)])
        + min_cut_exact(n_h, e_h, b_h, [(s+4+j)%12 for j in range(2)])
        - min_cut_exact(n_h, e_h, b_h, [(s+j)%12 for j in range(4)])
        - min_cut_exact(n_h, e_h, b_h, [(s+2+j)%12 for j in range(4)])
        - min_cut_exact(n_h, e_h, b_h, [(s+j)%12 for j in range(2)] + [(s+4+j)%12 for j in range(2)])
        + min_cut_exact(n_h, e_h, b_h, [(s+j)%12 for j in range(6)])
        for s in range(12)
    ]))
    print(f"Exact RT check (2-ring hyperbolic): I3(3-3-3-3)={rt_i3_3333_h:.3f}, I3(2-2-2-6)={rt_i3_2226_h:.3f}")

    # Run RT & monogamy comparisons
    # chi=2: M=30 (all 12 shifts); chi=3: M=18 (period-2 exact graph symmetry shifts [0, 1])
    hyp_c2 = run_rt_and_monogamy("2-ring Hyperbolic", n_h, e_h, b_h, chi=2, M=30, seed=101, all_shifts=True)
    hyp_c3 = run_rt_and_monogamy("2-ring Hyperbolic", n_h, e_h, b_h, chi=3, M=18, seed=202, all_shifts=False)
    tree_c2 = run_rt_and_monogamy("2-layer Tree", n_t, e_t, b_t, chi=2, M=30, seed=303, all_shifts=True)
    tree_c3 = run_rt_and_monogamy("2-layer Tree", n_t, e_t, b_t, chi=3, M=18, seed=404, all_shifts=False)

    # Run exact radial subregion duality (d_R = chi)
    rad_c2 = run_radial_subregion_duality(chi=2, M=30, seed=505)
    rad_c3 = run_radial_subregion_duality(chi=3, M=15, seed=606)

    out = {
        "precision": prec,
        "rt_exact_hyperbolic": {"i3_3333": rt_i3_3333_h, "i3_2226": rt_i3_2226_h},
        "hyp_c2": hyp_c2,
        "hyp_c3": hyp_c3,
        "tree_c2": tree_c2,
        "tree_c3": tree_c3,
        "rad_c2": rad_c2,
        "rad_c3": rad_c3,
        "total_runtime_s": time.perf_counter() - t_all,
    }
    with open("rtn_chi3_results.json", "w") as f:
        json.dump(out, f, indent=2)

    # Print formatted summary tables
    print("\n================ TABLE 1: S(A)/log2(chi) vs |gamma_A| (2-ring Hyperbolic) ================")
    print(f"{'|A|':>3} | {'|gamma|':>7} | {'chi=2 S':>15} | {'chi=2 Def%':>10} | {'chi=3 S':>15} | {'chi=3 Def%':>10} | {'Drop (pp)':>9}")
    for k in range(1, 7):
        sk = str(k)
        c2 = hyp_c2["contiguous"][sk]
        c3 = hyp_c3["contiguous"][sk]
        drop = c2["deficit_pct"] - c3["deficit_pct"]
        print(f"{k:>3} | {c2['gamma_avg']:>7.3f} | {c2['S_mean']:.4f}+/-{c2['S_sem']:.4f} | {c2['deficit_pct']:>9.2f}% | {c3['S_mean']:.4f}+/-{c3['S_sem']:.4f} | {c3['deficit_pct']:>9.2f}% | {drop:>+9.2f}")

    print("\n--- |A|=6 Split by Minimal Cut (even shifts |gamma|=5 vs odd shifts |gamma|=6) ---")
    for g in ["5", "6"]:
        c2 = hyp_c2["s6_by_gamma"][g]
        c3 = hyp_c3["s6_by_gamma"][g]
        print(f"  |gamma|={g}: chi=2 S={c2['S_mean']:.4f}+/-{c2['S_sem']:.4f} (def {c2['deficit_pct']:.2f}%) | chi=3 S={c3['S_mean']:.4f}+/-{c3['S_sem']:.4f} (def {c3['deficit_pct']:.2f}%) | drop {c2['deficit_pct']-c3['deficit_pct']:+.2f} pp")

    print("\n================ TABLE 2: Disjoint Mutual Information I(A:B)/log2(chi) (|A|=|B|=2) ================")
    print(f"{'d':>3} | {'RT I(A:B)':>9} | {'Hyp chi=2':>16} | {'Hyp chi=3':>16} | {'Tree chi=2':>16} | {'Tree chi=3':>16}")
    for d in range(5):
        sd = str(d)
        hc2 = hyp_c2["mutual_info_2_2"][sd]
        hc3 = hyp_c3["mutual_info_2_2"][sd]
        tc2 = tree_c2["mutual_info_2_2"][sd]
        tc3 = tree_c3["mutual_info_2_2"][sd]
        print(f"{d:>3} | {hc2['rt']:>9.3f} | {hc2['mean']:.4f}+/-{hc2['sem']:.4f} | {hc3['mean']:.4f}+/-{hc3['sem']:.4f} | {tc2['mean']:.4f}+/-{tc2['sem']:.4f} | {tc3['mean']:.4f}+/-{tc3['sem']:.4f}")

    print("\n================ TABLE 3: Tripartite Mutual Information I_3(A:B:C)/log2(chi) ================")
    for key, label, rt_val in [("i3_3333", "3-3-3-3", rt_i3_3333_h), ("i3_2226", "2-2-2-6", rt_i3_2226_h)]:
        hc2 = hyp_c2[key]
        hc3 = hyp_c3[key]
        tc2 = tree_c2[key]
        tc3 = tree_c3[key]
        print(f"Partition {label} (Exact RT Hyp = {rt_val:.3f}):")
        print(f"  Hyp  chi=2: {hc2['mean']:+.4f} +/- {hc2['sem']:.4f} ({abs(hc2['mean'])/hc2['sem']:.1f} sigma) | Ratio to RT: {hc2['mean']/rt_val*100:.1f}%")
        print(f"  Hyp  chi=3: {hc3['mean']:+.4f} +/- {hc3['sem']:.4f} ({abs(hc3['mean'])/hc3['sem']:.1f} sigma) | Ratio to RT: {hc3['mean']/rt_val*100:.1f}%")
        print(f"  Tree chi=2: {tc2['mean']:+.4f} +/- {tc2['sem']:.4f} | Hyp/Tree ratio: {abs(hc2['mean']/tc2['mean']):.1f}x")
        print(f"  Tree chi=3: {tc3['mean']:+.4f} +/- {tc3['sem']:.4f} | Hyp/Tree ratio: {abs(hc3['mean']/tc3['mean']):.1f}x")

    print("\n================ TABLE 4: Exact Radial Subregion Duality I_c(R>A)/log2(chi) (d_R = chi) ================")
    print(f"{'|A|':>3} | {'RT L1':>5} | {'RT L0':>5} | {'L1 chi=2':>16} | {'L0 chi=2':>16} | {'L1 chi=3':>16} | {'L0 chi=3':>16}")
    for k in range(1, 12):
        idx = k - 1
        print(
            f"{k:>3} | {rad_c3['L1']['rt_ic'][idx]:>+5d} | {rad_c3['L0']['rt_ic'][idx]:>+5d} | "
            f"{rad_c2['L1']['ic_mean'][idx]:>+7.4f}+/-{rad_c2['L1']['ic_sem'][idx]:.4f} | "
            f"{rad_c2['L0']['ic_mean'][idx]:>+7.4f}+/-{rad_c2['L0']['ic_sem'][idx]:.4f} | "
            f"{rad_c3['L1']['ic_mean'][idx]:>+7.4f}+/-{rad_c3['L1']['ic_sem'][idx]:.4f} | "
            f"{rad_c3['L0']['ic_mean'][idx]:>+7.4f}+/-{rad_c3['L0']['ic_sem'][idx]:.4f}"
        )

    print(f"\nTotal runtime: {out['total_runtime_s']:.2f}s. Saved rtn_chi3_results.json.")


if __name__ == "__main__":
    main()
