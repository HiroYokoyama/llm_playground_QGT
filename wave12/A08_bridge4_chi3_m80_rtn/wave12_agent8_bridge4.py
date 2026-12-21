#!/usr/bin/env python3
"""
Wave 12 Agent 8 — Bridge 4 Upgraded: chi=3 & High-Power M=80 Direct Causal-Set Haar RTN
======================================================================================
- N_sprinkle = 800 on 4D dS_4 (H=1, R=12; flat-slicing diamond eta in [-2.0, -0.5])
  and volume-matched 4D Minkowski (exact same 4-volume V).
- Exact maximum-cardinality antichain via König's theorem (maximum bipartite matching).
- Localized induced 2-step causal-diamond subgraph: N_bulk = 6, N_bdy = 8 (14 vertices),
  connected greedy Hasse growth from antichain seed closest to origin, outer 8 sorted by azimuth.
- Exact complex64 sequential tensordot contraction + exact Gram-matrix eigvalsh.
- Direct chi=2 vs chi=3 comparison on the EXACT same M=80 graphs per geometry (160 total),
  plus M_page=500 Haar Page baseline for both 8-qubit (chi=2) and 8-qutrit (chi=3).
"""

import json
import os
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy import stats

# Enforce deterministic single-threaded BLAS
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# ---------------------------------------------------------------------------
# 1. Causal-Set Sprinkling & Geometry
# ---------------------------------------------------------------------------

def volume_ds4_diamond(eta0: float, eta1: float) -> float:
    """Exact proper 4-volume of flat-slicing dS_4 (H=1, R=12) causal diamond [eta0, eta1]."""
    eta_m = 0.5 * (eta0 + eta1)
    xs, ws = np.polynomial.legendre.leggauss(128)
    eL = 0.5 * (eta_m - eta0) * xs + 0.5 * (eta_m + eta0)
    wL = 0.5 * (eta_m - eta0) * ws
    vL = np.sum(wL * (4.0 * np.pi / 3.0) * ((eL - eta0) ** 3) / (eL ** 4))
    eR = 0.5 * (eta1 - eta_m) * xs + 0.5 * (eta1 + eta_m)
    wR = 0.5 * (eta1 - eta_m) * ws
    vR = np.sum(wR * (4.0 * np.pi / 3.0) * ((eta1 - eR) ** 3) / (eR ** 4))
    return float(vL + vR)

def sprinkle_ds4(n: int, eta0: float, eta1: float, rng: np.random.Generator) -> np.ndarray:
    eta_grid = np.linspace(eta0, eta1, 4096)
    r_max = np.minimum(eta_grid - eta0, eta1 - eta_grid)
    pdf = (r_max ** 3) / (eta_grid ** 4)
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(eta_grid))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    eta = np.interp(rng.random(n), cdf, eta_grid)
    rm = np.minimum(eta - eta0, eta1 - eta)
    r = rm * (rng.random(n) ** (1.0 / 3.0))
    cos_th = 2.0 * rng.random(n) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th ** 2))
    phi = 2.0 * np.pi * rng.random(n)
    pts = np.column_stack([eta, r * sin_th * np.cos(phi), r * sin_th * np.sin(phi), r * cos_th])
    return pts[np.argsort(pts[:, 0])]

def sprinkle_mink4(n: int, T: float, rng: np.random.Generator) -> np.ndarray:
    t_grid = np.linspace(0.0, T, 4096)
    r_max = np.minimum(t_grid, T - t_grid)
    pdf = r_max ** 3
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(t_grid))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    t = np.interp(rng.random(n), cdf, t_grid)
    rm = np.minimum(t, T - t)
    r = rm * (rng.random(n) ** (1.0 / 3.0))
    cos_th = 2.0 * rng.random(n) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th ** 2))
    phi = 2.0 * np.pi * rng.random(n)
    pts = np.column_stack([t, r * sin_th * np.cos(phi), r * sin_th * np.sin(phi), r * cos_th])
    return pts[np.argsort(pts[:, 0])]

def causal_matrix(pts: np.ndarray) -> np.ndarray:
    t = pts[:, 0]
    xyz = pts[:, 1:]
    dt = t[None, :] - t[:, None]
    sq = np.sum(xyz ** 2, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (xyz @ xyz.T)
    return (dt > 0.0) & (dt ** 2 > d2)

def hasse_matrix(C: np.ndarray) -> np.ndarray:
    Cu = C.astype(np.float32)
    paths2 = Cu @ Cu
    return C & (paths2 == 0)

def max_antichain_from_C(C: np.ndarray) -> np.ndarray:
    n = C.shape[0]
    match_l = maximum_bipartite_matching(csr_matrix(C), perm_type="column")
    unmatched_l = [i for i in range(n) if match_l[i] == -1]
    vis_l = set(unmatched_l)
    vis_r = set()
    inv_match = {int(r): l for l, r in enumerate(match_l) if r >= 0}
    rows, cols = np.nonzero(C)
    adj = [[] for _ in range(n)]
    for r, c in zip(rows, cols):
        adj[int(r)].append(int(c))
    stack = list(unmatched_l)
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in vis_r:
                vis_r.add(v)
                if v in inv_match:
                    w = inv_match[v]
                    if w not in vis_l:
                        vis_l.add(w)
                        stack.append(w)
    return np.array([i for i in range(n) if (i in vis_l and i not in vis_r)], dtype=int)

def extract_connected_2step_subgraph(pts: np.ndarray, A: np.ndarray, ac: np.ndarray,
                                     n_bulk: int = 6, n_bdy: int = 8):
    """
    Extract a connected localized 2-step causal-diamond subgraph of 14 vertices:
    - Seed v0 on the maximal antichain closest to spatial origin (r=0).
    - Grow greedily along Hasse links within the 2-step neighborhood of v0,
      always choosing the unvisited frontier node closest in conformal Euclidean distance to v0.
    - First n_bulk=6 nodes form the bulk core; outer n_bdy=8 form the boundary shell,
      sorted by azimuth angle atan2(y - y0, x - x0).
    """
    n_tot = n_bulk + n_bdy
    r_ac = np.sum(pts[ac, 1:] ** 2, axis=1)
    # Try antichain seeds from closest to spatial origin until we get a connected 14-node subgraph
    for idx in np.argsort(r_ac):
        v0 = int(ac[idx])
        nb1 = np.where(A[v0])[0]
        allowed = set(nb1.tolist())
        allowed.add(v0)
        for u in nb1:
            allowed.update(np.where(A[u])[0].tolist())
        if len(allowed) < n_tot:
            continue
        selected = [v0]
        sel_set = {v0}
        frontier = set(int(u) for u in nb1 if int(u) in allowed)
        while len(selected) < n_tot and frontier:
            flist = list(frontier)
            diff = pts[flist] - pts[v0]
            dists = np.sum(diff ** 2, axis=1)
            nxt = flist[int(np.argmin(dists))]
            selected.append(nxt)
            sel_set.add(nxt)
            frontier.remove(nxt)
            for u in np.where(A[nxt])[0]:
                ui = int(u)
                if ui in allowed and ui not in sel_set:
                    frontier.add(ui)
        if len(selected) == n_tot:
            bulk = np.array(selected[:n_bulk], dtype=int)
            bdy = np.array(selected[n_bulk:], dtype=int)
            az = np.arctan2(pts[bdy, 2] - pts[v0, 2], pts[bdy, 1] - pts[v0, 1])
            bdy = bdy[np.argsort(az)]
            nodes = np.concatenate([bulk, bdy])
            subA = A[np.ix_(nodes, nodes)]
            return nodes, subA, v0
    raise RuntimeError("Failed to find connected 14-node 2-step subgraph")

# ---------------------------------------------------------------------------
# 2. Exact Graph Min-Cut (Exhaustive over 2^6 = 64 bulk configurations!)
# ---------------------------------------------------------------------------

def exact_cuts_for_subset(subA: np.ndarray, A_bdy: tuple, n_bulk: int = 6, n_bdy: int = 8):
    """
    Exact internal min-cut (bulk pinned-free, boundary pinned to A vs A_bar),
    terminal cut min(|A|, |A_bar|), and full RT min-cut (all nodes free, external legs cuttable).
    """
    A_set = set(A_bdy)
    k = len(A_bdy)
    cut_term = min(k, n_bdy - k)
    # Build edge list
    edges = []
    n = n_bulk + n_bdy
    for i in range(n):
        for j in range(i + 1, n):
            if subA[i, j]:
                edges.append((i, j))
    # Exhaustive over 2^6 = 64 assignments of bulk vertices (0 = A side, 1 = A_bar side)
    bdy_mask_base = 0
    for b in range(n_bdy):
        if b in A_set:
            bdy_mask_base |= (1 << (n_bulk + b))
    # Precompute arrays for fast vectorized cut count
    if edges:
        eu = np.array([e[0] for e in edges], dtype=int)
        ev = np.array([e[1] for e in edges], dtype=int)
    bulk_masks = np.arange(1 << n_bulk, dtype=np.int32)
    full_masks = bulk_masks | bdy_mask_base
    if edges:
        # side[m, i] = (full_masks[m] >> i) & 1
        su = (full_masks[:, None] >> eu[None, :]) & 1
        sv = (full_masks[:, None] >> ev[None, :]) & 1
        cut_int = int(np.min(np.sum(su != sv, axis=1)))
    else:
        cut_int = 0
    # Full RT min-cut over pinned-free internal edges + dangling boundary legs
    cut_rt = min(cut_int, cut_term)
    return cut_int, cut_term, cut_rt

# ---------------------------------------------------------------------------
# 3. Exact complex64 Sequential Tensordot Contraction
# ---------------------------------------------------------------------------

def contract_rtn_exact(subA: np.ndarray, chi: int, rng: np.random.Generator,
                       n_bulk: int = 6, n_bdy: int = 8) -> tuple[np.ndarray, int]:
    """
    Assign Haar-random (complex Gaussian normalized) tensors to all 14 vertices of subA,
    contract sequentially via greedy min-output-rank np.tensordot in complex64.
    Returns (psi of shape (chi,)*n_bdy normalized, peak_rank).
    """
    n = n_bulk + n_bdy
    node_edges = [[] for _ in range(n)]
    eid = 0
    for i in range(n):
        for j in range(i + 1, n):
            if subA[i, j]:
                node_edges[i].append(eid)
                node_edges[j].append(eid)
                eid += 1
    # Open boundary legs labeled -1, -2, ..., -n_bdy (corresponding to boundary indices 0..n_bdy-1)
    for b in range(n_bdy):
        node_edges[n_bulk + b].append(-(b + 1))

    tensors = []
    labels = []
    peak_rank = 0
    for i in range(n):
        lbls = node_edges[i]
        rank = len(lbls)
        peak_rank = max(peak_rank, rank)
        size = chi ** rank
        # Complex64 standard Gaussian vector, normalized to unit norm
        re = rng.standard_normal(size).astype(np.float32)
        im = rng.standard_normal(size).astype(np.float32)
        vec = re + 1j * im
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        tensors.append(vec.reshape((chi,) * rank))
        labels.append(lbls)

    while len(tensors) > 1:
        # Pick pair (i, j) sharing at least one edge minimizing output rank (tie-break by shared count desc)
        best = None
        best_key = (10**9, 0)
        m = len(tensors)
        sets = [set(l) for l in labels]
        for i in range(m):
            si = sets[i]
            for j in range(i + 1, m):
                sj = sets[j]
                shared = si & sj
                if not shared:
                    continue
                out_rank = len(si) + len(sj) - 2 * len(shared)
                key = (out_rank, -len(shared))
                if key < best_key:
                    best_key = key
                    best = (i, j, shared)
        if best is None:
            # Disconnected components: outer product of two smallest
            sizes = [len(l) for l in labels]
            order = np.argsort(sizes)
            i, j = int(order[0]), int(order[1])
            if i > j:
                i, j = j, i
            li, lj = labels[i], labels[j]
            ti, tj = tensors[i], tensors[j]
            res = np.tensordot(ti, tj, axes=0)
            new_lbls = li + lj
        else:
            i, j, shared = best
            li, lj = labels[i], labels[j]
            ti, tj = tensors[i], tensors[j]
            shared_list = list(shared)
            ax_i = [li.index(e) for e in shared_list]
            ax_j = [lj.index(e) for e in shared_list]
            res = np.tensordot(ti, tj, axes=(ax_i, ax_j))
            new_lbls = [e for e in li if e not in shared] + [e for e in lj if e not in shared]

        peak_rank = max(peak_rank, len(new_lbls))
        # Keep norm from drifting in complex64 during deep contractions
        rn = float(np.linalg.norm(res))
        if rn > 0.0:
            res = res / np.float32(rn)
        tensors[i] = res
        labels[i] = new_lbls
        tensors.pop(j)
        labels.pop(j)

    psi = tensors[0]
    final_lbls = labels[0]
    # Permute axes so boundary leg -(b+1) is at axis b for b = 0..n_bdy-1
    perm = [final_lbls.index(-(b + 1)) for b in range(n_bdy)]
    psi = np.transpose(psi, perm)
    norm = float(np.linalg.norm(psi))
    psi = (psi / np.float32(norm)).astype(np.complex64, copy=False)
    return psi, peak_rank

# ---------------------------------------------------------------------------
# 4. Exact Gram-Matrix Entanglement & Monogamy
# ---------------------------------------------------------------------------

def entanglement_metrics(psi: np.ndarray, subset: tuple, chi: int) -> tuple[float, float]:
    """
    Exact von Neumann entropy S(A)/log_2(chi) and Schmidt participation ratio PR(A) = 1/Tr(rho^2)
    using exact Gram matrix + eigvalsh.
    """
    n = psi.ndim
    sub = list(subset)
    comp = [i for i in range(n) if i not in subset]
    mat = np.transpose(psi, sub + comp).reshape(chi ** len(sub), chi ** len(comp))
    # Smaller Gram matrix
    if mat.shape[0] <= mat.shape[1]:
        gram = mat @ mat.conj().T
    else:
        gram = mat.conj().T @ mat
    # Hermitian eigvalsh in float64 precision for exact entropy stability
    evals = np.linalg.eigvalsh(gram.astype(np.complex128))
    evals = np.clip(evals, 0.0, None)
    s_tot = np.sum(evals)
    if s_tot > 0:
        evals /= s_tot
    nz = evals[evals > 1e-15]
    S_bits = -float(np.sum(nz * np.log2(nz)))
    S_norm = S_bits / np.log2(chi)
    purity = float(np.sum(evals ** 2))
    pr = (1.0 / purity) if purity > 0 else 1.0
    return S_norm, pr

def compute_state_observables(psi: np.ndarray, chi: int, n_bdy: int = 8):
    """
    Compute S(A)/log2(chi) and PR(A) for all contiguous intervals |A|=1..4 (all 8 cyclic shifts),
    plus tripartite mutual information I_3(A:B:C)/log2(chi) on 4-quarter partitions.
    """
    S_by_k = {}
    PR_by_k = {}
    for k in (1, 2, 3, 4):
        s_list, pr_list = [], []
        for start in range(n_bdy):
            sub = tuple((start + r) % n_bdy for r in range(k))
            sv, pv = entanglement_metrics(psi, sub, chi)
            s_list.append(sv)
            pr_list.append(pv)
        S_by_k[k] = s_list
        PR_by_k[k] = pr_list

    # Tripartite mutual information I_3(A:B:C) = S(A)+S(B)+S(C)-S(AB)-S(AC)-S(BC)+S(ABC)
    # Using pure-state identity S(ABC) = S(D):
    # Canonical 4-quarter partition: A=(0,1), B=(2,3), C=(4,5), D=(6,7)
    # Also compute shifted partition A'=(1,2), B'=(3,4), C'=(5,6), D'=(7,0)
    i3_vals = []
    for sh in (0, 1):
        A = tuple((sh + r) % n_bdy for r in (0, 1))
        B = tuple((sh + r) % n_bdy for r in (2, 3))
        C = tuple((sh + r) % n_bdy for r in (4, 5))
        D = tuple((sh + r) % n_bdy for r in (6, 7))
        SA = S_by_k[2][sh]
        SB = S_by_k[2][(sh + 2) % n_bdy]
        SC = S_by_k[2][(sh + 4) % n_bdy]
        SD = S_by_k[2][(sh + 6) % n_bdy]
        SAB = S_by_k[4][sh]
        SBC = S_by_k[4][(sh + 2) % n_bdy]
        # Non-contiguous AC:
        AC = A + C
        SAC, _ = entanglement_metrics(psi, AC, chi)
        i3_vals.append(SA + SB + SC + SD - SAB - SAC - SBC)
    I3_mean = float(np.mean(i3_vals))
    return S_by_k, PR_by_k, I3_mean

# ---------------------------------------------------------------------------
# 5. Statistical Helpers
# ---------------------------------------------------------------------------

def linreg(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    res = stats.linregress(x, y)
    return {
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r_value": float(res.rvalue),
        "r2": float(res.rvalue ** 2),
        "p_value": float(res.pvalue),
        "stderr": float(res.stderr),
    }

def two_sample_stats(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    t_res = stats.ttest_ind(a, b, equal_var=False)
    u_res = stats.mannwhitneyu(a, b, alternative="two-sided")
    pooled_sd = np.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1)))
    cohen_d = float((np.mean(a) - np.mean(b)) / pooled_sd) if pooled_sd > 0 else 0.0
    return {
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=1)),
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=1)),
        "diff": float(np.mean(a) - np.mean(b)),
        "cohen_d": cohen_d,
        "welch_t": float(t_res.statistic),
        "welch_p": float(t_res.pvalue),
        "mwu_u": float(u_res.statistic),
        "mwu_p": float(u_res.pvalue),
    }

# ---------------------------------------------------------------------------
# 6. Main Experiment
# ---------------------------------------------------------------------------

def main():
    t_global_start = time.perf_counter()
    N_SPRINKLE = 800
    M = 80
    M_PAGE = 500
    N_BULK = 6
    N_BDY = 8
    ETA0, ETA1 = -2.0, -0.5

    V_ds = volume_ds4_diamond(ETA0, ETA1)
    T_mink = (24.0 * V_ds / np.pi) ** 0.25
    print(f"=== Wave 12 Agent 8: Bridge 4 Upgraded (chi=2 vs chi=3, M={M}) ===")
    print(f"dS_4 (H=1, R=12) diamond eta=[{ETA0}, {ETA1}], H*dt={np.log(ETA0/ETA1):.4f}, V={V_ds:.6f}")
    print(f"Volume-matched Mink_4 diamond T={T_mink:.6f}, V={np.pi * T_mink**4 / 24.0:.6f}")
    print(f"N_sprinkle={N_SPRINKLE}, N_bulk={N_BULK}, N_bdy={N_BDY}, M={M}/geom, M_page={M_PAGE}\n")

    # Data containers
    data = {
        geom: {
            "full_slice": {
                "ordering_frac": [],
                "n_causal": [],
                "n_hasse": [],
                "ac_size": [],
                "mean_deg": [],
                "sub_edges": [],
            },
            "cuts": {k: {"cut_int": [], "cut_term": [], "cut_rt": []} for k in (1, 2, 3, 4)},
            "flat_cuts": {"cut_int": [], "cut_term": [], "cut_rt": []},
            "chi2": {
                "S_by_k": {k: [] for k in (1, 2, 3, 4)},
                "PR_by_k": {k: [] for k in (1, 2, 3, 4)},
                "flat_S": [],
                "I3": [],
                "times_ms": [],
                "peak_ranks": [],
            },
            "chi3": {
                "S_by_k": {k: [] for k in (1, 2, 3, 4)},
                "PR_by_k": {k: [] for k in (1, 2, 3, 4)},
                "flat_S": [],
                "I3": [],
                "times_ms": [],
                "peak_ranks": [],
            },
        }
        for geom in ("dS_4", "Mink")
    }

    rng_geom = np.random.default_rng(20261221)
    rng_chi2 = np.random.default_rng(10002)
    rng_chi3 = np.random.default_rng(10003)

    for geom in ("dS_4", "Mink"):
        t0_g = time.perf_counter()
        for m in range(M):
            if geom == "dS_4":
                pts = sprinkle_ds4(N_SPRINKLE, ETA0, ETA1, rng_geom)
            else:
                pts = sprinkle_mink4(N_SPRINKLE, T_mink, rng_geom)

            C = causal_matrix(pts)
            L = hasse_matrix(C)
            ac = max_antichain_from_C(C)
            A = L | L.T
            degs = A.sum(axis=1)

            nodes, subA, v0 = extract_connected_2step_subgraph(pts, A, ac, N_BULK, N_BDY)
            sub_edges = int(np.sum(np.triu(subA, k=1)))

            fs = data[geom]["full_slice"]
            fs["ordering_frac"].append(float(2.0 * C.sum() / (N_SPRINKLE * (N_SPRINKLE - 1))))
            fs["n_causal"].append(int(C.sum()))
            fs["n_hasse"].append(int(L.sum()))
            fs["ac_size"].append(int(len(ac)))
            fs["mean_deg"].append(float(degs.mean()))
            fs["sub_edges"].append(sub_edges)

            # Exact cuts for all contiguous intervals |A|=1..4 (all 8 cyclic shifts)
            cut_cache = {}
            for k in (1, 2, 3, 4):
                ci_k, ct_k, crt_k = [], [], []
                for start in range(N_BDY):
                    sub = tuple((start + r) % N_BDY for r in range(k))
                    ci, ct, crt = exact_cuts_for_subset(subA, sub, N_BULK, N_BDY)
                    cut_cache[(k, start)] = (ci, ct, crt)
                    ci_k.append(ci)
                    ct_k.append(ct)
                    crt_k.append(crt)
                    data[geom]["flat_cuts"]["cut_int"].append(ci)
                    data[geom]["flat_cuts"]["cut_term"].append(ct)
                    data[geom]["flat_cuts"]["cut_rt"].append(crt)
                data[geom]["cuts"][k]["cut_int"].append(float(np.mean(ci_k)))
                data[geom]["cuts"][k]["cut_term"].append(float(np.mean(ct_k)))
                data[geom]["cuts"][k]["cut_rt"].append(float(np.mean(crt_k)))

            # Contract exact chi=2 and chi=3 on the EXACT same subgraph subA
            for chi, rng_t, key in ((2, rng_chi2, "chi2"), (3, rng_chi3, "chi3")):
                tc0 = time.perf_counter()
                psi, pr = contract_rtn_exact(subA, chi, rng_t, N_BULK, N_BDY)
                tc1 = time.perf_counter()
                S_by_k, PR_by_k, I3_val = compute_state_observables(psi, chi, N_BDY)
                dt_ms = 1e3 * (tc1 - tc0)
                rec = data[geom][key]
                rec["times_ms"].append(dt_ms)
                rec["peak_ranks"].append(pr)
                rec["I3"].append(I3_val)
                for k in (1, 2, 3, 4):
                    rec["S_by_k"][k].append(float(np.mean(S_by_k[k])))
                    rec["PR_by_k"][k].append(float(np.mean(PR_by_k[k])))
                    rec["flat_S"].extend(S_by_k[k])

        t1_g = time.perf_counter()
        print(f"Finished {geom}: M={M} realizations in {t1_g - t0_g:.2f}s "
              f"(chi2 mean {np.mean(data[geom]['chi2']['times_ms']):.1f} ms, "
              f"chi3 mean {np.mean(data[geom]['chi3']['times_ms']):.1f} ms, "
              f"chi3 max {np.max(data[geom]['chi3']['times_ms']):.1f} ms, "
              f"peak_rank max {max(data[geom]['chi3']['peak_ranks'])})")

    # -----------------------------------------------------------------------
    # Haar Page Baselines (8-qubit chi=2, 8-qutrit chi=3)
    # -----------------------------------------------------------------------
    print(f"\nGenerating Haar Page baselines (M_page={M_PAGE})...")
    page = {}
    for chi in (2, 3):
        rng_p = np.random.default_rng(9000 + chi)
        dim = chi ** N_BDY
        S_page = {k: [] for k in (1, 2, 3, 4)}
        PR_page = {k: [] for k in (1, 2, 3, 4)}
        I3_page = []
        for _ in range(M_PAGE):
            vec = (rng_p.standard_normal(dim) + 1j * rng_p.standard_normal(dim)).astype(np.complex64)
            vec /= np.float32(np.linalg.norm(vec))
            psi = vec.reshape((chi,) * N_BDY)
            Sk, PRk, i3 = compute_state_observables(psi, chi, N_BDY)
            for k in (1, 2, 3, 4):
                S_page[k].append(float(np.mean(Sk[k])))
                PR_page[k].append(float(np.mean(PRk[k])))
            I3_page.append(i3)
        page[f"chi{chi}"] = {
            "S_by_k_mean": {k: float(np.mean(S_page[k])) for k in (1, 2, 3, 4)},
            "PR_by_k_mean": {k: float(np.mean(PR_page[k])) for k in (1, 2, 3, 4)},
            "I3": I3_page,
            "I3_mean": float(np.mean(I3_page)),
            "I3_std": float(np.std(I3_page, ddof=1)),
        }
        print(f"  Page chi={chi}: I3/log2(chi) = {page[f'chi{chi}']['I3_mean']:.5f} ± {page[f'chi{chi}']['I3_std']:.5f}, "
              f"S(4)/log2(chi) = {page[f'chi{chi}']['S_by_k_mean'][4]:.5f}")

    # -----------------------------------------------------------------------
    # Assemble Statistical Summary
    # -----------------------------------------------------------------------
    summary = {
        "config": {
            "N_sprinkle": N_SPRINKLE, "M": M, "M_page": M_PAGE,
            "N_bulk": N_BULK, "N_bdy": N_BDY,
            "eta0": ETA0, "eta1": ETA1, "H": 1.0, "R_ricci": 12.0,
            "V_ds4": V_ds, "T_mink": T_mink,
        },
        "full_slice_sep": {},
        "rt_scaling": {},
        "curvature_sep": {},
        "monogamy_vs_page": {},
        "page_baseline": {
            k: {kk: vv for kk, vv in v.items() if kk != "I3"} for k, v in page.items()
        },
        "timing": {
            geom: {
                key: {
                    "mean_ms": float(np.mean(data[geom][key]["times_ms"])),
                    "median_ms": float(np.median(data[geom][key]["times_ms"])),
                    "max_ms": float(np.max(data[geom][key]["times_ms"])),
                    "max_peak_rank": int(max(data[geom][key]["peak_ranks"])),
                } for key in ("chi2", "chi3")
            } for geom in ("dS_4", "Mink")
        },
    }

    print("\n=== (1) Full-Slice Causal-Set Curvature Separation (M=80 vs M=80) ===")
    for metric in ("ordering_frac", "n_causal", "n_hasse", "ac_size", "mean_deg", "sub_edges"):
        st = two_sample_stats(data["dS_4"]["full_slice"][metric], data["Mink"]["full_slice"][metric])
        summary["full_slice_sep"][metric] = st
        print(f"  {metric:14s}: dS_4={st['mean_a']:.4f}±{st['std_a']:.4f} | Mink={st['mean_b']:.4f}±{st['std_b']:.4f} | "
              f"d={st['cohen_d']:+.3f} | Welch p={st['welch_p']:.3e} | MWU p={st['mwu_p']:.3e}")

    print("\n=== (2a) RT Area-Law Scaling: S(A)/log2(chi) vs cut_term, cut_int, cut_rt ===")
    for key in ("chi2", "chi3"):
        summary["rt_scaling"][key] = {}
        for geom in ("dS_4", "Mink", "pooled"):
            if geom == "pooled":
                y = data["dS_4"][key]["flat_S"] + data["Mink"][key]["flat_S"]
                c_term = data["dS_4"]["flat_cuts"]["cut_term"] + data["Mink"]["flat_cuts"]["cut_term"]
                c_int = data["dS_4"]["flat_cuts"]["cut_int"] + data["Mink"]["flat_cuts"]["cut_int"]
                c_rt = data["dS_4"]["flat_cuts"]["cut_rt"] + data["Mink"]["flat_cuts"]["cut_rt"]
            else:
                y = data[geom][key]["flat_S"]
                c_term = data[geom]["flat_cuts"]["cut_term"]
                c_int = data[geom]["flat_cuts"]["cut_int"]
                c_rt = data[geom]["flat_cuts"]["cut_rt"]
            res_t = linreg(c_term, y)
            res_i = linreg(c_int, y)
            res_r = linreg(c_rt, y)
            summary["rt_scaling"][key][geom] = {
                "cut_term": res_t, "cut_int": res_i, "cut_rt": res_r,
            }
            print(f"  [{key}] {geom:6s} | cut_term: slope={res_t['slope']:.4f}, R2={res_t['r2']:.4f} | "
                  f"cut_int: slope={res_i['slope']:.4f}, R2={res_i['r2']:.4f} | "
                  f"cut_rt: slope={res_r['slope']:.4f}, R2={res_r['r2']:.4f}")

    print("\n=== (2b) Subgraph Curvature Sensitivity (dS_4 vs Mink, M=80 each) ===")
    summary["curvature_sep"]["cuts"] = {}
    for k in (1, 2, 3, 4):
        st_i = two_sample_stats(data["dS_4"]["cuts"][k]["cut_int"], data["Mink"]["cuts"][k]["cut_int"])
        st_r = two_sample_stats(data["dS_4"]["cuts"][k]["cut_rt"], data["Mink"]["cuts"][k]["cut_rt"])
        summary["curvature_sep"]["cuts"][k] = {"cut_int": st_i, "cut_rt": st_r}
        print(f"  cut_int(|A|={k}): dS_4={st_i['mean_a']:.3f}±{st_i['std_a']:.3f} | Mink={st_i['mean_b']:.3f}±{st_i['std_b']:.3f} | "
              f"Welch p={st_i['welch_p']:.3e} | MWU p={st_i['mwu_p']:.3e}")
        print(f"  cut_rt (|A|={k}): dS_4={st_r['mean_a']:.3f}±{st_r['std_a']:.3f} | Mink={st_r['mean_b']:.3f}±{st_r['std_b']:.3f} | "
              f"Welch p={st_r['welch_p']:.3e} | MWU p={st_r['mwu_p']:.3e}")

    for key in ("chi2", "chi3"):
        summary["curvature_sep"][key] = {"S_by_k": {}, "PR_by_k": {}, "I3": None}
        print(f"\n  --- {key} ---")
        for k in (1, 2, 3, 4):
            st_s = two_sample_stats(data["dS_4"][key]["S_by_k"][k], data["Mink"][key]["S_by_k"][k])
            st_p = two_sample_stats(data["dS_4"][key]["PR_by_k"][k], data["Mink"][key]["PR_by_k"][k])
            summary["curvature_sep"][key]["S_by_k"][k] = st_s
            summary["curvature_sep"][key]["PR_by_k"][k] = st_p
            print(f"  S(|A|={k})/log2(chi): dS_4={st_s['mean_a']:.4f}±{st_s['std_a']:.4f} | Mink={st_s['mean_b']:.4f}±{st_s['std_b']:.4f} | "
                  f"d={st_s['cohen_d']:+.3f} | Welch p={st_s['welch_p']:.3e} | MWU p={st_s['mwu_p']:.3e}")
            print(f"  PR(|A|={k})         : dS_4={st_p['mean_a']:.3f}±{st_p['std_a']:.3f} | Mink={st_p['mean_b']:.3f}±{st_p['std_b']:.3f} | "
                  f"d={st_p['cohen_d']:+.3f} | Welch p={st_p['welch_p']:.3e} | MWU p={st_p['mwu_p']:.3e}")
        st_i3 = two_sample_stats(data["dS_4"][key]["I3"], data["Mink"][key]["I3"])
        summary["curvature_sep"][key]["I3"] = st_i3
        print(f"  I3/log2(chi)      : dS_4={st_i3['mean_a']:.4f}±{st_i3['std_a']:.4f} | Mink={st_i3['mean_b']:.4f}±{st_i3['std_b']:.4f} | "
              f"d={st_i3['cohen_d']:+.3f} | Welch p={st_i3['welch_p']:.3e} | MWU p={st_i3['mwu_p']:.3e}")

    print("\n=== (2c) Monogamy I_3(A:B:C)/log2(chi) vs Haar Page Baseline ===")
    for key in ("chi2", "chi3"):
        summary["monogamy_vs_page"][key] = {}
        p_vals = page[key]["I3"]
        for geom in ("dS_4", "Mink"):
            g_vals = data[geom][key]["I3"]
            frac_neg = float(np.mean(np.array(g_vals) < 0.0))
            st_vp = two_sample_stats(g_vals, p_vals)
            st_vp["frac_negative"] = frac_neg
            summary["monogamy_vs_page"][key][geom] = st_vp
            print(f"  [{key}] {geom:4s}: I3={st_vp['mean_a']:.4f}±{st_vp['std_a']:.4f} (neg={100*frac_neg:.1f}%) | "
                  f"Page={st_vp['mean_b']:.4f}±{st_vp['std_b']:.4f} | d={st_vp['cohen_d']:+.3f} | "
                  f"Welch p={st_vp['welch_p']:.3e} | MWU p={st_vp['mwu_p']:.3e}")

    out_path = "/working_dir/c_9c612c9ad7213f9c/bridge4_m80_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON results to {out_path}")
    print(f"Total wall time: {time.perf_counter() - t_global_start:.2f}s")

if __name__ == "__main__":
    main()
