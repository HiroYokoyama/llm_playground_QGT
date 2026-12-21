"""
Wave 20 Agent 7 — Common Utilities for 4D FLRW Causal-Diamond Bridge 4 RTN Benchmark.
Pure local Python (numpy / scipy only). No network calls.
"""
import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

COSMOS = ["minkowski", "matter", "radiation"]
ALPHA_BONF = 0.01 / 6.0          # 1.6667e-3
P_5SIGMA = 5.733e-7              # two-sided 5-sigma threshold


def sample_flrw_diamond(N, cosmology, H0_tau=0.85, rng=None):
    """
    Sample N points uniformly by physical 4-volume dV4 = a(t)^3 dt d^3x
    inside a 4D spatially flat FLRW causal diamond with H0 * tau = H0_tau.
    Cosmologies:
      - minkowski: a(t) = 1,          q = 0.0, R = 0
      - matter:    a(t) = (t/t0)^2/3, q = 0.5, R != 0
      - radiation: a(t) = (t/t0)^1/2, q = 1.0, R = 0
    """
    if rng is None:
        rng = np.random.default_rng()
    tau = H0_tau  # units where H0 = 1
    if cosmology == "minkowski":
        t0 = 1.0
        t_min, t_max = t0 - tau / 2, t0 + tau / 2
        eta_min, eta_max = t_min, t_max
        a_of_eta = lambda e: np.ones_like(e)
        t_of_eta = lambda e: e
    elif cosmology == "matter":
        t0 = 2.0 / 3.0
        t_min, t_max = t0 - tau / 2, t0 + tau / 2
        eta_min = 3.0 * (t0 ** (2.0 / 3.0)) * (t_min ** (1.0 / 3.0))
        eta_max = 3.0 * (t0 ** (2.0 / 3.0)) * (t_max ** (1.0 / 3.0))
        t_of_eta = lambda e: (e / (3.0 * t0 ** (2.0 / 3.0))) ** 3
        a_of_eta = lambda e: (t_of_eta(e) / t0) ** (2.0 / 3.0)
    elif cosmology == "radiation":
        t0 = 0.5
        t_min, t_max = t0 - tau / 2, t0 + tau / 2
        eta_min = 2.0 * (t0 ** 0.5) * (t_min ** 0.5)
        eta_max = 2.0 * (t0 ** 0.5) * (t_max ** 0.5)
        t_of_eta = lambda e: (e / (2.0 * t0 ** 0.5)) ** 2
        a_of_eta = lambda e: (t_of_eta(e) / t0) ** 0.5
    else:
        raise ValueError(f"Unknown cosmology: {cosmology}")

    eta_c = 0.5 * (eta_min + eta_max)
    h = 0.5 * (eta_max - eta_min)

    grid = np.linspace(eta_min, eta_max, 2001)
    w = (a_of_eta(grid) ** 4) * np.maximum(h - np.abs(grid - eta_c), 0.0) ** 3
    cdf = np.cumsum(w)
    cdf /= cdf[-1]

    eta = np.interp(rng.random(N), cdf, grid)
    r = (h - np.abs(eta - eta_c)) * (rng.random(N) ** (1.0 / 3.0))

    z_dir = rng.uniform(-1.0, 1.0, N)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)
    sin_th = np.sqrt(np.maximum(1.0 - z_dir ** 2, 0.0))
    xyz = np.column_stack([r * sin_th * np.cos(phi), r * sin_th * np.sin(phi), r * z_dir])

    order = np.argsort(eta)
    eta = eta[order]
    xyz = xyz[order]
    return eta - eta_c, xyz


def causal_and_hasse(eta, xyz):
    """Return causal matrix C and Hasse (link) matrix L."""
    d_eta = eta[None, :] - eta[:, None]
    diff = xyz[None, :, :] - xyz[:, None, :]
    d_r2 = np.sum(diff ** 2, axis=-1)
    C = ((d_eta > 0) & (d_r2 <= d_eta ** 2)).astype(np.int32)
    C2 = C @ C
    L = ((C == 1) & (C2 == 0)).astype(np.int32)
    return C, L


def exact_min_cut(edges, n_nodes, A, B):
    """Exact edge-connectivity min-cut between node sets A and B."""
    S, T = n_nodes, n_nodes + 1
    rows, cols, data = [], [], []
    INF = 1000
    for a in A:
        rows.append(S); cols.append(a); data.append(INF)
    for b in B:
        rows.append(b); cols.append(T); data.append(INF)
    for u, v in edges:
        rows.extend([u, v]); cols.extend([v, u]); data.extend([1, 1])
    graph = csr_matrix((data, (rows, cols)), shape=(n_nodes + 2, n_nodes + 2), dtype=np.int32)
    return int(maximum_flow(graph, S, T).flow_value)


def generate_exact_link_matched_ensemble(N, Nb, link_bins, per_bin, H0_tau=0.85, seed=2026):
    """
    Generate realizations for Minkowski, Matter, Radiation such that the
    empirical integer link-count distribution P(n1) is IDENTICAL across all
    three cosmologies (exact integer-bin matching).
    Total realizations per cosmology M = len(link_bins) * per_bin.
    """
    rng = np.random.default_rng(seed)
    A = list(range(Nb // 2))
    B = list(range(N - Nb // 2, N))
    ensemble = {c: [] for c in COSMOS}
    for c in COSMOS:
        counts = {k: 0 for k in link_bins}
        need = len(link_bins) * per_bin
        have = 0
        while have < need:
            eta, xyz = sample_flrw_diamond(N, c, H0_tau, rng)
            C, L = causal_and_hasse(eta, xyz)
            n1 = int(L.sum())
            if n1 in counts and counts[n1] < per_bin:
                n2 = int(C.sum())
                edges = [(i, j) for i in range(N) for j in range(i + 1, N) if L[i, j] == 1]
                mc = exact_min_cut(edges, N, A, B)
                ensemble[c].append({
                    "edges": edges,
                    "n1": n1,
                    "n2": n2,
                    "min_cut": mc,
                })
                counts[n1] += 1
                have += 1
    return ensemble


def greedy_contract_rtn(edges, n_nodes, bdry_nodes, chi, rng, max_open_legs=10):
    """
    Exact Hayden-style Random Tensor Network contraction with zero truncation.
    Each vertex v carries a random complex Gaussian tensor over its incident
    Hasse links (+ 1 physical boundary leg if v in bdry_nodes).
    Contracts internal links in greedy min-output-leg order.
    """
    edge_legs = {e: idx for idx, e in enumerate(edges)}
    n_edges = len(edges)
    bdry_map = {v: n_edges + i for i, v in enumerate(bdry_nodes)}
    bdry_leg_ids = [bdry_map[v] for v in bdry_nodes]

    node_legs = [[] for _ in range(n_nodes)]
    for (u, v), lid in edge_legs.items():
        node_legs[u].append(lid)
        node_legs[v].append(lid)
    for v, lid in bdry_map.items():
        node_legs[v].append(lid)

    tensors = []
    for v in range(n_nodes):
        legs = node_legs[v]
        if not legs:
            continue
        shape = (chi,) * len(legs)
        arr = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        arr /= np.linalg.norm(arr)
        tensors.append((arr, legs))

    # Track exact max intermediate leg count for transparency
    peak_legs = max((len(lg) for _, lg in tensors), default=0)

    while True:
        leg_to_t = {}
        for ti, (_, legs) in enumerate(tensors):
            for l in legs:
                leg_to_t.setdefault(l, []).append(ti)
        pair_common = {}
        for l, tlist in leg_to_t.items():
            if len(tlist) == 2:
                a, b = tlist[0], tlist[1]
                pair_common.setdefault((a, b), []).append(l)
        if not pair_common:
            break

        best_cost = None
        best_pair = None
        best_common = None
        for (a, b), common in pair_common.items():
            n_out = len(tensors[a][1]) + len(tensors[b][1]) - 2 * len(common)
            if best_cost is None or n_out < best_cost:
                best_cost = n_out
                best_pair = (a, b)
                best_common = common

        if best_cost > max_open_legs:
            return None, None, best_cost

        a, b = best_pair
        arr_a, legs_a = tensors[a]
        arr_b, legs_b = tensors[b]
        axes_a = [legs_a.index(l) for l in best_common]
        axes_b = [legs_b.index(l) for l in best_common]
        new_arr = np.tensordot(arr_a, arr_b, axes=(axes_a, axes_b))
        new_legs = [l for l in legs_a if l not in best_common] + [l for l in legs_b if l not in best_common]
        peak_legs = max(peak_legs, len(new_legs))
        norm = np.linalg.norm(new_arr)
        if norm > 0:
            new_arr = new_arr / norm
        tensors[a] = (new_arr, new_legs)
        tensors.pop(b)

    # Outer product disconnected components
    arr, legs = tensors[0]
    for arr_k, legs_k in tensors[1:]:
        arr = np.tensordot(arr, arr_k, axes=0)
        legs = legs + legs_k

    # Permute to canonical bdry_leg_ids order
    perm = [legs.index(lid) for lid in bdry_leg_ids]
    arr = np.transpose(arr, perm)
    return arr, bdry_leg_ids, peak_legs


def bipartition_entropies(psi, n_A, chi):
    """Exact von Neumann S_1 and Renyi-2 S_2 entropies across first n_A vs remaining sites."""
    mat = psi.reshape(chi ** n_A, -1)
    norm = np.linalg.norm(mat)
    if norm == 0:
        return 0.0, 0.0
    mat = mat / norm
    s = np.linalg.svd(mat, compute_uv=False)
    p = s ** 2
    p = p[p > 1e-15]
    p /= p.sum()
    S1 = float(-np.sum(p * np.log(p)))
    S2 = float(-np.log(np.sum(p ** 2)))
    return S1, S2


def haar_unitary(dim, rng):
    """Exact Haar-random unitary via Mezzadri QR algorithm."""
    z = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    return q * (d / np.abs(d))


def apply_2site_gate(psi, gate, u, v, n_sites, chi):
    """Apply (chi^2, chi^2) unitary gate on sites (u, v) of state tensor psi."""
    perm = [u, v] + [i for i in range(n_sites) if i != u and i != v]
    inv_perm = np.argsort(perm)
    t = np.transpose(psi, perm).reshape(chi * chi, -1)
    t = gate @ t
    return np.transpose(t.reshape((chi,) * n_sites), inv_perm)


def ols_residualize(y, n1, n2):
    """Joint OLS residualization of y against (1, n1, n2)."""
    X = np.column_stack([np.ones_like(n1, dtype=float), n1.astype(float), n2.astype(float)])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def permutation_pvalue(x, y, n_perm=10000, rng=None):
    """Two-sided permutation test p-value for difference in means (vectorized)."""
    if rng is None:
        rng = np.random.default_rng(999)
    obs = abs(x.mean() - y.mean())
    pooled = np.concatenate([x, y])
    nx = len(x)
    ny = len(y)
    total = pooled.sum()
    n = nx + ny
    count = 0
    chunk = 2000
    done = 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        idx = np.argsort(rng.random((k, n)), axis=1)[:, :nx]
        sx = pooled[idx].sum(axis=1)
        sy = total - sx
        diffs = np.abs(sx / nx - sy / ny)
        count += int(np.sum(diffs >= obs - 1e-15))
        done += k
    return (count + 1) / (n_perm + 1)


def full_stats(values_dict, n1_dict, n2_dict, n_perm=10000, seed=999):
    """Compute raw means, joint (n1,n2) OLS-residualized Welch t-tests and perm p-values."""
    all_y = np.concatenate([values_dict[c] for c in COSMOS])
    all_n1 = np.concatenate([n1_dict[c] for c in COSMOS])
    all_n2 = np.concatenate([n2_dict[c] for c in COSMOS])
    groups = np.concatenate([np.full(len(values_dict[c]), i) for i, c in enumerate(COSMOS)])

    resid = ols_residualize(all_y, all_n1, all_n2)
    r_mink, r_mat, r_rad = resid[groups == 0], resid[groups == 1], resid[groups == 2]

    rng = np.random.default_rng(seed)
    res = {
        "raw_mean": {c: float(values_dict[c].mean()) for c in COSMOS},
        "resid_mean": {"minkowski": float(r_mink.mean()), "matter": float(r_mat.mean()), "radiation": float(r_rad.mean())},
        "corr_n1": float(np.corrcoef(resid, all_n1)[0, 1]) if np.std(all_n1) > 0 else 0.0,
        "corr_n2": float(np.corrcoef(resid, all_n2)[0, 1]) if np.std(all_n2) > 0 else 0.0,
    }
    res["mono_raw"] = (res["raw_mean"]["minkowski"] > res["raw_mean"]["matter"] > res["raw_mean"]["radiation"])
    res["mono_resid"] = (res["resid_mean"]["minkowski"] > res["resid_mean"]["matter"] > res["resid_mean"]["radiation"])

    for label, a, b in [("Rad-Mink", r_rad, r_mink), ("Mat-Mink", r_mat, r_mink), ("Mat-Rad", r_mat, r_rad)]:
        t_stat, p_welch = stats.ttest_ind(a, b, equal_var=False)
        p_perm = permutation_pvalue(a, b, n_perm=n_perm, rng=rng)
        res[label] = {
            "t": float(t_stat),
            "p_welch": float(p_welch),
            "p_perm": float(p_perm),
            "bonf_sig": bool(p_welch < ALPHA_BONF),
            "five_sigma": bool(p_welch < P_5SIGMA),
        }
    return res
