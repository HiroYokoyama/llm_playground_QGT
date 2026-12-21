import time
import numpy as np
from pilot import volume_ds4_diamond, sprinkle_ds4, sprinkle_mink4, causal_matrix, hasse_matrix, max_antichain_from_C

def extract_subgraph(pts, A, ac, n_bulk=6, n_bdy=8):
    n_tot = n_bulk + n_bdy
    # Pick seed vertex on max antichain closest to spatial origin
    r_ac = np.sum(pts[ac, 1:] ** 2, axis=1)
    v0 = ac[np.argmin(r_ac)]
    # 2-step Hasse neighborhood
    nb1 = np.where(A[v0])[0]
    nb2 = set(nb1.tolist())
    nb2.add(int(v0))
    for u in nb1:
        nb2.update(np.where(A[u])[0].tolist())
    cand = np.array(sorted(nb2), dtype=int)
    # Conformal Euclidean distance from v0 (localizes the diamond subgraph)
    diff = pts[cand] - pts[v0]
    dist = np.sqrt(np.sum(diff ** 2, axis=1))
    order = cand[np.argsort(dist)]
    sub = order[:n_tot]
    # Split into bulk (6 closest) and boundary (8 outer shell, sorted by azimuth)
    bulk = sub[:n_bulk]
    bdy = sub[n_bulk:]
    dx = pts[bdy, 1] - pts[v0, 1]
    dy = pts[bdy, 2] - pts[v0, 2]
    az = np.arctan2(dy, dx)
    bdy = bdy[np.argsort(az)]
    nodes = np.concatenate([bulk, bdy])
    subA = A[np.ix_(nodes, nodes)]
    return nodes, subA, bulk, bdy, v0

def greedy_contraction_cost(subA, n_bulk=6, n_bdy=8, chi=3):
    """Estimate peak intermediate tensor elements (as exponent base chi) for greedy tensordot."""
    n = n_bulk + n_bdy
    edges = []
    eid = 0
    node_edges = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if subA[i, j]:
                node_edges[i].append(eid)
                node_edges[j].append(eid)
                eid += 1
    # Boundary legs (negative ids)
    for b in range(n_bdy):
        node_edges[n_bulk + b].append(-(b + 1))
    active = [set(e) for e in node_edges]
    peak_rank = max(len(s) for s in active)
    while len(active) > 1:
        best = None
        best_cost = 10**9
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                shared = active[i] & active[j]
                if not shared:
                    continue
                res = (active[i] | active[j]) - shared
                cost = len(res)
                if cost < best_cost:
                    best_cost = cost
                    best = (i, j, res)
        if best is None:
            # Disconnected components: merge two smallest
            i, j = 0, 1
            res = active[i] | active[j]
            best = (i, j, res)
        i, j, res = best
        peak_rank = max(peak_rank, len(res))
        active[i] = res
        active.pop(j)
    return eid, peak_rank

rng = np.random.default_rng(123)
eta0, eta1 = -2.0, -0.5
V_ds = volume_ds4_diamond(eta0, eta1)
T_m = (24.0 * V_ds / np.pi) ** 0.25

for label, fn in [("dS_4", lambda: sprinkle_ds4(800, eta0, eta1, rng)),
                  ("Mink", lambda: sprinkle_mink4(800, T_m, rng))]:
    eids, peaks = [], []
    bdy_degs = []
    for _ in range(10):
        pts = fn()
        C = causal_matrix(pts)
        L = hasse_matrix(C)
        ac = max_antichain_from_C(C)
        A = L | L.T
        nodes, subA, bulk, bdy, v0 = extract_subgraph(pts, A, ac)
        eid, peak = greedy_contraction_cost(subA)
        eids.append(eid)
        peaks.append(peak)
        bdy_degs.append(int(subA[6:, :].sum()))
    print(f"{label}: edges={eids} (mean {np.mean(eids):.1f}), peak_rank={peaks} (max {max(peaks)}, 3^max={3**max(peaks):,}), bdy_deg_sum={bdy_degs}")
