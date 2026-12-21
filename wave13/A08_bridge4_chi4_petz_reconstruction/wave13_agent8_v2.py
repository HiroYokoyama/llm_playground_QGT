#!/usr/bin/env python3
"""
Wave 13 Agent 8 (v2 - memory-bounded exact contractions + link-density residual controls):
Bridge 4 Direct Haar RTN on 4D Causal Sets
- Part 1A: N_bdy=8, N_bulk=6, M=60/geom (180 graphs), chi = 2 -> 3
           Exact RT scaling (slope, R^2), S(A), I(A:B), I_3(A:B:C), Page baseline,
           Raw MWU & n_links-residualized MWU curvature separation.
- Part 1B: N_bdy=6, N_bulk=4, M=60/geom (180 graphs), chi = 2 -> 3 -> 4
           Apples-to-apples finite-chi RT scaling & I(A:B)/I_3 separation on SAME graphs.
- Part 2:  Bulk-to-Boundary Entanglement-Wedge Reconstruction (Hayden-Preskill / Petz Recovery)
           at deep-bulk vs near-boundary nodes (N_bdy=8, N_bulk=6, chi = 2 -> 3, d_bulk = 2).
"""

import json
import math
import time
import warnings
from collections import deque
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.stats import mannwhitneyu, spearmanr

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. 4D Causal Set Sprinkling & Contraction-Bounded Hasse Graphs
# ---------------------------------------------------------------------------

def sprinkle_minkowski_4d(rng, n_pts, T=2.0, R=0.7):
    t = rng.uniform(0.0, T, size=n_pts)
    pts_x = []
    while len(pts_x) < n_pts:
        x = rng.uniform(-R, R, size=3)
        if np.dot(x, x) <= R * R:
            pts_x.append(x)
    x = np.array(pts_x)
    order = np.argsort(t)
    t, x = t[order], x[order]
    dt = t[None, :] - t[:, None]
    dr2 = np.sum((x[None, :, :] - x[:, None, :]) ** 2, axis=2)
    C = (dt > 0.0) & (dt * dt >= dr2)
    r_bdy = np.linalg.norm(x, axis=1) / R
    return t, x, C, r_bdy


def sprinkle_ds4_flat(rng, n_pts, eta_min=-2.5, eta_max=-0.5, R=0.7):
    u_lo = (-eta_min) ** (-3)
    u_hi = (-eta_max) ** (-3)
    u = rng.uniform(u_lo, u_hi, size=n_pts)
    eta = -(u ** (-1.0 / 3.0))
    pts_x = []
    while len(pts_x) < n_pts:
        x = rng.uniform(-R, R, size=3)
        if np.dot(x, x) <= R * R:
            pts_x.append(x)
    x = np.array(pts_x)
    order = np.argsort(eta)
    eta, x = eta[order], x[order]
    dt = eta[None, :] - eta[:, None]
    dr2 = np.sum((x[None, :, :] - x[:, None, :]) ** 2, axis=2)
    C = (dt > 0.0) & (dt * dt >= dr2)
    r_bdy = np.linalg.norm(x, axis=1) / R
    return eta, x, C, r_bdy


def sprinkle_kasner_4d(rng, n_pts, t_min=0.2, t_max=2.2, R=0.7, p=(-1.0/3.0, 2.0/3.0, 2.0/3.0)):
    p1, p2, p3 = p
    u = rng.uniform(t_min ** 2, t_max ** 2, size=n_pts)
    t = np.sqrt(u)
    pts_x = []
    while len(pts_x) < n_pts:
        x = rng.uniform(-R, R, size=3)
        if np.dot(x, x) <= R * R:
            pts_x.append(x)
    x = np.array(pts_x)
    order = np.argsort(t)
    t, x = t[order], x[order]
    t1, t2 = t[:, None], t[None, :]
    mask = t2 > t1
    eps = 1e-12
    H1 = (t2 ** (1.0 - p1) - t1 ** (1.0 - p1)) / (1.0 - p1)
    H2 = (t2 ** (1.0 - p2) - t1 ** (1.0 - p2)) / (1.0 - p2)
    H3 = (t2 ** (1.0 - p3) - t1 ** (1.0 - p3)) / (1.0 - p3)
    dx = x[None, :, 0] - x[:, None, 0]
    dy = x[None, :, 1] - x[:, None, 1]
    dz = x[None, :, 2] - x[:, None, 2]
    norm2 = (
        (dx / np.where(mask, H1, eps)) ** 2
        + (dy / np.where(mask, H2, eps)) ** 2
        + (dz / np.where(mask, H3, eps)) ** 2
    )
    C = mask & (norm2 <= 1.0)
    r_bdy = np.linalg.norm(x, axis=1) / R
    return t, x, C, r_bdy


def causal_to_hasse_adj(C):
    Ci = C.astype(np.int32)
    C2 = Ci @ Ci
    L = (Ci == 1) & (C2 == 0)
    A = (L | L.T).astype(np.int32)
    np.fill_diagonal(A, 0)
    return A


def is_connected(adj):
    n = adj.shape[0]
    seen = {0}
    q = deque([0])
    while q:
        u = q.popleft()
        for v in np.where(adj[u] > 0)[0]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return len(seen) == n


def estimate_peak_legs_greedy(edges, n_tot, n_bdy):
    """Estimate maximum intermediate tensor rank under greedy min-rank contraction."""
    node_legs = [set() for _ in range(n_tot)]
    next_leg = 0
    for u, v in edges:
        node_legs[u].add(next_leg)
        node_legs[v].add(next_leg)
        next_leg += 1
    open_set = set()
    for b in range(n_bdy):
        node_legs[b].add(next_leg)
        open_set.add(next_leg)
        next_leg += 1

    items = list(node_legs)
    peak = max(len(s) for s in items)
    while len(items) > 1:
        best_pair = None
        best_cost = None
        n = len(items)
        leg_counts = {}
        for s in items:
            for l in s:
                leg_counts[l] = leg_counts.get(l, 0) + 1
        for i in range(n):
            si = items[i]
            for j in range(i + 1, n):
                sj = items[j]
                common = si & sj
                if not common:
                    continue
                out_legs = (si | sj) - {l for l in common if leg_counts[l] == 2 and l not in open_set}
                cost = (len(out_legs), len(si) + len(sj))
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j, out_legs)
        if best_pair is None:
            i, j = 0, 1
            out_legs = items[i] | items[j]
        else:
            i, j, out_legs = best_pair
        if len(out_legs) > peak:
            peak = len(out_legs)
        items.pop(j)
        items.pop(i)
        items.append(out_legs)
    return peak


def sample_causal_set_graph(rng, geom, n_bdy=8, n_bulk=6, max_deg_cap=6, max_peak_legs=11, max_tries=5000):
    n_pts = n_bdy + n_bulk
    for _ in range(max_tries):
        if geom == "minkowski":
            t, x, C, r_bdy = sprinkle_minkowski_4d(rng, n_pts)
        elif geom == "ds4":
            t, x, C, r_bdy = sprinkle_ds4_flat(rng, n_pts)
        elif geom == "kasner":
            t, x, C, r_bdy = sprinkle_kasner_4d(rng, n_pts)
        else:
            raise ValueError(f"Unknown geometry: {geom}")

        adj = causal_to_hasse_adj(C)
        degs = adj.sum(axis=1)
        if np.any(degs == 0) or np.max(degs) > max_deg_cap:
            continue
        if not is_connected(adj):
            continue
        idx_sorted = np.argsort(r_bdy)
        bulk_nodes = sorted(idx_sorted[:n_bulk].tolist())
        bdy_nodes = sorted(idx_sorted[n_bulk:].tolist())
        perm = bdy_nodes + bulk_nodes
        adj_p = adj[np.ix_(perm, perm)]
        edges_p = [(i, j) for i in range(n_pts) for j in range(i + 1, n_pts) if adj_p[i, j] > 0]
        peak_legs = estimate_peak_legs_greedy(edges_p, n_pts, n_bdy)
        if peak_legs > max_peak_legs:
            continue
        c_frac = float(C.sum()) / (n_pts * (n_pts - 1) / 2.0)
        return {
            "geom": geom,
            "n_bdy": n_bdy,
            "n_bulk": n_bulk,
            "adj": adj_p,
            "edges": edges_p,
            "n_links": len(edges_p),
            "peak_legs": peak_legs,
            "causal_frac": c_frac,
            "degs": adj_p.sum(axis=1).tolist(),
        }
    raise RuntimeError(f"Failed to sample graph for {geom} (n_bdy={n_bdy}, max_peak_legs={max_peak_legs})")


# ---------------------------------------------------------------------------
# 2. Exact Graph Min-Cut & Shortest Paths
# ---------------------------------------------------------------------------

def build_mincut_capacity_matrix(adj, n_bdy, extra_bdy_cap=1):
    n_tot = adj.shape[0]
    n_aug = n_tot + n_bdy + 2
    cap = np.zeros((n_aug, n_aug), dtype=np.int32)
    cap[:n_tot, :n_tot] = adj
    for b in range(n_bdy):
        term = n_tot + b
        cap[b, term] = extra_bdy_cap
        cap[term, b] = extra_bdy_cap
    return cap, n_tot + n_bdy, n_tot + n_bdy + 1


def compute_rt_cut(adj, n_bdy, A_indices):
    if len(A_indices) == 0 or len(A_indices) == n_bdy:
        return 0
    cap, S, T = build_mincut_capacity_matrix(adj, n_bdy, extra_bdy_cap=1)
    n_tot = adj.shape[0]
    A_set = set(A_indices)
    INF = 10000
    for b in range(n_bdy):
        term = n_tot + b
        if b in A_set:
            cap[S, term] = INF
        else:
            cap[term, T] = INF
    return int(maximum_flow(csr_matrix(cap), S, T).flow_value)


def compute_ew_cuts(adj, n_bdy, v_bulk, A_indices, cap_bulk=1):
    cap, S, T = build_mincut_capacity_matrix(adj, n_bdy, extra_bdy_cap=1)
    n_tot = adj.shape[0]
    A_set = set(A_indices)
    INF = 10000
    for b in range(n_bdy):
        term = n_tot + b
        if b in A_set:
            cap[S, term] = INF
        else:
            cap[term, T] = INF
    cap_in = cap.copy()
    cap_in[S, v_bulk] += cap_bulk
    c_in = int(maximum_flow(csr_matrix(cap_in), S, T).flow_value)

    cap_out = cap.copy()
    cap_out[v_bulk, T] += cap_bulk
    c_out = int(maximum_flow(csr_matrix(cap_out), S, T).flow_value)
    return c_in, c_out


def shortest_path_distances(adj, src):
    n = adj.shape[0]
    dist = np.full(n, 999, dtype=np.int32)
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in np.where(adj[u] > 0)[0]:
            if dist[v] == 999:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


# ---------------------------------------------------------------------------
# 3. Exact Haar RTN Contraction
# ---------------------------------------------------------------------------

def haar_random_tensor(rng, shape, dtype=np.complex128):
    size = int(np.prod(shape))
    z = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    z /= np.linalg.norm(z)
    return z.astype(dtype).reshape(shape)


def contract_rtn_exact(tensors_and_legs, open_legs):
    items = [(t, list(legs)) for t, legs in tensors_and_legs]
    open_set = set(open_legs)
    while len(items) > 1:
        best_pair = None
        best_cost = None
        best_common = None
        n = len(items)
        leg_counts = {}
        for _, legs in items:
            for l in legs:
                leg_counts[l] = leg_counts.get(l, 0) + 1
        for i in range(n):
            ti, li = items[i]
            si = set(li)
            for j in range(i + 1, n):
                tj, lj = items[j]
                sj = set(lj)
                common = si & sj
                if not common:
                    continue
                out_legs = (si | sj) - {l for l in common if leg_counts[l] == 2 and l not in open_set}
                dim_map = {}
                for ax, l in enumerate(li):
                    dim_map[l] = ti.shape[ax]
                for ax, l in enumerate(lj):
                    dim_map[l] = tj.shape[ax]
                out_size = 1
                for l in out_legs:
                    out_size *= dim_map[l]
                cost = (out_size, ti.size + tj.size)
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
                    best_common = common
        if best_pair is None:
            i, j = 0, 1
            ti, li = items[i]
            tj, lj = items[j]
            out_t = np.multiply.outer(ti, tj)
            out_l = li + lj
        else:
            i, j = best_pair
            ti, li = items[i]
            tj, lj = items[j]
            axes_i = [li.index(l) for l in best_common]
            axes_j = [lj.index(l) for l in best_common]
            out_t = np.tensordot(ti, tj, axes=(axes_i, axes_j))
            rem_i = [l for k, l in enumerate(li) if k not in axes_i]
            rem_j = [l for k, l in enumerate(lj) if k not in axes_j]
            out_l = rem_i + rem_j
        items.pop(j)
        items.pop(i)
        items.append((out_t, out_l))
    final_t, final_l = items[0]
    perm = [final_l.index(l) for l in open_legs]
    return np.transpose(final_t, perm)


def build_haar_rtn_state(graph, chi, rng, bulk_ref_node=None, d_bulk=2):
    n_bdy = graph["n_bdy"]
    n_tot = graph["adj"].shape[0]
    edges = graph["edges"]
    node_legs = [[] for _ in range(n_tot)]
    next_leg = 0
    for u, v in edges:
        node_legs[u].append(next_leg)
        node_legs[v].append(next_leg)
        next_leg += 1
    open_legs = []
    for b in range(n_bdy):
        node_legs[b].append(next_leg)
        open_legs.append(next_leg)
        next_leg += 1
    ref_leg = None
    if bulk_ref_node is not None:
        ref_leg = next_leg
        node_legs[bulk_ref_node].append(ref_leg)
        open_legs = [ref_leg] + open_legs
        next_leg += 1
    tensors_and_legs = []
    for node in range(n_tot):
        legs = node_legs[node]
        shape = [d_bulk if (ref_leg is not None and l == ref_leg) else chi for l in legs]
        tensors_and_legs.append((haar_random_tensor(rng, tuple(shape)), legs))
    psi = contract_rtn_exact(tensors_and_legs, open_legs)
    norm = np.linalg.norm(psi)
    if norm > 0:
        psi = psi / norm
    return psi


# ---------------------------------------------------------------------------
# 4. Exact Entropies, Decoupling & Petz Recovery Fidelity
# ---------------------------------------------------------------------------

def ee_from_state(psi, keep_axes, d_list):
    n = len(d_list)
    if len(keep_axes) == 0 or len(keep_axes) == n:
        return 0.0
    comp_axes = [i for i in range(n) if i not in keep_axes]
    d_keep = int(np.prod([d_list[i] for i in keep_axes]))
    d_comp = int(np.prod([d_list[i] for i in comp_axes]))
    if d_keep <= d_comp:
        perm = list(keep_axes) + comp_axes
        mat = np.transpose(psi, perm).reshape(d_keep, d_comp)
        rho = mat @ mat.conj().T
    else:
        perm = comp_axes + list(keep_axes)
        mat = np.transpose(psi, perm).reshape(d_comp, d_keep)
        rho = mat @ mat.conj().T
    p = np.linalg.eigvalsh(rho)
    p = p[p > 1e-15]
    p = p / np.sum(p)
    return float(-np.sum(p * np.log(p)))


def entropy_from_rho(rho):
    evals = np.linalg.eigvalsh(rho)
    evals = evals[evals > 1e-15]
    evals = evals / np.sum(evals)
    return float(-np.sum(evals * np.log(evals)))


def trace_distance_from_product(rho_AB, d_A, d_B):
    reshaped = rho_AB.reshape(d_A, d_B, d_A, d_B)
    rho_A = np.trace(reshaped, axis1=1, axis2=3)
    rho_B = np.trace(reshaped, axis1=0, axis2=2)
    diff = rho_AB - np.kron(rho_A, rho_B)
    evals = np.linalg.eigvalsh(0.5 * (diff + diff.conj().T))
    return float(0.5 * np.sum(np.abs(evals)))


def petz_fidelity_exact(psi_RB, A_bdy_axes, d_bulk, chi, n_bdy):
    d_list = [d_bulk] + [chi] * n_bdy
    A_axes = [a + 1 for a in A_bdy_axes]
    Ac_axes = [a + 1 for a in range(n_bdy) if a not in A_bdy_axes]
    d_A = int(chi ** len(A_axes))
    d_Ac = int(chi ** len(Ac_axes))

    mat_R = psi_RB.reshape(d_bulk, d_A * d_Ac)
    rho_R = mat_R @ mat_R.conj().T
    rho_R /= np.trace(rho_R).real
    S_R_nats = entropy_from_rho(rho_R)

    if len(A_axes) == 0:
        S_A, S_RA, F_petz, D_dec = 0.0, S_R_nats, 1.0 / (d_bulk * d_bulk), 0.0
    elif len(A_axes) == n_bdy:
        S_A, S_RA, D_dec = S_R_nats, 0.0, 0.0
        s = np.linalg.svd(mat_R, compute_uv=False)
        F_petz = float((np.sum(s) ** 2) / d_bulk)
    else:
        S_RA = ee_from_state(psi_RB, [0] + A_axes, d_list)
        perm_A_RAc = A_axes + [0] + Ac_axes
        M_A_RAc = np.transpose(psi_RB, perm_A_RAc).reshape(d_A, d_bulk * d_Ac)
        if d_A <= d_bulk * d_Ac:
            rho_A = M_A_RAc @ M_A_RAc.conj().T
            ev, U = np.linalg.eigh(rho_A)
            mask = ev > 1e-13
            ev_pos = ev[mask]
            ev_n = ev_pos / np.sum(ev_pos)
            S_A = float(-np.sum(ev_n * np.log(ev_n)))
            W = U[:, mask].conj().T @ M_A_RAc
            Q_a = (ev_pos ** (-0.25))[:, None] * W
        else:
            G_big = M_A_RAc.conj().T @ M_A_RAc
            ev, V = np.linalg.eigh(G_big)
            mask = ev > 1e-13
            ev_pos = ev[mask]
            ev_n = ev_pos / np.sum(ev_pos)
            S_A = float(-np.sum(ev_n * np.log(ev_n)))
            Q_a = (ev_pos ** 0.25)[:, None] * V[:, mask].conj().T

        r_A = Q_a.shape[0]
        Q_mat = Q_a.reshape(r_A, d_bulk, d_Ac).transpose(1, 0, 2).reshape(d_bulk * r_A, d_Ac)
        G = (Q_mat.conj().T @ Q_mat) if (d_Ac <= d_bulk * r_A) else (Q_mat @ Q_mat.conj().T)
        F_petz = float(np.sum(np.abs(G) ** 2) / d_bulk)

        if d_bulk * d_Ac <= 256:
            rho_RAc = M_A_RAc.conj().T @ M_A_RAc
            tr = np.trace(rho_RAc).real
            if tr > 0:
                rho_RAc /= tr
            D_dec = trace_distance_from_product(rho_RAc, d_bulk, d_Ac)
        else:
            D_dec = float("nan")

    I_c_bits = (S_A - S_RA) / math.log(2.0)
    return {
        "I_c_bits": float(I_c_bits),
        "I_c_norm": float(I_c_bits / math.log2(d_bulk)),
        "D_dec": float(D_dec),
        "F_petz": float(np.clip(F_petz, 0.0, 1.0)),
        "S_R_bits": float(S_R_nats / math.log(2.0)),
    }


def verify_petz_formula():
    rng = np.random.default_rng(123)
    d_R = 2
    psi2 = haar_random_tensor(rng, (d_R, 3, 3))
    res2 = petz_fidelity_exact(psi2, [0], d_R, 3, 2)
    M = psi2.reshape(d_R * 3, 3)
    rho_RA = M @ M.conj().T
    rho_A = np.trace(rho_RA.reshape(d_R, 3, d_R, 3), axis1=0, axis2=2)
    ev, ec = np.linalg.eigh(rho_A)
    rho_A_mhalf = ec @ np.diag(np.where(ev > 1e-12, ev ** (-0.5), 0.0)) @ ec.conj().T
    op = np.kron(np.eye(d_R), rho_A_mhalf)
    F_direct = np.real(np.trace(rho_RA @ op @ rho_RA @ op)) / d_R
    assert abs(res2["F_petz"] - F_direct) < 1e-10

    psi3 = haar_random_tensor(rng, (2, 4, 4, 4))
    res3 = petz_fidelity_exact(psi3, [0, 1], 2, 4, 3)
    M3 = psi3.reshape(2 * 16, 4)
    rho_RA3 = M3 @ M3.conj().T
    rho_A3 = np.trace(rho_RA3.reshape(2, 16, 2, 16), axis1=0, axis2=2)
    ev3, ec3 = np.linalg.eigh(rho_A3)
    rho_A3_mh = ec3 @ np.diag(np.where(ev3 > 1e-12, ev3 ** (-0.5), 0.0)) @ ec3.conj().T
    op3 = np.kron(np.eye(2), rho_A3_mh)
    F_direct3 = np.real(np.trace(rho_RA3 @ op3 @ rho_RA3 @ op3)) / 2
    assert abs(res3["F_petz"] - F_direct3) < 1e-10

    psi_id = np.zeros((2, 2), dtype=np.complex128)
    psi_id[0, 0] = psi_id[1, 1] = 1.0 / math.sqrt(2.0)
    assert abs(petz_fidelity_exact(psi_id, [0], 2, 2, 1)["F_petz"] - 1.0) < 1e-10

    psi_er = np.zeros((2, 2, 2), dtype=np.complex128)
    psi_er[0, 0, 0] = psi_er[1, 0, 1] = 1.0 / math.sqrt(2.0)
    assert abs(petz_fidelity_exact(psi_er, [0], 2, 2, 2)["F_petz"] - 0.25) < 1e-10
    print("[UNIT TEST PASS] Exact Petz fidelity (both branches + limits) verified (max err < 1e-10).")


def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    gt = sum(int(np.sum(xi > y)) for xi in x)
    lt = sum(int(np.sum(xi < y)) for xi in x)
    return float((gt - lt) / (len(x) * len(y)))


def mwu_summary(x, y):
    stat, p = mannwhitneyu(x, y, alternative="two-sided")
    return {
        "U": float(stat),
        "p": float(p),
        "delta": cliffs_delta(x, y),
        "mean_x": float(np.mean(x)),
        "mean_y": float(np.mean(y)),
        "sig3": bool(p < 0.0027),
    }


def ols_fit(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xm, ym = x.mean(), y.mean()
    ss_xx = np.sum((x - xm) ** 2)
    ss_yy = np.sum((y - ym) ** 2)
    if ss_xx == 0 or ss_yy == 0:
        return 0.0, ym, 0.0
    slope = float(np.sum((x - xm) * (y - ym)) / ss_xx)
    intercept = float(ym - slope * xm)
    r2 = float(1.0 - np.sum((y - (slope * x + intercept)) ** 2) / ss_yy)
    return slope, intercept, r2


def residualize_on_links(chi_metrics, graphs_by_geom, key):
    """OLS-residualize metric `key` on Hasse link count `n_links` across all 3 geometries."""
    geoms = ["minkowski", "ds4", "kasner"]
    all_x, all_y = [], []
    for g in geoms:
        all_x.extend([gr["n_links"] for gr in graphs_by_geom[g]])
        all_y.extend(chi_metrics[g][key])
    sl, ic, r2 = ols_fit(all_x, all_y)
    resid = {}
    for g in geoms:
        xs = np.array([gr["n_links"] for gr in graphs_by_geom[g]], dtype=float)
        ys = np.array(chi_metrics[g][key], dtype=float)
        resid[g] = (ys - (sl * xs + ic)).tolist()
    return resid, r2


# ---------------------------------------------------------------------------
# 5. Experiment Runners
# ---------------------------------------------------------------------------

def run_part1_block(label, graphs_by_geom, chis, seed=20261221):
    print("\n" + "=" * 78)
    print(f"PART 1 ({label}): chis={list(chis)}")
    print("=" * 78)
    rng = np.random.default_rng(seed)
    geoms = ["minkowski", "ds4", "kasner"]
    n_bdy = graphs_by_geom["minkowski"][0]["n_bdy"]

    cuts_1 = [(i,) for i in range(n_bdy)]
    cuts_2 = list(combinations(range(n_bdy), 2))
    cuts_3 = list(combinations(range(n_bdy), 3))
    cuts_4 = [c for c in combinations(range(n_bdy), 4) if 0 in c] if n_bdy >= 8 else []
    rt_cuts = cuts_1 + cuts_2 + cuts_3 + cuts_4

    mincuts = {
        g: [[compute_rt_cut(gr["adj"], n_bdy, c) for c in rt_cuts] for gr in graphs_by_geom[g]]
        for g in geoms
    }

    pairs_22 = []
    step = 4 if n_bdy >= 8 else 2
    for a in cuts_2[::step]:
        rem = [x for x in range(n_bdy) if x not in a]
        for b in combinations(rem, 2):
            if a < b:
                pairs_22.append((a, b))

    results = {"rt_scaling": {}, "metrics": {}, "mwu_raw": {}, "mwu_link_resid": {}, "page_baseline": {}}

    for chi in chis:
        p_rng = np.random.default_rng(9000 + 10 * n_bdy + chi)
        d_list = [chi] * n_bdy
        i3_page, iab_page = [], []
        n_page = 25 if (chi == 4 and n_bdy >= 6) else 30
        for _ in range(n_page):
            psi_p = haar_random_tensor(p_rng, tuple(d_list))
            s1 = [ee_from_state(psi_p, [i], d_list) for i in range(n_bdy)]
            s2 = {c: ee_from_state(psi_p, list(c), d_list) for c in cuts_2}
            s3 = {c: ee_from_state(psi_p, list(c), d_list) for c in cuts_3}
            log_chi = math.log(chi)
            for i, j in cuts_2:
                iab_page.append((s1[i] + s1[j] - s2[(i, j)]) / log_chi)
            for i, j, k in cuts_3:
                i3 = s1[i] + s1[j] + s1[k] - s2[(i, j)] - s2[(i, k)] - s2[(j, k)] + s3[(i, j, k)]
                i3_page.append(i3 / log_chi)
        results["page_baseline"][str(chi)] = {
            "IAB_11_mean": float(np.mean(iab_page)),
            "I3_111_mean": float(np.mean(i3_page)),
            "I3_111_neg_frac": float(np.mean(np.array(i3_page) < 0)),
        }
        print(f"  Page baseline (N_bdy={n_bdy}, chi={chi}): <I(1:1)>/log(chi)={np.mean(iab_page):.5f}, "
              f"<I_3(1:1:1)>/log(chi)={np.mean(i3_page):.5f}, neg%={100*np.mean(np.array(i3_page)<0):.1f}%")

    for chi in chis:
        t0 = time.time()
        d_list = [chi] * n_bdy
        log_chi = math.log(chi)
        pooled_mc, pooled_S = [], []
        chi_metrics, chi_rt = {}, {}

        for g in geoms:
            g_mc, g_S = [], []
            per_graph = {
                "S1": [], "S2": [], "S3": [],
                "IAB_11": [], "IAB_11_max": [], "IAB_22": [],
                "I3_111": [], "I3_111_min": [], "I3_111_neg_frac": [],
                "rt_slope": [], "rt_r2": [],
            }
            for idx, gr in enumerate(graphs_by_geom[g]):
                psi = build_haar_rtn_state(gr, chi, rng)
                S_map = {c: ee_from_state(psi, list(c), d_list) for c in rt_cuts}
                mc_list = mincuts[g][idx]
                S_norm_list = [S_map[c] / log_chi for c in rt_cuts]
                g_mc.extend(mc_list)
                g_S.extend(S_norm_list)
                pooled_mc.extend(mc_list)
                pooled_S.extend(S_norm_list)

                max_viol = max(sn - m for sn, m in zip(S_norm_list, mc_list))
                if max_viol > 1e-6:
                    print(f"  [WARN] RT bound violation {max_viol:.2e} at {g} idx={idx} chi={chi}")

                sl, ic, r2 = ols_fit(mc_list, S_norm_list)
                per_graph["rt_slope"].append(sl)
                per_graph["rt_r2"].append(r2)
                per_graph["S1"].append(float(np.mean([S_map[c] / log_chi for c in cuts_1])))
                per_graph["S2"].append(float(np.mean([S_map[c] / log_chi for c in cuts_2])))
                per_graph["S3"].append(float(np.mean([S_map[c] / log_chi for c in cuts_3])))

                iab_11 = [(S_map[(i,)] + S_map[(j,)] - S_map[(i, j)]) / log_chi for i, j in cuts_2]
                per_graph["IAB_11"].append(float(np.mean(iab_11)))
                per_graph["IAB_11_max"].append(float(np.max(iab_11)))

                iab_22 = []
                for a, b in pairs_22:
                    ab = tuple(sorted(a + b))
                    if ab in S_map:
                        s_ab = S_map[ab]
                    else:
                        comp = tuple(sorted(set(range(n_bdy)) - set(ab)))
                        s_ab = S_map[comp] if comp in S_map else ee_from_state(psi, list(ab), d_list)
                    iab_22.append((S_map[a] + S_map[b] - s_ab) / log_chi)
                per_graph["IAB_22"].append(float(np.mean(iab_22)))

                i3_list = [
                    (S_map[(i,)] + S_map[(j,)] + S_map[(k,)]
                     - S_map[(i, j)] - S_map[(i, k)] - S_map[(j, k)]
                     + S_map[(i, j, k)]) / log_chi
                    for i, j, k in cuts_3
                ]
                i3_arr = np.array(i3_list)
                per_graph["I3_111"].append(float(np.mean(i3_arr)))
                per_graph["I3_111_min"].append(float(np.min(i3_arr)))
                per_graph["I3_111_neg_frac"].append(float(np.mean(i3_arr < -1e-12)))

            sl_g, ic_g, r2_g = ols_fit(g_mc, g_S)
            chi_rt[g] = {"slope": sl_g, "intercept": ic_g, "R2": r2_g}
            chi_metrics[g] = per_graph

        sl_p, ic_p, r2_p = ols_fit(pooled_mc, pooled_S)
        chi_rt["pooled"] = {"slope": sl_p, "intercept": ic_p, "R2": r2_p}
        results["rt_scaling"][str(chi)] = chi_rt
        results["metrics"][str(chi)] = {
            g: {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in chi_metrics[g].items()}
            for g in geoms
        }

        pairs = [("ds4", "minkowski"), ("ds4", "kasner"), ("minkowski", "kasner")]
        metric_keys = ["S1", "S2", "S3", "IAB_11", "IAB_11_max", "IAB_22", "I3_111", "I3_111_min", "I3_111_neg_frac"]
        mwu_raw = {}
        mwu_res = {}
        for mk in metric_keys:
            mwu_raw[mk] = {f"{g1}_vs_{g2}": mwu_summary(chi_metrics[g1][mk], chi_metrics[g2][mk]) for g1, g2 in pairs}
            resid, r2_links = residualize_on_links(chi_metrics, graphs_by_geom, mk)
            mwu_res[mk] = {"r2_links": r2_links}
            for g1, g2 in pairs:
                mwu_res[mk][f"{g1}_vs_{g2}"] = mwu_summary(resid[g1], resid[g2])
        results["mwu_raw"][str(chi)] = mwu_raw
        results["mwu_link_resid"][str(chi)] = mwu_res

        print(f"\n--- chi = {chi} (elapsed {time.time() - t0:.1f}s) ---")
        print(f"  Pooled RT fit S/log(chi) vs cut_RT: slope={sl_p:.4f}, intercept={ic_p:.4f}, R^2={r2_p:.4f}")
        for g in geoms:
            rt_g = chi_rt[g]
            m_g = results["metrics"][str(chi)][g]
            print(f"  {g:10s}: RT slope={rt_g['slope']:.4f}, R^2={rt_g['R2']:.4f} | "
                  f"S1={m_g['S1']['mean']:.4f}, S2={m_g['S2']['mean']:.4f}, "
                  f"I(1:1)={m_g['IAB_11']['mean']:.5f}, I(2:2)={m_g['IAB_22']['mean']:.5f}, "
                  f"I3={m_g['I3_111']['mean']:.5f}, neg%={100*m_g['I3_111_neg_frac']['mean']:.1f}%")
        print("  RAW MWU >3-sigma (p < 0.0027):")
        for mk in ["S1", "S2", "IAB_11", "IAB_22", "I3_111"]:
            hits = [f"{pn} p={st['p']:.2e} (d={st['delta']:+.2f})" for pn, st in mwu_raw[mk].items() if st["sig3"]]
            print(f"    {mk:8s}: " + ("; ".join(hits) if hits else "none"))
        print("  LINK-RESIDUALIZED MWU (p < 0.05; *** = >3-sigma):")
        for mk in ["S1", "S2", "IAB_11", "IAB_22", "I3_111"]:
            hits = []
            for pn, st in mwu_res[mk].items():
                if pn == "r2_links":
                    continue
                if st["p"] < 0.05:
                    tag = "***" if st["sig3"] else ""
                    hits.append(f"{pn} p={st['p']:.2e}{tag}")
            r2l = mwu_res[mk]["r2_links"]
            print(f"    {mk:8s} (R2_links={r2l:.3f}): " + ("; ".join(hits) if hits else "none"))

    return results


def run_part2(graphs_by_geom, chis=(2, 3), d_bulk=2, n_graphs_per_geom=30, seed=20261222):
    print("\n" + "=" * 78)
    print(f"PART 2: Bulk-to-Boundary Reconstruction (Hayden-Preskill / Petz, d_bulk={d_bulk})")
    print("=" * 78)
    rng = np.random.default_rng(seed)
    geoms = ["minkowski", "ds4", "kasner"]
    n_bdy = graphs_by_geom["minkowski"][0]["n_bdy"]
    n_bulk = graphs_by_geom["minkowski"][0]["n_bulk"]

    results = {"by_chi": {}, "radial_tests": {}, "mincut_alignment": {}}

    for chi in chis:
        t0 = time.time()
        print(f"\n--- Bulk Reconstruction at chi = {chi}, d_bulk = {d_bulk} ---")
        records = []
        for g in geoms:
            for idx in range(n_graphs_per_geom):
                gr = graphs_by_geom[g][idx]
                adj = gr["adj"]
                bulk_scores = []
                for v in range(n_bdy, n_bdy + n_bulk):
                    dvec = shortest_path_distances(adj, v)[:n_bdy]
                    bulk_scores.append((int(np.min(dvec)), float(np.mean(dvec)), -int(adj[v].sum()), v))
                bulk_scores.sort()
                v_near, v_deep = bulk_scores[0][3], bulk_scores[-1][3]
                d_near_min, d_near_mean = bulk_scores[0][0], bulk_scores[0][1]
                d_deep_min, d_deep_mean = bulk_scores[-1][0], bulk_scores[-1][1]

                for role, v_node, d_min, d_mean in [
                    ("near_bdy", v_near, d_near_min, d_near_mean),
                    ("deep_bulk", v_deep, d_deep_min, d_deep_mean),
                ]:
                    psi_RB = build_haar_rtn_state(gr, chi, rng, bulk_ref_node=v_node, d_bulk=d_bulk)
                    d_to_bdy = shortest_path_distances(adj, v_node)[:n_bdy]
                    bdy_order = np.argsort(d_to_bdy).tolist()

                    for k in range(1, n_bdy):
                        subsets = [
                            ("closest", sorted(bdy_order[:k])),
                            ("farthest", sorted(bdy_order[-k:])),
                            ("random", sorted(rng.choice(n_bdy, size=k, replace=False).tolist())),
                        ]
                        for subset_kind, A in subsets:
                            met = petz_fidelity_exact(psi_RB, A, d_bulk, chi, n_bdy)
                            c_in, c_out = compute_ew_cuts(adj, n_bdy, v_node, A, cap_bulk=1)
                            records.append({
                                "geom": g, "graph_idx": idx, "role": role,
                                "v_min_dist": d_min, "v_mean_dist": d_mean,
                                "k": k, "subset_kind": subset_kind,
                                "I_c_bits": met["I_c_bits"], "D_dec": met["D_dec"],
                                "F_petz": met["F_petz"], "S_R_bits": met["S_R_bits"],
                                "c_in": c_in, "c_out": c_out, "cut_diff": c_out - c_in,
                                "in_ew": (c_in < c_out), "tie_ew": (c_in == c_out),
                            })

        summary_k = {}
        for sk in ["closest", "random", "farthest"]:
            summary_k[sk] = {}
            for role in ["near_bdy", "deep_bulk"]:
                summary_k[sk][role] = {}
                for k in range(1, n_bdy):
                    sub = [r for r in records if r["subset_kind"] == sk and r["role"] == role and r["k"] == k]
                    f_vals = [r["F_petz"] for r in sub]
                    ic_vals = [r["I_c_bits"] for r in sub]
                    dd_vals = [r["D_dec"] for r in sub if not math.isnan(r["D_dec"])]
                    summary_k[sk][role][str(k)] = {
                        "n": len(sub),
                        "I_c_mean": float(np.mean(ic_vals)),
                        "F_petz_mean": float(np.mean(f_vals)),
                        "D_dec_mean": float(np.mean(dd_vals)) if dd_vals else None,
                        "ew_in_frac": float(np.mean([r["in_ew"] for r in sub])),
                        "rec_F50_frac": float(np.mean([x >= 0.5 for x in f_vals])),
                        "rec_Ic0_frac": float(np.mean([x > 0.0 for x in ic_vals])),
                    }

        for sk in ["closest", "random"]:
            print(f"\n  Subset placement = {sk.upper()} ({n_graphs_per_geom}x3 = {3*n_graphs_per_geom} graphs):")
            print(f"  {'|A|':>3s} | {'Near I_c':>8s} {'Near F_P':>8s} {'Near EW%':>8s} {'Near D_dec':>10s} | "
                  f"{'Deep I_c':>8s} {'Deep F_P':>8s} {'Deep EW%':>8s} {'Deep D_dec':>10s}")
            print("  " + "-" * 86)
            for k in range(1, n_bdy):
                rn = summary_k[sk]["near_bdy"][str(k)]
                rd = summary_k[sk]["deep_bulk"][str(k)]
                dn = f"{rn['D_dec_mean']:.4f}" if rn["D_dec_mean"] is not None else "   n/a"
                dd = f"{rd['D_dec_mean']:.4f}" if rd["D_dec_mean"] is not None else "   n/a"
                print(f"  {k:3d} | {rn['I_c_mean']:+8.4f} {rn['F_petz_mean']:8.4f} {100*rn['ew_in_frac']:7.1f}% {dn:>10s} | "
                      f"{rd['I_c_mean']:+8.4f} {rd['F_petz_mean']:8.4f} {100*rd['ew_in_frac']:7.1f}% {dd:>10s}")

        all_diff = np.array([r["cut_diff"] for r in records])
        all_ic = np.array([r["I_c_bits"] for r in records])
        all_fp = np.array([r["F_petz"] for r in records])
        r_ic, p_ic = spearmanr(all_diff, all_ic)
        r_fp, p_fp = spearmanr(all_diff, all_fp)

        non_tie = [r for r in records if not r["tie_ew"]]
        acc_ic = float(np.mean([(r["in_ew"] == (r["I_c_bits"] > 0.0)) for r in non_tie])) if non_tie else float("nan")
        acc_fp = float(np.mean([(r["in_ew"] == (r["F_petz"] >= 0.5)) for r in non_tie])) if non_tie else float("nan")

        in_rec = [r for r in records if r["cut_diff"] > 0]
        tie_rec = [r for r in records if r["cut_diff"] == 0]
        out_rec = [r for r in records if r["cut_diff"] < 0]

        results["mincut_alignment"][str(chi)] = {
            "spearman_cutdiff_Ic": float(r_ic), "p_cutdiff_Ic": float(p_ic),
            "spearman_cutdiff_Fpetz": float(r_fp), "p_cutdiff_Fpetz": float(p_fp),
            "n_non_tie": len(non_tie), "n_total": len(records),
            "acc_ew_vs_Ic0": acc_ic, "acc_ew_vs_F50": acc_fp,
            "in_ew_mean_Ic": float(np.mean([r["I_c_bits"] for r in in_rec])) if in_rec else None,
            "in_ew_mean_Fp": float(np.mean([r["F_petz"] for r in in_rec])) if in_rec else None,
            "tie_ew_mean_Ic": float(np.mean([r["I_c_bits"] for r in tie_rec])) if tie_rec else None,
            "tie_ew_mean_Fp": float(np.mean([r["F_petz"] for r in tie_rec])) if tie_rec else None,
            "out_ew_mean_Ic": float(np.mean([r["I_c_bits"] for r in out_rec])) if out_rec else None,
            "out_ew_mean_Fp": float(np.mean([r["F_petz"] for r in out_rec])) if out_rec else None,
            "n_in": len(in_rec), "n_tie": len(tie_rec), "n_out": len(out_rec),
        }

        print(f"\n  Min-cut EW alignment (chi={chi}):")
        print(f"    Spearman(c_out - c_in, I_c)    = {r_ic:+.4f} (p={p_ic:.2e})")
        print(f"    Spearman(c_out - c_in, F_petz) = {r_fp:+.4f} (p={p_fp:.2e})")
        print(f"    Non-tie acc: EW vs (I_c>0) = {100*acc_ic:.1f}%, EW vs (F>=0.5) = {100*acc_fp:.1f}% (n={len(non_tie)}/{len(records)})")
        if in_rec and tie_rec and out_rec:
            print(f"    By graph wedge: IN(n={len(in_rec)}) I_c={np.mean([r['I_c_bits'] for r in in_rec]):+.4f}, F_P={np.mean([r['F_petz'] for r in in_rec]):.4f} | "
                  f"TIE(n={len(tie_rec)}) I_c={np.mean([r['I_c_bits'] for r in tie_rec]):+.4f}, F_P={np.mean([r['F_petz'] for r in tie_rec]):.4f} | "
                  f"OUT(n={len(out_rec)}) I_c={np.mean([r['I_c_bits'] for r in out_rec]):+.4f}, F_P={np.mean([r['F_petz'] for r in out_rec]):.4f}")

        rad = {}
        for sk in ["closest", "random"]:
            rad[sk] = {}
            for k in [2, 3, 4, 5, 6]:
                xn = [r["F_petz"] for r in records if r["subset_kind"] == sk and r["role"] == "near_bdy" and r["k"] == k]
                xd = [r["F_petz"] for r in records if r["subset_kind"] == sk and r["role"] == "deep_bulk" and r["k"] == k]
                icn = [r["I_c_bits"] for r in records if r["subset_kind"] == sk and r["role"] == "near_bdy" and r["k"] == k]
                icd = [r["I_c_bits"] for r in records if r["subset_kind"] == sk and r["role"] == "deep_bulk" and r["k"] == k]
                rad[sk][str(k)] = {"F_petz": mwu_summary(xn, xd), "I_c_bits": mwu_summary(icn, icd)}

        rec_k_near, rec_k_deep = [], []
        for g in geoms:
            for idx in range(n_graphs_per_geom):
                for role, bucket in [("near_bdy", rec_k_near), ("deep_bulk", rec_k_deep)]:
                    sub = sorted(
                        [r for r in records if r["geom"] == g and r["graph_idx"] == idx and r["role"] == role and r["subset_kind"] == "closest"],
                        key=lambda x: x["k"],
                    )
                    k_rec = 8
                    for r in sub:
                        if r["F_petz"] >= 0.5:
                            k_rec = r["k"]
                            break
                    bucket.append(k_rec)
        print(f"  Radial hierarchy (closest, |A|_rec F_Petz>=0.5): near={np.mean(rec_k_near):.3f} vs deep={np.mean(rec_k_deep):.3f} "
              f"(MWU p={mannwhitneyu(rec_k_near, rec_k_deep).pvalue:.4e})")
        rad["k_rec_closest"] = {"near_mean": float(np.mean(rec_k_near)), "deep_mean": float(np.mean(rec_k_deep)), "mwu": mwu_summary(rec_k_near, rec_k_deep)}
        results["radial_tests"][str(chi)] = rad
        results["by_chi"][str(chi)] = summary_k
        print(f"  Part 2 chi={chi} elapsed {time.time() - t0:.1f}s")

    return results


def main():
    t_start = time.time()
    verify_petz_formula()
    geoms = ["minkowski", "ds4", "kasner"]

    # 1A: N_bdy=8, N_bulk=6, max_peak_legs=11 (3^11=177K elems, ~2.8MB -> fast & zero OOM)
    rng8 = np.random.default_rng(42)
    print("\nSprinkling 4D causal sets (N_bdy=8, N_bulk=6, M=60/geom, peak_legs<=11)...")
    graphs8 = {g: [sample_causal_set_graph(rng8, g, n_bdy=8, n_bulk=6, max_deg_cap=6, max_peak_legs=11) for _ in range(60)] for g in geoms}
    stats8 = {}
    for g in geoms:
        links = [gr["n_links"] for gr in graphs8[g]]
        cf = [gr["causal_frac"] for gr in graphs8[g]]
        pl = [gr["peak_legs"] for gr in graphs8[g]]
        stats8[g] = {"mean_links": float(np.mean(links)), "std_links": float(np.std(links)),
                     "mean_causal_frac": float(np.mean(cf)), "std_causal_frac": float(np.std(cf)),
                     "max_peak_legs": int(np.max(pl))}
        print(f"  {g:10s}: links={np.mean(links):.2f}+/-{np.std(links):.2f}, c_frac={np.mean(cf):.3f}+/-{np.std(cf):.3f}, max_peak={np.max(pl)}")

    p1_8 = run_part1_block("N_bdy=8, N_bulk=6, M=60", graphs8, chis=(2, 3), seed=20261221)

    # 1B: N_bdy=6, N_bulk=4, M=60/geom, max_peak_legs=10 (4^10=1M elems max) — exact chi=2->3->4 on SAME graphs!
    rng6 = np.random.default_rng(142)
    print("\nSprinkling 4D causal sets (N_bdy=6, N_bulk=4, M=60/geom, peak_legs<=10)...")
    graphs6 = {g: [sample_causal_set_graph(rng6, g, n_bdy=6, n_bulk=4, max_deg_cap=6, max_peak_legs=10) for _ in range(60)] for g in geoms}
    stats6 = {}
    for g in geoms:
        links = [gr["n_links"] for gr in graphs6[g]]
        cf = [gr["causal_frac"] for gr in graphs6[g]]
        pl = [gr["peak_legs"] for gr in graphs6[g]]
        stats6[g] = {"mean_links": float(np.mean(links)), "std_links": float(np.std(links)),
                     "mean_causal_frac": float(np.mean(cf)), "std_causal_frac": float(np.std(cf)),
                     "max_peak_legs": int(np.max(pl))}
        print(f"  {g:10s}: links={np.mean(links):.2f}+/-{np.std(links):.2f}, c_frac={np.mean(cf):.3f}+/-{np.std(cf):.3f}, max_peak={np.max(pl)}")

    p1_6 = run_part1_block("N_bdy=6, N_bulk=4, M=60", graphs6, chis=(2, 3, 4), seed=20261223)

    # Part 2: Bulk-to-boundary reconstruction at N_bdy=8, N_bulk=6, chi=2->3
    p2 = run_part2(graphs8, chis=(2, 3), d_bulk=2, n_graphs_per_geom=30, seed=20261222)

    out = {
        "graph_stats_8bdy": stats8,
        "graph_stats_6bdy": stats6,
        "part1_8bdy_chi2_3": p1_8,
        "part1_6bdy_chi2_3_4": p1_6,
        "part2_bulk_reconstruction": p2,
        "total_runtime_sec": float(time.time() - t_start),
    }
    with open("wave13_agent8_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved exact results to wave13_agent8_results.json (total runtime: {time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
