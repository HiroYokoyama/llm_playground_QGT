"""
Wave 14 Agent 8: Link-Density-Matched Bridge 4 Haar RTN on 4D Causal Sets
- Experiment 1: Pure curvature topology test on link-density-matched (<1.0% diff)
  Minkowski, dS_4, and Ricci-flat Kasner 4D causal sets (N_bdy=8, N_bulk=6, chi=3,
  peak_legs <= 11, M >= 80 graphs per geometry).
- Experiment 2: 1-qutrit (d_bulk=3) Petz bulk reconstruction & radial hierarchy
  resolution (chi=3, M >= 30 graphs/geom) + deeper 2-shell causal-set test
  comparing d_graph = 1 vs d_graph >= 2 and threshold F_Petz >= 0.80 vs 0.50.
"""

import math
import time
import json
import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, shortest_path

# ==============================================================================
# 1. Exact 4D Causal-Set Sprinkling & Hasse Diagram
# ==============================================================================

def sample_sphere_points(n, R, rng):
    """Sample n points uniformly on the boundary circle (r=R, z=0, t in [-T/2, T/2])
    or 2-sphere? To keep a well-defined 1D cyclic boundary order for contiguous
    intervals A of size 1,2,3,4, we place boundary vertices at azimuthal angles
    phi_k = 2*pi*k/n + jitter on the cylinder r = R, z = 0, with small t jitter."""
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = R * np.cos(phi)
    y = R * np.sin(phi)
    z = np.zeros(n)
    return x, y, z

def sprinkle_causal_set(geom, n_bdy, n_bulk, R_geom, rng,
                        T=1.0, H=1.2, kasner_t0=0.25,
                        bdy_t_mode="mid", shell_mode="standard"):
    """
    Generate a 4D causal set with N_bdy boundary vertices (indexed 0..N_bdy-1
    in cyclic azimuthal order) and N_bulk interior vertices (indexed N_bdy..N-1).
    Returns:
      adj: (N, N) symmetric binary Hasse link adjacency matrix (int8)
      coords: (N, 4) coordinates (t, x, y, z)
      n_links: total undirected Hasse links
    """
    N = n_bdy + n_bulk
    if geom == "minkowski":
        t_min, t_max = -T / 2.0, T / 2.0
        t_bulk = rng.uniform(t_min, t_max, size=n_bulk)
        t_bdy = rng.uniform(t_min * 0.6, t_max * 0.6, size=n_bdy) if bdy_t_mode == "spread" else np.zeros(n_bdy)
    elif geom == "ds4":
        # Flat slicing dS_4: ds^2 = -dt^2 + exp(2Ht) dx^2, sqrt(-g) = exp(3Ht)
        t_min, t_max = -T / 2.0, T / 2.0
        u = rng.uniform(0, 1, size=n_bulk)
        e_min, e_max = math.exp(3.0 * H * t_min), math.exp(3.0 * H * t_max)
        t_bulk = np.log(e_min + u * (e_max - e_min)) / (3.0 * H)
        if bdy_t_mode == "spread":
            ub = rng.uniform(0.1, 0.9, size=n_bdy)
            t_bdy = np.log(e_min + ub * (e_max - e_min)) / (3.0 * H)
        else:
            t_bdy = np.zeros(n_bdy)
    elif geom == "kasner":
        # Ricci-flat vacuum Kasner: p = (-1/3, 2/3, 2/3), sqrt(-g) = t
        t_min, t_max = kasner_t0, kasner_t0 + T
        u = rng.uniform(0, 1, size=n_bulk)
        t_bulk = np.sqrt(t_min**2 + u * (t_max**2 - t_min**2))
        if bdy_t_mode == "spread":
            ub = rng.uniform(0.1, 0.9, size=n_bdy)
            t_bdy = np.sqrt(t_min**2 + ub * (t_max**2 - t_min**2))
        else:
            t_bdy = np.full(n_bdy, 0.5 * (t_min + t_max))
    else:
        raise ValueError(f"Unknown geometry: {geom}")

    # Spatial coordinates
    bx, by, bz = sample_sphere_points(n_bdy, R_geom, rng)
    # Bulk points uniformly in 3-ball of radius R_max
    if shell_mode == "two_shell":
        # Half near-boundary shell (0.55..0.82 R), half deep core (0.0..0.32 R)
        n_outer = n_bulk // 2
        n_inner = n_bulk - n_outer
        r_out = R_geom * (rng.uniform(0.55**3, 0.85**3, size=n_outer) ** (1/3))
        r_in = R_geom * (rng.uniform(0.0, 0.30**3, size=n_inner) ** (1/3))
        r_bulk = np.concatenate([r_out, r_in])
    else:
        r_bulk = R_geom * (rng.uniform(0.0, 0.88**3, size=n_bulk) ** (1/3))

    cos_th = rng.uniform(-1, 1, size=n_bulk)
    sin_th = np.sqrt(1 - cos_th**2)
    ph = rng.uniform(0, 2 * np.pi, size=n_bulk)
    x_bulk = r_bulk * sin_th * np.cos(ph)
    y_bulk = r_bulk * sin_th * np.sin(ph)
    z_bulk = r_bulk * cos_th

    t = np.concatenate([t_bdy, t_bulk])
    x = np.concatenate([bx, x_bulk])
    y = np.concatenate([by, y_bulk])
    z = np.concatenate([bz, z_bulk])
    coords = np.column_stack([t, x, y, z])

    # Pairwise causal relation C[i, j] = 1 iff i strictly precedes j
    dt = t[None, :] - t[:, None]   # t_j - t_i
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    dz = z[None, :] - z[:, None]

    pos_dt = dt > 1e-12
    if geom == "minkowski":
        dist2 = dx**2 + dy**2 + dz**2
        C = pos_dt & (dist2 <= dt**2)
    elif geom == "ds4":
        # Exact conformal causal cone: |dx| <= (exp(-H t_i) - exp(-H t_j)) / H
        eta_i = -np.exp(-H * t[:, None]) / H
        eta_j = -np.exp(-H * t[None, :]) / H
        d_eta = eta_j - eta_i
        dist2 = dx**2 + dy**2 + dz**2
        C = pos_dt & (d_eta > 0) & (dist2 <= d_eta**2)
    elif geom == "kasner":
        # Integrated metric along straight line for p = (-1/3, 2/3, 2/3):
        # int_{t_i}^{t_j} t^{2p_k} dt = (t_j^{2p_k+1} - t_i^{2p_k+1}) / (2p_k+1)
        ti = t[:, None]
        tj = t[None, :]
        safe_dt = np.where(pos_dt, dt, 1.0)
        I1 = (tj**(1.0/3.0) - ti**(1.0/3.0)) / (1.0/3.0) / safe_dt
        I23 = (tj**(7.0/3.0) - ti**(7.0/3.0)) / (7.0/3.0) / safe_dt
        proper_sp2 = (dx**2) * I1 + (dy**2 + dz**2) * I23
        C = pos_dt & (proper_sp2 <= safe_dt**2)

    C = C.astype(np.int8)
    # Transitive closure to guarantee strict partial order (DAG)
    for _ in range(N):
        C_new = ((C @ C) > 0) | (C > 0)
        C_new = C_new.astype(np.int8)
        if np.array_equal(C_new, C):
            break
        C = C_new

    # Hasse diagram (transitive reduction): link iff C[i,j]=1 and no k with i<k<j
    C2 = (C @ C) > 0
    L = ((C > 0) & (~C2)).astype(np.int8)
    adj = (L | L.T).astype(np.int8)
    n_links = int(adj.sum() // 2)
    return adj, coords, n_links

# ==============================================================================
# 2. Graph Topology, Min-Cut & Greedy Tensor Contraction Ordering
# ==============================================================================

def is_connected(adj):
    dist = shortest_path(csr_matrix(adj), directed=False, unweighted=True)
    return np.all(np.isfinite(dist))

def graph_topology_metrics(adj, n_bdy):
    """Compute pure graph topology features (independent of RTN weights)."""
    N = adj.shape[0]
    deg = adj.sum(axis=1).astype(float)
    n_links = deg.sum() / 2.0
    deg_var = float(np.var(deg))
    deg_bdy_mean = float(np.mean(deg[:n_bdy]))
    deg_bulk_mean = float(np.mean(deg[n_bdy:]))

    # Global clustering coefficient (transitivity)
    A = adj.astype(float)
    triangles = np.trace(A @ A @ A) / 2.0
    triples = np.sum(deg * (deg - 1.0)) / 2.0
    clustering = float(3.0 * triangles / triples) if triples > 0 else 0.0

    # Local clustering mean
    local_c = []
    for i in range(N):
        ki = int(deg[i])
        if ki < 2:
            local_c.append(0.0)
        else:
            nbrs = np.where(adj[i] > 0)[0]
            sub = adj[np.ix_(nbrs, nbrs)]
            local_c.append(sub.sum() / (ki * (ki - 1.0)))
    local_clust_mean = float(np.mean(local_c))

    # Shortest path distances
    dist = shortest_path(csr_matrix(adj), directed=False, unweighted=True)
    triu = dist[np.triu_indices(N, k=1)]
    asp = float(np.mean(triu))
    diam = float(np.max(triu))

    # Mean bulk-to-boundary distance
    bdy_dists = dist[n_bdy:, :n_bdy]
    min_d_bulk = np.min(bdy_dists, axis=1)
    mean_d_bulk = float(np.mean(min_d_bulk))

    return {
        "n_links": n_links,
        "deg_var": deg_var,
        "deg_bdy_mean": deg_bdy_mean,
        "deg_bulk_mean": deg_bulk_mean,
        "clustering": clustering,
        "local_clust_mean": local_clust_mean,
        "asp": asp,
        "diam": diam,
        "mean_d_bulk": mean_d_bulk,
        "min_d_bulk": min_d_bulk,
    }

def graph_min_cut(adj, src_nodes, dst_nodes, extra_edges=None):
    """Exact unweighted min-cut between src_nodes and dst_nodes via max-flow."""
    N = adj.shape[0]
    S = N
    T = N + 1
    cap = np.zeros((N + 2, N + 2), dtype=np.int32)
    cap[:N, :N] = adj
    if extra_edges is not None:
        for u, v, w in extra_edges:
            cap[u, v] += w
            cap[v, u] += w
    BIG = 10000
    for u in src_nodes:
        cap[S, u] = BIG
    for v in dst_nodes:
        cap[v, T] = BIG
    res = maximum_flow(csr_matrix(cap), S, T)
    return int(res.flow_value)

def find_contraction_order(adj, open_nodes, max_peak_legs=11, n_trials=40, rng=None):
    """
    Find a pairwise contraction tree minimizing peak number of legs on any
    intermediate tensor (exact greedy + randomized tie-breaking).
    Each node i starts with an edge set of incident graph edges plus open legs
    (if i in open_nodes). Returns (peak_legs, edge_list, steps) or (999, None, None).
    """
    N = adj.shape[0]
    edges = []
    node_edges = [set() for _ in range(N)]
    eid = 0
    for i in range(N):
        for j in range(i + 1, N):
            if adj[i, j] > 0:
                edges.append((i, j))
                node_edges[i].add(eid)
                node_edges[j].add(eid)
                eid += 1
    open_set = set(open_nodes)
    # Assign unique open leg ids above eid
    open_leg_of = {}
    for u in open_nodes:
        open_leg_of[u] = eid
        node_edges[u].add(eid)
        eid += 1

    best_peak = 999
    best_steps = None

    for trial in range(n_trials):
        cur_legs = [set(s) for s in node_edges]
        active = list(range(N))
        peak = max(len(s) for s in cur_legs)
        steps = []
        # Map node -> cur_legs set (we update in place)
        while len(active) > 1:
            candidates = []
            for ii in range(len(active)):
                u = active[ii]
                su = cur_legs[u]
                for jj in range(ii + 1, len(active)):
                    v = active[jj]
                    sv = cur_legs[v]
                    # Only contract connected pairs (avoid disconnected outer products when possible)
                    shared = su & sv
                    if not shared:
                        continue
                    res_len = len(su) + len(sv) - 2 * len(shared)
                    candidates.append((res_len, -len(shared), u, v))
            if not candidates:
                # Fallback: pick smallest pair
                for ii in range(len(active)):
                    u = active[ii]
                    for jj in range(ii + 1, len(active)):
                        v = active[jj]
                        res_len = len(cur_legs[u]) + len(cur_legs[v])
                        candidates.append((res_len, 0, u, v))
            candidates.sort(key=lambda x: (x[0], x[1]))
            top_res = candidates[0][0]
            if trial == 0:
                chosen = candidates[0]
            else:
                good = [c for c in candidates if c[0] <= top_res + 1]
                chosen = good[int(rng.integers(0, len(good)))]
            res_len, _, u, v = chosen
            if res_len > peak:
                peak = res_len
            if peak > max_peak_legs and best_peak <= max_peak_legs:
                break
            steps.append((u, v))
            cur_legs[u] = cur_legs[u] ^ cur_legs[v]
            active.remove(v)
        else:
            if peak < best_peak:
                best_peak = peak
                best_steps = steps
                if best_peak <= max_peak_legs and trial >= 5:
                    break
    return best_peak, eid, open_leg_of, best_steps

# ==============================================================================
# 3. Exact Haar RTN Construction & Contraction
# ==============================================================================

def random_haar_tensor(shape, rng):
    """Sample a normalized Haar-random pure tensor of given shape (uniform on S^{2D-1})."""
    size = int(np.prod(shape))
    z = rng.normal(size=size) + 1j * rng.normal(size=size)
    z /= np.linalg.norm(z)
    return z.reshape(shape)

def contract_rtn(adj, open_nodes, open_dims, chi, steps, rng):
    """
    Build exact Haar RTN on graph adj with bond dimension chi on all graph edges
    and open leg dimension open_dims[u] on u in open_nodes.
    Returns normalized state tensor of shape tuple(open_dims[u] for u in open_nodes).
    """
    N = adj.shape[0]
    node_leg_ids = [[] for _ in range(N)]
    node_leg_dims = [[] for _ in range(N)]
    eid = 0
    for i in range(N):
        for j in range(i + 1, N):
            if adj[i, j] > 0:
                node_leg_ids[i].append(eid)
                node_leg_dims[i].append(chi)
                node_leg_ids[j].append(eid)
                node_leg_dims[j].append(chi)
                eid += 1
    open_leg_ids = {}
    for u in open_nodes:
        open_leg_ids[u] = eid
        node_leg_ids[u].append(eid)
        node_leg_dims[u].append(open_dims[u])
        eid += 1

    tensors = {}
    legs = {}
    for u in range(N):
        tensors[u] = random_haar_tensor(tuple(node_leg_dims[u]), rng)
        legs[u] = list(node_leg_ids[u])

    for u, v in steps:
        tu, tv = tensors[u], tensors[v]
        lu, lv = legs[u], legs[v]
        shared = [x for x in lu if x in lv]
        if shared:
            ax_u = [lu.index(x) for x in shared]
            ax_v = [lv.index(x) for x in shared]
            res = np.tensordot(tu, tv, axes=(ax_u, ax_v))
            new_l = [x for x in lu if x not in shared] + [x for x in lv if x not in shared]
        else:
            res = np.tensordot(tu, tv, axes=0)
            new_l = lu + lv
        tensors[u] = res
        legs[u] = new_l
        del tensors[v]
        del legs[v]

    root = next(iter(tensors.keys()))
    psi = tensors[root]
    cur_l = legs[root]
    target_l = [open_leg_ids[u] for u in open_nodes]
    perm = [cur_l.index(x) for x in target_l]
    psi = np.transpose(psi, perm)
    norm = np.linalg.norm(psi)
    if norm < 1e-14:
        return None
    return psi / norm

# ==============================================================================
# 4. Exact Entanglement & Petz Recovery Fidelity Functions
# ==============================================================================

def subsystem_entropy(psi, sub_idx, n_sites, chi):
    """Exact von Neumann entropy S(A) in nats for pure state psi of n_sites qudits."""
    if len(sub_idx) == 0 or len(sub_idx) == n_sites:
        return 0.0
    if len(sub_idx) > n_sites // 2:
        sub_idx = [i for i in range(n_sites) if i not in sub_idx]
    comp = [i for i in range(n_sites) if i not in sub_idx]
    perm = list(sub_idx) + comp
    dim_a = chi ** len(sub_idx)
    mat = np.transpose(psi, perm).reshape(dim_a, -1)
    gram = mat @ mat.conj().T
    p = np.linalg.eigvalsh(gram)
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)))

def compute_exp1_observables(psi, adj, n_bdy, chi):
    """
    Compute exact S(|A|=1,2), I(1:1), I(2:2), I_3(1:1:1), and RT slope / R^2
    on the N_bdy=8 cyclic boundary.
    """
    log_chi = math.log(chi)
    S_cache = {}
    def get_S(idxs):
        key = tuple(sorted(idxs))
        if key not in S_cache:
            S_cache[key] = subsystem_entropy(psi, key, n_bdy, chi)
        return S_cache[key]

    S1_vals = [get_S([i]) for i in range(n_bdy)]
    S2_vals = [get_S([i, (i+1)%n_bdy]) for i in range(n_bdy)]

    I11_adj = [get_S([i]) + get_S([(i+1)%n_bdy]) - get_S([i, (i+1)%n_bdy]) for i in range(n_bdy)]
    I11_opp = [get_S([i]) + get_S([(i+4)%n_bdy]) - get_S([i, (i+4)%n_bdy]) for i in range(n_bdy // 2)]

    I22_adj = []
    for i in range(n_bdy):
        A = [i, (i+1)%n_bdy]
        B = [(i+2)%n_bdy, (i+3)%n_bdy]
        I22_adj.append(get_S(A) + get_S(B) - get_S(A + B))
    I22_opp = []
    for i in range(n_bdy // 2):
        A = [i, (i+1)%n_bdy]
        B = [(i+4)%n_bdy, (i+5)%n_bdy]
        I22_opp.append(get_S(A) + get_S(B) - get_S(A + B))

    I3_vals = []
    for i in range(n_bdy):
        a, b, c = i, (i+1)%n_bdy, (i+2)%n_bdy
        I3 = (get_S([a]) + get_S([b]) + get_S([c])
              - get_S([a, b]) - get_S([b, c]) - get_S([a, c])
              + get_S([a, b, c]))
        I3_vals.append(I3)

    S_rt = []
    cuts_rt = []
    for L in (1, 2, 3, 4):
        n_start = n_bdy // 2 if L == 4 else n_bdy
        for i in range(n_start):
            A = [(i + k) % n_bdy for k in range(L)]
            Abar = [x for x in range(n_bdy) if x not in A]
            S_rt.append(get_S(A) / log_chi)
            cuts_rt.append(graph_min_cut(adj, A, Abar))

    cuts_arr = np.array(cuts_rt, dtype=float)
    S_arr = np.array(S_rt, dtype=float)
    if np.std(cuts_arr) > 1e-12:
        slope, intercept, r_val, _, _ = stats.linregress(cuts_arr, S_arr)
        r2 = float(r_val ** 2)
    else:
        slope, intercept, r2 = float("nan"), float("nan"), float("nan")

    return {
        "S1": float(np.mean(S1_vals)),
        "S2": float(np.mean(S2_vals)),
        "I11_adj": float(np.mean(I11_adj)),
        "I11_opp": float(np.mean(I11_opp)),
        "I22_adj": float(np.mean(I22_adj)),
        "I22_opp": float(np.mean(I22_opp)),
        "I3": float(np.mean(I3_vals)),
        "RT_slope": float(slope),
        "RT_R2": r2,
        "mean_cut": float(np.mean(cuts_arr)),
    }

def exact_ic_and_petz_fidelity(psi_rb, sub_A, n_bdy, chi, d_bulk):
    """
    Exact coherent information I_c(R > A) (in nats) and exact Petz recovery
    entanglement fidelity F_Petz(A) for a 1-qudit (d_bulk) logical bulk leg R
    encoded into N_bdy qudits of dim chi.
    Uses exact dual-basis Gram eigendecomposition on min(d_A, d_bulk * d_Abar).
    """
    if len(sub_A) == 0:
        return -math.log(d_bulk), 1.0 / (d_bulk ** 2)
    if len(sub_A) == n_bdy:
        return math.log(d_bulk), 1.0

    comp_A = [i for i in range(n_bdy) if i not in sub_A]
    perm = [0] + [1 + i for i in sub_A] + [1 + i for i in comp_A]
    dA = chi ** len(sub_A)
    dAbar = chi ** len(comp_A)
    T = np.transpose(psi_rb, perm).reshape(d_bulk, dA, dAbar)

    # S(rho_RA) = S(rho_Abar)
    M_Abar = np.transpose(T, (2, 0, 1)).reshape(dAbar, d_bulk * dA)
    if dAbar <= d_bulk * dA:
        p_Abar = np.linalg.eigvalsh(M_Abar @ M_Abar.conj().T)
    else:
        p_Abar = np.linalg.eigvalsh(M_Abar.conj().T @ M_Abar)
    p_Abar = p_Abar[p_Abar > 1e-15]
    S_RA = float(-np.sum(p_Abar * np.log(p_Abar)))

    # M_A has shape (dA, d_bulk * dAbar)
    M_A = np.transpose(T, (1, 0, 2)).reshape(dA, d_bulk * dAbar)
    m = d_bulk * dAbar

    if dA <= m:
        rho_A = M_A @ M_A.conj().T
        evals, U = np.linalg.eigh(rho_A)
        mask = evals > 1e-18
        p_A = evals[mask]
        S_A = float(-np.sum(p_A * np.log(p_A)))
        # rho_A^{-1/4} |psi> in U basis: U_s^H @ M_A scaled by evals^{-1/4}
        U_s = U[:, mask]
        Q = (evals[mask] ** (-0.25))[:, None] * (U_s.conj().T @ M_A)  # (rA, d_bulk*dAbar)
        T_scaled = np.transpose(Q.reshape(len(p_A), d_bulk, dAbar), (1, 0, 2))
    else:
        # Dual Gram matrix G = M_A^H @ M_A has shape (m, m) with m <= 81 for |A| >= 5!
        G = M_A.conj().T @ M_A
        evals, V = np.linalg.eigh(G)
        mask = evals > 1e-18
        p_A = evals[mask]
        S_A = float(-np.sum(p_A * np.log(p_A)))
        # By SVD M_A = U diag(s) V^H: s^{-1/2} U_s^H M_A = s^{+1/2} V_s^H = evals^{+1/4} V_s^H
        Q = (evals[mask] ** 0.25)[:, None] * V[:, mask].conj().T  # (rA, d_bulk*dAbar)
        T_scaled = np.transpose(Q.reshape(len(p_A), d_bulk, dAbar), (1, 0, 2))

    I_c = S_A - S_RA
    rA = T_scaled.shape[1]
    d_rk = d_bulk * rA
    mat = T_scaled.reshape(d_rk, dAbar)
    if d_rk <= dAbar:
        GG = mat @ mat.conj().T
    else:
        GG = mat.conj().T @ mat
    tr_X2 = float(np.real(np.sum(np.abs(GG) ** 2)))
    F_petz = tr_X2 / d_bulk
    return float(I_c), float(F_petz)

# ==============================================================================
# 5. Calibration & Statistical Analysis Helpers
# ==============================================================================

def calibrate_R_geom(geom, target_links, n_bdy=8, n_bulk=6, max_peak=11,
                     R_lo=0.45, R_hi=1.6, n_cal=60, seed=100):
    """Find R_geom so mean Hasse links on connected peak_legs<=11 graphs matches target_links."""
    rng = np.random.default_rng(seed)
    def eval_R(R):
        links = []
        tries = 0
        while len(links) < n_cal and tries < n_cal * 15:
            tries += 1
            adj, _, nl = sprinkle_causal_set(geom, n_bdy, n_bulk, R, rng)
            if not is_connected(adj):
                continue
            peak, _, _, _ = find_contraction_order(adj, list(range(n_bdy)), max_peak_legs=max_peak, n_trials=12, rng=rng)
            if peak <= max_peak:
                links.append(nl)
        return float(np.mean(links)) if len(links) >= max(10, n_cal // 2) else float("nan"), len(links)

    # First check endpoints to confirm monotonicity direction
    m_lo, c_lo = eval_R(R_lo)
    m_hi, c_hi = eval_R(R_hi)
    print(f"  [cal {geom}] R={R_lo:.3f} -> <links>={m_lo:.3f} (n={c_lo}); R={R_hi:.3f} -> <links>={m_hi:.3f} (n={c_hi})")
    # Grid search briefly to bracket target cleanly
    grid = np.linspace(R_lo, R_hi, 8)
    best_R = None
    best_err = 1e9
    for R in grid:
        m, c = eval_R(R)
        if not np.isnan(m) and abs(m - target_links) < best_err:
            best_err = abs(m - target_links)
            best_R = float(R)
            best_m = m
    # Local bisection around best_R
    lo = max(R_lo, best_R - (R_hi - R_lo) / 6.0)
    hi = min(R_hi, best_R + (R_hi - R_lo) / 6.0)
    for it in range(5):
        mid = 0.5 * (lo + hi)
        m_mid, _ = eval_R(mid)
        if np.isnan(m_mid):
            break
        if abs(m_mid - target_links) < best_err:
            best_err = abs(m_mid - target_links)
            best_R = mid
            best_m = m_mid
        # Determine slope from endpoints
        if m_lo > m_hi:  # decreasing with R
            if m_mid > target_links:
                lo = mid
            else:
                hi = mid
        else:  # increasing with R
            if m_mid < target_links:
                lo = mid
            else:
                hi = mid
    print(f"  [cal {geom}] selected R*={best_R:.4f} (<links>={best_m:.3f}, err={best_err:.3f})")
    return best_R

def pairwise_tests(a, b):
    """Return Welch t-stat, p_t, MWU p_mwu, Cohen's d."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    t_stat, p_t = stats.ttest_ind(a, b, equal_var=False)
    _, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
    sp = math.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1)))
    d = (np.mean(a) - np.mean(b)) / sp if sp > 1e-12 else 0.0
    return float(t_stat), float(p_t), float(p_mwu), float(d)

def residualize_against(y, x):
    """OLS linear residual of y on x."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    slope, intercept, r_val, _, _ = stats.linregress(x, y)
    return y - (slope * x + intercept), float(r_val ** 2)

# ==============================================================================
# 6. Main Benchmark Runner
# ==============================================================================

def main():
    t0 = time.time()
    print("=" * 78)
    print("WAVE 14 AGENT 8: LINK-DENSITY-MATCHED BRIDGE 4 & d_bulk=3 PETZ BENCHMARK")
    print("=" * 78)

    N_BDY = 8
    N_BULK = 6
    CHI = 3
    MAX_PEAK = 11
    GEOMS = ["minkowski", "ds4", "kasner"]

    # ------------------------------------------------------------------
    # PHASE 1A: Calibrate R_geom for identical <n_links> across 3 geoms
    # ------------------------------------------------------------------
    print("\n--- Phase 1A: Link-Density Calibration ---")
    # Choose a common target link count achievable cleanly by all 3 geometries
    TARGET_LINKS = 20.0
    R_tuned = {}
    R_bounds = {
        "minkowski": (0.22, 0.38),
        "ds4":       (0.20, 0.35),
        "kasner":    (0.22, 0.39),
    }
    for g in GEOMS:
        lo, hi = R_bounds[g]
        R_tuned[g] = calibrate_R_geom(g, TARGET_LINKS, n_bdy=N_BDY, n_bulk=N_BULK,
                                      max_peak=MAX_PEAK, R_lo=lo, R_hi=hi, n_cal=80,
                                      seed=1000 + GEOMS.index(g) * 100)

    # ------------------------------------------------------------------
    # PHASE 1B: Production Link-Density-Matched Haar RTN Ensemble (M=100)
    # ------------------------------------------------------------------
    M_EXP1 = 100
    print(f"\n--- Phase 1B: Link-Density-Matched Haar RTN Ensemble (M={M_EXP1}/geom, chi={CHI}, peak<={MAX_PEAK}) ---")
    exp1_data = {g: [] for g in GEOMS}
    open_nodes = list(range(N_BDY))
    open_dims = {u: CHI for u in open_nodes}

    for gi, g in enumerate(GEOMS):
        rng = np.random.default_rng(202614 + gi * 999)
        attempts = 0
        peaks = []
        while len(exp1_data[g]) < M_EXP1 and attempts < M_EXP1 * 25:
            attempts += 1
            adj, coords, nl = sprinkle_causal_set(g, N_BDY, N_BULK, R_tuned[g], rng)
            if not is_connected(adj):
                continue
            peak, _, _, steps = find_contraction_order(adj, open_nodes, max_peak_legs=MAX_PEAK, n_trials=25, rng=rng)
            if peak > MAX_PEAK:
                continue
            psi = contract_rtn(adj, open_nodes, open_dims, CHI, steps, rng)
            if psi is None:
                continue
            obs = compute_exp1_observables(psi, adj, N_BDY, CHI)
            topo = graph_topology_metrics(adj, N_BDY)
            rec = {**obs, **{k: v for k, v in topo.items() if k != "min_d_bulk"}, "peak_legs": peak}
            exp1_data[g].append(rec)
            peaks.append(peak)
        mean_nl = np.mean([r["n_links"] for r in exp1_data[g]])
        std_nl = np.std([r["n_links"] for r in exp1_data[g]], ddof=1)
        print(f"  [{g:9s}] R*={R_tuned[g]:.4f} | M={len(exp1_data[g])}/{M_EXP1} (attempts={attempts}, "
              f"accept={100*len(exp1_data[g])/attempts:.1f}%) | "
              f"<n_links>={mean_nl:.3f} +/- {std_nl:.3f} | max_peak={max(peaks)}")

    # Check link-density matching (< 1.0% pairwise)
    link_means = {g: float(np.mean([r["n_links"] for r in exp1_data[g]])) for g in GEOMS}
    max_link_pct_diff = 0.0
    print("\n  Link-Density Match Check:")
    for i in range(len(GEOMS)):
        for j in range(i + 1, len(GEOMS)):
            g1, g2 = GEOMS[i], GEOMS[j]
            m1, m2 = link_means[g1], link_means[g2]
            pct = 100.0 * abs(m1 - m2) / (0.5 * (m1 + m2))
            max_link_pct_diff = max(max_link_pct_diff, pct)
            _, pt, pmwu, d = pairwise_tests([r["n_links"] for r in exp1_data[g1]],
                                            [r["n_links"] for r in exp1_data[g2]])
            print(f"    {g1} vs {g2}: {m1:.3f} vs {m2:.3f} | rel_diff={pct:.2f}% | p_t={pt:.3f} | p_MWU={pmwu:.3f}")

    # Summary table of observables & topology
    metrics_ent = ["S1", "S2", "I11_adj", "I11_opp", "I22_adj", "I22_opp", "I3", "RT_slope", "RT_R2"]
    metrics_topo = ["deg_var", "clustering", "local_clust_mean", "asp", "diam", "mean_d_bulk"]
    print("\n  Mean +/- SD (Link-Density-Matched Ensembles):")
    print(f"  {'Metric':18s} | {'Minkowski':>18s} | {'dS_4':>18s} | {'Kasner':>18s}")
    print("  " + "-" * 80)
    for k in ["n_links"] + metrics_ent + metrics_topo:
        vals = []
        for g in GEOMS:
            arr = np.array([r[k] for r in exp1_data[g]], dtype=float)
            vals.append(f"{np.mean(arr):7.4f} +/- {np.std(arr, ddof=1):6.4f}")
        print(f"  {k:18s} | {vals[0]:>18s} | {vals[1]:>18s} | {vals[2]:>18s}")

    # Pairwise tests (raw on link-density-matched ensembles, and link-residualized)
    print("\n  Pairwise Statistical Tests (alpha_3sigma = 0.0027 on BOTH Welch t & MWU):")
    all_links = np.concatenate([[r["n_links"] for r in exp1_data[g]] for g in GEOMS])
    n_sig_ent_matched = 0
    n_sig_ent_resid = 0
    n_sig_topo_matched = 0
    exp1_tests = []
    for k in metrics_ent + metrics_topo:
        is_ent = k in metrics_ent
        all_y = np.concatenate([[r[k] for r in exp1_data[g]] for g in GEOMS])
        res_all, r2_link = residualize_against(all_y, all_links)
        # Split back
        res_by_g = {}
        idx = 0
        for g in GEOMS:
            m = len(exp1_data[g])
            res_by_g[g] = res_all[idx:idx+m]
            idx += m

        for i in range(len(GEOMS)):
            for j in range(i + 1, len(GEOMS)):
                g1, g2 = GEOMS[i], GEOMS[j]
                y1 = [r[k] for r in exp1_data[g1]]
                y2 = [r[k] for r in exp1_data[g2]]
                t_raw, pt_raw, pm_raw, d_raw = pairwise_tests(y1, y2)
                t_res, pt_res, pm_res, d_res = pairwise_tests(res_by_g[g1], res_by_g[g2])
                sig_raw = (pt_raw < 0.0027) and (pm_raw < 0.0027)
                sig_res = (pt_res < 0.0027) and (pm_res < 0.0027)
                if is_ent:
                    if sig_raw: n_sig_ent_matched += 1
                    if sig_res: n_sig_ent_resid += 1
                else:
                    if sig_raw: n_sig_topo_matched += 1
                if sig_raw or sig_res or (pt_raw < 0.05) or (pm_raw < 0.05):
                    exp1_tests.append((k, f"{g1}-{g2}", r2_link, d_raw, pt_raw, pm_raw, sig_raw, d_res, pt_res, pm_res, sig_res))
                    flag_r = " **>3sig**" if sig_raw else ""
                    flag_x = " **>3sig-res**" if sig_res else ""
                    print(f"  {k:16s} {g1:9s}-{g2:9s} | R2_link={r2_link:.3f} | "
                          f"raw: d={d_raw:+.2f} pt={pt_raw:.2e} pm={pm_raw:.2e}{flag_r} | "
                          f"res: d={d_res:+.2f} pt={pt_res:.2e} pm={pm_res:.2e}{flag_x}")
    print(f"\n  TOTAL >3sig (both Welch t & MWU) entanglement pairs (out of {len(metrics_ent)*3}): "
          f"matched={n_sig_ent_matched}, link-residualized={n_sig_ent_resid}")
    print(f"  TOTAL >3sig (both Welch t & MWU) pure-topology pairs (out of {len(metrics_topo)*3}): "
          f"matched={n_sig_topo_matched}")

    # ------------------------------------------------------------------
    # PHASE 2A: 1-Qutrit (d_bulk=3) Petz Bulk Reconstruction (M=35/geom)
    # ------------------------------------------------------------------
    M_EXP2 = 35
    D_BULK = 3
    print(f"\n--- Phase 2A: 1-Qutrit (d_bulk={D_BULK}) Petz Reconstruction (chi={CHI}, M={M_EXP2}/geom) ---")
    exp2_stats = {}
    all_cuts_records = []

    for gi, g in enumerate(GEOMS):
        rng = np.random.default_rng(77000 + gi * 1234)
        n_graphs = 0
        attempts = 0
        correct_nontie = 0
        total_nontie = 0
        correct_all = 0
        total_all = 0
        F_in_wedge = []
        F_out_wedge = []
        Ic_in_wedge = []
        Ic_out_wedge = []
        # Radial hierarchy tracking per graph
        # For each graph, we evaluate two bulk sites: one with min d_graph (near) and one with max d_graph (deep)
        near_d_vals = []
        deep_d_vals = []
        Arec_50_near, Arec_50_deep = [], []
        Arec_80_near, Arec_80_deep = [], []
        F_by_dist_and_size = {}  # (d_graph, |A|) -> list of F_petz

        while n_graphs < M_EXP2 and attempts < M_EXP2 * 25:
            attempts += 1
            adj, _, nl = sprinkle_causal_set(g, N_BDY, N_BULK, R_tuned[g], rng)
            if not is_connected(adj):
                continue
            topo = graph_topology_metrics(adj, N_BDY)
            min_d_bulk = topo["min_d_bulk"]
            # Pick a near-boundary bulk node and a deepest bulk node
            idx_near = N_BDY + int(np.argmin(min_d_bulk))
            idx_deep = N_BDY + int(np.argmax(min_d_bulk))
            bulk_targets = [idx_near] if idx_near == idx_deep else [idx_near, idx_deep]

            # Build open nodes list including the bulk target leg
            ok_graph = True
            graph_recs = []
            for v0 in bulk_targets:
                o_nodes = [v0] + list(range(N_BDY))
                o_dims = {u: CHI for u in range(N_BDY)}
                o_dims[v0] = D_BULK
                peak, _, _, steps = find_contraction_order(adj, o_nodes, max_peak_legs=MAX_PEAK, n_trials=20, rng=rng)
                if peak > MAX_PEAK:
                    ok_graph = False
                    break
                psi_rb = contract_rtn(adj, o_nodes, o_dims, CHI, steps, rng)
                if psi_rb is None:
                    ok_graph = False
                    break

                d_v0 = int(round(min_d_bulk[v0 - N_BDY]))
                # Evaluate representative contiguous intervals across sizes |A|=1..7
                best_F_by_size = {}
                for L in range(1, N_BDY):
                    # Pick 4 evenly spaced starting positions for L=1..7 (all 8 for small L? 4 gives 28 cuts/bulk node)
                    starts = [0, 2, 4, 6]
                    for s in starts:
                        A = [(s + k) % N_BDY for k in range(L)]
                        Abar = [x for x in range(N_BDY) if x not in A]
                        Ic, Fp = exact_ic_and_petz_fidelity(psi_rb, A, N_BDY, CHI, D_BULK)
                        # Min-cut entanglement wedge check (weight 1 for bulk leg since d_bulk == chi == 3)
                        c_in = graph_min_cut(adj, A + [v0], Abar)
                        c_out = graph_min_cut(adj, A, Abar + [v0])
                        delta_cut = c_out - c_in  # >0 => v0 in W(A)

                        total_all += 1
                        # I_c > 0 predicts v0 in W(A)
                        pred_pos = Ic > 0.0
                        if delta_cut > 0:
                            total_nontie += 1
                            if pred_pos:
                                correct_nontie += 1
                            correct_all += 1 if pred_pos else 0
                            F_in_wedge.append(Fp)
                            Ic_in_wedge.append(Ic)
                        elif delta_cut < 0:
                            total_nontie += 1
                            if not pred_pos:
                                correct_nontie += 1
                            correct_all += 1 if (not pred_pos) else 0
                            F_out_wedge.append(Fp)
                            Ic_out_wedge.append(Ic)
                        else:
                            # Tie: accept either for "all", excluded from "non-tie"
                            correct_all += 1

                        F_by_dist_and_size.setdefault((d_v0, L), []).append(Fp)
                        best_F_by_size[L] = max(best_F_by_size.get(L, 0.0), Fp)
                        all_cuts_records.append({
                            "geom": g, "d_graph": d_v0, "L": L,
                            "delta_cut": delta_cut, "Ic": Ic, "F_petz": Fp
                        })

                # |A|_rec: smallest interval size L achieving max_A F_Petz >= thresh
                rec50 = next((L for L in range(1, N_BDY) if best_F_by_size.get(L, 0.0) >= 0.50), N_BDY)
                rec80 = next((L for L in range(1, N_BDY) if best_F_by_size.get(L, 0.0) >= 0.80), N_BDY)
                graph_recs.append((v0, d_v0, rec50, rec80))

            if not ok_graph:
                continue
            n_graphs += 1
            if len(graph_recs) == 2 and graph_recs[0][1] < graph_recs[1][1]:
                near_d_vals.append(graph_recs[0][1])
                deep_d_vals.append(graph_recs[1][1])
                Arec_50_near.append(graph_recs[0][2])
                Arec_50_deep.append(graph_recs[1][2])
                Arec_80_near.append(graph_recs[0][3])
                Arec_80_deep.append(graph_recs[1][3])

        acc_nontie = 100.0 * correct_nontie / max(1, total_nontie)
        acc_all = 100.0 * correct_all / max(1, total_all)
        exp2_stats[g] = {
            "n_graphs": n_graphs,
            "total_nontie": total_nontie,
            "acc_nontie": acc_nontie,
            "acc_all": acc_all,
            "F_in_mean": float(np.mean(F_in_wedge)),
            "F_in_med": float(np.median(F_in_wedge)),
            "F_out_mean": float(np.mean(F_out_wedge)),
            "F_out_med": float(np.median(F_out_wedge)),
            "Ic_in_mean": float(np.mean(Ic_in_wedge)),
            "Ic_out_mean": float(np.mean(Ic_out_wedge)),
            "n_paired_depth": len(Arec_50_near),
            "Arec50_near": float(np.mean(Arec_50_near)) if Arec_50_near else float("nan"),
            "Arec50_deep": float(np.mean(Arec_50_deep)) if Arec_50_deep else float("nan"),
            "Arec80_near": float(np.mean(Arec_80_near)) if Arec_80_near else float("nan"),
            "Arec80_deep": float(np.mean(Arec_80_deep)) if Arec_80_deep else float("nan"),
        }
        print(f"  [{g:9s}] M={n_graphs} | wedge_acc(non-tie)={acc_nontie:.2f}% ({correct_nontie}/{total_nontie}) | "
              f"F_in={np.mean(F_in_wedge):.4f} (med {np.median(F_in_wedge):.4f}) | "
              f"F_out={np.mean(F_out_wedge):.4f} (med {np.median(F_out_wedge):.4f})")
        print(f"            Ic_in={np.mean(Ic_in_wedge):+.4f} | Ic_out={np.mean(Ic_out_wedge):+.4f} | "
              f"paired depth n={len(Arec_50_near)}: "
              f"|A|_50 near={exp2_stats[g]['Arec50_near']:.2f} vs deep={exp2_stats[g]['Arec50_deep']:.2f} | "
              f"|A|_80 near={exp2_stats[g]['Arec80_near']:.2f} vs deep={exp2_stats[g]['Arec80_deep']:.2f}")

    # Aggregate Phase 2A accuracy
    tot_nt = sum(exp2_stats[g]["total_nontie"] for g in GEOMS)
    tot_corr_nt = sum(round(exp2_stats[g]["acc_nontie"] * exp2_stats[g]["total_nontie"] / 100.0) for g in GEOMS)
    print(f"\n  OVERALL d_bulk=3 Wedge Alignment (non-tie): {100.0*tot_corr_nt/tot_nt:.2f}% ({tot_corr_nt}/{tot_nt})")

    # ------------------------------------------------------------------
    # PHASE 2B: Deeper 2-Shell Causal-Set Radial Hierarchy Test
    # ------------------------------------------------------------------
    print("\n--- Phase 2B: 2-Shell Radial Hierarchy Resolution (d_graph=1 vs d_graph>=2, F>=0.50 vs F>=0.80) ---")
    # Test on Minkowski and dS_4 with larger R_geom / two_shell bulk sprinkling to produce crisp d=1 vs d>=2 bulk nodes
    shell_results = {}
    for gi, g in enumerate(["minkowski", "ds4", "kasner"]):
        rng = np.random.default_rng(91000 + gi * 555)
        n_paired = 0
        attempts = 0
        R_shell = R_tuned[g] * 1.04
        rec50_near, rec50_deep = [], []
        rec80_near, rec80_deep = [], []
        d_near_list, d_deep_list = [], []
        F_near_by_L = {L: [] for L in range(1, N_BDY)}
        F_deep_by_L = {L: [] for L in range(1, N_BDY)}

        TARGET_PAIRED = 30
        while n_paired < TARGET_PAIRED and attempts < 1500:
            attempts += 1
            adj, _, nl = sprinkle_causal_set(g, N_BDY, N_BULK, R_shell, rng, shell_mode="two_shell")
            if not is_connected(adj):
                continue
            topo = graph_topology_metrics(adj, N_BDY)
            min_d = topo["min_d_bulk"]
            near_cands = np.where(min_d == 1)[0]
            deep_cands = np.where(min_d >= 2)[0]
            if len(near_cands) == 0 or len(deep_cands) == 0:
                continue
            v_near = N_BDY + int(near_cands[0])
            v_deep = N_BDY + int(deep_cands[np.argmax(min_d[deep_cands])])

            ok = True
            pair_out = []
            for v0 in (v_near, v_deep):
                o_nodes = [v0] + list(range(N_BDY))
                o_dims = {u: CHI for u in range(N_BDY)}
                o_dims[v0] = D_BULK
                peak, _, _, steps = find_contraction_order(adj, o_nodes, max_peak_legs=MAX_PEAK, n_trials=20, rng=rng)
                if peak > MAX_PEAK:
                    ok = False
                    break
                psi_rb = contract_rtn(adj, o_nodes, o_dims, CHI, steps, rng)
                if psi_rb is None:
                    ok = False
                    break
                best_F = {}
                for L in range(1, N_BDY):
                    fvals = []
                    for s in (0, 2, 4, 6):
                        A = [(s + k) % N_BDY for k in range(L)]
                        _, Fp = exact_ic_and_petz_fidelity(psi_rb, A, N_BDY, CHI, D_BULK)
                        fvals.append(Fp)
                    best_F[L] = max(fvals)
                r50 = next((L for L in range(1, N_BDY) if best_F[L] >= 0.50), N_BDY)
                r80 = next((L for L in range(1, N_BDY) if best_F[L] >= 0.80), N_BDY)
                pair_out.append((int(round(min_d[v0 - N_BDY])), r50, r80, best_F))
            if not ok:
                continue
            n_paired += 1
            d_near_list.append(pair_out[0][0])
            d_deep_list.append(pair_out[1][0])
            rec50_near.append(pair_out[0][1])
            rec50_deep.append(pair_out[1][1])
            rec80_near.append(pair_out[0][2])
            rec80_deep.append(pair_out[1][2])
            for L in range(1, N_BDY):
                F_near_by_L[L].append(pair_out[0][3][L])
                F_deep_by_L[L].append(pair_out[1][3][L])

        if n_paired >= 5:
            diff50 = np.array(rec50_deep) - np.array(rec50_near)
            diff80 = np.array(rec80_deep) - np.array(rec80_near)
            t50, p50 = stats.ttest_1samp(diff50, 0.0, alternative="greater")
            t80, p80 = stats.ttest_1samp(diff80, 0.0, alternative="greater")
            w50, pw50 = (stats.wilcoxon(diff50, alternative="greater") if np.any(diff50 != 0) else (0.0, 1.0))
            w80, pw80 = (stats.wilcoxon(diff80, alternative="greater") if np.any(diff80 != 0) else (0.0, 1.0))
            print(f"  [{g:9s}] n_paired={n_paired} (attempts={attempts}) | "
                  f"d_near={np.mean(d_near_list):.2f} vs d_deep={np.mean(d_deep_list):.2f}")
            print(f"            F>=0.50: |A|_near={np.mean(rec50_near):.3f} vs |A|_deep={np.mean(rec50_deep):.3f} "
                  f"(diff={np.mean(diff50):+.3f}, p_t={p50:.3e}, p_wilc={pw50:.3e})")
            print(f"            F>=0.80: |A|_near={np.mean(rec80_near):.3f} vs |A|_deep={np.mean(rec80_deep):.3f} "
                  f"(diff={np.mean(diff80):+.3f}, p_t={p80:.3e}, p_wilc={pw80:.3e})")
            print(f"            max F_Petz(|A|=2,3,4): near=({np.mean(F_near_by_L[2]):.3f}, {np.mean(F_near_by_L[3]):.3f}, {np.mean(F_near_by_L[4]):.3f}) "
                  f"vs deep=({np.mean(F_deep_by_L[2]):.3f}, {np.mean(F_deep_by_L[3]):.3f}, {np.mean(F_deep_by_L[4]):.3f})")
            shell_results[g] = {
                "n_paired": n_paired,
                "d_near": float(np.mean(d_near_list)),
                "d_deep": float(np.mean(d_deep_list)),
                "rec50_near": float(np.mean(rec50_near)),
                "rec50_deep": float(np.mean(rec50_deep)),
                "diff50": float(np.mean(diff50)),
                "p50_t": float(p50),
                "p50_wilc": float(pw50),
                "rec80_near": float(np.mean(rec80_near)),
                "rec80_deep": float(np.mean(rec80_deep)),
                "diff80": float(np.mean(diff80)),
                "p80_t": float(p80),
                "p80_wilc": float(pw80),
            }
        else:
            print(f"  [{g:9s}] insufficient paired 2-shell graphs found ({n_paired} in {attempts} attempts)")

    elapsed = time.time() - t0
    print(f"\nTotal runtime: {elapsed:.1f}s")

    # Save structured results to JSON
    out = {
        "params": {"N_bdy": N_BDY, "N_bulk": N_BULK, "chi": CHI, "d_bulk": D_BULK,
                   "max_peak": MAX_PEAK, "M_exp1": M_EXP1, "M_exp2": M_EXP2},
        "R_tuned": R_tuned,
        "link_means": link_means,
        "max_link_pct_diff": max_link_pct_diff,
        "n_sig_ent_matched": n_sig_ent_matched,
        "n_sig_ent_resid": n_sig_ent_resid,
        "n_sig_topo_matched": n_sig_topo_matched,
        "exp2_stats": exp2_stats,
        "shell_results": shell_results,
        "elapsed_s": elapsed,
    }
    with open("/working_dir/c_8cc0c7a6525c8d65/wave14_agent8_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved results to wave14_agent8_results.json")

if __name__ == "__main__":
    main()
