import math
import numpy as np
from scipy import integrate, stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, connected_components


# ---------------------------------------------------------------------------
# 1. Exact 4D causal diamond sprinkling (Minkowski & dS_4, H=1, R=12)
# ---------------------------------------------------------------------------

def ds4_diamond_volume(eta_minus: float, eta_plus: float, H: float = 1.0) -> float:
    """Exact 4-volume of a dS_4 causal diamond in flat slicing (eta < 0)."""
    def integrand(eta):
        r_max = min(eta - eta_minus, eta_plus - eta)
        return (4.0 * math.pi / 3.0) * (r_max ** 3) / ((H * eta) ** 4)
    eta_mid = 0.5 * (eta_minus + eta_plus)
    v1, _ = integrate.quad(integrand, eta_minus, eta_mid, epsrel=1e-10)
    v2, _ = integrate.quad(integrand, eta_mid, eta_plus, epsrel=1e-10)
    return v1 + v2


def build_ds4_eta_cdf(eta_minus: float, eta_plus: float, H: float = 1.0, n_grid: int = 4000):
    """Precompute inverse CDF table for conformal time eta in dS_4 diamond."""
    etas = np.linspace(eta_minus, eta_plus, n_grid)
    r_max = np.minimum(etas - eta_minus, eta_plus - etas)
    pdf = (4.0 * math.pi / 3.0) * (r_max ** 3) / ((H * etas) ** 4)
    cdf = np.zeros_like(etas)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(etas))
    total_vol = cdf[-1]
    cdf /= total_vol
    return etas, cdf, total_vol


def sprinkle_ds4(rng: np.random.Generator, n_pts: int, eta_minus: float, eta_plus: float,
                 etas_grid: np.ndarray, cdf_grid: np.ndarray, H: float = 1.0):
    """Return array of shape (n_pts, 4) with columns (eta, x, y, z), plus proper time t."""
    u = rng.random(n_pts)
    eta = np.interp(u, cdf_grid, etas_grid)
    r_max = np.minimum(eta - eta_minus, eta_plus - eta)
    r = r_max * (rng.random(n_pts) ** (1.0 / 3.0))
    vecs = rng.normal(size=(n_pts, 3))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    xyz = vecs * r[:, None]
    coords = np.column_stack([eta, xyz])
    # Flat-slicing proper time: t = -(1/H) ln(-H * eta)
    t_prop = -(1.0 / H) * np.log(-H * eta)
    return coords, t_prop


def sprinkle_minkowski(rng: np.random.Generator, n_pts: int, T: float):
    """Exact sprinkling in 4D Minkowski causal diamond t in [-T/2, T/2]."""
    # PDF p(t) proportional to (T/2 - |t|)^3.
    # For half-diamond s = T/2 - |t| in [0, T/2], CDF(s) = (s/(T/2))^4
    signs = rng.choice([-1.0, 1.0], size=n_pts)
    s = (0.5 * T) * (rng.random(n_pts) ** 0.25)
    t = signs * (0.5 * T - s)
    r_max = 0.5 * T - np.abs(t)
    r = r_max * (rng.random(n_pts) ** (1.0 / 3.0))
    vecs = rng.normal(size=(n_pts, 3))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    xyz = vecs * r[:, None]
    coords = np.column_stack([t, xyz])
    return coords, t.copy()


def causal_matrix(coords: np.ndarray) -> np.ndarray:
    """Boolean matrix C[i, j] = True iff i precedes j (valid for both Minkowski and flat dS_4)."""
    dt = coords[None, :, 0] - coords[:, None, 0]  # j - i
    dx = coords[None, :, 1:] - coords[:, None, 1:]
    dr2 = np.sum(dx * dx, axis=2)
    return (dt > 0.0) & (dt * dt >= dr2)


# ---------------------------------------------------------------------------
# 2. Maximal spatial antichain extraction & 2-step causal-diamond link graph
# ---------------------------------------------------------------------------

def extract_maximal_antichain(C: np.ndarray, t_prop: np.ndarray, target_t: float,
                              rng: np.random.Generator) -> np.ndarray:
    """
    Extract a maximal antichain seeded near the waist (target proper time).
    Guarantees:
      - No causal relation between any pair in the antichain.
      - Every element outside the antichain is causally related to >= 1 element inside.
    """
    n = C.shape[0]
    comparable = C | C.T
    order = np.argsort(np.abs(t_prop - target_t))
    # Slight deterministic shuffle within thin bands to avoid bias
    chosen = []
    available = np.ones(n, dtype=bool)
    for idx in order:
        if available[idx]:
            chosen.append(idx)
            available[idx] = False
            available[comparable[idx]] = False
    chosen = np.array(sorted(chosen), dtype=int)
    # Sanity checks
    assert not np.any(comparable[np.ix_(chosen, chosen)]), "Not an antichain!"
    outside = np.setdiff1d(np.arange(n), chosen)
    if outside.size > 0:
        assert np.all(np.any(comparable[np.ix_(outside, chosen)], axis=1)), "Not maximal!"
    return chosen


def build_antichain_graph(coords: np.ndarray, t_prop: np.ndarray, C: np.ndarray,
                          antichain: np.ndarray, delta_tau: float, metric: str, H: float = 1.0):
    """
    Build induced 2-step causal-diamond neighbor graph on the antichain:
    Connect u, v in antichain iff they share a common past OR future causal neighbor w
    such that the proper time tau(w, u) <= delta_tau and tau(w, v) <= delta_tau.
    """
    m = len(antichain)
    # Proper time from all elements to antichain elements
    # For flat dS_4, geodesic proper time is more accurate, or coordinate |t_prop(u)-t_prop(w)|
    # We use the exact geodesic proper time between causally related points when possible,
    # approximated cleanly by delta_t_prop for small intervals:
    t_all = t_prop
    t_A = t_prop[antichain]
    # Causal links from/to antichain:
    # past[i, k] = True iff k is in causal past of antichain[i]
    past = C[:, antichain].T  # shape (m, n)
    future = C[antichain, :]  # shape (m, n)

    if metric == "minkowski":
        dt = coords[None, :, 0] - coords[antichain, None, 0]  # (m, n)
        dx = coords[None, :, 1:] - coords[antichain, None, 1:]
        tau2 = np.maximum(0.0, dt * dt - np.sum(dx * dx, axis=2))
        tau = np.sqrt(tau2)
    else:
        # Exact geodesic proper time in dS_4 flat slicing:
        # cosh(H*tau) = 1 + (-(eta1-eta2)^2 + |x1-x2|^2) / (2 * eta1 * eta2)
        # Note eta1, eta2 < 0 so eta1*eta2 > 0; for timelike interval -(deta)^2 + dr^2 < 0.
        eta1 = coords[antichain, None, 0]
        eta2 = coords[None, :, 0]
        deta = eta2 - eta1
        dx = coords[None, :, 1:] - coords[antichain, None, 1:]
        dr2 = np.sum(dx * dx, axis=2)
        s2 = np.maximum(0.0, deta * deta - dr2)
        arg = 1.0 + s2 / (2.0 * eta1 * eta2)
        tau = np.arccosh(np.maximum(1.0, arg)) / H

    past_near = (past & (tau <= delta_tau)).astype(np.int32)
    future_near = (future & (tau <= delta_tau)).astype(np.int32)

    common_past = past_near @ past_near.T
    common_future = future_near @ future_near.T
    common = common_past + common_future
    np.fill_diagonal(common, 0)
    adj = (common > 0).astype(np.int32)
    return adj, common


def select_subgraph(adj: np.ndarray, coords: np.ndarray, antichain: np.ndarray,
                    n_bdy: int = 10, n_bulk: int = 6):
    """
    Take the largest connected component of the antichain graph, then select a
    spatially localized connected subgraph of size n_bdy + n_bulk, partitioning
    into n_bulk inner nodes (closest to centroid) and n_bdy outer-shell boundary nodes
    (sorted by azimuthal angle phi around centroid in xy-plane).
    """
    n_comp, labels = connected_components(csr_matrix(adj), directed=False)
    comp_sizes = np.bincount(labels)
    best_comp = int(np.argmax(comp_sizes))
    comp_idx = np.where(labels == best_comp)[0]
    total_need = n_bdy + n_bulk
    if len(comp_idx) < total_need:
        return None

    xyz = coords[antichain[comp_idx], 1:]
    centroid = xyz.mean(axis=0)
    dists = np.linalg.norm(xyz - centroid, axis=1)

    # Start from the node closest to the centroid and BFS-grow to total_need nodes
    # (picking nearest-to-centroid frontier node for compactness / spherical ball).
    seed = int(np.argmin(dists))
    sub_adj_full = adj[np.ix_(comp_idx, comp_idx)]
    selected = [seed]
    in_sel = np.zeros(len(comp_idx), dtype=bool)
    in_sel[seed] = True
    while len(selected) < total_need:
        frontier = set()
        for u in selected:
            nbrs = np.where(sub_adj_full[u] > 0)[0]
            for v in nbrs:
                if not in_sel[v]:
                    frontier.add(int(v))
        if not frontier:
            return None
        next_node = min(frontier, key=lambda v: dists[v])
        selected.append(next_node)
        in_sel[next_node] = True

    selected = np.array(selected, dtype=int)
    sub_adj = sub_adj_full[np.ix_(selected, selected)]
    sel_xyz = xyz[selected]
    sel_centroid = sel_xyz.mean(axis=0)
    sel_dists = np.linalg.norm(sel_xyz - sel_centroid, axis=1)

    # Partition into inner bulk (n_bulk) and outer boundary shell (n_bdy)
    rad_order = np.argsort(sel_dists)
    bulk_local = rad_order[:n_bulk]
    bdy_local = rad_order[n_bulk:]

    # Sort boundary nodes by azimuthal angle phi in xy-plane for contiguous intervals
    rel_bdy = sel_xyz[bdy_local] - sel_centroid
    angles = np.arctan2(rel_bdy[:, 1], rel_bdy[:, 0])
    bdy_local = bdy_local[np.argsort(angles)]

    # Reorder subgraph indices so [0 .. n_bdy-1] are boundary, [n_bdy .. n_bdy+n_bulk-1] are bulk
    perm = np.concatenate([bdy_local, bulk_local])
    final_adj = sub_adj[np.ix_(perm, perm)]
    final_xyz = sel_xyz[perm]

    # Check connectivity
    nc, _ = connected_components(csr_matrix(final_adj), directed=False)
    if nc != 1:
        return None

    return final_adj, final_xyz


# ---------------------------------------------------------------------------
# 3. Exact Haar-random tensor network contraction (chi = 2)
# ---------------------------------------------------------------------------

def haar_tensor(rng: np.random.Generator, shape: tuple, chi: int = 2) -> np.ndarray:
    """Exact Haar-random pure state tensor of given shape (normalized)."""
    size = int(np.prod(shape))
    re = rng.normal(size=size)
    im = rng.normal(size=size)
    v = re + 1j * im
    v /= np.linalg.norm(v)
    return v.reshape(shape)


def contract_rtn_exact(adj: np.ndarray, n_bdy: int, rng: np.random.Generator, chi: int = 2) -> np.ndarray:
    """
    Assign exact chi=2 Haar-random tensors to every vertex in the induced subgraph.
    Boundary vertices (0 .. n_bdy-1) each carry 1 extra open physical leg of dim chi.
    Internal graph edges represent maximally entangled Bell pairs (index contractions).
    Contract greedily to obtain the exact boundary statevector of shape (chi,)*n_bdy.
    """
    n_tot = adj.shape[0]
    # Build edge list (u < v)
    edges = []
    for u in range(n_tot):
        for v in range(u + 1, n_tot):
            if adj[u, v] > 0:
                edges.append((u, v))

    # Each tensor entry is [array, list_of_leg_ids]
    # Negative leg IDs: -(i+1) for boundary physical leg i in 0..n_bdy-1
    # Non-negative leg IDs: edge index e in 0..len(edges)-1
    node_legs = [[] for _ in range(n_tot)]
    for i in range(n_bdy):
        node_legs[i].append(-(i + 1))
    for e_idx, (u, v) in enumerate(edges):
        node_legs[u].append(e_idx)
        node_legs[v].append(e_idx)

    tensors = []
    for u in range(n_tot):
        legs = node_legs[u]
        t = haar_tensor(rng, (chi,) * len(legs), chi=chi)
        tensors.append((t, legs))

    # Greedy pairwise contraction minimizing intermediate tensor rank (and size)
    while len(tensors) > 1:
        best_cost = None
        best_pair = None
        # Prefer contracting pairs that share at least one edge
        for i in range(len(tensors)):
            li = set(tensors[i][1])
            for j in range(i + 1, len(tensors)):
                lj = set(tensors[j][1])
                shared = li & lj
                if not shared:
                    continue
                result_rank = len(li) + len(lj) - 2 * len(shared)
                cost = (result_rank, len(li) + len(lj))
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
        if best_pair is None:
            # Should not happen on connected graph
            i, j = 0, 1
        else:
            i, j = best_pair
            if best_cost[0] > 19:
                return None

        ti, legs_i = tensors[i]
        tj, legs_j = tensors[j]
        shared = [l for l in legs_i if l in legs_j]
        axes_i = [legs_i.index(l) for l in shared]
        axes_j = [legs_j.index(l) for l in shared]
        if shared:
            t_new = np.tensordot(ti, tj, axes=(axes_i, axes_j))
        else:
            t_new = np.tensordot(ti, tj, axes=0)
        new_legs = [l for l in legs_i if l not in shared] + [l for l in legs_j if l not in shared]

        # Replace i and j (pop larger index first)
        tensors.pop(j)
        tensors[i] = (t_new, new_legs)

    final_t, final_legs = tensors[0]
    # Permute open legs to canonical order -(1), -(2), ..., -n_bdy
    perm = [final_legs.index(-(i + 1)) for i in range(n_bdy)]
    psi = np.transpose(final_t, perm).reshape(-1)
    norm = np.linalg.norm(psi)
    psi /= norm
    return psi


def entanglement_entropy_and_spectrum(psi: np.ndarray, n_bdy: int, region_A: list):
    """Exact von Neumann entropy S(A) (in nats) and Schmidt eigenvalues p_k."""
    region_A = list(region_A)
    if len(region_A) == 0 or len(region_A) == n_bdy:
        return 0.0, np.array([1.0])
    region_B = [i for i in range(n_bdy) if i not in region_A]
    tensor = psi.reshape((2,) * n_bdy)
    mat = np.transpose(tensor, region_A + region_B).reshape(2 ** len(region_A), 2 ** len(region_B))
    s = np.linalg.svd(mat, compute_uv=False)
    p = s * s
    p = p / np.sum(p)
    p_nz = p[p > 1e-15]
    S = float(-np.sum(p_nz * np.log(p_nz)))
    return S, p


def min_cut_size(adj: np.ndarray, n_bdy: int, region_A: list) -> int:
    """
    Exact minimum edge cut |gamma_A| separating boundary vertices A from bar(A)
    inside the induced causal-set graph (unit edge capacity).
    Note: Wait — boundary vertices themselves have 1 open physical leg of capacity 1
    attached to them, so in the graph with open legs represented as terminals
    connected by capacity-1 edges to their boundary vertex, the RT min-cut is the
    minimum over cuts separating A_terminals from B_terminals!
    We compute BOTH:
      - internal_min_cut: separating boundary nodes A from B in adj directly
      - terminal_min_cut: with capacity-1 boundary legs (always <= min(|A|, |B|))
    """
    n_tot = adj.shape[0]
    region_A = set(region_A)
    region_B = set(range(n_bdy)) - region_A

    # With terminal super-source S and super-sink T
    # Node indices: 0..n_tot-1 (graph), n_tot..n_tot+n_bdy-1 (terminals), S, T
    N_nodes = n_tot + n_bdy + 2
    S = n_tot + n_bdy
    T = n_tot + n_bdy + 1
    cap = np.zeros((N_nodes, N_nodes), dtype=np.int32)
    for u in range(n_tot):
        for v in range(n_tot):
            if adj[u, v] > 0:
                cap[u, v] = 1
    BIG = n_tot * n_tot + 10
    for i in range(n_bdy):
        term = n_tot + i
        cap[i, term] = 1
        cap[term, i] = 1
        if i in region_A:
            cap[S, term] = BIG
        else:
            cap[term, T] = BIG
    flow = maximum_flow(csr_matrix(cap), S, T).flow_value
    return int(flow)


def internal_min_cut_size(adj: np.ndarray, n_bdy: int, region_A: list) -> int:
    """Minimum number of internal graph edges separating boundary vertices A from B."""
    n_tot = adj.shape[0]
    region_A = set(region_A)
    N_nodes = n_tot + 2
    S = n_tot
    T = n_tot + 1
    cap = np.zeros((N_nodes, N_nodes), dtype=np.int32)
    for u in range(n_tot):
        for v in range(n_tot):
            if adj[u, v] > 0:
                cap[u, v] = 1
    BIG = n_tot * n_tot + 10
    for i in range(n_bdy):
        if i in region_A:
            cap[S, i] = BIG
        else:
            cap[i, T] = BIG
    return int(maximum_flow(csr_matrix(cap), S, T).flow_value)


# ---------------------------------------------------------------------------
# 4. Run experiment for both Minkowski and dS_4
# ---------------------------------------------------------------------------

def run_ensemble(metric: str, M: int, n_sprinkle: int, n_bdy: int, n_bulk: int,
                 delta_tau: float, seed: int, eta_minus: float = None, eta_plus: float = None,
                 etas_grid=None, cdf_grid=None, T_mink: float = None, H: float = 1.0):
    rng = np.random.default_rng(seed)
    results = []
    attempts = 0

    # Define canonical regions for I_3(A:B:C) on n_bdy = 10:
    # Adjacent 2-2-2 (leaving 4 in D) and 3-3-3 (leaving 1 in D)
    i3_configs = {
        "adj_2_2_2": ([0, 1], [2, 3], [4, 5]),
        "adj_3_3_3": ([0, 1, 2], [3, 4, 5], [6, 7, 8]),
        "sep_2_2_2": ([0, 1], [3, 4], [7, 8]),
    }

    # Single contiguous intervals of lengths 1..n_bdy//2
    interval_sizes = list(range(1, n_bdy // 2 + 1))

    while len(results) < M and attempts < M * 15:
        attempts += 1
        if metric == "ds4":
            coords, t_prop = sprinkle_ds4(rng, n_sprinkle, eta_minus, eta_plus, etas_grid, cdf_grid, H=H)
            target_t = 0.5 * (-(1.0 / H) * math.log(-H * eta_minus) + (-(1.0 / H) * math.log(-H * eta_plus)))
        else:
            coords, t_prop = sprinkle_minkowski(rng, n_sprinkle, T_mink)
            target_t = 0.0

        C = causal_matrix(coords)
        ac = extract_maximal_antichain(C, t_prop, target_t, rng)
        if len(ac) < n_bdy + n_bulk + 5:
            continue

        adj_full, _ = build_antichain_graph(coords, t_prop, C, ac, delta_tau, metric=metric, H=H)
        sub = select_subgraph(adj_full, coords, ac, n_bdy=n_bdy, n_bulk=n_bulk)
        if sub is None:
            continue
        adj, xyz = sub

        # Contract exact chi=2 Haar RTN
        psi = contract_rtn_exact(adj, n_bdy, rng, chi=2)
        if psi is None:
            continue

        # Graph stats on the selected subgraph
        degs = adj.sum(axis=1)
        mean_deg = float(np.mean(degs))
        bulk_deg = float(np.mean(degs[n_bdy:]))
        bdy_deg = float(np.mean(degs[:n_bdy]))
        full_degs = adj_full.sum(axis=1)
        mean_deg_full = float(np.mean(full_degs))

        # (a) S(A) vs |gamma_A| for all contiguous intervals of length 1..n_bdy//2
        sa_records = []
        half_cut_spectrum = None
        for L in interval_sizes:
            for start in range(n_bdy):
                reg = [(start + k) % n_bdy for k in range(L)]
                S, spec = entanglement_entropy_and_spectrum(psi, n_bdy, reg)
                cut_term = min_cut_size(adj, n_bdy, reg)
                cut_int = internal_min_cut_size(adj, n_bdy, reg)
                sa_records.append((L, S, S / math.log(2.0), cut_term, cut_int))
                if L == n_bdy // 2 and start == 0:
                    half_cut_spectrum = np.sort(spec)[::-1]

        # (b) Tripartite mutual information I_3(A:B:C)
        i3_vals = {}
        for name, (A, B, C_reg) in i3_configs.items():
            sA, _ = entanglement_entropy_and_spectrum(psi, n_bdy, A)
            sB, _ = entanglement_entropy_and_spectrum(psi, n_bdy, B)
            sC, _ = entanglement_entropy_and_spectrum(psi, n_bdy, C_reg)
            sAB, _ = entanglement_entropy_and_spectrum(psi, n_bdy, A + B)
            sAC, _ = entanglement_entropy_and_spectrum(psi, n_bdy, A + C_reg)
            sBC, _ = entanglement_entropy_and_spectrum(psi, n_bdy, B + C_reg)
            sABC, _ = entanglement_entropy_and_spectrum(psi, n_bdy, A + B + C_reg)
            # Standard holographic mutual info sign: I_3 = S(A)+S(B)+S(C)-S(AB)-S(AC)-S(BC)+S(ABC)
            i3 = sA + sB + sC - sAB - sAC - sBC + sABC
            i3_vals[name] = i3 / math.log(2.0)  # in bits

        results.append({
            "ac_size": len(ac),
            "mean_deg_full": mean_deg_full,
            "mean_deg": mean_deg,
            "bulk_deg": bulk_deg,
            "bdy_deg": bdy_deg,
            "sa_records": sa_records,
            "half_cut_spectrum": half_cut_spectrum,
            "i3": i3_vals,
        })

    return results, attempts


def main():
    H = 1.0
    # dS_4 flat slicing causal diamond with proper height H*tau_0 = 2.0 (strong curvature, R = 12 H^2 = 12)
    tau_0 = 2.0
    eta_plus = -1.0
    eta_minus = -math.exp(tau_0)
    etas_grid, cdf_grid, V4_ds4 = build_ds4_eta_cdf(eta_minus, eta_plus, H=H)
    V4_ds4_exact = ds4_diamond_volume(eta_minus, eta_plus, H=H)
    # Volume-matched Minkowski diamond: V4 = (pi/24) * T^4
    T_mink = (24.0 * V4_ds4_exact / math.pi) ** 0.25

    N_SPRINKLE = 800
    N_BDY = 10
    N_BULK = 6
    M = 30
    DELTA_TAU = 0.11

    print("=== Bridge 4 Setup ===")
    print(f"dS_4: H={H}, R=12*H^2={12*H*H:.1f}, eta in [{eta_minus:.4f}, {eta_plus:.4f}], tau_0={tau_0:.2f}")
    print(f"Exact V_4(dS_4) = {V4_ds4_exact:.6f} (grid={V4_ds4:.6f})")
    print(f"Volume-matched Minkowski height T = {T_mink:.6f}, V_4(Mink) = {(math.pi/24)*T_mink**4:.6f}")
    print(f"N_sprinkle = {N_SPRINKLE}, rho = {N_SPRINKLE/V4_ds4_exact:.3f}")
    print(f"Subgraph: N_bdy={N_BDY}, N_bulk={N_BULK}, chi=2, delta_tau={DELTA_TAU}, M={M} realizations\n")

    mink_res, mink_att = run_ensemble(
        "minkowski", M=M, n_sprinkle=N_SPRINKLE, n_bdy=N_BDY, n_bulk=N_BULK,
        delta_tau=DELTA_TAU, seed=20261221, T_mink=T_mink, H=H
    )
    ds4_res, ds4_att = run_ensemble(
        "ds4", M=M, n_sprinkle=N_SPRINKLE, n_bdy=N_BDY, n_bulk=N_BULK,
        delta_tau=DELTA_TAU, seed=20261222, eta_minus=eta_minus, eta_plus=eta_plus,
        etas_grid=etas_grid, cdf_grid=cdf_grid, H=H
    )

    print(f"Completed: Minkowski {len(mink_res)}/{M} (attempts={mink_att}), dS_4 {len(ds4_res)}/{M} (attempts={ds4_att})\n")

    for label, res in [("Minkowski", mink_res), ("dS_4 (H=1, R=12)", ds4_res)]:
        ac_sizes = [r["ac_size"] for r in res]
        mdeg_f = [r["mean_deg_full"] for r in res]
        mdeg = [r["mean_deg"] for r in res]
        bdeg = [r["bulk_deg"] for r in res]
        bdy_deg = [r["bdy_deg"] for r in res]
        print(f"--- {label} Graph Stats ---")
        print(f"  |Antichain|      : {np.mean(ac_sizes):.2f} +/- {np.std(ac_sizes, ddof=1):.2f}")
        print(f"  <deg>_full       : {np.mean(mdeg_f):.3f} +/- {np.std(mdeg_f, ddof=1):.3f}")
        print(f"  <deg>_subgraph   : {np.mean(mdeg):.3f} +/- {np.std(mdeg, ddof=1):.3f} (bulk={np.mean(bdeg):.3f}, bdy={np.mean(bdy_deg):.3f})")

        # RT scaling: S(A) [bits] vs min-cut (terminal and internal)
        all_recs = [x for r in res for x in r["sa_records"]]
        Ls = np.array([x[0] for x in all_recs])
        S_bits = np.array([x[2] for x in all_recs])
        cut_term = np.array([x[3] for x in all_recs])
        cut_int = np.array([x[4] for x in all_recs])

        lin_term = stats.linregress(cut_term, S_bits)
        lin_int = stats.linregress(cut_int, S_bits)
        print(f"  RT fit (terminal min-cut): slope={lin_term.slope:.4f}, intercept={lin_term.intercept:.4f}, R^2={lin_term.rvalue**2:.4f}, r={lin_term.rvalue:.4f}, p={lin_term.pvalue:.3e}")
        print(f"  RT fit (internal min-cut): slope={lin_int.slope:.4f}, intercept={lin_int.intercept:.4f}, R^2={lin_int.rvalue**2:.4f}, r={lin_int.rvalue:.4f}, p={lin_int.pvalue:.3e}")
        print("  By region size |A|:")
        for L in range(1, N_BDY // 2 + 1):
            mask = Ls == L
            print(f"    |A|={L}: S={np.mean(S_bits[mask]):.4f}+/-{np.std(S_bits[mask], ddof=1):.4f} bits | "
                  f"cut_term={np.mean(cut_term[mask]):.3f} | cut_int={np.mean(cut_int[mask]):.3f} | "
                  f"S/cut_term={np.mean(S_bits[mask])/np.mean(cut_term[mask]):.4f}")

        # Tripartite mutual information I_3
        print("  Tripartite mutual information I_3 (bits):")
        for cfg in ["adj_2_2_2", "adj_3_3_3", "sep_2_2_2"]:
            vals = np.array([r["i3"][cfg] for r in res])
            frac_neg = float(np.mean(vals < 0))
            tstat, pval = stats.ttest_1samp(vals, 0.0)
            se = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
            print(f"    {cfg}: mean={np.mean(vals):.4f} +/- {se:.4f} (sd={np.std(vals, ddof=1):.4f}), "
                  f"frac(I_3<0)={frac_neg:.3f}, t={tstat:.3f}, p={pval:.3e}")
        print()

    # (c) Curvature sensitivity: Welch t-tests dS_4 vs Minkowski
    print("=== Curvature Sensitivity: dS_4 vs Volume-Matched Minkowski (Welch t-test) ===")
    comparisons = [
        ("|Antichain|", [r["ac_size"] for r in ds4_res], [r["ac_size"] for r in mink_res]),
        ("<deg>_full", [r["mean_deg_full"] for r in ds4_res], [r["mean_deg_full"] for r in mink_res]),
        ("<deg>_subgraph", [r["mean_deg"] for r in ds4_res], [r["mean_deg"] for r in mink_res]),
        ("<deg>_bulk", [r["bulk_deg"] for r in ds4_res], [r["bulk_deg"] for r in mink_res]),
        ("<deg>_bdy", [r["bdy_deg"] for r in ds4_res], [r["bdy_deg"] for r in mink_res]),
    ]
    for L in [1, 2, 3, 4, 5]:
        ds_S = [np.mean([x[2] for x in r["sa_records"] if x[0] == L]) for r in ds4_res]
        mk_S = [np.mean([x[2] for x in r["sa_records"] if x[0] == L]) for r in mink_res]
        comparisons.append((f"S(|A|={L}) [bits]", ds_S, mk_S))
        ds_c = [np.mean([x[3] for x in r["sa_records"] if x[0] == L]) for r in ds4_res]
        mk_c = [np.mean([x[3] for x in r["sa_records"] if x[0] == L]) for r in mink_res]
        comparisons.append((f"cut_term(|A|={L})", ds_c, mk_c))
        ds_ci = [np.mean([x[4] for x in r["sa_records"] if x[0] == L]) for r in ds4_res]
        mk_ci = [np.mean([x[4] for x in r["sa_records"] if x[0] == L]) for r in mink_res]
        comparisons.append((f"cut_int(|A|={L})", ds_ci, mk_ci))

    # Entanglement spectrum (top 5 eigenvalues of half-cut rho_A, |A|=5)
    ds_spec = np.array([r["half_cut_spectrum"] for r in ds4_res])
    mk_spec = np.array([r["half_cut_spectrum"] for r in mink_res])
    for k in range(5):
        comparisons.append((f"lambda_{k+1} (|A|=5)", ds_spec[:, k], mk_spec[:, k]))

    # I_3 comparisons
    for cfg in ["adj_2_2_2", "adj_3_3_3", "sep_2_2_2"]:
        ds_i3 = [r["i3"][cfg] for r in ds4_res]
        mk_i3 = [r["i3"][cfg] for r in mink_res]
        comparisons.append((f"I_3({cfg}) [bits]", ds_i3, mk_i3))

    for name, a, b in comparisons:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        tstat, pval = stats.ttest_ind(a, b, equal_var=False)
        print(f"  {name:22s}: dS4={np.mean(a):.4f} vs Mink={np.mean(b):.4f} | diff={np.mean(a)-np.mean(b):+.4f} | Welch t={tstat:+.3f}, p={pval:.4e}")

    # Entanglement spectrum participation ratio (effective Schmidt rank)
    ds_pr = 1.0 / np.sum(ds_spec ** 2, axis=1)
    mk_pr = 1.0 / np.sum(mk_spec ** 2, axis=1)
    t_pr, p_pr = stats.ttest_ind(ds_pr, mk_pr, equal_var=False)
    print(f"  {'Schmidt PR (|A|=5)':22s}: dS4={np.mean(ds_pr):.4f} vs Mink={np.mean(mk_pr):.4f} | diff={np.mean(ds_pr)-np.mean(mk_pr):+.4f} | Welch t={t_pr:+.3f}, p={p_pr:.4e}")


if __name__ == "__main__":
    main()
