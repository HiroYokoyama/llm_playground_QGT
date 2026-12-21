import time
import numpy as np
from scipy.stats import unitary_group
from probe_flrw_stats import sample_flrw_diamond, causal_and_hasse

def greedy_contract_rtn(adj_edges, n_nodes, bdry_nodes, chi, rng):
    """
    Exact Hayden-style Random Tensor Network contraction with zero truncation.
    Each node v gets a random complex Gaussian tensor over its incident edges
    (+ boundary leg if v in bdry_nodes).
    We contract edges using a greedy min-cost (min resulting tensor size) order.
    """
    # Map each edge (u, v) to a unique leg id
    # Represent each active tensor as (array, list_of_leg_ids)
    edge_legs = {e: idx for idx, e in enumerate(adj_edges)}
    n_edges = len(adj_edges)
    bdry_leg_start = n_edges
    bdry_map = {v: bdry_leg_start + i for i, v in enumerate(bdry_nodes)}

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
        # Complex Gaussian (Haar-like normalized random tensor)
        arr = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        arr /= np.linalg.norm(arr)
        tensors.append((arr, legs))

    # Contract internal legs one pair of tensors at a time
    while True:
        # Find all pairs of tensors that share at least one leg
        best_cost = None
        best_pair = None
        best_common = None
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

        for (a, b), common in pair_common.items():
            n_out = len(tensors[a][1]) + len(tensors[b][1]) - 2 * len(common)
            cost = n_out
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_pair = (a, b)
                best_common = common

        a, b = best_pair
        arr_a, legs_a = tensors[a]
        arr_b, legs_b = tensors[b]
        axes_a = [legs_a.index(l) for l in best_common]
        axes_b = [legs_b.index(l) for l in best_common]
        new_arr = np.tensordot(arr_a, arr_b, axes=(axes_a, axes_b))
        new_legs = [l for l in legs_a if l not in best_common] + [l for l in legs_b if l not in best_common]
        norm = np.linalg.norm(new_arr)
        if norm > 0:
            new_arr = new_arr / norm

        # Replace tensors
        tensors[a] = (new_arr, new_legs)
        tensors.pop(b)

    # Outer product remaining disconnected components
    if not tensors:
        return None, []
    arr, legs = tensors[0]
    for arr_k, legs_k in tensors[1:]:
        arr = np.tensordot(arr, arr_k, axes=0)
        legs = legs + legs_k
    return arr, legs

def haar_unitary(dim, rng):
    """Fast Haar random unitary via QR decomposition (Mezzadri 2007)."""
    z = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def apply_2site_gate(psi, gate, u, v, n_sites, chi):
    """Apply (chi^2, chi^2) gate to sites (u, v) of state tensor psi of shape (chi,)*n_sites."""
    # Move u, v to front
    perm = [u, v] + [i for i in range(n_sites) if i != u and i != v]
    inv_perm = np.argsort(perm)
    t = np.transpose(psi, perm).reshape(chi * chi, -1)
    t = gate @ t
    return np.transpose(t.reshape((chi,) * n_sites), inv_perm)

def main():
    rng = np.random.default_rng(123)
    # Test static RTN chi=2,3,4 on N=12
    eta, xyz, _ = sample_flrw_diamond(12, "minkowski", 0.85, rng)
    _, L = causal_and_hasse(eta, xyz)
    edges = [(i, j) for i in range(12) for j in range(i + 1, 12) if L[i, j] == 1]
    bdry = [0, 1, 2, 9, 10, 11]
    print(f"Sample N=12 graph: {len(edges)} links, max_deg={(L.sum(0)+L.sum(1)).max()}")

    for chi in [2, 3, 4]:
        t0 = time.time()
        for _ in range(10):
            arr, legs = greedy_contract_rtn(edges, 12, bdry, chi, rng)
        dt = (time.time() - t0) / 10.0
        print(f"Static RTN N=12, N_bdry=6, chi={chi}: {dt*1000:.2f} ms/realization")

    # Test Haar brickwork chi=2,3 on N=12
    for chi in [2, 3]:
        t0 = time.time()
        psi = np.zeros((chi,) * 12, dtype=np.complex128)
        psi[(0,) * 12] = 1.0
        for layer in range(2):
            for (u, v) in edges:
                g = haar_unitary(chi * chi, rng)
                psi = apply_2site_gate(psi, g, u, v, 12, chi)
        dt = time.time() - t0
        print(f"Haar brickwork N=12, chi={chi}, d=2 ({len(edges)} links): {dt*1000:.2f} ms/realization")

if __name__ == "__main__":
    main()
