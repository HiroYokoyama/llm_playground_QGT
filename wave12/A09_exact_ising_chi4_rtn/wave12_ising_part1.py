import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import math
import numpy as np
from itertools import product

# ==============================================================================
# PART 1: EXACT FINITE-CHI 2-REPLICA ISING DOMAIN-WALL PARTITION FUNCTION
# ==============================================================================

def build_9node_2ring_graph():
    """
    9-bulk-node 2-ring hyperbolic graph (inner 3-ring L0 + outer 6-ring L1, N_bdy=12).
    Bulk nodes: 0,1,2 (L0); 3,4,5,6,7,8 (L1).
    Boundary legs: 0..11, 2 legs per outer node (3..8).
    """
    n_bulk = 9
    n_bdy = 12
    int_edges = [
        # Inner 3-ring L0
        (0, 1), (1, 2), (2, 0),
        # Outer 6-ring L1
        (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 3),
        # Radial edges L0 -> L1
        (0, 3), (0, 4),
        (1, 5), (1, 6),
        (2, 7), (2, 8),
    ]
    # Boundary leg b attached to bulk node bdy_attach[b]
    bdy_attach = [3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]
    return n_bulk, n_bdy, int_edges, bdy_attach

def build_10node_tree_graph():
    """
    10-bulk-node binary tree with 12 boundary legs (for comparison with 9-node 2-ring).
    Root 0 (deg 3? Wait: 10 internal nodes of deg 3 has 10*3 - 2*9 = 12 boundary legs!).
    Every single bulk node has degree 3 (pure 3-regular tree with 10 vertices and 12 leaves).
    Let's verify:
      V_int = 10, E_int = 9 (tree). Sum of internal degrees = 18.
      With every bulk node degree 3: sum of total degrees = 30.
      So N_bdy = 30 - 18 = 12! Exact match!
    """
    n_bulk = 10
    n_bdy = 12
    # Root 0 connected to 1, 2, 3 (3 branches -> 3 leaves? No, 10 nodes:
    # 0 -> 1, 2, 3 (4 nodes)
    # 1 -> 4, 5 (6 nodes)
    # 2 -> 6, 7 (8 nodes)
    # 3 -> 8, 9 (10 nodes)
    # Nodes 4,5,6,7,8,9 each have 1 internal edge -> 2 boundary legs each -> 6*2 = 12 bdy legs!
    int_edges = [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5),
        (2, 6), (2, 7),
        (3, 8), (3, 9),
    ]
    bdy_attach = [4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9]
    return n_bulk, n_bdy, int_edges, bdy_attach

def precompute_ising_configs(n_bulk, int_edges):
    """Precompute all 2^n_bulk spin configurations (+1/-1) and internal domain-wall counts."""
    n_cfg = 1 << n_bulk
    idx = np.arange(n_cfg, dtype=np.int32)
    # spins[c, v] in {0, 1} representing {+1, -1} (0 = +1/I, 1 = -1/F)
    spins = np.array([(idx >> v) & 1 for v in range(n_bulk)], dtype=np.int8).T  # (n_cfg, n_bulk)
    dw_int = np.zeros(n_cfg, dtype=np.int16)
    for u, v in int_edges:
        dw_int += (spins[:, u] != spins[:, v]).astype(np.int16)
    return spins, dw_int

def domain_wall_histogram(spins, dw_int, bdy_attach, subset_A):
    """
    Exact histogram of total domain-wall count N_DW(sigma; A) across all 2^n_bulk configs.
    h_b = 1 (swap/F) if b in A else 0 (id/I).
    """
    dw = dw_int.copy()
    A_set = set(subset_A)
    for b, u in enumerate(bdy_attach):
        h_b = 1 if b in A_set else 0
        dw += (spins[:, u] != h_b).astype(np.int16)
    max_dw = int(dw.max())
    hist = np.bincount(dw, minlength=max_dw + 1)
    return hist

def exact_rt_cut_from_hist(hist):
    """Exact RT min-cut = smallest k with hist[k] > 0."""
    return int(np.nonzero(hist)[0][0])

def exact_s2_ising_from_hist(hist_A, hist_empty, chi):
    """
    Returns S_2^Ising(A; chi) / log_2(chi) = -log_chi[Z_2(A; chi) / Z_2(empty; chi)]
    Uses log-space for numerical stability across huge chi.
    """
    log_chi = math.log(chi)
    k_A = np.arange(len(hist_A), dtype=np.float64)
    mask_A = hist_A > 0
    terms_A = np.log(hist_A[mask_A].astype(np.float64)) - k_A[mask_A] * log_chi
    m_A = terms_A.max()
    log_Z_A = m_A + math.log(np.sum(np.exp(terms_A - m_A)))

    k_E = np.arange(len(hist_empty), dtype=np.float64)
    mask_E = hist_empty > 0
    terms_E = np.log(hist_empty[mask_E].astype(np.float64)) - k_E[mask_E] * log_chi
    m_E = terms_E.max()
    log_Z_E = m_E + math.log(np.sum(np.exp(terms_E - m_E)))

    return -(log_Z_A - log_Z_E) / log_chi

def analyze_graph_ising(name, n_bulk, n_bdy, int_edges, bdy_attach, chis):
    print(f"\n{'='*80}")
    print(f"GRAPH: {name} (V_bulk={n_bulk}, E_int={len(int_edges)}, N_bdy={n_bdy}, 2^V={1<<n_bulk})")
    print(f"{'='*80}")
    spins, dw_int = precompute_ising_configs(n_bulk, int_edges)
    hist_empty = domain_wall_histogram(spins, dw_int, bdy_attach, [])

    # Contiguous intervals |A| = 1..6 averaged over all cyclic shifts
    print("\n--- Contiguous |A| = 1..6 (averaged over all 12 cyclic shifts) ---")
    rt_cuts = {}
    for k in range(1, 7):
        hists = [domain_wall_histogram(spins, dw_int, bdy_attach, [(s+i)%n_bdy for i in range(k)]) for s in range(n_bdy)]
        cuts = [exact_rt_cut_from_hist(h) for h in hists]
        rt_cuts[k] = np.mean(cuts)
        print(f"  |A|={k}: exact RT cuts across shifts = {cuts}, mean = {rt_cuts[k]:.4f}")

    # Print table for contiguous |A| = 1..6
    header = "chi  | " + " | ".join([f"|A|={k} (def%)" for k in range(1, 7)])
    print("\n" + header)
    print("-" * len(header))
    for chi in chis:
        row = []
        for k in range(1, 7):
            vals = []
            for s in range(n_bdy):
                A = [(s+i)%n_bdy for i in range(k)]
                h = domain_wall_histogram(spins, dw_int, bdy_attach, A)
                vals.append(exact_s2_ising_from_hist(h, hist_empty, chi))
            mean_s2 = np.mean(vals)
            deficit = 100.0 * (1.0 - mean_s2 / rt_cuts[k])
            row.append(f"{mean_s2:5.3f}({deficit:4.1f}%)")
        print(f"{chi:4d} | " + " | ".join(row))

    # Also compute exact S_2(A; chi) for specific partition alignments:
    # 1) I_3(3-3-3-3) averaged over all cyclic shifts
    # 2) I_3(2-2-2-6) averaged over all cyclic shifts AND separately by shift parity (even vs odd)
    # 3) Disjoint I(A:B) for A={0,1}, B={4,5} (and averaged)
    def eval_I3(partition_sizes, shifts=None):
        if shifts is None:
            shifts = range(n_bdy)
        # Precompute histograms for each shift
        all_h = []
        for s in shifts:
            A = [(s + i) % n_bdy for i in range(partition_sizes[0])]
            B = [(s + partition_sizes[0] + i) % n_bdy for i in range(partition_sizes[1])]
            C = [(s + partition_sizes[0] + partition_sizes[1] + i) % n_bdy for i in range(partition_sizes[2])]
            AB = A + B
            BC = B + C
            AC = A + C
            ABC = A + B + C
            all_h.append((
                domain_wall_histogram(spins, dw_int, bdy_attach, A),
                domain_wall_histogram(spins, dw_int, bdy_attach, B),
                domain_wall_histogram(spins, dw_int, bdy_attach, C),
                domain_wall_histogram(spins, dw_int, bdy_attach, AB),
                domain_wall_histogram(spins, dw_int, bdy_attach, BC),
                domain_wall_histogram(spins, dw_int, bdy_attach, AC),
                domain_wall_histogram(spins, dw_int, bdy_attach, ABC),
            ))
        return all_h

    h_3333_even = eval_I3((3, 3, 3, 3), shifts=[0, 2, 4, 6, 8, 10])
    h_3333_odd = eval_I3((3, 3, 3, 3), shifts=[1, 3, 5, 7, 9, 11])
    h_3333_all = eval_I3((3, 3, 3, 3), shifts=range(n_bdy))

    h_2226_even = eval_I3((2, 2, 2, 6), shifts=[0, 2, 4, 6, 8, 10])
    h_2226_odd = eval_I3((2, 2, 2, 6), shifts=[1, 3, 5, 7, 9, 11])
    h_2226_all = eval_I3((2, 2, 2, 6), shifts=range(n_bdy))

    def i3_from_hlist(hlist, chi):
        vals = []
        for hA, hB, hC, hAB, hBC, hAC, hABC in hlist:
            sA = exact_s2_ising_from_hist(hA, hist_empty, chi)
            sB = exact_s2_ising_from_hist(hB, hist_empty, chi)
            sC = exact_s2_ising_from_hist(hC, hist_empty, chi)
            sAB = exact_s2_ising_from_hist(hAB, hist_empty, chi)
            sBC = exact_s2_ising_from_hist(hBC, hist_empty, chi)
            sAC = exact_s2_ising_from_hist(hAC, hist_empty, chi)
            sABC = exact_s2_ising_from_hist(hABC, hist_empty, chi)
            vals.append(sA + sB + sC - sAB - sBC - sAC + sABC)
        return float(np.mean(vals))

    def i3_rt_from_hlist(hlist):
        vals = []
        for hA, hB, hC, hAB, hBC, hAC, hABC in hlist:
            vals.append(
                exact_rt_cut_from_hist(hA) + exact_rt_cut_from_hist(hB) + exact_rt_cut_from_hist(hC)
                - exact_rt_cut_from_hist(hAB) - exact_rt_cut_from_hist(hBC) - exact_rt_cut_from_hist(hAC)
                + exact_rt_cut_from_hist(hABC)
            )
        return float(np.mean(vals)), vals

    rt_3333_all, rt_3333_vals = i3_rt_from_hlist(h_3333_all)
    rt_2226_all, rt_2226_vals = i3_rt_from_hlist(h_2226_all)
    print(f"\n--- Exact RT I_3 ---")
    print(f"  I_3(3-3-3-3) shifts={rt_3333_vals}, mean={rt_3333_all:.4f}")
    print(f"  I_3(2-2-2-6) shifts={rt_2226_vals}, mean={rt_2226_all:.4f}")

    # Disjoint I(A:B) for adjacent-separated blocks of size 2 separated by 2 (A={0,1}, B={4,5}) and size 3 separated by 3 (A={0,1,2}, B={6,7,8})
    def eval_I2(size, sep, shifts=range(n_bdy)):
        all_h = []
        for s in shifts:
            A = [(s + i) % n_bdy for i in range(size)]
            B = [(s + size + sep + i) % n_bdy for i in range(size)]
            all_h.append((
                domain_wall_histogram(spins, dw_int, bdy_attach, A),
                domain_wall_histogram(spins, dw_int, bdy_attach, B),
                domain_wall_histogram(spins, dw_int, bdy_attach, A + B),
            ))
        return all_h

    h_I2_2_2 = eval_I2(2, 2)
    h_I2_3_3 = eval_I2(3, 3)

    def i2_from_hlist(hlist, chi):
        vals = []
        for hA, hB, hAB in hlist:
            vals.append(
                exact_s2_ising_from_hist(hA, hist_empty, chi)
                + exact_s2_ising_from_hist(hB, hist_empty, chi)
                - exact_s2_ising_from_hist(hAB, hist_empty, chi)
            )
        return float(np.mean(vals))

    print("\n--- I_3 and Disjoint I(A:B) vs chi ---")
    print("chi  | I3(3333)all | I3(3333)even | I3(3333)odd | I3(2226)all | I3(2226)even | I3(2226)odd | I(2:2,g2) | I(3:3,g3)")
    print("-" * 114)
    for chi in chis:
        print(
            f"{chi:4d} | "
            f"{i3_from_hlist(h_3333_all, chi):11.5f} | "
            f"{i3_from_hlist(h_3333_even, chi):12.5f} | "
            f"{i3_from_hlist(h_3333_odd, chi):11.5f} | "
            f"{i3_from_hlist(h_2226_all, chi):11.5f} | "
            f"{i3_from_hlist(h_2226_even, chi):12.5f} | "
            f"{i3_from_hlist(h_2226_odd, chi):11.5f} | "
            f"{i2_from_hlist(h_I2_2_2, chi):9.5f} | "
            f"{i2_from_hlist(h_I2_3_3, chi):9.5f}"
        )

    # Fine scan for chi_* (turnover minimum of I_3(2-2-2-6)) and convergence thresholds
    if "9-Node" in name:
        print("\n--- Fine Threshold & Turnover Analysis (9-Node 2-Ring) ---")
        chi_scan = np.unique(np.concatenate([
            np.arange(2, 50, 0.25),
            np.logspace(math.log10(50), math.log10(1e6), 500)
        ]))
        # Turnover for I_3(2-2-2-6) all-shifts, even, odd
        for label, hlist in [("all", h_2226_all), ("even", h_2226_even), ("odd", h_2226_odd)]:
            vals = np.array([i3_from_hlist(hlist, c) for c in chi_scan])
            idx_min = int(np.argmin(vals))
            print(f"  I_3(2-2-2-6) [{label}]: min = {vals[idx_min]:.6f} at chi_* = {chi_scan[idx_min]:.2f}")

        # Exact chi for <5% RT deficit at |A|=6 (all shifts mean)
        h_6_list = [domain_wall_histogram(spins, dw_int, bdy_attach, [(s+i)%n_bdy for i in range(6)]) for s in range(n_bdy)]
        chi_A6_5pct = None
        for c in chi_scan:
            s6 = np.mean([exact_s2_ising_from_hist(h, hist_empty, c) for h in h_6_list])
            def6 = 1.0 - s6 / rt_cuts[6]
            if def6 < 0.05:
                chi_A6_5pct = (c, s6, def6 * 100.0)
                break
        if chi_A6_5pct:
            print(f"  |A|=6 <5% RT deficit: chi = {chi_A6_5pct[0]:.2f} (S_2/log_2(chi) = {chi_A6_5pct[1]:.4f}, deficit = {chi_A6_5pct[2]:.3f}%)")

        # Exact chi for >90% RT convergence for I_3(3-3-3-3)
        for label, hlist in [("all", h_3333_all), ("even", h_3333_even), ("odd", h_3333_odd)]:
            rt_val, _ = i3_rt_from_hlist(hlist)
            if rt_val == 0:
                continue
            found = None
            for c in chi_scan:
                v = i3_from_hlist(hlist, c)
                if v / rt_val >= 0.90:
                    found = (c, v, 100.0 * v / rt_val)
                    break
            if found:
                print(f"  I_3(3-3-3-3) [{label}] >90% RT ({rt_val:.4f}): chi = {found[0]:.2f} (val = {found[1]:.4f}, {found[2]:.2f}%)")
            else:
                v_last = i3_from_hlist(hlist, chi_scan[-1])
                print(f"  I_3(3-3-3-3) [{label}] >90% RT ({rt_val:.4f}): NOT reached by chi={chi_scan[-1]:.0f} (val={v_last:.4f})")

def main():
    chis = [2, 3, 4, 5, 6, 8, 12, 16, 32, 64, 128]
    g9 = build_9node_2ring_graph()
    analyze_graph_ising("9-Node 2-Ring Hyperbolic (L0=3, L1=6, N_bdy=12)", *g9, chis)
    g10 = build_10node_tree_graph()
    analyze_graph_ising("10-Node 3-Regular Tree (N_bdy=12)", *g10, chis)

if __name__ == "__main__":
    main()
