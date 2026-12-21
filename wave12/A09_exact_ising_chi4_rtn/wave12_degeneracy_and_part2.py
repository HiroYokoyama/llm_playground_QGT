import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import math
import numpy as np

# Reuse Part 1 exact Ising helpers
from wave12_ising_part1 import (
    build_9node_2ring_graph,
    precompute_ising_configs,
    domain_wall_histogram,
    exact_rt_cut_from_hist,
    exact_s2_ising_from_hist,
)

# ==============================================================================
# PART 1 SUPPLEMENT: EXACT DEGENERACY & O(1/ln chi) EXPANSION ON 9-NODE 2-RING
# ==============================================================================

def part1_degeneracy_analysis():
    print("=" * 80)
    print("PART 1 SUPPLEMENT: EXACT MIN-CUT DEGENERACIES g_A (9-Node 2-Ring, N_bdy=12)")
    print("=" * 80)
    n_bulk, n_bdy, int_edges, bdy_attach = build_9node_2ring_graph()
    spins, dw_int = precompute_ising_configs(n_bulk, int_edges)
    hist_empty = domain_wall_histogram(spins, dw_int, bdy_attach, [])
    print(f"Empty set DW histogram (first 6): {hist_empty[:6].tolist()}")

    for k in range(1, 7):
        h_even = domain_wall_histogram(spins, dw_int, bdy_attach, list(range(k)))
        h_odd = domain_wall_histogram(spins, dw_int, bdy_attach, [(1 + i) % n_bdy for i in range(k)])
        c_e = exact_rt_cut_from_hist(h_even)
        c_o = exact_rt_cut_from_hist(h_odd)
        g_e = int(h_even[c_e])
        g_o = int(h_odd[c_o])
        g1_e = int(h_even[c_e + 1]) if c_e + 1 < len(h_even) else 0
        g1_o = int(h_odd[c_o + 1]) if c_o + 1 < len(h_odd) else 0
        print(f"  |A|={k}: even cut={c_e} (g_0={g_e}, g_1={g1_e}) | odd cut={c_o} (g_0={g_o}, g_1={g1_o})")

    # Check I_3(2-2-2-6) leading degeneracy term
    print("\nI_3(2-2-2-6) leading asymptotic: I_3^RT - ln(g_comb) / ln(chi)")
    for label, s in [("even (RT=-1)", 0), ("odd (RT=0)", 1)]:
        A = [(s + i) % n_bdy for i in range(2)]
        B = [(s + 2 + i) % n_bdy for i in range(2)]
        C = [(s + 4 + i) % n_bdy for i in range(2)]
        sets = [("A", A), ("B", B), ("C", C), ("AB", A+B), ("BC", B+C), ("AC", A+C), ("ABC", A+B+C)]
        cuts = {}
        degs = {}
        for nm, S in sets:
            h = domain_wall_histogram(spins, dw_int, bdy_attach, S)
            c = exact_rt_cut_from_hist(h)
            cuts[nm] = c
            degs[nm] = int(h[c])
        i3_rt = cuts["A"]+cuts["B"]+cuts["C"]-cuts["AB"]-cuts["BC"]-cuts["AC"]+cuts["ABC"]
        log_g = math.log(degs["A"]*degs["B"]*degs["C"]*degs["ABC"] / (degs["AB"]*degs["BC"]*degs["AC"]))
        print(f"  {label}: cuts={cuts}")
        print(f"          degs={degs}")
        print(f"          I3_RT={i3_rt}, coeff of 1/ln(chi) = {-log_g:+.4f} (so S2_I3 ~ {i3_rt} + {-log_g:+.4f}/ln(chi))")

# ==============================================================================
# PART 2: EXACT HAAR RTN VERIFICATION AT CHI = 2, 3, 4 (N_bdy = 10)
# ==============================================================================

def build_8node_2ring_nbdy10():
    """
    8-bulk-node 2-ring hyperbolic graph (inner 3-ring L0 + outer 5-ring L1, N_bdy=10).
    Hyperbolic branching ratio |L1|/|L0| = 5/3 = 1.67 (vs 6/3 = 2.00 for 9-node).
    Bulk nodes: 0,1,2 (L0); 3,4,5,6,7 (L1).
    Internal edges:
      L0 3-cycle: (0,1), (1,2), (2,0)
      L1 5-cycle: (3,4), (4,5), (5,6), (6,7), (7,3)
      Radial: 0->3,4; 1->5,6; 2->7 (5 radial edges, or add 2->3 to give deg 2 radial each?
      Let's use 5 radial edges: 0-3, 0-4, 1-5, 1-6, 2-7 -> each outer node connects to exactly 1 inner node!
      That matches the exact 1-radial-per-outer-node geometry of the 9-node (3+6) graph!
    Boundary legs: 0..9, 2 per outer node (3..7).
    """
    n_bulk = 8
    n_bdy = 10
    int_edges = [
        (0, 1), (1, 2), (2, 0),
        (3, 4), (4, 5), (5, 6), (6, 7), (7, 3),
        (0, 3), (0, 4), (1, 5), (1, 6), (2, 7),
    ]
    bdy_attach = [3, 3, 4, 4, 5, 5, 6, 6, 7, 7]
    return n_bulk, n_bdy, int_edges, bdy_attach

def sample_haar_rtn_state_8node(rng, chi):
    """
    Contract a fresh Haar-random realization of the 8-node 2-ring hyperbolic RTN (N_bdy=10)
    directly into a normalized state vector of shape (chi,)*10 in complex64.

    Vertex legs:
      Inner L0:
        T0: (e01, e02, r03, r04)          -> chi^4
        T1: (e01, e12, r15, r16)          -> chi^4
        T2: (e02, e12, r27)               -> chi^3
      Outer L1:
        T3: (r03, e73, e34, b0, b1)       -> chi^5
        T4: (r04, e34, e45, b2, b3)       -> chi^5
        T5: (r15, e45, e56, b4, b5)       -> chi^5
        T6: (r16, e56, e67, b6, b7)       -> chi^5
        T7: (r27, e67, e73, b8, b9)       -> chi^5
    """
    def rand_tensor(shape):
        x = rng.standard_normal(shape, dtype=np.float32) + 1j * rng.standard_normal(shape, dtype=np.float32)
        return (x / np.linalg.norm(x)).astype(np.complex64)

    T0 = rand_tensor((chi, chi, chi, chi))
    T1 = rand_tensor((chi, chi, chi, chi))
    T2 = rand_tensor((chi, chi, chi))

    # Contract inner 3-ring: T0(e01,e02,r03,r04) * T1(e01,e12,r15,r16) -> (e02,r03,r04,e12,r15,r16)
    C = np.tensordot(T0, T1, axes=([0], [0]))
    # Contract with T2(e02,e12,r27) -> (r03,r04,r15,r16,r27)
    C = np.tensordot(C, T2, axes=([0, 3], [0, 1]))  # shape (chi,)*5

    T3 = rand_tensor((chi, chi, chi, chi, chi))  # (r03, e73, e34, b0, b1)
    T4 = rand_tensor((chi, chi, chi, chi, chi))  # (r04, e34, e45, b2, b3)
    T5 = rand_tensor((chi, chi, chi, chi, chi))  # (r15, e45, e56, b4, b5)
    T6 = rand_tensor((chi, chi, chi, chi, chi))  # (r16, e56, e67, b6, b7)
    T7 = rand_tensor((chi, chi, chi, chi, chi))  # (r27, e67, e73, b8, b9)

    # Contract T3 on r03 (axis 0 of C, axis 0 of T3):
    # -> (r04, r15, r16, r27, e73, e34, b0, b1)
    C = np.tensordot(C, T3, axes=([0], [0]))
    # Contract T4 on r04 (axis 0) and e34 (axis 5):
    # -> (r15, r16, r27, e73, b0, b1, e45, b2, b3)
    C = np.tensordot(C, T4, axes=([0, 5], [0, 1]))
    # Contract T5 on r15 (axis 0) and e45 (axis 6):
    # -> (r16, r27, e73, b0, b1, b2, b3, e56, b4, b5)
    C = np.tensordot(C, T5, axes=([0, 6], [0, 1]))
    # Contract T6 on r16 (axis 0) and e56 (axis 7):
    # -> (r27, e73, b0, b1, b2, b3, b4, b5, e67, b6, b7)
    C = np.tensordot(C, T6, axes=([0, 7], [0, 1]))
    # Contract T7 on r27 (axis 0), e67 (axis 8), e73 (axis 1):
    # -> (b0, b1, b2, b3, b4, b5, b6, b7, b8, b9)
    psi = np.tensordot(C, T7, axes=([0, 8, 1], [0, 1, 2]))

    norm = np.linalg.norm(psi)
    psi = (psi / norm).astype(np.complex64)
    return psi

def entropies_from_state(psi, subset_A, chi):
    """Exact von Neumann S_1 and Renyi-2 S_2 in units of log_2(chi)."""
    n_bdy = psi.ndim
    A = list(subset_A)
    if len(A) > n_bdy // 2:
        A_set = set(A)
        A = [i for i in range(n_bdy) if i not in A_set]
    if len(A) == 0:
        return 0.0, 0.0
    A_set = set(A)
    B = [i for i in range(n_bdy) if i not in A_set]
    perm = A + B
    dA = chi ** len(A)
    dB = chi ** len(B)
    M = np.transpose(psi, perm).reshape(dA, dB)
    # Gram matrix in complex64 (fast!), eigvalsh
    rho = M @ M.conj().T
    # Force exact Hermitian symmetry
    rho = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(rho.astype(np.complex128))
    evals = np.maximum(evals, 0.0)
    s = evals.sum()
    if s > 0:
        evals /= s
    nz = evals[evals > 1e-15]
    log_chi = math.log(chi)
    S1 = -float(np.sum(nz * np.log(nz))) / log_chi
    purity = float(np.sum(evals * evals))
    S2 = -math.log(max(purity, 1e-30)) / log_chi
    return S1, S2

def run_part2():
    print("\n" + "=" * 80)
    print("PART 2: EXACT HAAR RTN (N_bdy=10, 8-Node 2-Ring L0=3/L1=5) AT chi = 2, 3, 4")
    print("=" * 80)
    n_bulk, n_bdy, int_edges, bdy_attach = build_8node_2ring_nbdy10()
    spins, dw_int = precompute_ising_configs(n_bulk, int_edges)
    hist_empty = domain_wall_histogram(spins, dw_int, bdy_attach, [])

    # Define canonical subsets averaged over representative shifts (even & odd)
    # Shifts: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 (all 10 cyclic shifts)
    shifts = list(range(n_bdy))
    # For chi=4 speed: compute S1, S2 for ALL 10 shifts for |A|=1..4 (tiny Gram <=256),
    # and ALL 10 shifts for |A|=5 (Gram 1024, ~0.1s each -> ~1s per realization)
    # Actually let's check timing on chi=4 first!
    configs = [
        (2, 20),
        (3, 20),
        (4, 15),
    ]

    # Exact RT values & Ising S2 values
    rt_cuts = {}
    for k in range(1, 6):
        cuts = [exact_rt_cut_from_hist(domain_wall_histogram(spins, dw_int, bdy_attach, [(s+i)%n_bdy for i in range(k)])) for s in shifts]
        rt_cuts[k] = float(np.mean(cuts))
        print(f"  |A|={k}: exact RT cuts = {cuts}, mean = {rt_cuts[k]:.4f}")

    # Exact RT for I_3(2-2-2-4) and I_3(2-3-2-3)
    def get_I3_sets(part, s):
        a, b, c, _ = part
        A = [(s + i) % n_bdy for i in range(a)]
        B = [(s + a + i) % n_bdy for i in range(b)]
        C = [(s + a + b + i) % n_bdy for i in range(c)]
        return A, B, C, A+B, B+C, A+C, A+B+C

    for part in [(2,2,2,4), (2,3,2,3)]:
        rts = []
        for s in shifts:
            S7 = get_I3_sets(part, s)
            c7 = [exact_rt_cut_from_hist(domain_wall_histogram(spins, dw_int, bdy_attach, S)) for S in S7]
            rts.append(c7[0]+c7[1]+c7[2]-c7[3]-c7[4]-c7[5]+c7[6])
        print(f"  Exact RT I_3{part}: shifts={rts}, mean={np.mean(rts):.4f}")

    # Quick Ising check across chi=2..32 for I_3(2,2,2,4) and I_3(2,3,2,3)
    print("\n--- Exact Ising S_2^Ising/log2(chi) on 8-Node 2-Ring (N_bdy=10) ---")
    print("chi | |A|=1  | |A|=2  | |A|=3  | |A|=4  | |A|=5 (def%) | I3(2224) | I3(2323)")
    print("-" * 80)
    for chi in [2, 3, 4, 5, 6, 8, 16, 32]:
        s_k = []
        for k in range(1, 6):
            vals = [exact_s2_ising_from_hist(domain_wall_histogram(spins, dw_int, bdy_attach, [(s+i)%n_bdy for i in range(k)]), hist_empty, chi) for s in shifts]
            s_k.append(np.mean(vals))
        def5 = 100.0 * (1.0 - s_k[4] / rt_cuts[5])
        i3_vals = {}
        for part in [(2,2,2,4), (2,3,2,3)]:
            vs = []
            for s in shifts:
                S7 = get_I3_sets(part, s)
                s7 = [exact_s2_ising_from_hist(domain_wall_histogram(spins, dw_int, bdy_attach, S), hist_empty, chi) for S in S7]
                vs.append(s7[0]+s7[1]+s7[2]-s7[3]-s7[4]-s7[5]+s7[6])
            i3_vals[part] = np.mean(vs)
        print(f"{chi:3d} | {s_k[0]:6.4f} | {s_k[1]:6.4f} | {s_k[2]:6.4f} | {s_k[3]:6.4f} | {s_k[4]:5.3f}({def5:4.1f}%) | {i3_vals[(2,2,2,4)]:8.5f} | {i3_vals[(2,3,2,3)]:8.5f}")

    # Run Exact Haar RTN realizations
    rng = np.random.default_rng(20261221)
    print("\n--- Running Exact Haar RTN Realizations ---")
    # Pick 5 shifts [0,1,2,3,4] for chi=4 (or all 10 for chi=2,3) — wait let's do 5 representative shifts [0,1,2,3,4]
    # Actually at N_bdy=10 with no exact symmetry of 2-ring (3+5), let's use 5 shifts [0,2,4,6,8] or all 10!
    # Wait: let's measure 1 realization of chi=4 with all 10 shifts first.
    t0 = time.time()
    for chi, M in configs:
        tc = time.time()
        S1_arr = {k: [] for k in range(1, 6)}
        S2_arr = {k: [] for k in range(1, 6)}
        I3_2224_S1, I3_2224_S2 = [], []
        I3_2323_S1, I3_2323_S2 = [], []
        # For annealed purity comparison: mean(Tr(rho_A^2)) across M realizations
        pur_arr = {k: [] for k in range(1, 6)}

        # To keep chi=4 fast and exact, compute all 10 shifts for |A|=1..5 via cache per realization
        for m in range(M):
            psi = sample_haar_rtn_state_8node(rng, chi)
            cache = {}
            def get_s(S):
                # Canonical key using complement if |S| > n_bdy/2
                t = tuple(sorted(S))
                if len(t) > n_bdy // 2:
                    tset = set(t)
                    t = tuple(i for i in range(n_bdy) if i not in tset)
                if t not in cache:
                    cache[t] = entropies_from_state(psi, t, chi)
                return cache[t]

            for k in range(1, 6):
                vals1, vals2, purs = [], [], []
                for s in shifts:
                    A = [(s+i)%n_bdy for i in range(k)]
                    s1, s2 = get_s(A)
                    vals1.append(s1)
                    vals2.append(s2)
                    purs.append(chi ** (-s2))
                S1_arr[k].append(np.mean(vals1))
                S2_arr[k].append(np.mean(vals2))
                pur_arr[k].append(np.mean(purs))

            # I_3(2,2,2,4) and I_3(2,3,2,3) across all 10 shifts
            for part, out1, out2 in [
                ((2,2,2,4), I3_2224_S1, I3_2224_S2),
                ((2,3,2,3), I3_2323_S1, I3_2323_S2),
            ]:
                v1, v2 = [], []
                for s in shifts:
                    S7 = get_I3_sets(part, s)
                    e7 = [get_s(S) for S in S7]
                    v1.append(e7[0][0]+e7[1][0]+e7[2][0]-e7[3][0]-e7[4][0]-e7[5][0]+e7[6][0])
                    v2.append(e7[0][1]+e7[1][1]+e7[2][1]-e7[3][1]-e7[4][1]-e7[5][1]+e7[6][1])
                out1.append(np.mean(v1))
                out2.append(np.mean(v2))

        dt = time.time() - tc
        print(f"\n[chi={chi}, M={M}, elapsed={dt:.2f}s ({dt/M:.2f}s/real)]")
        print("  |A| | RT     | Ising S2 | Haar Anneal S2 | Haar Quench S2 +/- SE | Haar S1 +/- SE      | Quench-Ising | S1-S2")
        print("  " + "-" * 108)
        for k in range(1, 6):
            ising_s2 = float(np.mean([
                exact_s2_ising_from_hist(domain_wall_histogram(spins, dw_int, bdy_attach, [(s+i)%n_bdy for i in range(k)]), hist_empty, chi)
                for s in shifts
            ]))
            haar_ann_s2 = -math.log(float(np.mean(pur_arr[k]))) / math.log(chi)
            h_s2_m = float(np.mean(S2_arr[k]))
            h_s2_se = float(np.std(S2_arr[k], ddof=1) / math.sqrt(M))
            h_s1_m = float(np.mean(S1_arr[k]))
            h_s1_se = float(np.std(S1_arr[k], ddof=1) / math.sqrt(M))
            print(
                f"   {k}  | {rt_cuts[k]:6.3f} | {ising_s2:8.5f} | {haar_ann_s2:14.5f} | "
                f"{h_s2_m:8.5f} +/- {h_s2_se:7.5f} | {h_s1_m:8.5f} +/- {h_s1_se:7.5f} | "
                f"{h_s2_m - ising_s2:+12.5f} | {h_s1_m - h_s2_m:+7.5f}"
            )
        for part, out1, out2 in [
            ((2,2,2,4), I3_2224_S1, I3_2224_S2),
            ((2,3,2,3), I3_2323_S1, I3_2323_S2),
        ]:
            ising_i3 = float(np.mean([
                sum(sg * exact_s2_ising_from_hist(domain_wall_histogram(spins, dw_int, bdy_attach, S), hist_empty, chi)
                    for sg, S in zip([1,1,1,-1,-1,-1,1], get_I3_sets(part, s)))
                for s in shifts
            ]))
            m1, se1 = float(np.mean(out1)), float(np.std(out1, ddof=1) / math.sqrt(M))
            m2, se2 = float(np.mean(out2)), float(np.std(out2, ddof=1) / math.sqrt(M))
            print(f"  I_3{part}: Ising S2 = {ising_i3:+.5f} | Haar S2 = {m2:+.5f} +/- {se2:.5f} (diff={m2-ising_i3:+.5f}) | Haar S1 = {m1:+.5f} +/- {se1:.5f}")

    print(f"\nTotal Part 2 elapsed: {time.time() - t0:.2f}s")

if __name__ == "__main__":
    part1_degeneracy_analysis()
    run_part2()
