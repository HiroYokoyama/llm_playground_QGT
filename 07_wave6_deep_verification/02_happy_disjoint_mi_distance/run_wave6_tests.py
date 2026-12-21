import numpy as np
from itertools import combinations, permutations, product
import time

# ==============================================================================
# 1. Exact [[5,1,3]] 6-qubit perfect tensor & 1+5 HaPPY pentagon ring
# ==============================================================================
def build_513_tensor():
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    def kron_list(mats):
        res = mats[0]
        for m in mats[1:]:
            res = np.kron(res, m)
        return res

    gens = [
        [X, Z, Z, X, I],
        [I, X, Z, Z, X],
        [X, I, X, Z, Z],
        [Z, X, I, X, Z],
    ]
    I32 = np.eye(32, dtype=np.complex128)
    P = I32.copy()
    for g in gens:
        P = P @ (I32 + kron_list(g)) / 2.0

    ZL = kron_list([Z, Z, Z, Z, Z])
    XL = kron_list([X, X, X, X, X])

    v0 = P[:, 0].copy()
    v0 /= np.linalg.norm(v0)
    v1 = XL @ v0
    v1 /= np.linalg.norm(v1)
    assert np.allclose(ZL @ v0, v0) and np.allclose(ZL @ v1, -v1)

    T = np.zeros((32, 2), dtype=np.complex128)
    T[:, 0] = v0
    T[:, 1] = v1
    return T.reshape(2, 2, 2, 2, 2, 2)

def build_happy_ring(T, perm=(1, 2, 4, 3)):
    rad = ['a', 'b', 'c', 'd', 'e']
    rng = ['p', 'q', 'r', 's', 't']
    bdy = ['u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'C', 'D']
    blk = ['F', 'G', 'H', 'I', 'J', 'K']
    out_str = "".join(bdy) + "".join(blk)
    parts = [f"{''.join(rad)}{blk[0]}"]
    for i in range(5):
        slot = [''] * 5
        slot[0] = rad[i]
        slot[perm[0]] = rng[i]
        slot[perm[1]] = bdy[2*i]
        slot[perm[2]] = bdy[2*i + 1]
        slot[perm[3]] = rng[(i - 1) % 5]
        parts.append("".join(slot) + blk[i+1])
    eq = ",".join(parts) + "->" + out_str
    raw = np.einsum(eq, T, T, T, T, T, T, optimize=True)
    V = raw.reshape(1024, 64)
    scale = np.sqrt((V.conj().T @ V)[0, 0].real)
    V = V / scale
    iso_err = np.max(np.abs(V.conj().T @ V - np.eye(64)))
    return V, iso_err

# ==============================================================================
# Helpers: Entropy & Exact Brute-Force RT Minimal Cut
# ==============================================================================
def entropy_bits(psi_10, sub_qubits):
    k = len(sub_qubits)
    if k == 0 or k == 10:
        return 0.0
    sub = list(sub_qubits)
    rest = [i for i in range(10) if i not in sub]
    mat = np.transpose(psi_10.reshape([2]*10), sub + rest).reshape(2**k, 2**(10 - k))
    s = np.linalg.svd(mat, compute_uv=False)
    p = s**2
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))

INTERNAL_EDGES = []
for _i in range(5):
    INTERNAL_EDGES.append((0, _i + 1))
    INTERNAL_EDGES.append((_i + 1, (_i + 1) % 5 + 1))
BDY_EDGES = []
for _i in range(5):
    BDY_EDGES.append((_i + 1, 2 * _i))
    BDY_EDGES.append((_i + 1, 2 * _i + 1))

def rt_min_cut(A_set):
    A = set(A_set)
    best_cut = 100
    best_Ws = []
    for mask in range(64):
        W = {v for v in range(6) if (mask >> v) & 1}
        cut = 0
        for u, v in INTERNAL_EDGES:
            if (u in W) != (v in W):
                cut += 1
        for u, b in BDY_EDGES:
            if (u in W) != (b in A):
                cut += 1
        if cut < best_cut:
            best_cut = cut
            best_Ws = [W]
        elif cut == best_cut:
            best_Ws.append(W)
    return best_cut, best_Ws

def is_connected_in_bulk(W):
    """Check if the induced subgraph on bulk subset W is connected."""
    if len(W) <= 1:
        return True
    adj = {u: [] for u in W}
    for u, v in INTERNAL_EDGES:
        if u in W and v in W:
            adj[u].append(v)
            adj[v].append(u)
    start = next(iter(W))
    seen = {start}
    stack = [start]
    while stack:
        x = stack.pop()
        for y in adj[x]:
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return len(seen) == len(W)

def classify_wedge(W_list, A1, A2):
    """Classify minimal cut wedge as Disconnected, Connected, or Degenerate."""
    types = set()
    for W in W_list:
        if not W:
            types.add("empty")
            continue
        # Connected components of W
        rem = set(W)
        comps = []
        while rem:
            s = next(iter(rem))
            comp = {s}
            stack = [s]
            rem.remove(s)
            while stack:
                x = stack.pop()
                for u, v in INTERNAL_EDGES:
                    if u == x and v in rem:
                        rem.remove(v); comp.add(v); stack.append(v)
                    elif v == x and u in rem:
                        rem.remove(u); comp.add(u); stack.append(u)
            comps.append(comp)
        # Check if any component touches boundary qubits of both A1 and A2
        bridges = False
        for c in comps:
            b_touch = {b for u, b in BDY_EDGES if u in c}
            if (b_touch & set(A1)) and (b_touch & set(A2)):
                bridges = True
                break
        types.add("connected" if bridges else "disconnected")
    if types == {"disconnected"}:
        return "Disc"
    elif types == {"connected"}:
        return "Conn"
    elif "connected" in types and "disconnected" in types:
        return "Degen(C/D)"
    else:
        return list(types)[0]

# ==============================================================================
# Fast Vectorized Knill-Laflamme Pauli Distance Checker
# ==============================================================================
def check_knill_laflamme(V_sub, max_weight=5, label="code"):
    """
    V_sub: (1024, K) isometry for a K-dimensional codespace on n=10 qubits.
    Checks V_sub^dag E V_sub == c_E * I_K for all non-identity Paulis of weight 1..max_weight.
    Uses fast bitwise indexing: for any Pauli E on 10 qubits with X-bitmask x_mask and Z-bitmask z_mask,
    E |i> = (i)^y_cnt * (-1)^{popcount(i & z_mask)} |i ^ x_mask>.
    Note: global phase i^{y_cnt} doesn't affect whether M_E is proportional to I_K!
    So we drop global phase and just check the real/complex Hermitian/anti-Hermitian matrix:
      E' |i> = (-1)^{popcount(i & z_mask)} |i ^ x_mask>.
    Wait: E' is literally X^{x_mask} Z^{z_mask}, which differs from tensor product of I,X,Y,Z by i^{popcount(x_mask & z_mask)}.
    """
    n = 10
    K = V_sub.shape[1]
    idx = np.arange(1024, dtype=np.int32)
    # Precompute popcount table for 0..1023
    popcount = np.array([bin(i).count("1") for i in range(1024)], dtype=np.int8)
    
    # Precompute parity matrix for z-masks? 1024x1024 is small, or compute per Pauli in O(1024*K).
    # For each qubit q in 0..9, bit position in big-endian (kron order q=0 is MSB=bit 9)
    bits = [1 << (n - 1 - q) for q in range(n)]
    
    V_conj_T = V_sub.conj().T # (K, 1024)
    I_K = np.eye(K, dtype=np.complex128)
    
    results = {}
    first_viol_weight = None
    first_viol_example = None

    for w in range(1, max_weight + 1):
        t_w = time.time()
        n_total = 0
        n_viol = 0
        max_dev = 0.0
        example_viol = None
        for qs in combinations(range(n), w):
            # Each qubit in qs has Pauli in {1(X), 2(Y), 3(Z)}
            for p_tuple in product((1, 2, 3), repeat=w):
                n_total += 1
                x_mask = 0
                z_mask = 0
                for q, p in zip(qs, p_tuple):
                    if p == 1 or p == 2:
                        x_mask |= bits[q]
                    if p == 2 or p == 3:
                        z_mask |= bits[q]
                # Apply E' to V_sub: row i gets phase (-1)^popcount(i & z_mask), permuted to i ^ x_mask
                signs = 1.0 - 2.0 * (popcount[idx & z_mask] & 1)
                # E' V_sub = (signs[:, None] * V_sub)[idx ^ x_mask, :]
                # Wait: (E'|i>) = signs[i] |i ^ x_mask>, so (E' V)[j, :] = signs[j ^ x_mask] * V[j ^ x_mask, :]
                EV = (signs[:, None] * V_sub)[idx ^ x_mask, :]
                M = V_conj_T @ EV # (K, K)
                c = np.trace(M) / K
                dev = np.max(np.abs(M - c * I_K))
                if dev > max_dev:
                    max_dev = dev
                if dev > 1e-10:
                    n_viol += 1
                    if example_viol is None:
                        p_str = ['I'] * n
                        for q, p in zip(qs, p_tuple):
                            p_str[q] = " XYZ"[p]
                        example_viol = ("".join(p_str), float(dev), complex(c))
        dt = time.time() - t_w
        results[w] = (n_total, n_viol, float(max_dev), example_viol, dt)
        print(f"  [{label}] w={w}: {n_viol}/{n_total} KL violations (max_dev={max_dev:.3e}, {dt:.2f}s)")
        if n_viol > 0 and first_viol_weight is None:
            first_viol_weight = w
            first_viol_example = example_viol
            # Keep running if label == "full" only up to w=3, or break? Let's print all w up to max_weight!
    return first_viol_weight, first_viol_example, results

# ==============================================================================
# Main Execution
# ==============================================================================
if __name__ == "__main__":
    print("=== STEP 1: Rebuild exact 1+5 HaPPY pentagon ring isometry ===")
    T = build_513_tensor()
    V, iso_err = build_happy_ring(T, perm=(1, 2, 4, 3))
    print(f"perm=(1,2,4,3): ||V^dag V - I_64||_max = {iso_err:.3e}")
    assert iso_err < 1e-14

    psi0 = V[:, 0]
    # Confirm 100/100 contiguous RT
    rt_ok = 0
    for s in range(10):
        for L in range(1, 11):
            A = [(s + j) % 10 for j in range(L)]
            if abs(entropy_bits(psi0, A) - rt_min_cut(A)[0]) < 1e-10:
                rt_ok += 1
    print(f"Contiguous RT verification: {rt_ok}/100 exact matches")

    print("\n=== STEP 2 (TEST 1): Disjoint Two-Interval Mutual Information ===")
    # Evaluate for (2,2), (3,3), (3,4), (4,4) across ALL distinct separations Delta
    # On a 10-qubit ring, for A1 of size L1 starting at s1 (even=0 or odd=1 by D5 symmetry)
    # and A2 of size L2 separated by Delta_1 (gap going forward from A1 to A2) >= 1
    # and Delta_2 = 10 - L1 - L2 - Delta_1 >= 1.
    # For unordered pairs, distinct separations have 1 <= Delta_1 <= Delta_2 (unless we show both gaps).
    target_pairs = [(2, 2), (3, 3), (3, 4), (4, 4)]
    print(f"{'(L1,L2)':<8} {'s1':<3} {'A1':<12} {'A2':<12} {'(d1,d2)':<8} {'S1':>4} {'S2':>4} {'S12_ex':>7} {'S12_RT':>6} {'I_ex':>7} {'I_RT':>5} {'Wedge':<10}")
    total_checked_target = 0
    exact_match_target = 0
    for L1, L2 in target_pairs:
        max_d1 = (10 - L1 - L2) // 2
        for d1 in range(1, max_d1 + 1):
            d2 = 10 - L1 - L2 - d1
            for s1 in (0, 1):
                A1 = [(s1 + j) % 10 for j in range(L1)]
                A2 = [(s1 + L1 + d1 + j) % 10 for j in range(L2)]
                A12 = A1 + A2
                S1 = entropy_bits(psi0, A1)
                S2 = entropy_bits(psi0, A2)
                S12_ex = entropy_bits(psi0, A12)
                S1_rt, _ = rt_min_cut(A1)
                S2_rt, _ = rt_min_cut(A2)
                S12_rt, Ws12 = rt_min_cut(A12)
                I_ex = S1 + S2 - S12_ex
                I_rt = S1_rt + S2_rt - S12_rt
                wtype = classify_wedge(Ws12, A1, A2)
                total_checked_target += 1
                if abs(S12_ex - S12_rt) < 1e-10 and abs(I_ex - I_rt) < 1e-10:
                    exact_match_target += 1
                print(f"{str((L1,L2)):<8} {s1:<3} {str(A1):<12} {str(A2):<12} {str((d1,d2)):<8} {S1:4.1f} {S2:4.1f} {S12_ex:7.3f} {S12_rt:6d} {I_ex:7.3f} {I_rt:5d} {wtype:<10}")
    print(f"Target pairs exact RT match (S12 and I12): {exact_match_target}/{total_checked_target}")

    # Exhaustive check across ALL disjoint pairs of contiguous intervals on the 10-qubit ring!
    print("\n--- Exhaustive check of ALL disjoint two-interval pairs (s1 in 0..9, all L1,L2>=1, d1>=1,d2>=1) ---")
    ex_total = 0
    ex_match = 0
    ex_mismatches = []
    for s1 in range(10):
        for L1 in range(1, 9):
            for L2 in range(1, 9 - L1):
                for d1 in range(1, 10 - L1 - L2):
                    A1 = [(s1 + j) % 10 for j in range(L1)]
                    A2 = [(s1 + L1 + d1 + j) % 10 for j in range(L2)]
                    S1 = entropy_bits(psi0, A1)
                    S2 = entropy_bits(psi0, A2)
                    S12_ex = entropy_bits(psi0, A1 + A2)
                    S12_rt, _ = rt_min_cut(A1 + A2)
                    ex_total += 1
                    if abs(S12_ex - S12_rt) < 1e-10:
                        ex_match += 1
                    else:
                        d2 = 10 - L1 - L2 - d1
                        ex_mismatches.append(((L1, L2), s1, (d1, d2), A1, A2, round(S12_ex, 4), S12_rt, round(S1+S2-S12_ex, 4), round(S1+S2-S12_rt, 4)))
    print(f"ALL disjoint two-interval pairs: {ex_match}/{ex_total} exact RT matches ({len(ex_mismatches)} mismatches)")
    if ex_mismatches:
        print("Sample mismatches (up to 15):")
        for m in ex_mismatches[:15]:
            print("  ", m)

    print("\n=== STEP 3 (TEST 2): Exact Pauli Code Distance via Knill-Laflamme ===")
    # (a) Full [[10, 6, d_full]] code (64-dim codespace)
    print("\n(a) Full [[10, 6, d_full]] ring code (Singleton bound: d_full <= 3):")
    d_full, ex_full, res_full = check_knill_laflamme(V, max_weight=3, label="full")
    print(f"==> Exact d_full = {d_full}, sample weight-{d_full} violation: {ex_full}")

    # (b) Central-bulk [[10, 1, d_0]] subcode (fixing c0..c4 = |00000>, so bulk indices 0 and 32!)
    # Check index convention: out_str = "".join(bdy) + "".join(blk), blk = [b0, c0, c1, c2, c3, c4]
    # So b0 is MSB of the 6-bit bulk index: |b0=0, c=00000> is index 0, |b0=1, c=00000> is index 32!
    V_0 = V[:, [0, 32]]
    assert np.max(np.abs(V_0.conj().T @ V_0 - np.eye(2))) < 1e-14
    print("\n(b) Central-bulk [[10, 1, d_0]] subcode (c0..c4=|00000>, Singleton bound: d_0 <= 5):")
    d_0, ex_0, res_0 = check_knill_laflamme(V_0, max_weight=5, label="central-b0")
    print(f"==> Exact d_0 = {d_0}, sample weight-{d_0} violation: {ex_0}")

    # Also double-check bulk index 0 vs 1 just in case (that would be an outer qubit c4, not b0!)
    V_outer = V[:, [0, 1]]
    print("\n(c) Sanity check — single outer-bulk [[10, 1, d_outer]] subcode (c4, all others |0>):")
    d_outer, ex_outer, _ = check_knill_laflamme(V_outer, max_weight=5, label="outer-c4")
    print(f"==> Exact d_outer = {d_outer}, sample weight-{d_outer} violation: {ex_outer}")
