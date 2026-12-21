import numpy as np
from itertools import combinations, product
import time

# 1. Build the exact [[5,1,3]] 6-qubit perfect tensor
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
        G = kron_list(g)
        P = P @ (I32 + G) / 2.0

    # Logical Z = ZZZZZ
    ZL = kron_list([Z, Z, Z, Z, Z])
    XL = kron_list([X, X, X, X, X])

    # Project onto |0_L> (ZL = +1)
    v0 = P[:, 0].copy()
    v0 = v0 / np.linalg.norm(v0)
    # Check ZL v0 = +v0
    assert np.allclose(ZL @ v0, v0), "v0 is not +1 eigenstate of ZL"
    assert np.allclose(P @ v0, v0), "v0 is not in codespace"
    v1 = XL @ v0
    v1 = v1 / np.linalg.norm(v1)
    assert np.allclose(ZL @ v1, -v1), "v1 is not -1 eigenstate of ZL"
    assert np.allclose(v0.conj() @ v1, 0.0), "v0 and v1 not orthogonal"

    # Tensor T with shape (2, 2, 2, 2, 2, 2): indices (p0, p1, p2, p3, p4, bulk)
    T = np.zeros((32, 2), dtype=np.complex128)
    T[:, 0] = v0
    T[:, 1] = v1
    T = T.reshape(2, 2, 2, 2, 2, 2)

    # Verify perfect tensor property: all 3 vs 3 bipartitions have singular values proportional to ones
    # For a normalized 6-qubit state T / sqrt(2), all singular values are 1/sqrt(8)
    T_state = T / np.sqrt(2.0)
    max_err = 0.0
    for comb in combinations(range(6), 3):
        rest = [i for i in range(6) if i not in comb]
        mat = np.transpose(T_state, comb + tuple(rest)).reshape(8, 8)
        s = np.linalg.svd(mat, compute_uv=False)
        err = np.max(np.abs(s - 1.0/np.sqrt(8.0)))
        max_err = max(max_err, err)
    print(f"[[5,1,3]] 6-qubit tensor perfectness check (max SV error across all 20 3x3 splits): {max_err:.3e}")
    assert max_err < 1e-14
    return T

# 2. Contract the 1+5 closed hyperbolic HaPPY pentagon ring
def build_happy_ring(T, boundary_order="32"):
    """
    Central tensor p_c: (e0, e1, e2, e3, e4, b0)
    Outer tensor p_i (i=0..4): (e_i, r_i_next, b_leg_a, b_leg_b, r_i_prev, c_i)
    where r_i connects p_i (next) to p_{(i+1)%5} (prev).
    Going counter-clockwise/clockwise around the outside from p_{i-1} to p_{i+1}:
      boundary_order == "32": leg 3 (closer to p_{i-1}) then leg 2 (closer to p_{i+1})
      boundary_order == "23": leg 2 then leg 3
    """
    # Use einsum with clear index labels
    # Central tensor: e0 e1 e2 e3 e4 b0 -> abcde f
    # Radial edges: a=e0, b=e1, c=e2, d=e3, e=e4
    # Ring edges: r0=g (p0-p1), r1=h (p1-p2), r2=i (p2-p3), r3=j (p3-p4), r4=k (p4-p0)
    # Boundary qubits (10): 0..9 -> A B C D E F G H I J
    # Bulk qubits (6): b0=f, c0=K, c1=L, c2=M, c3=N, c4=O
    if boundary_order == "32":
        eq = "abcdef,agBAkK,bhDClL,ciFEmM,djHGnN,ekJIjO"
        # wait, let's be careful with letter reuse! j was used twice.
    
    # Let's use explicit unique chars:
    # radial: a, b, c, d, e
    # ring:   p, q, r, s, t   (p: 0-1, q: 1-2, r: 2-3, s: 3-4, t: 4-0)
    # bdy:    0,1 -> u,v; 2,3 -> w,x; 4,5 -> y,z; 6,7 -> A,B; 8,9 -> C,D
    # bulk:   b0 -> F; c0..c4 -> G,H,I,J,K
    if boundary_order == "32":
        # p_i has (radial_i, ring_to_next, leg2, leg3, ring_to_prev, c_i)
        # leg3 is closer to prev -> gets lower index? Or leg2 closer to next -> gets higher index
        # Wait: on a pentagon with legs ordered 0(center), 1(next), 2(bdy), 3(bdy), 4(prev) cyclically,
        # going around the outer boundary from prev(4) -> leg3 -> leg2 -> next(1).
        # So boundary order around the ring is 3 then 2!
        eq = "abcdeF,apvutG,bqxwvH,cryzxI,dsBACJ,etDCLK"
    else:
        eq = "abcdeF,apuvtG,bqwxvH,cryxzI,dsABCJ,etCDLK"
    # Oops, L wasn't defined, should be s!
    # Fix eq:
    if boundary_order == "32":
        eq = "abcdeF,apvutG,bqxwvH,cryzxI,dsBACJ,etDCsK->uvwxzyABCDF" # wait
    # Let's do it cleanly with explicit string variables:
    rad = ['a', 'b', 'c', 'd', 'e']
    rng = ['p', 'q', 'r', 's', 't'] # rng[i] connects p_i (next) to p_{i+1} (prev)
    bdy = ['u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'C', 'D']
    blk = ['F', 'G', 'H', 'I', 'J', 'K'] # F=b0, G..K=c0..c4

    parts = [f"{''.join(rad)}{blk[0]}"]
    for i in range(5):
        r_in = rad[i]
        r_next = rng[i]
        r_prev = rng[(i - 1) % 5]
        b_lo = bdy[2*i]
        b_hi = bdy[2*i + 1]
        if boundary_order == "32":
            # leg 2 = b_hi, leg 3 = b_lo
            parts.append(f"{r_in}{r_next}{b_hi}{b_lo}{r_prev}{blk[i+1]}")
        else:
            # leg 2 = b_lo, leg 3 = b_hi
            parts.append(f"{r_in}{r_next}{b_lo}{b_hi}{r_prev}{blk[i+1]}")
    out_str = "".join(bdy) + "".join(blk)
    eq = ",".join(parts) + "->" + out_str
    
    # Contract sequentially via numpy tensordot or einsum(optimize=True)
    raw = np.einsum(eq, T, T, T, T, T, T, optimize=True)
    V = raw.reshape(2**10, 2**6)
    # Normalize columns (should all have equal norm since it's a scaled isometry)
    gram = V.conj().T @ V
    scale = np.sqrt(gram[0, 0].real)
    V = V / scale
    iso_err = np.max(np.abs(V.conj().T @ V - np.eye(64)))
    print(f"Ring boundary_order={boundary_order}: raw scale={scale:.6f}, ||V^dag V - I_64||_max = {iso_err:.3e}")
    return V

# Helper: von Neumann entropy in bits (base 2)
def entropy_bits(psi_10, sub_qubits):
    """
    psi_10: state vector on 10 qubits (length 1024), normalized.
    sub_qubits: list/tuple of qubit indices in 0..9.
    """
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

# Helper: RT minimal cut over all 2^6 = 64 bulk subsets W
# Bulk nodes: 0 = b0 (center), 1..5 = c0..c4 (outer)
# Edges:
#   - Internal radial: (0, i+1) for i=0..4
#   - Internal ring: (i+1, (i+1)%5 + 1) for i=0..4
#   - Boundary legs: outer node i+1 connects to boundary qubits 2*i and 2*i+1
def rt_min_cut(A_set):
    A = set(A_set)
    best_cut = 100
    best_Ws = []
    # Precompute edges
    internal_edges = []
    for i in range(5):
        internal_edges.append((0, i+1))
        internal_edges.append((i+1, (i+1)%5 + 1))
    bdy_edges = []
    for i in range(5):
        bdy_edges.append((i+1, 2*i))
        bdy_edges.append((i+1, 2*i+1))
    for mask in range(64):
        W = {v for v in range(6) if (mask >> v) & 1}
        cut = 0
        for u, v in internal_edges:
            if (u in W) != (v in W):
                cut += 1
        for u, b in bdy_edges:
            if (u in W) != (b in A):
                cut += 1
        if cut < best_cut:
            best_cut = cut
            best_Ws = [sorted(W)]
        elif cut == best_cut:
            best_Ws.append(sorted(W))
    return best_cut, best_Ws

def verify_contiguous_rt(psi0):
    matches = 0
    total = 0
    for start in range(10):
        for length in range(1, 10):
            A = [(start + j) % 10 for j in range(length)]
            S_exact = entropy_bits(psi0, A)
            S_rt, _ = rt_min_cut(A)
            if abs(S_exact - S_rt) < 1e-10:
                matches += 1
            total += 1
    # also add empty and full (10)
    for start in range(10):
        if abs(entropy_bits(psi0, list(range(10))) - rt_min_cut(list(range(10)))[0]) < 1e-10:
            matches += 1
        total += 1
    print(f"Contiguous RT check on |000000>: {matches}/{total} exact matches")

if __name__ == "__main__":
    t0 = time.time()
    T = build_513_tensor()
    V32 = build_happy_ring(T, "32")
    V23 = build_happy_ring(T, "23")
    psi32 = V32[:, 0]
    psi23 = V23[:, 0]
    print("--- Checking order 32 ---")
    verify_contiguous_rt(psi32)
    print("--- Checking order 23 ---")
    verify_contiguous_rt(psi23)
    print(f"Done in {time.time() - t0:.2f}s")
