import numpy as np

# Reuse exact [[5,1,3]] construction
I = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
pauli_map = {'I': I, 'X': X, 'Z': Z}

def kron_list(mats):
    res = mats[0]
    for m in mats[1:]:
        res = np.kron(res, m)
    return res

def entropy_from_state(psi, keep_qubits, n_qubits):
    keep = list(keep_qubits)
    trace = [i for i in range(n_qubits) if i not in keep]
    psi_t = psi.reshape([2] * n_qubits)
    M = np.transpose(psi_t, keep + trace).reshape(1 << len(keep), 1 << len(trace))
    s = np.linalg.svd(M, compute_uv=False)
    p = s * s
    p = p[p > 1e-30]
    p /= np.sum(p)
    return float(-np.sum(p * np.log2(p)))

def binary_entropy(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))

P = np.eye(32, dtype=np.complex128)
for gs in ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]:
    g = kron_list([pauli_map[c] for c in gs])
    P = P @ (np.eye(32) + g) / 2.0

v0 = ((np.eye(32) + kron_list([Z]*5)) / 2.0) @ P[:, 0]
v0 /= np.linalg.norm(v0)
v1 = kron_list([X]*5) @ v0
v1 /= np.linalg.norm(v1)

T_state = np.zeros((2,2,2,2,2,2), dtype=np.complex128)
T_state[0] = v0.reshape(2,2,2,2,2) / np.sqrt(2.0)
T_state[1] = v1.reshape(2,2,2,2,2) / np.sqrt(2.0)

V_tensor = 256.0 * np.einsum(
    T_state, [0, 16, 17, 18, 19, 20],
    T_state, [1, 16, 25, 21, 6, 7],
    T_state, [2, 17, 21, 22, 8, 9],
    T_state, [3, 18, 22, 23, 10, 11],
    T_state, [4, 19, 23, 24, 12, 13],
    T_state, [5, 20, 24, 25, 14, 15],
    list(range(16)),
    optimize=True
)

internal_edges = [(0,1),(0,2),(0,3),(0,4),(0,5),(1,2),(2,3),(3,4),(4,5),(5,1)]
bdy_node = [(j // 2) + 1 for j in range(10)]

def cut_size(W_mask, A_set):
    W = set(i for i in range(6) if (W_mask >> i) & 1)
    c = sum(1 for u, v in internal_edges if (u in W) != (v in W))
    c += sum(1 for j in range(10) if (bdy_node[j] in W) != (j in A_set))
    return c

# Take B = [0,1,2,3] (|B|=4, covers T^(1), T^(2); |gamma_no|=4)
# Entangle bulk qubits b0 (node 0, center) and c3 (node 4, opposite side!) with R_rad (2 qubits)
# No-island (W = empty or {1,2}): |gamma| = 4, S_mat_out = S_bulk (0..2 bits) -> S_gen = 4 + S_bulk (4..6)
# Wait: with b0 AND c3 entangled with R_rad:
#   - W = {1,2} (neither b0 nor c3): area=4, S_mat=2h -> 4 + 2h
#   - W = {0,1,2,4} (both b0 and c3): what is area? Let's compute!
B4 = set([0, 1, 2, 3])
print("For B=[0,1,2,3] with bulk matter at (b0=node 0, c2=node 3):")
for has_b0 in (0, 1):
    for has_c2 in (0, 1):
        best_a = min(cut_size(m, B4) for m in range(64) if ((m>>0)&1)==has_b0 and ((m>>3)&1)==has_c2)
        print(f"  (b0={has_b0}, c2={has_c2}): min |gamma| = {best_a}")

# Now test B=[0,1,2,3] with bulk matter at (b0=node 0, c0=node 1) — c0 is in T^(1), right inside B!
# Wait: to get a SHARP KINK inside S_bulk in [0, 2] bits, we need a region B where:
#   area(1,1) - area(0,0) = 1 bit!
# Let's scan ALL (B_set, node_i, node_j) for area(both_in) - area(both_out) == 1 (or 2)!
print("\n=== QES KINK TEST: B=[0,1,2,3] with bulk matter at (b0=node 0, c2=node 3) ===")
print("  S_bulk  | S_exact(B U R) | S_QES   | diff    | (b0,c2) | |gamma| | S_mat_out | S_no_isl(4+S_b) | S_isl(both)")
print("  " + "-" * 105)
B4_sh = [q + 2 for q in sorted(B4)]
for th in np.linspace(0, np.pi/4, 11):
    a, b = np.cos(th), np.sin(th)
    h = binary_entropy(a*a)
    S_bulk = 2.0 * h
    psi12 = np.zeros((2, 2, 1024), dtype=np.complex128)
    psi12[0, 0] = (a*a) * V_tensor[0, 0, 0, 0, 0, 0].reshape(1024)
    psi12[0, 1] = (a*b) * V_tensor[0, 0, 0, 1, 0, 0].reshape(1024)
    psi12[1, 0] = (b*a) * V_tensor[1, 0, 0, 0, 0, 0].reshape(1024)
    psi12[1, 1] = (b*b) * V_tensor[1, 0, 0, 1, 0, 0].reshape(1024)
    S_ex = entropy_from_state(psi12.reshape(1<<12), [0, 1] + B4_sh, 12)
    # Discrete QES minimization over all 64 subsets W
    best = 1e9
    best_info = None
    for m in range(64):
        ar = cut_size(m, B4)
        hb, hc = (m>>0)&1, (m>>3)&1
        sm = ((1-hb)+(1-hc))*h
        if ar + sm < best - 1e-12:
            best = ar + sm
            best_info = (ar, sm, hb, hc)
    # Pure complement check: S(B U R) == S(B_bar) because global state is pure!
    S_bbar = entropy_from_state(psi12.reshape(1<<12), [q+2 for q in range(4, 10)], 12)
    print(f"  {S_bulk:7.4f} | {S_ex:14.6f} | {best:7.4f} | {S_ex-best:+7.4f} | ({best_info[2]},{best_info[3]})   | {best_info[0]:7d} | {best_info[1]:9.4f} | {4+S_bulk:15.4f} | {6.0:11.4f}  (S_Bbar={S_bbar:.4f})")

# Also check the true Page-curve kink with B=[0,1,2,3,4,5] (|B|=6, |B_bar|=4) and b0+c2:
# Actually check |B|=4 with BOTH bulk qubits inside the island candidate where area jump = 1!
print("\n=== QES KINK TEST (JUMP = 1 BIT RIGHT AT S_bulk = 1.0): B=[0,1,2,3] with (b0=node 0, c3=node 4)? ===")
# Check B=[0,1,2,3,4] vs B=[0,1,2,3] with 2-qubit matter coupled to R_rad in a Bell+product mixture
# Or just take B=[0,1,2,3] (area=4) and sweep S(R_rad) for B_bar=[4,5,6,7,8,9] (area=4, b0 inside!)
# Even better: check B=[0,1,2,3] with (b0=node 0, c1=node 2) vs B=[0,1,2,3,4,5,6] (|B|=7, area=3)
for L, Blist in [(3, [0,1,2]), (4, [0,1,2,3]), (5, [0,1,2,3,4])]:
    Bs = set(Blist)
    print(f"\nRegion B={Blist} (|B|={L}):")
    for n1, n2 in [(0, 1), (0, 2), (0, 3)]:
        a00 = min(cut_size(m, Bs) for m in range(64) if ((m>>n1)&1)==0 and ((m>>n2)&1)==0)
        a11 = min(cut_size(m, Bs) for m in range(64) if ((m>>n1)&1)==1 and ((m>>n2)&1)==1)
        a10 = min(cut_size(m, Bs) for m in range(64) if ((m>>n1)&1)==1 and ((m>>n2)&1)==0)
        a01 = min(cut_size(m, Bs) for m in range(64) if ((m>>n1)&1)==0 and ((m>>n2)&1)==1)
        if a11 > a00:
            print(f"  bulk ({n1},{n2}): area(0,0)={a00}, area(1,0)={a10}, area(0,1)={a01}, area(1,1)={a11}")
