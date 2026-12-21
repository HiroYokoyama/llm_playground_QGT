import numpy as np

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

# 3-qubit bulk matter: (b0=node 0, c2=node 3, c3=node 4) coupled to 3-qubit R_rad
# Boundary subregion B = [0,1,2,3] (|B|=4, |gamma_no|=4)
# For W = {0,1,2,3,4,5} (entire bulk, captures all 3!), |gamma_isl| = |B_bar| = 6!
# So:
#   No-island branch: S_gen(W_no) = 4 + S_bulk (grows 4 -> 7)
#   Island branch:    S_gen(W_isl) = 6 + 0 = 6 (flat plateau!)
#   EXACT KINK AT S_bulk* = 2.0 bits inside S_bulk in [0, 3] bits!
B4 = set([0, 1, 2, 3])
B4_sh = [q + 3 for q in sorted(B4)]  # r0,r1,r2 = 0,1,2; bdy = 3..12

print("=== STRICTLY INTERIOR PAGE-CURVE KINK: 3-QUBIT BULK MATTER (b0, c2, c3) <-> R_rad ===")
print("Subregion B = [0,1,2,3] (|B|=4, |B_bar|=6); 13-qubit exact statevector")
print("  S_bulk  | S_exact(B U R) | S_QES   | diff    | (b0,c2,c3) | |gamma| | S_mat_out | No-isl (4+S_b) | Island (6)")
print("  " + "-" * 104)
for th in np.linspace(0, np.pi/4, 10):
    a, b = np.cos(th), np.sin(th)
    h = binary_entropy(a*a)
    S_bulk = 3.0 * h
    psi13 = np.zeros((2, 2, 2, 1024), dtype=np.complex128)
    for i0 in (0, 1):
        for i1 in (0, 1):
            for i2 in (0, 1):
                amp = (a if i0==0 else b) * (a if i1==0 else b) * (a if i2==0 else b)
                psi13[i0, i1, i2] = amp * V_tensor[i0, 0, 0, i1, i2, 0].reshape(1024)
    S_ex = entropy_from_state(psi13.reshape(1<<13), [0, 1, 2] + B4_sh, 13)
    # Exact discrete QES minimization over all 64 bulk subsets W
    best = 1e9
    best_info = None
    for m in range(64):
        ar = cut_size(m, B4)
        hb, hc2, hc3 = (m>>0)&1, (m>>3)&1, (m>>4)&1
        sm = ((1-hb) + (1-hc2) + (1-hc3)) * h
        if ar + sm < best - 1e-12:
            best = ar + sm
            best_info = (ar, sm, hb, hc2, hc3)
    print(f"  {S_bulk:7.4f} | {S_ex:14.6f} | {best:7.4f} | {S_ex-best:+7.4f} | ({best_info[2]},{best_info[3]},{best_info[4]})    | {best_info[0]:7d} | {best_info[1]:9.4f} | {4+S_bulk:14.4f} | {6.0:10.4f}")
