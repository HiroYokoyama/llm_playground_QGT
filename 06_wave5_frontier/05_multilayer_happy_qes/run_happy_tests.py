import itertools
import numpy as np

# ==============================================================================
# 0. UTILITIES
# ==============================================================================
def vn_entropy(rho):
    """Exact von Neumann entropy S(rho) = -Tr(rho log2 rho) in bits."""
    # Ensure Hermitian
    rho_h = 0.5 * (rho + rho.conj().T)
    eigs = np.linalg.eigvalsh(rho_h)
    eigs = eigs[eigs > 1e-15]
    return float(-np.sum(eigs * np.log2(eigs)))

def entropy_from_state(psi, keep_qubits, n_qubits):
    """Exact von Neumann entropy of subsystem keep_qubits from pure statevector psi."""
    keep = list(keep_qubits)
    trace = [i for i in range(n_qubits) if i not in keep]
    if len(keep) == 0 or len(trace) == 0:
        return 0.0
    # Use smaller dimension via SVD for speed and numerical precision
    psi_t = psi.reshape([2] * n_qubits)
    M = np.transpose(psi_t, keep + trace).reshape(1 << len(keep), 1 << len(trace))
    s = np.linalg.svd(M, compute_uv=False)
    p = s * s
    p = p[p > 1e-30]
    p = p / np.sum(p)
    return float(-np.sum(p * np.log2(p)))

def binary_entropy(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))

# ==============================================================================
# 1. EXACT [[5,1,3]] 6-QUBIT PERFECT TENSOR
# ==============================================================================
I = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
pauli_map = {'I': I, 'X': X, 'Y': Y, 'Z': Z}

def kron_list(mats):
    res = mats[0]
    for m in mats[1:]:
        res = np.kron(res, m)
    return res

gen_strs = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
P = np.eye(32, dtype=np.complex128)
for gs in gen_strs:
    g = kron_list([pauli_map[c] for c in gs])
    P = P @ (np.eye(32) + g) / 2.0

Z_L = kron_list([Z] * 5)
X_L = kron_list([X] * 5)

v0 = ((np.eye(32) + Z_L) / 2.0) @ P[:, 0]
v0 /= np.linalg.norm(v0)
v1 = X_L @ v0
v1 /= np.linalg.norm(v1)

T_state = np.zeros((2, 2, 2, 2, 2, 2), dtype=np.complex128)
T_state[0] = v0.reshape(2, 2, 2, 2, 2) / np.sqrt(2.0)
T_state[1] = v1.reshape(2, 2, 2, 2, 2) / np.sqrt(2.0)

print("=== 1. EXACT 6-QUBIT PERFECT TENSOR ([[5,1,3]]) ===")
print(f"Norm^2 of |AME(6,2)>: {np.sum(np.abs(T_state)**2):.16f}")
max_unit_err = 0.0
max_frob_err = 0.0
for A in itertools.combinations(range(6), 3):
    B = [i for i in range(6) if i not in A]
    M = np.transpose(T_state, list(A) + B).reshape(8, 8)
    U = np.sqrt(8.0) * M
    diff = U.conj().T @ U - np.eye(8)
    max_unit_err = max(max_unit_err, float(np.max(np.abs(diff))))
    max_frob_err = max(max_frob_err, float(np.linalg.norm(diff, 'fro')))
print(f"All 20 ordered 3-vs-3 bipartitions: max|U^dag U - I_8| = {max_unit_err:.3e}, max Frobenius err = {max_frob_err:.3e}")

# ==============================================================================
# 2. 2-LAYER HYPERBOLIC HaPPY PENTAGON RING (1 + 5 tensors, N_bdy = 10, N_bulk = 6)
# ==============================================================================
# Nodes: 0 = central tensor T^(0)
#        1..5 = layer-1 ring tensors T^(1)..T^(5)
# Internal edges (10 total):
#   Radial: (0, k) for k=1..5
#   Ring:   (k, (k % 5) + 1) for k=1..5
# Bulk legs (6 total): b0 at node 0, c0..c4 at nodes 1..5
# Boundary legs (10 total): p0,p1 at node 1; p2,p3 at node 2; ...; p8,p9 at node 5
V_raw = np.einsum(
    T_state, [0, 16, 17, 18, 19, 20],      # T^(0): b0, e0, e1, e2, e3, e4
    T_state, [1, 16, 25, 21, 6, 7],        # T^(1): c0, e0, r4, r0, p0, p1
    T_state, [2, 17, 21, 22, 8, 9],        # T^(2): c1, e1, r0, r1, p2, p3
    T_state, [3, 18, 22, 23, 10, 11],      # T^(3): c2, e2, r1, r2, p4, p5
    T_state, [4, 19, 23, 24, 12, 13],      # T^(4): c3, e3, r2, r3, p6, p7
    T_state, [5, 20, 24, 25, 14, 15],      # T^(5): c4, e4, r3, r4, p8, p9
    list(range(16)),
    optimize=True
)
# Normalize V so that V^dag V = I_64 exactly
# Raw norm per basis vector is 2^(-8) => multiply by 256
V = (256.0 * V_raw).reshape(64, 1024).T   # shape (1024, 64): bulk -> boundary
G_all = V.conj().T @ V
err_all_max = float(np.max(np.abs(G_all - np.eye(64))))
err_all_frob = float(np.linalg.norm(G_all - np.eye(64), 'fro'))

V_tensor = (256.0 * V_raw)  # shape (2,2,2,2,2,2, 2^10)
V0 = V_tensor[:, 0, 0, 0, 0, 0].reshape(2, 1024).T  # central bulk qubit b0 only
err_b0_max = float(np.max(np.abs(V0.conj().T @ V0 - np.eye(2))))

print("\n=== 2. 1+5 HYPERBOLIC HaPPY NETWORK ISOMETRY ===")
print(f"Architecture: 1 central + 5 ring pentagons (10 internal edges, 6 bulk qubits, N_bdy = 10)")
print(f"Full 6-bulk isometry ||V^dag V - I_64||_max  = {err_all_max:.3e} (Frobenius = {err_all_frob:.3e})")
print(f"Central b0 isometry  ||V0^dag V0 - I_2||_max = {err_b0_max:.3e}")

# Dual graph cut function (exact brute force over all 2^6 = 64 bulk subsets W)
internal_edges = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),  # radial e0..e4
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 1),  # ring r0..r4
]
# Boundary leg p_j belongs to node (j // 2) + 1
bdy_node = [(j // 2) + 1 for j in range(10)]

def cut_size(W_mask, A_set):
    """Number of internal + boundary edges crossing the cut separating W from W^c with W touching A."""
    W = set(i for i in range(6) if (W_mask >> i) & 1)
    c = 0
    for u, v in internal_edges:
        if (u in W) != (v in W):
            c += 1
    for j in range(10):
        # boundary leg j exits to A if j in A_set, else to A_bar
        in_W = bdy_node[j] in W
        in_A = j in A_set
        if in_W != in_A:
            c += 1
    return c

def min_cut_exact(A_set):
    best_c = 10**9
    best_Ws = []
    for mask in range(64):
        c = cut_size(mask, A_set)
        if c < best_c:
            best_c = c
            best_Ws = [mask]
        elif c == best_c:
            best_Ws.append(mask)
    return best_c, best_Ws

# ==============================================================================
# 3. TEST 1: EXACT RYU-TAKAYANAGI (RT) FORMULA
# ==============================================================================
psi_bdy_vac = V_tensor[0, 0, 0, 0, 0, 0].reshape(1024)  # |000000>_bulk -> |Psi>_bdy
print("\n=== 3. TEST 1: EXACT RT FORMULA (S(A) vs. minimal cut |gamma_A|) ===")
print(f"Pure boundary state norm^2: {np.sum(np.abs(psi_bdy_vac)**2):.16f}")
print("\n|A| | S(A) [s=0] | |gamma_A| [s=0] | diff  | S(A) [s=1] | |gamma_A| [s=1] | diff  | S(A) min..max (all 10 shifts) | b0 in min-cut W? [s=0, s=1]")
print("-" * 125)
rt_exact_matches = 0
rt_total = 0
for L in range(1, 11):
    # Aligned start s=0
    A0 = set(range(L))
    S0 = entropy_from_state(psi_bdy_vac, sorted(A0), 10)
    g0, Ws0 = min_cut_exact(A0)
    b0_0 = any((m & 1) for m in Ws0)
    # Shifted start s=1
    A1 = set((1 + j) % 10 for j in range(L))
    S1 = entropy_from_state(psi_bdy_vac, sorted(A1), 10)
    g1, Ws1 = min_cut_exact(A1)
    b0_1 = any((m & 1) for m in Ws1)
    # All 10 cyclic shifts
    all_S = []
    for s in range(10):
        As = set((s + j) % 10 for j in range(L))
        Ss = entropy_from_state(psi_bdy_vac, sorted(As), 10)
        gs, _ = min_cut_exact(As)
        all_S.append(Ss)
        rt_total += 1
        if abs(Ss - gs) < 1e-10:
            rt_exact_matches += 1
    print(f"{L:3d} | {S0:10.6f} | {g0:15d} | {S0-g0:+5.2f} | {S1:10.6f} | {g1:15d} | {S1-g1:+5.2f} | {min(all_S):6.4f} .. {max(all_S):6.4f}              | s0:{str(b0_0):5s}, s1:{str(b0_1):5s}")

print(f"\nExact RT equality |S(A) - |gamma_A|| < 1e-10: {rt_exact_matches}/{rt_total} contiguous intervals.")

# ==============================================================================
# 4. TEST 2: ENTANGLEMENT WEDGE RECONSTRUCTION (EWR) / ERASURE THRESHOLD
# ==============================================================================
# Entangle R (qubit 0) with central bulk qubit b0 (qubits 1..10 are boundary p0..p9)
psi_Rbdy = np.zeros((2, 1024), dtype=np.complex128)
psi_Rbdy[0] = V_tensor[0, 0, 0, 0, 0, 0].reshape(1024) / np.sqrt(2.0)
psi_Rbdy[1] = V_tensor[1, 0, 0, 0, 0, 0].reshape(1024) / np.sqrt(2.0)
psi_Rbdy_flat = psi_Rbdy.reshape(1 << 11)

print("\n=== 4. TEST 2: ENTANGLEMENT WEDGE RECONSTRUCTION (I(R:A)) ===")
print("Global state: |Phi+>_{R, b0} |00000>_{c0..c4} -> 11-qubit state (R + 10 bdy qubits)")
print(f"Check S(R) = {entropy_from_state(psi_Rbdy_flat, [0], 11):.12f} bits")
print("\n|A| | I(R:A) [s=0] | I(R:A) [s=1] | I(R:A) min..max (all 10 shifts) | #shifts I=2 | #shifts I=0 | #shifts 0<I<2")
print("-" * 112)
for L in range(1, 11):
    vals = []
    for s in range(10):
        As = sorted((s + j) % 10 for j in range(L))
        As_shifted = [q + 1 for q in As]
        SA = entropy_from_state(psi_Rbdy_flat, As_shifted, 11)
        SRA = entropy_from_state(psi_Rbdy_flat, [0] + As_shifted, 11)
        SR = 1.0
        vals.append(SR + SA - SRA)
    n2 = sum(1 for v in vals if abs(v - 2.0) < 1e-10)
    n0 = sum(1 for v in vals if abs(v) < 1e-10)
    nm = 10 - n2 - n0
    print(f"{L:3d} | {vals[0]:12.6f} | {vals[1]:12.6f} | {min(vals):6.4f} .. {max(vals):6.4f}                  | {n2:11d} | {n0:11d} | {nm:13d}")

# ==============================================================================
# 5. TEST 3: QES / PAGE-CURVE TRANSITION WITH BULK MATTER
# ==============================================================================
# Let's test BOTH:
# (a) 1-qubit bulk matter (b0 entangled with R_rad, S_bulk in [0, 1] bit)
# (b) 2-qubit bulk matter (b0 and c0 independently entangled with 2-qubit R_rad, S_bulk in [0, 2] bits)
# For a boundary subregion B, compare EXACT S(B U R_rad) against QES formula:
#   S_QES(B U R_rad) = min_{W} [ |gamma(W, B)| + S_bulk(W_bulk U R_rad) ]
# Notice: W_bulk in {0..5} contains b0 (node 0) and c0 (node 1).
# Under the product state on (b0, r0) x (c0, r1) with each having entropy h = h2(cos^2 theta):
#   S_bulk(W_bulk U R_rad) = (1 if b0 not in W else 0)*h + (1 if c0 not in W else 0)*h
#                          = (2 - |W cap {b0, c0}|) * h

def qes_formula_2q(B_set, h):
    """Exact discrete QES minimization over all 64 bulk subsets W."""
    best = 1e9
    best_info = None
    for mask in range(64):
        area = cut_size(mask, B_set)
        has_b0 = (mask >> 0) & 1
        has_c0 = (mask >> 1) & 1
        s_mat = ((1 - has_b0) + (1 - has_c0)) * h
        s_gen = area + s_mat
        if s_gen < best - 1e-12:
            best = s_gen
            best_info = (area, s_mat, has_b0, has_c0, mask)
    return best, best_info

# Scan candidate boundary subregions B to find one with a sharp QES island transition inside S_bulk in [0, 2]!
print("\n=== 5. TEST 3: QES / PAGE-CURVE TRANSITION SCAN ===")
print("Checking which boundary subregions B exhibit a QES transition as S_bulk varies in [0, 2] bits:")
interesting = []
for L in range(1, 10):
    for s in range(10):
        B_set = set((s + j) % 10 for j in range(L))
        q0, info0 = qes_formula_2q(B_set, 0.0)
        q1, info1 = qes_formula_2q(B_set, 1.0)
        if (info0[2], info0[3]) != (info1[2], info1[3]):
            interesting.append((L, s, sorted(B_set), q0, info0, q1, info1))
print(f"Found {len(interesting)} contiguous boundary subregions with a bulk-matter QES phase transition.")
# Print representative distinct (L, info0->info1) cases
seen = set()
for L, s, Bl, q0, info0, q1, info1 in interesting:
    key = (L, info0[0], info0[2], info0[3], info1[0], info1[2], info1[3])
    if key not in seen:
        seen.add(key)
        print(f"  |B|={L}, s={s}, B={Bl}: at S_bulk=0 -> area={info0[0]}, (b0,c0)=({info0[2]},{info0[3]}); "
              f"at S_bulk=2 -> area={info1[0]}, (b0,c0)=({info1[2]},{info1[3]})")

# Pick the cleanest showcase: a region B where at S_bulk=0 neither b0 nor c0 is in W,
# and at S_bulk=2 BOTH b0 and c0 (or at least b0) enter the island!
# Prefer |B|=4 or |B|=5 with clearest plateau transition
# Also compute exact S(B U R_rad) for the 12-qubit state (r0, r1, p0..p9)!
print("\n=== DETAILED EXACT QES CURVE: 2-QUBIT BULK MATTER (b0, c0) <-> R_rad (12-qubit state) ===")
chosen = []
# Pick one where b0 transitions (or both b0, c0 transition)
for item in interesting:
    L, s, Bl, q0, info0, q1, info1 = item
    if info0[2] == 0 and info1[2] == 1 and L in (4, 5, 6):
        chosen.append(item)
        if len(chosen) >= 2:
            break
if not chosen:
    chosen = interesting[:2]

for L, s, Bl, q0, info0, q1, info1 in chosen:
    print(f"\n--- Subregion B = {Bl} (|B|={L}, start={s}) ---")
    print(f"No-island (S_bulk=0): |gamma|={info0[0]}, (b0,c0)=({info0[2]},{info0[3]}) | Island (S_bulk=2): |gamma|={info1[0]}, (b0,c0)=({info1[2]},{info1[3]})")
    # Also compute explicit no-island and island branches
    # Sweep theta from 0 to pi/4 so S_bulk = 2*h2(cos^2 theta) goes from 0 to 2 bits
    thetas = np.linspace(0, np.pi/4, 11)
    print("  theta   | S_bulk  | S_exact(B U R) | S_QES   | diff    | QES (b0,c0) | |gamma_QES| | S_mat_out")
    print("  " + "-" * 92)
    B_shifted = [q + 2 for q in Bl]  # r0=0, r1=1, p0..p9 = 2..11
    for th in thetas:
        a = np.cos(th)
        b = np.sin(th)
        h = binary_entropy(a*a)
        S_bulk = 2.0 * h
        # Build 12-qubit pure state: (a|00>+b|11>)_{r0,b0} (a|00>+b|11>)_{r1,c0} |0000>_{c1..c4}
        psi12 = np.zeros((2, 2, 1024), dtype=np.complex128)
        psi12[0, 0] = (a * a) * V_tensor[0, 0, 0, 0, 0, 0].reshape(1024)
        psi12[0, 1] = (a * b) * V_tensor[0, 1, 0, 0, 0, 0].reshape(1024)
        psi12[1, 0] = (b * a) * V_tensor[1, 0, 0, 0, 0, 0].reshape(1024)
        psi12[1, 1] = (b * b) * V_tensor[1, 1, 0, 0, 0, 0].reshape(1024)
        psi12_flat = psi12.reshape(1 << 12)
        S_exact = entropy_from_state(psi12_flat, [0, 1] + B_shifted, 12)
        S_qes, info = qes_formula_2q(set(Bl), h)
        print(f"  {th:7.4f} | {S_bulk:7.4f} | {S_exact:14.6f} | {S_qes:7.4f} | {S_exact-S_qes:+7.4f} | ({info[2]},{info[3]})       | {info[0]:11d} | {info[1]:9.4f}")

# Also test S(R_rad) alone AND S(B U R_rad) for single-qubit b0 matter with a clean min(S_bulk, |gamma|) comparison
print("\n=== BONUS CHECK: SINGLE-QUBIT BULK MATTER (b0 <-> R_rad, 11-qubit state) ===")
print("For |B|=4, s=0 (B=[0,1,2,3]), compare exact S(B U R_rad) vs no-island & island branches:")
B4 = [0, 1, 2, 3]
B4_sh = [q + 1 for q in B4]
print("  S_bulk  | S_exact(B U R) | |gamma_no|+S_bulk | |gamma_isl| | S_QES   | diff    | Exact S(R_rad)")
print("  " + "-" * 90)
for th in np.linspace(0, np.pi/4, 9):
    a, b = np.cos(th), np.sin(th)
    h = binary_entropy(a*a)
    psi11 = np.zeros((2, 1024), dtype=np.complex128)
    psi11[0] = a * V_tensor[0, 0, 0, 0, 0, 0].reshape(1024)
    psi11[1] = b * V_tensor[1, 0, 0, 0, 0, 0].reshape(1024)
    psi11_f = psi11.reshape(1 << 11)
    S_ex = entropy_from_state(psi11_f, [0] + B4_sh, 11)
    S_R = entropy_from_state(psi11_f, [0], 11)
    # Minimal cut with b0 excluded vs b0 included
    g_no = min(cut_size(m, set(B4)) for m in range(64) if ((m & 1) == 0))
    g_isl = min(cut_size(m, set(B4)) for m in range(64) if ((m & 1) == 1))
    s_qes = min(g_no + h, g_isl)
    print(f"  {h:7.4f} | {S_ex:14.6f} | {g_no+h:17.4f} | {g_isl:11d} | {s_qes:7.4f} | {S_ex-s_qes:+7.4f} | {S_R:14.6f}")

# Check where S_exact actually curves below g_no + h!
print("\n=== CHECK: SUBREGION B=[0,1,2,3,4] (|B|=5) WITH SINGLE-QUBIT b0 <-> R_rad ===")
B5 = [0, 1, 2, 3, 4]
B5_sh = [q + 1 for q in B5]
g_no5 = min(cut_size(m, set(B5)) for m in range(64) if ((m & 1) == 0))
g_isl5 = min(cut_size(m, set(B5)) for m in range(64) if ((m & 1) == 1))
print(f"g_no (b0 outside) = {g_no5}, g_isl (b0 inside) = {g_isl5}")
for th in np.linspace(0, np.pi/4, 5):
    a, b = np.cos(th), np.sin(th)
    h = binary_entropy(a*a)
    psi11 = np.zeros((2, 1024), dtype=np.complex128)
    psi11[0] = a * V_tensor[0, 0, 0, 0, 0, 0].reshape(1024)
    psi11[1] = b * V_tensor[1, 0, 0, 0, 0, 0].reshape(1024)
    psi11_f = psi11.reshape(1 << 11)
    S_ex = entropy_from_state(psi11_f, [0] + B5_sh, 11)
    print(f"  S_bulk={h:.4f} | S_exact(B U R)={S_ex:.6f} | g_no+S_bulk={g_no5+h:.4f} | g_isl={g_isl5}")
