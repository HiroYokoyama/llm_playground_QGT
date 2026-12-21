import itertools
import numpy as np

# 1. Construct exact [[5,1,3]] stabilizer code logical basis |0_L>, |1_L>
I = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

def kron_list(mats):
    res = mats[0]
    for m in mats[1:]:
        res = np.kron(res, m)
    return res

# Stabilizer generators of [[5,1,3]]: XZZXI and cyclic shifts
gen_strs = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
pauli_map = {'I': I, 'X': X, 'Y': Y, 'Z': Z}

# Build projector P = prod (I + g_i) / 2
P = np.eye(32, dtype=np.complex128)
for gs in gen_strs:
    g = kron_list([pauli_map[c] for c in gs])
    P = P @ (np.eye(32) + g) / 2.0

# Logical Z_L = ZZZZZ
Z_L = kron_list([Z]*5)
# Logical X_L = XXXXX
X_L = kron_list([X]*5)

# |0_L> is +1 eigenstate of Z_L in code space
v0 = P[:, 0].copy()
# Project onto +1 of Z_L
v0 = ((np.eye(32) + Z_L) / 2.0) @ v0
v0 /= np.linalg.norm(v0)
# |1_L> = X_L |0_L>
v1 = X_L @ v0
v1 /= np.linalg.norm(v1)

# Verify stabilizer and logical relations
print("=== [[5,1,3]] CODE VERIFICATION ===")
print("dim(codespace) = Tr(P):", np.trace(P).real)
print("<0_L|0_L>:", np.vdot(v0, v0).real, "<1_L|1_L>:", np.vdot(v1, v1).real, "<0_L|1_L>:", abs(np.vdot(v0, v1)))
for gs in gen_strs:
    g = kron_list([pauli_map[c] for c in gs])
    print(f"  <0_L|{gs}|0_L> = {np.vdot(v0, g@v0).real:.15f}, <1_L|{gs}|1_L> = {np.vdot(v1, g@v1).real:.15f}")
print(f"  <0_L|Z_L|0_L> = {np.vdot(v0, Z_L@v0).real:.15f}, <1_L|Z_L|1_L> = {np.vdot(v1, Z_L@v1).real:.15f}")

# 2. Form 6-qubit perfect tensor T_{i0, i1, i2, i3, i4, i5}
# Normalized so sum |T|^2 = 1 (i.e. |AME(6,2)> state)
T_state = np.zeros((2, 2, 2, 2, 2, 2), dtype=np.complex128)
T_state[0] = v0.reshape(2, 2, 2, 2, 2) / np.sqrt(2.0)
T_state[1] = v1.reshape(2, 2, 2, 2, 2) / np.sqrt(2.0)

print("\n=== 6-QUBIT PERFECT TENSOR 3-vs-3 UNITARITY CHECK ===")
print("Norm^2 of AME(6,2) state:", np.sum(np.abs(T_state)**2))
max_err = 0.0
for A in itertools.combinations(range(6), 3):
    B = [i for i in range(6) if i not in A]
    M = np.transpose(T_state, list(A) + B).reshape(8, 8)
    # For unitarity, U = sqrt(8) * M satisfies U^\dagger U = I_8
    U = np.sqrt(8.0) * M
    err = np.max(np.abs(U.conj().T @ U - np.eye(8)))
    max_err = max(max_err, err)
print(f"Checked all 20 ordered 3-vs-3 bipartitions: max ||U^dag U - I_8||_max = {max_err:.3e}")

# 3. Build 1+5 tree network (N_bdy = 15, 6 bulk legs)
# T_iso maps 1 leg -> 5 legs as isometry: T_iso = sqrt(2) * T_state
# Wait: for T^{(0)} mapping b_0 -> (e1..e5), isometry requires sum_{e1..e5} T^* T = I_2 -> scale = sqrt(2).
# For T^{(k)} mapping (e_k, b_k) -> (p1, p2, p3), isometry requires sum_{p} T^* T = I_4 -> scale = sqrt(4) = 2.
T_iso_1to5 = np.sqrt(2.0) * T_state   # shape (2,2,2,2,2,2): [b0, e1, e2, e3, e4, e5]
T_iso_2to3 = 2.0 * T_state          # shape (2,2,2,2,2,2): [b_k, e_k, p1, p2, p3, ...] wait: pick indices!
# Actually T_state is symmetric under 3-to-3! Let's use T_iso_2to3 with indices (b_k, e_k) -> (p1, p2, p3)
# No, wait! A 6-leg tensor has 6 legs! If 1 is b_k, 1 is e_k, then 4 legs remain (not 3)!
# GOOD CATCH! Count the legs of a 6-leg tensor:
#   - 1 leg contracted with center (e_k)
#   - 1 bulk logical leg (b_k)
#   - 4 remaining legs!
# For a 1+5 tree with 1 bulk leg per outer tensor: 5 * 4 = 20 boundary legs.
# For a 1+5 ring (1 leg to center + 2 legs to neighbors + 1 bulk leg = 4 internal/bulk): 2 boundary legs each -> 10 boundary legs!
# OR for a 1+5 tree with NO bulk legs on outer tensors (fixed |0_L>?): 5*5=25 legs (too big).
# Wait: what about 1 central tensor + 5 outer tensors with 1+5 ring (N_bdy = 10)? Let's check!
print("\n=== CHECKING 1+5 HYPERBOLIC RING (N_bdy = 10, 6 bulk qubits) ===")
# Each tensor T^{(k)} (k=1..5) has legs:
#   0: bulk logical b_k
#   1: leg to center e_k
#   2: leg to left neighbor (k-1) mod 5
#   3: leg to right neighbor (k+1) mod 5
#   4: boundary qubit 2k
#   5: boundary qubit 2k+1
# Use T_ring = sqrt(8) * T_state (unitary scale) and test V^dag V!
# Use einsum with unique letters
# Center T0: legs (b0, e0, e1, e2, e3, e4)
# Neighbor bonds: r0 (0-1), r1 (1-2), r2 (2-3), r3 (3-4), r4 (4-0)
# Outer bulk: c0, c1, c2, c3, c4
# Boundary: p0..p9
T0 = T_state
# Contract step by step using einsum
# First contract T0 with T1 on e0
# Better: use numpy tensor contraction with optimal path
import string
# Indices:
# b0=0, c0..c4 = 1..5
# p0..p9 = 6..15
# e0..e4 = 16..20
# r0..r4 = 21..25
V_ring = np.einsum(
    T_state, [0, 16, 17, 18, 19, 20],      # T0: b0, e0, e1, e2, e3, e4
    T_state, [1, 16, 25, 21, 6, 7],        # T1: c0, e0, r4, r0, p0, p1
    T_state, [2, 17, 21, 22, 8, 9],        # T2: c1, e1, r0, r1, p2, p3
    T_state, [3, 18, 22, 23, 10, 11],      # T3: c2, e2, r1, r2, p4, p5
    T_state, [4, 19, 23, 24, 12, 13],      # T4: c3, e3, r2, r3, p6, p7
    T_state, [5, 20, 24, 25, 14, 15],      # T5: c4, e4, r3, r4, p8, p9
    list(range(16)),
    optimize=True
)
V_ring_mat = V_ring.reshape(64, 1024).T  # shape (1024, 64): bulk -> bdy
# Check Gram matrix V^dag V
G = V_ring_mat.conj().T @ V_ring_mat
eigvals = np.linalg.eigvalsh(G)
print(f"All 6 bulk qubits free (64 -> 1024): min eig = {eigvals[0]:.6e}, max eig = {eigvals[-1]:.6e}, ratio = {eigvals[-1]/max(eigvals[0],1e-30):.4f}")

# Check central bulk qubit b0 only with c0..c4 projected to |0>
V_ring_b0 = V_ring[:, 0, 0, 0, 0, 0].reshape(2, 1024).T
G0 = V_ring_b0.conj().T @ V_ring_b0
print(f"b0 only (c_k=|0>, 2 -> 1024): G0 =\n{G0}")
G0_norm = G0 / np.trace(G0) * 2
print(f"  ||G0_norm - I_2||_max = {np.max(np.abs(G0_norm - np.eye(2))):.3e}")

# Check b0 + 1 outer qubit c0 (others |0>)
V_ring_b0_c0 = V_ring[:, :, 0, 0, 0, 0].reshape(4, 1024).T
G01 = V_ring_b0_c0.conj().T @ V_ring_b0_c0
G01_norm = G01 / np.trace(G01) * 4
print(f"b0 + c0 (others |0>, 4 -> 1024): ||G01_norm - I_4||_max = {np.max(np.abs(G01_norm - np.eye(4))):.3e}")

# Check b0 + c0..c4 with random local product states or all |0> vs |+>
# Wait: also check cyclic permutation of T_state leg order for outer tensors!
# What about 1+3 hyperbolic / 1+5 ring with ALL outer bulk legs contracted?
# Let's check eigenvalues of G0 for all 6 bulk qubits in the standard HaPPY 1+5 ring!
print("\nNormalized G eigenvalues for all 6 bulk qubits (64 -> 1024):")
G_norm = G / (np.trace(G)/64)
eigs_n = np.linalg.eigvalsh(G_norm)
print(f"  min={eigs_n[0]:.6f}, max={eigs_n[-1]:.6f}, unique count~={len(np.unique(np.round(eigs_n, 4)))}")
