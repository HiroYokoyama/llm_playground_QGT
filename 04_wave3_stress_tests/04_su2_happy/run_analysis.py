import itertools
import numpy as np
from scipy.linalg import null_space, svd

np.set_printoptions(precision=10, suppress=True, linewidth=140)

def von_neumann_entropy_bits(rho, tol=1e-12):
    vals = np.linalg.eigvalsh(rho)
    vals = vals[vals > tol]
    return float(-np.sum(vals * np.log2(vals)))

def partial_trace(rho, dims, keep):
    """
    Partial trace of density matrix rho over all subsystems NOT in keep.
    dims: list of subsystem dimensions [d0, d1, ..., dn-1]
    keep: list of indices to keep (in desired output order)
    """
    n = len(dims)
    keep = list(keep)
    trace_out = [i for i in range(n) if i not in keep]
    d_keep = int(np.prod([dims[i] for i in keep]))
    # reshape to (d0,...,dn-1, d0,...,dn-1)
    tensor = rho.reshape(dims + dims)
    # Permute so kept come first, then traced out (for both bra and ket)
    perm = keep + trace_out + [i + n for i in keep] + [i + n for i in trace_out]
    tensor = np.transpose(tensor, perm)
    d_trace = int(np.prod([dims[i] for i in trace_out])) if trace_out else 1
    tensor = tensor.reshape(d_keep, d_trace, d_keep, d_trace)
    return np.einsum('aibi->ab', tensor)

def reduced_rho_from_state(psi, dims, keep):
    """
    More memory-efficient partial trace directly from pure state vector psi.
    """
    n = len(dims)
    keep = list(keep)
    trace_out = [i for i in range(n) if i not in keep]
    tensor = psi.reshape(dims)
    perm = keep + trace_out
    tensor = np.transpose(tensor, perm)
    d_keep = int(np.prod([dims[i] for i in keep]))
    d_trace = int(np.prod([dims[i] for i in trace_out])) if trace_out else 1
    mat = tensor.reshape(d_keep, d_trace)
    if d_keep <= d_trace:
        return mat @ mat.conj().T
    else:
        # eigenvalues of mat @ mat^H equal eigenvalues of mat^H @ mat plus zeros
        return mat @ mat.conj().T

def entropy_from_state(psi, dims, keep, tol=1e-12):
    n = len(dims)
    keep = list(keep)
    trace_out = [i for i in range(n) if i not in keep]
    tensor = psi.reshape(dims)
    perm = keep + trace_out
    tensor = np.transpose(tensor, perm)
    d_keep = int(np.prod([dims[i] for i in keep]))
    d_trace = int(np.prod([dims[i] for i in trace_out])) if trace_out else 1
    mat = tensor.reshape(d_keep, d_trace)
    svals = svd(mat, compute_uv=False)
    p = svals ** 2
    p = p[p > tol]
    return float(-np.sum(p * np.log2(p)))

def random_su2(rng):
    # Haar-random SU(2) via quaternion on S^3
    q = rng.normal(size=4)
    q = q / np.linalg.norm(q)
    a, b, c, d = q
    return np.array([
        [a + 1j * d, b + 1j * c],
        [-b + 1j * c, a - 1j * d]
    ], dtype=complex)

def kron_list(mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out

def single_site_op(op, site, n_sites):
    mats = [np.eye(2, dtype=complex)] * n_sites
    mats[site] = op
    return kron_list(mats)

print("=" * 80)
print("PART 1: GLUED 4-VALENT SU(2) QUANTUM TETRAHEDRA (j = 1/2)")
print("=" * 80)

I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
Jx, Jy, Jz = 0.5 * sx, 0.5 * sy, 0.5 * sz

# Total SU(2) generators on 4 spin-1/2 legs (dim 16)
J_tot = []
for J in (Jx, Jy, Jz):
    J_sum = sum(single_site_op(J, a, 4) for a in range(4))
    J_tot.append(J_sum)

stacked_J = np.vstack(J_tot)  # 48 x 16
ns = null_space(stacked_J, rcond=1e-12)
svals_J = svd(stacked_J, compute_uv=False)

print(f"\n[1.1] Nullspace of stacked total SU(2) generators (48 x 16):")
print(f"  dim(I_{{j=1/2}}) = {ns.shape[1]}")
print(f"  Smallest 4 singular values of stacked J: {svals_J[-4:]}")
print(f"  Max residual ||J_tot @ ns||_F = {np.linalg.norm(stacked_J @ ns, 'fro'):.3e}")

# Total Casimir J^2
J2_tot = sum(J @ J for J in J_tot)
eigvals_J2 = np.linalg.eigvalsh(J2_tot)
print(f"  Eigenvalues of J_tot^2 (sorted): {np.round(eigvals_J2, 6)}")
print(f"  Count of J=0 eigenvalues (<1e-10): {np.sum(eigvals_J2 < 1e-10)}")

# Explicit s-channel recoupling basis (12)-(34): i=0 singlet-singlet, i=1 triplet-triplet
ket0 = np.array([1, 0], dtype=complex)
ket1 = np.array([0, 1], dtype=complex)
psi_minus = (np.kron(ket0, ket1) - np.kron(ket1, ket0)) / np.sqrt(2)
tp = np.kron(ket0, ket0)
t0 = (np.kron(ket0, ket1) + np.kron(ket1, ket0)) / np.sqrt(2)
tm = np.kron(ket1, ket1)

iota_0 = np.kron(psi_minus, psi_minus)
iota_1 = (np.kron(tp, tm) - np.kron(t0, t0) + np.kron(tm, tp)) / np.sqrt(3)

print(f"\n[1.2] Explicit (12)-(34) recoupling basis:")
print(f"  ||iota_0|| = {np.linalg.norm(iota_0):.15f}")
print(f"  ||iota_1|| = {np.linalg.norm(iota_1):.15f}")
print(f"  |<iota_0 | iota_1>| = {abs(np.vdot(iota_0, iota_1)):.3e}")
for idx, vec in enumerate([iota_0, iota_1]):
    res_J = [np.linalg.norm(J @ vec) for J in J_tot]
    print(f"  ||J_tot^(x,y,z) |iota_{idx}>|| = {[float(f'{r:.3e}') for r in res_J]}")
# Check subspace match with SVD nullspace
B = np.column_stack([iota_0, iota_1])
proj_diff = np.linalg.norm(B @ B.conj().T - ns @ ns.conj().T, 'fro')
print(f"  Projector difference ||B B^H - ns ns^H||_F = {proj_diff:.3e}")

# Glue two 4-valent tetrahedra along 1 shared internal link
# Tetrahedron 1 legs: (0, 1, 2, l1), intertwiner alpha in {0,1}
# Tetrahedron 2 legs: (l2, 3, 4, 5), intertwiner beta in {0,1}
# Holonomy-dressed Bell gluing kernel: <psi^-| (h_l x I_2)
def glue_two_tetrahedra(h_l, scale_factor=1.0):
    """
    Returns isometric/linear map V: C^4 -> C^64 where input index is 2*alpha + beta.
    """
    bra = scale_factor * (psi_minus.conj().reshape(2, 2))  # shape (l1, l2)
    # Apply h_l on l1: sum_k bra[k, l2] * h_l[k, l1]
    L_mat = h_l.T @ bra  # shape (l1, l2) such that L(v1, v2) = <psi^-|(h_l v1 x v2)
    # Verify: <psi^-|(h_l|m> x |n>) = sum_k bra[k, n] h_l[k, m] = (h_l.T @ bra)[m, n]
    V = np.zeros((64, 4), dtype=complex)
    for alpha, v1 in enumerate([iota_0, iota_1]):
        t1 = v1.reshape(2, 2, 2, 2)  # (0, 1, 2, l1)
        for beta, v2 in enumerate([iota_0, iota_1]):
            t2 = v2.reshape(2, 2, 2, 2)  # (l2, 3, 4, 5)
            # Contract l1 and l2 through L_mat[l1, l2]
            glued = np.einsum('abcm,mn,ndef->abcdef', t1, L_mat, t2)
            V[:, 2 * alpha + beta] = glued.reshape(64)
    return V

rng = np.random.default_rng(42)
h_rand = random_su2(rng)
print(f"\n[1.3] Random holonomy h_l in SU(2) (seed=42):")
print(f"  det(h_l) = {np.linalg.det(h_rand):.12f}")
print(f"  ||h_l^H h_l - I||_F = {np.linalg.norm(h_rand.conj().T @ h_rand - I2, 'fro'):.3e}")

V_unscaled = glue_two_tetrahedra(h_rand, scale_factor=1.0)
V_identity = glue_two_tetrahedra(I2, scale_factor=1.0)
V_iso_scaled = glue_two_tetrahedra(h_rand, scale_factor=2.0)  # (2j+1) = 2

# (a) SU(2) gauge invariance checks on the 6 external boundary legs
print(f"\n[1.4a] SU(2) gauge invariance residuals on 6 boundary legs:")
# Untwisted global generators: J_i^(012) + J_i^(345)
J_glob = [sum(single_site_op(J, a, 6) for a in range(6)) for J in (Jx, Jy, Jz)]
# Twisted (parallel-transported) generators: J_i^(012) + h_l^H J_i^(345) h_l
# Note: since L(g1 v1, g2 v2) = <psi^-|(h_l g1 v1 x g2 v2) = <psi^-|((h_l g1 h_l^H) h_l v1 x g2 v2)
# Invariance requires g2 = h_l g1 h_l^H (since <psi^-|(u x u) = <psi^-|).
# Therefore generator on node 2 is h_l J_i h_l^H!
J_twist = []
for J in (Jx, Jy, Jz):
    J_n1 = sum(single_site_op(J, a, 6) for a in range(3))
    J_n2_trans = sum(single_site_op(h_rand @ J @ h_rand.conj().T, a, 6) for a in range(3, 6))
    J_twist.append(J_n1 + J_n2_trans)

J_twist_alt = []
for J in (Jx, Jy, Jz):
    J_n1 = sum(single_site_op(J, a, 6) for a in range(3))
    J_n2_trans = sum(single_site_op(h_rand.conj().T @ J @ h_rand, a, 6) for a in range(3, 6))
    J_twist_alt.append(J_n1 + J_n2_trans)

# Evaluate for normalized basis states and random superposition
c_rand = rng.normal(size=4) + 1j * rng.normal(size=4)
c_rand /= np.linalg.norm(c_rand)

for label, V_test, J_tw_use in [
    ("h_l = I_2", V_identity, J_glob),
    ("h_l = random SU(2)", V_unscaled, J_twist),
]:
    psi_list = [V_test[:, k] / np.linalg.norm(V_test[:, k]) for k in range(4)]
    psi_sup = (V_test @ c_rand) / np.linalg.norm(V_test @ c_rand)
    max_glob = max(np.linalg.norm(J @ psi) for J in J_glob for psi in psi_list + [psi_sup])
    max_tw = max(np.linalg.norm(J @ psi) for J in J_tw_use for psi in psi_list + [psi_sup])
    print(f"  Case [{label}]:")
    print(f"    Max untwisted global residual ||(J_1 + J_2)|Psi>||      = {max_glob:.3e}")
    print(f"    Max parallel-transported residual ||(J_1 + h J_2 h^H)|| = {max_tw:.3e}")

# Verify finite gauge covariance: h_l -> g1 h_l g2^H and legs -> g1^{x3} x g2^{x3}
g1 = random_su2(rng)
g2 = random_su2(rng)
# Careful: under node 1 transforming by g1 and node 2 transforming by g2,
# for <psi^-|(h_l' g1 v1 x g2 v2) = <psi^-|(h_l v1 x v2), we need g2^T h_l' g1 = h_l
# Wait: for SU(2), g^T eps g = eps => eps g = (g^T)^{-1} eps = g^* eps.
# So <psi^-|(A x B) = <psi^-|(I x I) iff B = A^*? Let's test directly!
# For psi_minus: (u x u) |psi^-> = |psi^-> => <psi^-| (u^H x u^H) = <psi^-|.
# Thus <psi^-| (u x u) = <psi^-| for all u in SU(2).
# If we act g1 on (0,1,2,l1) and g2 on (l2,3,4,5), the invariant link satisfies h_l' = g2 h_l g1^H!
h_transformed = g2 @ h_rand @ g1.conj().T
V_h_trans = glue_two_tetrahedra(h_transformed, scale_factor=1.0)
G_ext = kron_list([g1, g1, g1, g2, g2, g2])
cov_err = np.linalg.norm(G_ext @ V_unscaled - V_h_trans, 'fro')
print(f"  Finite gauge covariance ||(g1^x3 x g2^x3) V(h_l) - V(g2 h_l g1^H)||_F = {cov_err:.3e}")

# Check alternative generator with h_l^H vs h_l:
max_tw_alt = max(np.linalg.norm(J @ (V_unscaled[:, 0]/np.linalg.norm(V_unscaled[:, 0]))) for J in J_twist_alt)
print(f"  (Cross-check wrong conjugation h^H J_2 h residual       = {max_tw_alt:.3e})")

# (b) Entanglement entropy across internal cut (legs 0,1,2 vs 3,4,5)
print(f"\n[1.4b] Entanglement entropy across internal cut (legs 0,1,2 | legs 3,4,5):")
dims6 = [2] * 6
print(f"  log2(2j + 1) = log2(2) = {np.log2(2):.10f} bits")
state_cases = {
    "|i0, i0>": np.array([1, 0, 0, 0], dtype=complex),
    "|i0, i1>": np.array([0, 1, 0, 0], dtype=complex),
    "|i1, i0>": np.array([0, 0, 1, 0], dtype=complex),
    "|i1, i1>": np.array([0, 0, 0, 1], dtype=complex),
    "|+, +> (product)": np.array([0.5, 0.5, 0.5, 0.5], dtype=complex),
    "|Phi+> (Bell bulk)": np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2),
    "random bulk state": c_rand,
}
for name, coeff in state_cases.items():
    psi_bdry = V_unscaled @ coeff
    psi_bdry /= np.linalg.norm(psi_bdry)
    S_cut = entropy_from_state(psi_bdry, dims6, keep=[0, 1, 2])
    S_bulk = entropy_from_state(coeff, [2, 2], keep=[0])
    # Also check eigenvalues of reduced density matrix on (0,1,2)
    rho_123 = reduced_rho_from_state(psi_bdry, dims6, keep=[0, 1, 2])
    evals = np.linalg.eigvalsh(rho_123)
    nonzero_evals = evals[evals > 1e-10]
    print(f"  {name:20s} | S_vN(012) = {S_cut:.10f} | S_bulk = {S_bulk:.10f} | diff(S - log2(2j+1) - S_bulk) = {S_cut - 1.0 - S_bulk:+.3e} | non-zero eigvals = {np.round(nonzero_evals, 6)}")

# (c) Singular values of V: C^4 -> C^64
print(f"\n[1.4c] Bulk-to-boundary map V: C^4 -> C^64 isometry check:")
s_unscaled = svd(V_unscaled, compute_uv=False)
s_identity = svd(V_identity, compute_uv=False)
s_scaled = svd(V_iso_scaled, compute_uv=False)
print(f"  Unit-norm Bell bra <psi^-|(h_l x I):")
print(f"    Singular values (random h_l): {s_unscaled}")
print(f"    Singular values (h_l = I_2) : {s_identity}")
print(f"    ||V^H V - 0.25 I_4||_F      = {np.linalg.norm(V_unscaled.conj().T @ V_unscaled - 0.25 * np.eye(4), 'fro'):.3e}")
print(f"    ||V^H V - I_4||_F           = {np.linalg.norm(V_unscaled.conj().T @ V_unscaled - np.eye(4), 'fro'):.3e}")
print(f"  Rescaled by (2j+1) = 2:")
print(f"    Singular values (random h_l): {s_scaled}")
print(f"    ||V_scaled^H V_scaled - I_4||_F = {np.linalg.norm(V_iso_scaled.conj().T @ V_iso_scaled - np.eye(4), 'fro'):.3e}")
print(f"  Condition number kappa(V) = {s_unscaled[0]/s_unscaled[-1]:.15f}")
print(f"  Verdict: Exact (scaled) isometry! Factor = 1/(2j+1) = 1/2 (so V^H V = (1/4) I_4 for unit Bell bra).")

print("\n" + "=" * 80)
print("PART 2: MULTI-TENSOR GLUED HaPPY CODE (TWO [[5,1,3]] PERFECT TENSORS)")
print("=" * 80)

def pauli_string(s):
    map_p = {'I': I2, 'X': sx, 'Y': sy, 'Z': sz}
    return kron_list([map_p[c] for c in s])

# Construct [[5,1,3]] stabilizer code
stabs = ['XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ']
stab_mats = [pauli_string(s) for s in stabs]
X_L = pauli_string('XXXXX')
Z_L = pauli_string('ZZZZZ')

# Verify commutativity
for i in range(len(stab_mats)):
    for j in range(i + 1, len(stab_mats)):
        assert np.linalg.norm(stab_mats[i] @ stab_mats[j] - stab_mats[j] @ stab_mats[i]) < 1e-12
for S in stab_mats:
    assert np.linalg.norm(S @ X_L - X_L @ S) < 1e-12
    assert np.linalg.norm(S @ Z_L - Z_L @ S) < 1e-12
assert np.linalg.norm(X_L @ Z_L + Z_L @ X_L) < 1e-12

# Projector onto code space
P_code = np.eye(32, dtype=complex)
for S in stab_mats:
    P_code = P_code @ (0.5 * (np.eye(32, dtype=complex) + S))

# Logical |0_L> and |1_L> via Z_L projector
P0 = 0.5 * (np.eye(32, dtype=complex) + Z_L) @ P_code
vals0, vecs0 = np.linalg.eigh(P0)
ket0_L = vecs0[:, -1]
ket1_L = X_L @ ket0_L
# Fix global phase so first nonzero amplitude is real positive
idx0 = np.argmax(np.abs(ket0_L) > 1e-6)
ket0_L *= np.exp(-1j * np.angle(ket0_L[idx0]))
ket1_L = X_L @ ket0_L

W = np.column_stack([ket0_L, ket1_L])  # 32 x 2 encoding isometry
print(f"\n[2.0] [[5,1,3]] Perfect Tensor verification:")
print(f"  ||W^H W - I_2||_F = {np.linalg.norm(W.conj().T @ W - I2, 'fro'):.3e}")
for idx_s, S in enumerate(stab_mats):
    res = np.linalg.norm(S @ W - W, 'fro')
    print(f"  Stabilizer S_{idx_s+1} = {stabs[idx_s]} residual ||S W - W||_F = {res:.3e}")

# Reshape W into 6-leg tensor T[p0, p1, p2, p3, p4, bulk]
T = W.reshape(2, 2, 2, 2, 2, 2)
# Check all 10 unique 3+3 bipartitions for perfect tensor property
bipart_max_err = 0.0
for A in itertools.combinations(range(6), 3):
    if 0 not in A:
        continue
    B = tuple(i for i in range(6) if i not in A)
    M = np.transpose(T, A + B).reshape(8, 8)
    s_M = svd(M, compute_uv=False)
    err = np.max(np.abs(s_M - 0.5))
    bipart_max_err = max(bipart_max_err, err)
print(f"  Perfect tensor check (all 10 bipartitions of 6 legs into 3+3):")
print(f"    Max deviation of singular values from 0.5: {bipart_max_err:.3e}")

# Contract two [[5,1,3]] tensors along 1 shared internal leg
# Tensor 1: legs (p0, p1, p2, p3, l, b1)
# Tensor 2: legs (l, p4, p5, p6, p7, b2)
# Using cyclic order on boundary: p0, p1, p2, p3 on node 1; p4, p5, p6, p7 on node 2
# With internal leg l at position 4 of T1 and position 0 of T2
V_raw = np.einsum('abcdlX,lefghY->abcdefghXY', T, T).reshape(256, 4)
# Check raw V^H V
G_raw = V_raw.conj().T @ V_raw
print(f"\n[2.1] Exact bulk-to-boundary isometry check (V_2node: C^4 -> C^256):")
print(f"  Raw contraction V_raw^H V_raw diagonal: {np.diag(G_raw).real}")
print(f"  ||V_raw^H V_raw - I_4||_F              = {np.linalg.norm(G_raw - np.eye(4), 'fro'):.3e}")
# Rescale if needed (Wait: for [[5,1,3]], each leg has rho = I/2, so sum_l T T^H = I_2 -> raw should be 1.0!)
s_V = svd(V_raw, compute_uv=False)
print(f"  Singular values of V_raw               : {s_V}")
# Check if factor is 1/2 or 1
scale = 1.0 / s_V[0]
V_2node = V_raw * scale
print(f"  Normalization factor applied           : {scale:.6f}")
print(f"  ||V_2node^H V_2node - I_4||_F          = {np.linalg.norm(V_2node.conj().T @ V_2node - np.eye(4), 'fro'):.3e}")

# (b) Exact discrete Ryu-Takayanagi entanglement entropy S_vN(A) for contiguous boundary regions |A| = 1,2,3,4
print(f"\n[2.2] Exact discrete Ryu-Takayanagi entanglement entropy S_vN(A) for contiguous |A| = 1, 2, 3, 4:")
print(f"  Boundary ordering: [0,1,2,3] on Node 1, [4,5,6,7] on Node 2.")
print(f"  Internal leg l sits between boundary cuts (3|4) and (7|0).")

bulk_states = {
    "|00> (prod)": np.array([1, 0, 0, 0], dtype=complex),
    "|++> (prod)": np.array([0.5, 0.5, 0.5, 0.5], dtype=complex),
    "|Phi+> (Bell)": np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2),
}
dims8 = [2] * 8

print(f"\n  {'Region A':<16s} {'|A|':>3s} {'Crosses l?':>10s} {'MinCut |gA|':>11s} {'S(|00>)':>10s} {'S(|++>)':>10s} {'S(|Phi+>)':>10s} {'S_bulk(|Phi+>)':>14s}")
print("  " + "-" * 94)
for k in [1, 2, 3, 4]:
    for start in range(8):
        A = tuple((start + j) % 8 for j in range(k))
        # Determine whether contiguous region crosses the internal edge between {0,1,2,3} and {4,5,6,7}
        in_n1 = sum(1 for x in A if x < 4)
        in_n2 = k - in_n1
        # Minimal cut in the 2-node tree graph with 4 boundary legs each and 1 internal edge:
        # Option 0: isolate A from both nodes separately -> cut cost = k (if no bulk leg included)
        # Option 1: include node 1 in wedge -> cost = (4 - in_n1) + 1 + in_n2
        # Option 2: include node 2 in wedge -> cost = (4 - in_n2) + 1 + in_n1
        # Option 3: include both nodes -> cost = 8 - k
        cost_none = k
        cost_n1 = (4 - in_n1) + 1 + in_n2
        cost_n2 = (4 - in_n2) + 1 + in_n1
        cost_both = 8 - k
        min_cost = min(cost_none, cost_n1, cost_n2, cost_both)
        # Check whether the min cut crosses the internal link l
        if min_cost in (cost_n1, cost_n2) and min_cost < min(cost_none, cost_both):
            crosses = "YES (1)"
        elif min_cost in (cost_n1, cost_n2) and min_cost == min(cost_none, cost_both):
            crosses = "TIE (0/1)"
        else:
            crosses = "NO (0)"
        # Compute bulk region included in entanglement wedge for min cut
        if cost_n1 == min_cost and cost_n2 != min_cost:
            sb_phi = 1.0
        elif cost_n2 == min_cost and cost_n1 != min_cost:
            sb_phi = 1.0
        else:
            sb_phi = 0.0
        ent = {}
        for name, bstate in bulk_states.items():
            psi = V_2node @ bstate
            ent[name] = entropy_from_state(psi, dims8, keep=A)
        print(f"  {str(list(A)):<16s} {k:>3d} {crosses:>10s} {min_cost:>11d} {ent['|00> (prod)']:>10.6f} {ent['|++> (prod)']:>10.6f} {ent['|Phi+> (Bell)']:>10.6f} {sb_phi:>14.1f}")

# (c) Erasure recovery & entanglement-wedge nesting using purification mutual information
# Purify (b1, b2) with reference (r1, r2): |Psi_ref> = 1/2 sum_{b1,b2} |r1=b1, r2=b2> |V|b1,b2>>
# Legs ordering: (p0, p1, p2, p3, p4, p5, p6, p7, r1, r2), all dim 2
Psi_pur = np.zeros((256, 4), dtype=complex)
Psi_pur = 0.5 * V_2node  # reshaped to (256, 4), norm^2 = 0.25 * Tr(V^H V) = 0.25 * 4 = 1.0
dims10 = [2] * 10
assert abs(np.linalg.norm(Psi_pur) - 1.0) < 1e-12

def erasure_mutual_infos(E):
    """
    For erased boundary subset E (list of indices in 0..7),
    compute quantum mutual information I(r1:E), I(r2:E), I(r1r2:E).
    By decoupling theorem:
      I(r1r2:E) = 0  <=> BOTH b1 and b2 recoverable on A = E^c
      I(r1:E)   = 0  <=> b1 recoverable on A = E^c
      I(r2:E)   = 0  <=> b2 recoverable on A = E^c
    """
    E = list(E)
    S_E = entropy_from_state(Psi_pur, dims10, keep=E)
    S_r1 = 1.0
    S_r2 = 1.0
    S_r1r2 = 2.0
    S_r1E = entropy_from_state(Psi_pur, dims10, keep=E + [8])
    S_r2E = entropy_from_state(Psi_pur, dims10, keep=E + [9])
    S_r1r2E = entropy_from_state(Psi_pur, dims10, keep=E + [8, 9])
    I_r1 = S_r1 + S_E - S_r1E
    I_r2 = S_r2 + S_E - S_r2E
    I_both = S_r1r2 + S_E - S_r1r2E
    return I_r1, I_r2, I_both

def classify_erasure(I_r1, I_r2, I_both, tol=1e-9):
    rec1 = abs(I_r1) < tol
    rec2 = abs(I_r2) < tol
    rec_both = abs(I_both) < tol
    if rec_both:
        return "BOTH (b1 & b2)"
    elif rec1 and not rec2:
        return "ONLY b1"
    elif rec2 and not rec1:
        return "ONLY b2"
    else:
        return "NEITHER"

print(f"\n[2.3] Boundary Erasure Recovery & Entanglement-Wedge Nesting:")
for k in [2, 3]:
    counts = {"BOTH (b1 & b2)": 0, "ONLY b1": 0, "ONLY b2": 0, "NEITHER": 0}
    by_split = {}
    for E in itertools.combinations(range(8), k):
        n1 = sum(1 for x in E if x < 4)
        n2 = k - n1
        I1, I2_mi, Ib = erasure_mutual_infos(E)
        cls = classify_erasure(I1, I2_mi, Ib)
        counts[cls] += 1
        key = (n1, n2)
        if key not in by_split:
            by_split[key] = {"count": 0, "cls": set(), "sample": E, "I": (I1, I2_mi, Ib)}
        by_split[key]["count"] += 1
        by_split[key]["cls"].add(cls)
    total = sum(counts.values())
    print(f"\n  --- All {total} ({k}-qubit) boundary erasures E (recovering from A = E^c of size {8-k}) ---")
    for cls, c in counts.items():
        print(f"    {cls:<16s}: {c:>3d} / {total}")
    print(f"    Breakdown by (|E cap Node1|, |E cap Node2|):")
    print(f"      {'Split (n1,n2)':<14s} {'Count':>5s}  {'Outcome':<18s}  {'Sample E':<12s}  {'I(r1:E)':>8s} {'I(r2:E)':>8s} {'I(r1r2:E)':>10s}")
    for key in sorted(by_split.keys(), reverse=True):
        info = by_split[key]
        I1, I2_mi, Ib = info["I"]
        print(f"      {str(key):<14s} {info['count']:>5d}  {str(sorted(info['cls'])[0]):<18s}  {str(list(info['sample'])):<12s}  {I1:>8.4f} {I2_mi:>8.4f} {Ib:>10.4f}")

print("\n" + "=" * 80)
print("DONE.")
print("=" * 80)
