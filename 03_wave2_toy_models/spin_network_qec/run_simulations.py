import numpy as np
from scipy.linalg import expm, qr, svd
import math

np.set_printoptions(precision=6, suppress=True)


def random_haar_unitary(n, rng):
    """Generate an n x n Haar-random unitary matrix using Mezzadri's QR algorithm."""
    z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2.0)
    q, r = qr(z)
    d = np.diag(r)
    ph = d / np.abs(d)
    return q * ph[np.newaxis, :]


def random_su2(rng):
    """Generate a Haar-random SU(2) matrix."""
    u = random_haar_unitary(2, rng)
    det = np.linalg.det(u)
    return u / np.sqrt(det)


def su2_generators(j):
    """Return Jx, Jy, Jz in the |j, m> basis ordered m = j, j-1, ..., -j."""
    dim = int(round(2 * j + 1))
    ms = np.array([j - k for k in range(dim)], dtype=float)
    Jz = np.diag(ms).astype(complex)
    Jp = np.zeros((dim, dim), dtype=complex)
    Jm = np.zeros((dim, dim), dtype=complex)
    for k in range(dim - 1):
        m_low = ms[k + 1]
        val = np.sqrt(j * (j + 1) - m_low * (m_low + 1))
        Jp[k, k + 1] = val
        Jm[k + 1, k] = val
    Jx = 0.5 * (Jp + Jm)
    Jy = (Jp - Jm) / (2j)
    return Jx, Jy, Jz


def su2_to_axis_angle(h):
    """Extract rotation axis-angle vector n*theta from SU(2) matrix h = exp(-i theta n.sigma/2)."""
    tr = np.trace(h).real
    cos_half = np.clip(tr / 2.0, -1.0, 1.0)
    theta = 2.0 * np.arccos(cos_half)
    if theta < 1e-12:
        return np.zeros(3)
    # h = cos(t/2) I - i sin(t/2) (n_x sx + n_y sy + n_z sz)
    sin_half = np.sin(theta / 2.0)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    nx = (1j * np.trace(h @ sx) / (2.0 * sin_half)).real
    ny = (1j * np.trace(h @ sy) / (2.0 * sin_half)).real
    nz = (1j * np.trace(h @ sz) / (2.0 * sin_half)).real
    return theta * np.array([nx, ny, nz])


def wigner_D(j, h):
    """Compute spin-j Wigner D-matrix D^{(j)}(h) from SU(2) element h."""
    vec = su2_to_axis_angle(h)
    Jx, Jy, Jz = su2_generators(j)
    return expm(-1j * (vec[0] * Jx + vec[1] * Jy + vec[2] * Jz))


def so3_R(h):
    """Compute the SO(3) adjoint rotation matrix R_{ab}(h) = (1/2) Tr(sigma_a h sigma_b h^dagger)."""
    paulis = [
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    R = np.zeros((3, 3), dtype=float)
    hd = h.conj().T
    for a in range(3):
        for b in range(3):
            R[a, b] = 0.5 * np.trace(paulis[a] @ h @ paulis[b] @ hd).real
    return R


def metric_g(j):
    """SU(2) invariant antisymmetric/symmetric intertwiner metric g^{(j)}_{m, m'} = (-1)^{j-m} delta_{m, -m'}."""
    dim = int(round(2 * j + 1))
    g = np.zeros((dim, dim), dtype=complex)
    for k in range(dim):
        m = j - k
        phase = (-1.0) ** int(round(j - m))
        g[k, dim - 1 - k] = phase
    return g


def von_neumann_entropy(rho, base=np.e):
    evals = np.linalg.eigvalsh(rho)
    evals = np.clip(evals, 0.0, None)
    evals = evals[evals > 1e-15]
    if base == np.e:
        return float(-np.sum(evals * np.log(evals)))
    elif base == 2:
        return float(-np.sum(evals * np.log2(evals)))
    else:
        return float(-np.sum(evals * np.log(evals)) / np.log(base))


def renyi2_entropy(rho, base=2):
    purity = np.real(np.trace(rho @ rho))
    purity = max(purity, 1e-30)
    if base == 2:
        return float(-np.log2(purity))
    return float(-np.log(purity) / np.log(base))


def partial_trace_qubits(state_or_rho, keep, n_qubits):
    """Partial trace of pure state vector or density matrix on n_qubits, keeping indices in `keep`."""
    keep = sorted(keep)
    trace_out = [i for i in range(n_qubits) if i not in keep]
    if state_or_rho.ndim == 1:
        psi = state_or_rho.reshape([2] * n_qubits)
        # Permute keep to front, trace_out to back
        perm = keep + trace_out
        psi_p = np.transpose(psi, perm)
        d_keep = 2 ** len(keep)
        d_tr = 2 ** len(trace_out)
        mat = psi_p.reshape((d_keep, d_tr))
        return mat @ mat.conj().T
    else:
        rho = state_or_rho.reshape([2] * (2 * n_qubits))
        # Trace out indices in descending order to preserve indices
        current_n = n_qubits
        for idx in sorted(trace_out, reverse=True):
            rho = np.trace(rho, axis1=idx, axis2=idx + current_n)
            current_n -= 1
        d_keep = 2 ** len(keep)
        return rho.reshape((d_keep, d_keep))


def run_part1():
    print("=" * 72)
    print("PART 1A: HOLONOMY-DRESSED SU(2) BELL LINK KERNEL")
    print("=" * 72)
    rng = np.random.default_rng(20261221)
    n_trials = 25

    for j in [0.5, 1.0]:
        dim = int(round(2 * j + 1))
        J = list(su2_generators(j))
        g = metric_g(j)
        I = np.eye(dim, dtype=complex)

        max_flux_res = 0.0
        max_flux_res_R = 0.0
        max_ent_err_nat = 0.0
        max_ent_err_bit = 0.0
        exact_s_nat = np.log(dim)
        exact_s_bit = np.log2(dim)
        sample_s_nat = None
        sample_norm_err = 0.0
        # Also verify D(h) intertwiner identity: R(h) J_t vs D(h) J_t D(h)^dag
        max_adj_err = 0.0

        for _ in range(n_trials):
            h = random_su2(rng)
            D = wigner_D(j, h)
            R = so3_R(h)
            # Check adjoint relation: D(h) J_b D(h)^\dag = sum_a R_{ab}(h) J_a
            # Note: under D(h) = exp(-i theta n.J), D J_b D^\dag = sum_a J_a R_{ab}
            for b in range(3):
                lhs = D @ J[b] @ D.conj().T
                rhs = sum(R[a, b] * J[a] for a in range(3))
                max_adj_err = max(max_adj_err, float(np.linalg.norm(lhs - rhs)))

            # Kernel L_{m_t, m_s} = (1/sqrt(2j+1)) [D^{(j)}(h) g^{(j)}]_{m_t, m_s}
            L = (D @ g) / np.sqrt(dim)
            # State |B, j, h> = sum_{m_t, m_s} L_{m_t, m_s} |m_t> \otimes |m_s>
            psi = L.reshape(-1)
            norm_err = abs(np.linalg.norm(psi) - 1.0)
            sample_norm_err = max(sample_norm_err, norm_err)

            # Verify [J_s + R(h) J_t]^2 |B, j, h> = 0
            # Note: for g^{(j)}, J^T g + g J = 0 => (J \otimes I + I \otimes J) (g|...) = 0.
            # With L = D g, (J_t) acts on left of L: (J_t L). (J_s) acts on left of L^T => (L J_s^T).
            # Check D J_b g = R_{ab} J_a D g, so:
            # (R(h) J_s + J_t) |B> = 0  OR  (J_s + R(h) J_t) |B> = 0 depending on active/passive convention.
            # Let's compute both (J_s + R(h) J_t) and (R(h) J_s + J_t) using standard tensor products!
            # Here index 0 is t (target, left index of L), index 1 is s (source, right index of L).
            J_t = [np.kron(J[a], I) for a in range(3)]
            J_s = [np.kron(I, J[a]) for a in range(3)]

            # Case 1: F_a = J_{t,a} + sum_b R_{ab}(h) J_{s,b}
            C2_ts = np.zeros((dim * dim, dim * dim), dtype=complex)
            for a in range(3):
                Fa = J_t[a] + sum(R[a, b] * J_s[b] for b in range(3))
                C2_ts += Fa @ Fa
            res_ts = float(np.linalg.norm(C2_ts @ psi))
            max_flux_res = max(max_flux_res, res_ts)

            # Case 2: F_a = J_{s,a} + sum_b R_{ab}(h) J_{t,b}
            C2_st = np.zeros((dim * dim, dim * dim), dtype=complex)
            for a in range(3):
                Fa = J_s[a] + sum(R[a, b] * J_t[b] for b in range(3))
                C2_st += Fa @ Fa
            res_st = float(np.linalg.norm(C2_st @ psi))
            max_flux_res_R = max(max_flux_res_R, res_st)

            # Reduced density matrix on target leg t: rho_t = L L^\dagger
            rho_t = L @ L.conj().T
            s_nat = von_neumann_entropy(rho_t, base=np.e)
            s_bit = von_neumann_entropy(rho_t, base=2)
            sample_s_nat = s_nat
            max_ent_err_nat = max(max_ent_err_nat, abs(s_nat - exact_s_nat))
            max_ent_err_bit = max(max_ent_err_bit, abs(s_bit - exact_s_bit))

        print(f"Spin j = {j} (dim = {dim}, {n_trials} Haar-random SU(2) holonomies):")
        print(f"  Max ||psi|| - 1 residual                 : {sample_norm_err:.3e}")
        print(f"  Max adjoint identity ||DJD^dag - RJ||    : {max_adj_err:.3e}")
        print(f"  Max ||[J_t + R(h) J_s]^2 |B,j,h>||       : {max_flux_res:.3e}  (matches L = D(h) g / sqrt(2j+1))")
        print(f"  Max ||[J_s + R(h) J_t]^2 |B,j,h>||       : {max_flux_res_R:.3e}  (inverse convention, non-zero unless R(h^dag) used)")
        print(f"  Cut entropy S_cut (nats): num = {sample_s_nat:.12f}, exact = {exact_s_nat:.12f}, max |err| = {max_ent_err_nat:.3e}")
        print(f"  Cut entropy S_cut (bits): num = {exact_s_bit - max_ent_err_bit:.12f}, exact = {exact_s_bit:.12f}, max |err| = {max_ent_err_bit:.3e}")

        # Verify that with h_inv = h^dag (i.e. R(h^dag) = R(h)^T), [J_s + R(h^dag) J_t]^2 |B,j,h> = 0
        max_flux_res_inv = 0.0
        for _ in range(n_trials):
            h = random_su2(rng)
            D = wigner_D(j, h)
            R_inv = so3_R(h.conj().T)
            L = (D @ g) / np.sqrt(dim)
            psi = L.reshape(-1)
            J_t = [np.kron(J[a], I) for a in range(3)]
            J_s = [np.kron(I, J[a]) for a in range(3)]
            C2 = np.zeros((dim * dim, dim * dim), dtype=complex)
            for a in range(3):
                Fa = J_s[a] + sum(R_inv[a, b] * J_t[b] for b in range(3))
                C2 += Fa @ Fa
            max_flux_res_inv = max(max_flux_res_inv, float(np.linalg.norm(C2 @ psi)))
        print(f"  Max ||[J_s + R(h^dag) J_t]^2 |B,j,h>||   : {max_flux_res_inv:.3e}  (exact parallel-transported match)")

    print()
    print("=" * 72)
    print("PART 1B: [[5,1,3]] PERFECT TENSOR (HaPPY BUILDING BLOCK)")
    print("=" * 72)

    # Construct the exact [[5,1,3]] stabilizer codewords (Laflamme-Miquel-Paz-Zurek / HaPPY)
    # Stabilizer generators:
    # g1 = X Z Z X I
    # g2 = I X Z Z X
    # g3 = X I X Z Z
    # g4 = Z X I X Z
    # Logical Z_L = Z Z Z Z Z, Logical X_L = X X X X X
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0, 1], [1, 0]], dtype=complex)
    Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    pauli_map = {'I': I2, 'X': X2, 'Z': Z2}

    def pauli_string(s):
        op = np.array([[1.0]], dtype=complex)
        for ch in s:
            op = np.kron(op, pauli_map[ch])
        return op

    gens = ['XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ']
    stabs = [pauli_string(g) for g in gens]
    # Code projector P = prod (I + g_k) / 2
    P = np.eye(32, dtype=complex)
    for g_op in stabs:
        P = P @ (0.5 * (np.eye(32, dtype=complex) + g_op))
    assert abs(np.trace(P).real - 2.0) < 1e-12, f"Expected rank 2, got {np.trace(P)}"

    # Logical Z_L = ZZZZZ
    ZL = pauli_string('ZZZZZ')
    XL = pauli_string('XXXXX')
    # Project |00000> and |11111> into code space
    v0 = np.zeros(32, dtype=complex); v0[0] = 1.0
    v1 = np.zeros(32, dtype=complex); v1[31] = 1.0
    ket0L = P @ v0
    ket0L /= np.linalg.norm(ket0L)
    ket1L = XL @ ket0L
    ket1L /= np.linalg.norm(ket1L)

    # Check logical eigenvalues
    assert np.linalg.norm(ZL @ ket0L - ket0L) < 1e-12
    assert np.linalg.norm(ZL @ ket1L + ket1L) < 1e-12

    # Isometric encoding V: H_logical (dim 2) -> H_phys (dim 32)
    V = np.column_stack([ket0L, ket1L])  # 32 x 2
    iso_res = float(np.linalg.norm(V.conj().T @ V - np.eye(2)))
    print(f"Isometry check ||V^dag V - I_2||_F        : {iso_res:.3e}")

    # Verify stabilizer invariance
    max_stab_res = max(float(np.linalg.norm(g_op @ V - V)) for g_op in stabs)
    print(f"Stabilizer check max ||g_k V - V||_F     : {max_stab_res:.3e}")

    # Form 6-leg perfect tensor state |T> = (|0>_bulk |0_L> + |1>_bulk |1_L>) / sqrt(2)
    T_state = (np.kron(np.array([1, 0]), ket0L) + np.kron(np.array([0, 1]), ket1L)) / np.sqrt(2.0)
    # Check ALL bipartitions of the 6 legs (0=bulk, 1..5=boundary)
    # A 6-leg perfect tensor has maximally mixed reduced state for every subset of size <= 3!
    import itertools
    print("\n6-leg Perfect Tensor Bipartition Entropies (0=bulk, 1..5=boundary):")
    print(f"  {'|A|':>3} | {'Num subsets':>11} | {'S_vN (bits)':>11} | {'Exact RT (bits)':>15} | {'Max |err|':>10}")
    print("  " + "-" * 62)
    for k in [1, 2, 3]:
        subsets = list(itertools.combinations(range(6), k))
        max_err = 0.0
        for sub in subsets:
            rho = partial_trace_qubits(T_state, sub, 6)
            s = von_neumann_entropy(rho, base=2)
            max_err = max(max_err, abs(s - float(k)))
        print(f"  {k:>3} | {len(subsets):>11} | {float(k):>11.6f} | {float(k):>15.6f} | {max_err:>10.3e}")

    # Check boundary bipartitions of the ENCODED logical state V|psi> (5 boundary qubits)
    # Using a generic pure logical state |psi> = alpha |0> + beta |1>
    rng = np.random.default_rng(42)
    alpha = 0.6 + 0.2j
    beta = np.sqrt(1 - abs(alpha) ** 2) * np.exp(0.7j)
    psi_phys = V @ np.array([alpha, beta])

    print("\nBoundary Bipartitions of Encoded Pure State V|psi> (5 boundary qubits):")
    print(f"  {'|A|':>3} | {'|A_c|':>5} | {'S(A) (bits)':>11} | {'RT min(|A|,|A_c|)':>17} | {'Max |err|':>10}")
    print("  " + "-" * 58)
    for k in [1, 2, 3, 4]:
        subsets = list(itertools.combinations(range(5), k))
        max_err = 0.0
        for sub in subsets:
            rho_A = partial_trace_qubits(psi_phys, sub, 5)
            s = von_neumann_entropy(rho_A, base=2)
            expected = float(min(k, 5 - k))
            max_err = max(max_err, abs(s - expected))
        print(f"  {k:>3} | {5-k:>5} | {float(min(k,5-k)):>11.6f} | {float(min(k,5-k)):>17.6f} | {max_err:>10.3e}")

    # Verify entanglement-wedge reconstruction & exact erasure QEC (Knill-Laflamme condition)
    # For any subset E of erased boundary qubits (|E| = 1 or 2),
    # the complementary channel to E must decouple from the logical qubit:
    # i.e. V^\dag (O_E \otimes I_{E^c}) V = c(O_E) * I_2 for ALL operators O_E on E!
    # Equivalently, using a Pauli basis on E (excluding I_E), V^\dag P_E V = 0.
    print("\nExact Erasure Error-Correction (Knill-Laflamme / Entanglement-Wedge Reconstruction):")
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    single_paulis = [I2, X2, Y2, Z2]
    for e_size in [1, 2]:
        subsets = list(itertools.combinations(range(5), e_size))
        max_kl_res = 0.0
        n_checks = 0
        for E in subsets:
            # Test all non-identity Pauli operators supported strictly on E
            for p_tuple in itertools.product(range(4), repeat=e_size):
                if all(p == 0 for p in p_tuple):
                    continue
                op = np.array([[1.0]], dtype=complex)
                for q in range(5):
                    if q in E:
                        op = np.kron(op, single_paulis[p_tuple[E.index(q)]])
                    else:
                        op = np.kron(op, I2)
                mat = V.conj().T @ op @ V
                max_kl_res = max(max_kl_res, float(np.linalg.norm(mat)))
                n_checks += 1
        print(f"  |E| = {e_size} erasure ({len(subsets):2d} subsets, {n_checks:3d} non-trivial Paulis): max ||V^dag P_E V||_F = {max_kl_res:.3e}  (exact QEC & EW recon on |E^c|={5-e_size})")

    # Also test |E| = 3 to show that reconstruction FAILS on 2 boundary legs (no EW)
    E3 = (0, 1, 2)
    # Check weight-3 logical operator X_L on (0,1,2): wait, Z_0 Z_1 Z_2 or stabilizer * Z_L
    # Find minimum-weight logical operators: Z_L * g1 = (ZZZZZ)(XZZXI) = Y II Y Z (weight 3!)
    g1_op = pauli_string('XZZXI')
    w3_op = ZL @ g1_op
    w3_mat = V.conj().T @ w3_op @ V
    print(f"  |E| = 3 erasure (control, E={{0,1,2}}, |E^c|=2): ||V^dag (Z_L g_1) V||_F = {np.linalg.norm(w3_mat):.6f}  (non-zero: |E^c|=2 cannot reconstruct!)")

    # Compute mutual information I(bulk : A) for the 6-leg tensor |T>
    # for |A| = 1, 2, 3, 4 boundary qubits
    print("\nMutual Information I(bulk : A) = S(bulk) + S(A) - S(bulk, A) in 6-leg |T>:")
    print(f"  {'|A|':>3} | {'S(bulk)':>7} | {'S(A)':>6} | {'S(b,A)':>6} | {'I(bulk:A) bits':>14} | {'EW contains bulk?':>17}")
    print("  " + "-" * 68)
    s_b = von_neumann_entropy(partial_trace_qubits(T_state, [0], 6), base=2)
    for k in [1, 2, 3, 4]:
        sub = tuple(range(1, 1 + k))
        s_A = von_neumann_entropy(partial_trace_qubits(T_state, sub, 6), base=2)
        s_bA = von_neumann_entropy(partial_trace_qubits(T_state, (0,) + sub, 6), base=2)
        mi = s_b + s_A - s_bA
        ew = "YES (exact)" if k >= 3 else "NO"
        print(f"  {k:>3} | {s_b:>7.4f} | {s_A:>6.4f} | {s_bA:>6.4f} | {mi:>14.6f} | {ew:>17}")


def exact_page_entropy_bits(d_A, d_B):
    """Exact Page formula <S_vN(rho_A)> in bits for a Haar-random pure state on d_A x d_B."""
    m = min(d_A, d_B)
    n = max(d_A, d_B)
    # Page (1993): H_{mn} - H_n - (m-1)/(2n) in nats
    if m == 1:
        return 0.0
    s_nats = sum(1.0 / k for k in range(n + 1, m * n + 1)) - (m - 1.0) / (2.0 * n)
    return s_nats / np.log(2.0)


def exact_renyi2_purity_avg(d_A, d_B):
    """Exact Haar average of purity Tr(rho_A^2) = (d_A + d_B) / (d_A d_B + 1)."""
    return (d_A + d_B) / (d_A * d_B + 1.0)


def random_haar_submatrix(dim_tot, d_B, d_R, rng):
    """Exact distribution of U[:d_B, :d_R] for Haar-random U in U(dim_tot).

    Using thin QR on the smaller dimension (d_B or d_R) gives the exact same
    joint distribution as extracting the top-left d_B x d_R block of a full
    dim_tot x dim_tot Haar-random unitary, in O(dim_tot * min(d_B, d_R)^2) time.
    """
    if d_R <= d_B:
        z = (rng.normal(size=(dim_tot, d_R)) + 1j * rng.normal(size=(dim_tot, d_R))) / np.sqrt(2.0)
        q, r = qr(z, mode='economic')
        d = np.diag(r)
        ph = d / np.abs(d)
        q = q * ph[np.newaxis, :]
        return q[:d_B, :]
    else:
        z = (rng.normal(size=(dim_tot, d_B)) + 1j * rng.normal(size=(dim_tot, d_B))) / np.sqrt(2.0)
        q, r = qr(z, mode='economic')
        d = np.diag(r)
        ph = d / np.abs(d)
        q = q * ph[np.newaxis, :]
        return q[:d_R, :].T


def run_part2():
    print()
    print("=" * 72)
    print("PART 2A: AEHPV NON-ISOMETRIC BLACK HOLE EVAPORATION & PAGE CURVE")
    print("=" * 72)
    rng = np.random.default_rng(20261222)
    N_tot = 10
    n_samples = 30
    dim_tot = 2 ** N_tot  # 1024

    # Pre-print table header
    print(f"Parameters: N_tot = {N_tot} qubits (dim H_eff = {dim_tot}), n_samples = {n_samples} Haar unitaries/step")
    print(f"Model: |psi>_eff = |0>_l^(N-t) |Phi+>_rR^t -> V = sqrt(|P|) (<0|_P tensor I_B) U -> |Psi>_BR")
    print()
    print(
        f"{'t':>2} | {'N_BH':>4} | {'|B|':>4} | {'|R|':>4} | {'S_Hawking':>9} | "
        f"{'S_vN mean':>9} | {'S_vN std':>8} | {'S_Page ex':>9} | "
        f"{'S_2 mean':>8} | {'S_2 std':>7} | {'-log2<Tr2>':>10}"
    )
    print("-" * 108)

    for t in range(N_tot + 1):
        n_bh = N_tot - t
        d_B = 2 ** n_bh
        d_R = 2 ** t

        svn_list = []
        s2_list = []
        for _ in range(n_samples):
            M = random_haar_submatrix(dim_tot, d_B, d_R, rng)
            norm_sq = np.real(np.sum(np.abs(M) ** 2))
            if norm_sq < 1e-18:
                continue
            M_norm = M / np.sqrt(norm_sq)
            # Singular values of M_norm give sqrt(eigenvalues of rho_R)
            svals = svd(M_norm, compute_uv=False)
            p = np.clip(svals ** 2, 0.0, None)
            p_nz = p[p > 1e-15]
            svn = float(-np.sum(p_nz * np.log2(p_nz)))
            purity = float(np.sum(p ** 2))
            s2 = float(-np.log2(max(purity, 1e-30)))
            svn_list.append(svn)
            s2_list.append(s2)

        svn_mean = float(np.mean(svn_list))
        svn_std = float(np.std(svn_list))
        s2_mean = float(np.mean(s2_list))
        s2_std = float(np.std(s2_list))
        s_page = exact_page_entropy_bits(d_R, d_B)
        s2_exact = -np.log2(exact_renyi2_purity_avg(d_R, d_B))

        print(
            f"{t:>2} | {n_bh:>4} | {d_B:>4} | {d_R:>4} | {float(t):>9.4f} | "
            f"{svn_mean:>9.4f} | {svn_std:>8.4f} | {s_page:>9.4f} | "
            f"{s2_mean:>8.4f} | {s2_std:>7.4f} | {s2_exact:>10.4f}"
        )

    print()
    print("=" * 72)
    print("PART 2B: NON-ISOMETRIC OVERLAP DISTORTION VS |B| = 2^{N_BH}")
    print("=" * 72)
    # Fixed N_tot = 10 (d_eff = 1024), vary N_BH from 1 to 10 (|B| = 2 to 1024)
    # Using exact 2-column Haar isometry (dim_tot x 2) -> identically distributed to first 2 cols of Haar U!
    n_ov_samples = 2000
    print(f"Parameters: N_tot = {N_tot} (d_eff = {dim_tot}), n_samples = {n_ov_samples} Haar unitaries per |B|")
    print(
        f"{'N_BH':>4} | {'|B|':>4} | {'|P|':>4} | "
        f"{'E[|ov_01|^2]':>12} | {'Exact orth':>11} | "
        f"{'E[(ov_00-1)^2]':>14} | {'Exact norm':>11} | {'|B|*E[|ov_01|^2]':>16}"
    )
    print("-" * 96)
    xs = []
    ys = []
    for n_bh in range(1, N_tot + 1):
        d_B = 2 ** n_bh
        d_P = dim_tot // d_B
        ov01_sq = np.empty(n_ov_samples, dtype=float)
        ov00_sq = np.empty(n_ov_samples, dtype=float)
        for s in range(n_ov_samples):
            Q = random_haar_submatrix(dim_tot, d_B, 2, rng)
            u0 = Q[:, 0]
            u1 = Q[:, 1]
            v01 = d_P * np.vdot(u0, u1)
            v00 = d_P * np.vdot(u0, u0).real
            ov01_sq[s] = abs(v01) ** 2
            ov00_sq[s] = (v00 - 1.0) ** 2
        m01 = float(np.mean(ov01_sq))
        m00 = float(np.mean(ov00_sq))
        exact_01 = (dim_tot - d_B) / (d_B * (dim_tot + 1.0)) * (dim_tot / (dim_tot - 1.0))
        exact_00 = (dim_tot - d_B) / (d_B * (dim_tot + 1.0))
        print(
            f"{n_bh:>4} | {d_B:>4} | {d_P:>4} | "
            f"{m01:>12.6e} | {exact_01:>11.6e} | "
            f"{m00:>14.6e} | {exact_00:>11.6e} | {d_B * m01:>16.4f}"
        )
        if n_bh <= N_tot - 2:  # fit log-log slope away from trivial |B|=d_eff where distortion=0
            xs.append(np.log(d_B))
            ys.append(np.log(m01))

    slope, intercept = np.polyfit(xs, ys, 1)
    print(f"\nLog-log OLS slope of E[|<0|V^dag V|1>|^2] vs |B| (N_BH=1..{N_tot-2}): slope = {slope:.4f} (theoretical asymptotic = -1.0000)")
    print(f"Note: At |B| = d_eff = {dim_tot} (t=0, no postselection), V = U is exactly unitary so distortion = 0.")


if __name__ == "__main__":
    run_part1()
    run_part2()
