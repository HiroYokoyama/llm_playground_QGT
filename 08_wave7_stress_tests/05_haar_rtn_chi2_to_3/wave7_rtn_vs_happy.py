import time
import numpy as np

# ---------------------------------------------------------
# 1. Exact [[5,1,3]] HaPPY Perfect Tensor (chi = 2)
# ---------------------------------------------------------
def build_happy_513_tensor():
    """
    Construct the [[5,1,3]] stabilizer code encoding map V: C^2 -> (C^2)^5
    Stabilizers: XZZXI, IXZZX, XIXZZ, ZXIXZ
    Logical Z: ZZZZZ, Logical X: XXXXX
    Returns tensor of shape (2, 2, 2, 2, 2, 2) with axes (b, i0, i1, i2, i3, i4).
    """
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    paulis = {'I': I, 'X': X, 'Z': Z}

    def kron_str(s):
        M = np.array([[1.0]], dtype=np.complex128)
        for ch in s:
            M = np.kron(M, paulis[ch])
        return M

    gens = ['XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ']
    Z_L = kron_str('ZZZZZ')
    X_L = kron_str('XXXXX')

    # Projector onto the +1 codespace
    P = np.eye(32, dtype=np.complex128)
    for g in gens:
        P = P @ (0.5 * (np.eye(32) + kron_str(g)))

    # Projector onto |0_L>
    P0 = P @ (0.5 * (np.eye(32) + Z_L))
    vals, vecs = np.linalg.eigh(P0)
    idx = np.argmax(vals)
    assert np.isclose(vals[idx], 1.0), f"Expected eigenvalue 1, got {vals[idx]}"
    ket0 = vecs[:, idx]
    ket1 = X_L @ ket0

    # Fix phase so amplitudes are clean
    ket0 = ket0 / np.linalg.norm(ket0)
    ket1 = ket1 / np.linalg.norm(ket1)

    T = np.zeros((2, 32), dtype=np.complex128)
    T[0] = ket0
    T[1] = ket1
    return T.reshape(2, 2, 2, 2, 2, 2)


# ---------------------------------------------------------
# 2. Contraction of the 1+5 Hyperbolic Pentagon Ring
# ---------------------------------------------------------
def contract_ring(C, Ts):
    """
    C: shape (chi, chi, chi, chi, chi, chi) -> axes (b0, c0, c1, c2, c3, c4)
    Ts: list of 5 tensors T_k, each shape (chi, chi, chi, chi, chi)
        -> axes (c_k, r_{k-1}, r_k, q_{2k}, q_{2k+1})
    Returns Psi of shape (chi,)*11 -> axes (b0, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9)
    """
    # X: (b0, c0, c1, c2, c3, c4)
    # T0: (c0, r4, r0, q0, q1) -> contract c0
    X = np.tensordot(C, Ts[0], axes=([1], [0]))
    # X: (b0, c1, c2, c3, c4, r4, r0, q0, q1)
    # T1: (c1, r0, r1, q2, q3) -> contract c1 (1), r0 (6) with (0, 1)
    X = np.tensordot(X, Ts[1], axes=([1, 6], [0, 1]))
    # X: (b0, c2, c3, c4, r4, q0, q1, r1, q2, q3)
    # T2: (c2, r1, r2, q4, q5) -> contract c2 (1), r1 (7) with (0, 1)
    X = np.tensordot(X, Ts[2], axes=([1, 7], [0, 1]))
    # X: (b0, c3, c4, r4, q0, q1, q2, q3, r2, q4, q5)
    # T3: (c3, r2, r3, q6, q7) -> contract c3 (1), r2 (8) with (0, 1)
    X = np.tensordot(X, Ts[3], axes=([1, 8], [0, 1]))
    # X: (b0, c4, r4, q0, q1, q2, q3, q4, q5, r3, q6, q7)
    # T4: (c4, r3, r4, q8, q9) -> contract c4 (1), r3 (9), r4 (2) with (0, 1, 2)
    X = np.tensordot(X, Ts[4], axes=([1, 9, 2], [0, 1, 2]))
    # X: (b0, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9)
    return X


def von_neumann_entropy_bits(state, keep_axes, chi, total_legs):
    """
    Compute von Neumann entropy S(A) in bits (log2) of a pure state tensor
    using SVD (if small side <= 500) or eigvalsh on the smaller reduced density matrix.
    state: normalized tensor of shape (chi,)*total_legs
    keep_axes: list of axis indices in A
    """
    keep_axes = list(keep_axes)
    k = len(keep_axes)
    if k == 0 or k == total_legs:
        return 0.0
    comp_axes = [i for i in range(total_legs) if i not in keep_axes]
    dimA = chi ** k
    dimB = chi ** (total_legs - k)
    mat = np.transpose(state, keep_axes + comp_axes).reshape(dimA, dimB)
    if dimA <= dimB:
        # Gram matrix rho_A = mat @ mat^\dagger (dimA x dimA)
        rho = mat @ mat.conj().T
    else:
        rho = mat.conj().T @ mat
    evals = np.linalg.eigvalsh(rho)
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log2(evals)))


def sample_haar_tensor(rng, shape):
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z /= np.linalg.norm(z)
    return z


def evaluate_model(Psi, chi, max_contig_len=10, label=""):
    """
    Psi: shape (chi,)*11 with axis 0 = b0 (reference R), axes 1..10 = boundary qudits 0..9.
    Returns dict of normalized entropies S(A)/log2(chi) for b0=|0> pure state,
    and mutual information I(R:{0,1,4})/(2*log2(chi)) for maximally entangled b0-R.
    """
    log_chi = np.log2(chi)
    # 1. Pure state with b0 fixed to |0>
    psi0 = Psi[0].copy()
    psi0 /= np.linalg.norm(psi0)

    # Contiguous intervals (average over all 10 starting sites for each length L)
    contig_means = {}
    contig_starts0 = {}
    for L in range(1, max_contig_len + 1):
        if L == 10:
            contig_means[L] = 0.0
            contig_starts0[L] = 0.0
            continue
        vals = []
        for s in range(10):
            A = [(s + i) % 10 for i in range(L)]
            vals.append(von_neumann_entropy_bits(psi0, A, chi, 10) / log_chi)
        contig_means[L] = float(np.mean(vals))
        contig_starts0[L] = vals[0]

    # Non-contiguous asymmetric pairs where HaPPY failed by -1.000 bit
    # A1=[0], A2=[2,3,4,5] -> (1,4)
    # A1=[0,1], A2=[3,4,5] -> (2,3)
    # Also check all cyclic shifts of (1,4) and (2,3) (10 shifts each)
    s_14_ex = von_neumann_entropy_bits(psi0, [0, 2, 3, 4, 5], chi, 10) / log_chi
    s_23_ex = von_neumann_entropy_bits(psi0, [0, 1, 3, 4, 5], chi, 10) / log_chi

    s_14_all = []
    s_23_all = []
    for shift in range(10):
        A14 = [(q + shift) % 10 for q in [0, 2, 3, 4, 5]]
        A23 = [(q + shift) % 10 for q in [0, 1, 3, 4, 5]]
        s_14_all.append(von_neumann_entropy_bits(psi0, A14, chi, 10) / log_chi)
        s_23_all.append(von_neumann_entropy_bits(psi0, A23, chi, 10) / log_chi)

    # 2. Mutual information I(R : {0, 1, 4}) with b0 maximally entangled with R
    Psi_norm = Psi / np.linalg.norm(Psi)
    # Axes: 0 = R, 1..10 = boundary 0..9
    A_3 = [1 + 0, 1 + 1, 1 + 4]
    S_R = von_neumann_entropy_bits(Psi_norm, [0], chi, 11)
    S_A = von_neumann_entropy_bits(Psi_norm, A_3, chi, 11)
    S_RA = von_neumann_entropy_bits(Psi_norm, [0] + A_3, chi, 11)
    I_RA = S_R + S_A - S_RA
    I_frac = I_RA / (2.0 * log_chi)

    # Also compute S({0,1,4})/log_chi in the b0=0 pure state and with R traced out
    S_014_pure = von_neumann_entropy_bits(psi0, [0, 1, 4], chi, 10) / log_chi

    return {
        "contig_means": contig_means,
        "contig_starts0": contig_starts0,
        "s_14_ex": s_14_ex,
        "s_23_ex": s_23_ex,
        "s_14_mean": float(np.mean(s_14_all)),
        "s_23_mean": float(np.mean(s_23_all)),
        "s_014_pure": S_014_pure,
        "S_R_norm": S_R / log_chi,
        "S_A_norm": S_A / log_chi,
        "S_RA_norm": S_RA / log_chi,
        "I_RA_bits": I_RA,
        "I_frac": I_frac,
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261221)

    # --- (i) HaPPY [[5,1,3]] chi = 2 ---
    print("=== Running HaPPY [[5,1,3]] (chi=2) ===")
    T_happy = build_happy_513_tensor()  # (b, i0, i1, i2, i3, i4)
    # Center has b0 open, outer tiles have b_k projected onto |0>
    T_outer_happy = T_happy[0]  # shape (2,2,2,2,2)
    Psi_happy = contract_ring(T_happy, [T_outer_happy] * 5)
    # Check isometry property of central qubit map
    V_happy = Psi_happy.reshape(2, 1024)
    gram_happy = V_happy @ V_happy.conj().T
    print("HaPPY V V^dag (normalized by [0,0]):\n", np.round(gram_happy / gram_happy[0, 0], 6))
    res_happy = evaluate_model(Psi_happy, chi=2, max_contig_len=10, label="HaPPY chi=2")
    print(f"HaPPY s(1,4) [0]+[2,3,4,5] = {res_happy['s_14_ex']:.6f} (deficit = {5 - res_happy['s_14_ex']:.6f})")
    print(f"HaPPY s(2,3) [0,1]+[3,4,5] = {res_happy['s_23_ex']:.6f} (deficit = {5 - res_happy['s_23_ex']:.6f})")
    print(f"HaPPY s(1,4) all 10 shifts = {res_happy['s_14_mean']:.6f}")
    print(f"HaPPY s(2,3) all 10 shifts = {res_happy['s_23_mean']:.6f}")
    print(f"HaPPY I(R:{{0,1,4}}) = {res_happy['I_RA_bits']:.6f} bits, frac = {res_happy['I_frac']:.6f}")
    print(f"HaPPY S(R)={res_happy['S_R_norm']:.6f}, S(A)={res_happy['S_A_norm']:.6f}, S(RA)={res_happy['S_RA_norm']:.6f}")

    # Also check HaPPY with |0> vs |1> vs |+> on outer legs? Not needed unless (1,4) didn't give 4.000.
    # Let's check contiguous intervals
    print("HaPPY contiguous mean S(A)/log2(2):", {k: round(v, 4) for k, v in res_happy["contig_means"].items()})

    # --- (ii) RTN chi = 2 (M = 10 realizations) ---
    print("\n=== Running Haar-Random Tensor Network (chi=2, M=10) ===")
    M2 = 10
    rtn2_results = []
    for m in range(M2):
        C = sample_haar_tensor(rng, (2, 2, 2, 2, 2, 2))
        Ts = [sample_haar_tensor(rng, (2, 2, 2, 2, 2)) for _ in range(5)]
        Psi = contract_ring(C, Ts)
        r = evaluate_model(Psi, chi=2, max_contig_len=10)
        rtn2_results.append(r)
        print(f"  m={m:2d}: s14={r['s_14_ex']:.4f} s23={r['s_23_ex']:.4f} I_frac={r['I_frac']:.4f} S_R={r['S_R_norm']:.4f}")

    # --- (iii) RTN chi = 3 (M = 5 realizations) ---
    print("\n=== Running Haar-Random Tensor Network (chi=3, M=5) ===")
    M3 = 5
    rtn3_results = []
    for m in range(M3):
        tm = time.time()
        C = sample_haar_tensor(rng, (3, 3, 3, 3, 3, 3))
        Ts = [sample_haar_tensor(rng, (3, 3, 3, 3, 3)) for _ in range(5)]
        Psi = contract_ring(C, Ts)
        r = evaluate_model(Psi, chi=3, max_contig_len=5)
        rtn3_results.append(r)
        print(f"  m={m:2d} ({time.time()-tm:.2f}s): s14={r['s_14_ex']:.4f} s23={r['s_23_ex']:.4f} I_frac={r['I_frac']:.4f} S_R={r['S_R_norm']:.4f}")

    # --- Summary Tables ---
    def agg(res_list, key):
        vals = [r[key] for r in res_list]
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    print("\n" + "=" * 70)
    print("CONTIGUOUS INTERVAL ENTROPY S(A) / log2(chi)  (mean over 10 starting sites & M realizations)")
    print("=" * 70)
    print(f"{'|A|':>3} | {'|gamma_A|':>9} | {'HaPPY chi=2':>11} | {'RTN chi=2 (mean±sd)':>21} | {'RTN chi=3 (mean±sd)':>21}")
    print("-" * 75)
    for L in range(1, 11):
        g = min(L, 10 - L)
        h = res_happy["contig_means"][L]
        m2_vals = [r["contig_means"][L] for r in rtn2_results]
        s2 = f"{np.mean(m2_vals):.4f} ± {np.std(m2_vals, ddof=1):.4f}"
        if L <= 5:
            m3_vals = [r["contig_means"][L] for r in rtn3_results]
            s3 = f"{np.mean(m3_vals):.4f} ± {np.std(m3_vals, ddof=1):.4f}"
        else:
            s3 = "N/A (|A|>5)"
        print(f"{L:3d} | {g:9d} | {h:11.4f} | {s2:>21} | {s3:>21}")

    print("\n" + "=" * 70)
    print("ASYMMETRIC NON-CONTIGUOUS PAIRS  (|gamma_A| = 5)")
    print("=" * 70)
    for label, key in [
        ("(1,4) [0]+[2,3,4,5]", "s_14_ex"),
        ("(2,3) [0,1]+[3,4,5]", "s_23_ex"),
        ("(1,4) mean 10 shifts", "s_14_mean"),
        ("(2,3) mean 10 shifts", "s_23_mean"),
    ]:
        h = res_happy[key]
        m2, sd2 = agg(rtn2_results, key)
        m3, sd3 = agg(rtn3_results, key)
        print(f"{label:22s} | HaPPY: {h:.4f} (def {5-h:.4f}) | RTN2: {m2:.4f}±{sd2:.4f} (def {5-m2:.4f}) | RTN3: {m3:.4f}±{sd3:.4f} (def {5-m3:.4f})")

    print("\n" + "=" * 70)
    print("NON-CONTIGUOUS 3-SITE BULK LEAKAGE  A = {0, 1, 4}")
    print("=" * 70)
    for label, key in [
        ("S(R)/log2(chi)", "S_R_norm"),
        ("S({0,1,4})/log2(chi)", "S_A_norm"),
        ("S(R,{0,1,4})/log2(chi)", "S_RA_norm"),
        ("I(R:{0,1,4}) bits", "I_RA_bits"),
        ("I(R:{0,1,4})/(2log2 chi)", "I_frac"),
    ]:
        h = res_happy[key]
        m2, sd2 = agg(rtn2_results, key)
        m3, sd3 = agg(rtn3_results, key)
        print(f"{label:25s} | HaPPY: {h:.6f} | RTN2: {m2:.6f}±{sd2:.6f} | RTN3: {m3:.6f}±{sd3:.6f}")

    print(f"\nTotal runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
