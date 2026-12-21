import time
import numpy as np

def haar_tensor(shape, rng, dtype=np.complex128):
    real = rng.standard_normal(shape).astype(np.float64)
    imag = rng.standard_normal(shape).astype(np.float64)
    t = real + 1j * imag
    t /= np.linalg.norm(t)
    return t.astype(dtype, copy=False)

def build_1plus5_state(chi, rng, dtype=np.complex128):
    """
    1+5 closed hyperbolic ring with N_bdy = 10 and central bulk leg R open.
    Central tensor C: (R, e0, e1, e2, e3, e4) -> shape (chi,)*6
    Ring tensors T_i (i=0..4): (e_i, left_i, right_i, b_{2i}, b_{2i+1}) -> shape (chi,)*5
      right_i connects to left_{i+1 mod 5}.
    Returns state psi of shape (chi,)*11 with axes (R, b0, b1, ..., b9).
    """
    C = haar_tensor((chi,)*6, rng, dtype)
    T = [haar_tensor((chi,)*5, rng, dtype) for _ in range(5)]

    psi = np.tensordot(C, T[0], axes=([1], [0]))
    psi = np.tensordot(psi, T[1], axes=([1, 6], [0, 1]))
    psi = np.tensordot(psi, T[2], axes=([1, 7], [0, 1]))
    psi = np.tensordot(psi, T[3], axes=([1, 8], [0, 1]))
    psi = np.tensordot(psi, T[4], axes=([1, 9, 2], [0, 1, 2]))
    psi /= np.linalg.norm(psi)
    return psi

def entropy_from_eigh_or_svd(psi, axes_A, chi, use_eigh=True):
    n = psi.ndim
    axes_A = list(axes_A)
    axes_B = [i for i in range(n) if i not in axes_A]
    dA = chi ** len(axes_A)
    dB = chi ** len(axes_B)
    if dA <= dB:
        mat = np.transpose(psi, axes_A + axes_B).reshape(dA, dB)
    else:
        mat = np.transpose(psi, axes_B + axes_A).reshape(dB, dA)

    if use_eigh:
        # Gram matrix of smaller dimension
        gram = mat @ mat.conj().T
        # Force exact Hermiticity
        evals = np.linalg.eigvalsh(gram)
        p = np.maximum(evals, 0.0)
        p = p[p > 1e-15]
    else:
        s = np.linalg.svd(mat, compute_uv=False)
        p = s * s
        p = p[p > 1e-30]
    p = p / p.sum()
    S_bits = -np.sum(p * np.log2(p))
    return float(S_bits / np.log2(chi))

def exact_min_cut(bdy_A, include_R_in_B=True):
    """
    Exact min-cut on the 1+5 graph between boundary subset bdy_A and complement.
    Internal vertices: 0=center C, 1..5=ring r0..r4.
    Boundary leg b_{2i}, b_{2i+1} attached to ring vertex i+1.
    Reference leg R attached to center vertex 0.
    If include_R_in_B=True, R is considered part of B (complement of A),
    so putting center 0 in W(A) costs +1 for cutting R.
    """
    set_A = set(bdy_A)
    # Edges between internal vertices
    edges = []
    for i in range(5):
        edges.append((0, i + 1)) # center to ring
        edges.append((i + 1, ((i + 1) % 5) + 1)) # ring to ring

    best = 999
    for mask in range(1 << 6):
        in_A = [(mask >> v) & 1 for v in range(6)]
        cut = 0
        # internal edges
        for u, v in edges:
            if in_A[u] != in_A[v]:
                cut += 1
        # boundary edges
        for i in range(5):
            for b in (2 * i, 2 * i + 1):
                b_in_A = 1 if b in set_A else 0
                if in_A[i + 1] != b_in_A:
                    cut += 1
        # reference leg R attached to center 0
        if include_R_in_B and in_A[0] == 1:
            cut += 1
        if cut < best:
            best = cut
    return best

if __name__ == "__main__":
    # Verify min-cuts for all configurations
    print("=== Exact Min-Cuts on 1+5 Ring ===")
    for k in range(1, 7):
        bdy = list(range(k))
        print(f"Contiguous |A|={k}: {bdy} -> min_cut(R in B)={exact_min_cut(bdy, True)}, min_cut(R free)={exact_min_cut(bdy, False)}")

    print("\n=== Non-contiguous (1,4) and (2,3) representative cuts ===")
    noncontig = {
        "(1,4)_a [0]+[2,3,4,5]": [0, 2, 3, 4, 5],
        "(1,4)_b [0]+[3,4,5,6]": [0, 3, 4, 5, 6],
        "(2,3)_a [0,1]+[3,4,5]": [0, 1, 3, 4, 5],
        "(2,3)_b [0,1]+[4,5,6]": [0, 1, 4, 5, 6],
        "leakage {0,1,4}": [0, 1, 4],
    }
    for name, bdy in noncontig.items():
        print(f"{name}: min_cut(R in B)={exact_min_cut(bdy, True)}, min_cut(R free)={exact_min_cut(bdy, False)}")

    # Benchmark eigh vs svd at chi=4
    print("\n=== Benchmarking chi=4 build + entropy (complex128) ===")
    rng = np.random.default_rng(123)
    t0 = time.time()
    psi = build_1plus5_state(4, rng, dtype=np.complex128)
    print(f"Build chi=4 (complex128): {time.time()-t0:.3f}s, size={psi.nbytes/1e6:.1f} MB")

    test_axes = [1, 2, 3, 4, 5] # |A|=5 -> 1024 x 4096
    t0 = time.time()
    s_eigh = entropy_from_eigh_or_svd(psi, test_axes, 4, use_eigh=True)
    t_eigh = time.time() - t0
    t0 = time.time()
    s_svd = entropy_from_eigh_or_svd(psi, test_axes, 4, use_eigh=False)
    t_svd = time.time() - t0
    print(f"|A|=5 (1024x4096): eigh={s_eigh:.8f} ({t_eigh:.3f}s), svd={s_svd:.8f} ({t_svd:.3f}s), diff={abs(s_eigh-s_svd):.2e}")

    test_axes_6 = [0, 1, 2, 3, 4, 5] # |R+A|=6 -> 4096 x 1024 -> transposed to 1024x4096!
    t0 = time.time()
    s6_eigh = entropy_from_eigh_or_svd(psi, test_axes_6, 4, use_eigh=True)
    t6_eigh = time.time() - t0
    print(f"|R+A|=6 (1024x4096): eigh={s6_eigh:.8f} ({t6_eigh:.3f}s)")
