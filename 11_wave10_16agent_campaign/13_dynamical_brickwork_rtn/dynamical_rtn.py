#!/usr/bin/env python3
"""
Dynamical 1+1D Haar-random brickwork unitary circuit (brick-wall RTN) simulation.
Probes:
  1. Dynamical Page curves & entanglement velocity v_E: S(A, d) in bits (log2)
  2. Dynamical emergence of holographic monogamy: I_3(A:B:C; d)
  3. Hayden-Preskill scrambling: I_c(R > A; d), I(R:A; d), d_scr, |A|_c(d)
"""

import time
import math
import json
import numpy as np


def haar_unitary_4(rng: np.random.Generator) -> np.ndarray:
    """Sample a 4x4 Haar-random unitary using Mezzadri's QR algorithm."""
    z = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diagonal(r)
    ph = diag / np.abs(diag)
    return q * ph[np.newaxis, :]


def apply_two_qubit_gate(psi: np.ndarray, u: np.ndarray, i: int, j: int, n_qubits: int) -> np.ndarray:
    """
    Apply a 4x4 unitary gate u to qubits (i, j) of an n_qubits pure statevector.
    psi has shape (2, 2, ..., 2) with n_qubits axes.
    """
    # Move axes i, j to the front (0, 1)
    perm = [i, j] + [k for k in range(n_qubits) if k != i and k != j]
    psi_t = np.transpose(psi, perm)
    rest = psi_t.shape[2:]
    mat = psi_t.reshape(4, -1)
    mat_new = u @ mat
    psi_new = mat_new.reshape((2, 2) + rest)
    # Invert permutation
    inv_perm = np.argsort(perm)
    return np.transpose(psi_new, inv_perm)


def von_neumann_entropy_bits(psi: np.ndarray, subsystem: list[int], n_qubits: int) -> float:
    """
    Exact von Neumann entropy S(subsystem) in bits (log2) using SVD of the bipartition matrix.
    Uses pure-state complementarity S(X) = S(X^c) to always decompose on the smaller side.
    """
    sub = list(subsystem)
    k = len(sub)
    if k == 0 or k == n_qubits:
        return 0.0
    sub_set = set(sub)
    comp = [q for q in range(n_qubits) if q not in sub_set]
    if k > len(comp):
        sub, comp = comp, sub
        k = len(sub)
    perm = sub + comp
    dim_a = 1 << k
    dim_b = 1 << (n_qubits - k)
    mat = np.transpose(psi, perm).reshape(dim_a, dim_b)
    # Using eigvalsh on the smaller Hermitian matrix mat @ mat.conj().T is much faster
    # for large dim_b; SVD is exact even for tiny eigenvalues near 1e-15.
    if dim_a <= 32:
        sv = np.linalg.svd(mat, compute_uv=False)
        p = sv * sv
    else:
        rho = mat @ mat.conj().T
        p = np.linalg.eigvalsh(rho)
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))


def page_entropy_bits(d_a: int, d_b: int) -> float:
    """Exact Page formula for average von Neumann entropy (in bits) of a Haar-random pure state."""
    if d_a > d_b:
        d_a, d_b = d_b, d_a
    n_start = d_b + 1
    n_end = d_a * d_b
    ks = np.arange(n_start, n_end + 1, dtype=np.float64)
    h_diff = float(np.sum(1.0 / ks))
    return (h_diff - (d_a - 1.0) / (2.0 * d_b)) / math.log(2.0)


def contiguous_interval(start: int, length: int, L: int) -> list[int]:
    return [(start + offset) % L for offset in range(length)]


def run_simulation(L: int, M: int, max_depth: int = 10, seed: int = 42, avg_all_starts: bool = True) -> dict:
    """
    Simulate M realizations of a 1+1D Haar-random brickwork circuit on L boundary qubits
    plus 1 reference qubit R (index L) maximally entangled with site 0 at d=0.
    Periodic boundary conditions on the L boundary qubits.
    Odd depth d=1,3,5,... applies gates on (0,1),(2,3),...,(L-2,L-1).
    Even depth d=2,4,6,... applies gates on (1,2),(3,4),...,(L-1,0).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_qubits = L + 1
    R_idx = L
    half_L = L // 2

    if L == 8:
        p_sizes = (2, 2, 2, 2)
    elif L == 10:
        p_sizes = (2, 2, 3, 3)
    elif L == 12:
        p_sizes = (3, 3, 3, 3)
    else:
        raise ValueError(f"Unsupported L={L}")

    sA, sB, sC, sD = p_sizes
    part_A = list(range(0, sA))
    part_B = list(range(sA, sA + sB))
    part_C = list(range(sA + sB, sA + sB + sC))
    part_AB = part_A + part_B
    part_AC = part_A + part_C
    part_BC = part_B + part_C
    part_ABC = part_A + part_B + part_C

    S_avg = np.zeros((M, max_depth + 1, half_L))
    S_far = np.zeros((M, max_depth + 1, half_L))
    S_near = np.zeros((M, max_depth + 1, half_L))
    I3_vals = np.zeros((M, max_depth + 1))
    Ic_far = np.zeros((M, max_depth + 1, L))
    Ic_near = np.zeros((M, max_depth + 1, L))
    Ic_avg = np.zeros((M, max_depth + 1, L))

    def far_interval(length: int) -> list[int]:
        start = half_L - (length // 2)
        if start <= 0 and length < L:
            start = 1
        return contiguous_interval(start, length, L)

    def near_interval(length: int) -> list[int]:
        start = (L - (length - 1) // 2) % L
        return contiguous_interval(start, length, L)

    for m in range(M):
        psi = np.zeros((2,) * n_qubits, dtype=np.complex128)
        idx0 = [0] * n_qubits
        idx1 = [0] * n_qubits
        idx1[0] = 1
        idx1[R_idx] = 1
        psi[tuple(idx0)] = 1.0 / math.sqrt(2.0)
        psi[tuple(idx1)] = 1.0 / math.sqrt(2.0)

        for d in range(max_depth + 1):
            if d > 0:
                offset = 0 if (d % 2 == 1) else 1
                for p in range(offset, L, 2):
                    q1, q2 = p, (p + 1) % L
                    u = haar_unitary_4(rng)
                    psi = apply_two_qubit_gate(psi, u, q1, q2, n_qubits)

            cache = {}

            def get_S(sub: list[int]) -> float:
                key = tuple(sorted(sub))
                if key not in cache:
                    cache[key] = von_neumann_entropy_bits(psi, list(key), n_qubits)
                return cache[key]

            for length in range(1, L + 1):
                if length == L:
                    s_mean = 1.0
                    ic_mean = 1.0
                    ic_f = 1.0
                    ic_n = 1.0
                    sf = 1.0
                    sn = 1.0
                else:
                    sub_f = far_interval(length)
                    sf = get_S(sub_f)
                    sf_r = get_S(sub_f + [R_idx])
                    ic_f = sf - sf_r

                    sub_n = near_interval(length)
                    sn = get_S(sub_n)
                    sn_r = get_S(sub_n + [R_idx])
                    ic_n = sn - sn_r

                    if avg_all_starts:
                        s_list = []
                        ic_list = []
                        for st in range(L):
                            sub = contiguous_interval(st, length, L)
                            sa = get_S(sub)
                            sar = get_S(sub + [R_idx])
                            s_list.append(sa)
                            ic_list.append(sa - sar)
                        s_mean = float(np.mean(s_list))
                        ic_mean = float(np.mean(ic_list))
                    else:
                        # Average over the two canonical intervals (near + far) when skipping full scan
                        s_mean = 0.5 * (sf + sn)
                        ic_mean = 0.5 * (ic_f + ic_n)

                Ic_avg[m, d, length - 1] = ic_mean
                Ic_far[m, d, length - 1] = ic_f
                Ic_near[m, d, length - 1] = ic_n

                if length <= half_L:
                    S_avg[m, d, length - 1] = s_mean
                    S_far[m, d, length - 1] = sf
                    S_near[m, d, length - 1] = sn

            sA_v = get_S(part_A)
            sB_v = get_S(part_B)
            sC_v = get_S(part_C)
            sAB_v = get_S(part_AB)
            sAC_v = get_S(part_AC)
            sBC_v = get_S(part_BC)
            sABC_v = get_S(part_ABC)
            I3_vals[m, d] = (sA_v + sB_v + sC_v) - (sAB_v + sAC_v + sBC_v) + sABC_v

    elapsed = time.time() - t0

    def stats(arr: np.ndarray):
        mean = np.mean(arr, axis=0)
        se = np.std(arr, axis=0, ddof=1) / math.sqrt(M)
        return mean.tolist(), se.tolist()

    s_avg_m, s_avg_se = stats(S_avg)
    s_far_m, s_far_se = stats(S_far)
    s_near_m, s_near_se = stats(S_near)
    i3_m, i3_se = stats(I3_vals)
    ic_far_m, ic_far_se = stats(Ic_far)
    ic_near_m, ic_near_se = stats(Ic_near)
    ic_avg_m, ic_avg_se = stats(Ic_avg)

    # Exact Page values for L+1 qubits
    page_L1 = [page_entropy_bits(1 << length, 1 << (L + 1 - length)) for length in range(1, half_L + 1)]
    page_L0 = [page_entropy_bits(1 << length, 1 << (L - length)) for length in range(1, half_L + 1)]

    # Theoretical Page limit for I_3(A:B:C) with R included
    page_sA = page_entropy_bits(1 << sA, 1 << (L + 1 - sA))
    page_sB = page_entropy_bits(1 << sB, 1 << (L + 1 - sB))
    page_sC = page_entropy_bits(1 << sC, 1 << (L + 1 - sC))
    page_sAB = page_entropy_bits(1 << (sA + sB), 1 << (L + 1 - sA - sB))
    page_sAC = page_entropy_bits(1 << (sA + sC), 1 << (L + 1 - sA - sC))
    page_sBC = page_entropy_bits(1 << (sB + sC), 1 << (L + 1 - sB - sC))
    page_sABC = page_entropy_bits(1 << (sA + sB + sC), 1 << (L + 1 - sA - sB - sC))
    page_I3_L1 = (page_sA + page_sB + page_sC) - (page_sAB + page_sAC + page_sBC) + page_sABC

    # Theoretical Page limit for I_c(R > A)
    page_Ic = [
        page_entropy_bits(1 << length, 1 << (L + 1 - length))
        - page_entropy_bits(1 << (length + 1), 1 << (L - length))
        for length in range(1, L + 1)
    ]

    # Estimate entanglement velocity v_E from S_far(L//2, d)
    # Note: for PBC, interval A has 2 boundary cuts, so dS/dd = 2 * v_E
    s_half_far = np.array(s_far_m)[:, -1]
    # Fit linear slope over d in [1, 2, ..., d_fit_end] before saturation (~80% of Page)
    sat_target = page_L1[-1]
    d_fit = [d for d in range(1, max_depth + 1) if s_half_far[d] < 0.85 * sat_target]
    if len(d_fit) < 2:
        d_fit = [1, 2]
    slope_total, intercept = np.polyfit(d_fit, s_half_far[d_fit], 1)
    v_E = slope_total / 2.0  # per boundary cut per layer

    # Also compute dynamical threshold |A|_c(d) where Ic_far crosses 0 (linear interpolation)
    Ac_of_d = []
    for d in range(max_depth + 1):
        vals = ic_far_m[d]
        crossed = None
        for idx in range(len(vals) - 1):
            if vals[idx] <= 0.0 <= vals[idx + 1]:
                denom = vals[idx + 1] - vals[idx]
                frac = (0.0 - vals[idx]) / denom if abs(denom) > 1e-12 else 0.0
                crossed = (idx + 1) + frac
                break
        if crossed is None:
            if vals[0] > 0:
                crossed = 1.0
            else:
                crossed = float(L)
        Ac_of_d.append(crossed)

    # Scrambling depth d_scr metrics:
    # (a) First depth where Ic_far(|A| = L//2 + 1) > 0
    # (b) First depth where |Ic_near(L//2) - Ic_far(L//2)| < 0.1
    # (c) First depth where Ic_far(|A| = L//2 + 1) >= 0.9 * page_Ic[L//2]
    idx_hp = half_L  # length = half_L + 1
    d_scr_cross = next((d for d in range(max_depth + 1) if ic_far_m[d][idx_hp] > 0.0), None)
    d_scr_mix = next((d for d in range(max_depth + 1) if abs(ic_near_m[d][half_L - 1] - ic_far_m[d][half_L - 1]) < 0.1), None)
    d_scr_90 = next((d for d in range(max_depth + 1) if ic_far_m[d][idx_hp] >= 0.9 * page_Ic[idx_hp]), None)

    return {
        "L": L,
        "M": M,
        "max_depth": max_depth,
        "elapsed_s": elapsed,
        "partition_sizes": p_sizes,
        "S_avg_mean": s_avg_m,
        "S_avg_se": s_avg_se,
        "S_far_mean": s_far_m,
        "S_far_se": s_far_se,
        "S_near_mean": s_near_m,
        "S_near_se": s_near_se,
        "page_L1": page_L1,
        "page_L0": page_L0,
        "I3_mean": i3_m,
        "I3_se": i3_se,
        "page_I3_L1": page_I3_L1,
        "Ic_far_mean": ic_far_m,
        "Ic_far_se": ic_far_se,
        "Ic_near_mean": ic_near_m,
        "Ic_near_se": ic_near_se,
        "Ic_avg_mean": ic_avg_m,
        "Ic_avg_se": ic_avg_se,
        "page_Ic": page_Ic,
        "v_E_fit_depths": d_fit,
        "slope_total_2vE": float(slope_total),
        "v_E_per_cut": float(v_E),
        "Ac_of_d": Ac_of_d,
        "d_scr_cross": d_scr_cross,
        "d_scr_mix_0p1": d_scr_mix,
        "d_scr_90pct": d_scr_90,
    }


def main():
    results = {}
    configs = [
        (8, 40, 10, 101, True),
        (10, 30, 10, 202, True),
        (12, 20, 10, 303, False),
    ]
    for L, M, max_depth, seed, avg_all in configs:
        print(f"Running L={L}, M={M}, d=0..{max_depth}, avg_all_starts={avg_all}...", flush=True)
        res = run_simulation(L=L, M=M, max_depth=max_depth, seed=seed, avg_all_starts=avg_all)
        res["avg_all_starts"] = avg_all
        results[str(L)] = res
        print(f"  Done in {res['elapsed_s']:.2f}s | v_E = {res['v_E_per_cut']:.4f} bits/layer/cut | "
              f"S_far(L/2, 10) = {res['S_far_mean'][-1][-1]:.4f} (Page L+1: {res['page_L1'][-1]:.4f}) | "
              f"I3(10) = {res['I3_mean'][-1]:.4f} (Page: {res['page_I3_L1']:.4f})", flush=True)

    with open("/working_dir/c_cb23ef211f078f72/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results.json successfully.", flush=True)


if __name__ == "__main__":
    main()
