"""
Wave 21 Agent 4: High-M=80 Single-Tau=2.40 Exact-Geodesic 4D Schwarzschild Weyl Confirmation.

Runs fresh independent pairs (default m=40..79, disjoint from Wave 19's m=0..39)
at N=5000, tau=2.40 (M/rho0=0.40) reusing the verified Wave 18/19 exact null-geodesic
lookup table `/working_dir/c_f49a150c5937693e/schwarzschild_exact_table.npz`.

Also extracts BD4 interval counts (N1, N2, N3, N4) for free from the already-computed
float32 BLAS C^2 matrix, enabling direct Ricci-vs-Weyl comparison on the exact same
N=5000 Schwarzschild diamonds.
"""

import argparse
import json
import os
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, "/working_dir/c_f49a150c5937693e")
from run_wave19_weyl_detector import (
    FastExactSchwarzschild,
    sample_minkowski_diamond,
    build_minkowski_causal_matrix,
)


def compute_observables_with_bd4(C, use_linop=True):
    """
    Pure intrinsic causal-set observables from strictly upper-triangular C (uint8):
      - Wave 19 exact: n_links, r_global, a_mid, spec_sym_l1_l3, spec_past_l1_l3
      - BD4 interval counts: n_1 (links), n_2 (|I|=1), n_3 (|I|=2), n_4 (|I|=3)
      - Global normalized BD4 action: s_bd4 = (N - n_1 + 9*n_2 - 16*n_3 + 8*n_4) / N
      - Top 4 eigenvalues of L+L^T and L^T L for eigenvalue-splitting diagnostics
    """
    N = C.shape[0]
    v_past = C.sum(axis=0)
    v_fut = C.sum(axis=1)
    r_total = float(v_fut.sum())
    r_global = 2.0 * r_total / (N * (N - 1))
    is_past_half = (v_past <= v_fut)

    Cf = C.astype(np.float32)
    C2 = Cf @ Cf
    del Cf

    is_causal = C > 0
    L_bin = is_causal & (C2 == 0)
    n_1 = float(L_bin.sum())
    n_2 = float((is_causal & (C2 == 1)).sum())
    n_3 = float((is_causal & (C2 == 2)).sum())
    n_4 = float((is_causal & (C2 == 3)).sum())
    del C2, is_causal

    s_bd4 = (N - n_1 + 9.0 * n_2 - 16.0 * n_3 + 8.0 * n_4) / N
    a_mid = float(L_bin[np.ix_(is_past_half, ~is_past_half)].sum())

    L_sp = csr_matrix(L_bin, dtype=np.float64)
    del L_bin

    A_sym = L_sp + L_sp.T
    evals_sym = eigsh(A_sym, k=4, which="LA", return_eigenvectors=False, tol=1e-3)
    evals_sym = np.sort(evals_sym)[::-1]
    spec_sym_l1_l3 = float(np.log(max(evals_sym[0], 1e-9) / max(evals_sym[2], 1e-9)))
    del A_sym

    if use_linop:
        L_T = L_sp.T.tocsr()
        def matvec(v):
            return L_T @ (L_sp @ v)
        A_past = LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    else:
        A_past = L_sp.T @ L_sp

    evals_past = eigsh(A_past, k=4, which="LA", return_eigenvectors=False, tol=1e-3)
    evals_past = np.sort(evals_past)[::-1]
    spec_past_l1_l3 = float(np.log(max(evals_past[0], 1e-9) / max(evals_past[2], 1e-9)))

    return {
        "n_links": n_1,
        "r_global": r_global,
        "a_mid": a_mid,
        "spec_sym_l1_l3": spec_sym_l1_l3,
        "spec_past_l1_l3": spec_past_l1_l3,
        "n_1": n_1,
        "n_2": n_2,
        "n_3": n_3,
        "n_4": n_4,
        "s_bd4": float(s_bd4),
        "evals_sym": [float(x) for x in evals_sym[:4]],
        "evals_past": [float(x) for x in evals_past[:4]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=2.40)
    ap.add_argument("--N", type=int, default=5000)
    ap.add_argument("--m-start", type=int, default=40)
    ap.add_argument("--m-end", type=int, default=80)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--ckpt", type=str, required=True)
    args = ap.parse_args()

    solver = FastExactSchwarzschild()
    bounds = solver.diamond_bounds(args.tau)

    done = {}
    if os.path.exists(args.ckpt):
        with open(args.ckpt, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[int(rec["m"])] = rec

    t0 = time.time()
    n_ran = 0
    print(
        f"START Wave21 tau={args.tau:.2f}, N={args.N}, range=[{args.m_start},{args.m_end}), "
        f"already_done={len(done)}, ckpt={args.ckpt}",
        flush=True,
    )
    with open(args.ckpt, "a") as ckpt_f:
        for m in range(args.m_start, args.m_end):
            if m in done:
                continue
            # Exact same deterministic seed scheme as Wave 19, disjoint m index
            seed = 20261900 + int(round(args.tau * 100)) * 1000 + m + args.seed_offset
            rng = np.random.default_rng(seed)

            pts_s = solver.sample_schwarzschild_diamond(args.tau, args.N, rng, bounds=bounds)
            C_ex = solver.build_exact_causal_matrix(pts_s)
            o_ex = compute_observables_with_bd4(C_ex, use_linop=True)
            del C_ex, pts_s

            pts_m = sample_minkowski_diamond(args.tau, args.N, rng)
            C_m = build_minkowski_causal_matrix(pts_m)
            o_mk = compute_observables_with_bd4(C_m, use_linop=True)
            del C_m, pts_m

            rec = {"m": m, "seed": seed, "exact": o_ex, "minkowski": o_mk}
            done[m] = rec
            ckpt_f.write(json.dumps(rec) + "\n")
            ckpt_f.flush()
            n_ran += 1

            if n_ran % 2 == 0 or m == args.m_end - 1:
                el = time.time() - t0
                rate = el / max(n_ran, 1)
                rem = sum(1 for k in range(m + 1, args.m_end) if k not in done)
                print(
                    f"  [m={m}] done={n_ran}/{args.m_end - args.m_start} "
                    f"({el:.1f}s, {rate:.2f}s/pair, ETA {rate*rem:.1f}s) "
                    f"sym={o_ex['spec_sym_l1_l3']:.4f}/{o_mk['spec_sym_l1_l3']:.4f} "
                    f"past={o_ex['spec_past_l1_l3']:.4f}/{o_mk['spec_past_l1_l3']:.4f} "
                    f"s_bd4={o_ex['s_bd4']:.3f}/{o_mk['s_bd4']:.3f}",
                    flush=True,
                )

    print(f"DONE range=[{args.m_start},{args.m_end}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
