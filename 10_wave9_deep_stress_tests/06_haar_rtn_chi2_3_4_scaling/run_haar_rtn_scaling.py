import json
import time
import numpy as np

def haar_tensor(shape, rng, dtype):
    real = rng.standard_normal(shape)
    imag = rng.standard_normal(shape)
    t = real + 1j * imag
    t /= np.linalg.norm(t)
    return t.astype(dtype, copy=False)

def build_1plus5_state(chi, rng, dtype):
    """
    1+5 closed hyperbolic ring with N_bdy = 10 and central bulk leg R open.
    Central tensor C: (R, e0, e1, e2, e3, e4) -> shape (chi,)*6
    Ring tensors T_i (i=0..4): (e_i, left_i, right_i, b_{2i}, b_{2i+1}) -> shape (chi,)*5
      right_i connects to left_{i+1 mod 5}.
    Returns state psi of shape (chi,)*11 with axes (R, b0, b1, ..., b9).
    """
    C = haar_tensor((chi,) * 6, rng, dtype)
    T = [haar_tensor((chi,) * 5, rng, dtype) for _ in range(5)]

    psi = np.tensordot(C, T[0], axes=([1], [0]))
    psi = np.tensordot(psi, T[1], axes=([1, 6], [0, 1]))
    psi = np.tensordot(psi, T[2], axes=([1, 7], [0, 1]))
    psi = np.tensordot(psi, T[3], axes=([1, 8], [0, 1]))
    psi = np.tensordot(psi, T[4], axes=([1, 9, 2], [0, 1, 2]))
    psi /= np.linalg.norm(psi)
    return psi

def entropy_chi(psi, axes_A, chi):
    """Exact von Neumann entropy S(A) / log2(chi) via smaller Gram matrix eigvalsh."""
    n = psi.ndim
    axes_A = list(axes_A)
    axes_B = [i for i in range(n) if i not in axes_A]
    dA = chi ** len(axes_A)
    dB = chi ** len(axes_B)
    if dA <= dB:
        order = axes_A + axes_B
        rows, cols = dA, dB
    else:
        order = axes_B + axes_A
        rows, cols = dB, dA

    if order == list(range(n)):
        mat = psi.reshape(rows, cols)
    else:
        mat = np.transpose(psi, order).reshape(rows, cols)

    gram = mat @ mat.conj().T
    evals = np.linalg.eigvalsh(gram)
    p = np.maximum(evals, 0.0)
    p = p[p > 1e-15]
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)) / np.log2(chi))

def fit_power_law(chis, vals):
    """Fit y = c * chi^(-alpha) using OLS on log(y) vs log(chi)."""
    x = np.log(np.asarray(chis, dtype=np.float64))
    y = np.log(np.asarray(vals, dtype=np.float64))
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(-slope), float(np.exp(intercept)), float(r2)

def main():
    configs = [
        (2, 10, np.complex128, 20260902),
        (3, 6,  np.complex128, 20260903),
        (4, 5,  np.complex64,  20260904),
    ]

    # Boundary site subsets (0..9 -> axis index is site+1)
    contig_sets = {k: list(range(k)) for k in range(1, 7)}
    min_cuts_contig = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 5}
    pair_14 = [0, 2, 3, 4, 5]     # (1,4), min_cut = 5
    pair_23 = [0, 1, 3, 4, 5]     # (2,3), min_cut = 5
    leak_set = [0, 1, 4]          # 3-site leakage {0,1,4}

    t_global = time.time()
    all_results = {}

    for chi, M, dtype, seed in configs:
        print(f"\n=== Running chi={chi}, M={M}, dtype={dtype.__name__} ===")
        rng = np.random.default_rng(seed)
        t_chi = time.time()

        rec = {
            "S_R": [],
            "contig": {k: [] for k in range(1, 7)},
            "pair_14_S": [],
            "pair_14_def": [],
            "pair_23_S": [],
            "pair_23_def": [],
            "leak_014": [],
            "ewr": {4: [], 5: [], 6: []},
        }

        for m in range(M):
            tm = time.time()
            psi = build_1plus5_state(chi, rng, dtype)

            S_R = entropy_chi(psi, [0], chi)
            rec["S_R"].append(S_R)

            # Contiguous |A| = 1..6
            S_contig = {}
            for k in range(1, 7):
                axes = [i + 1 for i in contig_sets[k]]
                s_val = entropy_chi(psi, axes, chi)
                rec["contig"][k].append(s_val)
                S_contig[k] = s_val

            # Non-contiguous (1,4) and (2,3)
            s_14 = entropy_chi(psi, [i + 1 for i in pair_14], chi)
            rec["pair_14_S"].append(s_14)
            rec["pair_14_def"].append(5.0 - s_14)

            s_23 = entropy_chi(psi, [i + 1 for i in pair_23], chi)
            rec["pair_23_S"].append(s_23)
            rec["pair_23_def"].append(5.0 - s_23)

            # 3-site bulk leakage I(R:{0,1,4}) / (2 log2 chi)
            axes_leak = [i + 1 for i in leak_set]
            S_leak = entropy_chi(psi, axes_leak, chi)
            S_R_leak = entropy_chi(psi, [0] + axes_leak, chi)
            mi_leak = 0.5 * (S_R + S_leak - S_R_leak)
            rec["leak_014"].append(mi_leak)

            # EWR I(R:A) / (2 log2 chi) for contiguous |A| = 4, 5, 6
            for k in [4, 5, 6]:
                axes_k = [i + 1 for i in contig_sets[k]]
                S_R_k = entropy_chi(psi, [0] + axes_k, chi)
                mi_k = 0.5 * (S_R + S_contig[k] - S_R_k)
                rec["ewr"][k].append(mi_k)

            print(f"  realization {m+1}/{M} done in {time.time()-tm:.2f}s "
                  f"(S_R={S_R:.4f}, d14={5-s_14:.4f}, d23={5-s_23:.4f}, leak={mi_leak:.4f}, "
                  f"ewr=[{rec['ewr'][4][-1]:.4f}, {rec['ewr'][5][-1]:.4f}, {rec['ewr'][6][-1]:.4f}])")

        elapsed_chi = time.time() - t_chi

        def stats(arr):
            a = np.asarray(arr, dtype=np.float64)
            return {
                "mean": float(np.mean(a)),
                "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
                "min": float(np.min(a)),
                "max": float(np.max(a)),
            }

        all_results[str(chi)] = {
            "chi": chi,
            "M": M,
            "dtype": dtype.__name__,
            "elapsed_s": float(elapsed_chi),
            "S_R": stats(rec["S_R"]),
            "contig": {str(k): stats(rec["contig"][k]) for k in range(1, 7)},
            "contig_deficit": {
                str(k): stats([min_cuts_contig[k] - v for v in rec["contig"][k]])
                for k in range(1, 7)
            },
            "pair_14_S": stats(rec["pair_14_S"]),
            "pair_14_def": stats(rec["pair_14_def"]),
            "pair_23_S": stats(rec["pair_23_S"]),
            "pair_23_def": stats(rec["pair_23_def"]),
            "leak_014": stats(rec["leak_014"]),
            "ewr": {str(k): stats(rec["ewr"][k]) for k in [4, 5, 6]},
        }
        print(f"Finished chi={chi} in {elapsed_chi:.2f}s")

    total_elapsed = time.time() - t_global

    # Scaling law fits across chi = 2, 3, 4
    chis = [2, 3, 4]
    def14 = [all_results[str(c)]["pair_14_def"]["mean"] for c in chis]
    def23 = [all_results[str(c)]["pair_23_def"]["mean"] for c in chis]
    leak  = [all_results[str(c)]["leak_014"]["mean"] for c in chis]
    cdef4 = [all_results[str(c)]["contig_deficit"]["4"]["mean"] for c in chis]
    cdef5 = [all_results[str(c)]["contig_deficit"]["5"]["mean"] for c in chis]

    # Theoretical curves normalized to chi=2 for comparison
    hnqtwy_1 = [1.0 / (c * np.log(c)) for c in chis]
    hnqtwy_2 = [1.0 / (c ** 2) for c in chis]
    alpha_hnqtwy_1, _, r2_hnqtwy_1 = fit_power_law(chis, hnqtwy_1)

    fits = {
        "pair_14_def": dict(zip(["exponent", "prefactor", "r2"], fit_power_law(chis, def14))),
        "pair_23_def": dict(zip(["exponent", "prefactor", "r2"], fit_power_law(chis, def23))),
        "leak_014":    dict(zip(["exponent", "prefactor", "r2"], fit_power_law(chis, leak))),
        "contig_4_def": dict(zip(["exponent", "prefactor", "r2"], fit_power_law(chis, cdef4))),
        "contig_5_def": dict(zip(["exponent", "prefactor", "r2"], fit_power_law(chis, cdef5))),
        "ref_1_over_chi_ln_chi_eff_exp": alpha_hnqtwy_1,
        "ref_1_over_chi_ln_chi_r2": r2_hnqtwy_1,
        "ref_1_over_chi2_exp": 2.0,
    }

    output = {
        "total_elapsed_s": float(total_elapsed),
        "results": all_results,
        "fits": fits,
    }
    with open("results.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n=== ALL DONE in {total_elapsed:.2f}s ===")
    print("\n--- Scaling Law Fits (chi = 2, 3, 4) ---")
    for name, val in fits.items():
        if isinstance(val, dict):
            print(f"  {name:14s}: exp={val['exponent']:.4f}, prefactor={val['prefactor']:.4f}, R2={val['r2']:.5f}")
    print(f"  ref 1/(chi ln chi): eff_exp={alpha_hnqtwy_1:.4f} (R2={r2_hnqtwy_1:.5f})")
    print(f"  ref 1/chi^2       : exp=2.0000")

if __name__ == "__main__":
    main()
