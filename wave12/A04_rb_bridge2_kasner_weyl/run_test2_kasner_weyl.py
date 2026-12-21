"""
Wave 12 Agent 4 — Test 2: Strong-Curvature Anisotropic Kasner Weyl Threshold
Vacuum Kasner (p1=-1/3, p2=p3=2/3, R=0, R_ab=0, K=64/(27*t^4))
  in high-curvature window t in [0.25, 1.25] (K(0.25) = 606.81)
  vs volume-matched 4D Minkowski (t in [0, 1.0])
Parameters: N_exp = 3500, M = 20 realizations per geometry.
Measures Myrheim-Meyer delta d_MM(tau) across proper-time bins and fits
  delta d_MM(tau) = c_2 * tau^2 + c_4 * tau^4 (weighted least squares),
testing:
  (a) O(tau^2) Ricci purity (H0: c_2 = 0)
  (b) O(tau^4 K) Weyl shift detectability (H0: c_4 = 0)
"""
import time
import json
import numpy as np
from scipy import stats
from scipy.special import gamma
from scipy.optimize import brentq


def f_mm(d):
    """Exact Myrheim-Meyer ordering fraction f = E[R] / C(n, 2) in d dimensions."""
    return gamma(d + 1.0) * gamma(0.5 * d) / (2.0 * gamma(1.5 * d))


def invert_f_mm(f_val):
    """Invert f_MM(d) = f_val for d in [1.5, 10.0]."""
    if f_val <= 1e-6 or f_val >= 0.99:
        return np.nan
    try:
        return brentq(lambda d: f_mm(d) - f_val, 1.5, 10.0)
    except ValueError:
        return np.nan


def build_causal_mink_f32(t, x, y, z):
    N = len(t)
    t32 = t.astype(np.float32)
    x32 = x.astype(np.float32)
    y32 = y.astype(np.float32)
    z32 = z.astype(np.float32)
    C = np.zeros((N, N), dtype=np.float32)
    for i0 in range(0, N, 500):
        i1 = min(i0 + 500, N)
        dt = t32[None, :] - t32[i0:i1, None]
        dx = x32[None, :] - x32[i0:i1, None]
        dy = y32[None, :] - y32[i0:i1, None]
        dz = z32[None, :] - z32[i0:i1, None]
        C[i0:i1, :] = (dt > 0.0) & (dt * dt >= dx * dx + dy * dy + dz * dz)
    return C


def build_causal_kasner_f32(t, x, y, z):
    N = len(t)
    t32 = t.astype(np.float32)
    x32 = x.astype(np.float32)
    y32 = y.astype(np.float32)
    z32 = z.astype(np.float32)
    t43 = np.power(t32, 4.0 / 3.0)
    t13 = np.power(t32, 1.0 / 3.0)
    C = np.zeros((N, N), dtype=np.float32)
    for i0 in range(0, N, 500):
        i1 = min(i0 + 500, N)
        dt = t32[None, :] - t32[i0:i1, None]
        Bx = 0.75 * (t43[None, :] - t43[i0:i1, None])
        Byz = 3.0 * (t13[None, :] - t13[i0:i1, None])
        dx = x32[None, :] - x32[i0:i1, None]
        dy = y32[None, :] - y32[i0:i1, None]
        dz = z32[None, :] - z32[i0:i1, None]
        pos = (dt > 0.0) & (Bx > 0.0) & (Byz > 0.0)
        Bx_s = np.where(pos, Bx, 1.0)
        Byz_s = np.where(pos, Byz, 1.0)
        lhs = (dx / Bx_s) ** 2 + (dy * dy + dz * dz) / (Byz_s * Byz_s)
        C[i0:i1, :] = pos & (lhs <= 1.0)
    return C


def measure_mm_bins(C, t, x, y, z, bin_edges, is_kasner, L, max_pairs=500, rng=None, t_mid_max=None):
    """
    For each proper-time bin, sample up to max_pairs interior causal pairs (i, j)
    whose Alexandrov interval does not clip the spatial box [0, L]^3.
    Compute exact ratio estimator f = sum(r) / sum(n*(n-1)/2) and mean n, mean K.
    """
    N = len(t)
    nb = len(bin_edges) - 1
    # Use uint8 view of causal matrix for super fast submatrix sums
    Cu8 = (C > 0.5)
    sum_r = np.zeros(nb, dtype=np.float64)
    sum_comb = np.zeros(nb, dtype=np.float64)
    sum_n = np.zeros(nb, dtype=np.float64)
    sum_K = np.zeros(nb, dtype=np.float64)
    pair_counts = np.zeros(nb, dtype=np.int64)

    # Precompute Kasner powers if needed
    if is_kasner:
        t53 = np.power(t, 5.0 / 3.0)
        tm13 = np.power(t, -1.0 / 3.0)
        t43 = np.power(t, 4.0 / 3.0)
        t13 = np.power(t, 1.0 / 3.0)

    # Find candidate causal pairs with t_j - t_i >= bin_edges[0]
    dt_min = bin_edges[0]
    dt_max = bin_edges[-1] * 1.6  # allow boosted pairs

    # Sample pairs by iterating random starting indices or all causal edges in range
    ii, jj = np.nonzero(Cu8)
    dt_all = t[jj] - t[ii]
    sel = (dt_all >= dt_min) & (dt_all <= dt_max)
    ii = ii[sel]
    jj = jj[sel]
    if t_mid_max is not None:
        tmid = 0.5 * (t[ii] + t[jj])
        msel = tmid <= t_mid_max
        ii = ii[msel]
        jj = jj[msel]

    # Compute proper time tau and spatial-box non-clipping check vectorized
    dt = t[jj] - t[ii]
    dx = x[jj] - x[ii]
    dy = y[jj] - y[ii]
    dz = z[jj] - z[ii]

    if is_kasner:
        Ax = 0.6 * (t53[jj] - t53[ii])
        Ayz = 3.0 * (tm13[ii] - tm13[jj])
        tau2 = dt * dt - dt * (dx * dx / Ax + (dy * dy + dz * dz) / Ayz)
        # Spatial half-width of the interval along each axis <= half of null distance
        Bx_half = 0.5 * 0.75 * (t43[jj] - t43[ii])
        Byz_half = 0.5 * 3.0 * (t13[jj] - t13[ii])
        xm = 0.5 * (x[ii] + x[jj])
        ym = 0.5 * (y[ii] + y[jj])
        zm = 0.5 * (z[ii] + z[jj])
        # Safe interior check: midpoint +/- half-width of interval lies in [0, L]
        inside = (
            (tau2 > 0.0)
            & (xm - Bx_half >= 0.0) & (xm + Bx_half <= L)
            & (ym - Byz_half >= 0.0) & (ym + Byz_half <= L)
            & (zm - Byz_half >= 0.0) & (zm + Byz_half <= L)
        )
    else:
        tau2 = dt * dt - (dx * dx + dy * dy + dz * dz)
        r_half = 0.5 * dt
        xm = 0.5 * (x[ii] + x[jj])
        ym = 0.5 * (y[ii] + y[jj])
        zm = 0.5 * (z[ii] + z[jj])
        inside = (
            (tau2 > 0.0)
            & (xm - r_half >= 0.0) & (xm + r_half <= L)
            & (ym - r_half >= 0.0) & (ym + r_half <= L)
            & (zm - r_half >= 0.0) & (zm + r_half <= L)
        )

    ii = ii[inside]
    jj = jj[inside]
    tau = np.sqrt(tau2[inside])
    bin_idx = np.digitize(tau, bin_edges) - 1

    for b in range(nb):
        cand = np.flatnonzero(bin_idx == b)
        if cand.size == 0:
            continue
        if cand.size > max_pairs:
            cand = rng.choice(cand, size=max_pairs, replace=False)
        for idx in cand:
            i = ii[idx]
            j = jj[idx]
            # Elements strictly inside I(i, j): C[i, k] & C[k, j]
            S = np.flatnonzero(Cu8[i] & Cu8[:, j])
            n = S.size
            if n < 2:
                continue
            r = int(Cu8[np.ix_(S, S)].sum())
            sum_r[b] += r
            sum_comb[b] += 0.5 * n * (n - 1)
            sum_n[b] += n
            pair_counts[b] += 1
            if is_kasner:
                tm = 0.5 * (t[i] + t[j])
                sum_K[b] += 64.0 / (27.0 * (tm ** 4))

    f_arr = np.where(sum_comb > 0, sum_r / sum_comb, np.nan)
    d_arr = np.array([invert_f_mm(fv) for fv in f_arr])
    n_arr = np.where(pair_counts > 0, sum_n / pair_counts, np.nan)
    K_arr = np.where(pair_counts > 0, sum_K / pair_counts, np.nan)
    return d_arr, f_arr, n_arr, K_arr, pair_counts


def main():
    N_exp = 3500
    M = 20
    t0_k, t1_k = 0.25, 1.25
    L_k = 1.5
    V_box = (L_k ** 3) * 0.5 * (t1_k ** 2 - t0_k ** 2)
    L_m = V_box ** (1.0 / 3.0)
    rho = N_exp / V_box
    bin_edges = np.array([0.40, 0.48, 0.56, 0.64, 0.72, 0.80, 0.88, 0.96])
    nb = len(bin_edges) - 1
    tau_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    K_025 = 64.0 / (27.0 * 0.25 ** 4)
    K_125 = 64.0 / (27.0 * 1.25 ** 4)
    K_avg_exact = (2.0 / (t1_k ** 2 - t0_k ** 2)) * (32.0 / 27.0) * (1.0 / t0_k ** 2 - 1.0 / t1_k ** 2)

    print(f"=== Test 2: Strong-Curvature Kasner Weyl Threshold (N_exp={N_exp}, M={M}) ===")
    print(f"Kasner window t in [{t0_k}, {t1_k}], L_k={L_k:.4f}, V={V_box:.5f}, rho={rho:.2f}")
    print(f"Volume-matched Mink t in [0, 1.0], L_m={L_m:.5f}")
    print(f"K(0.25)={K_025:.2f}, K(1.25)={K_125:.4f}, analytic <K>={K_avg_exact:.3f}")
    print(f"Proper-time bins ({nb}): {bin_edges.tolist()}\n")

    t_start = time.perf_counter()
    rng_k = np.random.default_rng(3201)
    rng_m = np.random.default_rng(3202)

    d_kas = np.empty((M, nb))
    d_kas_hi = np.empty((M, nb))  # high-curvature subset t_mid <= 0.75
    d_mink = np.empty((M, nb))
    n_kas = np.empty((M, nb))
    n_mink = np.empty((M, nb))
    K_kas = np.empty((M, nb))
    K_kas_hi = np.empty((M, nb))
    pc_kas = np.zeros(nb, dtype=np.int64)
    pc_kas_hi = np.zeros(nb, dtype=np.int64)
    pc_mink = np.zeros(nb, dtype=np.int64)

    for m in range(M):
        # Kasner
        Nk = rng_k.poisson(N_exp)
        u = rng_k.uniform(0.0, 1.0, Nk)
        tk = np.sort(np.sqrt(t0_k ** 2 + u * (t1_k ** 2 - t0_k ** 2)))
        xk = rng_k.uniform(0.0, L_k, Nk)
        yk = rng_k.uniform(0.0, L_k, Nk)
        zk = rng_k.uniform(0.0, L_k, Nk)
        Ck = build_causal_kasner_f32(tk, xk, yk, zk)
        dk, _, nk, Kk, pck = measure_mm_bins(Ck, tk, xk, yk, zk, bin_edges, True, L_k, max_pairs=500, rng=rng_k)
        dkh, _, _, Kkh, pckh = measure_mm_bins(Ck, tk, xk, yk, zk, bin_edges, True, L_k, max_pairs=500, rng=rng_k, t_mid_max=0.75)
        d_kas[m] = dk
        d_kas_hi[m] = dkh
        n_kas[m] = nk
        K_kas[m] = Kk
        K_kas_hi[m] = Kkh
        pc_kas += pck
        pc_kas_hi += pckh

        # Volume-matched Minkowski
        Nm = rng_m.poisson(N_exp)
        tm = np.sort(rng_m.uniform(0.0, 1.0, Nm))
        xm = rng_m.uniform(0.0, L_m, Nm)
        ym = rng_m.uniform(0.0, L_m, Nm)
        zm = rng_m.uniform(0.0, L_m, Nm)
        Cm = build_causal_mink_f32(tm, xm, ym, zm)
        dm, _, nm, _, pcm = measure_mm_bins(Cm, tm, xm, ym, zm, bin_edges, False, L_m, max_pairs=500, rng=rng_m)
        d_mink[m] = dm
        n_mink[m] = nm
        pc_mink += pcm

        if (m + 1) % 5 == 0 or m == 0:
            el = time.perf_counter() - t_start
            print(f"  Progress {m+1:2d}/{M} | elapsed={el:5.1f}s | "
                  f"bin4 tau={tau_centers[4]:.2f}: d_K={d_kas[m,4]:.4f} (K={K_kas[m,4]:.1f}), d_M={d_mink[m,4]:.4f}")

    total_t = time.perf_counter() - t_start
    print(f"\nTotal Test 2 runtime: {total_t:.1f} s\n")

    def analyze_fit(d_curv, d_flat, K_curv, label):
        print(f"=== {label} ===")
        rows = []
        valid_idx = []
        for b in range(nb):
            dk = d_curv[:, b]; dk = dk[np.isfinite(dk)]
            dm = d_flat[:, b]; dm = dm[np.isfinite(dm)]
            Kk = K_curv[:, b]; Kk = Kk[np.isfinite(Kk)]
            if len(dk) < 5 or len(dm) < 5:
                print(f"  tau={tau_centers[b]:.2f} | INSUFFICIENT SAMPLES (nk={len(dk)}, nm={len(dm)})")
                continue
            mk, sk = float(np.mean(dk)), float(np.std(dk, ddof=1) / np.sqrt(len(dk)))
            mm, sm = float(np.mean(dm)), float(np.std(dm, ddof=1) / np.sqrt(len(dm)))
            delta = mk - mm
            se_d = float(np.sqrt(sk ** 2 + sm ** 2))
            K_mean = float(np.mean(Kk)) if len(Kk) > 0 else np.nan
            _, p_bin = stats.ttest_ind(dk, dm, equal_var=False)
            print(f"  tau={tau_centers[b]:.2f} | d_Kas={mk:.5f}+/-{sk:.5f} | d_Mink={mm:.5f}+/-{sm:.5f} | "
                  f"delta={delta:+.5f}+/-{se_d:.5f} | SNR={delta/se_d:+.2f} | p={p_bin:.4f} | <K>={K_mean:.2f} | nk={len(dk)},nm={len(dm)}")
            rows.append({
                "tau": float(tau_centers[b]),
                "d_kas_mean": mk, "d_kas_se": sk,
                "d_mink_mean": mm, "d_mink_se": sm,
                "delta_d": float(delta), "delta_se": se_d,
                "snr": float(delta / se_d), "p_bin": float(p_bin),
                "K_mean": K_mean,
            })
            valid_idx.append(b)

        # Weighted least-squares fit: delta_d(tau) = c2 * tau^2 + c4 * tau^4
        taus = np.array([r["tau"] for r in rows])
        y = np.array([r["delta_d"] for r in rows])
        sy = np.array([r["delta_se"] for r in rows])
        X = np.column_stack([taus ** 2, taus ** 4])
        W = np.diag(1.0 / (sy ** 2))
        cov = np.linalg.inv(X.T @ W @ X)
        beta = cov @ (X.T @ W @ y)
        se_b = np.sqrt(np.diag(cov))
        t_b = beta / se_b
        dof = max(1, len(y) - 2)
        p_b = 2.0 * (1.0 - stats.t.cdf(np.abs(t_b), df=dof))
        chi2 = float(np.sum(((y - X @ beta) / sy) ** 2))
        chi2_p = float(1.0 - stats.chi2.cdf(chi2, df=dof))

        # Also 1-parameter pure O(tau^4) fit (assuming exact Ricci purity c2=0)
        x4 = taus ** 4
        w = 1.0 / (sy ** 2)
        c4_pure = float(np.sum(w * x4 * y) / np.sum(w * x4 * x4))
        se_c4_pure = float(1.0 / np.sqrt(np.sum(w * x4 * x4)))
        t_c4_pure = c4_pure / se_c4_pure
        p_c4_pure = float(2.0 * (1.0 - stats.t.cdf(abs(t_c4_pure), df=len(y) - 1)))
        mean_K_all = float(np.nanmean([r["K_mean"] for r in rows]))
        # Upper bound on |c4 / <K>| at 95% CL (2-sided: |c4| + 1.96*se)
        c4_abs_ul95 = abs(beta[1]) + 1.96 * se_b[1]
        c4_pure_ul95 = abs(c4_pure) + 1.96 * se_c4_pure

        print(f"  [2-param WLS] c2={beta[0]:+.5f} +/- {se_b[0]:.5f} (t={t_b[0]:+.2f}, p={p_b[0]:.4f})")
        print(f"  [2-param WLS] c4={beta[1]:+.5f} +/- {se_b[1]:.5f} (t={t_b[1]:+.2f}, p={p_b[1]:.4f}) | chi2/dof={chi2:.2f}/{dof} (p={chi2_p:.4f})")
        print(f"  [1-param c2=0] c4={c4_pure:+.5f} +/- {se_c4_pure:.5f} (t={t_c4_pure:+.2f}, p={p_c4_pure:.4f})")
        print(f"  [Sensitivity] <K>={mean_K_all:.2f} | 95% CL |c4/K| < {c4_abs_ul95/mean_K_all:.5f} (2-param), < {c4_pure_ul95/mean_K_all:.5f} (c2=0)\n")

        return {
            "label": label,
            "bins": rows,
            "mean_K_bins": mean_K_all,
            "fit_2param": {
                "c2": float(beta[0]), "c2_se": float(se_b[0]), "c2_t": float(t_b[0]), "c2_p": float(p_b[0]),
                "c4": float(beta[1]), "c4_se": float(se_b[1]), "c4_t": float(t_b[1]), "c4_p": float(p_b[1]),
                "chi2": chi2, "dof": dof, "chi2_p": chi2_p,
                "c4_over_K_ul95": float(c4_abs_ul95 / mean_K_all),
            },
            "fit_1param_pure_weyl": {
                "c4": c4_pure, "c4_se": se_c4_pure, "c4_t": t_c4_pure, "c4_p": p_c4_pure,
                "c4_over_K_ul95": float(c4_pure_ul95 / mean_K_all),
            },
        }

    fit_full = analyze_fit(d_kas, d_mink, K_kas, "Full Kasner t in [0.25, 1.25] vs Mink")
    fit_hi = analyze_fit(d_kas_hi, d_mink, K_kas_hi, "High-Curvature Kasner Sub-window (t_mid <= 0.75) vs Mink")

    out = {
        "params": {
            "N_exp": N_exp, "M": M,
            "kasner_t": [t0_k, t1_k], "L_kasner": L_k, "L_mink": L_m,
            "V_box": V_box, "rho": rho,
            "K_025": K_025, "K_125": K_125, "K_avg_analytic": K_avg_exact,
            "bin_edges": bin_edges.tolist(),
        },
        "total_runtime_s": total_t,
        "pair_counts_kasner_total": pc_kas.tolist(),
        "pair_counts_kasner_hi_total": pc_kas_hi.tolist(),
        "pair_counts_mink_total": pc_mink.tolist(),
        "fit_full": fit_full,
        "fit_hi": fit_hi,
    }
    with open("test2_kasner_weyl_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved test2_kasner_weyl_results.json")


if __name__ == "__main__":
    main()
