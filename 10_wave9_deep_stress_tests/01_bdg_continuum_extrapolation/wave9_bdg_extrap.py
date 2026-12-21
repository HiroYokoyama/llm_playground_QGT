import time
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

def ds_diamond_volume(tau, H=1.0):
    """Exact 4-volume of a causal diamond of proper time tau in 4D de Sitter (H=1)."""
    eta_min = -np.exp(0.5 * H * tau) / H
    eta_max = -np.exp(-0.5 * H * tau) / H
    eta_mid = 0.5 * (eta_min + eta_max)
    # Piecewise exact integral of (4pi/3) * r(eta)^3 / (H*eta)^4
    # Part 1: [eta_min, eta_mid], r = eta - eta_min
    # Part 2: [eta_mid, eta_max], r = eta_max - eta
    # Use high-precision Gauss-Legendre quadrature (exact enough to 1e-15)
    nodes, weights = np.polynomial.legendre.leggauss(128)
    # Map [-1, 1] -> [eta_min, eta_mid]
    e1 = 0.5 * (eta_mid - eta_min) * nodes + 0.5 * (eta_mid + eta_min)
    w1 = 0.5 * (eta_mid - eta_min) * weights
    r1 = e1 - eta_min
    v1 = np.sum(w1 * (4.0 * np.pi / 3.0) * (r1 ** 3) / ((H * e1) ** 4))
    # Map [-1, 1] -> [eta_mid, eta_max]
    e2 = 0.5 * (eta_max - eta_mid) * nodes + 0.5 * (eta_max + eta_mid)
    w2 = 0.5 * (eta_max - eta_mid) * weights
    r2 = eta_max - e2
    v2 = np.sum(w2 * (4.0 * np.pi / 3.0) * (r2 ** 3) / ((H * e2) ** 4))
    return v1 + v2

def solve_ds_tau(V4_target, H=1.0):
    return brentq(lambda tau: ds_diamond_volume(tau, H) - V4_target, 0.1, 4.0, xtol=1e-14, rtol=1e-14)

def build_ds_eta_cdf(tau, H=1.0, n_grid=10000):
    eta_min = -np.exp(0.5 * H * tau) / H
    eta_max = -np.exp(-0.5 * H * tau) / H
    eta_mid = 0.5 * (eta_min + eta_max)
    eta = np.linspace(eta_min, eta_max, n_grid)
    r = np.minimum(eta - eta_min, eta_max - eta)
    pdf = (r ** 3) / ((H * eta) ** 4)
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(eta))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    return eta, cdf, eta_min, eta_max

def sprinkle_minkowski(N_exp, T, rng):
    """Sprinkle into 4D Minkowski causal diamond t in [-T, T], |x| <= T - |t|."""
    N = rng.poisson(N_exp)
    # t PDF proportional to (T - |t|)^3
    u = rng.random(N)
    # CDF for t in [-T, 0]: 0.5 * ((T + t)/T)^4; for [0, T]: 1 - 0.5 * ((T - t)/T)^4
    t = np.where(u < 0.5, T * ((2.0 * u) ** 0.25 - 1.0), T * (1.0 - (2.0 * (1.0 - u)) ** 0.25))
    r_max = T - np.abs(t)
    # Uniform in 3-ball of radius r_max
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    cos_th = 2.0 * rng.random(N) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = 2.0 * np.pi * rng.random(N)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    # Sort by time coordinate ascending
    order = np.argsort(t)
    coords = np.column_stack([t[order], x[order], y[order], z[order]])
    return coords

def sprinkle_ds(N_exp, eta_grid, cdf_grid, eta_min, eta_max, rng):
    N = rng.poisson(N_exp)
    u = rng.random(N)
    eta = np.interp(u, cdf_grid, eta_grid)
    r_max = np.minimum(eta - eta_min, eta_max - eta)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    cos_th = 2.0 * rng.random(N) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = 2.0 * np.pi * rng.random(N)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    order = np.argsort(eta)
    coords = np.column_stack([eta[order], x[order], y[order], z[order]])
    return coords

def compute_causal_and_intervals(coords, verify_f32=False):
    """
    Coords sorted by time ascending (column 0).
    Returns:
      C_bool: bool matrix (N, N) where C[i, j] = True iff i < j (i in past of j).
      A_f32: float32 matrix (N, N) where A[i, j] = |I(i, j)| = (C @ C)[i, j] for C[i, j] = True.
    """
    t = coords[:, 0]
    xyz = coords[:, 1:4]
    # Compute dt = t[j] - t[i] > 0 (since sorted, only upper triangle i < j)
    dt = t[None, :] - t[:, None]
    # Compute squared spatial distance efficiently using float64
    r2 = np.sum(xyz * xyz, axis=1)
    dr2 = r2[:, None] + r2[None, :] - 2.0 * (xyz @ xyz.T)
    C_f32 = ((dt > 0.0) & (dt * dt > dr2)).astype(np.float32)
    # Number of elements strictly between i and j is (C @ C)[i, j]
    A_f32 = C_f32 @ C_f32
    if verify_f32:
        # Verify on a subset of rows that float32 C @ C matches int64 exactly
        sample_idx = np.linspace(0, C_f32.shape[0] - 1, min(200, C_f32.shape[0]), dtype=int)
        C_i64 = C_f32.astype(np.int64)
        A_i64_sub = C_i64[sample_idx] @ C_i64
        max_err = np.max(np.abs(A_f32[sample_idx].astype(np.int64) - A_i64_sub))
        assert max_err == 0, f"float32 vs int64 mismatch: {max_err}"
    return C_f32, A_f32

def f4_kernel(n_arr, eps):
    """Exact 4D smeared BDG kernel f_4(n, eps) (Dowker & Glaser 2013)."""
    om = 1.0 - eps
    # Compute polynomial safely in float64
    t0 = 1.0
    t1 = -9.0 * eps * n_arr / om
    t2 = 8.0 * (eps ** 2) * n_arr * (n_arr - 1.0) / (om ** 2)
    t3 = -(4.0 / 3.0) * (eps ** 3) * n_arr * (n_arr - 1.0) * (n_arr - 2.0) / (om ** 3)
    return eps * (om ** n_arr) * (t0 + t1 + t2 + t3)

def eval_bdg_for_eps(C_f32, A_f32, masks, eps, l_eps):
    """
    For a given causal matrix C_f32 and interval size matrix A_f32,
    compute R_core = 2 * mean(B_eps(x)) for each boolean mask in masks.
    Note: for element j (column j), past elements are i with C[i, j] == 1,
    and interval size n = A[i, j].
    """
    # Max interval size needed so eps*(1-eps)^n * poly < 1e-12
    # Since max eps ~ 0.068, let's check max needed n:
    # (1 - 0.017)^n < 1e-10 -> n ~ 1350. Using exact max from A_f32 where C==1 is fast if we bincount!
    results = {}
    pref = 2.0 * (4.0 / np.sqrt(6.0)) / (l_eps ** 2)
    # Precompute f4 lookup table up to max possible n in this realization
    max_n = int(np.max(A_f32[C_f32 > 0.5])) if np.any(C_f32 > 0.5) else 0
    # Cutoff where kernel is negligible (< 1e-15)
    n_vals = np.arange(max_n + 1, dtype=np.float64)
    f_vals = f4_kernel(n_vals, eps)
    # For each mask, compute bincount of A_f32[i, j] over all j in mask and C[i, j] == 1
    for name, mask in masks.items():
        n_core = int(np.sum(mask))
        # Slice columns j in mask
        C_sub = C_f32[:, mask] > 0.5
        n_sub = A_f32[:, mask][C_sub].astype(np.int64)
        counts = np.bincount(n_sub, minlength=max_n + 1)
        # mean B_eps(x) over core elements
        sum_f = np.dot(counts, f_vals[:len(counts)])
        mean_R = pref * (1.0 - sum_f / n_core)
        results[name] = (mean_R, n_core)
    return results

def main():
    t0 = time.time()
    V4 = 2.0 * np.pi / 3.0
    T_mink = 1.0
    H = 1.0
    R_true = 12.0
    N_exp = 5000
    M = 8
    l_eps_list = [0.28, 0.32, 0.35, 0.40, 0.45]
    fracs = [0.55, 0.70]

    tau_ds = solve_ds_tau(V4, H=H)
    vol_check = ds_diamond_volume(tau_ds, H=H)
    print(f"Matched-volume V4 = {V4:.12f}")
    print(f"Minkowski half-height T = {T_mink:.6f}")
    print(f"de Sitter (H=1) proper time tau = {tau_ds:.12f} (vol check err = {vol_check - V4:.2e})")
    eta_grid, cdf_grid, eta_min, eta_max = build_ds_eta_cdf(tau_ds, H=H, n_grid=20000)

    # Storage: results[geom][frac][l_eps] = list of M values
    res = {g: {f: {le: [] for le in l_eps_list} for f in fracs} for g in ["Mink", "dS"]}
    n_cores = {g: {f: [] for f in fracs} for g in ["Mink", "dS"]}

    rng_mink = np.random.default_rng(2026122101)
    rng_ds = np.random.default_rng(2026122102)

    for m in range(M):
        tm = time.time()
        # --- Minkowski ---
        cm = sprinkle_minkowski(N_exp, T_mink, rng_mink)
        C_m, A_m = compute_causal_and_intervals(cm, verify_f32=(m == 0))
        r_m = np.linalg.norm(cm[:, 1:4], axis=1)
        t_m = cm[:, 0]
        masks_m = {f: (np.abs(t_m) + r_m <= f * T_mink) for f in fracs}
        for le in l_eps_list:
            eps = V4 / (N_exp * (le ** 4))
            out = eval_bdg_for_eps(C_m, A_m, masks_m, eps, le)
            for f in fracs:
                res["Mink"][f][le].append(out[f][0])
                if le == l_eps_list[0]:
                    n_cores["Mink"][f].append(out[f][1])

        # --- de Sitter ---
        cd = sprinkle_ds(N_exp, eta_grid, cdf_grid, eta_min, eta_max, rng_ds)
        C_d, A_d = compute_causal_and_intervals(cd, verify_f32=(m == 0))
        r_d = np.linalg.norm(cd[:, 1:4], axis=1)
        eta_d = cd[:, 0]
        masks_d = {}
        for f in fracs:
            eta_a = -np.exp(0.5 * f * H * tau_ds) / H
            eta_b = -np.exp(-0.5 * f * H * tau_ds) / H
            masks_d[f] = (eta_d > eta_a) & (eta_d < eta_b) & (r_d <= np.minimum(eta_d - eta_a, eta_b - eta_d))
        for le in l_eps_list:
            eps = V4 / (N_exp * (le ** 4))
            out = eval_bdg_for_eps(C_d, A_d, masks_d, eps, le)
            for f in fracs:
                res["dS"][f][le].append(out[f][0])
                if le == l_eps_list[0]:
                    n_cores["dS"][f].append(out[f][1])

        print(f"Pair {m+1}/{M} done in {time.time()-tm:.2f}s (N_mink={len(cm)}, N_ds={len(cd)})", flush=True)

    print(f"\nTotal simulation runtime: {time.time()-t0:.2f}s")
    print("\nMean core element counts:")
    for f in fracs:
        print(f"  subdiam_f{f:.2f}: Mink={np.mean(n_cores['Mink'][f]):.1f}, dS={np.mean(n_cores['dS'][f]):.1f}")

    # Summary tables & WLS continuum extrapolation
    for f in fracs:
        print(f"\n==================== subdiam_f{f:.2f} ====================")
        print(f"{'l_eps':>6} {'(Hl)^2':>7} {'eps':>8} {'<R_Mink>':>9} {'<R_dS>':>9} {'d<R>':>9} {'SE_dR':>7} {'recov%':>8} {'sig_pool':>9} {'SNR1_pool':>10}")
        x_arr = []
        y_arr = []
        se_arr = []
        for le in l_eps_list:
            hl2 = (H * le) ** 2
            eps = V4 / (N_exp * (le ** 4))
            rm = np.array(res["Mink"][f][le])
            rd = np.array(res["dS"][f][le])
            m_mink = np.mean(rm)
            m_ds = np.mean(rd)
            s_mink = np.std(rm, ddof=1)
            s_ds = np.std(rd, ddof=1)
            dr = m_ds - m_mink
            sig_pool = np.sqrt(0.5 * (s_mink**2 + s_ds**2))
            se_dr = np.sqrt((s_mink**2 + s_ds**2) / M)
            snr1 = dr / sig_pool if sig_pool > 0 else np.nan
            rec = 100.0 * dr / R_true
            print(f"{le:6.2f} {hl2:7.4f} {eps:8.5f} {m_mink:9.4f} {m_ds:9.4f} {dr:9.4f} {se_dr:7.4f} {rec:7.2f}% {sig_pool:9.4f} {snr1:10.3f}")
            x_arr.append(hl2)
            y_arr.append(dr)
            se_arr.append(se_dr)

        x = np.array(x_arr)
        y = np.array(y_arr)
        se = np.array(se_arr)
        w = 1.0 / (se ** 2)

        # WLS Linear fit: y = R0 + c2 * x
        X1 = np.column_stack([np.ones_like(x), x])
        W = np.diag(w)
        cov1 = np.linalg.inv(X1.T @ W @ X1)
        beta1 = cov1 @ (X1.T @ W @ y)
        R0_1, c2_1 = beta1
        dR0_1, dc2_1 = np.sqrt(np.diag(cov1))
        yhat1 = X1 @ beta1
        chi2_1 = float(np.sum(w * (y - yhat1) ** 2))
        dof1 = len(x) - 2
        p1 = 1.0 - chi2.cdf(chi2_1, dof1)
        z1 = (R0_1 - R_true) / dR0_1

        print(f"\n  [WLS Linear: d<R> = R0 + c2*(H*l_eps)^2]")
        print(f"    R0 = {R0_1:.4f} +/- {dR0_1:.4f}  (z vs 12.00 = {z1:+.2f} sigma)")
        print(f"    c2 = {c2_1:.4f} +/- {dc2_1:.4f}")
        print(f"    chi2/dof = {chi2_1:.3f}/{dof1} (p = {p1:.4f})")

        # WLS Quadratic fit: y = R0 + c2 * x + c4 * x^2
        X2 = np.column_stack([np.ones_like(x), x, x**2])
        cov2 = np.linalg.inv(X2.T @ W @ X2)
        beta2 = cov2 @ (X2.T @ W @ y)
        R0_2, c2_2, c4_2 = beta2
        dR0_2, dc2_2, dc4_2 = np.sqrt(np.diag(cov2))
        yhat2 = X2 @ beta2
        chi2_2 = float(np.sum(w * (y - yhat2) ** 2))
        dof2 = len(x) - 3
        p2 = 1.0 - chi2.cdf(chi2_2, dof2)
        z2 = (R0_2 - R_true) / dR0_2

        print(f"  [WLS Quadratic: d<R> = R0 + c2*(H*l_eps)^2 + c4*(H*l_eps)^4]")
        print(f"    R0 = {R0_2:.4f} +/- {dR0_2:.4f}  (z vs 12.00 = {z2:+.2f} sigma)")
        print(f"    c2 = {c2_2:.4f} +/- {dc2_2:.4f}")
        print(f"    c4 = {c4_2:.4f} +/- {dc4_2:.4f}")
        print(f"    chi2/dof = {chi2_2:.3f}/{dof2} (p = {p2:.4f})")

if __name__ == "__main__":
    main()
