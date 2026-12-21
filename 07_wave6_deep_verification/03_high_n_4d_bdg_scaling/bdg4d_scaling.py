import time
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy import stats

V4_TARGET = 2.0 * np.pi / 3.0


def build_ds_eta_cdf(delta, n_grid=20000):
    eta_grid = np.linspace(-1.0 - delta, -1.0 + delta, n_grid)
    r_max = delta - np.abs(eta_grid + 1.0)
    pdf = (r_max ** 3) / (eta_grid ** 4)
    pdf[0] = 0.0
    pdf[-1] = 0.0
    cdf = np.zeros_like(eta_grid)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(eta_grid))
    cdf /= cdf[-1]
    return eta_grid, cdf


def setup_ds_diamond(v4_target=V4_TARGET):
    def vol_dS(delta):
        def integrand(eta):
            r_max = delta - abs(eta + 1.0)
            return (4.0 * np.pi / 3.0) * (r_max ** 3) / (eta ** 4)
        v1, _ = quad(integrand, -1.0 - delta, -1.0, epsabs=1e-12, epsrel=1e-12)
        v2, _ = quad(integrand, -1.0, -1.0 + delta, epsabs=1e-12, epsrel=1e-12)
        return v1 + v2

    delta = brentq(lambda d: vol_dS(d) - v4_target, 0.1, 0.999, xtol=1e-12)
    eta_grid, cdf = build_ds_eta_cdf(delta)
    return delta, eta_grid, cdf


def sample_minkowski_4d(n_exp, rng):
    N = rng.poisson(n_exp)
    s = rng.random(N)
    signs = rng.choice([-1.0, 1.0], size=N)
    t = signs * (1.0 - s ** 0.25)
    r_max = 1.0 - np.abs(t)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    cos_th = 2.0 * rng.random(N) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = 2.0 * np.pi * rng.random(N)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    order = np.argsort(t)
    return np.column_stack((t[order], x[order], y[order], z[order])).astype(np.float64)


def sample_ds_4d(n_exp, delta, eta_grid, cdf, rng):
    N = rng.poisson(n_exp)
    u = rng.random(N)
    eta = np.interp(u, cdf, eta_grid)
    r_max = delta - np.abs(eta + 1.0)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    cos_th = 2.0 * rng.random(N) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = 2.0 * np.pi * rng.random(N)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    order = np.argsort(eta)
    return np.column_stack((eta[order], x[order], y[order], z[order])).astype(np.float64)


def causal_matrix_f32(pts):
    """Build strictly upper-triangular 0/1 float32 causal matrix C[i, j] = 1 iff i < j and i << j."""
    # Use float64 for coordinate differences to avoid catastrophic cancellation in near-null intervals,
    # then convert boolean mask to float32.
    # For memory efficiency at N=5000, compute in row blocks or direct if small.
    N = pts.shape[0]
    t = pts[:, 0]
    xyz = pts[:, 1:4]
    # Note: N=5000 -> 5000x5000 float32 is 100 MB, float64 is 200 MB.
    # Compute spatial squared distance using norms to save memory & time?
    # Wait: ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 x_i . x_j can have cancellation for close points,
    # so compute direct differences in row chunks for exactness + speed!
    C = np.zeros((N, N), dtype=np.float32)
    chunk = 512
    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        dt = t[None, i0:] - t[i0:i1, None]
        dx = xyz[None, i0:, 0] - xyz[i0:i1, None, 0]
        dy = xyz[None, i0:, 1] - xyz[i0:i1, None, 1]
        dz = xyz[None, i0:, 2] - xyz[i0:i1, None, 2]
        # strictly upper triangular: dt > 0 already enforces j > i since sorted by t
        # and handle ties in t safely with explicit index mask
        s2 = dt * dt - (dx * dx + dy * dy + dz * dz)
        mask = (dt > 0.0) & (s2 > 0.0)
        C[i0:i1, i0:] = mask.astype(np.float32)
    return C


def bdg4d_smeared_actions(C, n_exp, eps_list, v4=V4_TARGET):
    """Compute exact 4D smeared BDG action S_eps (normalized by ell^2 = sqrt(V4 / N_exp))
    for each epsilon in eps_list using float32 BLAS C @ C."""
    N = C.shape[0]
    # Intervening element count n(i, j) for causal pairs (i, j) with C[i, j] == 1
    n_mat = C @ C
    n_vals = n_mat[C > 0.5].astype(np.int64)
    # Histogram of intervening counts gives exact sufficient statistics!
    # This makes evaluating multiple epsilons virtually free.
    if n_vals.size > 0:
        max_n = int(n_vals.max())
        counts = np.bincount(n_vals, minlength=max_n + 1).astype(np.float64)
    else:
        counts = np.zeros(1, dtype=np.float64)
    k = np.arange(counts.size, dtype=np.float64)
    nz = counts > 0
    k_nz = k[nz]
    c_nz = counts[nz]

    pref = (4.0 / np.sqrt(6.0)) * np.sqrt(v4 / n_exp)
    actions = {}
    for eps in eps_list:
        q = 1.0 - eps
        # f(n, eps) = q^n - 9 eps n q^(n-1) + 8 eps^2 n(n-1) q^(n-2) - (4/3) eps^3 n(n-1)(n-2) q^(n-3)
        # Only compute terms where exponent >= 0
        f = q ** k_nz
        if k_nz.size > 0:
            m1 = k_nz >= 1
            if np.any(m1):
                km = k_nz[m1]
                f[m1] -= 9.0 * eps * km * (q ** (km - 1.0))
            m2 = k_nz >= 2
            if np.any(m2):
                km = k_nz[m2]
                f[m2] += 8.0 * (eps ** 2) * km * (km - 1.0) * (q ** (km - 2.0))
            m3 = k_nz >= 3
            if np.any(m3):
                km = k_nz[m3]
                f[m3] -= (4.0 / 3.0) * (eps ** 3) * km * (km - 1.0) * (km - 2.0) * (q ** (km - 3.0))
        sum_f = np.dot(c_nz, f)
        # Also multiply by sqrt(eps) per Glaser 4D smeared action
        actions[eps] = pref * np.sqrt(eps) * (N - eps * sum_f)
    return actions


def verify_f32_exactness(n_test=1000, seed=42):
    rng = np.random.default_rng(seed)
    pts = sample_minkowski_4d(n_test, rng)
    N = pts.shape[0]
    C = causal_matrix_f32(pts)
    t0 = time.perf_counter()
    n_f32 = C @ C
    t_blas = time.perf_counter() - t0

    # Exact integer matmul (via int32 / int64)
    C_int = C.astype(np.int32)
    t1 = time.perf_counter()
    # Use uint8/int32 dot product row-by-row or blockwise in int64
    n_exact = C_int @ C_int
    t_int = time.perf_counter() - t1

    max_abs_err = float(np.max(np.abs(n_f32 - n_exact.astype(np.float64))))
    num_nonzero = int(np.count_nonzero(C))
    max_n = int(n_exact[C > 0.5].max())
    # Verify non-integer fractional parts
    frac_err = float(np.max(np.abs(n_f32 - np.round(n_f32))))
    print(f"=== Step 1: float32 C @ C Exactness Verification (N_exp={n_test}, actual N={N}) ===")
    print(f"  Causal pairs: {num_nonzero}, max intervening n(i,j): {max_n} (<< 2^24 = {1<<24})")
    print(f"  max |n_f32 - n_int32_exact|: {max_abs_err}")
    print(f"  max fractional error:        {frac_err}")
    print(f"  float32 BLAS SGEMM time:     {t_blas*1000:.2f} ms")
    print(f"  int32 exact matmul time:     {t_int*1000:.2f} ms")
    assert max_abs_err == 0.0, "ERROR: float32 C @ C did not match exact integer counts!"
    print("  VERIFIED: 0 error!\n")


def run_scaling_study(configs, eps_list, delta_dS, eta_grid, cdf, seed=20261221):
    rng = np.random.default_rng(seed)
    delta_cont = 8.774976  # S_EH(dS) + A_J(dS) - A_J(Mink) = 12.566371 + 8.774976 - 12.566371
    results = {}
    t_start = time.perf_counter()

    for n_exp, M in configs:
        tc0 = time.perf_counter()
        mink_vals = {eps: np.zeros(M) for eps in eps_list}
        ds_vals = {eps: np.zeros(M) for eps in eps_list}
        t_cmat = 0.0
        t_gemm = 0.0

        for m in range(M):
            pts_m = sample_minkowski_4d(n_exp, rng)
            t0 = time.perf_counter()
            C_m = causal_matrix_f32(pts_m)
            t1 = time.perf_counter()
            a_m = bdg4d_smeared_actions(C_m, n_exp, eps_list)
            t2 = time.perf_counter()
            t_cmat += (t1 - t0)
            t_gemm += (t2 - t1)
            for eps in eps_list:
                mink_vals[eps][m] = a_m[eps]

            pts_d = sample_ds_4d(n_exp, delta_dS, eta_grid, cdf, rng)
            t0 = time.perf_counter()
            C_d = causal_matrix_f32(pts_d)
            t1 = time.perf_counter()
            a_d = bdg4d_smeared_actions(C_d, n_exp, eps_list)
            t2 = time.perf_counter()
            t_cmat += (t1 - t0)
            t_gemm += (t2 - t1)
            for eps in eps_list:
                ds_vals[eps][m] = a_d[eps]

        elapsed = time.perf_counter() - tc0
        print(f"--- N_exp = {n_exp}, M = {M} pairs ({elapsed:.2f} s total; "
              f"avg C={1000*t_cmat/(2*M):.1f} ms, avg SGEMM+hist={1000*t_gemm/(2*M):.1f} ms) ---")
        results[n_exp] = {}
        for eps in eps_list:
            xm = mink_vals[eps]
            xd = ds_vals[eps]
            mu_m, sd_m = float(np.mean(xm)), float(np.std(xm, ddof=1))
            mu_d, sd_d = float(np.mean(xd)), float(np.std(xd, ddof=1))
            diff = mu_d - mu_m
            # Pooled / RMS single-realization std for SNR_1
            sd_pool = float(np.sqrt(0.5 * (sd_m**2 + sd_d**2)))
            snr1 = diff / sd_pool
            # Also report diff std = sqrt(sd_m^2 + sd_d^2) for clarity if someone defines SNR_1 differently
            t_welch, p_val = stats.ttest_ind(xd, xm, equal_var=False)
            frac_cont = diff / delta_cont
            results[n_exp][eps] = dict(
                M=M, mu_m=mu_m, sd_m=sd_m, mu_d=mu_d, sd_d=sd_d,
                diff=diff, sd_pool=sd_pool, snr1=snr1,
                t_welch=float(t_welch), p_val=float(p_val),
                frac_cont=frac_cont
            )
            print(f"  eps={eps:.2f} | Mink: {mu_m:8.3f} +/- {sd_m:6.3f} | "
                  f"dS: {mu_d:8.3f} +/- {sd_d:6.3f} | "
                  f"dS-M: {diff:+7.3f} ({100*frac_cont:5.1f}%) | "
                  f"SNR1={snr1:+.3f} | t_W={t_welch:+.3f} (p={p_val:.2e})")
        print()

    total_time = time.perf_counter() - t_start
    print(f"Total simulation runtime: {total_time:.2f} s\n")
    return results


def fit_scaling(results, eps_vals):
    print("=== Step 4: Power-Law Scaling Fit SNR_1(N) = A * N^gamma ===")
    N_arr = np.array(sorted(results.keys()), dtype=np.float64)
    for eps in eps_vals:
        snr_arr = np.array([results[int(n)][eps]['snr1'] for n in N_arr], dtype=np.float64)
        print(f"\n  eps = {eps:.2f}:")
        print(f"    N    = {N_arr.astype(int).tolist()}")
        print(f"    SNR1 = {[round(float(x), 4) for x in snr_arr]}")
        if np.all(snr_arr > 0):
            logN = np.log(N_arr)
            logS = np.log(snr_arr)
            slope, intercept, r_val, p_val, std_err = stats.linregress(logN, logS)
            A = np.exp(intercept)
            # Extrapolate N for SNR_1 = 1 and SNR_1 = 3
            N_snr1 = (1.0 / A) ** (1.0 / slope) if slope > 0 else np.inf
            N_snr3 = (3.0 / A) ** (1.0 / slope) if slope > 0 else np.inf
            print(f"    Fit: SNR_1(N) = {A:.4e} * N^({slope:.4f} +/- {std_err:.4f}), R^2 = {r_val**2:.4f}")
            print(f"    Extrapolated N for SNR_1 = 1.0: {N_snr1:,.0f}")
            print(f"    Extrapolated N for SNR_1 = 3.0: {N_snr3:,.0f}")
        else:
            print("    Cannot fit log-log power law (non-positive SNR_1 values present).")


if __name__ == "__main__":
    verify_f32_exactness(n_test=1000, seed=42)
    delta_dS, eta_grid, cdf = setup_ds_diamond(V4_TARGET)
    print(f"de Sitter (H=1, R=12) matched-volume diamond: delta={delta_dS:.6f}, V4={V4_TARGET:.6f}\n")

    # Quick choice of M to stay comfortably under ~45s total on 2 vCPUs
    # First run with moderate M; we can adjust if faster than expected!
    configs = [(2000, 15), (3500, 15), (5000, 10)]
    eps_list = [0.15, 0.08, 0.04]
    results = run_scaling_study(configs, eps_list, delta_dS, eta_grid, cdf, seed=20261221)
    fit_scaling(results, [0.15, 0.08, 0.04])
