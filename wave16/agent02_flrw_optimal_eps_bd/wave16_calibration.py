import time
import numpy as np
from scipy.integrate import quad

# --- Exact 4D Dowker-Glaser BD estimator ---
def bd_weights_4d(n_arr: np.ndarray, eps: float) -> np.ndarray:
    """Exact 4D Dowker-Glaser smeared weight f_4(n, eps)."""
    q = 1.0 - eps
    r = eps / q
    # Use float64 for numerical stability
    n = n_arr.astype(np.float64)
    poly = (
        1.0
        - 9.0 * r * n
        + 8.0 * (r ** 2) * n * (n - 1.0)
        - (4.0 / 3.0) * (r ** 3) * n * (n - 1.0) * (n - 2.0)
    )
    return (q ** n) * poly


def precompute_weight_table(max_n: int, eps: float) -> np.ndarray:
    n = np.arange(max_n + 1, dtype=np.float64)
    return bd_weights_4d(n, eps)


def sprinkle_conformal_diamond(N: int, eta_min: float, eta_max: float, a_func, rng: np.random.Generator):
    """Sprinkle N points uniformly in volume dV = a(eta)^4 d(eta) d^3x inside causal diamond."""
    # Precompute CDF on a fine grid
    grid = np.linspace(eta_min, eta_max, 4096)
    r_max = np.minimum(grid - eta_min, eta_max - grid)
    a_vals = a_func(grid)
    pdf = (a_vals ** 4) * (r_max ** 3)
    # Trapezoidal cumulative integral
    cdf = np.zeros_like(grid)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))
    V4 = (4.0 * np.pi / 3.0) * cdf[-1]
    cdf /= cdf[-1]

    u = rng.random(N)
    eta = np.interp(u, cdf, grid)

    rmax_pts = np.minimum(eta - eta_min, eta_max - eta)
    # Uniform in 3-ball
    r = rmax_pts * (rng.random(N) ** (1.0 / 3.0))
    cos_theta = 2.0 * rng.random(N) - 1.0
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
    phi = 2.0 * np.pi * rng.random(N)

    x = r * sin_theta * np.cos(phi)
    y = r * sin_theta * np.sin(phi)
    z = r * cos_theta

    # Sort by eta ascending for strict upper/lower triangular causal matrix
    order = np.argsort(eta)
    coords = np.column_stack((eta[order], x[order], y[order], z[order])).astype(np.float64)
    return coords, V4


def causal_matrix_and_intervals(coords: np.ndarray):
    """Compute causal matrix C (C[i,j]=1 if i<j causally) and interval sizes n_ij via float32 BLAS C @ C."""
    N = coords.shape[0]
    t = coords[:, 0].astype(np.float32)
    xyz = coords[:, 1:].astype(np.float32)

    dt = t[None, :] - t[:, None]  # dt[i,j] = t_j - t_i
    # Pairwise squared spatial distance using expansion (safe with float32 for small diamonds, use float64 if needed)
    # To avoid cancellation error in ||x_i - x_j||^2, compute with explicit diff for accuracy or float64 norm
    dx = xyz[None, :, 0] - xyz[:, None, 0]
    dy = xyz[None, :, 1] - xyz[:, None, 1]
    dz = xyz[None, :, 2] - xyz[:, None, 2]
    r2 = dx * dx + dy * dy + dz * dz

    # Causal relation: i prec j iff dt > 0 and dt^2 > r2
    C = ((dt > 0.0) & (dt * dt > r2)).astype(np.float32)
    # Interval size n[i,j] = number of k with i prec k prec j
    I_mat = C @ C  # float32 BLAS SGEMM
    return C, I_mat


def estimate_bd_curvature(C: np.ndarray, I_mat: np.ndarray, rho: float, eps_list, past_threshold: int = 100):
    """Compute bulk-core R_BD for each eps in eps_list and past_count."""
    # past_count[j] = number of i with i prec j (column sum of C)
    past_count = C.sum(axis=0).astype(np.int32)
    # Active pairs (i, j) with C[i,j] == 1
    rows, cols = np.nonzero(C)
    n_vals = np.rint(I_mat[rows, cols]).astype(np.int32)
    max_n = int(n_vals.max()) if n_vals.size > 0 else 0

    results = {}
    for eps in eps_list:
        wtab = precompute_weight_table(max_n, eps)
        w = wtab[n_vals]
        # Sum over i < j for each j
        s_j = np.bincount(cols, weights=w, minlength=C.shape[0])
        prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(eps * rho)
        R_j = prefactor * (1.0 - eps * s_j)
        mask = past_count >= past_threshold
        results[eps] = {
            "R_j": R_j,
            "mean": float(R_j[mask].mean()) if np.any(mask) else np.nan,
            "n_bulk": int(mask.sum()),
        }
    return results, past_count


def test_epoch_averages():
    print("=== Matter-FLRW Epoch Scan (a(eta)=(eta/eta0)^2, R(t)=4/(3 t^2)) ===")
    # Center diamond at t_0 (so eta_0 = 3 t_0) with conformal half-width deta = eta_0 * f
    for t0 in [0.22, 0.25, 0.28, 0.30, 0.33, 0.35]:
        eta0 = 3.0 * t0
        for f in [0.25, 0.30, 0.35, 0.40]:
            eta_min = eta0 * (1.0 - f)
            eta_max = eta0 * (1.0 + f)
            tau = (eta_max**3 - eta_min**3) / (27.0 * t0**2)
            a_fn = lambda e, e0=eta0: (e / e0) ** 2
            R_fn = lambda e, e0=eta0, tt0=t0: (4.0 / (3.0 * tt0**2)) * (e0 / e) ** 6

            def num_integrand(e):
                rm = min(e - eta_min, eta_max - e)
                return (a_fn(e) ** 4) * (rm ** 3) * R_fn(e)

            def den_integrand(e):
                rm = min(e - eta_min, eta_max - e)
                return (a_fn(e) ** 4) * (rm ** 3)

            V4 = (4.0 * np.pi / 3.0) * quad(den_integrand, eta_min, eta_max)[0]
            R_vol = quad(num_integrand, eta_min, eta_max)[0] / quad(den_integrand, eta_min, eta_max)[0]
            V4_mink = (np.pi / 24.0) * (tau ** 4)
            print(f"t0={t0:.2f}, f={f:.2f}, deta={eta0*f:.4f}, tau={tau:.4f}, V4={V4:.5f}, V4_mink={V4_mink:.5f}, ratio={V4/V4_mink:.3f}, <R>_vol={R_vol:.3f}, R(t0)={4/(3*t0**2):.3f}")


def test_ds4_and_timing():
    print("\n=== dS_4 Calibration (H=1, R=12) & N=4000 Timing ===")
    rng = np.random.default_rng(42)
    # Conformal dS_4: a(eta) = -1/(H eta), eta < 0.
    H = 1.0
    eta_min, eta_max = -1.5, -0.5
    tau = (1.0 / H) * np.log((-eta_min) / (-eta_max))  # proper time along x=0
    a_ds = lambda e: 1.0 / (-H * e)

    t_start = time.time()
    coords, V4 = sprinkle_conformal_diamond(4000, eta_min, eta_max, a_ds, rng)
    t_sprinkle = time.time() - t_start
    rho = 4000.0 / V4

    t_start = time.time()
    C, I_mat = causal_matrix_and_intervals(coords)
    t_mat = time.time() - t_start

    t_start = time.time()
    res, pc = estimate_bd_curvature(C, I_mat, rho, [0.040, 0.060], past_threshold=200)
    t_bd = time.time() - t_start

    print(f"tau={tau:.4f}, V4={V4:.5f}, rho={rho:.1f}, ell={rho**-0.25:.5f}")
    print(f"Timings (N=4000): sprinkle={t_sprinkle:.3f}s, C@C={t_mat:.3f}s, BD={t_bd:.3f}s, total={t_sprinkle+t_mat+t_bd:.3f}s")
    for eps, d in res.items():
        print(f"  dS_4 eps={eps:.3f}: R_BD={d['mean']:.3f} (true=12.000), n_bulk={d['n_bulk']}")


if __name__ == "__main__":
    test_epoch_averages()
    test_ds4_and_timing()
