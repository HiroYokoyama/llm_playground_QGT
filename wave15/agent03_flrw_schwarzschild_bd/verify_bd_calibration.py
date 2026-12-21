import time
import numpy as np


def compute_interval_counts_blas(C_bool):
    """Compute causal interval cardinalities n(x, y) = |I(y, x)| via float32 BLAS C @ C.

    Convention: C[i, j] = 1 if j < i (point j is in the causal past of point i).
    Then (C @ C)[i, j] = sum_k C[i, k] C[k, j] = |{k : j < k < i}|.
    """
    C_f32 = C_bool.astype(np.float32, copy=False)
    I_f32 = C_f32 @ C_f32
    return np.rint(I_f32).astype(np.int32)


def dg4_f_matrix(n, eps):
    """Exact Dowker-Glaser 4D smearing kernel f_4(n, eps).

    f_4(n, eps) = (1 - eps)^n * [ 1 - 9 x + 8 x(x - d) - (4/3) x(x - d)(x - 2d) ]
    where d = eps / (1 - eps) and x = n * d.
    Note: n(n-1) d^2 = x(x - d), n(n-1)(n-2) d^3 = x(x - d)(x - 2d).
    """
    q = 1.0 - eps
    d = eps / q
    nf = n.astype(np.float64)
    x = nf * d
    poly = 1.0 - 9.0 * x + 8.0 * x * (x - d) - (4.0 / 3.0) * x * (x - d) * (x - 2.0 * d)
    return np.power(q, nf) * poly


def dg4_curvature_bulk(C_bool, I_int, rho, eps, bulk_mask):
    """Evaluate 4D Dowker-Glaser BD Ricci scalar estimator R_hat(x) on bulk_mask elements.

    In standard GR convention where dS_4 has R = +12 H^2 > 0:
        B_eps^(4)(1)(x) = (4 / sqrt(6)) * sqrt(rho * eps) * ( -1 + eps * sum_{y<x} f_4(n(x,y), eps) )
        R_hat(x) = -2 * B_eps^(4)(1)(x) = (8 / sqrt(6)) * sqrt(rho * eps) * ( 1 - eps * sum_{y<x} f_4(n(x,y), eps) )
    """
    prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(rho * eps)
    # Only sum over causal past y < x for bulk elements x
    C_sub = C_bool[bulk_mask]
    I_sub = I_int[bulk_mask]
    # Vectorized f_4 only on True entries for speed
    rows, cols = np.nonzero(C_sub)
    n_vals = I_sub[rows, cols]
    f_vals = dg4_f_matrix(n_vals, eps)
    sums = np.zeros(C_sub.shape[0], dtype=np.float64)
    np.add.at(sums, rows, f_vals)
    R_hat = prefactor * (1.0 - eps * sums)
    return R_hat


def sample_minkowski_diamond(N, tau=1.0, rng=None):
    """Uniform sprinkling into 4D Minkowski causal diamond of proper time tau."""
    if rng is None:
        rng = np.random.default_rng()
    half = tau / 2.0
    # 1D PDF for t in [-half, half]: p(t) ~ (half - |t|)^3
    # For u = |t|/half in [0, 1], p(u) ~ (1-u)^3 => CDF of (1-u) is (1-u)^4
    s = rng.choice([-1.0, 1.0], size=N)
    v = rng.random(N) ** 0.25  # 1 - u
    t = s * half * (1.0 - v)
    R_t = half - np.abs(t)
    # Uniform in 3-ball of radius R_t
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = R_t * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * radii[:, None]
    # Sort by time coordinate (topological order)
    order = np.argsort(t)
    t, xyz = t[order], xyz[order]
    vol = (np.pi / 24.0) * (tau ** 4)
    rho = N / vol
    return t, xyz, rho, vol


def sample_ds4_diamond(N, H=0.8, tau=1.0, rng=None):
    """Exact conformally flat sprinkling into 4D de Sitter causal diamond of proper time tau.

    ds^2 = -dt^2 + exp(2Ht) dx^2 = (1/(H eta))^2 (-deta^2 + dx^2), eta = -exp(-Ht)/H < 0.
    """
    if rng is None:
        rng = np.random.default_rng()
    t_min, t_max = -tau / 2.0, tau / 2.0
    eta_min = -np.exp(-H * t_min) / H
    eta_max = -np.exp(-H * t_max) / H
    eta_mid = 0.5 * (eta_min + eta_max)
    # Exact 1D PDF for eta: p(eta) ~ a(eta)^4 * R_diam(eta)^3 = (-H*eta)^{-4} * min(eta-eta_min, eta_max-eta)^3
    grid = np.linspace(eta_min, eta_max, 20001)
    r_grid = np.minimum(grid - eta_min, eta_max - grid)
    a_grid = -1.0 / (H * grid)
    pdf = (a_grid ** 4) * (r_grid ** 3)
    # Compute exact volume: int (4/3 pi) r^3 a^4 deta
    vol = (4.0 * np.pi / 3.0) * np.trapezoid(pdf, grid)
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    u = rng.random(N)
    eta = np.interp(u, cdf, grid)
    R_e = np.minimum(eta - eta_min, eta_max - eta)
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = R_e * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * radii[:, None]
    order = np.argsort(eta)
    eta, xyz = eta[order], xyz[order]
    rho = N / vol
    return eta, xyz, rho, vol


def causal_matrix_conformally_flat(eta, xyz):
    """Exact causal matrix C[i, j] = 1 if j < i in conformally flat coordinates."""
    # float32 difference for speed, check if precision is adequate
    e = eta.astype(np.float32)
    x = xyz[:, 0].astype(np.float32)
    y = xyz[:, 1].astype(np.float32)
    z = xyz[:, 2].astype(np.float32)
    de = e[:, None] - e[None, :]
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    dz = z[:, None] - z[None, :]
    return (de > 0) & (de * de > dx * dx + dy * dy + dz * dz)


def get_bulk_mask(C_bool, min_past_frac=0.15):
    """Select bulk-core elements with enough causal past to avoid boundary truncation."""
    N = C_bool.shape[0]
    past_counts = C_bool.sum(axis=1)
    # Also exclude elements very close to the future boundary if desired
    return past_counts >= int(min_past_frac * N)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N = 3000
    tau = 1.0
    for eps in [0.04, 0.06]:
        t0 = time.time()
        # Minkowski
        t_m, x_m, rho_m, vol_m = sample_minkowski_diamond(N, tau, rng)
        C_m = causal_matrix_conformally_flat(t_m, x_m)
        I_m = compute_interval_counts_blas(C_m)
        b_m = get_bulk_mask(C_m, 0.25)
        R_m = dg4_curvature_bulk(C_m, I_m, rho_m, eps, b_m)
        r_m = float(C_m.sum()) / (N * (N - 1) / 2.0)

        # dS_4 with H=0.8 (exact R = 12 * 0.64 = 7.68)
        H = 0.8
        t_d, x_d, rho_d, vol_d = sample_ds4_diamond(N, H, tau, rng)
        C_d = causal_matrix_conformally_flat(t_d, x_d)
        I_d = compute_interval_counts_blas(C_d)
        b_d = get_bulk_mask(C_d, 0.25)
        R_d = dg4_curvature_bulk(C_d, I_d, rho_d, eps, b_d)
        r_d = float(C_d.sum()) / (N * (N - 1) / 2.0)
        dt = time.time() - t0
        print(f"eps={eps:.3f} (N={N}, time={dt:.2f}s):")
        print(f"  Minkowski: vol={vol_m:.5f}, rho={rho_m:.1f}, r={r_m:.5f}, n_bulk={b_m.sum()}, mean R_hat={R_m.mean():.3f} (SE={R_m.std(ddof=1)/np.sqrt(b_m.sum()):.3f})")
        print(f"  dS_4(H={H}, R=7.68): vol={vol_d:.5f}, rho={rho_d:.1f}, r={r_d:.5f}, n_bulk={b_d.sum()}, mean R_hat={R_d.mean():.3f} (SE={R_d.std(ddof=1)/np.sqrt(b_d.sum()):.3f})")
