import time
import numpy as np
from scipy import integrate, stats

def bd_weights(th, eps):
    """4D smeared Benincasa-Dowker weights f_4(n, eps) for n = 0..th."""
    n = np.arange(th + 1, dtype=np.float64)
    om = 1.0 - eps
    t = eps / om
    f = (om ** n) * (
        1.0
        - 9.0 * t * n
        + 8.0 * (t ** 2) * (n * (n - 1.0))
        - (4.0 / 3.0) * (t ** 3) * (n * (n - 1.0) * (n - 2.0))
    )
    return f.astype(np.float64)

def make_eta_cdf(f, power, n_grid=20001):
    """Exact CDF grid for p(eta) ~ eta^power * (f - |eta - 1|)^3 on [1-f, 1+f]."""
    eta = np.linspace(1.0 - f, 1.0 + f, n_grid)
    R = f - np.abs(eta - 1.0)
    w = (eta ** power) * (R ** 3)
    cdf = integrate.cumulative_trapezoid(w, eta, initial=0.0)
    V_phys = (4.0 * np.pi / 3.0) * cdf[-1]
    cdf /= cdf[-1]
    return eta, cdf, V_phys

def sample_diamond_from_uniforms(u_eta, u_r, z_dir, phi, f, eta_g, cdf_g):
    """Map unit uniforms to causal diamond coordinates (supports CRN & antithetic)."""
    eta = np.interp(u_eta, cdf_g, eta_g)
    R = f - np.abs(eta - 1.0)
    r = R * (u_r ** (1.0 / 3.0))
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - z_dir * z_dir))
    x = r * sin_t * np.cos(phi)
    y = r * sin_t * np.sin(phi)
    z = r * z_dir
    order = np.argsort(eta)
    return eta[order], x[order], y[order], z[order]

def build_causal_matrix(eta, x, y, z):
    """Fast strictly-upper-triangular float32 causal matrix C (C[i,j]=1 iff i < j)."""
    N = len(eta)
    eta32 = eta.astype(np.float32)
    pos = np.column_stack([x, y, z]).astype(np.float32)
    r2 = np.sum(pos * pos, axis=1)
    # Use BLAS for spatial dot product: dr2[i,j] = r2[i] + r2[j] - 2 pos[i].pos[j]
    # Note: dt^2 - dr2 = (eta_j - eta_i)^2 - r2[i] - r2[j] + 2 pos[i].pos[j]
    # To avoid floating-point cancellation at small separations, compute in Minkowski metric:
    # ds2 = (eta_j - eta_i)^2 - r2_i - r2_j + 2 dot(pos_i, pos_j)
    # Using float32 BLAS matmul for dot product is very fast:
    C = (pos @ (-2.0 * pos.T))  # (N, N) float32, currently -2 r_i . r_j
    C += r2[:, None]
    C += r2[None, :]
    # Now C[i,j] = dr2[i,j]
    dt = eta32[None, :] - eta32[:, None]
    # Actually allocate comparison without extra full matrix:
    bs = 1024
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        dt_b = eta32[None, :] - eta32[i0:i1, None]
        # Causal iff dt > 0 and dr2 <= dt^2
        # Add small eps? No, float32 exact comparison on dt^2 >= dr2
        C[i0:i1, :] = ((dt_b > 0.0) & (dt_b * dt_b >= C[i0:i1, :])).astype(np.float32)
    return C

def compute_bd_bulk_fast(eta, x, y, z, V_phys, eps, th, weights, min_npast=None):
    """Fast BD evaluation ONLY on bulk elements (n_past >= min_npast)."""
    if min_npast is None:
        min_npast = th
    N = len(eta)
    C = build_causal_matrix(eta, x, y, z)
    n_past = C.sum(axis=0).astype(np.int32)
    bulk_idx = np.flatnonzero(n_past >= min_npast)
    if len(bulk_idx) == 0:
        return np.array([]), np.array([]), np.array([])

    # Compute interval counts ONLY for bulk columns!
    L_bulk = C @ C[:, bulk_idx]  # (N, n_bulk) float32
    C_bulk = C[:, bulk_idx]      # (N, n_bulk) float32

    n_bulk = len(bulk_idx)
    S = np.zeros(n_bulk, dtype=np.float64)
    bs = 512
    for b0 in range(0, n_bulk, bs):
        b1 = min(b0 + bs, n_bulk)
        c_b = C_bulk[:, b0:b1] > 0.5
        l_b = L_bulk[:, b0:b1]
        in_rng = c_b & (l_b < th + 0.5)
        rows, cols = np.nonzero(in_rng)
        if len(cols) > 0:
            vals = np.rint(l_b[rows, cols]).astype(np.int32)
            S[b0:b1] = np.bincount(cols, weights=weights[vals], minlength=(b1 - b0))

    rho = N / V_phys
    prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(eps) * np.sqrt(rho)
    R_bd_bulk = prefactor * (1.0 - eps * S)
    return R_bd_bulk, eta[bulk_idx], n_past[bulk_idx]

if __name__ == "__main__":
    eps, th, f = 0.025, 400, 0.75
    weights = bd_weights(th, eps)
    eta_g, cdf_g, V_phys = make_eta_cdf(f, 8)
    rng = np.random.default_rng(42)
    for N in [6000, 8000, 10000]:
        u_eta = rng.random(N)
        u_r = rng.random(N)
        z_dir = rng.uniform(-1.0, 1.0, N)
        phi = rng.uniform(0.0, 2.0 * np.pi, N)
        eta, x, y, z = sample_diamond_from_uniforms(u_eta, u_r, z_dir, phi, f, eta_g, cdf_g)
        t0 = time.perf_counter()
        R_bd, eta_b, np_b = compute_bd_bulk_fast(eta, x, y, z, V_phys, eps, th, weights, min_npast=th)
        dt = time.perf_counter() - t0
        print(f"N={N}: n_bulk={len(R_bd)}, <R_BD>={np.mean(R_bd):+.3f}, <R_true>={np.mean(12/eta_b**6):.3f}, time={dt:.2f}s")
