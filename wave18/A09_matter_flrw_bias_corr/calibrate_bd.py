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
    """Build exact CDF grid for p(eta) ~ eta^power * (f - |eta - 1|)^3 on [1-f, 1+f]."""
    eta = np.linspace(1.0 - f, 1.0 + f, n_grid)
    R = f - np.abs(eta - 1.0)
    w = (eta ** power) * (R ** 3)
    cdf = integrate.cumulative_trapezoid(w, eta, initial=0.0)
    V_phys = (4.0 * np.pi / 3.0) * cdf[-1]
    cdf /= cdf[-1]
    return eta, cdf, V_phys

def sample_diamond(N, f, power, rng, eta_grid, cdf_grid):
    """Sample N points in causal diamond eta in [1-f, 1+f], r <= f - |eta-1|."""
    u_eta = rng.random(N)
    eta = np.interp(u_eta, cdf_grid, eta_grid)
    R = f - np.abs(eta - 1.0)
    r = R * (rng.random(N) ** (1.0 / 3.0))
    # Uniform on S^2
    z = rng.uniform(-1.0, 1.0, N)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    x = r * sin_t * np.cos(phi)
    y = r * sin_t * np.sin(phi)
    z = r * z
    # Sort by eta (ascending) so C is strictly upper triangular
    order = np.argsort(eta)
    return eta[order], x[order], y[order], z[order]

def compute_bd_local(eta, x, y, z, V_phys, eps, th, weights, bulk_frac=0.5):
    """Compute per-element R_BD(i) using float32 BLAS C @ C."""
    N = len(eta)
    # Build strictly upper-triangular causal matrix C in float32
    # Split into chunks to keep peak memory small for spatial distance
    eta32 = eta.astype(np.float32)
    x32 = x.astype(np.float32)
    y32 = y.astype(np.float32)
    z32 = z.astype(np.float32)
    C = np.zeros((N, N), dtype=np.float32)
    bs = 1024
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        dt = eta32[None, :] - eta32[i0:i1, None]  # (bs, N), j - i
        dx = x32[None, :] - x32[i0:i1, None]
        dy = y32[None, :] - y32[i0:i1, None]
        dz = z32[None, :] - z32[i0:i1, None]
        dr2 = dx * dx + dy * dy + dz * dz
        mask = (dt > 0.0) & (dt * dt >= dr2)
        C[i0:i1, :] = mask.astype(np.float32)

    # Interval counts: L[i, j] = #{k : i < k < j}
    L = C @ C
    # For element j (column j), sum over past elements i < j with L[i, j] <= th
    # Use vectorized bincount or row/col weighting
    rho = N / V_phys
    prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(eps) * np.sqrt(rho)
    #Wait: check sign and factor of 2!
    # Sum_{i < j} f_4(L[i,j], eps)
    # Note: we must restrict to C[i,j] == 1! (L[i,j] can only be > 0 if C[i,j]==1,
    # EXCEPT for links where L[i,j] == 0, which also occurs when C[i,j] == 0!)
    # Crucial: apply mask C == 1!
    S = np.zeros(N, dtype=np.float64)
    # Compute column-by-column in chunks to avoid huge temporary arrays
    for j0 in range(0, N, bs):
        j1 = min(j0 + bs, N)
        c_blk = C[:, j0:j1] > 0.5
        l_blk = L[:, j0:j1]
        in_range = c_blk & (l_blk < th + 0.5)
        rows, cols = np.nonzero(in_range)
        vals = np.rint(l_blk[rows, cols]).astype(np.int32)
        w_vals = weights[vals]
        np.add.at(S[j0:j1], cols, w_vals)

    R_bd = prefactor * (1.0 - eps * S)
    return R_bd

def run_calibration(N=6000, M=10, f=0.75, eps=0.025, th=400):
    weights = bd_weights(th, eps)
    models = [
        ("Mink", 0),
        ("Rad",  4),
        ("Mat",  8),
    ]
    grids = {name: make_eta_cdf(f, pwr) for name, pwr in models}
    rng = np.random.default_rng(12345)

    print(f"=== Calibration: N={N}, M={M}, f={f}, eps={eps}, th={th} ===")
    for name, pwr in models:
        eta_g, cdf_g, V_phys = grids[name]
        # True R(eta) = 6 a''/a^3: 0 for Mink/Rad, 12/eta^6 for Mat
        t0 = time.perf_counter()
        means_all = []
        means_top = []
        means_rtrue = []
        for m in range(M):
            eta, x, y, z = sample_diamond(N, f, pwr, rng, eta_g, cdf_g)
            R_bd = compute_bd_local(eta, x, y, z, V_phys, eps, th, weights)
            # Standard bulk cut: exclude elements near the past boundary (eta - (1-f) small)
            # e.g. top half or bulk with tau_past > threshold, let's inspect both!
            tau_min = 1.0 - f
            r = np.sqrt(x*x + y*y + z*z)
            # proper-time depth from past tip: sqrt((eta - tau_min)^2 - r^2)
            # Look at upper 30% of eta (or bulk: eta in [1.0, 1+0.5f]?)
            mask_bulk = (eta > 1.0 - 0.1 * f) & (eta < 1.0 + 0.6 * f) & ((f - np.abs(eta - 1.0)) - r > 0.15 * f)
            mask_upper = (eta > 1.0) & ((f - np.abs(eta - 1.0)) - r > 0.1 * f)
            means_all.append(np.mean(R_bd[mask_bulk]))
            means_top.append(np.mean(R_bd[mask_upper]))
            if name == "Mat":
                means_rtrue.append(np.mean(12.0 / (eta[mask_bulk] ** 6)))
            else:
                means_rtrue.append(0.0)
        dt = time.perf_counter() - t0
        m_a, se_a = np.mean(means_all), np.std(means_all, ddof=1) / np.sqrt(M)
        m_t, se_t = np.mean(means_top), np.std(means_top, ddof=1) / np.sqrt(M)
        rt = np.mean(means_rtrue)
        print(f"{name:4s} | V_phys={V_phys:.4f} | bulk <R_BD>={m_a:+.3f} ± {se_a:.3f} (R_true={rt:.3f}) | upper <R_BD>={m_t:+.3f} ± {se_t:.3f} | {dt:.1f}s")

if __name__ == "__main__":
    run_calibration(N=4000, M=8, f=0.75, eps=0.025, th=400)
