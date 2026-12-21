import time
import numpy as np
from scipy import stats

def sample_flrw_diamond(rng, N, geom, tau=1.0, H0_tau=0.75):
    """
    Exact Poisson-fixed-N sprinkling into a 4D spatially flat FLRW causal diamond
    with proper time tau and Hubble rate H0 at the diamond center t0.
    geom in {'minkowski', 'matter', 'radiation'}
    """
    if geom == 'minkowski':
        eta_minus, eta_plus = 0.0, tau
        def a_of_eta(e):
            return np.ones_like(e)
    elif geom == 'matter':
        # a(t) = (t/t0)^(2/3), H0 = 2/(3*t0) => t0 = 2*tau / (3*H0_tau)
        t0 = 2.0 * tau / (3.0 * H0_tau)
        t_minus = t0 - 0.5 * tau
        t_plus = t0 + 0.5 * tau
        assert t_minus > 0, f"Matter t_minus <= 0: {t_minus}"
        eta_minus = 3.0 * (t0 ** (2.0/3.0)) * (t_minus ** (1.0/3.0))
        eta_plus = 3.0 * (t0 ** (2.0/3.0)) * (t_plus ** (1.0/3.0))
        def a_of_eta(e):
            return (e / (3.0 * t0)) ** 2
    elif geom == 'radiation':
        # a(t) = (t/t0)^(1/2), H0 = 1/(2*t0) => t0 = tau / (2*H0_tau)
        t0 = tau / (2.0 * H0_tau)
        t_minus = t0 - 0.5 * tau
        t_plus = t0 + 0.5 * tau
        assert t_minus > 0, f"Radiation t_minus <= 0: {t_minus}"
        eta_minus = 2.0 * (t0 ** 0.5) * (t_minus ** 0.5)
        eta_plus = 2.0 * (t0 ** 0.5) * (t_plus ** 0.5)
        def a_of_eta(e):
            return e / (2.0 * t0)
    else:
        raise ValueError(geom)

    # Fine grid inverse CDF for eta
    grid = np.linspace(eta_minus, eta_plus, 4096)
    r_max_grid = np.minimum(grid - eta_minus, eta_plus - grid)
    pdf = (a_of_eta(grid) ** 4) * (r_max_grid ** 3)
    cdf = np.cumsum(pdf)
    cdf = cdf / cdf[-1]

    u_eta = rng.random(N)
    eta = np.interp(u_eta, cdf, grid)
    r_max = np.minimum(eta - eta_minus, eta_plus - eta)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))

    vec = rng.normal(size=(N, 3))
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    xyz = (vec / norms) * r[:, None]

    # Sort by conformal time
    order = np.argsort(eta)
    eta = eta[order]
    xyz = xyz[order]
    return eta, xyz, (eta_minus, eta_plus)

def causal_matrix(eta, xyz):
    dt = eta[None, :] - eta[:, None]  # dt[i, j] = eta_j - eta_i
    diff = xyz[None, :, :] - xyz[:, None, :]
    dr2 = np.sum(diff * diff, axis=2)
    C = (dt > 0) & (dt * dt > dr2)
    return C

def interval_counts_bd4(C):
    """Exact 4D Benincasa-Dowker interval counts N1..N4 using uint16/int32 matmul."""
    Ci = C.astype(np.int32)
    # K[i, j] = number of elements strictly between i and j (for i < j)
    K = Ci @ Ci
    N = C.shape[0]
    n1 = int(np.sum(C & (K == 0)))
    n2 = int(np.sum(C & (K == 1)))
    n3 = int(np.sum(C & (K == 2)))
    n4 = int(np.sum(C & (K == 3)))
    bd = N - n1 + 9 * n2 - 16 * n3 + 8 * n4
    return n1, n2, n3, n4, bd

def main():
    rng = np.random.default_rng(42)
    N = 400
    M = 25
    H0_tau = 0.65
    t0 = time.time()
    results = {}
    for geom in ['minkowski', 'matter', 'radiation']:
        bds, n1s, n2s = [], [], []
        for _ in range(M):
            eta, xyz, _ = sample_flrw_diamond(rng, N, geom, tau=1.0, H0_tau=H0_tau)
            C = causal_matrix(eta, xyz)
            n1, n2, n3, n4, bd = interval_counts_bd4(C)
            bds.append(bd)
            n1s.append(n1)
            n2s.append(n2)
        results[geom] = (np.array(bds), np.array(n1s), np.array(n2s))
        print(f"{geom:10s}: mean N1={np.mean(n1s):.1f} +/- {np.std(n1s):.1f}, "
              f"mean N2={np.mean(n2s):.1f}, mean BD={np.mean(bds):.1f} +/- {np.std(bds):.1f}")
    print(f"Elapsed: {time.time() - t0:.2f}s")
    for g1, g2 in [('matter', 'minkowski'), ('matter', 'radiation'), ('radiation', 'minkowski')]:
        t, p = stats.ttest_ind(results[g1][0], results[g2][0], equal_var=False)
        t1, p1 = stats.ttest_ind(results[g1][1], results[g2][1], equal_var=False)
        print(f"  {g1} vs {g2}: BD t={t:+.2f} (p={p:.3e}) | N1 t={t1:+.2f} (p={p1:.3e})")

if __name__ == '__main__':
    main()
