import time
import numpy as np
from scipy import integrate

def f4_kernel(n_max, eps):
    """Dowker-Glaser (2013) 4D smeared BD kernel f_4(n, eps)."""
    n = np.arange(n_max + 1, dtype=np.float64)
    q = 1.0 - eps
    r = eps / q
    poly = (
        1.0
        - 9.0 * r * n
        + 8.0 * (r ** 2) * n * (n - 1.0)
        - (4.0 / 3.0) * (r ** 3) * n * (n - 1.0) * (n - 2.0)
    )
    return (q ** n) * poly

def sprinkle_minkowski_diamond(rng, N, tau=1.0):
    u = rng.random(N)
    half = tau / 2.0
    t = np.where(u < 0.5, -half * (1.0 - (2.0 * u) ** 0.25), half * (1.0 - (2.0 * (1.0 - u)) ** 0.25))
    r_max = half - np.abs(t)
    # Uniform in 3-ball
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = r_max * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * radii[:, None]
    order = np.argsort(t)
    return t[order], xyz[order]

def causal_matrix_flat(t, xyz):
    # Strictly upper triangular if t sorted ascending
    dt = t[None, :] - t[:, None]
    dx = xyz[None, :, 0] - xyz[:, None, 0]
    dy = xyz[None, :, 1] - xyz[:, None, 1]
    dz = xyz[None, :, 2] - xyz[:, None, 2]
    d2 = dx * dx + dy * dy + dz * dz
    C = ((dt > 0) & (dt * dt >= d2)).astype(np.float32)
    return C

def ds4_cdf_table(tau=1.0, H=1.0, n_grid=20001):
    eta_p = -np.exp(H * tau / 2.0) / H
    eta_q = -np.exp(-H * tau / 2.0) / H
    eta_0 = 0.5 * (eta_p + eta_q)
    d_eta = 0.5 * (eta_q - eta_p)
    eta = np.linspace(eta_p, eta_q, n_grid)
    r = np.maximum(d_eta - np.abs(eta - eta_0), 0.0)
    pdf = (4.0 * np.pi / 3.0) * (r ** 3) / ((H * eta) ** 4)
    cdf = integrate.cumulative_trapezoid(pdf, eta, initial=0.0)
    V = cdf[-1]
    cdf /= V
    return eta, cdf, eta_0, d_eta, V

def sprinkle_ds4_diamond(rng, N, eta_grid, cdf, eta_0, d_eta):
    u = rng.random(N)
    eta = np.interp(u, cdf, eta_grid)
    r_max = np.maximum(d_eta - np.abs(eta - eta_0), 0.0)
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = r_max * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * radii[:, None]
    order = np.argsort(eta)
    return eta[order], xyz[order]

def bd_smeared_from_C(C, rho, eps, eval_mask, n_max=None):
    # (C @ C)[i, j] = number of elements strictly between i and j (i < j)
    I = C @ C
    if n_max is None:
        n_max = int(I.max()) + 1
    ker = f4_kernel(n_max, eps)
    # For each evaluation element x in eval_mask, look at past y with C[y, x] == 1
    # Note: C is upper triangular, so past of x is column x: C[:, x] == 1
    eval_idx = np.where(eval_mask)[0]
    vals = np.empty(len(eval_idx), dtype=np.float64)
    prefactor = (4.0 / np.sqrt(6.0)) * np.sqrt(rho)
    for m, x in enumerate(eval_idx):
        past = C[:, x] > 0.5
        if not np.any(past):
            vals[m] = prefactor * eps
            continue
        k = I[past, x].astype(np.int32)
        vals[m] = prefactor * eps * (1.0 - eps * np.sum(ker[k]))
    return vals

def main():
    rng = np.random.default_rng(42)
    N = 4000
    tau = 1.0
    eps = 0.15
    V_M = np.pi * tau**4 / 24.0
    rho_M = N / V_M
    eta_grid, cdf, eta_0, d_eta, V_ds = ds4_cdf_table(tau=tau, H=1.0)
    rho_ds = N / V_ds

    # Check both sign conventions and ordering fraction
    t0 = time.time()
    tM, xyzM = sprinkle_minkowski_diamond(rng, N, tau)
    CM = causal_matrix_flat(tM, xyzM)
    r_M = 2.0 * CM.sum() / (N * (N - 1))
    # Evaluate on upper region: t in [0.15, 0.45] (thick past buffer!)
    maskM = (tM >= 0.15) & (tM <= 0.45)
    bM = bd_smeared_from_C(CM, rho_M, eps, maskM)
    dtM = time.time() - t0

    t0 = time.time()
    eta_ds, xyz_ds = sprinkle_ds4_diamond(rng, N, eta_grid, cdf, eta_0, d_eta)
    Cds = causal_matrix_flat(eta_ds, xyz_ds)
    r_ds = 2.0 * Cds.sum() / (N * (N - 1))
    # Proper time in dS_4: t = -log(-eta)
    t_ds = -np.log(-eta_ds)
    mask_ds = (t_ds >= 0.15) & (t_ds <= 0.45)
    bds = bd_smeared_from_C(Cds, rho_ds, eps, mask_ds)
    dtds = time.time() - t0

    print(f"Minkowski (N={N}, V={V_M:.5f}, eval={maskM.sum()}): r={r_M:.6f} (theory 0.050000), BD_mean={bM.mean():.3f} (SE={bM.std()/np.sqrt(len(bM)):.3f}), time={dtM:.2f}s")
    print(f"dS_4      (N={N}, V={V_ds:.5f}, eval={mask_ds.sum()}): r={r_ds:.6f}, BD_mean={bds.mean():.3f} (SE={bds.std()/np.sqrt(len(bds)):.3f}), time={dtds:.2f}s")
    print(f"Sign check: true R_dS = +12.0, got {bds.mean():.3f} (ratio to -12: {bds.mean()/-12.0:.3f}, ratio to +12: {bds.mean()/12.0:.3f})")

    # Also test exact K-partition on Minkowski/dS4 using upper-region points
    # ThinSplit: pick K random subsets with prob eps_split
    for eps_test in [0.15, 0.20, 0.30]:
        bM_e = bd_smeared_from_C(CM, rho_M, eps_test, maskM)
        bds_e = bd_smeared_from_C(Cds, rho_ds, eps_test, mask_ds)
        print(f"eps={eps_test:.2f}: Mink={bM_e.mean():+.3f}, dS_4={bds_e.mean():+.3f}, diff={bds_e.mean()-bM_e.mean():+.3f}")

if __name__ == "__main__":
    main()
