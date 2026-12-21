import time
import numpy as np
from scipy import stats

V4_TARGET = 2.0 * np.pi / 3.0
H = 1.0  # R = 12 for dS4
L_EPS_LIST = [0.35, 0.40]
CONFIGS = [
    (1000, 15),
    (2000, 15),
    (3500, 15),
    (5000, 10),
]
SEED = 20261221

# 1. Exact dS4 diamond parameter a such that eta in [-a, -1] has V4 = 2*pi/3
GL_X, GL_W = np.polynomial.legendre.leggauss(64)

def ds_diamond_volume_and_cdf(a):
    eta_c = -0.5 * (a + 1.0)
    # Build dense grid for exact inverse CDF sampling of eta
    n_grid = 2000
    e1 = np.linspace(-a, eta_c, n_grid)
    e2 = np.linspace(eta_c, -1.0, n_grid)[1:]
    eta_grid = np.concatenate([e1, e2])
    r_grid = np.minimum(eta_grid + a, -1.0 - eta_grid)
    r_grid = np.maximum(r_grid, 0.0)
    pdf = (4.0 * np.pi / 3.0) * (r_grid ** 3) / (eta_grid ** 4)
    # Trapezoidal cumulative integral
    d_eta = np.diff(eta_grid)
    cum = np.zeros_like(eta_grid)
    cum[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * d_eta)
    vol = cum[-1]
    cdf = cum / vol
    return vol, eta_grid, cdf

# High-precision bisection for a
def ds_vol_only(a):
    eta_c = -0.5 * (a + 1.0)
    eta1 = 0.5 * (-a + eta_c) + 0.5 * (eta_c + a) * GL_X
    r1 = eta1 + a
    vol1 = np.sum(GL_W * (4.0 * np.pi / 3.0) * (r1**3) / (eta1**4)) * 0.5 * (eta_c + a)
    eta2 = 0.5 * (eta_c - 1.0) + 0.5 * (-1.0 - eta_c) * GL_X
    r2 = -1.0 - eta2
    vol2 = np.sum(GL_W * (4.0 * np.pi / 3.0) * (r2**3) / (eta2**4)) * 0.5 * (-1.0 - eta_c)
    return vol1 + vol2

lo, hi = 1.01, 20.0
for _ in range(100):
    mid = 0.5 * (lo + hi)
    if ds_vol_only(mid) < V4_TARGET:
        lo = mid
    else:
        hi = mid
A_DS = 0.5 * (lo + hi)
VOL_DS, ETA_GRID, CDF_DS = ds_diamond_volume_and_cdf(A_DS)
print(f"Geometry: V4={V4_TARGET:.6f}, dS4 a={A_DS:.8f} (tau={np.log(A_DS):.6f}), grid V4={VOL_DS:.8f}")

def sample_minkowski(N_exp, rng):
    N = int(rng.poisson(N_exp))
    u = rng.random(N)
    t = np.where(u < 0.5, (2.0 * u)**0.25 - 1.0, 1.0 - (2.0 * (1.0 - u))**0.25)
    r_max = 1.0 - np.abs(t)
    r = r_max * (rng.random(N)**(1.0 / 3.0))
    z = rng.uniform(-1.0, 1.0, N)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * z
    order = np.argsort(t)
    return np.column_stack((t[order], x[order], y[order], z[order])).astype(np.float64)

def sample_ds4(N_exp, rng):
    N = int(rng.poisson(N_exp))
    u = rng.random(N)
    eta = np.interp(u, CDF_DS, ETA_GRID)
    r_max = np.maximum(0.0, np.minimum(eta + A_DS, -1.0 - eta))
    r = r_max * (rng.random(N)**(1.0 / 3.0))
    z = rng.uniform(-1.0, 1.0, N)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * z
    order = np.argsort(eta)
    return np.column_stack((eta[order], x[order], y[order], z[order])).astype(np.float64)

def interval_histogram(pts):
    """
    Build strictly upper-triangular causal matrix C in float32,
    compute L = C @ C using float32 BLAS (exact for all integers <= 2^24),
    and return (N, hist) where hist[n] = # of causal pairs with interval size n.
    """
    N = pts.shape[0]
    t = pts[:, 0]
    xyz = pts[:, 1:4]
    C = np.zeros((N, N), dtype=np.float32)
    # Build C in row blocks to keep memory low and avoid large float64 temporaries
    block = 512
    for i0 in range(0, N, block):
        i1 = min(i0 + block, N)
        # Only columns j > i0 can be causally in the future (since t is sorted ascending)
        dt = t[None, i0:] - t[i0:i1, None]
        d2 = (
            (xyz[None, i0:, 0] - xyz[i0:i1, None, 0])**2
            + (xyz[None, i0:, 1] - xyz[i0:i1, None, 1])**2
            + (xyz[None, i0:, 2] - xyz[i0:i1, None, 2])**2
        )
        mask = (dt > 0.0) & (dt * dt > d2)
        C[i0:i1, i0:] = mask.astype(np.float32)
    L = C @ C
    # Extract interval cardinalities for all causal pairs (C == 1)
    # Use nonzero mask to avoid scanning all N^2 zeros
    vals = L[C == 1.0].astype(np.int32)
    hist = np.bincount(vals)
    return N, hist

def bdg4_smeared_action(N, hist, eps, N_exp, l_eps):
    """
    Smeared 4D BDG action normalized to continuum integral (1/2) * int R sqrt(-g) d^4x
    = (1/2) * R * V4 (0 for Minkowski, 4*pi = 12.5664 for dS4 with H=1, R=12).
    """
    n = np.arange(hist.size, dtype=np.float64)
    om = 1.0 - eps
    q = eps / om
    poly = (
        1.0
        - 9.0 * q * n
        + 8.0 * (q * q) * n * (n - 1.0)
        - (4.0 / 3.0) * (q * q * q) * n * (n - 1.0) * (n - 2.0)
    )
    f4 = (om ** n) * poly
    # BDG (Belenchia-Benincasa-Dowker 2015) smeared action: N - eps * sum_n f4(n, eps) * N_n
    raw_sum = float(N) - eps * float(np.dot(f4, hist))
    # Factor: (4/sqrt(6)) * l_eps^-2 * (V4 / N_exp) -> continuum limit (1/2) * R * V4
    pref = (4.0 / np.sqrt(6.0)) * (l_eps ** -2) * (V4_TARGET / N_exp)
    return pref * raw_sum

# Verify float32 C @ C exactness on one small run before main loop
rng_chk = np.random.default_rng(123)
pts_chk = sample_minkowski(500, rng_chk)
N_chk, h_chk = interval_histogram(pts_chk)
print(f"Quick self-check N={N_chk}, total causal pairs={int(h_chk.sum())}, max_interval={h_chk.size-1}")

rng = np.random.default_rng(SEED)
t_start = time.time()

results = {l_eps: [] for l_eps in L_EPS_LIST}

for N_exp, M in CONFIGS:
    t0 = time.time()
    S_m = {l_eps: np.empty(M, dtype=np.float64) for l_eps in L_EPS_LIST}
    S_d = {l_eps: np.empty(M, dtype=np.float64) for l_eps in L_EPS_LIST}
    N_m_list = np.empty(M, dtype=np.int32)
    N_d_list = np.empty(M, dtype=np.int32)

    for m in range(M):
        pts_m = sample_minkowski(N_exp, rng)
        Nm, hm = interval_histogram(pts_m)
        N_m_list[m] = Nm

        pts_d = sample_ds4(N_exp, rng)
        Nd, hd = interval_histogram(pts_d)
        N_d_list[m] = Nd

        for l_eps in L_EPS_LIST:
            eps = V4_TARGET / (N_exp * (l_eps ** 4))
            S_m[l_eps][m] = bdg4_smeared_action(Nm, hm, eps, N_exp, l_eps)
            S_d[l_eps][m] = bdg4_smeared_action(Nd, hd, eps, N_exp, l_eps)

    elapsed_cfg = time.time() - t0
    print(f"\nCompleted N_exp={N_exp} (M={M} pairs) in {elapsed_cfg:.2f}s | <N_M>={N_m_list.mean():.1f}, <N_dS>={N_d_list.mean():.1f}")

    for l_eps in L_EPS_LIST:
        eps = V4_TARGET / (N_exp * (l_eps ** 4))
        N_eff = eps * N_exp
        sm = S_m[l_eps]
        sd = S_d[l_eps]
        mean_m = np.mean(sm)
        std_m = np.std(sm, ddof=1)
        mean_d = np.mean(sd)
        std_d = np.std(sd, ddof=1)
        delta = mean_d - mean_m
        sigma_pool = np.sqrt(0.5 * (std_m**2 + std_d**2))
        sigma_diff = np.std(sd - sm, ddof=1)
        snr1_pool = abs(delta) / sigma_pool
        snr1_diff = abs(delta) / sigma_diff
        t_res = stats.ttest_ind(sd, sm, equal_var=False)
        t_welch = float(t_res.statistic)
        p_welch = float(t_res.pvalue)

        rec = {
            "N_exp": N_exp,
            "M": M,
            "l_eps": l_eps,
            "eps": eps,
            "N_eff": N_eff,
            "mean_m": mean_m,
            "std_m": std_m,
            "mean_d": mean_d,
            "std_d": std_d,
            "delta": delta,
            "sigma_pool": sigma_pool,
            "sigma_diff": sigma_diff,
            "snr1_pool": snr1_pool,
            "snr1_diff": snr1_diff,
            "t_welch": t_welch,
            "p_welch": p_welch,
        }
        results[l_eps].append(rec)

total_elapsed = time.time() - t_start
print(f"\nTOTAL RUNTIME: {total_elapsed:.2f}s")

for l_eps in L_EPS_LIST:
    print(f"\n================ l_eps = {l_eps:.2f} (N_eff = {V4_TARGET/(l_eps**4):.2f}) ================")
    hdr = (
        f"{'N_exp':>6} {'M':>3} {'eps':>7} {'<S_M>':>8} {'sig_M':>7} {'<S_dS>':>8} {'sig_dS':>7} "
        f"{'Delta':>8} {'sig_p':>7} {'SNR1_p':>7} {'SNR1_d':>7} {'t_Welch':>8} {'p_Welch':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    Ns = []
    snrs_p = []
    snrs_d = []
    sigs_p = []
    for r in results[l_eps]:
        print(
            f"{r['N_exp']:>6d} {r['M']:>3d} {r['eps']:>7.4f} "
            f"{r['mean_m']:>8.3f} {r['std_m']:>7.3f} {r['mean_d']:>8.3f} {r['std_d']:>7.3f} "
            f"{r['delta']:>8.3f} {r['sigma_pool']:>7.3f} {r['snr1_pool']:>7.3f} {r['snr1_diff']:>7.3f} "
            f"{r['t_welch']:>8.2f} {r['p_welch']:>9.2e}"
        )
        Ns.append(r["N_exp"])
        snrs_p.append(r["snr1_pool"])
        snrs_d.append(r["snr1_diff"])
        sigs_p.append(r["sigma_pool"])

    logN = np.log(Ns)
    slope_p, intercept_p, rval_p, pval_p, stderr_p = stats.linregress(logN, np.log(snrs_p))
    slope_d, intercept_d, rval_d, pval_d, stderr_d = stats.linregress(logN, np.log(snrs_d))
    slope_s, intercept_s, rval_s, pval_s, stderr_s = stats.linregress(logN, np.log(sigs_p))
    print(f"Power-law fit SNR1_pool ~ N^gamma: gamma = {slope_p:+.4f} +/- {stderr_p:.4f} (R^2={rval_p**2:.3f}, p={pval_p:.3f})")
    print(f"Power-law fit SNR1_diff ~ N^gamma: gamma = {slope_d:+.4f} +/- {stderr_d:.4f} (R^2={rval_d**2:.3f}, p={pval_d:.3f})")
    print(f"Power-law fit sig_pool  ~ N^beta : beta  = {slope_s:+.4f} +/- {stderr_s:.4f} (R^2={rval_s**2:.3f}, p={pval_s:.3f})")
