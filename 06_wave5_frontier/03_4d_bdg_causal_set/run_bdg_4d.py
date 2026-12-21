import time
import numpy as np
from scipy import integrate, optimize, special

# --- Constants ---
TAU_MINK = 2.0
V4_TARGET = np.pi / 24.0 * (TAU_MINK ** 4)  # 2*pi/3 = 2.0943951...
ZETA4 = 4.0 / np.sqrt(6.0)
C4 = np.array([1.0, -9.0, 16.0, -8.0], dtype=np.float64)
EPS_LIST = [1.0, 0.3, 0.15, 0.08]


def ds_volume(delta, H):
    eta0 = -1.0 / H
    def integrand(eta):
        r_max = delta - abs(eta - eta0)
        return (4.0 * np.pi / 3.0) * (r_max ** 3) / ((H * eta) ** 4)
    val1, _ = integrate.quad(integrand, eta0 - delta, eta0, epsabs=1e-13, epsrel=1e-13)
    val2, _ = integrate.quad(integrand, eta0, eta0 + delta, epsabs=1e-13, epsrel=1e-13)
    return val1 + val2


def solve_delta(H, v_target=V4_TARGET):
    f = lambda d: ds_volume(d, H) - v_target
    return optimize.brentq(f, 1e-6, (1.0 / H) * (1.0 - 1e-7), xtol=1e-12)


def make_eta_cdf(H, delta, n_grid=20000):
    eta0 = -1.0 / H
    etas = np.linspace(eta0 - delta, eta0 + delta, n_grid)
    r_max = delta - np.abs(etas - eta0)
    pdf = (r_max ** 3) / ((H * etas) ** 4)
    pdf = np.maximum(pdf, 0.0)
    cdf = np.zeros_like(etas)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(etas))
    cdf /= cdf[-1]
    return etas, cdf


def sprinkle_minkowski(rng, N_exp, tau=TAU_MINK):
    N = rng.poisson(N_exp)
    half = 0.5 * tau
    # Marginal PDF of t on [-half, half] is proportional to (half - |t|)^3
    u = rng.random(N)
    # Inverse CDF for symmetric (1-|s|)^3: CDF(s) = 0.5*(1-s)^4 for s<0, 1-0.5*(1-s)^4 for s>0
    t = np.empty(N, dtype=np.float64)
    m = u < 0.5
    t[m] = -half * (1.0 - (2.0 * u[m]) ** 0.25)
    t[~m] = half * (1.0 - (2.0 * (1.0 - u[~m])) ** 0.25)
    r_max = half - np.abs(t)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    cos_th = rng.uniform(-1.0, 1.0, size=N)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
    x = np.empty((N, 3), dtype=np.float64)
    x[:, 0] = r * sin_th * np.cos(phi)
    x[:, 1] = r * sin_th * np.sin(phi)
    x[:, 2] = r * cos_th
    order = np.argsort(t)
    return t[order], x[order]


def sprinkle_ds(rng, N_exp, H, delta, etas, cdf):
    N = rng.poisson(N_exp)
    eta0 = -1.0 / H
    u = rng.random(N)
    eta = np.interp(u, cdf, etas)
    r_max = delta - np.abs(eta - eta0)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    cos_th = rng.uniform(-1.0, 1.0, size=N)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
    x = np.empty((N, 3), dtype=np.float64)
    x[:, 0] = r * sin_th * np.cos(phi)
    x[:, 1] = r * sin_th * np.sin(phi)
    x[:, 2] = r * cos_th
    order = np.argsort(eta)
    return eta[order], x[order]


def interval_histogram(t, x):
    """Returns (N, hist) where hist[n] = number of causal pairs y < x with n intervening elements."""
    N = t.shape[0]
    dt = t[None, :] - t[:, None]
    # Fast squared Euclidean distance using dot product
    r2 = (np.sum(x * x, axis=1)[:, None] + np.sum(x * x, axis=1)[None, :]) - 2.0 * (x @ x.T)
    C = ((dt > 0.0) & (dt * dt >= r2)).astype(np.float32)
    # Matrix multiply gives exact count of k with i < k < j (exact in float32 up to 2^24)
    C2 = C @ C
    mask = C > 0.5
    n_vals = np.rint(C2[mask]).astype(np.int64)
    hist = np.bincount(n_vals)
    return N, hist


def compute_f4(n_max, eps):
    n = np.arange(n_max, dtype=np.float64)
    if eps >= 1.0:
        f = np.zeros(n_max, dtype=np.float64)
        for i in range(4):
            if i < n_max:
                f[i] = C4[i]
        return f
    q = 1.0 - eps
    # Compute terms carefully to avoid 0^negative warnings
    f = C4[0] * (q ** n)
    # i=2 (k=1): -9 * n * eps * q^(n-1)
    if n_max > 1:
        f[1:] += C4[1] * n[1:] * eps * (q ** (n[1:] - 1.0))
    # i=3 (k=2): +16 * n*(n-1)/2 * eps^2 * q^(n-2)
    if n_max > 2:
        f[2:] += C4[2] * (0.5 * n[2:] * (n[2:] - 1.0)) * (eps ** 2) * (q ** (n[2:] - 2.0))
    # i=4 (k=3): -8 * n*(n-1)*(n-2)/6 * eps^3 * q^(n-3)
    if n_max > 3:
        f[3:] += C4[3] * (n[3:] * (n[3:] - 1.0) * (n[3:] - 2.0) / 6.0) * (eps ** 3) * (q ** (n[3:] - 3.0))
    return f


def action_from_hist(N, hist, eps, l2):
    n_max = len(hist)
    f = compute_f4(n_max, eps)
    # S_eps = zeta_4 * l^2 * [ eps^(1/2) * N - eps^(3/2) * sum_{y<x} f_4(n(x,y), eps) ]
    return ZETA4 * l2 * ((eps ** 0.5) * N - (eps ** 1.5) * np.dot(hist, f))


def bdg_flat_exact(N, V4=V4_TARGET):
    term1 = (3.0 * (2.0 * N - 1.0) / (2.0 * np.sqrt(N))) * np.sqrt(np.pi) * special.erf(np.sqrt(N))
    term2 = -3.0 * (np.euler_gamma - np.exp(-N) + special.exp1(N) + np.log(N))
    l2 = np.sqrt(V4 / N)
    return ZETA4 * l2 * (term1 + term2)


def run_ensemble(N_exp=1200, M=40, seed=20261221):
    rng = np.random.default_rng(seed)
    rho = N_exp / V4_TARGET
    l = rho ** (-0.25)
    l2 = l * l

    print("=" * 76)
    print(f"4D BDG CAUSAL SET EXPERIMENT | N_exp={N_exp}, M={M}, V4={V4_TARGET:.6f}, l={l:.5f}")
    print("=" * 76)
    print("Nonlocality scales xi = l * eps^(-1/4):")
    for eps in EPS_LIST:
        print(f"  eps={eps:4.2f} -> xi={l * eps**(-0.25):.5f}  (xi/tau_Mink={l * eps**(-0.25)/TAU_MINK:.3f})")

    # Prepare geometries
    geoms = [("Minkowski", 0.0, 1.0, None, None, np.pi * TAU_MINK ** 2, 0.0, TAU_MINK)]
    for H in [0.5, 1.0]:
        delta = solve_delta(H)
        etas, cdf = make_eta_cdf(H, delta)
        R = 12.0 * H * H
        S_EH = 0.5 * R * V4_TARGET
        A_J = 4.0 * np.pi * delta * delta
        tau_ds = (1.0 / H) * np.log((1.0 + H * delta) / (1.0 - H * delta))
        geoms.append((f"dS_H{H}", H, delta, etas, cdf, A_J, S_EH, tau_ds))

    print("\nGeometry Summary (all matched to V4 = 2*pi/3 = {:.6f}):".format(V4_TARGET))
    print(f"{'Geometry':<12} {'R=12H^2':>8} {'delta':>8} {'tau':>8} {'S_EH':>8} {'A_J':>8} {'S_EH+A_J':>10}")
    for name, H, delta, _, _, A_J, S_EH, tau in geoms:
        print(f"{name:<12} {12*H*H:8.2f} {delta:8.5f} {tau:8.5f} {S_EH:8.4f} {A_J:8.4f} {S_EH+A_J:10.4f}")

    results = {}
    t_start = time.perf_counter()
    for name, H, delta, etas, cdf, A_J, S_EH, tau in geoms:
        tg0 = time.perf_counter()
        S_eps = {eps: np.empty(M, dtype=np.float64) for eps in EPS_LIST}
        N_arr = np.empty(M, dtype=np.int64)
        Nk_arr = np.zeros((M, 4), dtype=np.int64)  # N1, N2, N3, N4 (n=0,1,2,3)
        for m in range(M):
            if H == 0.0:
                t, x = sprinkle_minkowski(rng, N_exp, TAU_MINK)
            else:
                t, x = sprinkle_ds(rng, N_exp, H, delta, etas, cdf)
            N, hist = interval_histogram(t, x)
            N_arr[m] = N
            for k in range(4):
                if k < len(hist):
                    Nk_arr[m, k] = hist[k]
            for eps in EPS_LIST:
                S_eps[eps][m] = action_from_hist(N, hist, eps, l2)
        tg1 = time.perf_counter()
        results[name] = {
            "S_eps": S_eps,
            "N": N_arr,
            "Nk": Nk_arr,
            "H": H,
            "R": 12.0 * H * H,
            "A_J": A_J,
            "S_EH": S_EH,
            "tau": tau,
            "time": tg1 - tg0,
        }
        print(f"Finished {name:<12} ({M} realizations) in {tg1-tg0:.2f}s | <N>={N_arr.mean():.1f} +/- {N_arr.std(ddof=1):.1f}")

    print(f"\nTotal runtime: {time.perf_counter() - t_start:.2f}s")

    # Verification: flat-space exact BDG formula and raw interval counts
    print("\n--- Interval Count Summary (N, N1, N2, N3, N4) ---")
    print(f"{'Geometry':<12} {'<N>':>8} {'<N1>':>10} {'<N2>':>10} {'<N3>':>10} {'<N4>':>10} {'<N-N1+9N2-16N3+8N4>':>21}")
    for name in results:
        r = results[name]
        Nk = r["Nk"].mean(axis=0)
        comb = r["N"].mean() - Nk[0] + 9*Nk[1] - 16*Nk[2] + 8*Nk[3]
        print(f"{name:<12} {r['N'].mean():8.1f} {Nk[0]:10.1f} {Nk[1]:10.1f} {Nk[2]:10.1f} {Nk[3]:10.1f} {comb:21.2f}")

    exact_flat = bdg_flat_exact(N_exp, V4_TARGET)
    mink_unsmeared = results["Minkowski"]["S_eps"][1.0]
    print(f"\nFlat-space verification (eps=1.0, N={N_exp}):")
    print(f"  Analytical exact Eq.(66) <S_BDG> = {exact_flat:.4f} (asymp joint A_J = {np.pi*TAU_MINK**2:.4f})")
    print(f"  Simulated <S_BDG>                = {mink_unsmeared.mean():.4f} +/- {mink_unsmeared.std(ddof=1)/np.sqrt(M):.4f} (SE)")
    print(f"  Sample SD sigma                  = {mink_unsmeared.std(ddof=1):.4f}")

    # Main Action Table
    print("\n--- Mean +/- SD (and SE) of S_eps^(4D) [l_p = 1, hbar = 1] ---")
    print(f"{'eps':>6} {'xi':>7} | {'Minkowski':>20} | {'dS H=0.5 (R=3)':>20} | {'dS H=1.0 (R=12)':>20}")
    for eps in EPS_LIST:
        xi = l * (eps ** -0.25)
        cells = []
        for name in ["Minkowski", "dS_H0.5", "dS_H1.0"]:
            vals = results[name]["S_eps"][eps]
            cells.append(f"{vals.mean():7.2f} +/- {vals.std(ddof=1):6.2f}")
        print(f"{eps:6.2f} {xi:7.4f} | {cells[0]:>20} | {cells[1]:>20} | {cells[2]:>20}")

    # SNR Table
    print("\n--- Signal-to-Noise Ratio: dS vs. Minkowski ---")
    print("  SNR_single = (<S_dS> - <S_Mink>) / sqrt(sigma_dS^2 + sigma_Mink^2)")
    print("  t_Welch    = (<S_dS> - <S_Mink>) / sqrt(sigma_dS^2/M + sigma_Mink^2/M)")
    print(f"{'Pair':<16} {'eps':>6} {'Delta<S>':>10} {'Pred dS_EH':>11} {'Pred d(EH+AJ)':>14} {'sigma_comb':>11} {'SNR_1':>8} {'t_Welch':>9}")
    for ds_name in ["dS_H0.5", "dS_H1.0"]:
        d_eh = results[ds_name]["S_EH"]
        d_tot = (results[ds_name]["S_EH"] + results[ds_name]["A_J"]) - results["Minkowski"]["A_J"]
        for eps in EPS_LIST:
            v_ds = results[ds_name]["S_eps"][eps]
            v_mk = results["Minkowski"]["S_eps"][eps]
            diff = v_ds.mean() - v_mk.mean()
            sig_comb = np.sqrt(v_ds.var(ddof=1) + v_mk.var(ddof=1))
            snr1 = diff / sig_comb
            t_w = diff / np.sqrt(v_ds.var(ddof=1)/M + v_mk.var(ddof=1)/M)
            print(f"{ds_name:<16} {eps:6.2f} {diff:10.3f} {d_eh:11.3f} {d_tot:14.3f} {sig_comb:11.3f} {snr1:8.3f} {t_w:9.2f}")


if __name__ == "__main__":
    run_ensemble(N_exp=1200, M=40, seed=20261221)
