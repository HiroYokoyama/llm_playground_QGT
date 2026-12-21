import time
import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# 1. Exact sampling in 2D de Sitter causal diamond with fixed volume V = 1
# ---------------------------------------------------------------------------
def diamond_params(H, V=1.0):
    """Return (r, s_m, F_sm) for 2D dS diamond s in [1, r] with volume V."""
    E = np.exp(0.5 * H * H * V)
    r = (2.0 * E - 1.0) + 2.0 * np.sqrt(E * (E - 1.0))
    s_m = 0.5 * (1.0 + r)
    F_sm = (2.0 / (H * H * V)) * (np.log(s_m) + 1.0 / s_m - 1.0)
    return r, s_m, F_sm

def cdf_s(s, H, r, s_m, V=1.0):
    pref = 2.0 / (H * H * V)
    s = np.asarray(s, dtype=np.float64)
    out = np.empty_like(s)
    low = s <= s_m
    sl = s[low]
    out[low] = pref * (np.log(sl) + 1.0 / sl - 1.0)
    sh = s[~low]
    out[~low] = 1.0 - pref * (r / sh - 1.0 - np.log(r / sh))
    return out

def pdf_s(s, H, r, s_m, V=1.0):
    s = np.asarray(s, dtype=np.float64)
    w = np.minimum(s - 1.0, r - s)
    w = np.maximum(w, 0.0)
    return (2.0 * w) / (H * H * V * s * s)

def sample_2d_ds_diamond(n_pts, H, rng, V=1.0):
    """
    Sample n_pts points uniformly w.r.t. volume element dV = d(eta) dx / (H eta)^2
    inside a 2D causal diamond of physical volume V.
    Returns (eta, x) sorted in increasing order of eta.
    """
    if H == 0.0:
        T = np.sqrt(2.0 * V)
        # Null coordinates uniform on [-T/2, T/2]
        u = rng.uniform(-0.5 * T, 0.5 * T, size=n_pts)
        v = rng.uniform(-0.5 * T, 0.5 * T, size=n_pts)
        eta = 0.5 * (u + v)
        x = 0.5 * (u - v)
    else:
        r, s_m, F_sm = diamond_params(H, V)
        pref = 2.0 / (H * H * V)
        U = rng.uniform(0.0, 1.0, size=n_pts)
        s = np.empty(n_pts, dtype=np.float64)

        low = U <= F_sm
        if np.any(low):
            target = U[low] / pref  # ln(s) + 1/s - 1 = target, s in [1, s_m]
            lo = np.ones(target.shape, dtype=np.float64)
            hi = np.full(target.shape, s_m, dtype=np.float64)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                val = np.log(mid) + 1.0 / mid - 1.0
                lo = np.where(val < target, mid, lo)
                hi = np.where(val >= target, mid, hi)
            s[low] = 0.5 * (lo + hi)

        if np.any(~low):
            target = (1.0 - U[~low]) / pref  # r/s - 1 - ln(r/s) = target, s in [s_m, r]
            # Let y = r/s in [1, r/s_m], solve y - 1 - ln(y) = target
            lo = np.ones(target.shape, dtype=np.float64)
            hi = np.full(target.shape, r / s_m, dtype=np.float64)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                val = mid - 1.0 - np.log(mid)
                lo = np.where(val < target, mid, lo)
                hi = np.where(val >= target, mid, hi)
            y = 0.5 * (lo + hi)
            s[~low] = r / y

        w = np.minimum(s - 1.0, r - s)
        x = rng.uniform(-w, w)
        eta = -s

    order = np.argsort(eta)
    return eta[order], x[order]

# ---------------------------------------------------------------------------
# 2. Causal matrix and order intervals N_k
# ---------------------------------------------------------------------------
def compute_interval_counts(eta, x):
    """Return (n_pts, N_k array) where N_k[k] = number of intervals of size k."""
    n = eta.shape[0]
    if n < 2:
        return n, np.zeros(0, dtype=np.int64)
    # Since eta is sorted ascending, i < j is necessary for i prec j
    d_eta = eta[None, :] - eta[:, None]
    d_x = np.abs(x[None, :] - x[:, None])
    C = d_eta > d_x  # strictly upper triangular (since d_eta <= 0 for i >= j)
    Cf = C.astype(np.float32)
    K = (Cf @ Cf).astype(np.int32)
    Nk = np.bincount(K[C], minlength=max(1, n - 1))
    return n, Nk

# ---------------------------------------------------------------------------
# 3. Smeared 2D BDG action
# ---------------------------------------------------------------------------
def smeared_f2(k, eps):
    """
    Exact polynomial evaluation of
      f_2(k, eps) = (1 - eps)^k * (1 - 2*eps*k/(1-eps) + eps^2*k*(k-1)/(2*(1-eps)^2))
    written without division by (1 - eps) so eps = 1.0 is exact.
    """
    k = np.asarray(k, dtype=np.float64)
    if eps == 1.0:
        out = np.zeros_like(k)
        out[k == 0] = 1.0
        out[k == 1] = -2.0
        out[k == 2] = 1.0
        return out
    q = 1.0 - eps
    t0 = np.power(q, k)
    t1 = np.zeros_like(k)
    m1 = k >= 1
    t1[m1] = -2.0 * eps * k[m1] * np.power(q, k[m1] - 1.0)
    t2 = np.zeros_like(k)
    m2 = k >= 2
    t2[m2] = 0.5 * eps * eps * k[m2] * (k[m2] - 1.0) * np.power(q, k[m2] - 2.0)
    return t0 + t1 + t2

def bdg_action_2d(n, Nk, eps):
    """Compute S_BDG^(eps) / hbar in 2D."""
    k = np.arange(Nk.shape[0], dtype=np.float64)
    fk = smeared_f2(k, eps)
    return 2.0 * eps * (n - 2.0 * eps * np.dot(Nk, fk))

# ---------------------------------------------------------------------------
# 4. Run diagnostics and main simulation
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(42)

    print("=== 1. VERIFICATION OF SAMPLING DENSITY & VOLUME ===")
    for H in [0.3, 0.6, 0.9]:
        r, s_m, F_sm = diamond_params(H, V=1.0)
        # Verify analytical volume integral numerically
        from scipy.integrate import quad
        V_num, _ = quad(lambda s: 2.0 * min(s - 1.0, r - s) / (H * H * s * s), 1.0, r, points=[s_m])
        # KS test on 20,000 samples
        eta_test, x_test = sample_2d_ds_diamond(20000, H, rng, V=1.0)
        s_test = -eta_test
        ks_stat, ks_p = stats.kstest(s_test, lambda s: cdf_s(s, H, r, s_m, V=1.0))
        # Check density ratio at s near 1.05 vs near r-0.05 (should reflect s^-2)
        s_lo, s_hi = 1.0 + 0.1 * (s_m - 1.0), r - 0.1 * (r - s_m)
        ratio = pdf_s(s_lo, H, r, s_m) / pdf_s(s_hi, H, r, s_m)
        print(f"H={H:.1f}: r={r:.6f}, s_m={s_m:.6f}, V_num={V_num:.10f}, "
              f"KS={ks_stat:.5f} (p={ks_p:.3f}), p(s_lo)/p(s_hi)={ratio:.3f}")

    print("\n=== 2. VERIFICATION OF f_2(k, eps) COEFFICIENTS AT eps=1.0 ===")
    k_small = np.arange(6)
    for eps in [1.0, 0.999999, 0.2, 0.1]:
        f_vals = smeared_f2(k_small, eps)
        c_vals = -4.0 * eps * eps * f_vals
        print(f"eps={eps}: f_2(0..5)={np.round(f_vals, 5)}, inner_coeff={np.round(c_vals, 5)}")

    # Check exact analytical continuum limit of S_BDG^(eps) in 2D Minkowski (R=0)
    # In 2D flat diamond of volume V, <N_k> = rho^2 * V^2 * ... wait:
    # Let's verify numerically at N=100, 400, 1000, 2000 in flat space later via main run.
    print("\n=== 3. MAIN 2D DE SITTER SIMULATION (V = 1, N_exp = 600, 25 realizations) ===")
    H_vals = [0.0, 0.3, 0.6, 0.9]
    eps_vals = [1.0, 0.2, 0.1]
    N_exp = 600
    M = 25

    t0 = time.time()
    results = {eps: {} for eps in eps_vals}
    for H in H_vals:
        S_dict = {eps: np.empty(M) for eps in eps_vals}
        n_actual = np.empty(M, dtype=np.int64)
        for m in range(M):
            n_pts = rng.poisson(N_exp)
            n_actual[m] = n_pts
            eta, x = sample_2d_ds_diamond(n_pts, H, rng, V=1.0)
            n, Nk = compute_interval_counts(eta, x)
            for eps in eps_vals:
                S_dict[eps][m] = bdg_action_2d(n, Nk, eps)
        for eps in eps_vals:
            arr = S_dict[eps]
            results[eps][H] = (np.mean(arr), np.std(arr, ddof=1), np.mean(n_actual))
    elapsed = time.time() - t0
    print(f"Completed {len(H_vals)*M} realizations (N_exp={N_exp}) in {elapsed:.2f}s")

    for eps in eps_vals:
        print(f"\n--- eps = {eps:.1f} ---")
        mean0, std0, _ = results[eps][0.0]
        print(f"{'H':>5} {'H^2':>6} {'R=2H^2':>7} {'S_EH=H^2':>9} {'<S>':>10} {'std(S)':>10} "
              f"{'SEM':>8} {'dS=<S>-<S0>':>12} {'SNR_1':>8} {'SNR_ens':>8}")
        for H in H_vals:
            mu, sd, _ = results[eps][H]
            sem = sd / np.sqrt(M)
            dS = mu - mean0
            snr_1 = dS / sd if sd > 0 else 0.0
            sem_diff = np.sqrt((sd * sd + std0 * std0) / M)
            snr_ens = dS / sem_diff if (H > 0 and sem_diff > 0) else 0.0
            print(f"{H:5.1f} {H*H:6.2f} {2*H*H:7.2f} {H*H:9.2f} {mu:10.3f} {sd:10.3f} "
                  f"{sem:8.3f} {dS:12.3f} {snr_1:8.3f} {snr_ens:8.3f}")

if __name__ == "__main__":
    main()
