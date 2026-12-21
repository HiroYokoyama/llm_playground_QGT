"""Wave 10 Agent 7: Causal-Set Geodesic (Volume-to-Proper-Time) &
Myrheim-Meyer Curvature Analysis in 4D Sprinklings (Minkowski vs dS_4).

Uses N_exp = 5000, M = 8 matched pairs, float32 BLAS C @ C.
All curvature estimators use strictly discrete observables (n, L_max, R_rel, rho);
continuum proper time tau_true is recorded solely for independent diagnostic validation.
"""
import time
import json
import numpy as np
from scipy import optimize, special

# ---------------------------------------------------------------------------
# 1. Exact Continuum Formulas (Verified in analytic_ds4.py / exact_mm_ds4.py)
# ---------------------------------------------------------------------------
H_DS = 1.0
R_TRUE = 12.0 * H_DS**2  # 12.0
TAU_OUTER = 2.0          # Outer causal diamond proper time (H*tau_0 = 2.0)

def V4_mink(tau):
    return (np.pi / 24.0) * tau**4

def V4_ds4(tau, H=H_DS):
    y = 0.5 * H * tau
    scalar = np.isscalar(y)
    y = np.asarray(y, dtype=np.float64)
    out = np.empty_like(y)
    small = y < 0.05
    if np.any(small):
        x = 2.0 * y[small]
        out[small] = (np.pi / 24.0) * (x / H)**4 * (
            1.0 - x**2 / 6.0 + 11.0 * x**4 / 480.0 - 11.0 * x**6 / 3780.0
        )
    if np.any(~small):
        yl = y[~small]
        out[~small] = (4.0 * np.pi / (3.0 * H**4)) * (2.0 * np.log(np.cosh(yl)) - np.tanh(yl)**2)
    return float(out) if scalar else out

def f_mm(d):
    """Exact Myrheim-Meyer ordering fraction f_d = 2 R_rel / (n(n-1))."""
    return special.gamma(d + 1.0) * special.gamma(0.5 * d) / (2.0 * special.gamma(1.5 * d))

# Precompute dense interpolation table for fast exact inversion of f_mm(d)
_D_GRID = np.linspace(1.001, 12.0, 20000)
_F_GRID = f_mm(_D_GRID)[::-1]      # ascending
_D_REV = _D_GRID[::-1]

def invert_mm_fast(f_val):
    if f_val <= _F_GRID[0] or f_val >= _F_GRID[-1]:
        if 0.0 < f_val < 0.5:
            return optimize.brentq(lambda d: f_mm(d) - f_val, 1.0, 20.0, xtol=1e-10)
        return np.nan
    return float(np.interp(f_val, _F_GRID, _D_REV))

def f4_ds4_theory(tau, H=H_DS, n_eta=48, n_r=36):
    if tau <= 0.0:
        return 0.10
    x = H * tau
    eta1 = -np.exp(0.5 * x)
    eta2 = -np.exp(-0.5 * x)
    etam = 0.5 * (eta1 + eta2)
    V_tot = V4_ds4(tau, H)
    u, wu = np.polynomial.legendre.leggauss(n_eta)
    v, wv = np.polynomial.legendre.leggauss(n_r)
    total = 0.0
    for (lo, hi) in [(eta1, etam), (etam, eta2)]:
        etas = 0.5 * (hi - lo) * u + 0.5 * (hi + lo)
        w_eta = 0.5 * (hi - lo) * wu
        rmax = (etas - eta1) if hi == etam else (eta2 - etas)
        rs = 0.5 * rmax[:, None] * (v[None, :] + 1.0)
        w_r = 0.5 * rmax[:, None] * wv[None, :]
        ch = 1.0 + ((eta2 - etas[:, None])**2 - rs**2) / (2.0 * etas[:, None] * eta2)
        ch = np.maximum(ch, 1.0)
        tau_xq = np.arccosh(ch) / H
        V_xq = V4_ds4(tau_xq, H)
        jac = (4.0 * np.pi * rs**2) / (H * etas[:, None])**4
        total += np.sum(w_eta[:, None] * w_r * jac * V_xq)
    return 2.0 * total / (V_tot**2)

# Precompute theoretical dS_4 delta_d_MM(tau) curve for curvature inversion
_TAU_TH = np.linspace(0.0, 2.0, 41)
_F4_TH = np.array([f4_ds4_theory(t) for t in _TAU_TH])
_DD_TH = np.array([invert_mm_fast(f) - 4.0 for f in _F4_TH])

# ---------------------------------------------------------------------------
# 2. Exact Diamond Sprinkling Samplers (Time-Ordered)
# ---------------------------------------------------------------------------
def sprinkle_mink_diamond(N, tau0, rng):
    """Exact uniform sprinkling into 4D Minkowski causal diamond of proper time tau0.
    t in (-tau0/2, tau0/2), r < tau0/2 - |t|.
    PDF of t is proportional to (tau0/2 - |t|)^3.
    Inverse CDF for u in [0, 1]:
      for u < 0.5: t = -T + T * (2*u)^(1/4)
      for u >= 0.5: t = T - T * (2*(1-u))^(1/4)
    """
    T = 0.5 * tau0
    u = rng.random(N)
    t = np.where(u < 0.5, -T + T * (2.0 * u)**0.25, T - T * (2.0 * (1.0 - u))**0.25)
    rmax = T - np.abs(t)
    r = rmax * rng.random(N)**(1.0 / 3.0)
    cos_th = 2.0 * rng.random(N) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th**2))
    phi = 2.0 * np.pi * rng.random(N)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    coords = np.column_stack([t, x, y, z]).astype(np.float32)
    order = np.argsort(coords[:, 0], kind='mergesort')
    return coords[order]

def sprinkle_ds4_diamond(N, tau0, H, rng):
    """Exact uniform (volume-measure) sprinkling into 4D dS_4 causal diamond
    in conformally flat Poincare coordinates:
      ds^2 = (1 / (H eta)^2) (-deta^2 + dvec(x)^2), eta < 0.
    Endpoints: eta1 = -exp(H*tau0/2), eta2 = -exp(-H*tau0/2).
    Volume PDF of eta is proportional to min(eta - eta1, eta2 - eta)^3 / eta^4.
    Use exact numerical inverse CDF on a fine grid (0.01% exact).
    """
    eta1 = -np.exp(0.5 * H * tau0)
    eta2 = -np.exp(-0.5 * H * tau0)
    etam = 0.5 * (eta1 + eta2)
    grid = np.linspace(eta1, eta2, 4001)
    rmax_g = np.minimum(grid - eta1, eta2 - grid)
    pdf = np.maximum(0.0, rmax_g)**3 / (grid**4)
    cdf = np.zeros_like(grid)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))
    cdf /= cdf[-1]

    u = rng.random(N)
    eta = np.interp(u, cdf, grid)
    rmax = np.minimum(eta - eta1, eta2 - eta)
    r = rmax * rng.random(N)**(1.0 / 3.0)
    cos_th = 2.0 * rng.random(N) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th**2))
    phi = 2.0 * np.pi * rng.random(N)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    coords = np.column_stack([eta, x, y, z]).astype(np.float32)
    order = np.argsort(coords[:, 0], kind='mergesort')
    return coords[order]

# ---------------------------------------------------------------------------
# 3. Fast Causal Matrix (float32) & BLAS C @ C
# ---------------------------------------------------------------------------
def build_causal_and_n2(coords):
    """Build strictly upper-triangular causal matrix C (float32) and N2 = C @ C."""
    N = coords.shape[0]
    t = coords[:, 0]
    x = coords[:, 1]
    y = coords[:, 2]
    z = coords[:, 3]
    # Compute in chunks to keep peak memory small
    C = np.zeros((N, N), dtype=np.float32)
    chunk = 512
    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        dt = t[None, i0:] - t[i0:i1, None]
        dx = x[None, i0:] - x[i0:i1, None]
        dy = y[None, i0:] - y[i0:i1, None]
        dz = z[None, i0:] - z[i0:i1, None]
        ok = (dt > 0.0) & (dt * dt > dx * dx + dy * dy + dz * dz)
        # Mask lower triangle in the diagonal block
        block_w = i1 - i0
        mask_idx = np.tril_indices(block_w, 0)
        ok[mask_idx] = False
        C[i0:i1, i0:] = ok.astype(np.float32)
    N2 = C @ C
    return C, N2

# ---------------------------------------------------------------------------
# 4. Longest Chain DP inside an induced causal submatrix (topologically sorted)
# ---------------------------------------------------------------------------
def longest_chain_links(sub_u8):
    """Given strictly upper-triangular adjacency matrix sub_u8 (n x n) of the
    open interval I(i, j), return the number of links L_max along the longest
    chain from i to j inclusive: L_max = (max vertices in I) + 1.
    """
    n = sub_u8.shape[0]
    if n == 0:
        return 1
    dp = np.ones(n, dtype=np.int32)
    for k in range(n - 1):
        succ = np.flatnonzero(sub_u8[k, k + 1:])
        if succ.size:
            dk1 = dp[k] + 1
            idx = succ + (k + 1)
            cur = dp[idx]
            dp[idx] = np.where(cur < dk1, dk1, cur)
    return int(dp.max()) + 1

def true_proper_time(coords, i, j, is_ds4):
    d = coords[j].astype(np.float64) - coords[i].astype(np.float64)
    s2 = d[0]**2 - (d[1]**2 + d[2]**2 + d[3]**2)
    if s2 <= 0.0:
        return 0.0
    if not is_ds4:
        return float(np.sqrt(s2))
    eta_i = float(coords[i, 0])
    eta_j = float(coords[j, 0])
    ch = 1.0 + s2 / (2.0 * eta_i * eta_j)
    return float(np.arccosh(max(ch, 1.0)) / H_DS)

# ---------------------------------------------------------------------------
# 5. Measure Stratified Internal Sub-Diamonds on One Realization
# ---------------------------------------------------------------------------
BINS = [(30, 65), (65, 130), (130, 260), (260, 520), (520, 1050), (1050, 2100)]
K_PER_BIN = 60

def measure_realization(coords, C, N2, rho, is_ds4, rng):
    """Sample K_PER_BIN internal sub-diamonds in each cardinality bin."""
    records = []
    # Restrict search to strictly upper-triangular causal pairs
    # Find candidate pairs per bin using flat nonzero on masked N2
    N = C.shape[0]
    for b_idx, (lo, hi) in enumerate(BINS):
        # Fast vectorized mask using int32 view isn't needed; N2 is float32 exact for integers < 2^24
        ii, jj = np.nonzero((N2 >= lo) & (N2 < hi))
        n_cand = ii.size
        if n_cand == 0:
            continue
        k = min(K_PER_BIN, n_cand)
        sel = rng.choice(n_cand, size=k, replace=False)
        for idx_pair in sel:
            i = int(ii[idx_pair])
            j = int(jj[idx_pair])
            # Open interval I(i, j)
            in_iv = (C[i] > 0.5) & (C[:, j] > 0.5)
            idx = np.flatnonzero(in_iv)
            n = idx.size
            if n < 2:
                continue
            sub = (C[np.ix_(idx, idx)] > 0.5).astype(np.uint8)
            r_rel = int(sub.sum())
            f_val = 2.0 * r_rel / (n * (n - 1.0))
            d_mm = invert_mm_fast(f_val)
            l_max = longest_chain_links(sub)
            tau_true = true_proper_time(coords, i, j, is_ds4)
            records.append((b_idx, n, l_max, r_rel, f_val, d_mm, tau_true))
    return records

# ---------------------------------------------------------------------------
# 6. Main Matched-Pair Simulation Loop
# ---------------------------------------------------------------------------
def main():
    N_EXP = 5000
    M = 8
    V0_MINK = V4_mink(TAU_OUTER)
    V0_DS4 = V4_ds4(TAU_OUTER, H_DS)
    print(f"=== WAVE 10 AGENT 7: 4D GEODESIC & MYRHEIM-MEYER CURVATURE ANALYSIS ===")
    print(f"Domain: 4D causal diamond, tau_0 = {TAU_OUTER:.2f}, H = {H_DS:.2f}, R_true = {R_TRUE:.2f}")
    print(f"V_4^Mink(tau_0) = {V0_MINK:.6f} | V_4^dS4(tau_0) = {V0_DS4:.6f} | ratio = {V0_DS4/V0_MINK:.6f}")
    print(f"Ensemble: N_exp = {N_EXP}, M = {M} matched pairs (float32 BLAS C @ C)")
    print(f"Expected rho_Mink = {N_EXP/V0_MINK:.2f} (rho^1/4 = {(N_EXP/V0_MINK)**0.25:.4f})")
    print(f"Expected rho_dS4  = {N_EXP/V0_DS4:.2f} (rho^1/4 = {(N_EXP/V0_DS4)**0.25:.4f})")
    print(f"Bins (cardinality n): {BINS}, K_per_bin = {K_PER_BIN}\n")

    t_start = time.time()
    all_mink = []  # list of (pair_id, rho, records)
    all_ds4 = []

    for m in range(M):
        t0 = time.time()
        rng_n = np.random.default_rng(202600 + m)
        N_m = int(rng_n.poisson(N_EXP))
        rho_mink = N_m / V0_MINK
        rho_ds4 = N_m / V0_DS4

        # Matched seeds for Minkowski and dS_4
        rng_m = np.random.default_rng(10000 + m)
        coords_m = sprinkle_mink_diamond(N_m, TAU_OUTER, rng_m)
        C_m, N2_m = build_causal_and_n2(coords_m)
        rec_m = measure_realization(coords_m, C_m, N2_m, rho_mink, False, np.random.default_rng(30000 + m))
        del C_m, N2_m

        rng_d = np.random.default_rng(10000 + m)
        coords_d = sprinkle_ds4_diamond(N_m, TAU_OUTER, H_DS, rng_d)
        C_d, N2_d = build_causal_and_n2(coords_d)
        rec_d = measure_realization(coords_d, C_d, N2_d, rho_ds4, True, np.random.default_rng(40000 + m))
        del C_d, N2_d

        all_mink.append((m, N_m, rho_mink, rec_m))
        all_ds4.append((m, N_m, rho_ds4, rec_d))
        print(f"Pair {m+1}/{M}: N={N_m}, n_sub(Mink)={len(rec_m)}, n_sub(dS4)={len(rec_d)}, elapsed={time.time()-t0:.2f}s", flush=True)

    print(f"\nTotal simulation time: {time.time()-t_start:.2f}s")

    # -----------------------------------------------------------------------
    # 7. Calibrate Brightwell-Gregory constant m_4(n) on Minkowski ONLY
    # -----------------------------------------------------------------------
    n_bins = len(BINS)
    m4_by_bin = np.zeros(n_bins)
    tau_mink_by_bin = np.zeros(n_bins)
    dmm_mink_by_bin = np.zeros(n_bins)
    f_mink_by_bin = np.zeros(n_bins)
    cnt_mink_by_bin = np.zeros(n_bins, dtype=int)

    for b in range(n_bins):
        vals_m4 = []
        vals_tau = []
        vals_dmm = []
        vals_f = []
        for (m, N_m, rho_m, rec) in all_mink:
            for r in rec:
                if r[0] == b and r[6] > 0:
                    vals_m4.append(r[2] / (rho_m**0.25 * r[6]))
                    vals_tau.append(r[6])
                    vals_dmm.append(r[5])
                    vals_f.append(r[4])
        m4_by_bin[b] = np.mean(vals_m4) if vals_m4 else np.nan
        tau_mink_by_bin[b] = np.mean(vals_tau) if vals_tau else np.nan
        dmm_mink_by_bin[b] = np.mean(vals_dmm) if vals_dmm else np.nan
        f_mink_by_bin[b] = np.mean(vals_f) if vals_f else np.nan
        cnt_mink_by_bin[b] = len(vals_m4)

    # Fit m_4(n) = m_inf - a / n^(1/4) (standard finite-size scaling in 4D)
    n_centers = np.array([np.mean([r[1] for (_, _, _, rec) in all_mink for r in rec if r[0] == b]) for b in range(n_bins)])
    valid_b = ~np.isnan(m4_by_bin)
    X_m4 = np.column_stack([np.ones(np.sum(valid_b)), n_centers[valid_b]**(-0.25)])
    beta_m4, _, _, _ = np.linalg.lstsq(X_m4, m4_by_bin[valid_b], rcond=None)
    m4_inf, m4_slope = float(beta_m4[0]), float(beta_m4[1])
    print(f"\n=== CALIBRATION OF 4D LONGEST-CHAIN CONSTANT m_4 (MINKOWSKI ONLY) ===")
    print(f"Linear finite-size fit: m_4(n) = {m4_inf:.4f} + ({m4_slope:.4f}) * n^(-1/4)")
    print(f"{'Bin':>4s} | {'n_range':>12s} | {'n_mean':>7s} | {'tau_true':>8s} | {'m_4(n)':>7s} | {'f_Mink':>8s} | {'d_MM_Mink':>9s} | {'count':>6s}")
    for b in range(n_bins):
        print(f"{b:4d} | {str(BINS[b]):>12s} | {n_centers[b]:7.1f} | {tau_mink_by_bin[b]:8.4f} | {m4_by_bin[b]:7.4f} | {f_mink_by_bin[b]:8.5f} | {dmm_mink_by_bin[b]:9.4f} | {cnt_mink_by_bin[b]:6d}")

    # Helper: m_4(n) from Minkowski calibration curve
    def m4_hat_of_n(n):
        return m4_inf + m4_slope * (n**(-0.25))

    # -----------------------------------------------------------------------
    # 8. Compute Per-Pair Curvature Estimators Across Cardinality Bins
    #    Using ONLY discrete observables: (n, L_max, R_rel, rho)
    # -----------------------------------------------------------------------
    # Per-bin summary across M pairs:
    #   tau_hat_m(b), tau_hat_d(b), lnQ_m(b), lnQ_d(b), dmm_m(b), dmm_d(b)
    per_pair_bin = {
        'tau_hat_m': np.full((M, n_bins), np.nan),
        'tau_hat_d': np.full((M, n_bins), np.nan),
        'tau_true_d': np.full((M, n_bins), np.nan),
        'lnQ_m': np.full((M, n_bins), np.nan),
        'lnQ_d': np.full((M, n_bins), np.nan),
        'Q_ratio_d_over_m': np.full((M, n_bins), np.nan),
        'dmm_m': np.full((M, n_bins), np.nan),
        'dmm_d': np.full((M, n_bins), np.nan),
        'f_m': np.full((M, n_bins), np.nan),
        'f_d': np.full((M, n_bins), np.nan),
        'R_vol_72': np.full((M, n_bins), np.nan),       # linear -1/72 estimator
        'R_vol_180': np.full((M, n_bins), np.nan),      # naive -1/180 estimator (for comparison!)
        'R_vol_exact': np.full((M, n_bins), np.nan),    # exact nonlinear dS_4 inversion
        'R_vol_true_tau': np.full((M, n_bins), np.nan), # oracle tau_true diagnostic
        'R_mm_lin': np.full((M, n_bins), np.nan),       # linear -1/75.75 estimator
        'R_mm_exact': np.full((M, n_bins), np.nan),     # exact nonlinear dS_4 MM inversion
    }

    for m in range(M):
        _, _, rho_m, rec_m = all_mink[m]
        _, _, rho_d, rec_d = all_ds4[m]
        for b in range(n_bins):
            rm = [r for r in rec_m if r[0] == b]
            rd = [r for r in rec_d if r[0] == b]
            if not rm or not rd:
                continue
            # Minkowski discrete stats
            n_m = np.array([r[1] for r in rm], dtype=np.float64)
            l_m = np.array([r[2] for r in rm], dtype=np.float64)
            f_m = np.array([r[4] for r in rm], dtype=np.float64)
            d_m = np.array([r[5] for r in rm], dtype=np.float64)
            th_m = l_m / (m4_hat_of_n(n_m) * rho_m**0.25)
            lnQ_m = np.log(n_m / (rho_m * V4_mink(th_m)))

            # dS_4 discrete stats
            n_d = np.array([r[1] for r in rd], dtype=np.float64)
            l_d = np.array([r[2] for r in rd], dtype=np.float64)
            f_d = np.array([r[4] for r in rd], dtype=np.float64)
            d_d = np.array([r[5] for r in rd], dtype=np.float64)
            tt_d = np.array([r[6] for r in rd], dtype=np.float64)
            th_d = l_d / (m4_hat_of_n(n_d) * rho_d**0.25)
            lnQ_d = np.log(n_d / (rho_d * V4_mink(th_d)))

            # Matched difference removes residual finite-size bias in lnQ and d_MM!
            mean_lnQ_m = np.mean(lnQ_m)
            mean_lnQ_d = np.mean(lnQ_d)
            d_lnQ = mean_lnQ_d - mean_lnQ_m
            mean_th_d = np.mean(th_d)
            mean_tt_d = np.mean(tt_d)

            per_pair_bin['tau_hat_m'][m, b] = np.mean(th_m)
            per_pair_bin['tau_hat_d'][m, b] = mean_th_d
            per_pair_bin['tau_true_d'][m, b] = mean_tt_d
            per_pair_bin['lnQ_m'][m, b] = mean_lnQ_m
            per_pair_bin['lnQ_d'][m, b] = mean_lnQ_d
            per_pair_bin['Q_ratio_d_over_m'][m, b] = np.exp(d_lnQ)
            per_pair_bin['f_m'][m, b] = np.mean(f_m)
            per_pair_bin['f_d'][m, b] = np.mean(f_d)
            per_pair_bin['dmm_m'][m, b] = np.mean(d_m)
            per_pair_bin['dmm_d'][m, b] = np.mean(d_d)

            # Volume-to-proper-time curvature estimates
            # d_lnQ = ln(V_dS4(tau) / V_Mink(tau)) ~ -(1/72) * R * tau^2
            per_pair_bin['R_vol_72'][m, b] = -72.0 * d_lnQ / (mean_th_d**2)
            per_pair_bin['R_vol_180'][m, b] = -180.0 * d_lnQ / (mean_th_d**2)
            # Oracle diagnostic using true tau_d
            d_lnQ_oracle = np.mean(np.log(n_d / (rho_d * V4_mink(tt_d))))
            per_pair_bin['R_vol_true_tau'][m, b] = -72.0 * d_lnQ_oracle / (mean_tt_d**2)

            # Exact nonlinear inversion: solve ln(V4_ds4(tau, H_hat)/V4_mink(tau)) = d_lnQ => R_hat = 12 H_hat^2
            def vol_res(H_val):
                if H_val <= 1e-6:
                    return -d_lnQ
                return np.log(V4_ds4(mean_th_d, H_val) / V4_mink(mean_th_d)) - d_lnQ
            if d_lnQ < 0.0:
                try:
                    H_sol = optimize.brentq(vol_res, 1e-4, 5.0)
                    per_pair_bin['R_vol_exact'][m, b] = 12.0 * H_sol**2
                except ValueError:
                    per_pair_bin['R_vol_exact'][m, b] = np.nan
            else:
                per_pair_bin['R_vol_exact'][m, b] = 12.0 * (-6.0 * d_lnQ / (mean_th_d**2))

            # Myrheim-Meyer shift curvature estimates
            delta_dmm = np.mean(d_d) - np.mean(d_m)
            # Leading order: delta_d_MM ~ -(1/75.75) * R * tau^2 = -0.0132013 * R * tau^2
            per_pair_bin['R_mm_lin'][m, b] = -delta_dmm / (0.01320132 * mean_th_d**2)
            # Exact nonlinear MM inversion: delta_d_MM = g(H * tau_hat) where g(x) = d_MM(x) - 4
            if delta_dmm < 0.0 and delta_dmm > _DD_TH[-1]:
                x_sol = float(np.interp(delta_dmm, _DD_TH[::-1], _TAU_TH[::-1]))
                H_mm = x_sol / mean_th_d
                per_pair_bin['R_mm_exact'][m, b] = 12.0 * H_mm**2
            else:
                per_pair_bin['R_mm_exact'][m, b] = per_pair_bin['R_mm_lin'][m, b]

    # -----------------------------------------------------------------------
    # 9. Print Bin-by-Bin Results Tables
    # -----------------------------------------------------------------------
    print("\n=== ESTIMATOR 1: CAUSAL-DIAMOND VOLUME-TO-PROPER-TIME RATIO (dS_4 vs MINKOWSKI) ===")
    print(f"{'Bin':>3s} | {'tau_hat':>7s} | {'tau_true':>8s} | {'d_lnQ':>8s} | {'d_lnQ_th':>8s} | {'R_vol_72':>9s} | {'R_vol_ex':>9s} | {'R_vol_180':>9s} | {'SNR1_72':>7s} | {'SNR1_ex':>7s}")
    for b in range(n_bins):
        th = np.nanmean(per_pair_bin['tau_hat_d'][:, b])
        tt = np.nanmean(per_pair_bin['tau_true_d'][:, b])
        dlnq = np.nanmean(per_pair_bin['lnQ_d'][:, b] - per_pair_bin['lnQ_m'][:, b])
        dlnq_th = np.log(V4_ds4(tt, H_DS) / V4_mink(tt))
        r72 = per_pair_bin['R_vol_72'][:, b]
        rex = per_pair_bin['R_vol_exact'][:, b]
        r180 = per_pair_bin['R_vol_180'][:, b]
        s72 = np.nanmean(r72) / np.nanstd(r72, ddof=1)
        sex = np.nanmean(rex) / np.nanstd(rex, ddof=1)
        print(f"{b:3d} | {th:7.4f} | {tt:8.4f} | {dlnq:+8.4f} | {dlnq_th:+8.4f} | {np.nanmean(r72):9.3f} | {np.nanmean(rex):9.3f} | {np.nanmean(r180):9.3f} | {s72:7.2f} | {sex:7.2f}")

    print("\n=== ESTIMATOR 2: MYRHEIM-MEYER DIMENSION SHIFT delta_d_MM(tau) (dS_4 vs MINKOWSKI) ===")
    print(f"{'Bin':>3s} | {'tau_hat':>7s} | {'dMM_Mink':>8s} | {'dMM_dS4':>8s} | {'dd_meas':>8s} | {'dd_exact':>8s} | {'R_mm_lin':>9s} | {'R_mm_ex':>9s} | {'SNR1_lin':>8s} | {'SNR1_ex':>7s}")
    for b in range(n_bins):
        th = np.nanmean(per_pair_bin['tau_hat_d'][:, b])
        tt = np.nanmean(per_pair_bin['tau_true_d'][:, b])
        dm = np.nanmean(per_pair_bin['dmm_m'][:, b])
        dd = np.nanmean(per_pair_bin['dmm_d'][:, b])
        dd_meas = dd - dm
        dd_ex = float(np.interp(tt, _TAU_TH, _DD_TH))
        rlin = per_pair_bin['R_mm_lin'][:, b]
        rex = per_pair_bin['R_mm_exact'][:, b]
        slin = np.nanmean(rlin) / np.nanstd(rlin, ddof=1)
        sex = np.nanmean(rex) / np.nanstd(rex, ddof=1)
        print(f"{b:3d} | {th:7.4f} | {dm:8.4f} | {dd:8.4f} | {dd_meas:+8.4f} | {dd_ex:+8.4f} | {np.nanmean(rlin):9.3f} | {np.nanmean(rex):9.3f} | {slin:8.2f} | {sex:7.2f}")

    # -----------------------------------------------------------------------
    # 10. Pooled Per-Pair Estimators (Inverse-Variance / Multi-Bin Mean)
    # -----------------------------------------------------------------------
    # Pool across bins 1..5 (n >= 65) where tau_hat is well-resolved and finite-size noise is low
    print("\n=== POOLED CURVATURE SUMMARY (M = 8 MATCHED PAIRS, BINS 1..5, n in [65, 2100)) ===")
    def summarize_pooled(name, arr):
        # arr shape (M, n_bins), take mean across bins 1..5 per pair
        pair_est = np.nanmean(arr[:, 1:6], axis=1)
        mean_r = float(np.mean(pair_est))
        std_r = float(np.std(pair_est, ddof=1))
        se_r = std_r / np.sqrt(M)
        rec = 100.0 * mean_r / R_TRUE
        bias = mean_r - R_TRUE
        snr1 = mean_r / std_r if std_r > 0 else np.inf
        snr_m = snr1 * np.sqrt(M)
        print(f"{name:28s} | R_hat={mean_r:6.3f} +/- {se_r:5.3f} | std={std_r:5.3f} | rec={rec:6.2f}% | bias={bias:+6.3f} | SNR1_pool={snr1:6.2f} | t_stat={snr_m:6.2f}")
        return dict(name=name, mean=mean_r, std=std_r, se=se_r, recovery_pct=rec, bias=bias, snr1_pool=snr1, t_stat=snr_m, pair_values=pair_est.tolist())

    res = {}
    res['vol_72'] = summarize_pooled("Vol/tau^4 (-1/72 lin)", per_pair_bin['R_vol_72'])
    res['vol_exact'] = summarize_pooled("Vol/tau^4 (dS_4 exact inv)", per_pair_bin['R_vol_exact'])
    res['vol_180'] = summarize_pooled("Vol/tau^4 (-1/180 naive)", per_pair_bin['R_vol_180'])
    res['vol_oracle'] = summarize_pooled("Vol/tau^4 (oracle tau_true)", per_pair_bin['R_vol_true_tau'])
    res['mm_lin'] = summarize_pooled("Myrheim-Meyer (-1/75.75 lin)", per_pair_bin['R_mm_lin'])
    res['mm_exact'] = summarize_pooled("Myrheim-Meyer (dS_4 exact)", per_pair_bin['R_mm_exact'])
    print(f"{'BDG bulk-core (W8-9 ref)':28s} | R_hat= 9.545 +/-   --- | std=0.920 | rec= 79.54% | bias=-2.455 | SNR1_pool= 10.38 | (N=6500)")

    # Save structured JSON for full auditability
    out_data = {
        'N_exp': N_EXP, 'M': M, 'tau_outer': TAU_OUTER, 'H': H_DS, 'R_true': R_TRUE,
        'm4_inf': m4_inf, 'm4_slope': m4_slope,
        'm4_by_bin': m4_by_bin.tolist(),
        'n_centers': n_centers.tolist(),
        'summary': res,
        'bin_table': {
            'bins': [list(b) for b in BINS],
            'tau_hat_d': np.nanmean(per_pair_bin['tau_hat_d'], axis=0).tolist(),
            'tau_true_d': np.nanmean(per_pair_bin['tau_true_d'], axis=0).tolist(),
            'd_lnQ': np.nanmean(per_pair_bin['lnQ_d'] - per_pair_bin['lnQ_m'], axis=0).tolist(),
            'd_lnQ_theory': [float(np.log(V4_ds4(np.nanmean(per_pair_bin['tau_true_d'][:, b]), H_DS) / V4_mink(np.nanmean(per_pair_bin['tau_true_d'][:, b])))) for b in range(n_bins)],
            'dmm_mink': np.nanmean(per_pair_bin['dmm_m'], axis=0).tolist(),
            'dmm_ds4': np.nanmean(per_pair_bin['dmm_d'], axis=0).tolist(),
            'dd_mm_theory': [float(np.interp(np.nanmean(per_pair_bin['tau_true_d'][:, b]), _TAU_TH, _DD_TH)) for b in range(n_bins)],
        }
    }
    with open('/working_dir/c_2dc9bfdc32f488c0/wave10_agent7_results.json', 'w') as fp:
        json.dump(out_data, fp, indent=2)
    print("\nSaved results to /working_dir/c_2dc9bfdc32f488c0/wave10_agent7_results.json")

if __name__ == '__main__':
    main()
