"""
Wave 10 Agent 6: 4D BDG Past-Boundary Bias Eliminator
Tests 3 geometric bulk-core selection rules on 4D dS_4 (H=1, R=12) vs volume-matched Minkowski M_4:
  (a) symmetric subdiam_f0.55 baseline
  (b) asymmetric past-buffered core (t_min > c * l_eps, future boundary flexible)
      evaluated at c = 3.0 (primary) and c = 2.5, 3.5 (diagnostic sensitivity)
  (c) strict past-cone containment (past lightcone of depth >= 2.5 l_eps lies 100% inside diamond)

Uses float32 BLAS C @ C for interval counts L = C @ C with N_exp = 5000, M = 8 pairs.
Sweeps l_eps in {0.28, 0.32, 0.35, 0.40} and performs WLS linear fit R(l_eps^2) = R_0 + c_2 * l_eps^2.
"""

import time
import numpy as np
from scipy.integrate import quad

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_EXP = 5000
M_PAIRS = 8
H_DS = 1.0
R_EXACT = 12.0 * H_DS**2
T_DS = 4.0  # proper-time height of dS_4 causal diamond along r=0
L_EPS_LIST = np.array([0.28, 0.32, 0.35, 0.40], dtype=np.float64)
SEED_BASE = 20261221
BDG_COEFF = 8.0 / np.sqrt(6.0)  # -2 * (4 / sqrt(6))


def volume_ds4(T: float, H: float = 1.0) -> float:
    eT = np.exp(H * T)
    eta_m = -0.5 * (1.0 + eT)
    f1 = lambda e: (4.0 * np.pi / 3.0) * ((e + eT) ** 3) / (H * e) ** 4
    f2 = lambda e: (4.0 * np.pi / 3.0) * ((-1.0 - e) ** 3) / (H * e) ** 4
    return quad(f1, -eT, eta_m)[0] + quad(f2, eta_m, -1.0)[0]


def sample_minkowski_diamond(rng: np.random.Generator, T: float, n_exp: int):
    """Exact Poisson sprinkling in 4D Minkowski causal diamond t in [0, T], r < min(t, T-t)."""
    N = int(rng.poisson(n_exp))
    # Reject from bounding box? Better: sample t from exact PDF proportional to min(t, T-t)^3
    # For half [0, T/2], CDF(u) = u^4 where u = 2t/T in [0,1].
    side = rng.random(N) < 0.5
    u = rng.random(N) ** 0.25
    t = np.where(side, 0.5 * T * u, T - 0.5 * T * u)
    r_max = np.minimum(t, T - t)
    # Sample uniform point inside 3D ball of radius r_max
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rad = r_max * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * rad[:, None]
    # Sort by time coordinate so causal matrix is strictly upper triangular
    order = np.argsort(t)
    t = t[order]
    xyz = xyz[order]
    return t, xyz


def sample_ds4_diamond(rng: np.random.Generator, T: float, n_exp: int, H: float = 1.0):
    """Exact Poisson sprinkling in 4D dS_4 causal diamond in conformally flat coords.
    eta in [-e^{HT}, -1], r < min(eta + e^{HT}, -1 - eta),
    volume element dV = (4 pi / 3) r_max(eta)^3 / (H |eta|)^4 d(eta).
    """
    N = int(rng.poisson(n_exp))
    eT = np.exp(H * T)
    eta_0 = -eT
    eta_1 = -1.0
    eta_m = -0.5 * (1.0 + eT)

    # Precompute dense CDF for exact inverse transform sampling of eta
    grid_n = 20000
    eta_grid = np.linspace(eta_0, eta_1, grid_n)
    r_max_grid = np.minimum(eta_grid - eta_0, eta_1 - eta_grid)
    pdf = (r_max_grid ** 3) / (eta_grid ** 4)
    cdf = np.zeros(grid_n, dtype=np.float64)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(eta_grid))
    cdf /= cdf[-1]

    u = rng.random(N)
    eta = np.interp(u, cdf, eta_grid)
    r_max = np.minimum(eta - eta_0, eta_1 - eta)
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rad = r_max * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * rad[:, None]

    order = np.argsort(eta)
    eta = eta[order]
    xyz = xyz[order]
    return eta, xyz


def build_causal_and_counts_f32(t: np.ndarray, xyz: np.ndarray):
    """Build strictly upper triangular float32 causal matrix C and compute L = C @ C via BLAS."""
    N = t.shape[0]
    dt = t[None, :] - t[:, None]  # dt[i, j] = t_j - t_i
    # Spatial squared distance: ||x_j - x_i||^2 = ||x_i||^2 + ||x_j||^2 - 2 x_i . x_j
    r2 = np.sum(xyz * xyz, axis=1)
    dx2 = r2[:, None] + r2[None, :] - 2.0 * (xyz @ xyz.T)
    np.maximum(dx2, 0.0, out=dx2)
    C = ((dt > 0.0) & (dt * dt > dx2)).astype(np.float32)
    np.fill_diagonal(C, 0.0)
    # float32 BLAS matmul: L[i, j] = number of k with i < k < j
    L = C @ C
    return C, L


def compute_bdg_R_on_mask(C: np.ndarray, L: np.ndarray, mask: np.ndarray, eps: float, l_eps: float):
    """Compute per-element smeared 4D BDG scalar curvature R_hat on elements where mask is True.
    R_hat(j) = (8 / (sqrt(6) * l_eps^2)) * (1 - eps * sum_{i < j} f_4(L[i, j], eps))
    where f_4(n, eps) = (1 - eps)^n * [1 - 9 q n + 8 q^2 n(n-1) - (4/3) q^3 n(n-1)(n-2)],
          q = eps / (1 - eps).
    """
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return np.array([], dtype=np.float64)

    one_m_eps = 1.0 - eps
    q = eps / one_m_eps
    log_1me = np.log1p(-eps)

    # Precompute f_4(n, eps) lookup table up to max n in submatrix
    C_sub = C[:, idx]
    L_sub = L[:, idx]
    # Maximum causal interval cardinality among active causal pairs
    n_max = int(np.max(L_sub)) if L_sub.size > 0 else 0
    ns = np.arange(n_max + 1, dtype=np.float64)
    poly = (
        1.0
        - 9.0 * q * ns
        + 8.0 * (q ** 2) * ns * (ns - 1.0)
        - (4.0 / 3.0) * (q ** 3) * ns * (ns - 1.0) * (ns - 2.0)
    )
    f_lut = np.exp(ns * log_1me) * poly

    # Accumulate weighted sum per column j in idx
    L_int = L_sub.astype(np.int32)
    weights = f_lut[L_int] * C_sub.astype(np.float64)
    s = np.sum(weights, axis=0)
    R_vals = (BDG_COEFF / (l_eps ** 2)) * (1.0 - eps * s)
    return R_vals


def get_core_mask(geom: str, t: np.ndarray, xyz: np.ndarray, rule: str, l_eps: float,
                  T_M: float, T_dS: float):
    """Return boolean mask for bulk-core selection rule."""
    r = np.linalg.norm(xyz, axis=1)
    if geom == "M4":
        t0 = 0.0
        tc = 0.5 * T_M
        dt_half = 0.5 * T_M
        d_past = (t - t0) - r  # minimum coordinate/proper-time distance to past boundary cone
        if rule == "a_subdiam_f0.55":
            return (np.abs(t - tc) + r) < (0.55 * dt_half)
        elif rule == "b_pastbuf_c2.5":
            return d_past > (2.5 * l_eps)
        elif rule == "b_pastbuf_c3.0":
            return d_past > (3.0 * l_eps)
        elif rule == "b_pastbuf_c3.5":
            return d_past > (3.5 * l_eps)
        elif rule == "c_pastcone_2.5":
            # Past lightcone of depth >= 2.5 l_eps lies 100% inside diamond:
            # r + d <= (t - d) - t0  <=>  (t - t0) - r >= 2 d = 5.0 l_eps
            return d_past >= (5.0 * l_eps)
        else:
            raise ValueError(f"Unknown rule: {rule}")
    else:  # dS4 in conformally flat coords eta in [-e^T, -1]
        eT = np.exp(T_dS)
        eta_0 = -eT
        eta_1 = -1.0
        eta_c = 0.5 * (eta_0 + eta_1)
        d_eta_half = 0.5 * (eta_1 - eta_0)
        # Proper time along constant-r past-directed curve to past boundary eta_0 + r:
        # t_min_ds = ln((e^T - r) / |eta|)
        t_min_ds = np.log(np.maximum(eT - r, 1e-12) / np.abs(t))
        if rule == "a_subdiam_f0.55":
            return (np.abs(t - eta_c) + r) < (0.55 * d_eta_half)
        elif rule == "b_pastbuf_c2.5":
            return t_min_ds > (2.5 * l_eps)
        elif rule == "b_pastbuf_c3.0":
            return t_min_ds > (3.0 * l_eps)
        elif rule == "b_pastbuf_c3.5":
            return t_min_ds > (3.5 * l_eps)
        elif rule == "c_pastcone_2.5":
            # Worst-case earliest point on past lightcone of proper depth d = 2.5 l_eps:
            # delta_eta = |eta| * (exp(d) - 1) must satisfy 2 * delta_eta <= (eta - eta_0) - r
            delta_eta = np.abs(t) * (np.exp(2.5 * l_eps) - 1.0)
            return ((t - eta_0) - r) >= (2.0 * delta_eta)
        else:
            raise ValueError(f"Unknown rule: {rule}")


def wls_linear_fit(x: np.ndarray, y: np.ndarray, sy: np.ndarray):
    """Weighted least squares fit y = R0 + c2 * x, returning parameter dict and fit stats."""
    valid = np.isfinite(y) & np.isfinite(sy) & (sy > 0.0)
    x, y, sy = x[valid], y[valid], sy[valid]
    if x.size < 2:
        return None
    w = 1.0 / (sy ** 2)
    S = np.sum(w)
    Sx = np.sum(w * x)
    Sxx = np.sum(w * x * x)
    Sy = np.sum(w * y)
    Sxy = np.sum(w * x * y)
    Delta = S * Sxx - Sx * Sx
    R0 = (Sxx * Sy - Sx * Sxy) / Delta
    c2 = (S * Sxy - Sx * Sy) / Delta
    s_R0 = np.sqrt(Sxx / Delta)
    s_c2 = np.sqrt(S / Delta)
    resid = y - (R0 + c2 * x)
    chi2 = np.sum(w * resid * resid)
    dof = max(x.size - 2, 1)
    z_12 = (R0 - R_EXACT) / s_R0
    return {
        "n_pts": int(x.size),
        "R0": float(R0),
        "s_R0": float(s_R0),
        "c2": float(c2),
        "s_c2": float(s_c2),
        "chi2": float(chi2),
        "dof": int(dof),
        "chi2_dof": float(chi2 / dof),
        "pct": float(100.0 * R0 / R_EXACT),
        "z_12": float(z_12),
    }


def main():
    t_start = time.perf_counter()
    V = volume_ds4(T_DS, H_DS)
    T_M = (24.0 * V / np.pi) ** 0.25
    rho = N_EXP / V
    ell = rho ** (-0.25)

    print("=" * 88)
    print("WAVE 10 AGENT 6: 4D BDG PAST-BOUNDARY BIAS ELIMINATOR")
    print("=" * 88)
    print(f"Geometry: dS_4 (H={H_DS}, R={R_EXACT:.1f}, T_dS={T_DS:.2f}) vs volume-matched M_4 (T_M={T_M:.4f})")
    print(f"4-volume V = {V:.4f}, N_exp = {N_EXP}, rho = {rho:.2f}, ell = {ell:.5f}, M = {M_PAIRS} pairs")
    print("eps values: " + ", ".join(f"{l:.2f}->{(ell/l)**4:.4f} (l/ell={l/ell:.2f})" for l in L_EPS_LIST))
    print()

    rules = [
        "a_subdiam_f0.55",
        "b_pastbuf_c2.5",
        "b_pastbuf_c3.0",
        "b_pastbuf_c3.5",
        "c_pastcone_2.5",
    ]

    # Store per-pair results: dict[rule][l_idx] = list of dicts
    data_ds = {r: [[] for _ in L_EPS_LIST] for r in rules}
    data_m4 = {r: [[] for _ in L_EPS_LIST] for r in rules}
    cnt_ds = {r: [[] for _ in L_EPS_LIST] for r in rules}
    cnt_m4 = {r: [[] for _ in L_EPS_LIST] for r in rules}

    for m in range(M_PAIRS):
        rng_ds = np.random.default_rng(SEED_BASE + 1000 + m)
        rng_m4 = np.random.default_rng(SEED_BASE + 2000 + m)

        # dS_4 realization
        t0 = time.perf_counter()
        eta, xyz_ds = sample_ds4_diamond(rng_ds, T_DS, N_EXP, H_DS)
        C_ds, L_ds = build_causal_and_counts_f32(eta, xyz_ds)
        t_ds_build = time.perf_counter() - t0

        for li, l_eps in enumerate(L_EPS_LIST):
            eps = (ell / l_eps) ** 4
            for rule in rules:
                mask = get_core_mask("dS4", eta, xyz_ds, rule, l_eps, T_M, T_DS)
                vals = compute_bdg_R_on_mask(C_ds, L_ds, mask, eps, l_eps)
                cnt_ds[rule][li].append(int(mask.sum()))
                data_ds[rule][li].append(float(np.mean(vals)) if vals.size > 0 else np.nan)

        del C_ds, L_ds

        # M_4 realization
        t0 = time.perf_counter()
        t_m4, xyz_m4 = sample_minkowski_diamond(rng_m4, T_M, N_EXP)
        C_m4, L_m4 = build_causal_and_counts_f32(t_m4, xyz_m4)
        t_m4_build = time.perf_counter() - t0

        for li, l_eps in enumerate(L_EPS_LIST):
            eps = (ell / l_eps) ** 4
            for rule in rules:
                mask = get_core_mask("M4", t_m4, xyz_m4, rule, l_eps, T_M, T_DS)
                vals = compute_bdg_R_on_mask(C_m4, L_m4, mask, eps, l_eps)
                cnt_m4[rule][li].append(int(mask.sum()))
                data_m4[rule][li].append(float(np.mean(vals)) if vals.size > 0 else np.nan)

        del C_m4, L_m4
        print(f"Pair {m+1}/{M_PAIRS} done (N_dS={eta.size}, N_M4={t_m4.size}, "
              f"build dS={t_ds_build:.2f}s M4={t_m4_build:.2f}s)", flush=True)

    print()
    # Report tables per rule
    summary_rows = []
    for rule in rules:
        print("-" * 88)
        print(f"RULE: {rule}")
        print(f"{'l_eps':>6} {'l^2':>7} {'n_dS':>6} {'n_M4':>6} | "
              f"{'R_M (bias)':>16} | {'R_dS':>16} | {'Delta_R':>16} | "
              f"{'Rec%':>6} {'SNR_dS':>6} {'SNR_p':>6}")
        xs = L_EPS_LIST ** 2
        y_ds_mean, y_ds_sem = [], []
        y_m4_mean, y_m4_sem = [], []
        y_df_mean, y_df_sem = [], []

        for li, l_eps in enumerate(L_EPS_LIST):
            a_ds = np.array(data_ds[rule][li], dtype=np.float64)
            a_m4 = np.array(data_m4[rule][li], dtype=np.float64)
            a_df = a_ds - a_m4
            n_ds_avg = np.mean(cnt_ds[rule][li])
            n_m4_avg = np.mean(cnt_m4[rule][li])

            v_ds = np.isfinite(a_ds)
            v_m4 = np.isfinite(a_m4)
            v_df = np.isfinite(a_df)

            m_ds = np.mean(a_ds[v_ds]) if np.any(v_ds) else np.nan
            s_ds = np.std(a_ds[v_ds], ddof=1) if np.sum(v_ds) > 1 else np.nan
            se_ds = s_ds / np.sqrt(np.sum(v_ds)) if np.sum(v_ds) > 1 else np.nan

            m_m4 = np.mean(a_m4[v_m4]) if np.any(v_m4) else np.nan
            s_m4 = np.std(a_m4[v_m4], ddof=1) if np.sum(v_m4) > 1 else np.nan
            se_m4 = s_m4 / np.sqrt(np.sum(v_m4)) if np.sum(v_m4) > 1 else np.nan

            m_df = np.mean(a_df[v_df]) if np.any(v_df) else np.nan
            s_df = np.std(a_df[v_df], ddof=1) if np.sum(v_df) > 1 else np.nan
            se_df = s_df / np.sqrt(np.sum(v_df)) if np.sum(v_df) > 1 else np.nan

            rec_pct = 100.0 * m_ds / R_EXACT if np.isfinite(m_ds) else np.nan
            snr_ds = m_ds / s_ds if (np.isfinite(s_ds) and s_ds > 0) else np.nan
            snr_pool = m_df / np.sqrt(0.5 * (s_ds**2 + s_m4**2)) if (
                np.isfinite(s_ds) and np.isfinite(s_m4) and (s_ds**2 + s_m4**2) > 0
            ) else np.nan

            y_ds_mean.append(m_ds); y_ds_sem.append(se_ds)
            y_m4_mean.append(m_m4); y_m4_sem.append(se_m4)
            y_df_mean.append(m_df); y_df_sem.append(se_df)

            print(f"{l_eps:6.2f} {l_eps**2:7.4f} {n_ds_avg:6.1f} {n_m4_avg:6.1f} | "
                  f"{m_m4:+7.3f}+/-{se_m4:5.3f} | {m_ds:+7.3f}+/-{se_ds:5.3f} | "
                  f"{m_df:+7.3f}+/-{se_df:5.3f} | {rec_pct:6.1f} {snr_ds:6.2f} {snr_pool:6.2f}")

        fit_ds = wls_linear_fit(xs, np.array(y_ds_mean), np.array(y_ds_sem))
        fit_m4 = wls_linear_fit(xs, np.array(y_m4_mean), np.array(y_m4_sem))
        fit_df = wls_linear_fit(xs, np.array(y_df_mean), np.array(y_df_sem))

        if fit_ds:
            print(f"  WLS raw dS_4  : R_0 = {fit_ds['R0']:+.4f} +/- {fit_ds['s_R0']:.4f} "
                  f"({fit_ds['pct']:.1f}%, z={fit_ds['z_12']:+.2f}s), "
                  f"c2 = {fit_ds['c2']:+.2f} +/- {fit_ds['s_c2']:.2f}, chi2/dof = {fit_ds['chi2_dof']:.3f}")
        if fit_m4:
            print(f"  WLS M_4 bias  : R_0 = {fit_m4['R0']:+.4f} +/- {fit_m4['s_R0']:.4f} "
                  f"(z_0={fit_m4['R0']/fit_m4['s_R0']:+.2f}s), "
                  f"c2 = {fit_m4['c2']:+.2f} +/- {fit_m4['s_c2']:.2f}, chi2/dof = {fit_m4['chi2_dof']:.3f}")
        if fit_df:
            print(f"  WLS Delta_R   : R_0 = {fit_df['R0']:+.4f} +/- {fit_df['s_R0']:.4f} "
                  f"({fit_df['pct']:.1f}%, z={fit_df['z_12']:+.2f}s), "
                  f"c2 = {fit_df['c2']:+.2f} +/- {fit_df['s_c2']:.2f}, chi2/dof = {fit_df['chi2_dof']:.3f}")

        summary_rows.append((rule, fit_ds, fit_m4, fit_df))

    print("\n" + "=" * 88)
    print("SUMMARY VERDICT (target: |M_4 bias| ~ 0 and |R_0 - 12.00| <= 1 sigma)")
    print("=" * 88)
    for rule, f_ds, f_m4, f_df in summary_rows:
        if f_ds is None or f_m4 is None:
            print(f"{rule:18s}: INSUFFICIENT DATA")
            continue
        bias_ok = abs(f_m4["R0"] / f_m4["s_R0"]) <= 1.5 and abs(f_m4["R0"]) <= 1.5
        r0_ok = abs(f_ds["z_12"]) <= 1.0
        if bias_ok and r0_ok:
            verdict = "PASS"
        elif r0_ok or bias_ok:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
        print(f"{rule:18s}: R0_dS={f_ds['R0']:+6.3f}+/-{f_ds['s_R0']:.3f} ({f_ds['pct']:5.1f}%, z={f_ds['z_12']:+5.2f}s) | "
              f"R0_M4={f_m4['R0']:+6.3f}+/-{f_m4['s_R0']:.3f} | "
              f"R0_Delta={f_df['R0']:+6.3f}+/-{f_df['s_R0']:.3f} ({f_df['pct']:5.1f}%, z={f_df['z_12']:+5.2f}s) | {verdict}")

    print(f"\nTotal runtime: {time.perf_counter() - t_start:.2f} s")


if __name__ == "__main__":
    main()
