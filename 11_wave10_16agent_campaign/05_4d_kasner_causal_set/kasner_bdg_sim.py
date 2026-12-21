import time
import math
import numpy as np
from scipy import integrate
from scipy import stats

# ==============================================================================
# 1. Exact Kasner Geometry Verification & Causal Relation
# ==============================================================================
P1, P2, P3 = -1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0

def verify_kasner_curvatures():
    """Numerically verify Ricci=0 and exact Kretschmann K=64/(27 t^4) for Kasner (-1/3, 2/3, 2/3)."""
    ps = np.array([P1, P2, P3])
    s1 = np.sum(ps)
    s2 = np.sum(ps**2)
    t_test = 1.37
    R00 = (s1 - s2) / t_test**2
    Rii = ps * (s1 - 1.0) / t_test**2
    R = -R00 + np.sum(Rii)
    # Exact Kretschmann: K = R_{abcd} R^{abcd} = 4 sum_i (R_{0i0i})^2 + 4 sum_{i<j} (R_{ijij})^2
    # = (4/t^4) * [sum (p_i(p_i-1))^2 + sum_{i<j} (p_i p_j)^2] = -16 p1 p2 p3 / t^4 = 64 / (27 t^4)
    K_num = (4.0 / t_test**4) * (
        np.sum((ps * (ps - 1.0))**2) +
        (ps[0]*ps[1])**2 + (ps[0]*ps[2])**2 + (ps[1]*ps[2])**2
    )
    K_exact_64 = 64.0 / (27.0 * t_test**4)
    K_prompt_16 = 16.0 / (27.0 * t_test**4)
    print(f"[Geometry Check] sum(p_i)={s1:.12f}, sum(p_i^2)={s2:.12f}")
    print(f"[Geometry Check] R00={R00:.2e}, max|Rii|={np.max(np.abs(Rii)):.2e}, R={R:.2e}")
    print(f"[Geometry Check] K(t={t_test}) = {K_num:.12f} vs 64/(27 t^4) = {K_exact_64:.12f} (diff={abs(K_num-K_exact_64):.2e})")
    print(f"[Geometry Check] Note: prompt cited 16/(27 t^4) = {K_prompt_16:.12f} (exact factor of 4 smaller than R_abcd^2 = -16 p1 p2 p3 / t^4 = 64/(27 t^4))")


# 12-point Gauss-Legendre nodes/weights on [0, 1]
_GL_N = 12
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GL_N)
_GL_U = 0.5 * (_GL_X + 1.0)
_GL_WU = 0.5 * _GL_W


def kasner_X_max(t1, t2):
    return 0.75 * (t2**(4.0/3.0) - t1**(4.0/3.0))


def kasner_R_max(t1, t2):
    return 3.0 * (t2**(1.0/3.0) - t1**(1.0/3.0))


def kasner_boundary_X_R(t1, t2, k):
    t1 = np.asarray(t1, dtype=np.float64)[..., None]
    t2 = np.asarray(t2, dtype=np.float64)[..., None]
    k = np.asarray(k, dtype=np.float64)[..., None]
    dt = t2 - t1
    t = t1 + dt * _GL_U
    denom = np.sqrt(1.0 + (k * t)**2)
    X = dt[..., 0] * np.sum(_GL_WU * (k * t**(4.0/3.0) / denom), axis=-1)
    R = dt[..., 0] * np.sum(_GL_WU * (t**(-2.0/3.0) / denom), axis=-1)
    return X, R


def kasner_is_causal_exact(t1, t2, dx, dr, newton_iters=5):
    Xmax = kasner_X_max(t1, t2)
    Rmax = kasner_R_max(t1, t2)
    possible = (t2 > t1) & (dx <= Xmax) & (dr <= Rmax)
    res = np.zeros(np.broadcast(t1, t2, dx, dr).shape, dtype=bool)
    if not np.any(possible):
        return res

    t1p = np.broadcast_to(t1, res.shape)[possible]
    t2p = np.broadcast_to(t2, res.shape)[possible]
    dxp = np.broadcast_to(dx, res.shape)[possible]
    drp = np.broadcast_to(dr, res.shape)[possible]
    Xmaxp = np.broadcast_to(Xmax, res.shape)[possible]
    Rmaxp = np.broadcast_to(Rmax, res.shape)[possible]

    causal = np.zeros(t1p.shape, dtype=bool)
    edge_dx0 = (dxp == 0.0)
    edge_dr0 = (drp == 0.0)
    causal[edge_dx0] = drp[edge_dx0] <= Rmaxp[edge_dx0]
    causal[edge_dr0] = dxp[edge_dr0] <= Xmaxp[edge_dr0]

    mid_mask = ~(edge_dx0 | edge_dr0)
    if np.any(mid_mask):
        t1m = t1p[mid_mask]
        t2m = t2p[mid_mask]
        dxm = dxp[mid_mask]
        drm = drp[mid_mask]
        Xmm = Xmaxp[mid_mask]

        tmid = 0.5 * (t1m + t2m)
        ux = np.clip(dxm / Xmm, 1e-12, 1.0 - 1e-12)
        kt_init = ux / np.sqrt(1.0 - ux**2)
        k = np.clip(kt_init / tmid, 1e-12, 1e12)

        dt = t2m - t1m
        t_nodes = t1m[:, None] + dt[:, None] * _GL_U[None, :]
        t_43 = t_nodes**(4.0 / 3.0)
        t_m23 = t_nodes**(-2.0 / 3.0)
        t_sq = t_nodes**2
        w = dt[:, None] * _GL_WU[None, :]

        for _ in range(newton_iters):
            s = 1.0 + (k[:, None]**2) * t_sq
            sq = np.sqrt(s)
            Xk = np.sum(w * (k[:, None] * t_43 / sq), axis=1)
            err = Xk - dxm
            if np.max(np.abs(err)) < 1e-10:
                break
            dXdk = np.sum(w * (t_43 / (s * sq)), axis=1)
            k_new = k - err / np.maximum(dXdk, 1e-30)
            k = np.where(k_new > 0.0, k_new, 0.5 * k)

        sq = np.sqrt(1.0 + (k[:, None]**2) * t_sq)
        Rk = np.sum(w * (t_m23 / sq), axis=1)
        Xk = np.sum(w * (k[:, None] * t_43 / sq), axis=1)
        R_bound = Rk - k * (dxm - Xk)
        causal[mid_mask] = drm <= R_bound

    res[possible] = causal
    return res


def verify_kasner_causal_against_quad(t_min=0.4, t_max=2.4, n_tests=50):
    rng = np.random.default_rng(42)
    t1 = rng.uniform(t_min, t_max - 0.5, n_tests)
    t2 = t1 + rng.uniform(0.05, 0.5, n_tests)
    k_true = np.exp(rng.uniform(-4.0, 4.0, n_tests))

    X_quad = np.zeros(n_tests)
    R_quad = np.zeros(n_tests)
    for i in range(n_tests):
        X_quad[i], _ = integrate.quad(
            lambda t: k_true[i] * t**(4.0/3.0) / math.sqrt(1.0 + (k_true[i]*t)**2),
            t1[i], t2[i], epsabs=1e-13, epsrel=1e-13
        )
        R_quad[i], _ = integrate.quad(
            lambda t: t**(-2.0/3.0) / math.sqrt(1.0 + (k_true[i]*t)**2),
            t1[i], t2[i], epsabs=1e-13, epsrel=1e-13
        )

    X_gl, R_gl = kasner_boundary_X_R(t1, t2, k_true)
    max_err_X = np.max(np.abs(X_gl - X_quad))
    max_err_R = np.max(np.abs(R_gl - R_quad))
    inside = kasner_is_causal_exact(t1, t2, X_quad, R_quad * (1.0 - 1e-6))
    outside = kasner_is_causal_exact(t1, t2, X_quad, R_quad * (1.0 + 1e-6))
    print(f"[Causal Check] max|X_GL - X_quad|={max_err_X:.2e}, max|R_GL - R_quad|={max_err_R:.2e}")
    print(f"[Causal Check] inside={inside.sum()}/{n_tests}, outside={outside.sum()}/{n_tests} (expect {n_tests}/{n_tests} and 0/{n_tests})")
    assert inside.all() and not outside.any(), "Causal boundary check failed!"


def kasner_diamond_max_R(t, x, t_min, t_max, k_iters=6):
    dx = np.abs(x)
    def max_r_segment(t1, t2, dx_arr):
        Xmax = kasner_X_max(t1, t2)
        Rmax = kasner_R_max(t1, t2)
        out = np.zeros_like(dx_arr, dtype=np.float64)
        ok = (t2 > t1) & (dx_arr <= Xmax)
        if not np.any(ok):
            return out
        t1o = np.broadcast_to(t1, dx_arr.shape)[ok]
        t2o = np.broadcast_to(t2, dx_arr.shape)[ok]
        dxo = dx_arr[ok]
        Xmo = np.broadcast_to(Xmax, dx_arr.shape)[ok]
        Rmo = np.broadcast_to(Rmax, dx_arr.shape)[ok]
        tmid = 0.5 * (t1o + t2o)
        ux = np.clip(dxo / Xmo, 1e-12, 1.0 - 1e-12)
        kt = ux / np.sqrt(1.0 - ux**2)
        k = np.clip(kt / tmid, 1e-12, 1e12)
        dt = t2o - t1o
        t_nodes = t1o[:, None] + dt[:, None] * _GL_U[None, :]
        t_43 = t_nodes**(4.0 / 3.0)
        t_m23 = t_nodes**(-2.0 / 3.0)
        t_sq = t_nodes**2
        w = dt[:, None] * _GL_WU[None, :]
        for _ in range(k_iters):
            s = 1.0 + (k[:, None]**2) * t_sq
            sq = np.sqrt(s)
            Xk = np.sum(w * (k[:, None] * t_43 / sq), axis=1)
            dXdk = np.sum(w * (t_43 / (s * sq)), axis=1)
            kn = k - (Xk - dxo) / np.maximum(dXdk, 1e-30)
            k = np.where(kn > 0.0, kn, 0.5 * k)
        sq = np.sqrt(1.0 + (k[:, None]**2) * t_sq)
        Rk = np.sum(w * (t_m23 / sq), axis=1)
        out[ok] = np.where(dxo == 0.0, Rmo, Rk)
        return out
    return np.minimum(max_r_segment(t_min, t, dx), max_r_segment(t, t_max, dx))


def kasner_diamond_volume(t_min, t_max, nt=80, nx=80):
    ts, wt = np.polynomial.legendre.leggauss(nt)
    ts = 0.5 * (t_max - t_min) * (ts + 1.0) + t_min
    wt = 0.5 * (t_max - t_min) * wt
    vol = 0.0
    xs_unit, wx_unit = np.polynomial.legendre.leggauss(nx)
    xs_unit = 0.5 * (xs_unit + 1.0)
    wx_unit = 0.5 * wx_unit
    for t, wti in zip(ts, wt):
        x_lim = min(kasner_X_max(t_min, t), kasner_X_max(t, t_max))
        if x_lim <= 0:
            continue
        x_arr = x_lim * xs_unit
        t_arr = np.full_like(x_arr, t)
        r_arr = kasner_diamond_max_R(t_arr, x_arr, t_min, t_max, k_iters=8)
        area_x = 2.0 * np.sum(wx_unit * x_lim * np.pi * r_arr**2)
        vol += wti * t * area_x
    return vol


def sprinkle_kasner_diamond(N_exp, t_min, t_max, rng):
    N = rng.poisson(N_exp)
    t_grid = np.linspace(t_min, t_max, 200)
    x_lim_max = np.max(np.minimum(kasner_X_max(t_min, t_grid), kasner_X_max(t_grid, t_max)))
    r_lim_max = np.max(np.minimum(kasner_R_max(t_min, t_grid), kasner_R_max(t_grid, t_max)))

    pts_t, pts_x, pts_y, pts_z = [], [], [], []
    collected = 0
    while collected < N:
        batch = max(5000, int((N - collected) * 18))
        t_cand = rng.uniform(t_min, t_max, batch)
        keep_vol = rng.uniform(0.0, t_max, batch) <= t_cand
        t_cand = t_cand[keep_vol]
        x_cand = rng.uniform(-x_lim_max, x_lim_max, t_cand.size)
        x_lim = np.minimum(kasner_X_max(t_min, t_cand), kasner_X_max(t_cand, t_max))
        keep_x = np.abs(x_cand) <= x_lim
        t_cand, x_cand = t_cand[keep_x], x_cand[keep_x]
        if t_cand.size == 0:
            continue
        r_max = kasner_diamond_max_R(t_cand, x_cand, t_min, t_max, k_iters=6)
        y_cand = rng.uniform(-r_lim_max, r_lim_max, t_cand.size)
        z_cand = rng.uniform(-r_lim_max, r_lim_max, t_cand.size)
        keep_r = (y_cand**2 + z_cand**2) <= r_max**2
        if np.any(keep_r):
            pts_t.append(t_cand[keep_r])
            pts_x.append(x_cand[keep_r])
            pts_y.append(y_cand[keep_r])
            pts_z.append(z_cand[keep_r])
            collected += int(np.sum(keep_r))

    t = np.concatenate(pts_t)[:N]
    x = np.concatenate(pts_x)[:N]
    y = np.concatenate(pts_y)[:N]
    z = np.concatenate(pts_z)[:N]
    order = np.argsort(t)
    return t[order], x[order], y[order], z[order]


def build_causal_matrix_kasner(t, x, y, z):
    N = t.size
    C = np.zeros((N, N), dtype=np.float32)
    block = 256
    for i0 in range(0, N, block):
        i1 = min(i0 + block, N)
        ti = t[i0:i1, None]
        tj = t[None, i0:]
        dx = np.abs(x[None, i0:] - x[i0:i1, None])
        dr = np.sqrt((y[None, i0:] - y[i0:i1, None])**2 + (z[None, i0:] - z[i0:i1, None])**2)
        C[i0:i1, i0:] = kasner_is_causal_exact(ti, tj, dx, dr, newton_iters=5).astype(np.float32)
    return C


# ==============================================================================
# 2. Minkowski & de Sitter Sprinkling
# ==============================================================================
def minkowski_diamond_volume(T):
    return (math.pi / 24.0) * T**4


def sprinkle_minkowski_diamond(N_exp, T, rng):
    N = rng.poisson(N_exp)
    t_min, t_max = -0.5 * T, 0.5 * T
    pts = []
    collected = 0
    while collected < N:
        batch = max(5000, (N - collected) * 14)
        t = rng.uniform(t_min, t_max, batch)
        rmax = 0.5 * T - np.abs(t)
        xyz = rng.uniform(-0.5 * T, 0.5 * T, (batch, 3))
        keep = np.sum(xyz**2, axis=1) <= rmax**2
        if np.any(keep):
            pts.append(np.column_stack((t[keep], xyz[keep])))
            collected += int(np.sum(keep))
    arr = np.vstack(pts)[:N]
    arr = arr[np.argsort(arr[:, 0])]
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def build_causal_matrix_minkowski(t, x, y, z):
    N = t.size
    C = np.zeros((N, N), dtype=np.float32)
    block = 512
    for i0 in range(0, N, block):
        i1 = min(i0 + block, N)
        dt = t[None, i0:] - t[i0:i1, None]
        dr2 = (
            (x[None, i0:] - x[i0:i1, None])**2 +
            (y[None, i0:] - y[i0:i1, None])**2 +
            (z[None, i0:] - z[i0:i1, None])**2
        )
        C[i0:i1, i0:] = ((dt > 0.0) & (dr2 <= dt**2)).astype(np.float32)
    return C


def ds4_diamond_volume(H, t_min, t_max):
    eta1 = -math.exp(-H * t_min) / H
    eta2 = -math.exp(-H * t_max) / H
    def integrand(eta):
        r = min(eta - eta1, eta2 - eta)
        return (4.0 * math.pi / 3.0) * r**3 / (H * eta)**4
    vol, _ = integrate.quad(integrand, eta1, eta2, epsabs=1e-13, epsrel=1e-13)
    return vol


def sprinkle_ds4_diamond(N_exp, H, t_min, t_max, rng):
    N = rng.poisson(N_exp)
    eta1 = -math.exp(-H * t_min) / H
    eta2 = -math.exp(-H * t_max) / H
    d_eta = eta2 - eta1
    pts = []
    collected = 0
    while collected < N:
        batch = max(6000, (N - collected) * 28)
        eta = rng.uniform(eta1, eta2, batch)
        keep_w = rng.uniform(0.0, 1.0, batch) <= (eta2 / eta)**4
        eta = eta[keep_w]
        if eta.size == 0:
            continue
        rmax = np.minimum(eta - eta1, eta2 - eta)
        xyz = rng.uniform(-0.5 * d_eta, 0.5 * d_eta, (eta.size, 3))
        keep_r = np.sum(xyz**2, axis=1) <= rmax**2
        if np.any(keep_r):
            pts.append(np.column_stack((eta[keep_r], xyz[keep_r])))
            collected += int(np.sum(keep_r))
    arr = np.vstack(pts)[:N]
    arr = arr[np.argsort(arr[:, 0])]
    t_proper = -np.log(-H * arr[:, 0]) / H
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], t_proper


# ==============================================================================
# 3. Fast Float32 BLAS C @ C Verification vs int64
# ==============================================================================
def verify_blas_f32_vs_i64(C_f32):
    N2 = C_f32 @ C_f32
    C_i64 = C_f32.astype(np.int64)
    sub = min(600, C_f32.shape[0])
    N2_sub_f32 = (C_f32[:sub] @ C_f32[:, :sub]).astype(np.int64)
    N2_sub_i64 = C_i64[:sub] @ C_i64[:, :sub]
    max_diff = int(np.max(np.abs(N2_sub_f32 - N2_sub_i64)))
    max_val = int(np.max(N2))
    print(f"[BLAS Check] max interval size N2_max={max_val} (exact float32 integer limit = 2^24 = 16,777,216)")
    print(f"[BLAS Check] max |f32 - i64| on {sub}x{sub} block = {max_diff}")
    assert max_diff == 0 and max_val < 2**24, "float32 BLAS contraction has error!"
    return N2


# ==============================================================================
# 4. Smeared 4D BDG Estimator & Variance-Subtracted <R^2>_core
# ==============================================================================
def compute_f4_weights(max_n, eps):
    n = np.arange(max_n + 1, dtype=np.float64)
    one_m = 1.0 - eps
    u = eps / one_m
    poly = (
        1.0
        - 9.0 * u * n
        + 8.0 * (u**2) * n * (n - 1.0)
        - (4.0 / 3.0) * (u**3) * n * (n - 1.0) * (n - 2.0)
    )
    return eps * (one_m**n) * poly


def evaluate_bdg_core(C_f32, N2_f32, core_mask, rho, l_eps):
    eps = 1.0 / (rho * l_eps**4)
    alpha = 8.0 / (math.sqrt(6.0) * l_eps**2)

    max_n = int(np.max(N2_f32))
    w_lut = compute_f4_weights(max_n, eps)

    core_idx = np.where(core_mask)[0]
    R_vals = np.empty(core_idx.size, dtype=np.float64)
    R2_naive = np.empty(core_idx.size, dtype=np.float64)
    R2_sub = np.empty(core_idx.size, dtype=np.float64)
    var_diag_vals = np.empty(core_idx.size, dtype=np.float64)
    past_counts = np.empty(core_idx.size, dtype=np.int64)

    for k, j in enumerate(core_idx):
        past_y = np.where(C_f32[:, j] > 0.5)[0]
        past_counts[k] = past_y.size
        if past_y.size == 0:
            R_vals[k] = alpha
            R2_naive[k] = alpha**2
            R2_sub[k] = alpha**2
            var_diag_vals[k] = 0.0
            continue
        ns = N2_f32[past_y, j].astype(np.int64)
        ws = w_lut[ns]
        S = np.sum(ws)
        S2 = np.sum(ws**2)
        r_j = alpha * (1.0 - S)
        R_vals[k] = r_j
        R2_naive[k] = r_j**2
        var_diag_vals[k] = (alpha**2) * S2
        R2_sub[k] = r_j**2 - (alpha**2) * S2

    return {
        "eps": eps, "alpha": alpha,
        "n_core": core_idx.size,
        "mean_past": float(np.mean(past_counts)),
        "R_mean": float(np.mean(R_vals)),
        "R_std_elem": float(np.std(R_vals, ddof=1)),
        "R2_naive_mean": float(np.mean(R2_naive)),
        "R2_sub_mean": float(np.mean(R2_sub)),
        "var_diag_mean": float(np.mean(var_diag_vals)),
    }


def summarize_ensemble(name, results_list, R_true, K_true, K_desc):
    R_means = np.array([r["R_mean"] for r in results_list])
    R2_naive = np.array([r["R2_naive_mean"] for r in results_list])
    R2_sub = np.array([r["R2_sub_mean"] for r in results_list])
    var_diag = np.array([r["var_diag_mean"] for r in results_list])
    n_cores = np.array([r["n_core"] for r in results_list])
    past_m = np.array([r["mean_past"] for r in results_list])
    M = len(results_list)

    R_m, R_se = float(np.mean(R_means)), float(np.std(R_means, ddof=1) / math.sqrt(M))
    R2n_m, R2n_se = float(np.mean(R2_naive)), float(np.std(R2_naive, ddof=1) / math.sqrt(M))
    R2s_m, R2s_se = float(np.mean(R2_sub)), float(np.std(R2_sub, ddof=1) / math.sqrt(M))
    vd_m = float(np.mean(var_diag))

    t_R_zero = R_m / R_se if R_se > 0 else float("nan")
    t_R_true = (R_m - R_true) / R_se if R_se > 0 else float("nan")
    t_R2s_zero = R2s_m / R2s_se if R2s_se > 0 else float("nan")
    p_R_zero = 2.0 * (1.0 - stats.t.cdf(abs(t_R_zero), df=M-1))
    p_R2s_zero = 2.0 * (1.0 - stats.t.cdf(abs(t_R2s_zero), df=M-1))

    print(f"\n=== {name} (M={M}, R_true={R_true:.4f}, {K_desc}) ===")
    print(f"  eps={results_list[0]['eps']:.6f}, alpha={results_list[0]['alpha']:.4f}")
    print(f"  mean n_core={np.mean(n_cores):.1f}, mean |I^-(x)|={np.mean(past_m):.1f}")
    print(f"  <R_hat_core>       = {R_m:+.4f} +/- {R_se:.4f}  (t vs 0 = {t_R_zero:+.2f}, p = {p_R_zero:.4g}; t vs R_true = {t_R_true:+.2f})")
    print(f"  <R_hat_core^2> raw = {R2n_m:+.4f} +/- {R2n_se:.4f}  (Poisson var_diag = {vd_m:.4f})")
    print(f"  <R^2>_core (sub)   = {R2s_m:+.4f} +/- {R2s_se:.4f}  (t vs 0 = {t_R2s_zero:+.2f}, p = {p_R2s_zero:.4g})")
    print(f"  (<R_hat_core>)^2   = {R_m**2:+.4f}")
    return {
        "name": name, "M": M, "R_true": R_true, "K_true": K_true,
        "R_means": R_means, "R_m": R_m, "R_se": R_se,
        "R2n_m": R2n_m, "R2n_se": R2n_se, "vd_m": vd_m,
        "R2s_means": R2_sub, "R2s_m": R2s_m, "R2s_se": R2s_se,
        "t_R_zero": t_R_zero, "p_R_zero": p_R_zero,
        "t_R2s_zero": t_R2s_zero, "p_R2s_zero": p_R2s_zero,
        "n_core_mean": float(np.mean(n_cores)), "eps": results_list[0]["eps"],
    }


def main():
    t0_all = time.time()
    print("=================================================================")
    print("Wave 10 Agent 5: 4D Kasner Causal-Set BDG Simulator (T=2.0)")
    print("=================================================================")
    verify_kasner_curvatures()

    # T = 2.0 so T / l_eps = 2.0 / 0.35 = 5.71 (past-tip truncation drops from +8.3 to <0.1!)
    N_exp = 3500
    M = 6
    l_eps = 0.35
    T_diam = 2.0

    # Kasner diamond: t in [0.4, 2.4] (T = 2.0, K(t) = 64/(27 t^4))
    t_min_K, t_max_K = 0.4, 2.4
    verify_kasner_causal_against_quad(t_min_K, t_max_K, n_tests=50)
    V_K = kasner_diamond_volume(t_min_K, t_max_K, nt=80, nx=80)
    rho_K = N_exp / V_K

    # Minkowski diamond: t in [-1.0, 1.0] (T = 2.0)
    V_M = minkowski_diamond_volume(T_diam)
    rho_M = N_exp / V_M

    # dS_4 diamond: H = 0.5 => R = 12 H^2 = 3.0, K = 24 H^4 = 1.5, R^2 = 9.0
    H_dS = 0.5
    t_min_dS, t_max_dS = 0.0, 2.0
    V_dS = ds4_diamond_volume(H_dS, t_min_dS, t_max_dS)
    rho_dS = N_exp / V_dS

    print(f"\n[Diamond Volumes] N_exp={N_exp}, M={M}, l_eps={l_eps}, T={T_diam} (T/l_eps={T_diam/l_eps:.2f})")
    print(f"  Minkowski [-1.0, 1.0]: V4={V_M:.6f}, rho={rho_M:.2f}, ell={rho_M**(-0.25):.5f}, eps={1/(rho_M*l_eps**4):.6f}")
    print(f"  Kasner    [ 0.4, 2.4]: V4={V_K:.6f}, rho={rho_K:.2f}, ell={rho_K**(-0.25):.5f}, eps={1/(rho_K*l_eps**4):.6f}")
    print(f"  dS_4 H={H_dS} [ 0.0, 2.0]: V4={V_dS:.6f}, rho={rho_dS:.2f}, ell={rho_dS**(-0.25):.5f}, eps={1/(rho_dS*l_eps**4):.6f}")

    # Upper-central bulk core: t_norm in [0.65, 0.88] (so proper time to past tip is >= 1.30 = 3.7*l_eps)
    # and within 45% of lateral diamond radius.
    t_lo_norm, t_hi_norm = 0.65, 0.88

    def run_kasner():
        res_list = []
        K_core_means = []
        blas_checked = False
        for m in range(M):
            rng = np.random.default_rng(1000 + m)
            ts = time.time()
            t, x, y, z = sprinkle_kasner_diamond(N_exp, t_min_K, t_max_K, rng)
            C = build_causal_matrix_kasner(t, x, y, z)
            if not blas_checked:
                N2 = verify_blas_f32_vs_i64(C)
                blas_checked = True
            else:
                N2 = C @ C
            r_perp = np.sqrt(y**2 + z**2)
            r_bnd = kasner_diamond_max_R(t, x, t_min_K, t_max_K)
            x_bnd = np.minimum(kasner_X_max(t_min_K, t), kasner_X_max(t, t_max_K))
            t_lo = t_min_K + t_lo_norm * T_diam
            t_hi = t_min_K + t_hi_norm * T_diam
            core_mask = (t >= t_lo) & (t <= t_hi) & (np.abs(x) <= 0.5 * x_bnd) & (r_perp <= 0.5 * r_bnd)
            K_core_means.append(float(np.mean(64.0 / (27.0 * t[core_mask]**4))))
            ev = evaluate_bdg_core(C, N2, core_mask, rho_K, l_eps)
            res_list.append(ev)
            print(f"  [Kasner m={m}] N={t.size}, core={ev['n_core']}, <R>={ev['R_mean']:+.3f}, <R^2>_sub={ev['R2_sub_mean']:+.3f}, <K>_core={K_core_means[-1]:.4f}, dt={time.time()-ts:.2f}s")
        return res_list, float(np.mean(K_core_means))

    def run_minkowski():
        res_list = []
        for m in range(M):
            rng = np.random.default_rng(2000 + m)
            ts = time.time()
            t, x, y, z = sprinkle_minkowski_diamond(N_exp, T_diam, rng)
            C = build_causal_matrix_minkowski(t, x, y, z)
            N2 = C @ C
            r = np.sqrt(x**2 + y**2 + z**2)
            rmax = 0.5 * T_diam - np.abs(t)
            t_lo = -0.5 * T_diam + t_lo_norm * T_diam
            t_hi = -0.5 * T_diam + t_hi_norm * T_diam
            core_mask = (t >= t_lo) & (t <= t_hi) & (r <= 0.5 * rmax)
            ev = evaluate_bdg_core(C, N2, core_mask, rho_M, l_eps)
            res_list.append(ev)
            print(f"  [Mink   m={m}] N={t.size}, core={ev['n_core']}, <R>={ev['R_mean']:+.3f}, <R^2>_sub={ev['R2_sub_mean']:+.3f}, dt={time.time()-ts:.2f}s")
        return res_list

    def run_ds4():
        res_list = []
        for m in range(M):
            rng = np.random.default_rng(3000 + m)
            ts = time.time()
            eta, x, y, z, t_prop = sprinkle_ds4_diamond(N_exp, H_dS, t_min_dS, t_max_dS, rng)
            C = build_causal_matrix_minkowski(eta, x, y, z)
            N2 = C @ C
            eta1 = -math.exp(-H_dS * t_min_dS) / H_dS
            eta2 = -math.exp(-H_dS * t_max_dS) / H_dS
            r = np.sqrt(x**2 + y**2 + z**2)
            rmax = np.minimum(eta - eta1, eta2 - eta)
            t_lo = t_min_dS + t_lo_norm * T_diam
            t_hi = t_min_dS + t_hi_norm * T_diam
            core_mask = (t_prop >= t_lo) & (t_prop <= t_hi) & (r <= 0.5 * rmax)
            ev = evaluate_bdg_core(C, N2, core_mask, rho_dS, l_eps)
            res_list.append(ev)
            print(f"  [dS_4   m={m}] N={eta.size}, core={ev['n_core']}, <R>={ev['R_mean']:+.3f}, <R^2>_sub={ev['R2_sub_mean']:+.3f}, dt={time.time()-ts:.2f}s")
        return res_list

    print("\n--- Running 4D Kasner Ensemble ---")
    res_K, K_core_mean = run_kasner()

    print("\n--- Running 4D Minkowski Ensemble ---")
    res_M = run_minkowski()

    print("\n--- Running 4D de Sitter Ensemble ---")
    res_dS = run_ds4()

    K_dS = 24.0 * H_dS**4
    R_dS = 12.0 * H_dS**2
    sum_K = summarize_ensemble("4D Kasner [0.4, 2.4]", res_K, 0.0, K_core_mean, f"K_core(exact 64/27t^4)={K_core_mean:.4f}")
    sum_M = summarize_ensemble("4D Minkowski [-1.0, 1.0]", res_M, 0.0, 0.0, "K=0.0000")
    sum_dS = summarize_ensemble(f"4D de Sitter (H={H_dS})", res_dS, R_dS, K_dS, f"K={K_dS:.4f}, R^2={R_dS**2:.4f}")

    # Pairwise Welch's t-tests
    print("\n=== Pairwise Comparisons (Welch's t-test, M=6 realizations) ===")
    for label, a, b in [
        ("Kasner - Minkowski", sum_K, sum_M),
        ("dS_4 - Kasner", sum_dS, sum_K),
        ("dS_4 - Minkowski", sum_dS, sum_M),
    ]:
        tR, pR = stats.ttest_ind(a["R_means"], b["R_means"], equal_var=False)
        dR = a["R_m"] - b["R_m"]
        seR = math.sqrt(a["R_se"]**2 + b["R_se"]**2)
        tR2, pR2 = stats.ttest_ind(a["R2s_means"], b["R2s_means"], equal_var=False)
        dR2 = a["R2s_m"] - b["R2s_m"]
        seR2 = math.sqrt(a["R2s_se"]**2 + b["R2s_se"]**2)
        print(f"  {label}:")
        print(f"    Delta <R_hat_core> = {dR:+.4f} +/- {seR:.4f} (t={tR:+.2f}, p={pR:.4g})")
        print(f"    Delta <R^2>_sub    = {dR2:+.4f} +/- {seR2:.4f} (t={tR2:+.2f}, p={pR2:.4g})")

    # Degeneracy-breaking diagnostic
    dR_dS_vs_M = sum_dS["R_m"] - sum_M["R_m"]
    dR_K_vs_M = sum_K["R_m"] - sum_M["R_m"]
    dR2_dS_vs_M = sum_dS["R2s_m"] - sum_M["R2s_m"]
    dR2_K_vs_M = sum_K["R2s_m"] - sum_M["R2s_m"]
    se_dR2_K = math.sqrt(sum_K["R2s_se"]**2 + sum_M["R2s_se"]**2)
    pred_K_if_pure_K = dR2_dS_vs_M * (K_core_mean / K_dS)
    print(f"\n=== Bridge Conjecture 2 Degeneracy-Breaking Diagnostic (Minkowski-subtracted) ===")
    print(f"  True dS_4:   R={R_dS:.4f}, R^2={R_dS**2:.4f}, K={K_dS:.4f} (R^2/K = {R_dS**2/K_dS:.2f})")
    print(f"  True Kasner: R=0.0000, R^2=0.0000, K_core={K_core_mean:.4f} (K_K/K_dS = {K_core_mean/K_dS:.4f})")
    print(f"  Observed (dS_4 - Mink):   Delta<R>={dR_dS_vs_M:+.4f}, Delta<R^2>_sub={dR2_dS_vs_M:+.4f}")
    print(f"  Observed (Kasner - Mink): Delta<R>={dR_K_vs_M:+.4f}, Delta<R^2>_sub={dR2_K_vs_M:+.4f} +/- {se_dR2_K:.4f}")
    print(f"  If Delta<R^2>_sub(dS_4 - Mink) were pure K leakage:")
    print(f"    Predicted Kasner Delta<R^2>_sub = {pred_K_if_pure_K:+.4f}")
    print(f"    Discrepancy (Obs - Pred) / SE   = {(dR2_K_vs_M - pred_K_if_pure_K)/se_dR2_K:+.2f} sigma")
    print(f"  Leakage ratio Delta<R>_K / sqrt(K_core) = {dR_K_vs_M/math.sqrt(K_core_mean):+.4f}")
    print(f"  Leakage ratio Delta<R^2>_K / K_core     = {dR2_K_vs_M/K_core_mean:+.4f}")
    print(f"  Scale reference: l_eps^2 = {l_eps**2:.4f}, l_eps^4 = {l_eps**4:.4f}")
    print(f"\nTotal runtime: {time.time() - t0_all:.2f}s")


if __name__ == "__main__":
    main()
