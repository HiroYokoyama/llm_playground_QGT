"""Core simulation and uncapped A_mid discrete Weyl detector module for Wave 17 Agent 1.

Pure local NumPy/SciPy implementation with float32 BLAS C @ C acceleration.
All observables are computed strictly from the causal matrix C (no coordinates).
"""
import numpy as np
from scipy.special import gamma as sp_gamma
from scipy.optimize import brentq


# Precomputed Gauss-Legendre nodes/weights on [0, 1]
_GL5_X, _GL5_W = np.polynomial.legendre.leggauss(5)
GL5_S = 0.5 * (_GL5_X + 1.0)
GL5_W = 0.5 * _GL5_W

_GL11_X, _GL11_W = np.polynomial.legendre.leggauss(11)
GL11_S = 0.5 * (_GL11_X + 1.0)
GL11_W = 0.5 * _GL11_W

_GL21_X, _GL21_W = np.polynomial.legendre.leggauss(21)
GL21_S = 0.5 * (_GL21_X + 1.0)
GL21_W = 0.5 * _GL21_W


def myrheim_meyer_r(d):
    """Exact Myrheim-Meyer causal ordering fraction r(d) for a d-dim Minkowski diamond."""
    return sp_gamma(d + 1.0) * sp_gamma(d / 2.0) / (2.0 * sp_gamma(1.5 * d))


def invert_myrheim_meyer(r):
    """Invert r(d) -> d on [1.5, 10.0]."""
    if r <= myrheim_meyer_r(10.0):
        return 10.0
    if r >= myrheim_meyer_r(1.5):
        return 1.5
    return float(brentq(lambda d: myrheim_meyer_r(d) - r, 1.5, 10.0, xtol=1e-6))


def _schw_n_alpha_sqrtg(r, M):
    """Refractive index n(r), lapse alpha(r), and volume density sqrt(-g)(r) for isotropic Schwarzschild."""
    u = M / (2.0 * r)
    one_plus = 1.0 + u
    one_minus = 1.0 - u
    alpha = one_minus / one_plus
    n = (one_plus ** 3) / one_minus
    sqrtg = one_minus * (one_plus ** 5)
    return n, alpha, sqrtg


def schw_exact_radial_bounds(r0, M, T):
    """Exact inward/outward radial extent of isotropic Schwarzschild diamond centered at r0 with half-height T."""
    r_h = 0.5 * M

    def _radial_time(r_a, r_b):
        rs = r_a + (r_b - r_a) * GL21_S
        us = M / (2.0 * rs)
        return float(np.sum((r_b - r_a) * GL21_W * ((1.0 + us) ** 3) / (1.0 - us)))

    r_min = brentq(lambda r: _radial_time(r, r0) - T, r_h * 1.001, r0, xtol=1e-8)
    # Outward upper bracket: since n(r) > 1, r_max < r0 + T
    r_max = brentq(lambda r: _radial_time(r0, r) - T, r0, r0 + T, xtol=1e-8)
    # Conservative transverse half-width: at r >= r_min, n >= 1, so |y|, |z| <= T (tighter bound via n(r_max))
    n_at_max, _, _ = _schw_n_alpha_sqrtg(r_max, M)
    y_max = (T / n_at_max) * 1.05
    return float(r_min), float(r_max), float(y_max)


def shapiro_time_single_to_many(p_ref, X, M, n_pts=GL5_S, w_pts=GL5_W):
    """Compute Shapiro light-travel time from a single 3D point p_ref to array X (K, 3)."""
    diff = X - p_ref[None, :]
    d = np.linalg.norm(diff, axis=1)
    acc = np.zeros(X.shape[0], dtype=np.float64)
    for s, w in zip(n_pts, w_pts):
        pos = p_ref[None, :] + s * diff
        r = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + pos[:, 2] ** 2)
        u = M / (2.0 * r)
        n_val = ((1.0 + u) ** 3) / (1.0 - u)
        acc += w * n_val
    return d * acc


def sample_minkowski_diamond(N, rng, tau=1.0):
    """Exact uniform 4-volume sprinkling in a 4D Minkowski causal diamond.

    Includes endpoints p_- = (-tau/2,0,0,0) and p_+ = (+tau/2,0,0,0).
    """
    n_int = N - 2
    half = 0.5 * tau
    u = rng.random(n_int)
    s = half * (u ** 0.25)
    signs = np.where(rng.random(n_int) < 0.5, -1.0, 1.0)
    t = signs * (half - s)
    dirs = rng.normal(size=(n_int, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rho = s * (rng.random(n_int) ** (1.0 / 3.0))
    xyz = dirs * rho[:, None]

    coords = np.empty((N, 4), dtype=np.float64)
    coords[0] = [-half, 0.0, 0.0, 0.0]
    coords[1:-1, 0] = t
    coords[1:-1, 1:] = xyz
    coords[-1] = [half, 0.0, 0.0, 0.0]
    order = np.argsort(coords[:, 0])
    coords = coords[order]

    tc = coords[:, 0]
    xc = coords[:, 1:]
    dt = tc[None, :] - tc[:, None]
    x2 = np.sum(xc * xc, axis=1)
    dx2 = x2[:, None] + x2[None, :] - 2.0 * (xc @ xc.T)
    C = ((dt > 0.0) & (dt * dt > dx2)).astype(np.float32)
    return coords, C


def sample_schwarzschild_diamond(N, rng, M_over_r0, r0=1.0, tau=1.0, n_pts=GL5_S, w_pts=GL5_W):
    """Exact Poisson sprinkling in a static vacuum 4D Schwarzschild tidal diamond in isotropic coords.

    Diamond centered at (t=0, X=r0, Y=0, Z=0), proper time tau at center.
    Uses exact radial bounds (zero clipping), exact sqrt(-g) rejection, and Gauss-Legendre Shapiro time.
    """
    M = M_over_r0 * r0
    r_h = 0.5 * M
    _, alpha0, _ = _schw_n_alpha_sqrtg(r0, M)
    T = 0.5 * tau / alpha0

    r_min_exact, r_max_exact, y_max = schw_exact_radial_bounds(r0, M, T)
    if r_min_exact <= r_h * 1.05:
        raise ValueError(f"Diamond too close to horizon: r_min={r_min_exact:.4f}, r_h={r_h:.4f}")

    # Exact bounding box with small safety margin
    x_lo = max(r_h * 1.02, r_min_exact * 0.98)
    x_hi = r_max_exact * 1.02
    z_hi = y_max

    # Maximum of sqrt(-g) = (1-u)(1+u)^5 occurs at u = 2/3 (r = 3M/4) or at x_lo if r > 3M/4
    r_grid = np.linspace(x_lo, x_hi, 200)
    _, _, sqrtg_grid = _schw_n_alpha_sqrtg(r_grid, M)
    sqrtg_max = float(np.max(sqrtg_grid)) * 1.02
    n_min_box, _, _ = _schw_n_alpha_sqrtg(np.sqrt(x_hi ** 2 + 2.0 * z_hi ** 2), M)

    p_minus = np.array([r0, 0.0, 0.0], dtype=np.float64)

    n_int = N - 2
    accepted = []
    n_acc = 0
    batch_size = max(6000, n_int * 6)
    while n_acc < n_int:
        t_cand = rng.uniform(-T, T, size=batch_size)
        x_cand = rng.uniform(x_lo, x_hi, size=batch_size)
        y_cand = rng.uniform(-z_hi, z_hi, size=batch_size)
        z_cand = rng.uniform(-z_hi, z_hi, size=batch_size)
        r_cand = np.sqrt(x_cand ** 2 + y_cand ** 2 + z_cand ** 2)
        valid_r = r_cand > r_h * 1.01
        d_euclid = np.sqrt((x_cand - r0) ** 2 + y_cand ** 2 + z_cand ** 2)
        pref = valid_r & (d_euclid * n_min_box < (T - np.abs(t_cand)))
        if not np.any(pref):
            continue
        idx = np.where(pref)[0]
        X_sub = np.column_stack([x_cand[idx], y_cand[idx], z_cand[idx]])
        t_sub = t_cand[idx]
        r_sub = r_cand[idx]

        dt_shap = shapiro_time_single_to_many(p_minus, X_sub, M, n_pts=n_pts, w_pts=w_pts)
        in_diam = (t_sub + T > dt_shap) & (T - t_sub > dt_shap)
        if not np.any(in_diam):
            continue
        X_sub = X_sub[in_diam]
        t_sub = t_sub[in_diam]
        r_sub = r_sub[in_diam]

        _, _, sqrtg = _schw_n_alpha_sqrtg(r_sub, M)
        u_vol = rng.random(len(r_sub)) * sqrtg_max
        keep = u_vol <= sqrtg
        if np.any(keep):
            pts = np.column_stack([t_sub[keep], X_sub[keep]])
            accepted.append(pts)
            n_acc += pts.shape[0]

    int_pts = np.vstack(accepted)[:n_int]
    coords = np.empty((N, 4), dtype=np.float64)
    coords[0] = [-T, r0, 0.0, 0.0]
    coords[1:-1] = int_pts
    coords[-1] = [T, r0, 0.0, 0.0]
    order = np.argsort(coords[:, 0])
    coords = coords[order]

    # Exact Shapiro light-travel-time causal matrix
    tc = coords[:, 0]
    xc = coords[:, 1:]
    r_all = np.sqrt(np.sum(xc * xc, axis=1))
    n_all, _, _ = _schw_n_alpha_sqrtg(r_all, M)
    n_min = float(np.min(n_all))
    n_max = float(np.max(n_all))

    dt = tc[None, :] - tc[:, None]
    x2 = np.sum(xc * xc, axis=1)
    dx2 = np.maximum(0.0, x2[:, None] + x2[None, :] - 2.0 * (xc @ xc.T))
    d = np.sqrt(dx2)

    future_mask = dt > 0.0
    C_bool = future_mask & (dt > n_max * d)
    ambig_i, ambig_j = np.where(future_mask & (dt >= n_min * d) & (dt <= n_max * d))

    chunk = 200_000
    for start in range(0, len(ambig_i), chunk):
        end = min(start + chunk, len(ambig_i))
        ii = ambig_i[start:end]
        jj = ambig_j[start:end]
        p1 = xc[ii]
        diff = xc[jj] - p1
        acc = np.zeros(end - start, dtype=np.float64)
        for s, w in zip(n_pts, w_pts):
            pos = p1 + s * diff
            r_mid = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + pos[:, 2] ** 2)
            u_mid = M / (2.0 * r_mid)
            acc += w * ((1.0 + u_mid) ** 3) / (1.0 - u_mid)
        t_shap = d[ii, jj] * acc
        C_bool[ii, jj] = dt[ii, jj] > t_shap

    C_bool[0, 1:] = True
    C_bool[:-1, -1] = True
    return coords, C_bool.astype(np.float32)


def sample_kasner_diamond(N, rng, tc=0.60, tau=1.0):
    """Exact Poisson sprinkling in an axisymmetric vacuum 4D Kasner causal diamond.

    Metric: ds^2 = -dt^2 + t^(-2/3) dx^2 + t^(4/3) (dy^2 + dz^2), p = (-1/3, 2/3, 2/3).
    K = 64 / (27 * t^4). At tc=0.60, K = 18.289895.
    """
    t_min = tc - 0.5 * tau
    t_max = tc + 0.5 * tau
    wx_max = 0.75 * (t_max ** (4.0 / 3.0) - t_min ** (4.0 / 3.0)) * 0.55
    wy_max = 3.0 * (t_max ** (1.0 / 3.0) - t_min ** (1.0 / 3.0)) * 0.55

    def _kasner_causal_pts(t1, t2, dx2_x, dyz2):
        dt = t2 - t1
        tm = 0.5 * (t1 + t2)
        f0 = np.sqrt(t1 ** (-2.0 / 3.0) * dx2_x + t1 ** (4.0 / 3.0) * dyz2)
        fm = np.sqrt(tm ** (-2.0 / 3.0) * dx2_x + tm ** (4.0 / 3.0) * dyz2)
        f1 = np.sqrt(t2 ** (-2.0 / 3.0) * dx2_x + t2 ** (4.0 / 3.0) * dyz2)
        dist = (f0 + 4.0 * fm + f1) / 6.0
        return dt > dist

    n_int = N - 2
    accepted = []
    n_acc = 0
    batch_size = max(8000, n_int * 6)
    while n_acc < n_int:
        t_c = rng.uniform(t_min, t_max, size=batch_size)
        u_vol = rng.random(batch_size) * t_max
        ok_t = u_vol <= t_c
        t_c = t_c[ok_t]
        x_c = rng.uniform(-wx_max, wx_max, size=len(t_c))
        y_c = rng.uniform(-wy_max, wy_max, size=len(t_c))
        z_c = rng.uniform(-wy_max, wy_max, size=len(t_c))
        dx2 = x_c * x_c
        dyz2 = y_c * y_c + z_c * z_c
        in_diam = _kasner_causal_pts(t_min, t_c, dx2, dyz2) & _kasner_causal_pts(t_c, t_max, dx2, dyz2)
        if np.any(in_diam):
            pts = np.column_stack([t_c[in_diam], x_c[in_diam], y_c[in_diam], z_c[in_diam]])
            accepted.append(pts)
            n_acc += pts.shape[0]

    int_pts = np.vstack(accepted)[:n_int]
    coords = np.empty((N, 4), dtype=np.float64)
    coords[0] = [t_min, 0.0, 0.0, 0.0]
    coords[1:-1] = int_pts
    coords[-1] = [t_max, 0.0, 0.0, 0.0]
    order = np.argsort(coords[:, 0])
    coords = coords[order]

    t_arr = coords[:, 0]
    x_arr = coords[:, 1]
    y_arr = coords[:, 2]
    z_arr = coords[:, 3]

    dt = t_arr[None, :] - t_arr[:, None]
    dx2 = (x_arr[None, :] - x_arr[:, None]) ** 2
    dyz2 = (y_arr[None, :] - y_arr[:, None]) ** 2 + (z_arr[None, :] - z_arr[:, None]) ** 2

    ax_min = t_max ** (-1.0 / 3.0)
    ax_max = t_min ** (-1.0 / 3.0)
    ay_min = t_min ** (2.0 / 3.0)
    ay_max = t_max ** (2.0 / 3.0)
    d_lower = np.sqrt(ax_min ** 2 * dx2 + ay_min ** 2 * dyz2)
    d_upper = np.sqrt(ax_max ** 2 * dx2 + ay_max ** 2 * dyz2)

    fut = dt > 0.0
    C_bool = fut & (dt > d_upper)
    amb_i, amb_j = np.where(fut & (dt >= d_lower) & (dt <= d_upper))

    chunk = 300_000
    for start in range(0, len(amb_i), chunk):
        end = min(start + chunk, len(amb_i))
        ii = amb_i[start:end]
        jj = amb_j[start:end]
        C_bool[ii, jj] = _kasner_causal_pts(t_arr[ii], t_arr[jj], dx2[ii, jj], dyz2[ii, jj])

    C_bool[0, 1:] = True
    C_bool[:-1, -1] = True
    return coords, C_bool.astype(np.float32)


def find_middle_antichain_uncapped(C, n_past, n_fut):
    """Build full (uncapped) order-theoretic maximal middle antichain A_mid strictly from C.

    Ranks ALL interior elements by normalized balance |n_p - n_f| / max(n_p + n_f, 1),
    then greedily adds every mutually incomparable element with NO max_candidates or max_size cap.
    """
    total = n_past + n_fut
    interior = np.where((n_past > 0) & (n_fut > 0))[0]
    balance = np.abs(n_past[interior] - n_fut[interior]) / np.maximum(total[interior], 1.0)
    order = np.argsort(balance, kind="mergesort")
    cands = interior[order]

    # Direct indexing on C without materializing full (N, N) sym matrix if not needed
    selected = []
    avail = np.ones(len(cands), dtype=bool)
    C_bool = C > 0.5
    # Precompute row/col slice in cands order for fast masking
    for idx in range(len(cands)):
        if avail[idx]:
            el = cands[idx]
            selected.append(el)
            # Mark all elements comparable to el unavailable
            avail &= ~(C_bool[el, cands] | C_bool[cands, el])
    return np.array(selected, dtype=np.int64)


def _doubly_center_eigs(J):
    """Doubly-center symmetric matrix J and return eigenvalues (descending)."""
    row_mean = np.mean(J, axis=1, keepdims=True)
    col_mean = np.mean(J, axis=0, keepdims=True)
    grand_mean = np.mean(J)
    B = J - row_mean - col_mean + grand_mean
    B = 0.5 * (B + B.T)
    eigs = np.linalg.eigvalsh(B)
    return eigs[::-1]


def compute_observables_uncapped(C):
    """Compute discrete Weyl spectral detectors (uncapped A_mid) and scalar controls from float32 C."""
    N = C.shape[0]
    C2 = C @ C
    n_rel = float(np.sum(C))
    n_links = float(np.sum((C > 0.5) & (C2 < 0.5)))
    r_global = 2.0 * n_rel / (N * (N - 1.0))
    d_mm_global = invert_myrheim_meyer(r_global)

    n_past = np.sum(C, axis=0)
    n_fut = np.sum(C, axis=1)

    amid = find_middle_antichain_uncapped(C, n_past, n_fut)
    m = len(amid)

    Cp = C[:, amid]
    Cf = C[amid, :]
    P_inter = (Cp.T @ Cp).astype(np.float64)
    F_inter = (Cf @ Cf.T).astype(np.float64)

    np_a = n_past[amid].astype(np.float64)
    nf_a = n_fut[amid].astype(np.float64)
    P_union = np.maximum(np_a[:, None] + np_a[None, :] - P_inter, 1.0)
    F_union = np.maximum(nf_a[:, None] + nf_a[None, :] - F_inter, 1.0)

    J_past = P_inter / P_union
    np.fill_diagonal(J_past, 1.0)
    J_fut = F_inter / F_union
    np.fill_diagonal(J_fut, 1.0)
    J_sym = 0.5 * (J_past + J_fut)

    ep = _doubly_center_eigs(J_past)
    ef = _doubly_center_eigs(J_fut)
    es = _doubly_center_eigs(J_sym)

    eps = 1e-12
    spec_past_l1_l3 = float(ep[0] / max(ep[2], eps))
    spec_fut_l1_l3 = float(ef[0] / max(ef[2], eps))
    spec_sym_l1_l3 = float(es[0] / max(es[2], eps))
    top3_p = ep[:3]
    spec_past_top3_cv = float(np.std(top3_p) / max(np.mean(top3_p), eps))
    spec_past_l1_mean23 = float(ep[0] / max(0.5 * (ep[1] + ep[2]), eps))
    spec_pf_diff_l1_l3 = spec_past_l1_l3 - spec_fut_l1_l3

    return {
        "n_links": n_links,
        "r_global": r_global,
        "d_mm_global": d_mm_global,
        "a_mid_size": float(m),
        "spec_past_l1_l3": spec_past_l1_l3,
        "spec_fut_l1_l3": spec_fut_l1_l3,
        "spec_sym_l1_l3": spec_sym_l1_l3,
        "spec_past_top3_cv": spec_past_top3_cv,
        "spec_past_l1_mean23": spec_past_l1_mean23,
        "spec_pf_diff_l1_l3": spec_pf_diff_l1_l3,
        "ep1": float(ep[0]),
        "ep2": float(ep[1]),
        "ep3": float(ep[2]),
    }


def verify_shapiro_accuracy(M_over_r0=0.40, r0=1.0, tau=2.2, n_pairs=300, seed=42):
    """Compare GL5 vs GL21 straight-line Shapiro time and 1-mode curved Fermat geodesic shortening."""
    rng = np.random.default_rng(seed)
    M = M_over_r0 * r0
    coords, _ = sample_schwarzschild_diamond(500, rng, M_over_r0, r0=r0, tau=tau)
    i_idx = rng.integers(1, 499, size=n_pairs)
    j_idx = rng.integers(1, 499, size=n_pairs)

    max_gl_err = 0.0
    max_curve_err = 0.0
    med_curve_err = []
    for ii, jj in zip(i_idx, j_idx):
        p1, p2 = coords[ii, 1:], coords[jj, 1:]
        diff = p2 - p1
        d = np.linalg.norm(diff)
        if d < 1e-6:
            continue
        t5 = 0.0
        for s, w in zip(GL5_S, GL5_W):
            pos = p1 + s * diff
            r = np.linalg.norm(pos)
            u = M / (2.0 * r)
            t5 += w * d * ((1.0 + u) ** 3) / (1.0 - u)
        t21 = 0.0
        for s, w in zip(GL21_S, GL21_W):
            pos = p1 + s * diff
            r = np.linalg.norm(pos)
            u = M / (2.0 * r)
            t21 += w * d * ((1.0 + u) ** 3) / (1.0 - u)
        max_gl_err = max(max_gl_err, abs(t5 - t21) / t21)

        # 1-mode parabolic perturbation perpendicular to segment
        mid = 0.5 * (p1 + p2)
        dir_u = diff / d
        grad_r = mid / np.linalg.norm(mid)
        perp = grad_r - np.dot(grad_r, dir_u) * dir_u
        pn = np.linalg.norm(perp)
        if pn > 1e-8:
            perp /= pn
            best_t = t21
            for a in np.linspace(-0.20 * d, 0.20 * d, 21):
                ts = 0.0
                for s, w in zip(GL21_S, GL21_W):
                    pos = p1 + s * diff + a * s * (1.0 - s) * perp
                    vel = diff + a * (1.0 - 2.0 * s) * perp
                    r = np.linalg.norm(pos)
                    u = M / (2.0 * r)
                    ts += w * np.linalg.norm(vel) * ((1.0 + u) ** 3) / (1.0 - u)
                if ts < best_t:
                    best_t = ts
            rel = abs(t21 - best_t) / t21
            max_curve_err = max(max_curve_err, rel)
            med_curve_err.append(rel)

    return max_gl_err, max_curve_err, float(np.median(med_curve_err)) if med_curve_err else 0.0


if __name__ == "__main__":
    import time
    print("=== Wave 17 Strong-Tidal Schwarzschild Shapiro & Fermat Check ===")
    for mr, tau in [(0.20, 2.0), (0.30, 1.8), (0.40, 1.3), (0.40, 1.6), (0.40, 1.9), (0.40, 2.2)]:
        M = mr * 1.0
        _, a0, _ = _schw_n_alpha_sqrtg(1.0, M)
        T = 0.5 * tau / a0
        r_min, r_max, y_max = schw_exact_radial_bounds(1.0, M, T)
        r_h = 0.5 * M
        r_areal = 1.0 * (1.0 + M / 2.0) ** 2
        K = 48.0 * M * M / (r_areal ** 6)
        gl_err, c_max, c_med = verify_shapiro_accuracy(mr, 1.0, tau, n_pairs=200)
        print(f"M/r0={mr:.2f} tau={tau:.2f} | sqrtK*tau^2={np.sqrt(K)*tau**2:.3f} | "
              f"r_min/r_h={r_min/r_h:.2f}x [{r_min:.3f},{r_max:.3f}] | "
              f"GL5vs21={gl_err:.2e} | Fermat max={c_max:.2e} med={c_med:.2e}")

    print("\n=== Uncapped A_mid Size & Runtime Benchmark ===")
    rng = np.random.default_rng(123)
    for label, fn in [
        ("Minkowski N=3000", lambda: sample_minkowski_diamond(3000, rng, tau=1.0)),
        ("Schw M/r0=0.40 tau=2.2 N=3000", lambda: sample_schwarzschild_diamond(3000, rng, 0.40, 1.0, 2.2)),
        ("Kasner N=1500", lambda: sample_kasner_diamond(1500, rng, 0.60, 1.0)),
        ("Kasner N=3000", lambda: sample_kasner_diamond(3000, rng, 0.60, 1.0)),
        ("Kasner N=5000", lambda: sample_kasner_diamond(5000, rng, 0.60, 1.0)),
    ]:
        t0 = time.perf_counter()
        _, C = fn()
        t1 = time.perf_counter()
        obs = compute_observables_uncapped(C)
        t2 = time.perf_counter()
        print(f"{label:30s}: gen={t1-t0:.2f}s obs={t2-t1:.2f}s | amid={obs['a_mid_size']:.0f} r={obs['r_global']:.5f} links={obs['n_links']:.0f} past_l1l3={obs['spec_past_l1_l3']:.3f} sym_l1l3={obs['spec_sym_l1_l3']:.3f}")
