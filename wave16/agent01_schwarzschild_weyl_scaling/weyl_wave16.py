"""Core simulation and discrete Weyl detector module for Wave 16 Agent 1.

Pure local NumPy/SciPy implementation with float32 BLAS C @ C acceleration.
All observables are computed strictly from the causal matrix C (no coordinates).
"""
import numpy as np
from scipy.special import gamma as sp_gamma
from scipy.optimize import brentq


# Precomputed 5-point Gauss-Legendre nodes/weights on [0, 1]
_GL5_X, _GL5_W = np.polynomial.legendre.leggauss(5)
GL5_S = 0.5 * (_GL5_X + 1.0)
GL5_W = 0.5 * _GL5_W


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


def shapiro_time_single_to_many(p_ref, X, M, n_pts=GL5_S, w_pts=GL5_W):
    """Compute Shapiro light-travel time from a single 3D point p_ref to array X (K, 3)."""
    diff = X - p_ref[None, :]
    d = np.linalg.norm(diff, axis=1)
    # Vectorized 5-point Gauss-Legendre along each segment
    # pts shape: (len(n_pts), K, 3) -> evaluate r
    acc = np.zeros(X.shape[0], dtype=np.float64)
    for s, w in zip(n_pts, w_pts):
        pos = p_ref[None, :] + s * diff
        r = np.sqrt(pos[:, 0]**2 + pos[:, 1]**2 + pos[:, 2]**2)
        u = M / (2.0 * r)
        n_val = ((1.0 + u) ** 3) / (1.0 - u)
        acc += w * n_val
    return d * acc


def sample_minkowski_diamond(N, rng, tau=1.0):
    """Exact uniform 4-volume sprinkling in a 4D Minkowski causal diamond (tau=1.0).

    Includes endpoints p_- = (-tau/2,0,0,0) and p_+ = (+tau/2,0,0,0) as indices 0 and N-1.
    Returns coordinates sorted by t, shape (N, 4), and uint8/float32 causal matrix C (C[i,j]=1 iff i<j).
    """
    n_int = N - 2
    half = 0.5 * tau
    # Exact sampling: s = half - |t| has density proportional to s^3
    u = rng.random(n_int)
    s = half * (u ** 0.25)
    signs = np.where(rng.random(n_int) < 0.5, -1.0, 1.0)
    t = signs * (half - s)
    # Uniform direction on S^2, radius rho = s * v^(1/3)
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

    # Causal matrix via float32/float64 vectorized comparison
    tc = coords[:, 0]
    xc = coords[:, 1:]
    dt = tc[None, :] - tc[:, None]  # dt[i,j] = t_j - t_i
    # Squared spatial distance using float64 norm identity
    x2 = np.sum(xc * xc, axis=1)
    dx2 = x2[:, None] + x2[None, :] - 2.0 * (xc @ xc.T)
    C = ((dt > 0.0) & (dt * dt > dx2)).astype(np.float32)
    return coords, C


def sample_schwarzschild_diamond(N, rng, M_over_r0, r0=1.0, tau=1.0):
    """Exact Poisson sprinkling in a static vacuum 4D Schwarzschild tidal diamond in isotropic coords.

    Diamond centered at (t=0, X=r0, Y=0, Z=0), proper time tau=1.0 at center.
    Uses exact invariant 4-volume density sqrt(-g) and 5-pt Gauss-Legendre Shapiro light-travel time.
    """
    M = M_over_r0 * r0
    n0, alpha0, _ = _schw_n_alpha_sqrtg(r0, M)
    T = 0.5 * tau / alpha0  # coordinate half-height so proper time at center is tau
    # Conservative bounding box for isotropic spatial coordinates
    dX_est = T / n0
    # Slightly enlarge box because light is faster at larger r
    r_outer_est = r0 + dX_est * 1.15
    n_outer, _, _ = _schw_n_alpha_sqrtg(r_outer_est, M)
    box_r = (T / n_outer) * 1.12
    r_min_bound = max(0.55 * M, r0 - box_r)
    _, _, sqrtg_max = _schw_n_alpha_sqrtg(r_min_bound, M)
    # Note: sqrt(-g) = (1 - u)(1 + u)^5 increases as u increases (smaller r) for u < 2/3
    sqrtg_max *= 1.02

    p_minus = np.array([r0, 0.0, 0.0], dtype=np.float64)
    p_plus = np.array([r0, 0.0, 0.0], dtype=np.float64)

    n_int = N - 2
    accepted = []
    n_acc = 0
    batch_size = max(4000, n_int * 4)
    while n_acc < n_int:
        t_cand = rng.uniform(-T, T, size=batch_size)
        x_cand = rng.uniform(r0 - box_r, r0 + box_r, size=batch_size)
        y_cand = rng.uniform(-box_r, box_r, size=batch_size)
        z_cand = rng.uniform(-box_r, box_r, size=batch_size)
        r_cand = np.sqrt(x_cand**2 + y_cand**2 + z_cand**2)
        valid_r = r_cand > 0.55 * M
        # Quick prefilter using lower bound on Shapiro time? Even faster: check Euclidean distance < (T-|t|)/n_min_box
        n_min_box, _, _ = _schw_n_alpha_sqrtg(r0 + 2.0 * box_r, M)
        d_euclid = np.sqrt((x_cand - r0)**2 + y_cand**2 + z_cand**2)
        pref = valid_r & (d_euclid * n_min_box < (T - np.abs(t_cand)))
        if not np.any(pref):
            continue
        idx = np.where(pref)[0]
        X_sub = np.column_stack([x_cand[idx], y_cand[idx], z_cand[idx]])
        t_sub = t_cand[idx]
        r_sub = r_cand[idx]

        # Exact Shapiro travel time from/to center (r0, 0, 0)
        dt_shap = shapiro_time_single_to_many(p_minus, X_sub, M)
        in_diam = (t_sub + T > dt_shap) & (T - t_sub > dt_shap)
        if not np.any(in_diam):
            continue
        X_sub = X_sub[in_diam]
        t_sub = t_sub[in_diam]
        r_sub = r_sub[in_diam]

        # Invariant 4-volume density rejection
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

    # Exact Shapiro light-travel-time causal matrix (vectorized + ambiguous-band Gauss-Legendre)
    tc = coords[:, 0]
    xc = coords[:, 1:]
    r_all = np.sqrt(np.sum(xc * xc, axis=1))
    n_all, _, _ = _schw_n_alpha_sqrtg(r_all, M)
    n_min = float(np.min(n_all))
    n_max = float(np.max(n_all))

    dt = tc[None, :] - tc[:, None]  # (N, N)
    x2 = np.sum(xc * xc, axis=1)
    dx2 = np.maximum(0.0, x2[:, None] + x2[None, :] - 2.0 * (xc @ xc.T))
    d = np.sqrt(dx2)

    # Fast exact classification outside [n_min * d, n_max * d]
    future_mask = dt > 0.0
    C_bool = future_mask & (dt > n_max * d)
    ambig_i, ambig_j = np.where(future_mask & (dt >= n_min * d) & (dt <= n_max * d))

    # Process ambiguous band in chunks using 5-point Gauss-Legendre Shapiro integral
    chunk = 200_000
    xi = xc
    for start in range(0, len(ambig_i), chunk):
        end = min(start + chunk, len(ambig_i))
        ii = ambig_i[start:end]
        jj = ambig_j[start:end]
        p1 = xi[ii]
        diff = xi[jj] - p1
        acc = np.zeros(end - start, dtype=np.float64)
        for s, w in zip(GL5_S, GL5_W):
            pos = p1 + s * diff
            r_mid = np.sqrt(pos[:, 0]**2 + pos[:, 1]**2 + pos[:, 2]**2)
            u_mid = M / (2.0 * r_mid)
            acc += w * ((1.0 + u_mid) ** 3) / (1.0 - u_mid)
        t_shap = d[ii, jj] * acc
        C_bool[ii, jj] = dt[ii, jj] > t_shap

    # Guarantee endpoints connect properly
    C_bool[0, 1:] = True
    C_bool[:-1, -1] = True
    return coords, C_bool.astype(np.float32)


def sample_kasner_diamond(N, rng, tc=0.60, tau=1.0):
    """Exact Poisson sprinkling in an axisymmetric vacuum 4D Kasner causal diamond.

    Metric: ds^2 = -dt^2 + t^(-2/3) dx^2 + t^(4/3) (dy^2 + dz^2), p = (-1/3, 2/3, 2/3).
    K = 64 / (27 * t^4). At tc=0.60, K = 18.289895.
    Volume element: sqrt(-g) = t.
    Proper time between p_-=(tc-tau/2, 0) and p_+=(tc+tau/2, 0) is tau.
    """
    t_min = tc - 0.5 * tau
    t_max = tc + 0.5 * tau
    # Exact null cone boundary from p_- and p_+ uses conformal time along each axis:
    # dx/dt = t^(1/3), dy/dt = t^(-2/3), dz/dt = t^(-2/3)
    # So coordinate half-widths at t_c are bounded by:
    wx_max = 0.75 * (t_max**(4.0/3.0) - t_min**(4.0/3.0)) * 0.55
    wy_max = 3.0 * (t_max**(1.0/3.0) - t_min**(1.0/3.0)) * 0.55

    # Helper for causal condition between two times (t1 < t2) using 3-pt Simpson metric integral:
    # For a straight coordinate segment (dx, dy, dz) from t1 to t2,
    # causal iff (t2 - t1) > int_{t1}^{t2} sqrt(t^(-2/3) (dx/dt)^2 + t^(4/3) (dy^2+dz^2)/dt^2) dt
    # Equivalently: 1 > int_0^1 sqrt(t(s)^(-2/3) vx^2 + t(s)^(4/3) (vy^2+vz^2)) ds
    # where vx=dx/dt, vy=dy/dt, vz=dz/dt and t(s) = t1 + s*(t2-t1).
    def _kasner_causal_pts(t1, t2, dx2_x, dyz2):
        dt = t2 - t1
        # Simpson nodes s = 0, 0.5, 1
        tm = 0.5 * (t1 + t2)
        f0 = np.sqrt(t1**(-2.0/3.0) * dx2_x + t1**(4.0/3.0) * dyz2)
        fm = np.sqrt(tm**(-2.0/3.0) * dx2_x + tm**(4.0/3.0) * dyz2)
        f1 = np.sqrt(t2**(-2.0/3.0) * dx2_x + t2**(4.0/3.0) * dyz2)
        dist = (f0 + 4.0 * fm + f1) / 6.0
        return dt > dist

    n_int = N - 2
    accepted = []
    n_acc = 0
    batch_size = max(8000, n_int * 6)
    while n_acc < n_int:
        t_c = rng.uniform(t_min, t_max, size=batch_size)
        # Accept t density proportional to sqrt(-g) = t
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

    # Exact causal matrix via 3-pt Simpson on ambiguous band
    t_arr = coords[:, 0]
    x_arr = coords[:, 1]
    y_arr = coords[:, 2]
    z_arr = coords[:, 3]

    dt = t_arr[None, :] - t_arr[:, None]
    dx2 = (x_arr[None, :] - x_arr[:, None]) ** 2
    dyz2 = (y_arr[None, :] - y_arr[:, None]) ** 2 + (z_arr[None, :] - z_arr[:, None]) ** 2

    # Scale bounds for fast classification
    ax_min = t_max**(-1.0/3.0)
    ax_max = t_min**(-1.0/3.0)
    ay_min = t_min**(2.0/3.0)
    ay_max = t_max**(2.0/3.0)
    d_lower = np.sqrt(ax_min**2 * dx2 + ay_min**2 * dyz2)
    d_upper = np.sqrt(ax_max**2 * dx2 + ay_max**2 * dyz2)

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


def find_middle_antichain(C, n_past, n_fut, max_candidates=600, max_size=250):
    """Select an order-theoretic middle antichain A_mid strictly from C.

    Ranks elements by normalized balance |n_p - n_f| / max(n_p + n_f, 1) and prefers
    interior elements with large n_p + n_f, then greedily constructs a maximal antichain.
    """
    N = C.shape[0]
    total = n_past + n_fut
    # Exclude endpoints (which have n_past=0 or n_fut=0)
    interior = np.where((n_past > 0) & (n_fut > 0))[0]
    balance = np.abs(n_past[interior] - n_fut[interior]) / np.maximum(total[interior], 1.0)
    # Primary: balance close to 0; slight tie-break toward larger total
    # Use a narrow middle band (smallest balance)
    order = np.argsort(balance)
    cands = interior[order[:min(max_candidates, len(interior))]]

    # Greedy antichain selection on candidate subset
    selected = []
    C_sub = C[np.ix_(cands, cands)]
    comp = (C_sub > 0.5) | (C_sub.T > 0.5)
    avail = np.ones(len(cands), dtype=bool)
    for idx in range(len(cands)):
        if avail[idx]:
            selected.append(cands[idx])
            avail[comp[idx]] = False
            if len(selected) >= max_size:
                break
    return np.array(selected, dtype=np.int64)


def _doubly_center_eigs(J):
    """Doubly-center symmetric matrix J and return top-3 eigenvalues (descending)."""
    row_mean = np.mean(J, axis=1, keepdims=True)
    col_mean = np.mean(J, axis=0, keepdims=True)
    grand_mean = np.mean(J)
    B = J - row_mean - col_mean + grand_mean
    B = 0.5 * (B + B.T)
    eigs = np.linalg.eigvalsh(B)
    return eigs[::-1]


def compute_observables(C):
    """Compute discrete Weyl spectral detectors and scalar controls strictly from float32 C."""
    N = C.shape[0]
    # Scalar controls using float32 BLAS C @ C
    C2 = C @ C
    n_rel = float(np.sum(C))
    n_links = float(np.sum((C > 0.5) & (C2 < 0.5)))
    r_global = 2.0 * n_rel / (N * (N - 1.0))
    d_mm_global = invert_myrheim_meyer(r_global)

    # Past/future sizes strictly from C
    n_past = np.sum(C, axis=0)   # column j = I^-(j)
    n_fut = np.sum(C, axis=1)    # row i = I^+(i)

    # Order-theoretic middle antichain A_mid
    amid = find_middle_antichain(C, n_past, n_fut)
    m = len(amid)

    # Past & future Jaccard overlap matrices on A_mid (float32 BLAS!)
    Cp = C[:, amid]   # (N, m): columns are past indicator vectors
    Cf = C[amid, :]   # (m, N): rows are future indicator vectors
    P_inter = (Cp.T @ Cp).astype(np.float64)   # (m, m)
    F_inter = (Cf @ Cf.T).astype(np.float64)   # (m, m)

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


def verify_shapiro_accuracy(M_over_r0=0.20, r0=1.0, n_pairs=200, seed=42):
    """Compare 5-pt Gauss-Legendre straight-line Shapiro time vs 21-pt & curved Fermat estimate."""
    rng = np.random.default_rng(seed)
    M = M_over_r0 * r0
    coords, _ = sample_schwarzschild_diamond(400, rng, M_over_r0, r0=r0, tau=1.0)
    # Pick random interior pairs
    i_idx = rng.integers(1, 399, size=n_pairs)
    j_idx = rng.integers(1, 399, size=n_pairs)
    s21_x, s21_w = np.polynomial.legendre.leggauss(21)
    s21_s, s21_w = 0.5 * (s21_x + 1.0), 0.5 * s21_w

    max_gl_err = 0.0
    max_curve_err = 0.0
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
        for s, w in zip(s21_s, s21_w):
            pos = p1 + s * diff
            r = np.linalg.norm(pos)
            u = M / (2.0 * r)
            t21 += w * d * ((1.0 + u) ** 3) / (1.0 - u)
        max_gl_err = max(max_gl_err, abs(t5 - t21) / t21)

        # Estimate Fermat geodesic shortening via 1-mode parabolic perturbation perpendicular to segment
        mid = 0.5 * (p1 + p2)
        dir_u = diff / d
        grad_r = mid / np.linalg.norm(mid)
        perp = grad_r - np.dot(grad_r, dir_u) * dir_u
        pn = np.linalg.norm(perp)
        if pn > 1e-8:
            perp /= pn
            # Search small amplitude a * s*(1-s) along +perp (toward larger r, smaller n)
            best_t = t21
            for a in np.linspace(-0.08 * d, 0.08 * d, 17):
                # Derivative dp/ds = diff + a*(1-2s)*perp
                ts = 0.0
                for s, w in zip(s21_s, s21_w):
                    pos = p1 + s * diff + a * s * (1.0 - s) * perp
                    vel = diff + a * (1.0 - 2.0 * s) * perp
                    r = np.linalg.norm(pos)
                    u = M / (2.0 * r)
                    ts += w * np.linalg.norm(vel) * ((1.0 + u) ** 3) / (1.0 - u)
                if ts < best_t:
                    best_t = ts
            max_curve_err = max(max_curve_err, abs(t21 - best_t) / t21)

    return max_gl_err, max_curve_err


if __name__ == "__main__":
    import time
    gl_err, curve_err = verify_shapiro_accuracy(0.20, 1.0, 150)
    print(f"Shapiro accuracy check (M/r0=0.20, r0=1.0): max GL5 vs GL21 rel err = {gl_err:.2e}, max straight vs curved Fermat rel err = {curve_err:.2e}")

    rng = np.random.default_rng(123)
    for label, fn in [
        ("Minkowski N=3000", lambda: sample_minkowski_diamond(3000, rng)),
        ("Schw M/r0=0.20 N=3000", lambda: sample_schwarzschild_diamond(3000, rng, 0.20)),
        ("Kasner N=3000", lambda: sample_kasner_diamond(3000, rng, 0.60)),
        ("Kasner N=5000", lambda: sample_kasner_diamond(5000, rng, 0.60)),
    ]:
        t0 = time.perf_counter()
        _, C = fn()
        t1 = time.perf_counter()
        obs = compute_observables(C)
        t2 = time.perf_counter()
        print(f"{label:22s}: gen={t1-t0:.2f}s obs={t2-t1:.2f}s | amid={obs['a_mid_size']:.0f} r={obs['r_global']:.5f} d_mm={obs['d_mm_global']:.3f} links={obs['n_links']:.0f} past_l1l3={obs['spec_past_l1_l3']:.3f} sym_l1l3={obs['spec_sym_l1_l3']:.3f}")
