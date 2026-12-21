#!/usr/bin/env python3
"""
Wave 11 Agent 4:
1. Full-Covariance Bridge 2 (<R^2>_sub):
   Compares diagonal-only variance subtraction (Wave 10 Agent 5 baseline),
   full-covariance subtraction across spatial blocks, spatial-block split-half
   R_hat^(A) * R_hat^(B), Poisson-thinning split-half R_hat^(A) * R_hat^(B),
   and cross-realization U-statistic across M realizations.
2. Anisotropic Kasner Myrheim-Meyer delta d_MM(tau):
   Tests Ricci purity (O(tau^2) vanishing) and O(tau^4 K) Weyl detectability
   on 4D vacuum Kasner (p1=-1/3, p2=p3=2/3, K = 64/(27 t^4)) vs volume-matched
   Minkowski, plus dS_4 (R=12, H=1) positive control.
"""

import time
import numpy as np
from scipy import integrate, optimize, special, stats

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_EXP = 3500
M_REAL = 8
SEED_BASE = 20261221

# dS_4 parameter: H = 1.0 => R = 12 H^2 = 12.0
H_DS = 1.0
R_DS_EXACT = 12.0 * H_DS**2

# Kasner exponents: vacuum p1=-1/3, p2=p3=2/3
P1, P2, P3 = -1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0

# ---------------------------------------------------------------------------
# Myrheim-Meyer ordering fraction f(d) in d dimensions
# ---------------------------------------------------------------------------
def mm_fraction(d: float) -> float:
    return (
        special.gamma(d + 1.0)
        * special.gamma(d / 2.0)
        / (2.0 * special.gamma(1.5 * d))
    )

def invert_mm(f_emp: float) -> float:
    if np.isnan(f_emp) or f_emp <= 0.0:
        return np.nan
    f_min = mm_fraction(12.0)
    f_max = mm_fraction(1.5)
    if f_emp <= f_min:
        return 12.0
    if f_emp >= f_max:
        return 1.5
    return optimize.brentq(lambda d: mm_fraction(d) - f_emp, 1.5, 12.0)

# ---------------------------------------------------------------------------
# Exact Geometry Samplers & Causal Matrices
# ---------------------------------------------------------------------------
def sample_minkowski_diamond(rng: np.random.Generator, n_exp: int, T: float = 1.0):
    """Uniform Poisson sprinkling into 4D Minkowski causal diamond of height T."""
    n = rng.poisson(n_exp)
    V = np.pi / 24.0 * T**4
    rho = n_exp / V
    half = T / 2.0
    pts = np.empty((n, 4), dtype=np.float64)
    count = 0
    while count < n:
        batch = max(4000, int((n - count) * 4.5))
        t = rng.uniform(0.0, T, size=batch)
        rmax = np.minimum(t, T - t)
        # Uniform in 3-ball of radius rmax via cube rejection
        x = rng.uniform(-half, half, size=batch)
        y = rng.uniform(-half, half, size=batch)
        z = rng.uniform(-half, half, size=batch)
        r2 = x * x + y * y + z * z
        keep = r2 <= rmax * rmax
        k = int(keep.sum())
        if k > 0:
            take = min(k, n - count)
            pts[count : count + take, 0] = t[keep][:take]
            pts[count : count + take, 1] = x[keep][:take]
            pts[count : count + take, 2] = y[keep][:take]
            pts[count : count + take, 3] = z[keep][:take]
            count += take
    order = np.argsort(pts[:, 0])
    pts = pts[order]
    return pts, rho, V


def causal_matrix_minkowski(pts: np.ndarray) -> np.ndarray:
    """Exact causal matrix C[i,j]=1 iff i < j in Minkowski (float32)."""
    t = pts[:, 0].astype(np.float64)
    x = pts[:, 1].astype(np.float64)
    y = pts[:, 2].astype(np.float64)
    z = pts[:, 3].astype(np.float64)
    dt = t[None, :] - t[:, None]
    dr2 = (
        (x[None, :] - x[:, None]) ** 2
        + (y[None, :] - y[:, None]) ** 2
        + (z[None, :] - z[:, None]) ** 2
    )
    C = (dt > 0.0) & (dt * dt >= dr2)
    return C.astype(np.float32)


def proper_time_minkowski(pts: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray) -> np.ndarray:
    dt = pts[idx_j, 0] - pts[idx_i, 0]
    dr2 = np.sum((pts[idx_j, 1:] - pts[idx_i, 1:]) ** 2, axis=1)
    return np.sqrt(np.maximum(0.0, dt * dt - dr2))


def ds4_diamond_volume(H: float, T: float) -> float:
    eta_p = -1.0 / H
    eta_q = -np.exp(-H * T) / H
    def integrand(eta):
        r = min(eta - eta_p, eta_q - eta)
        return (4.0 * np.pi / 3.0) * (r**3) / (H**4 * eta**4)
    val, _ = integrate.quad(integrand, eta_p, eta_q, points=[0.5 * (eta_p + eta_q)])
    return val


def sample_ds4_diamond(rng: np.random.Generator, n_exp: int, H: float = H_DS, T: float = 1.0):
    """Exact Poisson sprinkling into 4D de Sitter causal diamond (flat slicing)."""
    n = rng.poisson(n_exp)
    V = ds4_diamond_volume(H, T)
    rho = n_exp / V
    eta_p = -1.0 / H
    eta_q = -np.exp(-H * T) / H
    eta_mid = 0.5 * (eta_p + eta_q)
    r_max_global = 0.5 * (eta_q - eta_p)
    # Envelope bound for rejection sampling in (eta, x, y, z)
    w_max = 1.0 / (H**4 * eta_q**4)
    pts = np.empty((n, 4), dtype=np.float64)
    count = 0
    while count < n:
        batch = max(8000, int((n - count) * 12))
        eta = rng.uniform(eta_p, eta_q, size=batch)
        rmax = np.minimum(eta - eta_p, eta_q - eta)
        x = rng.uniform(-r_max_global, r_max_global, size=batch)
        y = rng.uniform(-r_max_global, r_max_global, size=batch)
        z = rng.uniform(-r_max_global, r_max_global, size=batch)
        r2 = x * x + y * y + z * z
        w = 1.0 / (H**4 * eta**4)
        u = rng.uniform(0.0, w_max, size=batch)
        keep = (r2 <= rmax * rmax) & (u <= w)
        k = int(keep.sum())
        if k > 0:
            take = min(k, n - count)
            pts[count : count + take, 0] = eta[keep][:take]
            pts[count : count + take, 1] = x[keep][:take]
            pts[count : count + take, 2] = y[keep][:take]
            pts[count : count + take, 3] = z[keep][:take]
            count += take
    order = np.argsort(pts[:, 0])
    pts = pts[order]
    return pts, rho, V


def proper_time_ds4(pts: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray, H: float = H_DS) -> np.ndarray:
    eta_i = pts[idx_i, 0]
    eta_j = pts[idx_j, 0]
    dr2 = np.sum((pts[idx_j, 1:] - pts[idx_i, 1:]) ** 2, axis=1)
    ch = (eta_i * eta_i + eta_j * eta_j - dr2) / (2.0 * eta_i * eta_j)
    ch = np.maximum(1.0, ch)
    return np.arccosh(ch) / H


# Exact Kasner causal condition helpers
def _kasner_null_dx_dr(t1: float, t2: float, q: np.ndarray, nodes: np.ndarray, weights: np.ndarray):
    """
    For a null geodesic in Kasner (-dt^2 + t^{-2/3} dx^2 + t^{4/3} dr^2 = 0)
    parameterized by q = p_perp / p_x >= 0:
      dx(q) = int_{t1}^{t2} t^{2/3} / sqrt(t^{2/3} + q^2 t^{-4/3}) dt
      dr(q) = int_{t1}^{t2} q t^{-4/3} / sqrt(t^{2/3} + q^2 t^{-4/3}) dt
    """
    t = 0.5 * (t2 - t1) * nodes + 0.5 * (t2 + t1)  # (G,)
    t23 = t ** (2.0 / 3.0)
    tm43 = t ** (-4.0 / 3.0)
    # shape (M, G)
    denom = np.sqrt(t23[None, :] + (q[:, None] ** 2) * tm43[None, :])
    dx = 0.5 * (t2 - t1) * np.sum(weights[None, :] * t23[None, :] / denom, axis=1)
    dr = 0.5 * (t2 - t1) * np.sum(weights[None, :] * q[:, None] * tm43[None, :] / denom, axis=1)
    return dx, dr


def kasner_diamond_volume(t0: float = 0.5, t1: float = 1.5, L_max: float = 0.55) -> float:
    """
    4-volume of the coordinate slab-diamond in Kasner:
    sqrt(-g) = t, spatial region: |x| <= r_x(t), r_perp <= r_p(t)
    To be strictly comparable and boundary-free, we use a causal-like box
    with exact 4-volume: int_{t0}^{t1} t * (pi * 4/3 * r_max(t)^3) dt
    where r_max(t) = min(t - t0, t1 - t) in *proper-metric-scaled* coordinates:
      t^{-1/3} |x| <= r_max(t),  t^{2/3} r_perp <= r_max(t).
    In the orthonormal frame (X = t^{-1/3} x, Y = t^{2/3} y, Z = t^{2/3} z),
    the spatial Jacobian is t^{1/3} * t^{-4/3} = t^{-1}, which cancels sqrt(-g) = t!
    So the exact 4-volume of the ball X^2 + Y^2 + Z^2 <= min(t-t0, t1-t)^2
    is EXACTLY pi/24 * (t1 - t0)^4 — volume-matched to Minkowski!
    """
    T = t1 - t0
    return np.pi / 24.0 * T**4


def sample_kasner_diamond(rng: np.random.Generator, n_exp: int, t0: float = 0.5, t1: float = 1.5):
    """
    Exact Poisson sprinkling into 4D vacuum Kasner (p1=-1/3, p2=p3=2/3)
    in orthonormal spatial frame (X = t^{-1/3} x, Y = t^{2/3} y, Z = t^{2/3} z)
    with X^2 + Y^2 + Z^2 <= min(t - t0, t1 - t)^2.
    Since dV = t dt dx dy dz = dt dX dY dZ EXACTLY, the volume is EXACTLY
    pi/24 * (t1 - t0)^4 (identical to Minkowski!).
    Returns coordinates (t, x, y, z) sorted by t.
    """
    T = t1 - t0
    V = np.pi / 24.0 * T**4
    rho = n_exp / V
    n = rng.poisson(n_exp)
    half = T / 2.0
    pts = np.empty((n, 4), dtype=np.float64)
    count = 0
    while count < n:
        batch = max(4000, int((n - count) * 4.5))
        t = rng.uniform(t0, t1, size=batch)
        rmax = np.minimum(t - t0, t1 - t)
        X = rng.uniform(-half, half, size=batch)
        Y = rng.uniform(-half, half, size=batch)
        Z = rng.uniform(-half, half, size=batch)
        r2 = X * X + Y * Y + Z * Z
        keep = r2 <= rmax * rmax
        k = int(keep.sum())
        if k > 0:
            take = min(k, n - count)
            tk = t[keep][:take]
            pts[count : count + take, 0] = tk
            pts[count : count + take, 1] = X[keep][:take] * (tk ** (1.0 / 3.0))
            pts[count : count + take, 2] = Y[keep][:take] * (tk ** (-2.0 / 3.0))
            pts[count : count + take, 3] = Z[keep][:take] * (tk ** (-2.0 / 3.0))
            count += take
    order = np.argsort(pts[:, 0])
    pts = pts[order]
    return pts, rho, V


def causal_matrix_kasner(pts: np.ndarray) -> np.ndarray:
    """
    High-accuracy vectorized causal matrix for 4D vacuum Kasner:
    ds^2 = -dt^2 + t^{-2/3} dx^2 + t^{4/3} (dy^2 + dz^2).
    Uses the exact 2-point Gauss-Legendre midpoint metric to classify strictly
    interior/exterior pairs, then resolves the thin lightcone shell via
    exact conserved-momentum null geodesic length (5-point Gauss-Legendre).
    """
    n = pts.shape[0]
    t = pts[:, 0].astype(np.float64)
    x = pts[:, 1].astype(np.float64)
    y = pts[:, 2].astype(np.float64)
    z = pts[:, 3].astype(np.float64)

    # Precompute cumulative integrals for fast exact straight-line upper bound
    # and metric-minimum lower bound on [t_i, t_j]
    # For t1 < t2:
    #   min_{t in [t1,t2]} t^{-2/3} = t2^{-2/3},  max = t1^{-2/3}
    #   min_{t in [t1,t2]} t^{4/3}  = t1^{4/3},   max = t2^{4/3}
    C = np.zeros((n, n), dtype=np.bool_)

    # Process in row blocks to keep memory low
    block = 350
    # 5-point Gauss-Legendre nodes/weights on [-1, 1]
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(5)
    gl_u = 0.5 * (gl_nodes + 1.0)  # in (0, 1)
    gl_w = 0.5 * gl_weights        # sums to 1

    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        ti = t[i0:i1, None]          # (B, 1)
        tj = t[None, :]              # (1, N)
        dt = tj - ti
        valid = dt > 0.0
        dx2 = (x[None, :] - x[i0:i1, None]) ** 2
        dr2 = (y[None, :] - y[i0:i1, None]) ** 2 + (z[None, :] - z[i0:i1, None]) ** 2

        # Exact necessary condition (using minimum possible metric coefficients on [ti, tj])
        ds2_min = dx2 * (tj ** (-2.0 / 3.0)) + dr2 * (ti ** (4.0 / 3.0))
        # Exact sufficient condition (using maximum possible metric coefficients on [ti, tj])
        ds2_max = dx2 * (ti ** (-2.0 / 3.0)) + dr2 * (tj ** (4.0 / 3.0))
        dt2 = dt * dt

        definitely_in = valid & (ds2_max <= dt2)
        definitely_out = (~valid) | (ds2_min > dt2)
        ambig = valid & (~definitely_in) & (~definitely_out)

        C[i0:i1, :] = definitely_in

        ai, aj = np.where(ambig)
        if ai.size > 0:
            t1 = t[i0 + ai]
            t2 = t[aj]
            d_t = t2 - t1
            d_x2 = (x[aj] - x[i0 + ai]) ** 2
            d_r2 = (y[aj] - y[i0 + ai]) ** 2 + (z[aj] - z[i0 + ai]) ** 2
            # Evaluate exact proper-time-integrated straight-line action first
            # using 5-point Gauss-Legendre:
            # L_straight = int sqrt(t^{-2/3} (dx/dt)^2 + t^{4/3} (dr/dt)^2) dt
            ts = t1[:, None] + d_t[:, None] * gl_u[None, :]  # (K, 5)
            inv_dt2 = 1.0 / (d_t * d_t)
            integrand = np.sqrt(
                (ts ** (-2.0 / 3.0)) * (d_x2 * inv_dt2)[:, None]
                + (ts ** (4.0 / 3.0)) * (d_r2 * inv_dt2)[:, None]
            )
            l_straight = d_t * np.sum(integrand * gl_w[None, :], axis=1)
            in_straight = l_straight <= d_t

            # For remaining ambiguous pairs where l_straight > d_t, check whether
            # an optimal geodesic (bending in t) is shorter than d_t using the
            # exact conserved-momentum integral (1-step midpoint bound:
            # exact geodesic minimizes int sqrt(g_xx dx^2 + g_perp dr^2)
            # For Kasner, the exact optimal curve solves dx = p_x int dt / sqrt(t^{-2/3}(...))
            # Check exact causal bound: int dt * sqrt(a_x^{-1} p_x^2 + a_p^{-1} p_p^2) via
            # dual Cauchy-Schwarz optimization over 1D angle alpha:
            #   is_causal <=> sup_{alpha in [0,pi/2]} [ dx cos a + dr sin a - int_t1^t2 sqrt(t^{-2/3} cos^2 a + t^{4/3} sin^2 a) dt ] <= 0
            # Wait: check sign! Since (dx,dr) is inside the reachable set iff
            # for every dual vector (cos a, sin a), support function >= projection:
            #   dx*cos a + dr*sin a <= int_t1^t2 sqrt(t^{2/3} cos^2 a + t^{-4/3} sin^2 a) dt
            still = np.where(~in_straight)[0]
            if still.size > 0:
                s_dx = np.sqrt(d_x2[still])
                s_dr = np.sqrt(d_r2[still])
                s_t = ts[still]  # (S, 5)
                s_dt = d_t[still]
                t23 = s_t ** (2.0 / 3.0)
                tm43 = s_t ** (-4.0 / 3.0)
                # Vectorized check over 17 angles covering [0, pi/2]
                # A convex reachable set is contained in half-space intersection of its support functions.
                alphas = np.linspace(0.0, 0.5 * np.pi, 17)
                ca = np.cos(alphas)
                sa = np.sin(alphas)
                # For each (pair, angle), check s_dx*ca + s_dr*sa <= s_dt * sum_g w_g sqrt(t23*ca^2 + tm43*sa^2)
                ok = np.ones(still.size, dtype=np.bool_)
                for a_idx in range(17):
                    c_a = ca[a_idx]
                    s_a = sa[a_idx]
                    lhs = s_dx * c_a + s_dr * s_a
                    rhs = s_dt * np.sum(
                        gl_w[None, :] * np.sqrt(t23 * (c_a * c_a) + tm43 * (s_a * s_a)),
                        axis=1,
                    )
                    ok &= (lhs <= rhs)
                in_straight[still] = ok

            C[i0 + ai, aj] = in_straight

    return C.astype(np.float32)


def proper_time_kasner(pts: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray) -> np.ndarray:
    """
    Estimate exact proper time tau along the straight coordinate path in Kasner
    via 5-point Gauss-Legendre quadrature (accurate to O(dt^5) for small/moderate dt).
    """
    t1 = pts[idx_i, 0]
    t2 = pts[idx_j, 0]
    dt = t2 - t1
    dx2 = (pts[idx_j, 1] - pts[idx_i, 1]) ** 2
    dr2 = (pts[idx_j, 2] - pts[idx_i, 2]) ** 2 + (pts[idx_j, 3] - pts[idx_i, 3]) ** 2
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(5)
    gl_u = 0.5 * (gl_nodes + 1.0)
    gl_w = 0.5 * gl_weights
    ts = t1[:, None] + dt[:, None] * gl_u[None, :]
    inv_dt2 = 1.0 / (dt * dt)
    integrand = np.sqrt(
        np.maximum(
            0.0,
            1.0
            - (ts ** (-2.0 / 3.0)) * (dx2 * inv_dt2)[:, None]
            - (ts ** (4.0 / 3.0)) * (dr2 * inv_dt2)[:, None],
        )
    )
    return dt * np.sum(integrand * gl_w[None, :], axis=1)


# ---------------------------------------------------------------------------
# Benincasa-Dowker 4D Curvature Operator (using float32 BLAS C @ C)
# ---------------------------------------------------------------------------
EPS_BD = 0.08

def _build_f4_lut(max_n: int, eps: float = EPS_BD) -> np.ndarray:
    """Dowker-Glaser 4D smeared BD kernel f_4(n, eps)."""
    n = np.arange(max_n + 1, dtype=np.float64)
    a = 1.0 - eps
    t0 = 1.0
    t1 = -9.0 * eps * n / a
    t2 = 8.0 * (eps ** 2) * n * (n - 1.0) / (a ** 2)
    t3 = -(4.0 / 3.0) * (eps ** 3) * n * (n - 1.0) * (n - 2.0) / (a ** 3)
    return (a ** n) * (t0 + t1 + t2 + t3)

F4_LUT = _build_f4_lut(4500, EPS_BD)

def compute_bd_curvature(C: np.ndarray, rho: float, pts: np.ndarray, t0: float, T: float):
    """
    Computes smeared 4D BD scalar curvature R_hat(x) at every element x using
    float32 BLAS C @ C and Dowker-Glaser (2013) kernel f_4(n, eps).
    Convention: B^(4)_eps[1](x) = -1/2 R(x) =>
      R_hat(x) = (8 * sqrt(eps) / sqrt(6)) * sqrt(rho) * [1 - eps * sum_{y<x} f_4(N(y,x), eps)]
    """
    N_mat = C @ C  # float32 BLAS!
    n = C.shape[0]
    pref = (8.0 * np.sqrt(EPS_BD) / np.sqrt(6.0)) * np.sqrt(rho)
    # Vectorized accumulation over causal pairs in column chunks
    sum_f = np.zeros(n, dtype=np.float64)
    col_block = 500
    max_lut = F4_LUT.shape[0] - 1
    for j0 in range(0, n, col_block):
        j1 = min(n, j0 + col_block)
        cb = C[:, j0:j1] > 0.5
        nb = np.clip(N_mat[:, j0:j1].astype(np.int32), 0, max_lut)
        sum_f[j0:j1] = np.sum(np.where(cb, F4_LUT[nb], 0.0), axis=0)
    R_hat = pref * (1.0 - EPS_BD * sum_f)

    # Core mask: upper half of the diamond where past lightcone depth is deepest
    t_frac = (pts[:, 0] - t0) / T
    core_mask = t_frac >= 0.55
    return R_hat, N_mat, core_mask


def compute_bd_from_submatrix(C: np.ndarray, idx: np.ndarray, rho_sub: float, pts: np.ndarray, t0: float, T: float):
    """Computes smeared 4D BD R_hat on an induced Poisson-thinned sub-causet."""
    C_sub = C[np.ix_(idx, idx)]
    N_sub = C_sub @ C_sub
    n = C_sub.shape[0]
    pref = (8.0 * np.sqrt(EPS_BD) / np.sqrt(6.0)) * np.sqrt(rho_sub)
    sum_f = np.zeros(n, dtype=np.float64)
    col_block = 500
    max_lut = F4_LUT.shape[0] - 1
    for j0 in range(0, n, col_block):
        j1 = min(n, j0 + col_block)
        cb = C_sub[:, j0:j1] > 0.5
        nb = np.clip(N_sub[:, j0:j1].astype(np.int32), 0, max_lut)
        sum_f[j0:j1] = np.sum(np.where(cb, F4_LUT[nb], 0.0), axis=0)
    R_sub = pref * (1.0 - EPS_BD * sum_f)
    t_frac = (pts[idx, 0] - t0) / T
    return float(R_sub[t_frac >= 0.55].mean())


# ---------------------------------------------------------------------------
# Myrheim-Meyer Dimension Shift Across Proper-Time Bins tau
# ---------------------------------------------------------------------------
def compute_mm_profile(
    C: np.ndarray,
    N_mat: np.ndarray,
    pts: np.ndarray,
    geom: str,
    tau_bins: np.ndarray,
    rng: np.random.Generator,
    max_intervals_per_bin: int = 350,
):
    """
    For each proper-time bin [tau_lo, tau_hi), samples causal intervals I(i, j)
    with sufficient interior elements (n >= 15) and computes the exact ordering
    fraction f_emp = sum(R_int) / sum(n*(n-1)/2) and its Myrheim-Meyer dimension d_MM.
    """
    # Select candidate pairs with n >= 15 and n <= 400 (fast & low discrete bias)
    ii, jj = np.where((C > 0.5) & (N_mat >= 15.0) & (N_mat <= 400.0))
    if ii.size == 0:
        return [np.nan] * (len(tau_bins) - 1), [0] * (len(tau_bins) - 1), [np.nan] * (len(tau_bins) - 1)

    if geom == "minkowski":
        taus = proper_time_minkowski(pts, ii, jj)
    elif geom == "ds4":
        taus = proper_time_ds4(pts, ii, jj, H=H_DS)
    elif geom == "kasner":
        # Subsample first for speed before quadrature
        if ii.size > 40000:
            sel = rng.choice(ii.size, size=40000, replace=False)
            ii, jj = ii[sel], jj[sel]
        taus = proper_time_kasner(pts, ii, jj)
    else:
        raise ValueError(geom)

    C_bool = C > 0.5
    d_mm_vals = []
    f_vals = []
    counts = []
    for b in range(len(tau_bins) - 1):
        in_bin = np.where((taus >= tau_bins[b]) & (taus < tau_bins[b + 1]))[0]
        if in_bin.size == 0:
            d_mm_vals.append(np.nan)
            f_vals.append(np.nan)
            counts.append(0)
            continue
        if in_bin.size > max_intervals_per_bin:
            in_bin = rng.choice(in_bin, size=max_intervals_per_bin, replace=False)
        sum_R = 0.0
        sum_pairs = 0.0
        for idx in in_bin:
            i, j = ii[idx], jj[idx]
            # Interior elements: k such that i < k and k < j
            inside = np.where(C_bool[i, :] & C_bool[:, j])[0]
            nk = inside.size
            if nk < 2:
                continue
            sub = C_bool[np.ix_(inside, inside)]
            sum_R += float(sub.sum())
            sum_pairs += 0.5 * nk * (nk - 1)
        if sum_pairs > 0:
            f_emp = sum_R / sum_pairs
            f_vals.append(f_emp)
            d_mm_vals.append(invert_mm(f_emp))
            counts.append(int(in_bin.size))
        else:
            f_vals.append(np.nan)
            d_mm_vals.append(np.nan)
            counts.append(0)
    return d_mm_vals, counts, f_vals


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    rng_master = np.random.default_rng(SEED_BASE)

    geoms = ["minkowski", "ds4", "kasner"]
    tau_bins = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.72])
    n_bins = len(tau_bins) - 1
    tau_centers = 0.5 * (tau_bins[:-1] + tau_bins[1:])

    # Storage per geometry
    results = {}
    for g in geoms:
        results[g] = {
            "R_core": [],
            "R_var_elem": [],          # mean element-level variance diag term
            "R_diag_sub": [],          # naive diagonal-only <R^2>_sub (element level)
            "R_blocks": [],            # 4 spatial-block means per realization
            "R_split_spatial": [],     # x < 0 vs x >= 0 product R^(A) * R^(B)
            "R_split_thin": [],        # independent 50/50 Poisson thinning R^(A) * R^(B)
            "d_mm": [],                # (M, n_bins)
            "f_mm": [],                # (M, n_bins)
            "n_int": [],               # (M, n_bins)
            "n_pts": [],
            "rho": [],
        }

    print(f"Running Wave 11 Agent 4: N_exp={N_EXP}, M={M_REAL} per geometry...")
    for g in geoms:
        tg0 = time.time()
        for m in range(M_REAL):
            rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
            if g == "minkowski":
                t0, T = 0.0, 1.0
                pts, rho, V = sample_minkowski_diamond(rng, N_EXP, T=T)
                C = causal_matrix_minkowski(pts)
            elif g == "ds4":
                T = 1.0
                t0 = -1.0 / H_DS
                T_eta = -np.exp(-H_DS * T) / H_DS - t0
                pts, rho, V = sample_ds4_diamond(rng, N_EXP, H=H_DS, T=T)
                C = causal_matrix_minkowski(pts)  # flat slicing is conformally flat!
                T = T_eta
            elif g == "kasner":
                t0, t1 = 0.5, 1.5
                T = t1 - t0
                pts, rho, V = sample_kasner_diamond(rng, N_EXP, t0=t0, t1=t1)
                C = causal_matrix_kasner(pts)
            else:
                raise ValueError(g)

            R_hat, N_mat, core_mask = compute_bd_curvature(C, rho, pts, t0, T)
            R_core_vals = R_hat[core_mask]
            r_mean = float(R_core_vals.mean())
            n_core = R_core_vals.size
            # Naive element-level diagonal variance subtraction (what fails!)
            var_elem = float(np.var(R_core_vals, ddof=1))
            r2_diag_sub = float(np.mean(R_core_vals ** 2)) - var_elem

            # 4 spatial quadrant blocks in (x, y) inside the core
            cx = pts[core_mask, 1]
            cy = pts[core_mask, 2]
            b_means = []
            for sx in (cx < 0.0, cx >= 0.0):
                for sy in (cy < 0.0, cy >= 0.0):
                    sel = sx & sy
                    b_means.append(float(R_core_vals[sel].mean()) if sel.sum() > 0 else np.nan)

            # Spatial-block split-half (A: x < 0, B: x >= 0) using full past lightcone
            rA_sp = float(R_core_vals[cx < 0.0].mean())
            rB_sp = float(R_core_vals[cx >= 0.0].mean())
            r2_split_sp = rA_sp * rB_sp

            # Independent 50/50 Poisson thinning split-half (strictly independent Poisson copies!)
            n_tot = pts.shape[0]
            perm = rng.permutation(n_tot)
            idxA = np.sort(perm[: n_tot // 2])
            idxB = np.sort(perm[n_tot // 2 :])
            rA_th = compute_bd_from_submatrix(C, idxA, 0.5 * rho, pts, t0, T)
            rB_th = compute_bd_from_submatrix(C, idxB, 0.5 * rho, pts, t0, T)
            r2_split_th = rA_th * rB_th

            # Myrheim-Meyer dimension profile
            d_mm, cnts, f_mm = compute_mm_profile(C, N_mat, pts, g, tau_bins, rng)

            results[g]["R_core"].append(r_mean)
            results[g]["R_var_elem"].append(var_elem)
            results[g]["R_diag_sub"].append(r2_diag_sub)
            results[g]["R_blocks"].append(b_means)
            results[g]["R_split_spatial"].append(r2_split_sp)
            results[g]["R_split_thin"].append(r2_split_th)
            results[g]["d_mm"].append(d_mm)
            results[g]["f_mm"].append(f_mm)
            results[g]["n_int"].append(cnts)
            results[g]["n_pts"].append(n_tot)
            results[g]["rho"].append(rho)

        print(
            f"  [{g:9s}] done in {time.time()-tg0:.1f}s | "
            f"mean N={np.mean(results[g]['n_pts']):.1f} | "
            f"rho={results[g]['rho'][0]:.1f} | "
            f"R_core={np.mean(results[g]['R_core']):+.3f} +/- {np.std(results[g]['R_core'], ddof=1)/np.sqrt(M_REAL):.3f}"
        )

    print(f"\nTotal runtime: {time.time()-t_start:.1f}s\n")

    # ===================================================================
    # REPORT 1: FULL-COVARIANCE BRIDGE 2
    # ===================================================================
    print("=" * 82)
    print("TEST 1: FULL-COVARIANCE BRIDGE 2 (<R^2>_sub)")
    print("=" * 82)
    print(
        f"{'Geometry':<11} {'R_exact':>8} {'R_core +/- SE':>18} "
        f"{'DiagOnly <R^2>':>16} {'FullCov U-stat':>16} {'ThinSplit A*B':>16}"
    )
    print("-" * 82)

    r_exact_map = {"minkowski": 0.0, "ds4": R_DS_EXACT, "kasner": 0.0}
    ustat_samples = {}
    thin_samples = {}
    spat_samples = {}

    for g in geoms:
        rc = np.array(results[g]["R_core"])
        r_mean = rc.mean()
        r_se = rc.std(ddof=1) / np.sqrt(M_REAL)

        # Element-level naive diagonal subtraction (same as Wave 10 Agent 5)
        diag_sub = np.array(results[g]["R_diag_sub"])
        diag_m, diag_se = diag_sub.mean(), diag_sub.std(ddof=1) / np.sqrt(M_REAL)

        # Exact unbiased cross-realization U-statistic:
        #   R^2_U = (1 / (M*(M-1))) sum_{m != m'} R_m R_{m'} = R_bar^2 - s^2 / M
        # Jackknife standard error across M realizations:
        u_all = (M_REAL * M_REAL * r_mean**2 - np.sum(rc**2)) / (M_REAL * (M_REAL - 1))
        jk = []
        for k in range(M_REAL):
            r_sub = np.delete(rc, k)
            m_k = M_REAL - 1
            jk.append((m_k * m_k * r_sub.mean() ** 2 - np.sum(r_sub**2)) / (m_k * (m_k - 1)))
        jk = np.array(jk)
        u_se = np.sqrt((M_REAL - 1) / M_REAL * np.sum((jk - jk.mean()) ** 2))
        ustat_samples[g] = jk

        # Thinning split-half A*B
        th = np.array(results[g]["R_split_thin"])
        th_m, th_se = th.mean(), th.std(ddof=1) / np.sqrt(M_REAL)
        thin_samples[g] = th

        # Spatial split-half A*B
        sp = np.array(results[g]["R_split_spatial"])
        spat_samples[g] = sp

        print(
            f"{g:<11} {r_exact_map[g]:>8.2f} "
            f"{r_mean:>+8.3f} +/- {r_se:<5.3f} "
            f"{diag_m:>+7.2f} +/- {diag_se:<5.2f} "
            f"{u_all:>+7.2f} +/- {u_se:<5.2f} "
            f"{th_m:>+7.2f} +/- {th_se:<5.2f}"
        )

    # Spatial-block covariance matrix decomposition (4 blocks in core)
    print("\n--- Empirical 4-Block Spatial Covariance Decomposition (Diagonal vs Off-Diagonal) ---")
    print(
        f"{'Geometry':<11} {'Sum(Diag Var)/16':>18} {'Sum(OffDiag Cov)/16':>21} "
        f"{'OffDiag/Total %':>16} {'SpatSplit A*B':>18}"
    )
    print("-" * 86)
    for g in geoms:
        B = np.array(results[g]["R_blocks"])  # (M, 4)
        cov = np.cov(B, rowvar=False, ddof=1)
        diag_sum = np.trace(cov) / 16.0
        offdiag_sum = (cov.sum() - np.trace(cov)) / 16.0
        tot = diag_sum + offdiag_sum
        frac = 100.0 * offdiag_sum / tot if tot != 0 else np.nan
        sp = spat_samples[g]
        print(
            f"{g:<11} {diag_sum:>18.3f} {offdiag_sum:>21.3f} "
            f"{frac:>15.1f}% {sp.mean():>+8.2f} +/- {sp.std(ddof=1)/np.sqrt(M_REAL):<5.2f}"
        )

    # Hypothesis tests & SNRs for Bridge 2
    print("\n--- Bridge 2 Separation: dS_4 vs Minkowski & Kasner, and Minkowski Null Check ---")
    def summarize_pair(name, arr_a, arr_b):
        # Welch t-test
        diff = arr_a.mean() - arr_b.mean()
        se = np.sqrt(arr_a.var(ddof=1) / len(arr_a) + arr_b.var(ddof=1) / len(arr_b))
        snr = diff / se if se > 0 else np.nan
        t_stat, p_val = stats.ttest_ind(arr_a, arr_b, equal_var=False)
        print(f"  {name:<36} diff={diff:+8.2f} +/- {se:<6.2f}  SNR={snr:+6.2f}  p={p_val:.3e}")

    print("  [Poisson-Thinning Split-Half R^(A)*R^(B)]")
    t_m, p_m = stats.ttest_1samp(thin_samples["minkowski"], 0.0)
    print(f"  {'Minkowski vs 0 (unbiasedness)':<36} mean={thin_samples['minkowski'].mean():+8.2f} +/- {thin_samples['minkowski'].std(ddof=1)/np.sqrt(M_REAL):<6.2f}  t={t_m:+6.2f}  p={p_m:.3e}")
    summarize_pair("dS_4 vs Minkowski", thin_samples["ds4"], thin_samples["minkowski"])
    summarize_pair("dS_4 vs Kasner", thin_samples["ds4"], thin_samples["kasner"])
    summarize_pair("Kasner vs Minkowski (null check)", thin_samples["kasner"], thin_samples["minkowski"])

    print("  [Spatial-Block Split-Half R^(A)*R^(B) (x<0 vs x>=0)]")
    t_m_s, p_m_s = stats.ttest_1samp(spat_samples["minkowski"], 0.0)
    print(f"  {'Minkowski vs 0 (bias check)':<36} mean={spat_samples['minkowski'].mean():+8.2f} +/- {spat_samples['minkowski'].std(ddof=1)/np.sqrt(M_REAL):<6.2f}  t={t_m_s:+6.2f}  p={p_m_s:.3e}")
    summarize_pair("dS_4 vs Minkowski", spat_samples["ds4"], spat_samples["minkowski"])
    summarize_pair("dS_4 vs Kasner", spat_samples["ds4"], spat_samples["kasner"])

    print("  [Cross-Realization R_core (first-order reference)]")
    rc_m = np.array(results["minkowski"]["R_core"])
    rc_d = np.array(results["ds4"]["R_core"])
    rc_k = np.array(results["kasner"]["R_core"])
    summarize_pair("R_core: dS_4 vs Minkowski", rc_d, rc_m)
    summarize_pair("R_core: Kasner vs Minkowski", rc_k, rc_m)
    summarize_pair("R_core: dS_4 vs Kasner", rc_d, rc_k)

    # ===================================================================
    # REPORT 2: ANISOTROPIC KASNER MYRHEIM-MEYER delta d_MM(tau)
    # ===================================================================
    print("\n" + "=" * 82)
    print("TEST 2: ANISOTROPIC KASNER MYRHEIM-MEYER delta d_MM(tau)")
    print("=" * 82)
    d_mink = np.array(results["minkowski"]["d_mm"])  # (M, n_bins)
    d_kas = np.array(results["kasner"]["d_mm"])
    d_ds = np.array(results["ds4"]["d_mm"])

    print(
        f"{'tau bin':<14} {'d_Mink':>9} {'d_Kasner':>9} {'dd_Kasner +/- SE':>18} "
        f"{'p(Kas)':>10} {'dd_dS4 +/- SE':>18} {'p(dS4)':>10}"
    )
    print("-" * 92)
    kas_dd_means = []
    kas_dd_ses = []
    ds_dd_means = []
    ds_dd_ses = []
    valid_taus = []

    for b in range(n_bins):
        label = f"[{tau_bins[b]:.2f},{tau_bins[b+1]:.2f})"
        m_vals = d_mink[:, b]
        k_vals = d_kas[:, b]
        s_vals = d_ds[:, b]
        m_ok = m_vals[~np.isnan(m_vals)]
        k_ok = k_vals[~np.isnan(k_vals)]
        s_ok = s_vals[~np.isnan(s_vals)]
        if m_ok.size < 2 or k_ok.size < 2 or s_ok.size < 2:
            print(f"{label:<14} (insufficient intervals)")
            continue
        dd_k = k_ok.mean() - m_ok.mean()
        se_k = np.sqrt(k_ok.var(ddof=1) / k_ok.size + m_ok.var(ddof=1) / m_ok.size)
        _, p_k = stats.ttest_ind(k_ok, m_ok, equal_var=False)

        dd_s = s_ok.mean() - m_ok.mean()
        se_s = np.sqrt(s_ok.var(ddof=1) / s_ok.size + m_ok.var(ddof=1) / m_ok.size)
        _, p_s = stats.ttest_ind(s_ok, m_ok, equal_var=False)

        print(
            f"{label:<14} {m_ok.mean():>9.4f} {k_ok.mean():>9.4f} "
            f"{dd_k:>+8.4f} +/- {se_k:<5.4f} {p_k:>10.3e} "
            f"{dd_s:>+8.4f} +/- {se_s:<5.4f} {p_s:>10.3e}"
        )
        valid_taus.append(tau_centers[b])
        kas_dd_means.append(dd_k)
        kas_dd_ses.append(se_k)
        ds_dd_means.append(dd_s)
        ds_dd_ses.append(se_s)

    valid_taus = np.array(valid_taus)
    kas_dd_means = np.array(kas_dd_means)
    kas_dd_ses = np.array(kas_dd_ses)
    ds_dd_means = np.array(ds_dd_means)
    ds_dd_ses = np.array(ds_dd_ses)

    # Weighted linear regression in tau^2 and tau^4 (no intercept):
    #   delta d_MM(tau) = a_2 * tau^2 + a_4 * tau^4
    def wls_fit(x, y, se, label):
        W = 1.0 / (se * se)
        if x.ndim == 1:
            X = x[:, None]
        else:
            X = x
        XtWX = X.T @ (W[:, None] * X)
        cov = np.linalg.inv(XtWX)
        beta = cov @ (X.T @ (W * y))
        err = np.sqrt(np.diag(cov))
        chi2 = float(np.sum(W * (y - X @ beta) ** 2))
        dof = max(1, len(y) - X.shape[1])
        p_chi2 = 1.0 - stats.chi2.cdf(chi2, dof)
        print(f"  {label}:")
        for j in range(len(beta)):
            snr_j = beta[j] / err[j]
            p_j = 2.0 * (1.0 - stats.norm.cdf(abs(snr_j)))
            print(f"    c_{j}: {beta[j]:+.5f} +/- {err[j]:.5f}  (SNR={snr_j:+.2f}, p={p_j:.3e})")
        print(f"    chi2/dof = {chi2:.2f}/{dof} (p_GOF={p_chi2:.3f})")
        return beta, err

    print("\n--- Weighted Fits to delta d_MM(tau) ---")
    wls_fit(valid_taus**2, kas_dd_means, kas_dd_ses, "Kasner: O(tau^2) only [Ricci purity test]")
    wls_fit(valid_taus**4, kas_dd_means, kas_dd_ses, "Kasner: O(tau^4) only [Weyl signal test]")
    wls_fit(np.column_stack([valid_taus**2, valid_taus**4]), kas_dd_means, kas_dd_ses, "Kasner: c0*tau^2 + c1*tau^4")
    wls_fit(valid_taus**2, ds_dd_means, ds_dd_ses, "dS_4 (R=12): O(tau^2) positive control")

    # Kasner average K on [0.5, 1.5] with dV = t dt
    k_mean = integrate.quad(lambda t: t * 64.0 / (27.0 * t**4), 0.5, 1.5)[0] / integrate.quad(lambda t: t, 0.5, 1.5)[0]
    print(f"\nReference: Volume-weighted mean Kasner Kretschmann <K> on t in [0.5, 1.5]: {k_mean:.4f}")
    print(f"Reference: Exact K(t=0.5)={64/(27*0.5**4):.4f}, K(t=1.0)={64/27:.4f}, K(t=1.5)={64/(27*1.5**4):.4f}")


if __name__ == "__main__":
    main()
