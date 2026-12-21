#!/usr/bin/env python3
"""
Wave 12 Agent 6: Non-Minimal Covariant 4D Double-Null Bounce PDE Solver
Compares:
  - Baseline: Classical 4D GR (neutral massless scalar collapse)
  - Model A: Covariant Anisotropic Vacuum / Hayward-inspired AS Closure
  - Model B: Markov-Mukhanov Limiting-Curvature Potential
Uses 2nd-order implicit predictor-corrector diamond scheme on a stretched
double-null grid (N=250, N=500) with cancellation-free evolved Misner-Sharp mass.
"""

import numpy as np
import time
import json


def make_stretched_grid(N, u_max, stretch=2.0):
    """
    Create a smooth monotonically increasing stretched grid on [0, u_max]
    concentrating points near the collapse/core region (larger u, v)
    while keeping identical functional mapping between N=250 and N=500.
    """
    xi = np.linspace(0.0, 1.0, N)
    # Smooth hyperbolic-like / polynomial stretch: denser near xi=0.5..1.0
    # Using s(xi) = xi - a * sin(2*pi*xi) / (2*pi) stays smooth and strictly increasing for |a| < 1
    # Even simpler: map denser around collapse region with a <= 0.6
    a = 0.45 * (stretch / 2.0)
    a = min(max(a, 0.0), 0.7)
    s = xi + (a / (2.0 * np.pi)) * np.sin(2.0 * np.pi * xi)
    return u_max * s


def initial_phi(v, A_phi=0.05, v0=10.0, w=0.45):
    """Smooth Gaussian pulse vanishing cleanly at v=0 (regular center)."""
    return A_phi * np.exp(-((v - v0) / w) ** 2) * (v / v0) ** 2


def initial_phi_v(v, A_phi=0.05, v0=10.0, w=0.45):
    """Exact analytic derivative d phi / dv on u=0."""
    g = np.exp(-((v - v0) / w) ** 2)
    f = (v / v0) ** 2
    df = 2.0 * v / (v0 ** 2)
    dg = -2.0 * (v - v0) / (w ** 2) * g
    return A_phi * (df * g + f * dg)


def kretschmann_proxy(m, r, phi_u, phi_v, e2s, rho_eff):
    """
    4D Kretschmann scalar proxy in spherical symmetry.
    In vacuum Schwarzschild: K = 48 m^2 / r^6.
    Including effective density contribution (exact for de Sitter core):
      K = 48 (m / r^3)^2 + (8/3) * (8*pi*rho_eff)^2  [positive definite]
    """
    r_safe = max(r, 1e-6)
    mu = m / (r_safe ** 3)
    return 48.0 * mu * mu + (8.0 / 3.0) * (8.0 * np.pi * rho_eff) ** 2


def model_sources(model, m, r, e2s, phi_u, phi_v, params):
    """
    Compute (rho_vac, drho_dmu, p_perp_extra, K_val) for the given model.
    Returns:
      rho_eff: effective vacuum energy density entering r_uv and m_u/m_v
      sigma_vac_term: the term -2*pi*e^{2s}*(rho_vac + p_perp) entering sigma_uv
      mu: m / r^3
      K_val: Kretschmann scalar estimate
    """
    r_safe = max(r, 1e-6)
    mu = m / (r_safe ** 3)
    mu_pos = max(mu, 0.0)

    if model == "classical":
        K_val = 48.0 * mu * mu
        return 0.0, 0.0, mu, K_val

    elif model == "A":
        # Model A: Covariant Anisotropic Vacuum / Hayward-inspired AS Closure
        # rho_vac(K) = (Lambda_crit / (8*pi)) * (omega * K / (1 + omega * K))
        Lambda_crit = params["Lambda_crit"]
        omega = params["omega"]
        K0 = 48.0 * mu * mu
        x = omega * K0
        frac = x / (1.0 + x) if x < 1e12 else 1.0
        rho_vac = (Lambda_crit / (8.0 * np.pi)) * frac
        # d(rho_vac)/dK * dK/dmu * r*(-3*mu/r) gives algebraic p_perp for exact
        # conservation when rho = rho(K(r)):
        # rho + p_perp = -(r/2) * d(rho_vac)/dr
        # For K0 = 48*mu^2 and mu = m/r^3: dK0/dr = -6 * K0 / r (at fixed m)
        # => -(r/2) * d(rho_vac)/dK0 * (-6*K0/r) = +3 * K0 * d(rho_vac)/dK0
        # => rho_vac + p_perp = 3 * (Lambda_crit / (8*pi)) * (omega*K0) / (1 + omega*K0)^2
        drho_dlnK = (Lambda_crit / (8.0 * np.pi)) * (x / ((1.0 + x) ** 2)) if x < 1e6 else 0.0
        rho_plus_p = 3.0 * drho_dlnK
        K_val = 48.0 * mu * mu + (8.0 / 3.0) * (8.0 * np.pi * rho_vac) ** 2
        return rho_vac, rho_plus_p, mu, K_val

    elif model == "B":
        # Model B: Markov-Mukhanov Limiting-Curvature Potential
        # Effective pressure / density term scaling as:
        #   4*pi*rho_LC = beta_LC * mu^2 / (1 + |mu|/K_crit)
        # (applied to |mu| or mu_pos so it defocuses positive mass collapse)
        beta_LC = params["beta_LC"]
        K_crit = params["K_crit"]
        denom = 1.0 + mu_pos / K_crit
        four_pi_rho = beta_LC * (mu_pos ** 2) / denom
        rho_vac = four_pi_rho / (4.0 * np.pi)
        # Analytic covariant conservation term rho_vac + p_perp = -(r/2) drho/dr
        # With drho/dr = -3 (mu/r) d(rho)/dmu:
        # d(4*pi*rho)/dmu = beta_LC * (2*mu*(1 + mu/K_crit) - mu^2/K_crit) / denom^2
        #                 = beta_LC * mu * (2 + mu/K_crit) / denom^2
        d_4pi_rho_dmu = beta_LC * mu_pos * (2.0 + mu_pos / K_crit) / (denom ** 2)
        four_pi_rho_plus_p = 1.5 * mu_pos * d_4pi_rho_dmu
        rho_plus_p = four_pi_rho_plus_p / (4.0 * np.pi)
        K_val = 48.0 * mu * mu + (8.0 / 3.0) * (8.0 * np.pi * rho_vac) ** 2
        return rho_vac, rho_plus_p, mu, K_val

    else:
        raise ValueError(f"Unknown model: {model}")


def solve_double_null(
    N=250,
    u_max=14.0,
    v_max=14.0,
    A_phi=0.05,
    v0=10.0,
    w=0.45,
    model="classical",
    params=None,
    r_floor=1e-4,
    n_iter=4,
    stretch=2.0,
):
    """
    Solve 4D spherically symmetric double-null Einstein + scalar + closure PDEs
    on the triangle 0 <= u_i <= v_j <= v_max.
    """
    if params is None:
        params = {}

    grid = make_stretched_grid(N, max(u_max, v_max), stretch=stretch)
    u = grid
    v = grid

    # Allocate 2D arrays (only upper triangle j >= i is used)
    r = np.zeros((N, N))
    sigma = np.zeros((N, N))
    phi = np.zeros((N, N))
    m = np.zeros((N, N))

    # Track diagnostics
    rho_arr = np.zeros((N, N))
    rp_arr = np.zeros((N, N))
    K_arr = np.zeros((N, N))

    # Initial data on u = 0 (i = 0)
    r[0, :] = 0.5 * v
    phi[0, :] = initial_phi(v, A_phi=A_phi, v0=v0, w=w)
    phiv0 = initial_phi_v(v, A_phi=A_phi, v0=v0, w=w)

    # Integrate sigma_v = 2*pi*v*(phi_v)^2 along u=0 using trapezoidal rule
    integrand = 2.0 * np.pi * v * (phiv0 ** 2)
    sigma[0, 0] = 0.0
    for j in range(1, N):
        dv = v[j] - v[j - 1]
        sigma[0, j] = sigma[0, j - 1] + 0.5 * dv * (integrand[j - 1] + integrand[j])

    # Integrate m_v = 2*pi*r^2 * e^{-2*sigma} * phi_v^2 along u=0 (flat r_u = -1/2 initially, wait: exact r_u from r_{uv}!)
    # Exact self-consistent r_u(0, v) from r_{uv} = -m e^{2s}/(2r^2) + 2*pi*r*e^{2s}*rho_vac:
    # Since m_v = -4*pi*r^2*e^{-2s}*r_u*phi_v^2 + 4*pi*r^2*r_v*rho_vac,
    # integrate (m, r_u) jointly along u=0 with r_u(0,0) = -0.5, m(0,0) = 0.
    m[0, 0] = 0.0
    ru0 = np.zeros(N)
    ru0[0] = -0.5
    for j in range(1, N):
        dv = v[j] - v[j - 1]
        r_prev = r[0, j - 1]
        r_curr = r[0, j]
        e2s_prev = np.exp(2.0 * min(sigma[0, j - 1], 30.0))
        e2s_curr = np.exp(2.0 * min(sigma[0, j], 30.0))

        # Predictor
        rho_p, _, _, _ = model_sources(model, m[0, j - 1], r_prev, e2s_prev, 0.0, phiv0[j - 1], params)
        mv_p = -8.0 * np.pi * r_prev ** 2 / e2s_prev * ru0[j - 1] * (phiv0[j - 1] ** 2) + 2.0 * np.pi * r_prev ** 2 * rho_p
        ruv_p = (-0.5 * m[0, j - 1] / max(r_prev ** 2, 1e-12) + 2.0 * np.pi * r_prev * rho_p) * e2s_prev if r_prev > 1e-8 else 0.0
        m_pred = m[0, j - 1] + dv * mv_p
        ru_pred = ru0[j - 1] + dv * ruv_p

        # Corrector (2 iters)
        for _ in range(2):
            rho_c, _, _, _ = model_sources(model, m_pred, r_curr, e2s_curr, 0.0, phiv0[j], params)
            mv_c = -8.0 * np.pi * r_curr ** 2 / e2s_curr * ru_pred * (phiv0[j] ** 2) + 2.0 * np.pi * r_curr ** 2 * rho_c
            ruv_c = (-0.5 * m_pred / max(r_curr ** 2, 1e-12) + 2.0 * np.pi * r_curr * rho_c) * e2s_curr if r_curr > 1e-8 else 0.0
            m_pred = m[0, j - 1] + 0.5 * dv * (mv_p + mv_c)
            ru_pred = ru0[j - 1] + 0.5 * dv * (ruv_p + ruv_c)

        m[0, j] = m_pred
        ru0[j] = ru_pred

    # Track simulation diagnostics
    valid = np.zeros((N, N), dtype=bool)
    valid[0, :] = True

    crashed = False
    r_floor_hit = False
    stop_i = N - 1

    # Evolution row by row (increasing u_i)
    for i in range(1, N):
        du = u[i] - u[i - 1]
        # Regular center at j = i: r(u,u) = 0, m(u,u) = 0
        r[i, i] = 0.0
        m[i, i] = 0.0
        # Regularity on axis: extrapolate phi and sigma cleanly from interior
        if i + 2 < N and valid[i - 1, i + 1]:
            phi[i, i] = phi[i - 1, i]  # updated after j=i+1
            sigma[i, i] = sigma[i - 1, i]
        else:
            phi[i, i] = phi[i - 1, i]
            sigma[i, i] = sigma[i - 1, i]
        valid[i, i] = True

        # Check if previous row hit r_floor near the center/interior
        for j in range(i + 1, N):
            dv = v[j] - v[j - 1]

            if not (valid[i - 1, j - 1] and valid[i - 1, j] and valid[i, j - 1]):
                break

            r_C = r[i - 1, j - 1]
            r_W = r[i - 1, j]
            r_S = r[i, j - 1]

            s_C = sigma[i - 1, j - 1]
            s_W = sigma[i - 1, j]
            s_S = sigma[i, j - 1]

            p_C = phi[i - 1, j - 1]
            p_W = phi[i - 1, j]
            p_S = phi[i, j - 1]

            m_C = m[i - 1, j - 1]
            m_W = m[i - 1, j]
            m_S = m[i, j - 1]

            # Special boundary cell adjacent to the regular axis (j == i + 1):
            # r_S = 0 by definition of the regular axis r(u, u) = 0.
            is_axis = (j == i + 1)

            # Stop marching if we're deep inside the excised singularity region (interior only)
            if (not is_axis) and (r_W < r_floor or r_S < r_floor):
                r_floor_hit = True
                break

            if is_axis:
                # At the regular center r(u, u) = 0:
                # r(u, v) = r_v(u, u) * (v - u) + O((v-u)^3)
                # Here C = (i-1, i), W = (i-1, i+1), S = (i, i), N = (i, i+1).
                # Note r_S = 0, r_C > 0. The diamond equation r_N - r_W - r_S + r_C = du*dv*r_uv
                # holds smoothly because r_uv -> 0 at a regular center!
                r_N = max(r_W - r_C, 0.5 * dv * np.exp(s_W))
                s_N = s_W
                p_N = p_W
                m_N = 0.0
                for it in range(n_iter):
                    r_mid = 0.25 * (r_N + r_W + r_C)
                    s_mid = 0.25 * (s_N + s_W + s_S + s_C)
                    e2s_mid = np.exp(2.0 * np.clip(s_mid, -20.0, 20.0))
                    ru_mid = ((r_N - r_W) + (0.0 - r_C)) / (2.0 * du)
                    rv_mid = ((r_N - 0.0) + (r_W - r_C)) / (2.0 * dv)
                    pu_mid = ((p_N - p_W) + (p_S - p_C)) / (2.0 * du)
                    pv_mid = ((p_N - p_S) + (p_W - p_C)) / (2.0 * dv)

                    m_mid = 0.25 * (m_N + m_W + m_C)
                    rho_m, rp_m, mu_m, K_m = model_sources(model, m_mid, max(r_mid, 1e-4), e2s_mid, pu_mid, pv_mid, params)

                    if r_mid > 1e-4:
                        r_uv = (-0.5 * m_mid / (r_mid ** 2) + 2.0 * np.pi * r_mid * rho_m) * e2s_mid
                        s_uv = -4.0 * np.pi * pu_mid * pv_mid + (0.5 * m_mid / (r_mid ** 3) - 2.0 * np.pi * rp_m) * e2s_mid
                    else:
                        r_uv = 0.0
                        s_uv = -4.0 * np.pi * pu_mid * pv_mid

                    r_N_new = r_W - r_C + du * dv * r_uv
                    if r_N_new <= 0.0:
                        r_N_new = max(0.5 * r_W, r_floor)

                    # Zero-radial-derivative regularity: phi(u,u) = phi(u, v) at order dv
                    p_N_new = p_W + (p_C - p_S)
                    p_S = 0.5 * (p_N_new + p_C)
                    s_N_new = np.clip(s_W + s_S - s_C + du * dv * s_uv, -15.0, 15.0)
                    # Near regular axis m ~ (4/3)*pi*rho*r^3
                    m_N_new = (4.0 * np.pi / 3.0) * rho_m * (r_N_new ** 3)
                    r_N, s_N, p_N, m_N = r_N_new, s_N_new, p_N_new, m_N_new

                r[i, j] = r_N
                sigma[i, j] = s_N
                phi[i, j] = p_N
                phi[i, i] = p_S
                sigma[i, i] = s_N
                m[i, j] = m_N
                rho_arr[i, j] = rho_m
                rp_arr[i, j] = rp_m
                K_arr[i, j] = K_m
                valid[i, j] = True
                continue

            # Standard interior diamond cell (j > i + 1)
            # Predictor: linear extrapolation
            r_N = r_W + r_S - r_C
            s_N = s_W + s_S - s_C
            p_N = p_W + p_S - p_C
            m_N = 0.5 * (m_W + m_S)

            if r_N < 0.5 * r_floor:
                r_N = 0.5 * (r_W + r_S)

            converged = False
            for it in range(n_iter):
                r_mid = 0.25 * (r_N + r_W + r_S + r_C)
                s_mid = 0.25 * (s_N + s_W + s_S + s_C)
                m_mid = 0.25 * (m_N + m_W + m_S + m_C)

                if r_mid < r_floor:
                    r_floor_hit = True
                    break

                s_mid_clip = np.clip(s_mid, -20.0, 20.0)
                e2s_mid = np.exp(2.0 * s_mid_clip)

                ru_mid = ((r_N - r_W) + (r_S - r_C)) / (2.0 * du)
                rv_mid = ((r_N - r_S) + (r_W - r_C)) / (2.0 * dv)
                pu_mid = ((p_N - p_W) + (p_S - p_C)) / (2.0 * du)
                pv_mid = ((p_N - p_S) + (p_W - p_C)) / (2.0 * dv)

                # Compute model closure sources
                rho_m, rp_m, mu_m, K_m = model_sources(model, m_mid, r_mid, e2s_mid, pu_mid, pv_mid, params)

                # Exact 4D double-null RHS:
                # r_uv = (-m / (2 r^2) + 2*pi*r*rho_vac) * e^{2*sigma}
                r_uv = (-0.5 * m_mid / (r_mid ** 2) + 2.0 * np.pi * r_mid * rho_m) * e2s_mid

                # sigma_uv = (m / (2 r^3) - 2*pi*(rho_vac + p_perp)) * e^{2*sigma} - 4*pi*phi_u*phi_v
                s_uv = (0.5 * m_mid / (r_mid ** 3) - 2.0 * np.pi * rp_m) * e2s_mid - 4.0 * np.pi * pu_mid * pv_mid

                # phi_uv = -(r_u phi_v + r_v phi_u) / r
                p_uv = -(ru_mid * pv_mid + rv_mid * pu_mid) / r_mid

                # Clamp extreme RHS for numerical stability check
                if not (np.isfinite(r_uv) and np.isfinite(s_uv) and np.isfinite(p_uv)):
                    crashed = True
                    break

                r_N_new = r_W + r_S - r_C + du * dv * r_uv
                s_N_new = s_W + s_S - s_C + du * dv * s_uv
                p_N_new = p_W + p_S - p_C + du * dv * p_uv

                # Cancellation-free Misner-Sharp mass evolution (average of u- and v-transports)
                mu_rhs = -8.0 * np.pi * (r_mid ** 2) / e2s_mid * rv_mid * (pu_mid ** 2) + 4.0 * np.pi * (r_mid ** 2) * ru_mid * rho_m
                mv_rhs = -8.0 * np.pi * (r_mid ** 2) / e2s_mid * ru_mid * (pv_mid ** 2) + 4.0 * np.pi * (r_mid ** 2) * rv_mid * rho_m
                m_from_u = m_W + du * mu_rhs
                m_from_v = m_S + dv * mv_rhs
                m_N_new = 0.5 * (m_from_u + m_from_v)

                # Under-relaxation if huge step
                if abs(s_N_new) > 25.0 or abs(r_N_new) > 100.0 or not np.isfinite(m_N_new):
                    crashed = True
                    break

                diff = abs(r_N_new - r_N) + abs(s_N_new - s_N) + abs(p_N_new - p_N)
                r_N, s_N, p_N, m_N = r_N_new, s_N_new, p_N_new, m_N_new
                if diff < 1e-11:
                    converged = True
                    break

            if crashed or r_floor_hit:
                break

            if r_N < r_floor:
                r_floor_hit = True
                break

            r[i, j] = r_N
            sigma[i, j] = s_N
            phi[i, j] = p_N
            m[i, j] = m_N
            rho_arr[i, j] = rho_m
            rp_arr[i, j] = rp_m
            K_arr[i, j] = K_m
            valid[i, j] = True

        stop_i = i
        if crashed:
            break

    # === POST-PROCESSING DIAGNOSTICS ===
    # Compute finite-difference r_u, r_v on all valid interior points
    ru = np.full((N, N), np.nan)
    rv = np.full((N, N), np.nan)
    m_alg = np.full((N, N), np.nan)
    ms_err = np.full((N, N), np.nan)
    b_res = np.full((N, N), np.nan)

    for i in range(1, N - 1):
        for j in range(i + 2, N - 1):
            if not (valid[i, j] and valid[i - 1, j] and valid[i, j - 1]):
                continue
            du = u[i] - u[i - 1]
            dv = v[j] - v[j - 1]
            ru[i, j] = (r[i, j] - r[i - 1, j]) / du
            rv[i, j] = (r[i, j] - r[i, j - 1]) / dv
            e2s = np.exp(2.0 * np.clip(sigma[i, j], -20.0, 20.0))
            m_alg[i, j] = 0.5 * r[i, j] * (1.0 + 4.0 * ru[i, j] * rv[i, j] / e2s)
            ms_err[i, j] = abs(m[i, j] - m_alg[i, j])

            # Discrete Bianchi residual:
            # ∇_u T^u_v + ∇_v T^v_v ~ (d_u rho + 2*(r_u/r)*(rho+p_perp)) - (d_v rho + 2*(r_v/r)*(rho+p_perp))
            # More directly, covariant conservation residual in u and v:
            drho_u = (rho_arr[i, j] - rho_arr[i - 1, j]) / du
            drho_v = (rho_arr[i, j] - rho_arr[i, j - 1]) / dv
            rr = max(r[i, j], 1e-6)
            bu = drho_u + 2.0 * (ru[i, j] / rr) * rp_arr[i, j]
            bv = drho_v + 2.0 * (rv[i, j] / rr) * rp_arr[i, j]
            b_res[i, j] = np.hypot(bu, bv)

    # Check trapped region (r_u < 0 and r_v < 0)
    trapped_mask = np.isfinite(ru) & np.isfinite(rv) & (ru < 0.0) & (rv < 0.0)
    n_trapped = int(np.sum(trapped_mask))

    # Check genuine sustained bounce:
    # A point (i, j) where r_v > 0 (or r_u > 0) occurs AFTER entering the trapped region along increasing u (or v)
    bounce_found = False
    u_bounce = None
    v_bounce = None
    r_bounce = None
    sustained_bounce_pts = 0
    bounce_type = "none"

    if n_trapped > 0:
        # Check along constant-u slices (increasing v) for r_v flipping from < 0 to > 0 inside/after trapped region
        for i in range(1, N - 1):
            entered_trap = False
            consec_pos = 0
            for j in range(i + 2, N - 1):
                if not np.isfinite(rv[i, j]) or not np.isfinite(ru[i, j]):
                    continue
                if ru[i, j] < 0 and rv[i, j] < 0:
                    entered_trap = True
                    consec_pos = 0
                elif entered_trap and rv[i, j] > 0:
                    consec_pos += 1
                    if consec_pos >= 3:
                        sustained_bounce_pts += 1
                        if not bounce_found:
                            bounce_found = True
                            u_bounce = float(u[i])
                            v_bounce = float(v[j])
                            r_bounce = float(r[i, j])
                            bounce_type = "r_v_flip"
                elif entered_trap and ru[i, j] > 0:
                    consec_pos += 1
                    if consec_pos >= 3:
                        sustained_bounce_pts += 1
                        if not bounce_found:
                            bounce_found = True
                            u_bounce = float(u[i])
                            v_bounce = float(v[j])
                            r_bounce = float(r[i, j])
                            bounce_type = "r_u_flip"
                else:
                    consec_pos = 0

        # Also check along constant-v slices (increasing u) for r_u flipping from < 0 to > 0
        for j in range(3, N - 1):
            entered_trap = False
            consec_pos = 0
            for i in range(1, j - 1):
                if not np.isfinite(rv[i, j]) or not np.isfinite(ru[i, j]):
                    continue
                if ru[i, j] < 0 and rv[i, j] < 0:
                    entered_trap = True
                    consec_pos = 0
                elif entered_trap and (ru[i, j] > 0 or rv[i, j] > 0):
                    consec_pos += 1
                    if consec_pos >= 3:
                        sustained_bounce_pts += 1
                        if not bounce_found:
                            bounce_found = True
                            u_bounce = float(u[i])
                            v_bounce = float(v[j])
                            r_bounce = float(r[i, j])
                            bounce_type = "r_u_flip_vslice" if ru[i, j] > 0 else "r_v_flip_vslice"
                else:
                    consec_pos = 0

    # Global extrema inside trapped/valid interior (excluding axis j=i)
    interior_mask = valid.copy()
    for i in range(N):
        interior_mask[i, i] = False
        if i + 1 < N:
            interior_mask[i, i + 1] = False

    if n_trapped > 0:
        r_min_trap = float(np.nanmin(r[trapped_mask]))
        K_max = float(np.nanmax(K_arr[trapped_mask]))
        m_max_trap = float(np.nanmax(m[trapped_mask]))
    else:
        r_min_trap = float(np.nanmin(r[interior_mask])) if np.any(interior_mask) else np.nan
        K_max = float(np.nanmax(K_arr[interior_mask])) if np.any(interior_mask) else np.nan
        m_max_trap = float(np.nanmax(m[interior_mask])) if np.any(interior_mask) else np.nan

    # Overall min r across trapped + post-trapped bounce zone
    if bounce_found:
        valid_post = np.isfinite(ru) & np.isfinite(rv) & (r > 0) & ((ru < 0) | (rv > 0))
        r_min = r_min_trap
    else:
        r_min = r_min_trap

    ms_res_max = float(np.nanmax(ms_err)) if np.any(np.isfinite(ms_err)) else np.nan
    b_res_max = float(np.nanmax(b_res)) if np.any(np.isfinite(b_res)) else np.nan

    return {
        "model": model,
        "N": N,
        "params": params,
        "A_phi": A_phi,
        "v0": v0,
        "w": w,
        "m_init_max": float(np.max(m[0, :])),
        "crashed": crashed,
        "r_floor_hit": r_floor_hit,
        "n_trapped": n_trapped,
        "bounce_found": bounce_found,
        "bounce_type": bounce_type,
        "sustained_bounce_pts": sustained_bounce_pts,
        "u_bounce": u_bounce,
        "v_bounce": v_bounce,
        "r_bounce": r_bounce,
        "r_min": r_min,
        "K_max": K_max,
        "m_max_trap": m_max_trap,
        "ms_res_max": ms_res_max,
        "b_res_max": b_res_max,
        "stop_u": float(u[stop_i]),
    }


def main():
    t0 = time.time()
    print("=== Wave 12 Agent 6: Calibration Check (Classical GR, A_phi=0.05) ===")
    for w_test in [0.45, 0.35, 0.25]:
        res = solve_double_null(N=150, u_max=14.0, v_max=14.0, A_phi=0.05, v0=10.0, w=w_test, model="classical")
        print(
            f"w={w_test:.2f}: m0={res['m_init_max']:.4f}, n_trap={res['n_trapped']}, "
            f"r_min={res['r_min']:.5f}, K_max={res['K_max']:.3e}, "
            f"ms_res={res['ms_res_max']:.3e}, r_floor_hit={res['r_floor_hit']}, crashed={res['crashed']}"
        )
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
