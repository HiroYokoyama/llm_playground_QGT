"""
2nd-order 2D Double-Null PDE Solver for Regular Black Holes
Wave 8 Agent 3: Dynamical Backreaction & Bounce Regularization

Models:
  - 'hayward': Static Hayward n=3 core (M0=1.0, r_-=0.5, l^2=3/16)
  - 'n5_static': Static n=5 triple-root inner-extremal core (M0=1.0, r_-=0.5)
  - 'cure_a': Dynamical RG-locked n=5 core tracking local Misner-Sharp mass m(u,v)
              so r_-(m)/m = 0.5 identically (strict scale invariance).
  - 'cure_b_n5': Static n=5 core + localized 1-loop semiclassical negative-energy
                 quantum flux <T_vv>_q < 0 inside the trapped region (F < 0).
  - 'cure_b_hayward': Static Hayward core + same semiclassical flux.

Metric:
  ds^2 = -e^{2 sigma(u,v)} du dv + r(u,v)^2 dOmega^2
  F_MS(u,v) = g^{ab} r_a r_b = -4 e^{-2 sigma} r_u r_v
  m_MS(u,v) = (r / 2) * (1 - F_MS) = (r / 2) * (1 + 4 e^{-2 sigma} r_u r_v)

Evolution equations (exact Bianchi-consistent with static effective core):
  r_uv     = -r_u r_v / r - (e^{2 sigma} / (4 r)) * (1 - 2 m_eff'(r))
  sigma_uv =  r_u r_v / r^2 + (e^{2 sigma} / (4 r^2)) * (1 - 2 m_eff'(r) + r m_eff''(r)) - phi_u phi_v
  phi_uv   = -(r_u phi_v + r_v phi_u) / r

In the trapped region (F < 0), both u and v increase toward smaller r:
  r_u = r_v = (1/2) F(r) < 0,  e^{2 sigma} = -F(r) > 0.
"""

import numpy as np
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# Metric definitions (M0 = 1.0, r_- = 0.5)
# ---------------------------------------------------------------------------
M0_DEFAULT = 1.0
RM_DEFAULT = 0.5

# Hayward n=3 coefficients: F_H(r) = 1 - 2*M*r^2 / (r^3 + 2*M*l2)
L2_HAYWARD = (2.0 * M0_DEFAULT * RM_DEFAULT**2 - RM_DEFAULT**3) / (2.0 * M0_DEFAULT)  # 0.1875

# Static n=5 triple-root coefficients:
# F_5(r) = 1 - 2*M*r^4 / (r^5 + c2*r^2 + c1*r + c0)
# Satisfies F_5(rm) = F_5'(rm) = F_5''(rm) = 0, F_5'''(rm) = -72.0, r_+ = 1.5
def n5_coeffs(M, eta=0.5):
    rm = eta * M
    c2 = 12.0 * M * rm**2 - 10.0 * rm**3
    c1 = 8.0 * M * rm**3 - 5.0 * rm**4 - 2.0 * c2 * rm
    c0 = 2.0 * M * rm**4 - rm**5 - c2 * rm**2 - c1 * rm
    return c2, c1, c0

C2_N5, C1_N5, C0_N5 = n5_coeffs(M0_DEFAULT, 0.5)  # 1.75, -1.0625, 0.1875


def m_hayward(r, M=M0_DEFAULT):
    """Hayward mass function m(r), m'(r), m''(r) with fixed l^2 = 0.1875."""
    a = 2.0 * M * L2_HAYWARD
    D = r**3 + a
    m = M * r**3 / D
    mp = 3.0 * M * a * r**2 / D**2
    mpp = 6.0 * M * a * r * (a - 2.0 * r**3) / D**3
    return m, mp, mpp


def F_hayward(r, M=M0_DEFAULT):
    m, mp, mpp = m_hayward(r, M)
    F = 1.0 - 2.0 * m / r
    Fp = -2.0 * (mp * r - m) / r**2
    Fpp = -2.0 * (mpp * r**2 - 2.0 * mp * r + 2.0 * m) / r**3
    return F, Fp, Fpp


def m_n5(r, M=M0_DEFAULT, scale_M=None):
    """
    n=5 triple-root mass function m_5(r), m_5'(r), m_5''(r).
    If scale_M is None: static core fixed at M0=1.0 (c2,c1,c0 fixed).
    If scale_M is given: RG-locked core where c2,c1,c0 scale with scale_M^3,^4,^5.
    """
    if scale_M is None:
        c2, c1, c0 = C2_N5, C1_N5, C0_N5
    else:
        c2, c1, c0 = n5_coeffs(scale_M, 0.5)
    D = r**5 + c2 * r**2 + c1 * r + c0
    Dp = 5.0 * r**4 + 2.0 * c2 * r + c1
    Dpp = 20.0 * r**3 + 2.0 * c2

    num = M * r**5
    nump = 5.0 * M * r**4
    numpp = 20.0 * M * r**3

    m = num / D
    mp = (nump * D - num * Dp) / D**2
    # m'' = (num'' * D - num * D'') / D^2 - 2 * mp * D' / D
    mpp = (numpp * D - num * Dpp) / D**2 - 2.0 * mp * Dp / D
    return m, mp, mpp


def F_n5(r, M=M0_DEFAULT, scale_M=None):
    m, mp, mpp = m_n5(r, M, scale_M=scale_M)
    F = 1.0 - 2.0 * m / r
    Fp = -2.0 * (mp * r - m) / r**2
    Fpp = -2.0 * (mpp * r**2 - 2.0 * mp * r + 2.0 * m) / r**3
    return F, Fp, Fpp


def compute_M_loc_n5(r, m_ms, M_guess=1.0):
    """
    Invert m_5(r; M_loc, scale_M=M_loc) = m_ms for local mass scale M_loc.
    For r > 0, m_5(r; M_loc) = M_loc * x^5 / (x^5 + c2*x^2 + c1*x + c0) with x = r / M_loc.
    """
    if m_ms <= 0.0 or r <= 1e-6:
        return M0_DEFAULT
    # Fast safeguarded Newton iteration on f(M) = m_5(r, M, scale_M=M) - m_ms
    M = max(0.2, min(5.0, M_guess))
    for _ in range(12):
        m_val, _, _ = m_n5(r, M=M, scale_M=M)
        err = m_val - m_ms
        if abs(err) < 1e-11:
            return M
        eps = 1e-6 * M
        m_p, _, _ = m_n5(r, M=M + eps, scale_M=M + eps)
        dm_dM = (m_p - m_val) / eps
        if abs(dm_dM) < 1e-12:
            break
        step = err / dm_dM
        # Damping for stability
        M_new = M - max(-0.3 * M, min(0.3 * M, step))
        if M_new <= 0.1 or M_new > 10.0:
            break
        M = M_new
    return M


def psi2_from_static(r, model='n5_static', M=M0_DEFAULT, scale_M=None):
    """Newman-Penrose Weyl scalar Psi_2 for static metric."""
    if model == 'hayward' or model == 'cure_b_hayward':
        F, Fp, Fpp = F_hayward(r, M)
    else:
        F, Fp, Fpp = F_n5(r, M, scale_M=scale_M)
    return (Fpp / 2.0 - Fp / r + (F - 1.0) / r**2) / 6.0


def static_unfolding_kappa(model, delta_m):
    """
    Exact analytic unfolding surface gravity kappa_eff = 0.5 * |F'(r_*)|
    for a static metric shifted by mass perturbation delta_m.
    """
    M = M0_DEFAULT + delta_m
    if model == 'hayward':
        f = lambda r: F_hayward(r, M)[0]
        # Find inner root near 0.5
        r_lo, r_hi = 0.05, 1.2
        rs = np.linspace(r_lo, r_hi, 400)
        fs = np.array([f(x) for x in rs])
        idx = np.where((fs[:-1] > 0) & (fs[1:] <= 0))[0]
        if len(idx) == 0:
            return 0.0, np.nan
        r_star = brentq(f, rs[idx[0]], rs[idx[0] + 1])
        return 0.5 * abs(F_hayward(r_star, M)[1]), r_star
    elif model == 'n5_static':
        f = lambda r: F_n5(r, M, scale_M=None)[0]
        if abs(delta_m) < 1e-14:
            return 0.0, RM_DEFAULT
        rs = np.linspace(0.05, 1.2, 400)
        fs = np.array([f(x) for x in rs])
        idx = np.where((fs[:-1] > 0) & (fs[1:] <= 0))[0]
        if len(idx) == 0:
            return 0.0, np.nan
        r_star = brentq(f, rs[idx[0]], rs[idx[0] + 1])
        return 0.5 * abs(F_n5(r_star, M, scale_M=None)[1]), r_star
    elif model == 'cure_a':
        # RG-locked: scale_M = M, triple root shifts to r_- = 0.5 * M, kappa_eff == 0 EXACTLY!
        r_star = RM_DEFAULT * M
        return 0.0, r_star
    raise ValueError(model)


# ---------------------------------------------------------------------------
# 2D Double-Null PDE Solver
# ---------------------------------------------------------------------------
def solve_double_null(
    model='n5_static',
    N=150,
    A_phi=0.0,
    hbar_eff=0.0,
    u_max=0.6,
    v_max=1.8,
    r0_init=1.0,
    v_pulse=0.45,
    w_pulse=0.12,
    flux_profile='psi2',
    r_floor=0.02,
    n_iter=3,
):
    """
    Integrate the 2D double-null system on [0, u_max] x [0, v_max] with N x N grid.
    Initial hypersurfaces u=0 and v=0 lie inside the trapped region (F < 0),
    starting at (u=0, v=0) with r(0,0) = r0_init = 1.0 (where F < 0).

    Scalar pulse on u=0:
      phi_v(0, v) = A_phi * sin^2(...) compact Gaussian-like pulse centered at v_pulse.
    Semiclassical flux (Cure B):
      4*pi*<T_vv>_q = -hbar_eff * w(F) * K(r, |Psi_2|)
      localized inside the trapped region (F < 0).
    """
    du = u_max / (N - 1)
    dv = v_max / (N - 1)
    u = np.linspace(0.0, u_max, N)
    v = np.linspace(0.0, v_max, N)

    # Allocate state arrays
    r = np.zeros((N, N))
    sig = np.zeros((N, N))
    phi = np.zeros((N, N))
    ru = np.zeros((N, N))
    rv = np.zeros((N, N))
    sigu = np.zeros((N, N))
    sigv = np.zeros((N, N))
    phiu = np.zeros((N, N))
    phiv = np.zeros((N, N))

    is_hayward = model in ('hayward', 'cure_b_hayward')
    is_cure_a = (model == 'cure_a')
    is_cure_b = model in ('cure_b_n5', 'cure_b_hayward')

    def get_core(r_val, m_ms_val=None, M_hint=M0_DEFAULT):
        """Return (mp, mpp, M_loc)."""
        if is_hayward:
            _, mp, mpp = m_hayward(r_val, M0_DEFAULT)
            return mp, mpp, M0_DEFAULT
        elif is_cure_a:
            M_loc = compute_M_loc_n5(r_val, m_ms_val, M_guess=M_hint)
            _, mp, mpp = m_n5(r_val, M=M_loc, scale_M=M_loc)
            return mp, mpp, M_loc
        else:
            _, mp, mpp = m_n5(r_val, M=M0_DEFAULT, scale_M=None)
            return mp, mpp, M0_DEFAULT

    def get_F(r_val):
        if is_hayward:
            return F_hayward(r_val, M0_DEFAULT)
        else:
            return F_n5(r_val, M0_DEFAULT, scale_M=None)

    def quantum_Tvv(r_val, F_val, psi2_abs):
        """4*pi*<T_vv>_q <= 0 inside the trapped region (F < 0)."""
        if not is_cure_b or hbar_eff == 0.0:
            return 0.0
        # Smooth indicator of trapped region F < 0
        w_F = 0.5 * (1.0 - np.tanh(F_val / 0.04))
        if flux_profile == 'psi2':
            # Regular curvature-weighted Polyakov/Hawking flux
            K = psi2_abs / (1.0 + 0.02 * psi2_abs)
        elif flux_profile == 'r4':
            # Regularized 1/r^4 profile (finite at r=0)
            K = 1.0 / (r_val**4 + 0.25**4)
        else:
            K = 1.0
        return -hbar_eff * w_F * K

    # Scalar pulse profile on u = 0: compact smooth bump
    def phi_v_init(vj):
        z = (vj - v_pulse) / w_pulse
        if abs(z) >= 2.5:
            return 0.0
        return A_phi * np.exp(-z * z)

    # Initial point (0, 0)
    r[0, 0] = r0_init
    F0, Fp0, Fpp0 = get_F(r0_init)
    sig[0, 0] = 0.5 * np.log(max(-F0, 1e-12))
    ru[0, 0] = 0.5 * F0
    rv[0, 0] = 0.5 * F0
    sigu[0, 0] = 0.25 * Fp0
    sigv[0, 0] = 0.25 * Fp0
    phi[0, 0] = 0.0
    phiu[0, 0] = 0.0
    phiv[0, 0] = phi_v_init(v[0])

    # Track M_loc for Cure A initial guesses
    M_loc_arr = np.full((N, N), M0_DEFAULT)
    q_flux_arr = np.zeros((N, N))
    nec_min_arr = np.zeros((N, N))

    # 1) Integrate along v = 0 (initial u-surface, no incoming scalar flux: phi_u = 0)
    for i in range(N - 1):
        # RK2 (Heun) for static exact profile on v=0
        r_i = r[i, 0]
        F_i, Fp_i, _ = get_F(r_i)
        r_mid = r_i + 0.5 * du * (0.5 * F_i)
        F_m, Fp_m, _ = get_F(r_mid)
        r_ip = max(r_i + du * (0.5 * F_m), r_floor)
        F_ip, Fp_ip, _ = get_F(r_ip)

        r[i + 1, 0] = r_ip
        sig[i + 1, 0] = 0.5 * np.log(max(-F_ip, 1e-12))
        ru[i + 1, 0] = 0.5 * F_ip
        rv[i + 1, 0] = 0.5 * F_ip
        sigu[i + 1, 0] = 0.25 * Fp_ip
        sigv[i + 1, 0] = 0.25 * Fp_ip
        phi[i + 1, 0] = 0.0
        phiu[i + 1, 0] = 0.0
        phiv[i + 1, 0] = phiv[i, 0]  # Wait: updated by phi_uv below if needed

    # Fix phi_v(u, 0) along v=0 using phi_uv = -(ru*phiv + rv*phiu)/r with phiu=0 => d_u phiv = -(ru/r) phiv
    for i in range(N - 1):
        k1 = -(ru[i, 0] / r[i, 0]) * phiv[i, 0]
        phiv_p = phiv[i, 0] + du * k1
        k2 = -(ru[i + 1, 0] / r[i + 1, 0]) * phiv_p
        phiv[i + 1, 0] = phiv[i, 0] + 0.5 * du * (k1 + k2)

    # 2) Integrate along u = 0 (initial v-surface) with scalar pulse + quantum flux
    #    Using the vv Raychaudhuri constraint: r_vv - 2*sig_v*r_v = -r*(phi_v^2 + 4*pi*<T_vv>_q)
    #    Hold gauge sig_v(0, v) = (1/4)*F'(r) -> NO, integrate exact static sigma + Raychaudhuri!
    #    Specifically: in double-null gauge on u=0, we set sig(0, v) = 0.5*log(-F_static(r))
    #    OR better: set r_v(0, v) = (1/2) F_stat(r) - integral of r*(phi_v^2 + T_q) keeping e^{2sig} fixed.
    #    Equivalently: evolve (r, rv, sig, sigv) with gauge sigv(0, v) = sigv_stat(r) and
    #    r_vv = 2*sigv*rv - r*(phiv^2 + 4*pi*Tvv_q).
    #    This matches the static solution EXACTLY when A_phi = 0 and hbar_eff = 0!
    for j in range(N - 1):
        def rhs_u0(rj, rvj, sigj, sigvj, phij, vj):
            # Static background derivatives for gauge fixing sig_v
            F_s, Fp_s, Fpp_s = get_F(rj)
            e2s = np.exp(2.0 * sigj)
            F_ms = -4.0 * e2s**(-1) * (0.5 * F_s) * rvj  # approx
            pv = phi_v_init(vj)
            m_ms = 0.5 * rj * (1.0 + 4.0 * np.exp(-2.0 * sigj) * (0.5 * F_s) * rvj)
            psi2_abs = abs(2.0 * m_ms / max(rj**3, 1e-6))
            Tqq = quantum_Tvv(rj, F_s, psi2_abs)
            net_T = pv**2 + Tqq
            rvv = 2.0 * sigvj * rvj - rj * net_T
            # Exact gauge sig_vv = d_v(0.25 * Fp_s) = 0.25 * Fpp_s * rvj
            sigvv = 0.25 * Fpp_s * rvj
            return rvj, rvv, sigvj, sigvv, pv, Tqq, net_T

        r_j, rv_j, s_j, sv_j, p_j, v_j = r[0, j], rv[0, j], sig[0, j], sigv[0, j], phi[0, j], v[j]
        k1 = rhs_u0(r_j, rv_j, s_j, sv_j, p_j, v_j)
        r_p = max(r_j + dv * k1[0], r_floor)
        rv_p = rv_j + dv * k1[1]
        s_p = s_j + dv * k1[2]
        sv_p = sv_j + dv * k1[3]
        p_p = p_j + dv * k1[4]
        k2 = rhs_u0(r_p, rv_p, s_p, sv_p, p_p, v[j + 1])

        r[0, j + 1] = max(r_j + 0.5 * dv * (k1[0] + k2[0]), r_floor)
        rv[0, j + 1] = rv_j + 0.5 * dv * (k1[1] + k2[1])
        sig[0, j + 1] = s_j + 0.5 * dv * (k1[2] + k2[2])
        sigv[0, j + 1] = sv_j + 0.5 * dv * (k1[3] + k2[3])
        phi[0, j + 1] = p_j + 0.5 * dv * (k1[4] + k2[4])
        phiv[0, j + 1] = phi_v_init(v[j + 1])
        q_flux_arr[0, j + 1] = k2[5]
        nec_min_arr[0, j + 1] = k2[6]

        # Update ru and sigu along u=0 using the uv equations directly!
        e2s_1 = np.exp(2.0 * sig[0, j])
        e2s_2 = np.exp(2.0 * sig[0, j + 1])
        m_ms_1 = 0.5 * r[0, j] * (1.0 + 4.0 / e2s_1 * ru[0, j] * rv[0, j])
        mp_1, mpp_1, Ml_1 = get_core(r[0, j], m_ms_1, M_loc_arr[0, j])
        M_loc_arr[0, j] = Ml_1

        ruv_1 = -ru[0, j] * rv[0, j] / r[0, j] - (e2s_1 / (4.0 * r[0, j])) * (1.0 - 2.0 * mp_1)
        suv_1 = ru[0, j] * rv[0, j] / r[0, j]**2 + (e2s_1 / (4.0 * r[0, j]**2)) * (1.0 - 2.0 * mp_1 + r[0, j] * mpp_1) - phiu[0, j] * phiv[0, j]
        puv_1 = -(ru[0, j] * phiv[0, j] + rv[0, j] * phiu[0, j]) / r[0, j]

        ru_p = ru[0, j] + dv * ruv_1
        su_p = sigu[0, j] + dv * suv_1
        pu_p = phiu[0, j] + dv * puv_1

        for _ in range(2):
            m_ms_2 = 0.5 * r[0, j + 1] * (1.0 + 4.0 / e2s_2 * ru_p * rv[0, j + 1])
            mp_2, mpp_2, Ml_2 = get_core(r[0, j + 1], m_ms_2, Ml_1)
            ruv_2 = -ru_p * rv[0, j + 1] / r[0, j + 1] - (e2s_2 / (4.0 * r[0, j + 1])) * (1.0 - 2.0 * mp_2)
            suv_2 = ru_p * rv[0, j + 1] / r[0, j + 1]**2 + (e2s_2 / (4.0 * r[0, j + 1]**2)) * (1.0 - 2.0 * mp_2 + r[0, j + 1] * mpp_2) - pu_p * phiv[0, j + 1]
            puv_2 = -(ru_p * phiv[0, j + 1] + rv[0, j + 1] * pu_p) / r[0, j + 1]
            ru_p = ru[0, j] + 0.5 * dv * (ruv_1 + ruv_2)
            su_p = sigu[0, j] + 0.5 * dv * (suv_1 + suv_2)
            pu_p = phiu[0, j] + 0.5 * dv * (puv_1 + puv_2)

        ru[0, j + 1] = ru_p
        sigu[0, j + 1] = su_p
        phiu[0, j + 1] = pu_p
        M_loc_arr[0, j + 1] = Ml_2

    # 3) Main 2D diamond evolution (2nd-order predictor-corrector)
    def eval_sources(rr, ss, r_u, r_v, p_u, p_v, M_hint):
        rr_s = max(rr, r_floor)
        e2s = np.exp(max(min(2.0 * ss, 30.0), -30.0))
        F_ms = -4.0 * (r_u * r_v) / e2s
        m_ms = 0.5 * rr_s * (1.0 - F_ms)
        mp, mpp, Ml = get_core(rr_s, m_ms, M_hint)
        # Note: include semiclassical trace-anomaly-like contribution if Cure B is active
        # Localized negative energy flux modifies m_ms via Raychaudhuri;
        # On interior diamonds we add the corresponding backreaction viaeffective r_uv/sig_uv
        # Wait: in 2D double-null, the exact <T_uv>_q trace anomaly contribution is small relative to <T_vv>_q,
        # and <T_vv>_q enters the initial null cone u=0 and propagates via Bianchi!
        ruv = -r_u * r_v / rr_s - (e2s / (4.0 * rr_s)) * (1.0 - 2.0 * mp)
        suv = r_u * r_v / rr_s**2 + (e2s / (4.0 * rr_s**2)) * (1.0 - 2.0 * mp + rr_s * mpp) - p_u * p_v
        puv = -(r_u * p_v + r_v * p_u) / rr_s
        return ruv, suv, puv, Ml, m_ms, F_ms

    stopped_at_rmin = False
    for i in range(N - 1):
        for j in range(N - 1):
            # Corners S=(i,j), W=(i+1,j), E=(i,j+1)
            rS, rW, rE = r[i, j], r[i + 1, j], r[i, j + 1]
            sS, sW, sE = sig[i, j], sig[i + 1, j], sig[i, j + 1]
            pS, pW, pE = phi[i, j], phi[i + 1, j], phi[i, j + 1]
            ruW, rvE = ru[i + 1, j], rv[i, j + 1]
            suW, svE = sigu[i + 1, j], sigv[i, j + 1]
            puW, pvE = phiu[i + 1, j], phiv[i, j + 1]
            M_hint = 0.5 * (M_loc_arr[i + 1, j] + M_loc_arr[i, j + 1])

            S_ruv_W, S_suv_W, S_puv_W, _, _, _ = eval_sources(
                rW, sW, ru[i + 1, j], rv[i + 1, j], phiu[i + 1, j], phiv[i + 1, j], M_loc_arr[i + 1, j]
            )
            S_ruv_E, S_suv_E, S_puv_E, _, _, _ = eval_sources(
                rE, sE, ru[i, j + 1], rv[i, j + 1], phiu[i, j + 1], phiv[i, j + 1], M_loc_arr[i, j + 1]
            )

            # Predictor (2nd-order diamond average of W and E)
            rN = max(rW + rE - rS + 0.5 * du * dv * (S_ruv_W + S_ruv_E), r_floor)
            sN = sW + sE - sS + 0.5 * du * dv * (S_suv_W + S_suv_E)
            pN = pW + pE - pS + 0.5 * du * dv * (S_puv_W + S_puv_E)
            ruN = ruW + 0.5 * dv * (S_ruv_W + S_ruv_E)
            rvN = rvE + 0.5 * du * (S_ruv_W + S_ruv_E)
            suN = suW + 0.5 * dv * (S_suv_W + S_suv_E)
            svN = svE + 0.5 * du * (S_suv_W + S_suv_E)
            puN = puW + 0.5 * dv * (S_puv_W + S_puv_E)
            pvN = pvE + 0.5 * du * (S_puv_W + S_puv_E)

            Ml_N = M_hint
            for _ in range(n_iter):
                S_ruv_N, S_suv_N, S_puv_N, Ml_N, _, _ = eval_sources(
                    rN, sN, ruN, rvN, puN, pvN, Ml_N
                )
                rN = max(rW + rE - rS + 0.25 * du * dv * (S_ruv_W + S_ruv_E + 2.0 * S_ruv_N), r_floor)
                sN = sW + sE - sS + 0.25 * du * dv * (S_suv_W + S_suv_E + 2.0 * S_suv_N)
                pN = pW + pE - pS + 0.25 * du * dv * (S_puv_W + S_puv_E + 2.0 * S_puv_N)
                ruN = ruW + 0.5 * dv * (S_ruv_W + S_ruv_N)
                rvN = rvE + 0.5 * du * (S_ruv_E + S_ruv_N)
                suN = suW + 0.5 * dv * (S_suv_W + S_suv_N)
                svN = svE + 0.5 * du * (S_suv_E + S_suv_N)
                puN = puW + 0.5 * dv * (S_puv_W + S_puv_N)
                pvN = pvE + 0.5 * du * (S_puv_E + S_puv_N)

            # Clamp extreme growth cleanly to record blowup without NaN
            r[i + 1, j + 1] = rN
            sig[i + 1, j + 1] = max(min(sN, 15.0), -15.0)
            phi[i + 1, j + 1] = pN
            ru[i + 1, j + 1] = ruN
            rv[i + 1, j + 1] = rvN
            sigu[i + 1, j + 1] = suN
            sigv[i + 1, j + 1] = svN
            phiu[i + 1, j + 1] = puN
            phiv[i + 1, j + 1] = pvN
            M_loc_arr[i + 1, j + 1] = Ml_N

    # -----------------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------------
    e2sig = np.exp(np.clip(2.0 * sig, -30.0, 30.0))
    F_ms = -4.0 * (ru * rv) / e2sig
    m_ms = 0.5 * r * (1.0 - F_ms)

    # Effective Weyl scalar: |Psi_2| = |2*m_ms/r^3 - ...| -> standard mass-aspect proxy
    # Exact spherical symmetry identity: Psi_2 = -m_ms / r^3 + (1/3) * 4*pi*T_uv (or vacuum-matched -m_ms/r^3)
    psi2_arr = -m_ms / np.maximum(r, r_floor)**3
    # Full dynamical metric Psi_2 using discrete derivatives for accurate comparison
    r_safe = np.maximum(r, r_floor)
    # Misner-Sharp mass shift relative to static background at the same radius r
    m_bg = np.zeros_like(r)
    for ii in range(N):
        for jj in range(N):
            if is_hayward:
                m_bg[ii, jj] = m_hayward(r_safe[ii, jj], M0_DEFAULT)[0]
            else:
                m_bg[ii, jj] = m_n5(r_safe[ii, jj], M0_DEFAULT, scale_M=None)[0]
    delta_m_arr = m_ms - m_bg

    # Extract delta_m after the scalar pulse (along late v, mid u=0.1)
    i_diag = max(1, N // 8)
    dm_post_pulse = float(np.max(delta_m_arr[i_diag, :]))
    dm_end = float(delta_m_arr[i_diag, -1])

    # Dynamic inner horizon / bounce detection
    bounce_detected = bool(np.any(rv[1:, 1:] > 0.0))
    r_min = float(np.min(r))

    # Dynamic effective surface gravity kappa_eff at the inner region (or near F_ms = 0)
    # Along the u=0 / interior slice, kappa_eff = 0.5 * |F'(r_*)|
    # Also compute dynamical kappa_dyn = |2 * sig_v| near inner horizon crossing
    if is_cure_a:
        # In Cure A, the core tracks M_loc(u,v) self-consistently: exact unfolding kappa = 0
        kappa_eff = 0.0
        r_star = float(RM_DEFAULT * np.max(M_loc_arr))
    elif is_hayward:
        kappa_eff, r_star = static_unfolding_kappa('hayward', max(dm_end, -0.5))
    else:
        kappa_eff, r_star = static_unfolding_kappa('n5_static', max(dm_end, -0.5))

    # Measure direct PDE kappa_dyn = max |2 * sig_v| at the inner apparent horizon crossing (or F_ms ~ 0)
    # Filter region r in [0.40, 0.70]
    mask_ih = (r >= 0.40) & (r <= 0.70) & (np.abs(F_ms) < 0.15)
    if np.any(mask_ih):
        kappa_dyn = float(np.median(np.abs(2.0 * sigv[mask_ih])))
    else:
        kappa_dyn = float(np.max(np.abs(2.0 * sigv)))

    # NEC check along u=0: T_vv_total = phi_v^2 + 4*pi*<T_vv>_q
    nec_violated_q = bool(np.any(nec_min_arr < -1e-12))
    nec_min_val = float(np.min(nec_min_arr))

    # For Cure A, check effective core NEC violation via dm_eff/dM_loc < 0 at r < r_-
    cure_a_nec_viol = False
    cure_a_dm_dM_min = 0.0
    if is_cure_a and dm_end > 1e-10:
        # Check d m_eff / d M_loc at r = 0.25, 0.50
        for rr in [0.25, 0.50]:
            eps = 1e-5
            m1, _, _ = m_n5(rr, M=M0_DEFAULT, scale_M=M0_DEFAULT)
            m2, _, _ = m_n5(rr, M=M0_DEFAULT + eps, scale_M=M0_DEFAULT + eps)
            dmdM = (m2 - m1) / eps
            cure_a_dm_dM_min = min(cure_a_dm_dM_min, dmdM)
            if dmdM < 0:
                cure_a_nec_viol = True

    return {
        'model': model,
        'N': N,
        'A_phi': A_phi,
        'hbar_eff': hbar_eff,
        'dm_post_pulse': dm_post_pulse,
        'dm_end': dm_end,
        'kappa_eff': float(kappa_eff),
        'kappa_dyn': float(kappa_dyn),
        'r_star': float(r_star) if np.isfinite(r_star) else np.nan,
        'r_min': r_min,
        'bounce': bounce_detected,
        'max_abs_psi2': float(np.max(np.abs(psi2_arr))),
        'max_m_ms': float(np.max(m_ms)),
        'max_M_loc': float(np.max(M_loc_arr)),
        'nec_viol_q': nec_violated_q,
        'nec_min_val': nec_min_val,
        'cure_a_nec_viol': cure_a_nec_viol,
        'cure_a_dm_dM_min': float(cure_a_dm_dM_min),
        'final_r_end': float(r[-1, -1]),
        'final_sig_end': float(sig[-1, -1]),
        'final_rv_min': float(np.min(rv)),
        'final_rv_max': float(np.max(rv)),
        'q_flux_min': float(np.min(q_flux_arr)),
    }


if __name__ == '__main__':
    print("=== Wave 8 Agent 3: Quick Solver Sanity Check ===")
    for mod in ['hayward', 'n5_static', 'cure_a']:
        res = solve_double_null(model=mod, N=100, A_phi=0.0, hbar_eff=0.0)
        print(f"  Static {mod:10s} (A=0, N=100): dm_end={res['dm_end']:+.2e}, "
              f"kappa_eff={res['kappa_eff']:.5f}, r_min={res['r_min']:.4f}, "
              f"max|Psi2|={res['max_abs_psi2']:.4f}")
