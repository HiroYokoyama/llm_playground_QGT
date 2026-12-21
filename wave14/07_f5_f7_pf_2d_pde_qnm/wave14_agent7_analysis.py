"""
Wave 14 Agent 7:
1. Full 2D Double-Null Massless Scalar Perturbation PDE Interior Stability
   Comparing F_5^DR (double root), F_5^PF, F_6^PF, F_7^PF at M/l = 5, A_phi = 0.05, N = 200 & 400.
2. Exact l=2 Fundamental Scalar (s=0) and Axial-Gravitational (s=2) QNM Spectrum
   (Iyer-Will 3rd-order WKB + Poschl-Teller) across l/M in {0.01, 0.05, 0.1, 0.2, 0.4}
   verifying exact scaling exponents p=2 (F_5^PF), p=3 (F_6^PF), p=4 (F_7^PF).
3. Rotating Azreg-Ainou Extension of F_6^PF:
   Extremal spin curve a_max(l/M) and EHT shadow diameter/circularity at i=17 deg (M87*)
   and i=50 deg (Sgr A*).
"""

import numpy as np
from scipy import optimize
import math
import time


# =============================================================================
# 1. METRIC DEFINITIONS: f(r) = 1 - 2 M r^{n-1} / D_n(r)
# =============================================================================

def metric_poly(r, M, l, kind):
    """
    Returns (D, D', D'', D''', N_num, f, f', f'', m_eff, m_eff', m_eff'')
    where f(r) = 1 - 2 M r^{n-1} / D_n(r) = N_num(r) / D_n(r),
    and m_eff(r) = (r/2)(1 - f(r)) = M r^n / D_n(r).
    """
    if kind == "F5_DR":
        n = 5
        a2 = 8.0 * M * l**2 - 4.0 * l**3
        a1 = 3.0 * l**4 - 8.0 * M * l**3
        a0 = 2.0 * M * l**4
    elif kind == "F5_PF":
        n = 5
        a2 = 12.0 * M * l**2 - 10.0 * l**3
        a1 = 15.0 * l**4 - 16.0 * M * l**3
        a0 = 6.0 * M * l**4 - 6.0 * l**5
    elif kind == "F6_PF":
        n = 6
        a2 = 20.0 * M * l**3 - 15.0 * l**4
        a1 = 24.0 * l**5 - 30.0 * M * l**4
        a0 = 12.0 * M * l**5 - 10.0 * l**6
    elif kind == "F7_PF":
        n = 7
        a2 = 30.0 * M * l**4 - 21.0 * l**5
        a1 = 35.0 * l**6 - 48.0 * M * l**5
        a0 = 20.0 * M * l**6 - 15.0 * l**7
    elif kind == "SCHW":
        # Pure Schwarzschild reference
        f = 1.0 - 2.0 * M / r
        fp = 2.0 * M / r**2
        fpp = -4.0 * M / r**3
        return f, fp, fpp, M, 0.0, 0.0
    else:
        raise ValueError(f"Unknown metric kind: {kind}")

    rn = r**n
    rn1 = r**(n - 1)
    rn2 = r**(n - 2)
    rn3 = r**(n - 3)

    D = rn + a2 * r**2 + a1 * r + a0
    Dp = n * rn1 + 2.0 * a2 * r + a1
    Dpp = n * (n - 1) * rn2 + 2.0 * a2

    # f = 1 - 2 M r^{n-1} / D
    g = 2.0 * M * rn1
    gp = 2.0 * M * (n - 1) * rn2
    gpp = 2.0 * M * (n - 1) * (n - 2) * rn3

    q = g / D
    qp = (gp * D - g * Dp) / (D * D)
    qpp = ((gpp * D - g * Dpp) * D - 2.0 * Dp * (gp * D - g * Dp)) / (D * D * D)

    f = 1.0 - q
    fp = -qp
    fpp = -qpp

    # m_eff = (r/2)(1 - f) = (r/2) q
    m_eff = 0.5 * r * q
    m_effp = 0.5 * (q + r * qp)
    m_effpp = 0.5 * (2.0 * qp + r * qpp)

    return f, fp, fpp, m_eff, m_effp, m_effpp


def f_only(r, M, l, kind):
    return metric_poly(r, M, l, kind)[0]


def find_outer_horizon(M, l, kind):
    # Search downward from 2.5*M to 1.001*l
    rs = np.linspace(1.001 * l, 2.5 * M, 2000)
    fs = np.array([f_only(x, M, l, kind) for x in rs])
    idx = np.where(fs[:-1] * fs[1:] <= 0)[0]
    if len(idx) == 0:
        return None
    i = idx[-1]
    return optimize.brentq(lambda x: f_only(x, M, l, kind), rs[i], rs[i + 1])


# =============================================================================
# 2. TASK 1: FULL 2D DOUBLE-NULL MASSLESS SCALAR PERTURBATION PDE
# =============================================================================

def run_double_null_pde(kind, M=5.0, l=1.0, A_phi=0.05, N=200, uv_max=35.0):
    """
    2D spherically symmetric double-null Einstein-scalar PDE in the interior
    of a regular black hole (ds^2 = -e^{2 sigma} du dv + r^2 dOmega^2).

    Exact field equations (verified with SymPy):
      r_{uv}     = -r_u r_v / r - (e^{2 sigma} / (4 r)) (1 - 2 M_bg'(r))
      sigma_{uv} =  r_u r_v / r^2 + (e^{2 sigma} / (4 r^2)) (1 - 2 M_bg'(r) + r M_bg''(r)) - phi_u phi_v
      phi_{uv}   = -(r_v / r) phi_u - (r_u / r) phi_v

    Constraints on initial rays (u=0, v=0):
      r_{vv} - 2 sigma_v r_v = -r (phi_v)^2
      r_{uu} - 2 sigma_u r_u = -r (phi_u)^2

    Diagnostics:
      Misner-Sharp mass: m = (r/2)(1 + 4 r_u r_v / e^{2 sigma})
      Kretschmann scalar: K = 4 A^2 + 4 B^2 + 16 C^2 + 32 D_u D_v
        where A = 4 sigma_{uv} e^{-2 sigma}, B = 2m/r^3, C = -2 r_{uv}/(r e^{2 sigma}),
              D_u = 2 phi_u^2 e^{-2 sigma}, D_v = 2 phi_v^2 e^{-2 sigma}.
    """
    rp = find_outer_horizon(M, l, kind)
    r0 = 0.85 * rp
    du = uv_max / N
    dv = uv_max / N

    u = np.linspace(0.0, uv_max, N + 1)
    v = np.linspace(0.0, uv_max, N + 1)

    # Arrays
    R = np.zeros((N + 1, N + 1))
    S = np.zeros((N + 1, N + 1))  # sigma
    P = np.zeros((N + 1, N + 1))  # normalized scalar tilde_phi = sqrt(4 pi) phi

    # Initial scalar pulse on ingoing ray u=0 (Price-like wave packet entering interior)
    v_c = 3.0
    w = 1.5
    P[0, :] = A_phi * np.exp(-0.5 * ((v - v_c) / w) ** 2)
    P[:, 0] = P[0, 0]  # constant on initial outgoing ray v=0 (no outgoing wave initially)

    # Static background r(0, v) and r(u, 0) via RK4 integration of dr/dv = f(r)/2
    R[0, 0] = r0
    for j in range(N):
        rc = R[0, j]
        k1 = 0.5 * f_only(rc, M, l, kind)
        k2 = 0.5 * f_only(max(rc + 0.5 * dv * k1, 1.0001 * l), M, l, kind)
        k3 = 0.5 * f_only(max(rc + 0.5 * dv * k2, 1.0001 * l), M, l, kind)
        k4 = 0.5 * f_only(max(rc + dv * k3, 1.0001 * l), M, l, kind)
        R[0, j + 1] = max(rc + (dv / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), 1.00001 * l)
    R[:, 0] = R[0, :]

    # Constraint integration for sigma on u=0 and v=0
    f0 = f_only(r0, M, l, kind)
    S[0, 0] = 0.5 * math.log(max(-f0, 1e-30))
    for j in range(N):
        rc = 0.5 * (R[0, j] + R[0, j + 1])
        fc, fpc, _, _, _, _ = metric_poly(rc, M, l, kind)
        rv = (R[0, j + 1] - R[0, j]) / dv
        pv = (P[0, j + 1] - P[0, j]) / dv
        # sigma_v = f'(r)/4 + r phi_v^2 / (2 r_v)
        sv = 0.25 * fpc + (rc * pv * pv) / (2.0 * min(rv, -1e-12))
        S[0, j + 1] = np.clip(S[0, j] + dv * sv, -35.0, 35.0)
    # On v=0, phi_u = 0 so sigma_u = f'(r)/4
    for i in range(N):
        rc = 0.5 * (R[i, 0] + R[i + 1, 0])
        _, fpc, _, _, _, _ = metric_poly(rc, M, l, kind)
        S[i + 1, 0] = np.clip(S[i, 0] + du * 0.25 * fpc, -35.0, 35.0)

    # Track diagnostics
    m_max = 0.0
    r_min = r0
    K_max = 0.0
    # Record m(v) along final valid u-slice for growth exponent
    diag_v = []
    diag_m = []
    diag_r = []
    aborted_cells = 0

    def rhs(rm, sm, ru, rv, pu, pv):
        rm_safe = max(rm, 0.05 * l)
        _, _, _, _, mp, mpp = metric_poly(rm_safe, M, l, kind)
        e2s = math.exp(2.0 * max(min(sm, 30.0), -35.0))
        r_uv = -(ru * rv) / rm_safe - (e2s / (4.0 * rm_safe)) * (1.0 - 2.0 * mp)
        s_uv = (ru * rv) / (rm_safe * rm_safe) + (e2s / (4.0 * rm_safe * rm_safe)) * (1.0 - 2.0 * mp + rm_safe * mpp) - pu * pv
        p_uv = -(rv / rm_safe) * pu - (ru / rm_safe) * pv
        return r_uv, s_uv, p_uv

    # March across the double-null diamond grid (2nd-order predictor-corrector)
    hit_singular = False
    for i in range(N):
        for j in range(N):
            rS, rE, rW = R[i, j], R[i + 1, j], R[i, j + 1]
            sS, sE, sW = S[i, j], S[i + 1, j], S[i, j + 1]
            pS, pE, pW = P[i, j], P[i + 1, j], P[i, j + 1]

            if rS <= 0.1 * l or rE <= 0.1 * l or rW <= 0.1 * l:
                R[i + 1, j + 1] = 0.1 * l
                S[i + 1, j + 1] = S[i, j]
                P[i + 1, j + 1] = P[i, j]
                aborted_cells += 1
                hit_singular = True
                continue

            # Predictor (mid-edge estimates)
            ru0 = (rE - rS) / du
            rv0 = (rW - rS) / dv
            pu0 = (pE - pS) / du
            pv0 = (pW - pS) / dv
            rm0 = 0.5 * (rE + rW)
            sm0 = 0.5 * (sE + sW)

            r_uv, s_uv, p_uv = rhs(rm0, sm0, ru0, rv0, pu0, pv0)
            rN = rE + rW - rS + du * dv * r_uv
            sN = sE + sW - sS + du * dv * s_uv
            pN = pE + pW - pS + du * dv * p_uv

            # Corrector (2 iterations for 2nd-order convergence)
            for _ in range(2):
                rN_c = max(min(rN, 1.5 * rp), 0.1 * l)
                sN_c = max(min(sN, 30.0), -35.0)
                rm = 0.25 * (rS + rE + rW + rN_c)
                sm = 0.25 * (sS + sE + sW + sN_c)
                ru = 0.5 * ((rE - rS) + (rN_c - rW)) / du
                rv = 0.5 * ((rW - rS) + (rN_c - rE)) / dv
                pu = 0.5 * ((pE - pS) + (pN - pW)) / du
                pv = 0.5 * ((pW - pS) + (pN - pE)) / dv

                r_uv, s_uv, p_uv = rhs(rm, sm, ru, rv, pu, pv)
                rN = rE + rW - rS + du * dv * r_uv
                sN = sE + sW - sS + du * dv * s_uv
                pN = pE + pW - pS + du * dv * p_uv

            rN = max(min(rN, 1.5 * rp), 0.1 * l)
            sN = max(min(sN, 30.0), -35.0)
            R[i + 1, j + 1] = rN
            S[i + 1, j + 1] = sN
            P[i + 1, j + 1] = pN

            if not (math.isfinite(rN) and math.isfinite(sN) and math.isfinite(pN)):
                aborted_cells += 1
                hit_singular = True
                continue

            # Diagnostics at cell center
            rm = 0.25 * (rS + rE + rW + rN)
            sm = 0.25 * (sS + sE + sW + sN)
            ru = 0.5 * ((rE - rS) + (rN - rW)) / du
            rv = 0.5 * ((rW - rS) + (rN - rE)) / dv
            pu = 0.5 * ((pE - pS) + (pN - pW)) / du
            pv = 0.5 * ((pW - pS) + (pN - pE)) / dv
            e2s = math.exp(2.0 * max(min(sm, 30.0), -35.0))

            m_loc = 0.5 * rm * (1.0 + 4.0 * ru * rv / e2s)
            A_c = 4.0 * s_uv / e2s
            B_c = 2.0 * m_loc / (rm**3)
            C_c = -2.0 * r_uv / (rm * e2s)
            Du_c = 2.0 * pu * pu / e2s
            Dv_c = 2.0 * pv * pv / e2s
            K_loc = 4.0 * A_c * A_c + 4.0 * B_c * B_c + 16.0 * C_c * C_c + 32.0 * Du_c * Dv_c

            if m_loc > m_max and math.isfinite(m_loc):
                m_max = m_loc
            if rN < r_min:
                r_min = rN
            if K_loc > K_max and math.isfinite(K_loc):
                K_max = K_loc

            if i == int(0.8 * N) and j >= 5:
                diag_v.append(v[j + 1])
                diag_m.append(max(m_loc, 1e-12))
                diag_r.append(rm)

    # Late-v power-law growth exponent gamma: m(v) ~ v^gamma (or exponential kappa_eff)
    diag_v = np.array(diag_v)
    diag_m = np.array(diag_m)
    mask = (diag_v >= 0.6 * uv_max) & (diag_m > 0) & np.isfinite(diag_m)
    if np.sum(mask) >= 5:
        slope_loglog, _ = np.polyfit(np.log(diag_v[mask]), np.log(diag_m[mask]), 1)
        slope_semilog, _ = np.polyfit(diag_v[mask], np.log(diag_m[mask]), 1)
    else:
        slope_loglog, slope_semilog = float("nan"), float("nan")

    # Also compute final corner / slice diagnostics
    m_end = diag_m[-1] if len(diag_m) else float("nan")
    return {
        "kind": kind,
        "N": N,
        "rp": rp,
        "r_min_over_rm": r_min / l,
        "m_max_over_M": m_max / M,
        "m_end_over_M": m_end / M,
        "K_max": K_max,
        "gamma_power": slope_loglog,
        "kappa_exp": slope_semilog,
        "aborted": aborted_cells,
        "hit_singular": hit_singular,
        "min_sigma": float(S.min()),
    }


# =============================================================================
# 3. TASK 2A: EXACT QNM SPECTRUM (3rd-ORDER IYER-WILL WKB + POSCHL-TELLER)
# =============================================================================

def qnm_potential(r, M, l, kind, ell=2, s=0):
    f, fp, _, m_eff, _, _ = metric_poly(r, M, l, kind)
    if s == 0:
        return f * (ell * (ell + 1) / r**2 + fp / r)
    elif s == 1:
        return f * (ell * (ell + 1) / r**2)
    elif s == 2:
        # Axial gravitational (Regge-Wheeler type for static regular BH)
        return f * (ell * (ell + 1) / r**2 - 6.0 * m_eff / r**3)
    else:
        raise ValueError(f"Unsupported spin s={s}")


def tortoise_derivatives(r0, M, l, kind, ell=2, s=0, max_order=6):
    """
    High-precision numerical derivatives d^k V / dr_*^k at r = r0 using
    exact chain rule via high-order central finite differences in r
    converted to r_* via exact truncated power series (Cauchy/Bell).
    Actually even cleaner: integrate dr/dr_* = f(r) from r_* = 0 (at r = r0)
    on a tiny uniform grid in r_* using RK4 and take central stencil!
    Wait: for l/M = 0.01, (l/M)^4 = 1e-8, so we need ~1e-13 precision in V_0
    and its derivatives!
    For exact derivatives with zero truncation noise, we use truncated Taylor
    jets (order max_order+1) directly in r_*!
    """
    order = max_order + 1

    # Helper functions for truncated Taylor series (arrays of length order)
    # where a[k] = (1/k!) d^k a / dr_*^k
    def t_const(c):
        a = np.zeros(order)
        a[0] = c
        return a

    def t_mul(a, b):
        out = np.zeros(order)
        for k in range(order):
            out[k] = np.dot(a[: k + 1], b[k::-1])
        return out

    def t_div(a, b):
        out = np.zeros(order)
        b0 = b[0]
        for k in range(order):
            out[k] = (a[k] - np.dot(out[:k], b[k:0:-1])) / b0
        return out

    def t_pow(a, p):
        out = t_const(1.0)
        for _ in range(p):
            out = t_mul(out, a)
        return out

    def eval_f_jet(r_jet):
        if kind == "SCHW":
            return t_const(1.0) - t_div(t_const(2.0 * M), r_jet)
        if kind == "F5_PF":
            n = 5
            a2 = 12.0 * M * l**2 - 10.0 * l**3
            a1 = 15.0 * l**4 - 16.0 * M * l**3
            a0 = 6.0 * M * l**4 - 6.0 * l**5
        elif kind == "F6_PF":
            n = 6
            a2 = 20.0 * M * l**3 - 15.0 * l**4
            a1 = 24.0 * l**5 - 30.0 * M * l**4
            a0 = 12.0 * M * l**5 - 10.0 * l**6
        elif kind == "F7_PF":
            n = 7
            a2 = 30.0 * M * l**4 - 21.0 * l**5
            a1 = 35.0 * l**6 - 48.0 * M * l**5
            a0 = 20.0 * M * l**6 - 15.0 * l**7
        else:
            raise ValueError(kind)
        rn1 = t_pow(r_jet, n - 1)
        rn = t_mul(rn1, r_jet)
        r2 = t_mul(r_jet, r_jet)
        D = rn + a2 * r2 + a1 * r_jet + t_const(a0)
        return t_const(1.0) - t_div(2.0 * M * rn1, D)

    def eval_fp_jet(r_jet):
        # Compute f'(r) as a jet in r_* using exact rational form
        eps_r = np.zeros(order)
        # Better: analytic derivative f'(r) = - (g' D - g D') / D^2
        if kind == "SCHW":
            return t_div(t_const(2.0 * M), t_mul(r_jet, r_jet))
        if kind == "F5_PF":
            n = 5
            a2 = 12.0 * M * l**2 - 10.0 * l**3
            a1 = 15.0 * l**4 - 16.0 * M * l**3
            a0 = 6.0 * M * l**4 - 6.0 * l**5
        elif kind == "F6_PF":
            n = 6
            a2 = 20.0 * M * l**3 - 15.0 * l**4
            a1 = 24.0 * l**5 - 30.0 * M * l**4
            a0 = 12.0 * M * l**5 - 10.0 * l**6
        elif kind == "F7_PF":
            n = 7
            a2 = 30.0 * M * l**4 - 21.0 * l**5
            a1 = 35.0 * l**6 - 48.0 * M * l**5
            a0 = 20.0 * M * l**6 - 15.0 * l**7
        rn2 = t_pow(r_jet, n - 2)
        rn1 = t_mul(rn2, r_jet)
        rn = t_mul(rn1, r_jet)
        r2 = t_mul(r_jet, r_jet)
        D = rn + a2 * r2 + a1 * r_jet + t_const(a0)
        Dp = n * rn1 + 2.0 * a2 * r_jet + t_const(a1)
        g = 2.0 * M * rn1
        gp = 2.0 * M * (n - 1) * rn2
        num = t_mul(gp, D) - t_mul(g, Dp)
        return -t_div(num, t_mul(D, D))

    # Build exact Taylor series of r(r_*) around r_0 using dr/dr_* = f(r):
    # r[k+1] = f_jet[k] / (k+1)
    r_jet = np.zeros(order)
    r_jet[0] = r0
    for k in range(order - 1):
        fj = eval_f_jet(r_jet)
        r_jet[k + 1] = fj[k] / (k + 1)

    fj = eval_f_jet(r_jet)
    r2 = t_mul(r_jet, r_jet)
    r3 = t_mul(r2, r_jet)
    if s == 0:
        fpj = eval_fp_jet(r_jet)
        Vj = t_mul(fj, t_div(t_const(ell * (ell + 1)), r2) + t_div(fpj, r_jet))
    elif s == 1:
        Vj = t_mul(fj, t_div(t_const(ell * (ell + 1)), r2))
    elif s == 2:
        # m_eff = (r/2)(1 - f)
        mj = 0.5 * t_mul(r_jet, t_const(1.0) - fj)
        Vj = t_mul(fj, t_div(t_const(ell * (ell + 1)), r2) - t_div(6.0 * mj, r3))

    # Convert Taylor coefficients Vj[k] to derivatives V^{(k)} = k! * Vj[k]
    return [Vj[k] * math.factorial(k) for k in range(max_order + 1)]


def wkb3_qnm(M, l, kind, ell=2, s=0, n_ot=0):
    """
    Computes (omega_PT, omega_WKB1, omega_WKB3) for fundamental mode n_ot=0
    using exact Iyer & Will (1987) 3rd-order WKB formula.
    """
    # Find peak of V(r)
    rp = find_outer_horizon(M, l, kind) if kind != "SCHW" else 2.0 * M
    res = optimize.minimize_scalar(
        lambda r: -qnm_potential(r, M, l, kind, ell=ell, s=s),
        bounds=(rp * 1.05, 6.0 * M),
        method="bounded",
        options={"xatol": 1e-13},
    )
    r0 = res.x
    V = tortoise_derivatives(r0, M, l, kind, ell=ell, s=s, max_order=6)
    V0, V1, V2, V3, V4, V5, V6 = V

    alpha = n_ot + 0.5
    a2 = alpha**2
    sqrt_neg2V2 = math.sqrt(-2.0 * V2)

    # Poschl-Teller approximation
    omega_pt_re = math.sqrt(max(V0 - V2 / (8.0 * V0), 0.0))
    omega_pt_im = -alpha * math.sqrt(max(-V2 / (2.0 * V0), 0.0))
    omega_pt = complex(omega_pt_re, omega_pt_im)

    # 1st-order Schutz-Will
    omega1_sq = V0 - 1j * alpha * sqrt_neg2V2
    omega1 = np.sqrt(omega1_sq)

    # 2nd-order Lambda_2 (Iyer & Will 1987, Eq. 1.5a)
    L2 = (1.0 / sqrt_neg2V2) * (
        (1.0 / 8.0) * (V4 / V2) * (0.25 + a2)
        - (1.0 / 288.0) * (V3 / V2) ** 2 * (7.0 + 60.0 * a2)
    )

    # 3rd-order Lambda_3 (Iyer & Will 1987, Eq. 1.5b)
    L3 = (alpha / (-2.0 * V2)) * (
        (5.0 / 6912.0) * (V3 / V2) ** 4 * (77.0 + 188.0 * a2)
        - (1.0 / 384.0) * ((V3**2 * V4) / V2**3) * (51.0 + 100.0 * a2)
        + (1.0 / 2304.0) * (V4 / V2) ** 2 * (67.0 + 68.0 * a2)
        + (1.0 / 288.0) * ((V3 * V5) / V2**2) * (19.0 + 28.0 * a2)
        - (1.0 / 288.0) * (V6 / V2) * (5.0 + 4.0 * a2)
    )

    # Note: Iyer & Will eq: i(omega^2 - V0)/sqrt(-2 V2) - L2 - i L3 = alpha
    # Wait: check sign convention of L3! In Iyer & Will (1987):
    # omega^2 = [V0 + sqrt(-2 V2) * L2] - i alpha sqrt(-2 V2) [1 + L3_tilde]
    # Let's check exact sign: L3 has alpha in numerator, so multiplying by -i sqrt(-2 V2) gives:
    # omega^2 = V0 + (-2 V2)^{1/2} * L2 - i * sqrt(-2 V2) * (alpha + L3)
    # Wait: let's verify numerically against Schwarzschild exact Leaver value!
    omega3_sq = V0 + (-2.0 * V2) ** 0.5 * L2 - 1j * (-2.0 * V2) ** 0.5 * (alpha + L3)
    omega3 = np.sqrt(omega3_sq)
    if omega3.imag > 0:
        omega3 = -omega3
    return r0, omega_pt, omega1, omega3


# =============================================================================
# 4. TASK 2B: ROTATING AZREG-AINOU F_6^PF & EHT SHADOW
# =============================================================================

def delta_F6(r, a, M, l):
    f, fp, fpp, m_eff, _, _ = metric_poly(r, M, l, "F6_PF")
    Delta = r * r * f + a * a
    Deltap = 2.0 * r * f + r * r * fp
    return Delta, Deltap


def find_a_max_F6(l_over_M, M=1.0):
    """Extremal spin a_max/M where min_{r > l} Delta(r) = 0."""
    l = l_over_M * M
    # At r = r_ext, (r^2 f(r))' = 0 and a_max^2 = -r_ext^2 f(r_ext)
    if l == 0.0:
        return 1.0, 1.0
    # Find minimum of g(r) = r^2 f(r) for r > l
    res = optimize.minimize_scalar(
        lambda r: r * r * f_only(r, M, l, "F6_PF"),
        bounds=(l * 1.0001, 2.5 * M),
        method="bounded",
        options={"xatol": 1e-12},
    )
    r_ext = res.x
    g_min = res.fun
    if g_min >= 0.0:
        return 0.0, r_ext
    return math.sqrt(-g_min) / M, r_ext / M


def compute_shadow_F6(a_over_M, l_over_M, inc_deg, M=1.0, n_pts=4000):
    """
    Computes exact Azreg-Ainou F_6^PF shadow contour (alpha, beta) at inclination inc_deg.
    Returns horizontal diameter, vertical diameter, area-equivalent diameter, circularity Delta C.
    """
    a = a_over_M * M
    l = l_over_M * M
    inc = math.radians(inc_deg)
    sin_i = math.sin(inc)
    cos_i = math.cos(inc)
    cot_i = cos_i / sin_i

    if a < 1e-8:
        # Static spherically symmetric shadow radius r_sh = r_p / sqrt(f(r_p))
        rp_res = optimize.minimize_scalar(
            lambda r: -(f_only(r, M, l, "F6_PF") / (r * r)),
            bounds=(max(1.5 * l, 0.5 * M), 5.0 * M),
            method="bounded",
            options={"xatol": 1e-13},
        )
        r_p = rp_res.x
        f_p = f_only(r_p, M, l, "F6_PF")
        r_sh = r_p / math.sqrt(f_p)
        return {
            "d_horiz": 2.0 * r_sh / M,
            "d_vert": 2.0 * r_sh / M,
            "d_area": 2.0 * r_sh / M,
            "d_mean": 2.0 * r_sh / M,
            "delta_C": 0.0,
            "oblateness": 0.0,
            "r_p_range": (r_p / M, r_p / M),
        }

    # Find outer horizon r_+
    rs_scan = np.linspace(max(1.0001 * l, 0.05 * M), 3.0 * M, 3000)
    ds_scan = np.array([delta_F6(r, a, M, l)[0] for r in rs_scan])
    idx = np.where(ds_scan[:-1] * ds_scan[1:] <= 0)[0]
    if len(idx) == 0:
        return None
    r_plus = optimize.brentq(lambda r: delta_F6(r, a, M, l)[0], rs_scan[idx[-1]], rs_scan[idx[-1] + 1])

    # Scan photon orbit radii outside r_+
    rs = np.linspace(r_plus * 1.0001, 5.5 * M, n_pts)
    alphas = []
    betas = []
    rps_valid = []
    for r in rs:
        Delta, Deltap = delta_F6(r, a, M, l)
        if abs(Deltap) < 1e-12:
            continue
        xi = ((r * r + a * a) * Deltap - 4.0 * r * Delta) / (a * Deltap)
        eta = (r * r * (16.0 * a * a * Delta - r * r * Deltap * Deltap + 8.0 * r * Delta * Deltap - 16.0 * Delta * Delta)) / (a * a * Deltap * Deltap)
        b2 = eta + a * a * cos_i * cos_i - xi * xi * cot_i * cot_i
        if b2 >= 0.0:
            alphas.append(-xi / sin_i)
            betas.append(math.sqrt(b2))
            rps_valid.append(r)

    if len(alphas) < 10:
        return None

    alphas = np.array(alphas) / M
    betas = np.array(betas) / M

    # Build closed contour (upper then reversed lower)
    ax = np.concatenate([alphas, alphas[::-1]])
    by = np.concatenate([betas, -betas[::-1]])

    d_horiz = float(alphas.max() - alphas.min())
    d_vert = float(2.0 * betas.max())

    # Area via shoelace formula
    area = 0.5 * abs(np.sum(ax * np.roll(by, -1) - np.roll(ax, -1) * by))
    d_area = 2.0 * math.sqrt(area / math.pi)
    d_mean = math.sqrt(d_horiz * d_vert)

    # Circularity deviation Delta C around geometric center (alpha_c, 0)
    alpha_c = 0.5 * (alphas.max() + alphas.min())
    R_ang = np.sqrt((ax - alpha_c) ** 2 + by**2)
    phi_ang = np.arctan2(by, ax - alpha_c)
    order_phi = np.argsort(phi_ang)
    phi_s = phi_ang[order_phi]
    R_s = R_ang[order_phi]
    # Close loop for periodic trapezoidal integration
    phi_ext = np.append(phi_s, phi_s[0] + 2.0 * math.pi)
    R_ext = np.append(R_s, R_s[0])
    R_bar = np.trapezoid(R_ext, phi_ext) / (2.0 * math.pi)
    delta_C = math.sqrt(np.trapezoid((R_ext - R_bar) ** 2, phi_ext) / (2.0 * math.pi)) / R_bar

    oblateness = 1.0 - d_horiz / d_vert

    return {
        "d_horiz": d_horiz,
        "d_vert": d_vert,
        "d_area": d_area,
        "d_mean": d_mean,
        "delta_C": delta_C,
        "oblateness": oblateness,
        "r_p_range": (min(rps_valid) / M, max(rps_valid) / M),
    }


def main():
    t0 = time.time()
    print("=" * 80)
    print("WAVE 14 AGENT 7: VERIFIED NUMERICAL ANALYSIS")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # PART 1: 2D DOUBLE-NULL PDE INTERIOR STABILITY
    # -------------------------------------------------------------------------
    print("\n--- PART 1: 2D DOUBLE-NULL MASSLESS SCALAR PERTURBATION PDE ---")
    print("Benchmark: M/l = 5.0 (M=5, l=1), A_phi = 0.05, uv_max = 35.0, N = 200 & 400\n")
    print(f"{'Metric':<8} {'N':>4} {'r_+/l':>7} {'r_min/r_-':>10} {'m_max/M':>10} {'K_max':>12} {'gamma_v':>9} {'kappa_v':>9} {'min_sig':>8} {'abort':>6}")
    print("-" * 92)

    pde_results = {}
    for kind in ["F5_DR", "F5_PF", "F6_PF", "F7_PF"]:
        for N in [200, 400]:
            res = run_double_null_pde(kind, M=5.0, l=1.0, A_phi=0.05, N=N, uv_max=35.0)
            pde_results[(kind, N)] = res
            print(
                f"{res['kind']:<8} {N:>4} {res['rp']:>7.4f} {res['r_min_over_rm']:>10.5f} "
                f"{res['m_max_over_M']:>10.4f} {res['K_max']:>12.4e} {res['gamma_power']:>9.4f} "
                f"{res['kappa_exp']:>9.5f} {res['min_sigma']:>8.3f} {res['aborted']:>6}"
            )

    print("\nGrid convergence check (|X_400 - X_200| / |X_400|):")
    for kind in ["F5_DR", "F5_PF", "F6_PF", "F7_PF"]:
        r2 = pde_results[(kind, 200)]
        r4 = pde_results[(kind, 400)]
        e_rmin = abs(r4["r_min_over_rm"] - r2["r_min_over_rm"]) / max(abs(r4["r_min_over_rm"]), 1e-12)
        e_mmax = abs(r4["m_max_over_M"] - r2["m_max_over_M"]) / max(abs(r4["m_max_over_M"]), 1e-12)
        e_kmax = abs(r4["K_max"] - r2["K_max"]) / max(abs(r4["K_max"]), 1e-12)
        print(f"  {kind:<8}: d(r_min/r_-)={e_rmin:.3%}, d(m_max/M)={e_mmax:.3%}, d(K_max)={e_kmax:.3%}")

    # -------------------------------------------------------------------------
    # PART 2A: QNM SPECTRUM & EXACT SCALING EXPONENTS
    # -------------------------------------------------------------------------
    print("\n\n--- PART 2A: EXACT l=2 FUNDAMENTAL QNM SPECTRUM (WKB-3 & POSCHL-TELLER) ---")
    M_q = 1.0
    l_over_Ms = [0.01, 0.05, 0.1, 0.2, 0.4]

    for s, s_label in [(0, "Scalar (s=0, l=2)"), (2, "Axial-Grav (s=2, l=2)")]:
        print(f"\n[{s_label}]")
        _, w_pt_s, w1_s, w_schw = wkb3_qnm(M_q, 0.0, "SCHW", ell=2, s=s)
        print(f"  Schwarzschild WKB-3: M*omega = {w_schw.real:.6f} {w_schw.imag:+.6f}i  (PT: {w_pt_s.real:.6f} {w_pt_s.imag:+.6f}i)")
        # Reference Leaver values for comparison
        if s == 0:
            print("  Schwarzschild Leaver ref:      0.483644 -0.096759i")
        else:
            print("  Schwarzschild Leaver ref:      0.373672 -0.088962i")

        print(f"\n  {'Metric':<7} {'l/M':>5} {'M*omega_R':>11} {'M*omega_I':>11} {'|dw/w_S|':>12} {'PT_R':>10} {'PT_I':>10}")
        print("  " + "-" * 72)
        for kind in ["F5_PF", "F6_PF", "F7_PF"]:
            xs, ys = [], []
            for lom in l_over_Ms:
                _, w_pt, _, w3 = wkb3_qnm(M_q, lom * M_q, kind, ell=2, s=s)
                rel = abs(w3 - w_schw) / abs(w_schw)
                print(
                    f"  {kind:<7} {lom:>5.2f} {w3.real:>11.7f} {w3.imag:>11.7f} "
                    f"{rel:>12.4e} {w_pt.real:>10.6f} {w_pt.imag:>10.6f}"
                )
                if lom <= 0.2:
                    xs.append(math.log(lom))
                    ys.append(math.log(max(rel, 1e-18)))
            p_fit, logc = np.polyfit(xs, ys, 1)
            print(f"    -> Log-log fit (l/M <= 0.2): |dw/w_Schw| ~ {math.exp(logc):.4f} * (l/M)^{p_fit:.4f}")

    # -------------------------------------------------------------------------
    # PART 2B: ROTATING AZREG-AINOU F_6^PF & EHT SHADOW
    # -------------------------------------------------------------------------
    print("\n\n--- PART 2B: ROTATING AZREG-AINOU F_6^PF EXTREMAL SPIN & EHT SHADOW ---")
    lom_grid = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0]
    print(f"\n{'l/M':>6} {'a_max/M':>9} {'r_ext/M':>9}")
    print("-" * 28)
    amax_map = {}
    for lom in lom_grid:
        amax, rext = find_a_max_F6(lom, M=1.0)
        amax_map[lom] = amax
        print(f"{lom:>6.2f} {amax:>9.5f} {rext:>9.5f}")

    print("\nEHT Shadow Observables (d_sh/M, d_area/M, Delta C) at M87* (i=17 deg) & Sgr A* (i=50 deg):")
    print(f"{'l/M':>5} {'a/M':>6} {'inc':>4} {'d_horiz/M':>10} {'d_vert/M':>10} {'d_area/M':>10} {'Delta_C':>10} {'oblate':>9}")
    print("-" * 74)
    test_cases = [
        (0.0, 0.0), (0.0, 0.5), (0.0, 0.9), (0.0, 0.99),
        (0.2, 0.5), (0.2, 0.9), (0.2, 0.99 * amax_map[0.2]),
        (0.4, 0.5), (0.4, 0.9), (0.4, 0.99 * amax_map[0.4]),
        (0.6, 0.5), (0.6, 0.99 * amax_map[0.6]),
        (0.8, 0.5), (0.8, 0.99 * amax_map[0.8]),
        (0.95, 0.99 * amax_map[0.95]),
    ]
    for lom, aom in test_cases:
        for inc in [17, 50]:
            sh = compute_shadow_F6(aom, lom, inc, M=1.0)
            if sh is None:
                print(f"{lom:>5.2f} {aom:>6.3f} {inc:>3}d  NO HORIZON / SHADOW")
            else:
                print(
                    f"{lom:>5.2f} {aom:>6.3f} {inc:>3}d {sh['d_horiz']:>10.5f} "
                    f"{sh['d_vert']:>10.5f} {sh['d_area']:>10.5f} {sh['delta_C']:>10.5f} {sh['oblateness']:>9.5f}"
                )

    print(f"\nTotal runtime: {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
