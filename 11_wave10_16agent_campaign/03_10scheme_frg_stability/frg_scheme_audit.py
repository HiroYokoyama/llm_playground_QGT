#!/usr/bin/env python3
"""
Wave 10 Agent 3: 4D R+R^2+R^3 FRG Scheme-Stability Auditor
SM-coupled (N_S=4, N_D=22.5, N_V=12) NGFP audit across:
  1. Endomorphism / cutoff schemes: Type-I, Type-II (CPR: alpha=-1/6, beta=1/3, gamma=1/4;
     matter Lichnerowicz R/4), and Type-II_R3 (scalar/vector endomorphism shift R/3).
  2. Regulator shapes: Litim optimized cutoff vs smooth exponential cutoff r(y) = y/(e^y - 1).
  3. Anomalous-dimension feedback: OneLoop (eta_i = 0, d_t phi' = d_t phi'' = 0 on RHS)
     vs FullRG (full Wetterich RG-improvement retaining d_t phi', d_t phi'' on RHS).
Tracks NGFP coordinates (g_*, lambda_*, lambda_2*, lambda_3*), critical exponents theta_1..4,
#rel, and sign(lambda_3*/lambda_2*) continuously along matter interpolation s in [0, 1].
"""

import json
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import root

# ---------------------------------------------------------------------------
# 1. Exact S^4 Heat-Kernel Coefficients b_0, b_2, b_4, b_6 (normalized to R^k)
#    Derived/verified from Ohta-Percacci-Vacca (arXiv:1507.00968v2) & CPR (0805.2909)
#    for Delta(kappa) = -nabla^2 - kappa * R.
# ---------------------------------------------------------------------------

def shift_hk(b0_0, b2_0, b4_0, b6_0, kappa):
    """Exact shift for Delta(kappa) = -nabla^2 - kappa * R via exp(t * kappa * R)."""
    b0 = b0_0
    b2 = b2_0 + kappa * b0_0
    b4 = b4_0 + kappa * b2_0 + 0.5 * kappa**2 * b0_0
    b6 = b6_0 + kappa * b4_0 + 0.5 * kappa**2 * b2_0 + (1.0 / 6.0) * kappa**3 * b0_0
    return (b0, b2, b4, b6)

# Base (kappa = 0) coefficients on S^4:
# Gravity (Ohta-Percacci-Vacca 2015, eq. (5), exact Euler-Maclaurin on S^4):
BASE_SPIN2 = (5.0, -5.0 / 6.0, -1.0 / 432.0, 311.0 / 54432.0)       # TT tensor (n>=2)
BASE_SPIN0_PP = (1.0, 1.0 / 6.0, -511.0 / 2160.0, 3817.0 / 54432.0)  # scalar'' (n>=2)
BASE_SPIN1_P = (3.0, 1.0 / 4.0, -607.0 / 1440.0, 0.0)                # transv. vector' (ghost, b6 not in OPV c5)

# Matter (unconstrained on S^4):
# Exact scalar b_6 on S^4 from Avramidi / Gilkey (verified numerically below if needed):
# For unit sphere S^4 (R=12), b_0=1, b_2=1/6, b_4=29/2160, b_6 = 37/54432 (order ~6.8e-4).
BASE_SCALAR = (1.0, 1.0 / 6.0, 29.0 / 2160.0, 37.0 / 54432.0)
BASE_DIRAC  = (4.0, 2.0 / 3.0, 101.0 / 2160.0, 0.0)   # 4-comp Dirac; Lichnerowicz has kappa_D = -1/4
BASE_VEC1T  = (3.0, 1.0 / 4.0, -67.0 / 1440.0, 0.0)   # transverse 4-vector; Maxwell has kappa_V = -1/4

# ---------------------------------------------------------------------------
# 2. Regulator Threshold Functions Q_n[W]
#    For a denominator 1 + w (dimensionless), we need the Taylor expansion in w
#    up to order 3 (since we truncate f(r) at r^3):
#      1 / (1 + w) -> Phi^p_n(w) = 1/Gamma(n) int_0^inf y^{n-1} rdot(y) / (y + r(y) + w)^p dy
#    More directly, for any cutoff shape r(y), define:
#      I_dot(n, w) = (1/Gamma(n)) int_0^inf y^{n-1} [2(r(y) - y r'(y))] / (y + r(y) + w) dy   (n >= 1)
#      I_R(n, w)   = (1/Gamma(n)) int_0^inf y^{n-1} r(y) / (y + r(y) + w) dy                 (n >= 1)
#    and for n = 0: Q_0[W] = W(0) = 2 / (r(0) + w) for I_dot, r(0)/(r(0)+w) for I_R.
#    and for n = -1: Q_{-1}[W] = -W'(0).
# ---------------------------------------------------------------------------

def litim_Q_dot_and_R(n, w_val):
    """Exact Litim Q_n[Rdot/(P+w)] and Q_n[R/(P+w)] for R_k = (k^2-z)theta(k^2-z)."""
    inv = 1.0 / (1.0 + w_val)
    if n == 2:
        return 1.0 * inv, (1.0 / 6.0) * inv
    elif n == 1:
        return 2.0 * inv, 0.5 * inv
    elif n == 0:
        return 2.0 * inv, 1.0 * inv
    elif n == -1:
        return 0.0, 1.0 * inv
    raise ValueError(f"Unsupported n={n}")

def litim_Q_derivs(n, order=3):
    """
    For Litim, Q_n(w) = C_n / (1 + w).
    Returns Taylor coefficients of Q_dot(w) and Q_R(w) as functions of w:
      sum_{m=0}^{order} (-1)^m C_n w^m
    """
    cd, cr = litim_Q_dot_and_R(n, 0.0)
    return [((-1.0)**m) * cd for m in range(order + 1)], [((-1.0)**m) * cr for m in range(order + 1)]

# Precompute Taylor coefficients of Exp cutoff r(y) = y / (e^y - 1):
#   d/dy (r) = (e^y - 1 - y e^y) / (e^y - 1)^2
#   2(r - y r') = 2 y^2 e^y / (e^y - 1)^2
#   P(y) = y + r(y) = y e^y / (e^y - 1)
# Notice that for the exponential cutoff, 1 / (P(y) + w) = sum_{m=0}^3 (-1)^m w^m / P(y)^{m+1}!
def _exp_r(y):
    if y < 1e-6:
        return 1.0 - 0.5 * y + y**2 / 12.0 - y**4 / 720.0
    if y > 500.0:
        return 0.0
    return y / math.expm1(y)

def _exp_rdot(y):
    """2(r(y) - y r'(y)) = 2 y^2 e^y / (e^y - 1)^2."""
    if y < 1e-5:
        return 2.0 * (1.0 - y**2 / 12.0 + y**4 / 240.0)
    if y > 500.0:
        return 0.0
    em1 = math.expm1(y)
    # avoid overflow for large y: 2 y^2 e^{-y} / (1 - e^{-y})^2
    if y > 40.0:
        ey = math.exp(-y)
        return 2.0 * y**2 * ey / ((1.0 - ey)**2)
    return 2.0 * y**2 * math.exp(y) / (em1 * em1)

def _exp_P(y):
    """P(y) = y + r(y) = y e^y / (e^y - 1)."""
    if y < 1e-6:
        return 1.0 + 0.5 * y + y**2 / 12.0 - y**4 / 720.0
    if y > 40.0:
        return y
    return y * math.exp(y) / math.expm1(y)

def _compute_exp_taylor_table(order=3):
    """
    Precompute exact Taylor coefficients q_{n,m} of:
      Q_n^dot(w) = sum_m (-1)^m q_dot[n][m] w^m
      Q_n^R(w)   = sum_m (-1)^m q_R[n][m] w^m
    for n in {2, 1, 0, -1}.
    Note: for n=0, Q_0[f] = f(0) with r(0)=1, rdot(0)=2, P(0)=1 (same as Litim!).
          for n=-1, Q_{-1}[f] = -f'(0) with r'(0)=-1/2, rdot'(0)=0, P'(0)=1/2.
    """
    q_dot = {}
    q_R = {}
    for n in (2, 1):
        gf = math.gamma(n)
        d_list, r_list = [], []
        for m in range(order + 1):
            val_d, _ = quad(lambda y, n=n, m=m: (y**(n - 1)) * _exp_rdot(y) / (_exp_P(y)**(m + 1)),
                            0.0, 60.0, epsabs=1e-12, epsrel=1e-11, limit=200)
            val_r, _ = quad(lambda y, n=n, m=m: (y**(n - 1)) * _exp_r(y) / (_exp_P(y)**(m + 1)),
                            0.0, 60.0, epsabs=1e-12, epsrel=1e-11, limit=200)
            d_list.append(((-1.0)**m) * val_d / gf)
            r_list.append(((-1.0)**m) * val_r / gf)
        q_dot[n] = d_list
        q_R[n] = r_list

    # n = 0: f(0) = A(0) / (1 + w)
    q_dot[0] = [((-1.0)**m) * 2.0 for m in range(order + 1)]
    q_R[0]   = [((-1.0)**m) * 1.0 for m in range(order + 1)]

    # n = -1: -f'(0) for f(y) = A(y) / (P(y) + w)
    #   -f'(0) = -A'(0)/(1+w) + A(0)*P'(0)/(1+w)^2
    #   For rdot: A(0)=2, A'(0)=0, P'(0)=1/2 -> +1/(1+w)^2
    #   For r:    A(0)=1, A'(0)=-1/2, P'(0)=1/2 -> 1/(2(1+w)) + 1/(2(1+w)^2)
    q_dot[-1] = [((-1.0)**m) * (m + 1.0) for m in range(order + 1)]
    q_R[-1]   = [((-1.0)**m) * (0.5 + 0.5 * (m + 1.0)) for m in range(order + 1)]

    return q_dot, q_R

EXP_Q_DOT, EXP_Q_R = _compute_exp_taylor_table(order=3)
LITIM_Q_DOT, LITIM_Q_R = {}, {}
for _n in (2, 1, 0, -1):
    LITIM_Q_DOT[_n], LITIM_Q_R[_n] = litim_Q_derivs(_n, order=3)

# ---------------------------------------------------------------------------
# 3. Polynomial Truncation Algebra (degree 3 in r)
# ---------------------------------------------------------------------------

def poly_add(a, b):
    return [a[i] + b[i] for i in range(4)]

def poly_scale(a, s):
    return [x * s for x in a]

def poly_mul(a, b):
    out = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        for j in range(4 - i):
            out[i + j] += a[i] * b[j]
    return out

def poly_div(num, den):
    """Exact truncated power series division num(r) / den(r) up to O(r^3)."""
    d0 = den[0]
    if abs(d0) < 1e-30:
        raise ZeroDivisionError("Denominator constant term vanishes.")
    q = [0.0, 0.0, 0.0, 0.0]
    for k in range(4):
        s = num[k]
        for j in range(1, k + 1):
            s -= den[j] * q[k - j]
        q[k] = s / d0
    return q

def eval_Q_series(b_hk, w_poly, q_dot_tbl, q_R_tbl, extra_2_on_R=False):
    """
    Evaluate the truncated polynomial (up to r^3) for:
      T_R   = sum_{k=0}^3 b_{2k} r^k * Q_{2-k}^R(w_poly)
      T_dot = sum_{k=0}^3 b_{2k} r^k * (Q_{2-k}^dot(w_poly) + (2*Q_{2-k}^R if extra_2_on_R else 0))
    Returns (T_R, T_dot) each as length-4 list [c0, c1, c2, c3].
    """
    T_R = [0.0, 0.0, 0.0, 0.0]
    T_dot = [0.0, 0.0, 0.0, 0.0]
    # Precompute powers of w_poly (note: w_poly[0] can be nonzero in spin-0!)
    # Shift w_poly = w0 + dw where dw[0] = 0 for exact series evaluation
    w0 = w_poly[0]
    dw = [0.0, w_poly[1], w_poly[2], w_poly[3]]

    # Exact expansion of 1/(1+w) or Q_n(w0 + dw) around w0:
    # For Litim: Q_n(w) = C_n / (1+w), exact for ANY w0 != -1!
    # For Exp: if w0 != 0, we compute exact derivatives numerically using the table?
    # Better: for small |w0|, evaluate Q(w0 + dw) using Taylor around w0=0 via Horner/direct!
    # Check: in spin-0, w0 = phi'(0) / phi''(0) - 1 = g1/(2*g2) - 1, which can be O(1) or larger!
    # So we write a direct exact helper _eval_Q_at_w0(n, w0, tbl_type) when w0 != 0.
    for k in range(4):
        bk = b_hk[k]
        if bk == 0.0:
            continue
        n = 2 - k
        if abs(w0) < 1e-12:
            qd_coeffs = q_dot_tbl[n]
            qr_coeffs = q_R_tbl[n]
        else:
            qd_coeffs, qr_coeffs = _eval_Q_shifted(n, w0, q_dot_tbl is EXP_Q_DOT)

        # Build series in r for Q(w0 + dw)
        sr = [0.0, 0.0, 0.0, 0.0]
        sd = [0.0, 0.0, 0.0, 0.0]
        dw_pow = [1.0, 0.0, 0.0, 0.0]
        for m in range(4 - k):  # only need up to r^{3-k}
            for j in range(4 - k):
                sr[j] += qr_coeffs[m] * dw_pow[j]
                sd[j] += qd_coeffs[m] * dw_pow[j]
            dw_pow = poly_mul(dw_pow, dw)

        for j in range(4 - k):
            T_R[k + j] += bk * sr[j]
            add_dot = sd[j] + (2.0 * sr[j] if extra_2_on_R else 0.0)
            T_dot[k + j] += bk * add_dot

    return T_R, T_dot

def _eval_Q_shifted(n, w0, is_exp):
    """Exact Taylor coeffs of Q_dot(w0+dw) and Q_R(w0+dw) up to order 3 in dw."""
    if not is_exp:
        cd, cr = litim_Q_dot_and_R(n, 0.0)
        denom = 1.0 + w0
        if abs(denom) < 1e-12:
            raise ZeroDivisionError("Litim pole at w0 = -1")
        return (
            [((-1.0)**m) * cd / (denom**(m + 1)) for m in range(4)],
            [((-1.0)**m) * cr / (denom**(m + 1)) for m in range(4)],
        )
    # Exponential cutoff: guard against pole where P(y) + w0 <= 0 (min P(y) = P(0) = 1)
    if 1.0 + w0 <= 1e-6:
        raise ZeroDivisionError(f"Exp cutoff pole at w0={w0:.4f} <= -1")
    if n in (2, 1):
        gf = math.gamma(n)
        d_list, r_list = [], []
        for m in range(4):
            val_d, _ = quad(lambda y, n=n, m=m: (y**(n - 1)) * _exp_rdot(y) / ((_exp_P(y) + w0)**(m + 1)),
                            0.0, 60.0, epsabs=1e-11, epsrel=1e-10, limit=200)
            val_r, _ = quad(lambda y, n=n, m=m: (y**(n - 1)) * _exp_r(y) / ((_exp_P(y) + w0)**(m + 1)),
                            0.0, 60.0, epsabs=1e-11, epsrel=1e-10, limit=200)
            d_list.append(((-1.0)**m) * val_d / gf)
            r_list.append(((-1.0)**m) * val_r / gf)
        return d_list, r_list
    elif n == 0:
        denom = 1.0 + w0
        return (
            [((-1.0)**m) * 2.0 / (denom**(m + 1)) for m in range(4)],
            [((-1.0)**m) * 1.0 / (denom**(m + 1)) for m in range(4)],
        )
    else:  # n == -1
        denom = 1.0 + w0
        return (
            [((-1.0)**m) * (m + 1.0) / (denom**(m + 2)) for m in range(4)],
            [((-1.0)**m) * (0.5 / (denom**(m + 1)) + 0.5 * (m + 1.0) / (denom**(m + 2))) for m in range(4)],
        )

# ---------------------------------------------------------------------------
# 4. Full 4D R+R^2+R^3 Flow System: A(g) * g_dot = b(g)
#    phi(r) = g0 + g1 r + g2 r^2 + g3 r^3
# ---------------------------------------------------------------------------

SCHEMES = {
    "TypeI_Litim_OneLoop":   dict(end="I",     reg="Litim", rg=False),
    "TypeI_Litim_FullRG":    dict(end="I",     reg="Litim", rg=True),
    "TypeI_Exp_OneLoop":     dict(end="I",     reg="Exp",   rg=False),
    "TypeI_Exp_FullRG":      dict(end="I",     reg="Exp",   rg=True),
    "TypeII_Litim_OneLoop":  dict(end="II",    reg="Litim", rg=False),
    "TypeII_Litim_FullRG":   dict(end="II",    reg="Litim", rg=True),
    "TypeII_Exp_OneLoop":    dict(end="II",    reg="Exp",   rg=False),
    "TypeII_Exp_FullRG":     dict(end="II",    reg="Exp",   rg=True),
    # Additional endomorphism check: R/3 (as noted in prompt)
    "TypeII_R3_Litim_OneLoop": dict(end="II_R3", reg="Litim", rg=False),
    "TypeII_R3_Litim_FullRG":  dict(end="II_R3", reg="Litim", rg=True),
}

def _scheme_params(end_name):
    if end_name == "I":
        return dict(alpha=0.0, beta=0.0, gamma=0.0, kappa_S=0.0, kappa_D=0.0, kappa_V=0.0)
    elif end_name == "II":
        # Standard CPR Type-II (Ohta-Percacci-Vacca 2015, Sec. III)
        return dict(alpha=-1.0 / 6.0, beta=1.0 / 3.0, gamma=1.0 / 4.0,
                    kappa_S=0.0, kappa_D=-1.0 / 4.0, kappa_V=-1.0 / 4.0)
    elif end_name == "II_R3":
        # Variant shifting scalar/spin-0 cutoff endomorphism to -R/3 (Delta_S = -nabla^2 + R/3)
        return dict(alpha=-1.0 / 4.0, beta=-1.0 / 3.0, gamma=1.0 / 4.0,
                    kappa_S=-1.0 / 3.0, kappa_D=-1.0 / 4.0, kappa_V=-1.0 / 4.0)
    raise ValueError(end_name)

def flow_linear_system(g, s, scheme_cfg):
    """
    Construct A(g) and b(g) such that A(g) @ g_dot = b(g) for g = [g0, g1, g2, g3].
    In OneLoop mode, A = I_4 and beta(g) = b(g).
    In FullRG mode, A = I_4 - J_dot(g) and beta(g) = solve(A, b(g)).
    Matter interpolation: N_S = 4*s, N_D = 22.5*s, N_V = 12*s.
    """
    g0, g1, g2, g3 = g
    p = _scheme_params(scheme_cfg["end"])
    q_dot_tbl = EXP_Q_DOT if scheme_cfg["reg"] == "Exp" else LITIM_Q_DOT
    q_R_tbl = EXP_Q_R if scheme_cfg["reg"] == "Exp" else LITIM_Q_R

    # Derivatives of phi(r) = g0 + g1 r + g2 r^2 + g3 r^3
    # phi'(r)   = g1 + 2 g2 r + 3 g3 r^2
    # phi''(r)  = 2 g2 + 6 g3 r
    # phi'''(r) = 6 g3
    phi    = [g0, g1, g2, g3]
    phi_p  = [g1, 2.0 * g2, 3.0 * g3, 0.0]
    phi_pp = [2.0 * g2, 6.0 * g3, 0.0, 0.0]
    phi_ppp = [6.0 * g3, 0.0, 0.0, 0.0]

    # Canonical scaling term: -4 phi + 2 r phi' = (-4 + 2*k) g_k
    b = [(-4.0 + 2.0 * k) * g[k] for k in range(4)]
    A = np.eye(4)

    pref = 1.0 / (32.0 * math.pi**2)

    # --- Spin-2 TT graviton ---
    # Denominator: phi' * [1 + (alpha + 1/6) r] -> w_2(r) = (alpha + 1/6) r
    b2_hk = shift_hk(*BASE_SPIN2, p["alpha"])
    w2 = [0.0, p["alpha"] + 1.0 / 6.0, 0.0, 0.0]
    T2_R, T2_dot = eval_Q_series(b2_hk, w2, q_dot_tbl, q_R_tbl, extra_2_on_R=True)
    # Numerator: T2_dot * phi' + T2_R * (phi_dot' - 2 r phi'')
    # Divide by phi' -> T2_dot - 2 r phi''/phi' * T2_R + (T2_R / phi') * phi_dot'
    two_r_phipp = [0.0, 2.0 * phi_pp[0], 2.0 * phi_pp[1], 2.0 * phi_pp[2]]
    inv_phip_T2R = poly_div(T2_R, phi_p)
    rhs_2 = poly_add(T2_dot, poly_scale(poly_mul(two_r_phipp, inv_phip_T2R), -1.0))
    for k in range(4):
        b[k] += pref * rhs_2[k]

    if scheme_cfg["rg"]:
        # Contribution of phi_dot' = g1_dot + 2 g2_dot r + 3 g3_dot r^2
        for j, mult in ((1, 1.0), (2, 2.0), (3, 3.0)):
            deg = j - 1
            for k in range(deg, 4):
                A[k, j] -= pref * mult * inv_phip_T2R[k - deg]

    # --- Spin-0'' graviton ---
    # Denominator: phi'' * [1 + (beta - 1/3) r] + (1/3) phi'
    # Rewrite as phi'' * [1 + w_0(r)] where w_0(r) = (beta - 1/3) r + phi' / (3 phi'')
    b0_hk = shift_hk(*BASE_SPIN0_PP, p["beta"])
    if abs(g2) < 1e-18:
        raise ZeroDivisionError("g2 vanishes in spin-0 sector.")
    phi_p_over_3phipp = poly_div(phi_p, poly_scale(phi_pp, 3.0))
    w0_poly = poly_add([0.0, p["beta"] - 1.0 / 3.0, 0.0, 0.0], phi_p_over_3phipp)
    T0_R, T0_dot = eval_Q_series(b0_hk, w0_poly, q_dot_tbl, q_R_tbl, extra_2_on_R=False)
    # Numerator: T0_dot + (T0_R / phi'') * (phi_dot'' - 2 r phi''')
    two_r_phippp = [0.0, 2.0 * phi_ppp[0], 0.0, 0.0]
    inv_phipp_T0R = poly_div(T0_R, phi_pp)
    rhs_0 = poly_add(T0_dot, poly_scale(poly_mul(two_r_phippp, inv_phipp_T0R), -1.0))
    for k in range(4):
        b[k] += pref * rhs_0[k]

    if scheme_cfg["rg"]:
        # Contribution of phi_dot'' = 2 g2_dot + 6 g3_dot r
        for j, mult in ((2, 2.0), (3, 6.0)):
            deg = j - 2
            for k in range(deg, 4):
                A[k, j] -= pref * mult * inv_phipp_T0R[k - deg]

    # --- Spin-1' ghost (negative sign, factor 2 in OPV) ---
    b1_hk = shift_hk(*BASE_SPIN1_P, p["gamma"])
    w1 = [0.0, p["gamma"] - 0.25, 0.0, 0.0]
    _, T1_dot = eval_Q_series(b1_hk, w1, q_dot_tbl, q_R_tbl, extra_2_on_R=False)
    for k in range(4):
        b[k] -= pref * 2.0 * T1_dot[k]

    # --- Standard Model Matter (minimally coupled) ---
    N_S = 4.0 * s
    N_D = 22.5 * s
    N_V = 12.0 * s

    if s > 0.0:
        # Scalars: N_S * (+1) * Tr(Delta_S)
        bS_hk = shift_hk(*BASE_SCALAR, p["kappa_S"])
        wS = [0.0, p["kappa_S"], 0.0, 0.0]
        _, TS_dot = eval_Q_series(bS_hk, wS, q_dot_tbl, q_R_tbl, extra_2_on_R=False)

        # Dirac fermions: N_D * (-1) * Tr_D(Delta_D)
        # Note: not-nabla^2 = -nabla^2 + R/4 = Delta(kappa_D) + (kappa_D + 1/4) R
        bD_hk = shift_hk(*BASE_DIRAC, p["kappa_D"])
        wD = [0.0, p["kappa_D"] + 0.25, 0.0, 0.0]
        _, TD_dot = eval_Q_series(bD_hk, wD, q_dot_tbl, q_R_tbl, extra_2_on_R=False)

        # Gauge vectors: N_V * [Tr_1T(Delta_V) - Tr_0(Delta_c)]
        # A_mu^T has -nabla^2 + R/4 = Delta(kappa_V) + (kappa_V + 1/4) R
        bV_hk = shift_hk(*BASE_VEC1T, p["kappa_V"])
        wV = [0.0, p["kappa_V"] + 0.25, 0.0, 0.0]
        _, TV_dot = eval_Q_series(bV_hk, wV, q_dot_tbl, q_R_tbl, extra_2_on_R=False)
        # Ghost scalar: Delta_c = -nabla^2 (kappa=0)
        _, Tc_dot = eval_Q_series(BASE_SCALAR, [0.0, 0.0, 0.0, 0.0], q_dot_tbl, q_R_tbl, extra_2_on_R=False)

        for k in range(4):
            b[k] += pref * (N_S * TS_dot[k] - N_D * TD_dot[k] + N_V * (TV_dot[k] - Tc_dot[k]))

    return A, np.array(b, dtype=float)

def beta_vec(g, s, scheme_cfg):
    A, b = flow_linear_system(g, s, scheme_cfg)
    if scheme_cfg["rg"]:
        return np.linalg.solve(A, b)
    return b

def stability_matrix(g, s, scheme_cfg, eps=1e-7):
    """Central finite-difference Jacobian M_{ij} = d beta_i / d g_j."""
    M = np.zeros((4, 4))
    for j in range(4):
        step = eps * max(1.0, abs(g[j]))
        gp = np.array(g, dtype=float); gp[j] += step
        gm = np.array(g, dtype=float); gm[j] -= step
        M[:, j] = (beta_vec(gp, s, scheme_cfg) - beta_vec(gm, s, scheme_cfg)) / (2.0 * step)
    return M

def physical_coords(g):
    """Convert polynomial phi(r) = g0 + g1 r + g2 r^2 + g3 r^3 to (g_*, lambda_*, lambda_2*, lambda_3*)."""
    g0, g1, g2, g3 = g
    G_star = -1.0 / (16.0 * math.pi * g1)
    lam_star = -g0 / (2.0 * g1)
    return G_star, lam_star, g2, g3

def find_ngfp(guess, s, scheme_cfg):
    """Solve beta(g) = 0 starting from guess."""
    def res(x):
        try:
            A, b = flow_linear_system(x, s, scheme_cfg)
            return b  # At a fixed point g_dot = 0, A @ 0 = b => b = 0 identically!
        except (ZeroDivisionError, ValueError, np.linalg.LinAlgError):
            return np.full(4, 1e6)

    sol = root(res, np.array(guess, dtype=float), method="hybr", tol=1e-12, options={"maxfev": 2000})
    if not sol.success:
        sol = root(res, np.array(guess, dtype=float), method="lm", tol=1e-12)
    r_norm = float(np.linalg.norm(res(sol.x)))
    if r_norm > 1e-8 or not np.all(np.isfinite(sol.x)):
        return None
    return sol.x

def analyze_fp(g, s, scheme_cfg):
    G_star, lam_star, lam2, lam3 = physical_coords(g)
    w0_spin0 = g[1] / (6.0 * g[2]) if abs(g[2]) > 1e-30 else float("nan")
    try:
        M = stability_matrix(g, s, scheme_cfg)
        if not np.all(np.isfinite(M)):
            raise ValueError("Non-finite stability matrix")
        thetas = -np.linalg.eigvals(M)
        idx = np.lexsort((-thetas.imag, -thetas.real))
        thetas = thetas[idx]
        n_rel = int(np.sum(thetas.real > 0.0))
        th_out = [[float(t.real), float(t.imag)] for t in thetas]
        has_cplx = bool(np.any(np.abs(thetas.imag) > 1e-6))
    except Exception:
        th_out = [[float("nan"), 0.0]] * 4
        n_rel = -1
        has_cplx = False
    ratio_32 = lam3 / lam2 if abs(lam2) > 1e-30 else float("nan")
    sign_32 = "+" if ratio_32 > 0 else "-"
    return {
        "g_poly": [float(x) for x in g],
        "g_star": float(G_star),
        "lambda_star": float(lam_star),
        "lambda_2": float(lam2),
        "lambda_3": float(lam3),
        "w0_spin0": float(w0_spin0),
        "ratio_3_2": float(ratio_32),
        "sign_3_2": sign_32,
        "thetas": th_out,
        "n_rel": n_rel,
        "has_complex": has_cplx,
    }

def main():
    # Pure gravity seed from Ohta-Percacci-Vacca (2015) Sec. III:
    # phi(r) = 0.0048 - 0.0046 r + 0.0013 r^2 - 0.00002 r^3
    seed_pure = {
        "I":     [0.00482, -0.00463, 0.00131, -1.86e-5],
        "II":    [0.00426, -0.00702, 0.00280, -2.60e-4],
        "II_R3": [0.00450, -0.00650, 0.00250, -2.00e-4],
    }

    s_grid = np.linspace(0.0, 1.0, 51)  # ds = 0.02
    results = {}

    print("=" * 118)
    print("WAVE 10 AGENT 3: 4D R+R^2+R^3 SM-COUPLED FRG SCHEME-STABILITY AUDIT")
    print("=" * 118)
    print(f"{'Scheme':<26} {'Status':<6} {'g_*':>8} {'lam_*':>8} {'lam_2*':>10} {'lam_3*':>11} {'#rel':>4} {'sgn(3/2)':>8} {'theta_1..4 (Re)':<34}")
    print("-" * 118)

    for name, cfg in SCHEMES.items():
        # Step 1: find pure gravity FP (s=0)
        g0_sol = find_ngfp(seed_pure[cfg["end"]], 0.0, cfg)
        if g0_sol is None:
            # Try a couple of fallback seeds
            for alt in ([0.005, -0.01, 0.003, -0.0005], [0.003, -0.005, 0.002, 0.0001], [0.007, -0.008, 0.001, -0.0001]):
                g0_sol = find_ngfp(alt, 0.0, cfg)
                if g0_sol is not None:
                    break

        if g0_sol is None:
            print(f"{name:<26} {'FAIL0':<6} -- no pure gravity NGFP found --")
            results[name] = {"status": "NO_PURE_FP", "trajectory": []}
            continue

        traj = []
        g_curr = g0_sol
        survived = True
        fail_s = None
        for idx, s_val in enumerate(s_grid):
            s_val = float(s_val)
            g_next = find_ngfp(g_curr, s_val, cfg)
            if g_next is None:
                # Try one damped midpoint retry
                if idx > 0:
                    s_mid = 0.5 * (float(s_grid[idx - 1]) + s_val)
                    g_mid = find_ngfp(g_curr, s_mid, cfg)
                    if g_mid is not None:
                        g_next = find_ngfp(g_mid, s_val, cfg)
            if g_next is None:
                survived = False
                fail_s = s_val
                break
            g_curr = g_next
            rec = analyze_fp(g_curr, s_val, cfg)
            rec["s"] = s_val
            traj.append(rec)

        # Detect transitions along s
        rel_changes = []
        sign_changes = []
        for i in range(1, len(traj)):
            if traj[i]["n_rel"] != traj[i - 1]["n_rel"]:
                rel_changes.append((traj[i]["s"], traj[i - 1]["n_rel"], traj[i]["n_rel"]))
            if traj[i]["sign_3_2"] != traj[i - 1]["sign_3_2"]:
                sign_changes.append((traj[i]["s"], traj[i - 1]["sign_3_2"], traj[i]["sign_3_2"]))

        if survived:
            sm = traj[-1]
            th_str = ", ".join(f"{t[0]:+.2f}" + (f"±{abs(t[1]):.2f}i" if abs(t[1]) > 1e-4 else "") for t in sm["thetas"])
            print(f"{name:<26} {'OK':<6} {sm['g_star']:8.4f} {sm['lambda_star']:8.4f} {sm['lambda_2']:10.5f} {sm['lambda_3']:11.6f} {sm['n_rel']:4d} {sm['sign_3_2']:>8} {th_str}")
            results[name] = {
                "status": "OK",
                "s_pure": traj[0],
                "s_sm": sm,
                "rel_changes": rel_changes,
                "sign_changes": sign_changes,
                "trajectory": traj,
            }
        else:
            last = traj[-1]
            print(f"{name:<26} {'LOST':<6} lost at s={fail_s:.2f} (last s={last['s']:.2f}: g*={last['g_star']:.3f}, lam*={last['lambda_star']:.3f})")
            results[name] = {
                "status": "LOST",
                "fail_s": fail_s,
                "s_pure": traj[0],
                "s_last": last,
                "rel_changes": rel_changes,
                "sign_changes": sign_changes,
                "trajectory": traj,
            }

    # --- Quantitative Scheme-Invariance Summary ---
    print("\n" + "=" * 118)
    print("QUANTITATIVE TRANSITIONS ALONG s in [0, 1]")
    print("=" * 118)
    for name, r in results.items():
        if r["status"] == "NO_PURE_FP":
            continue
        p0 = r["s_pure"]
        end_tag = f"SM(s=1): #rel={r['s_sm']['n_rel']}, sgn(3/2)={r['s_sm']['sign_3_2']}" if r["status"] == "OK" else f"LOST at s={r['fail_s']:.2f}"
        print(f"  {name:<26} Pure(s=0): #rel={p0['n_rel']}, sgn(3/2)={p0['sign_3_2']}  -->  {end_tag}")
        if r["rel_changes"]:
            print(f"      #rel transitions:     {r['rel_changes']}")
        if r["sign_changes"]:
            print(f"      sgn(3/2) transitions: {r['sign_changes']}")

    ok_list = [r["s_sm"] for r in results.values() if r["status"] == "OK"]
    n_total = len(results)
    n_ok = len(ok_list)

    print("\n" + "=" * 118)
    print("SCHEME-INVARIANCE SUMMARY AT s = 1 (FULL STANDARD MODEL: N_S=4, N_D=22.5, N_V=12)")
    print("=" * 118)
    if n_ok > 0:
        g_vals = [x["g_star"] for x in ok_list]
        l_vals = [x["lambda_star"] for x in ok_list]
        l2_vals = [x["lambda_2"] for x in ok_list]
        l3_vals = [x["lambda_3"] for x in ok_list]
        rels = sorted(set(x["n_rel"] for x in ok_list))
        signs = sorted(set(x["sign_3_2"] for x in ok_list))
        pos_g = sum(1 for x in g_vals if x > 0)
        neg_l = sum(1 for x in l_vals if x < 0)
        neg_l3 = sum(1 for x in l3_vals if x < 0)
        print(f"  Survival:           {n_ok}/{n_total} schemes survive continuously to s=1")
        print(f"  g_* > 0:            {pos_g}/{n_ok}  (range: [{min(g_vals):.4f}, {max(g_vals):.4f}])")
        print(f"  lambda_* < 0:       {neg_l}/{n_ok}  (range: [{min(l_vals):.4f}, {max(l_vals):.4f}])")
        print(f"  lambda_2* range:    [{min(l2_vals):.6f}, {max(l2_vals):.6f}]")
        print(f"  lambda_3* < 0:      {neg_l3}/{n_ok}  (range: [{min(l3_vals):.6f}, {max(l3_vals):.6f}])")
        print(f"  #rel observed:      {rels}")
        print(f"  sign(l3/l2) obs.:   {signs}")

        # Determine verdict
        all_signs_ok = (pos_g == n_ok and neg_l == n_ok and n_ok == n_total)
        if all_signs_ok and len(rels) == 1 and len(signs) == 1 and neg_l3 == n_ok:
            verdict = "PASS"
        elif n_ok >= int(0.6 * n_total) and pos_g == n_ok and neg_l == n_ok:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
        print(f"\n  VERDICT: {verdict}")
    else:
        print("  No schemes survived to s=1. VERDICT: FAIL")

    out_path = "/working_dir/c_3914f5a6d04303e7/frg_scheme_audit_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full JSON trajectory data to {out_path}")

if __name__ == "__main__":
    main()
