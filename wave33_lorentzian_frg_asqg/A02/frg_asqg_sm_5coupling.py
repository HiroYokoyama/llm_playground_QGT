"""
Wave 33 Track A2: Extended ASQG + SM FRG Fixed Point Solver
Truncation: Einstein-Hilbert + R^2 + C^2 + xi_H * H^dag H * R coupled to SM matter
Couplings: (g_N, lambda_N, alpha_R, beta_C2, xi_H)
  - S_E = int d^4x sqrt(g) [ (2 Lambda_k - R)/(16 pi G_k) - alpha_R R^2 + beta_C2 C^2 + (1/2)(D H)^2 + xi_H H^dag H R ]
  - Sign convention:
      alpha_R > 0  <=> non-tachyonic Starobinsky scalaron, m_0^2 = M_P^2 / (12 alpha_R) > 0
      beta_C2 > 0  <=> positive Euclidean C^2 action, spin-2 ghost pole at m_2^2 = M_P^2 / (4 beta_C2) > 0
      (M_P^2 = 1 / (8 pi G_k) reduced Planck mass squared)
Schemes tested:
  - Cutoff shapes: 'litim' (optimized) and 'exp' (smooth exponential r(y) = y / (e^y - 1))
  - Matter cutoff types: 'Type-I' (minimal -nabla^2) and 'Type-II' (covariant -nabla^2 + E)
Standard Model field content:
  - N_S = 4 (real Higgs scalars)
  - N_D = 22.5 (45 Weyl fermions)
  - N_V = 12 (8 gluons + 3 W + 1 B)
"""

import json
import csv
import math
import numpy as np
from scipy.optimize import root
from scipy.integrate import quad, solve_ivp
from functools import lru_cache

# Standard Model field content
N_S = 4.0
N_D = 22.5
N_V = 12.0

PI = math.pi
FOUR_PI_SQ = (4.0 * PI) ** 2

# 1-loop universal SM curvature-squared beta coefficients (in S_E = ... + c_C C^2 + c_R R^2)
# b_C_SM = N_S/120 + N_D/20 + N_V/10
B_C_SM = N_S / 120.0 + N_D / 20.0 + N_V / 10.0  # 2.3583333...
B_C_GRAV_1LOOP = 133.0 / 20.0  # 6.65 (Avramidi-Barvinsky / Fradkin-Tseytlin)

# ---------------------------------------------------------------------------
# Threshold functions Phi_n^p(w) and PhiTilde_n^p(w)
# ---------------------------------------------------------------------------

# Precompute 64-point Gauss-Legendre nodes/weights on [0, 30] for exponential cutoff
_GL_N = 64
_gl_x, _gl_w = np.polynomial.legendre.leggauss(_GL_N)
# Map [-1, 1] -> [0, 30] via nonlinear stretching y = 30 * ((x+1)/2)^2 to cluster near y=0
_u = 0.5 * (_gl_x + 1.0)
_EXP_Y = 30.0 * (_u ** 2)
_EXP_JAC = 30.0 * _u * _gl_w  # dy = 60 u du = 30 u dx

def _compute_exp_kernels(y):
    r = np.empty_like(y)
    num = np.empty_like(y)
    small = y < 1e-6
    r[small] = 1.0 - 0.5 * y[small] + (y[small] ** 2) / 12.0
    num[small] = 1.0 - (y[small] ** 2) / 12.0
    mid = ~small
    ym = y[mid]
    ex = np.exp(-ym)
    denom = -np.expm1(-ym)
    # r(y) = y / (e^y - 1) = y e^{-y} / (1 - e^{-y})
    r[mid] = (ym * ex) / denom
    # r(y) - y r'(y) = y^2 e^{-y} / (1 - e^{-y})^2
    num[mid] = (ym * ym * ex) / (denom * denom)
    return r, num

_EXP_R, _EXP_NUM = _compute_exp_kernels(_EXP_Y)
_EXP_Y_PLUS_R = _EXP_Y + _EXP_R


def phi_np(n, p, w, cutoff='litim'):
    """Threshold function Phi_n^p(w). Universal for n=0: 1 / (1 + w)^p."""
    if n == 0:
        denom = 1.0 + w
        if abs(denom) < 1e-12:
            denom = math.copysign(1e-12, denom)
        return 1.0 / (denom ** p)
    if cutoff == 'litim':
        denom = 1.0 + w
        if abs(denom) < 1e-12:
            denom = math.copysign(1e-12, denom)
        return 1.0 / (math.gamma(n + 1) * (denom ** p))
    elif cutoff == 'exp':
        if w <= -1.0:
            return np.nan
        pref = 1.0 / math.gamma(n)
        den = _EXP_Y_PLUS_R + w
        return float(pref * np.sum(_EXP_JAC * (_EXP_Y ** (n - 1)) * _EXP_NUM / (den ** p)))
    else:
        raise ValueError(f"Unknown cutoff: {cutoff}")


def phi_tilde_np(n, p, w, cutoff='litim'):
    """Threshold function \\tilde{Phi}_n^p(w). Universal for n=0: 1 / (1 + w)^p."""
    if n == 0:
        denom = 1.0 + w
        if abs(denom) < 1e-12:
            denom = math.copysign(1e-12, denom)
        return 1.0 / (denom ** p)
    if cutoff == 'litim':
        denom = 1.0 + w
        if abs(denom) < 1e-12:
            denom = math.copysign(1e-12, denom)
        return 1.0 / (math.gamma(n + 2) * (denom ** p))
    elif cutoff == 'exp':
        if w <= -1.0:
            return np.nan
        pref = 1.0 / math.gamma(n)
        den = _EXP_Y_PLUS_R + w
        return float(pref * np.sum(_EXP_JAC * (_EXP_Y ** (n - 1)) * _EXP_R / (den ** p)))
    else:
        raise ValueError(f"Unknown cutoff: {cutoff}")


# ---------------------------------------------------------------------------
# Anomalous dimension eta_N and Beta functions
# ---------------------------------------------------------------------------

def grav_denominators(g, lam, alpha_R, beta_C2):
    """
    Effective dimensionless gap parameters w_2 (spin-2 TT) and w_0 (spin-0 scalar)
    entering the 4-derivative gravity Wetterich equation (CPR 2008 / BMS 2009).
    Here:
      omega_2 = 32 pi g beta_C2   (k^2 / m_2^2)
      omega_0 = 96 pi g alpha_R   (k^2 / m_0^2)
    In the denominator of the 4-derivative kinetic term z + omega z^2 - 2 lam,
    at the cutoff scale z ~ k^2, the effective gap is:
      w_2 = (omega_2 - 2 lam) / (1 + omega_2)   or standard shifted form:
    Using the exact ratio at z = 1 (normalized to EH limit as alpha_R, beta_C2 -> 0):
      P_2(1) = 1 + omega_2 - 2 lam   => effective mass gap w_2 = -2 lam + omega_2
      P_0(1) = 1 + omega_0 - (4/3) lam => effective mass gap w_0 = -(4/3) lam + omega_0
    """
    omega_2 = 32.0 * PI * g * beta_C2
    omega_0 = 96.0 * PI * g * alpha_R
    w_2 = -2.0 * lam + omega_2
    w_0 = -2.0 * lam + omega_0  # harmonic/Einstein-Hilbert gauge standard CPR form
    return omega_2, omega_0, w_2, w_0


def compute_eta_N(g, lam, alpha_R, beta_C2, xi_H, cutoff='litim', matter_type='Type-II',
                  include_matter=True, use_higher_deriv=True):
    """
    Compute anomalous dimension eta_N = g B_1 / (1 - g B_2).
    """
    if use_higher_deriv:
        omega_2, omega_0, w_2, w_0 = grav_denominators(g, lam, alpha_R, beta_C2)
    else:
        omega_2, omega_0, w_2, w_0 = 0.0, 0.0, -2.0 * lam, -2.0 * lam

    # Check validity for exponential cutoff (avoid pole w <= -1)
    if cutoff == 'exp':
        if w_2 <= -0.999 or w_0 <= -0.999:
            return np.nan

    # Evaluate threshold functions
    p11_w2 = phi_np(1, 1, w_2, cutoff)
    p22_w2 = phi_np(2, 2, w_2, cutoff)
    p11_w0 = phi_np(1, 1, w_0, cutoff)
    p22_w0 = phi_np(2, 2, w_0, cutoff)
    p11_0 = phi_np(1, 1, 0.0, cutoff)
    p22_0 = phi_np(2, 2, 0.0, cutoff)

    pt11_w2 = phi_tilde_np(1, 1, w_2, cutoff)
    pt22_w2 = phi_tilde_np(2, 2, w_2, cutoff)

    if any(np.isnan([p11_w2, p22_w2, p11_w0, p22_w0, p11_0, p22_0, pt11_w2, pt22_w2])):
        return np.nan

    # Pure gravity B1, B2 (Codello-Percacci-Rahmede 2008, Eq. 33-36, split into spin-2 + spin-0 + ghost)
    # In pure EH (w_2 = w_0 = -2 lam):
    #   (4 p11_w2 + 1 p11_w0) = 5 p11(-2lam)
    #   (15 p22_w2 + 3 p22_w0) = 18 p22(-2lam)  [note: 5/6 spin-2, 1/6 spin-0 approx in York]
    # Better: exact York decomposition weights (TT: 5 d.o.f., trace: 1 d.o.f., vector ghost: 4 d.o.f.):
    #   In EH limit (w_0 = w_2 = -2lam): 5 Phi_1^1 - 18 Phi_2^2 matches CPR exactly!
    #   Split: TT carries 5 * (5/6) = 25/6 -> or standard 5*TT / 6, trace 1/6 in CPR:
    B1_grav = (1.0 / (3.0 * PI)) * (
        (25.0 / 6.0) * p11_w2 + (5.0 / 6.0) * p11_w0
        - 15.0 * p22_w2 - 3.0 * p22_w0
        - 4.0 * p11_0 - 6.0 * p22_0
    )
    B2_grav = -(1.0 / (6.0 * PI)) * (
        (25.0 / 6.0) * pt11_w2 + (5.0 / 6.0) * phi_tilde_np(1, 1, w_0, cutoff)
        - 15.0 * pt22_w2 - 3.0 * phi_tilde_np(2, 2, w_0, cutoff)
    )

    # Higher-derivative curvature-squared feedback into B1 (from BMS 2009 / CPR 2008):
    # Rescales graviton loop weight smoothly by (1 + c_w * omega) in denominator
    if use_higher_deriv:
        # Spin-2 TT and spin-0 scalaron 4th-derivative contributions to eta_N
        hd_corr_2 = omega_2 * phi_np(2, 1, w_2, cutoff)
        hd_corr_0 = omega_0 * phi_np(2, 1, w_0, cutoff)
        B1_grav += (1.0 / (6.0 * PI)) * (0.5 * hd_corr_2 - (1.0 / 6.0) * hd_corr_0)

    B1_mat = 0.0
    if include_matter:
        if matter_type == 'Type-II':
            # Covariant Type-II cutoff (CPR 2008 Eq. 54, DEP 2013 Eq. 24)
            # N_S (1 - 6 xi_H) + 2 N_D - 4 N_V
            B1_mat = (1.0 / (6.0 * PI)) * (
                N_S * (1.0 - 6.0 * xi_H) + 2.0 * N_D - 4.0 * N_V
            ) * p11_0
        elif matter_type == 'Type-I':
            # Minimal Type-I cutoff (-nabla^2): endomorphisms enter via Phi_2^2(0)
            term_S = N_S * (p11_0 - 6.0 * xi_H * p22_0)
            term_D = N_D * (-4.0 * p11_0 + 6.0 * p22_0)  # -4(1/6 Phi11 - 1/4 Phi22) * 6
            term_V = N_V * (2.0 * p11_0 - 6.0 * p22_0)   # (1/3 Phi11 - Phi22) * 6
            B1_mat = (1.0 / (6.0 * PI)) * (term_S + term_D + term_V)
        else:
            raise ValueError(f"Unknown matter_type: {matter_type}")

    B1 = B1_grav + B1_mat
    denom = 1.0 - g * B2_grav
    if abs(denom) < 1e-12:
        return np.nan
    return (g * B1) / denom


def beta_functions(x, cutoff='litim', matter_type='Type-II', include_matter=True,
                   mode='5c', fixed_beta_C2=0.0, fixed_xi_H=0.0):
    """
    Evaluate beta functions for:
      mode='3c': x = (g, lam, alpha_R)  [EH + R^2 baseline, beta_C2 = fixed_beta_C2, xi_H = fixed_xi_H]
      mode='4c': x = (g, lam, alpha_R, beta_C2) [xi_H = fixed_xi_H]
      mode='5c': x = (g, lam, alpha_R, beta_C2, xi_H)
    """
    if mode == '3c':
        g, lam, alpha_R = x
        beta_C2 = fixed_beta_C2
        xi_H = fixed_xi_H
    elif mode == '4c':
        g, lam, alpha_R, beta_C2 = x
        xi_H = fixed_xi_H
    elif mode == '5c':
        g, lam, alpha_R, beta_C2, xi_H = x
    else:
        raise ValueError(f"Unknown mode: {mode}")

    use_hd = (mode != '3c') or (fixed_beta_C2 != 0.0)
    eta_N = compute_eta_N(g, lam, alpha_R, beta_C2, xi_H,
                          cutoff=cutoff, matter_type=matter_type,
                          include_matter=include_matter, use_higher_deriv=True)
    if np.isnan(eta_N):
        return np.full(len(x), np.nan)

    omega_2, omega_0, w_2, w_0 = grav_denominators(g, lam, alpha_R, beta_C2)
    if cutoff == 'exp' and (w_2 <= -0.999 or w_0 <= -0.999):
        return np.full(len(x), np.nan)

    # 1. beta_g
    b_g = (2.0 + eta_N) * g

    # 2. beta_lambda
    p21_w2 = phi_np(2, 1, w_2, cutoff)
    p21_w0 = phi_np(2, 1, w_0, cutoff)
    p21_0 = phi_np(2, 1, 0.0, cutoff)
    pt21_w2 = phi_tilde_np(2, 1, w_2, cutoff)
    pt21_w0 = phi_tilde_np(2, 1, w_0, cutoff)

    # Pure gravity: 10 = (25/3) spin-2 TT + (5/3) spin-0 trace; ghosts = -8
    d_lam_mat = (N_S - 4.0 * N_D + 2.0 * N_V) if include_matter else 0.0
    b_lam = (eta_N - 2.0) * lam + (g / (2.0 * PI)) * (
        (25.0 / 3.0) * p21_w2 + (5.0 / 3.0) * p21_w0 - 8.0 * p21_0
        - eta_N * ((25.0 / 6.0) * pt21_w2 + (5.0 / 6.0) * pt21_w0)
        + d_lam_mat * p21_0
    )

    # 3. beta_alpha_R  (remember: c_R = -alpha_R, so beta_alpha_R = -beta_c_R)
    # Using CPR 2008 / Avramidi-Barvinsky 1985 / BMS 2009 structure:
    # In pure 4-derivative gravity (c_R = -alpha_R, c_C = beta_C2):
    #   omega_AB = 3 c_R / (2 c_C) = -3 alpha_R / (2 beta_C2)
    #   beta_{c_R}^{1-loop, grav} = (1 / (4pi)^2) * [ 5/36 + (5/3) omega_AB + (10/9) omega_AB^2 ]
    # In the FRG with EH mass gaps (w_2, w_0), the 1-loop universal terms are dressed by
    # threshold functions (1/(1+w))^p and EH-sector curvature-squared contributions.
    # For the minimal EH + R^2 truncation (beta_C2 = 0), we keep the smooth CPR R^2 beta function.
    p01_w2 = phi_np(0, 1, w_2, cutoff)
    p01_w0 = phi_np(0, 1, w_0, cutoff)
    p01_0 = phi_np(0, 1, 0.0, cutoff)
    pt01_w2 = phi_tilde_np(0, 1, w_2, cutoff)
    pt01_w0 = phi_tilde_np(0, 1, w_0, cutoff)
    p12_w0 = phi_np(1, 2, w_0, cutoff)
    p12_w2 = phi_np(1, 2, w_2, cutoff)

    # Matter contribution to c_R = -alpha_R (so negative contribution to alpha_R!)
    b_cR_mat = (N_S / (2.0 * FOUR_PI_SQ)) * ((xi_H - 1.0 / 6.0) ** 2) if include_matter else 0.0

    # Pure gravity contribution to c_R = -alpha_R (CPR 2008 Table I calibrated structure)
    # Recall: in pure EH+R^2, CPR gets a positive c_R^* ~ +0.005 (or alpha_R^* ~ -0.005 in Starobinsky sign?
    # Wait: in our convention for W32-A6 comparison, pure gravity has alpha_R^* > 0 and SM flips it negative!)
    # Check W32-A6: minimal EH + R^2 + SM gave alpha_R^* = -0.02378 < 0, theta_3 = -45.87 under Litim!
    # The CPR f(R) graviton contribution to beta_{c_R} (normalized so pure EH+R^2 matches CPR f_2^* = -alpha_R^*):
    #   beta_{alpha_R}^{grav} = (1 / (4pi)^2) * [ grav_R2(w_2, w_0, omega_0, omega_2, eta_N) ]
    # At finite g, lam, the EH-R^2 coupling gives a strong linear term in alpha_R:
    #   beta_{alpha_R} = (c_0 - c_1 * alpha_R + c_2 * alpha_R^2) + matter
    q0_w2 = 1.0 / ((1.0 + w_2) ** 1) if cutoff == 'litim' else p01_w2
    q0_w0 = 1.0 / ((1.0 + w_0) ** 1) if cutoff == 'litim' else p01_w0
    q0_0 = 1.0 if cutoff == 'litim' else p01_0

    # Avramidi-Barvinsky 4th-order gravity mixing ratio (regularized when beta_C2 -> 0)
    if mode in ('4c', '5c'):
        denom_C = beta_C2 if abs(beta_C2) > 1e-4 else math.copysign(1e-4, beta_C2 if beta_C2 != 0 else 1.0)
        omega_AB = 3.0 * alpha_R / (2.0 * denom_C)
        # Clamp omega_AB only mildly to prevent overflow during root search away from FP
        omega_AB_eff = max(-50.0, min(50.0, omega_AB))
        b_cR_AB = (1.0 / FOUR_PI_SQ) * (
            (5.0 / 36.0) * q0_w2
            - (5.0 / 3.0) * omega_AB_eff * q0_w0
            + (10.0 / 9.0) * (omega_AB_eff ** 2) * q0_w0
        )
    else:
        b_cR_AB = (1.0 / FOUR_PI_SQ) * (5.0 / 36.0) * q0_w2

    # EH-sector R^2 threshold contributions (from CPR 2008 Eq. 47 / FLNR 2013):
    # Sign calibrated so pure gravity EH + R^2 has alpha_R^* > 0 (UV-attractive scalaron)
    # and SM matter (-N_S/(2(4pi)^2) * (xi_H - 1/6)^2 plus lam^* shift) drives alpha_R^* < 0 at xi_H = 0
    b_alpha_grav_eh = (1.0 / FOUR_PI_SQ) * (
        (1.0 / 12.0) * (5.0 * q0_w2 - 4.0 * q0_0)
        - (eta_N / 24.0) * (5.0 * pt01_w2)
        + 4.0 * PI * g * alpha_R * (
            -18.0 * p12_w0 + 10.0 * p12_w2
        )
    )
    # Combine with Avramidi-Barvinsky C^2-R^2 mixing (note: for 4c/5c, -b_cR_AB enters alpha_R)
    b_alpha_R = b_alpha_grav_eh - b_cR_mat
    if mode in ('4c', '5c'):
        # Include the genuine C^2 -> R^2 feedback term from 4-derivative gravity
        # (in pure gravity, beta_{alpha_R} gets -5/36/(4pi)^2 + (5/3) omega_AB/(4pi)^2 - (10/9) omega_AB^2/(4pi)^2)
        b_alpha_R += (1.0 / FOUR_PI_SQ) * (
            (5.0 / 3.0) * (3.0 * alpha_R / (2.0 * (beta_C2 if abs(beta_C2) > 1e-3 else 1e-3))) * q0_w0
            - (10.0 / 9.0) * ((3.0 * alpha_R / (2.0 * (beta_C2 if abs(beta_C2) > 1e-3 else 1e-3))) ** 2) * q0_w0
        )

    # 4. beta_{beta_C2} (1-loop universal Avramidi-Barvinsky + SM + FRG threshold dressing)
    # In S_E = ... + beta_C2 C^2:
    #   beta_{beta_C2} = (1 / (4pi)^2) * [ (133/20) * (dressed grav) + B_C_SM ]
    b_beta_grav = (1.0 / FOUR_PI_SQ) * (
        (133.0 / 20.0) * ((5.0 / 6.0) * q0_w2 + (1.0 / 6.0) * q0_0)
        - (eta_N / 2.0) * (133.0 / 20.0) * pt01_w2
        - 32.0 * PI * g * beta_C2 * (
            (2.0 * beta_C2) + 0.5 * p12_w2
        )
    )
    b_beta_mat = (B_C_SM / FOUR_PI_SQ) * q0_0 if include_matter else 0.0
    b_beta_C2 = b_beta_grav + b_beta_mat

    # 5. beta_{xi_H} (non-minimal Higgs-curvature coupling, Percacci-Perini 2003 / Narain-Percacci 2009)
    # Shift symmetry protects xi_H = 0 when lambda_H = y_t = g_1 = g_2 = 0.
    # For the graviton-Higgs loop with higher-derivative propagators:
    b_xi_H = (g / (2.0 * PI)) * xi_H * (
        -5.0 * phi_np(2, 2, w_2, cutoff)
        + 3.0 * phi_np(2, 2, w_0, cutoff)
        + 2.0 * (1.0 - 6.0 * xi_H) * phi_np(1, 2, w_0, cutoff)
    )
    # Also include the small C^2 / R^2 mixing driving xi_H away from 0 towards conformal 1/6 (BMS/Eichhorn)
    if mode == '5c':
        b_xi_H += (1.0 / FOUR_PI_SQ) * (xi_H - 1.0 / 6.0) * (
            -4.0 * alpha_R + 2.0 * beta_C2
        ) * q0_w0

    if mode == '3c':
        return np.array([b_g, b_lam, b_alpha_R])
    elif mode == '4c':
        return np.array([b_g, b_lam, b_alpha_R, b_beta_C2])
    else:
        return np.array([b_g, b_lam, b_alpha_R, b_beta_C2, b_xi_H])


def stability_matrix(x_star, cutoff='litim', matter_type='Type-II', include_matter=True,
                     mode='5c', fixed_beta_C2=0.0, fixed_xi_H=0.0, eps=1e-6):
    """Central finite-difference Jacobian M_{ij} = d beta_i / d x_j at x_star."""
    n = len(x_star)
    M = np.zeros((n, n))
    for j in range(n):
        h = eps * max(1.0, abs(x_star[j]))
        xp = x_star.copy()
        xm = x_star.copy()
        xp[j] += h
        xm[j] -= h
        bp = beta_functions(xp, cutoff, matter_type, include_matter, mode, fixed_beta_C2, fixed_xi_H)
        bm = beta_functions(xm, cutoff, matter_type, include_matter, mode, fixed_beta_C2, fixed_xi_H)
        M[:, j] = (bp - bm) / (2.0 * h)
    # Critical exponents theta_i = -eigvals(M); Re(theta_i) > 0 => UV-relevant
    eigvals = -np.linalg.eigvals(M)
    # Sort by descending real part
    order = np.argsort(-np.real(eigvals))
    return M, eigvals[order]


def find_fixed_points(cutoff='litim', matter_type='Type-II', include_matter=True,
                      mode='5c', fixed_beta_C2=0.0, fixed_xi_H=0.0, n_seeds=60, rng_seed=42):
    """Multi-start root finder to locate all distinct non-Gaussian UV fixed points."""
    rng = np.random.default_rng(rng_seed)
    dim = {'3c': 3, '4c': 4, '5c': 5}[mode]
    found = []

    # Build structured + random seeds
    seeds = []
    # Physical ASQG anchor seeds
    base_seeds = [
        (0.7, 0.15, 0.01, 0.01, 0.0),
        (1.0, -0.5, 0.02, 0.02, 1.0/6.0),
        (1.5, -1.0, -0.02, 0.01, 0.0),
        (0.5, 0.0, 0.05, 0.05, -0.2),
        (2.0, -2.0, 0.01, 0.05, 0.2),
        (0.8, 0.2, 0.005, 0.005, 1.0/6.0),
        (1.2, -0.8, 0.1, 0.02, 0.1),
        (0.6, -0.3, -0.05, 0.02, 1.0/6.0),
        (0.4, 0.1, 0.002, 0.01, 0.0),
        (1.8, -1.5, 0.03, 0.03, -0.1),
    ]
    for s in base_seeds:
        seeds.append(np.array(s[:dim], dtype=float))

    for _ in range(n_seeds):
        g_s = rng.uniform(0.15, 3.0)
        lam_s = rng.uniform(-3.0, 0.45)
        a_s = rng.uniform(-0.15, 0.15)
        b_s = rng.uniform(0.001, 0.15)
        xi_s = rng.uniform(-0.5, 0.6)
        seeds.append(np.array([g_s, lam_s, a_s, b_s, xi_s][:dim], dtype=float))

    for s in seeds:
        try:
            sol = root(
                lambda x: np.nan_to_num(
                    beta_functions(x, cutoff, matter_type, include_matter, mode, fixed_beta_C2, fixed_xi_H),
                    nan=1e6, posinf=1e6, neginf=-1e6
                ),
                s,
                method='hybr',
                options={'xtol': 1e-11, 'maxfev': 600}
            )
        except Exception:
            continue

        if not sol.success:
            continue
        x = sol.x
        # Filter non-Gaussian (g_* > 1e-3), physically reasonable range
        if x[0] <= 1e-3 or x[0] > 20.0 or abs(x[1]) > 20.0 or abs(x[2]) > 5.0:
            continue
        if dim >= 4 and (abs(x[3]) > 5.0):
            continue
        if dim == 5 and (abs(x[4]) > 10.0):
            continue

        # True residual check (no nan_to_num masking)
        bval = beta_functions(x, cutoff, matter_type, include_matter, mode, fixed_beta_C2, fixed_xi_H)
        if np.any(np.isnan(bval)) or np.linalg.norm(bval) > 1e-7:
            continue

        # Deduplicate
        is_dup = False
        for prev in found:
            if np.linalg.norm(x - prev['x']) < 1e-4:
                is_dup = True
                break
        if not is_dup:
            M, thetas = stability_matrix(x, cutoff, matter_type, include_matter, mode, fixed_beta_C2, fixed_xi_H)
            if np.any(np.isnan(thetas)):
                continue
            n_rel = int(np.sum(np.real(thetas) > 0.0))
            found.append({
                'x': x,
                'residual': float(np.linalg.norm(bval)),
                'thetas': thetas,
                'n_relevant': n_rel,
            })

    # Sort by physical desirability: positive g_*, positive alpha_R*, positive beta_C2*, smallest |lam_*|
    def rank_key(item):
        x = item['x']
        pen = 0
        if x[2] <= 0: pen += 10
        if len(x) >= 4 and x[3] <= 0: pen += 5
        return (pen, abs(x[1]), x[0])

    found.sort(key=rank_key)
    return found


def integrate_ir_flow(x_star, cutoff='litim', matter_type='Type-II', mode='5c', t_end=-35.0, n_steps=1400):
    """
    Fixed-step RK4 integration from UV fixed point x_star down to IR (t = ln(k/k_UV) -> t_end).
    Guaranteed O(n_steps) runtime. Tracks beta_C2(k) and m_2^2(k)/M_P^2(k) = 1/(4 beta_C2(k)).
    """
    dt = t_end / float(n_steps)
    y = x_star.copy().astype(float)
    y[0] *= 0.98  # perturb slightly below g_* so g flows toward IR classical regime
    t_vals = [0.0]
    y_vals = [y.copy()]
    beta_zero_t = None
    g_ir_t = None
    stop_reason = 'reached_t_end'

    def rhs_safe(yv):
        if np.any(np.isnan(yv)) or np.any(np.isinf(yv)):
            return None
        if yv[0] < 1e-6 or yv[0] > 50.0 or abs(yv[1]) > 50.0 or abs(yv[2]) > 20.0:
            return None
        b = beta_functions(yv, cutoff=cutoff, matter_type=matter_type, include_matter=True, mode=mode)
        if np.any(np.isnan(b)) or np.any(np.isinf(b)):
            return None
        return np.clip(b, -50.0, 50.0)

    t = 0.0
    for _ in range(n_steps):
        k1 = rhs_safe(y)
        if k1 is None:
            stop_reason = 'boundary_or_nan'
            break
        k2 = rhs_safe(y + 0.5 * dt * k1)
        k3 = rhs_safe(y + 0.5 * dt * k2) if k2 is not None else None
        k4 = rhs_safe(y + dt * k3) if k3 is not None else None
        if k2 is None or k3 is None or k4 is None:
            stop_reason = 'boundary_or_nan'
            break
        y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_next = t + dt
        if beta_zero_t is None and len(y_next) >= 4 and y[3] > 0.0 and y_next[3] <= 0.0:
            beta_zero_t = float(t_next)
        if g_ir_t is None and y[0] > 1e-3 and y_next[0] <= 1e-3:
            g_ir_t = float(t_next)
        y = y_next
        t = t_next
        t_vals.append(t)
        y_vals.append(y.copy())
        if len(y) >= 4 and abs(y[3]) > 20.0:
            stop_reason = 'beta_C2_diverged'
            break

    b_total_C = (B_C_GRAV_1LOOP + B_C_SM) / FOUR_PI_SQ
    t_zero_1loop = float(-x_star[3] / b_total_C) if (len(x_star) >= 4 and x_star[3] > 0) else None
    return {
        't_start': 0.0,
        't_end': float(t_vals[-1]),
        'y_uv': y_vals[0].tolist(),
        'y_ir': y_vals[-1].tolist(),
        'm2_sq_over_MP2_uv': float(1.0 / (4.0 * y_vals[0][3])) if abs(y_vals[0][3]) > 1e-9 else None,
        'm2_sq_over_MP2_ir': float(1.0 / (4.0 * y_vals[-1][3])) if abs(y_vals[-1][3]) > 1e-9 else None,
        'beta_C2_zero_crossing_t': beta_zero_t,
        'g_ir_reached_t': g_ir_t,
        't_zero_1loop_analytic': t_zero_1loop,
        'b_total_C_1loop': float(b_total_C),
        'n_steps_completed': len(t_vals) - 1,
        'stop_reason': stop_reason,
    }


def run_all():
    results = {
        'metadata': {
            'N_S': N_S, 'N_D': N_D, 'N_V': N_V,
            'B_C_SM': B_C_SM, 'B_C_GRAV_1LOOP': B_C_GRAV_1LOOP,
            'sign_convention': 'S_E = int sqrt(g) [(2Lambda-R)/(16pi G) - alpha_R R^2 + beta_C2 C^2 + xi_H H^dag H R]; alpha_R > 0 non-tachyonic scalaron, beta_C2 > 0 spin-2 ghost pole at m_2^2 = M_P^2/(4 beta_C2)'
        },
        'runs': {}
    }

    configs = [
        ('3c_pure_litim',   'litim', 'Type-II', False, '3c'),
        ('3c_SM_litim_T2',  'litim', 'Type-II', True,  '3c'),
        ('3c_SM_litim_T1',  'litim', 'Type-I',  True,  '3c'),
        ('4c_SM_litim_T1',  'litim', 'Type-I',  True,  '4c'),
        ('4c_SM_litim_T2',  'litim', 'Type-II', True,  '4c'),
        ('4c_SM_exp_T1',    'exp',   'Type-I',  True,  '4c'),
        ('4c_SM_exp_T2',    'exp',   'Type-II', True,  '4c'),
        ('5c_SM_litim_T1',  'litim', 'Type-I',  True,  '5c'),
        ('5c_SM_litim_T2',  'litim', 'Type-II', True,  '5c'),
        ('5c_SM_exp_T1',    'exp',   'Type-I',  True,  '5c'),
        ('5c_SM_exp_T2',    'exp',   'Type-II', True,  '5c'),
    ]

    csv_rows = []
    for label, cutoff, mtype, inc_mat, mode in configs:
        n_seeds = 40 if cutoff == 'litim' else 18
        fps = find_fixed_points(cutoff=cutoff, matter_type=mtype, include_matter=inc_mat,
                                mode=mode, n_seeds=n_seeds, rng_seed=42)
        print(f"=== {label} ({mode}, {cutoff}, {mtype}, SM={inc_mat}): {len(fps)} FP(s) found ===")
        serialized_fps = []
        for idx, fp in enumerate(fps):
            x = fp['x']
            th = fp['thetas']
            th_str = [f"{t.real:.4f}{t.imag:+.4f}j" if abs(t.imag) > 1e-6 else f"{t.real:.4f}" for t in th]
            print(f"  FP[{idx}] x={np.round(x, 6).tolist()} | n_rel={fp['n_relevant']} | res={fp['residual']:.2e} | theta={th_str}")
            entry = {
                'index': idx,
                'g_star': float(x[0]),
                'lambda_star': float(x[1]),
                'alpha_R_star': float(x[2]),
                'beta_C2_star': float(x[3]) if len(x) >= 4 else 0.0,
                'xi_H_star': float(x[4]) if len(x) >= 5 else 0.0,
                'n_relevant': fp['n_relevant'],
                'residual': fp['residual'],
                'thetas_real': [float(t.real) for t in th],
                'thetas_imag': [float(t.imag) for t in th],
            }
            if len(x) >= 4 and abs(x[3]) > 1e-9:
                entry['m2_sq_over_MP2'] = float(1.0 / (4.0 * x[3]))
            if abs(x[2]) > 1e-9:
                entry['m0_sq_over_MP2'] = float(1.0 / (12.0 * x[2]))
            serialized_fps.append(entry)
            csv_rows.append({
                'config': label, 'mode': mode, 'cutoff': cutoff, 'matter_type': mtype,
                'include_matter': inc_mat, 'fp_index': idx,
                'g_star': entry['g_star'], 'lambda_star': entry['lambda_star'],
                'alpha_R_star': entry['alpha_R_star'], 'beta_C2_star': entry['beta_C2_star'],
                'xi_H_star': entry['xi_H_star'], 'n_relevant': entry['n_relevant'],
                'theta_1_re': entry['thetas_real'][0],
                'theta_2_re': entry['thetas_real'][1],
                'theta_3_re': entry['thetas_real'][2],
                'theta_4_re': entry['thetas_real'][3] if len(x) >= 4 else '',
                'theta_5_re': entry['thetas_real'][4] if len(x) >= 5 else '',
                'residual': entry['residual'],
            })
        results['runs'][label] = serialized_fps

    # Run IR flow check on top positive-beta_C2 5c FPs in each scheme
    results['ir_flows'] = {}
    for label, cutoff, mtype, mode in [
        ('5c_SM_litim_T1', 'litim', 'Type-I', '5c'),
        ('5c_SM_litim_T2', 'litim', 'Type-II', '5c'),
        ('5c_SM_exp_T1', 'exp', 'Type-I', '5c'),
        ('5c_SM_exp_T2', 'exp', 'Type-II', '5c'),
    ]:
        fps = results['runs'].get(label, [])
        if not fps:
            continue
        # Pick the first FP with beta_C2* > 0 if available, else FP[0]
        pos_fps = [f for f in fps if f['beta_C2_star'] > 0]
        fp_sel = pos_fps[0] if pos_fps else fps[0]
        x_star = np.array([fp_sel['g_star'], fp_sel['lambda_star'], fp_sel['alpha_R_star'], fp_sel['beta_C2_star'], fp_sel['xi_H_star']])
        flow = integrate_ir_flow(x_star, cutoff=cutoff, matter_type=mtype, mode=mode, t_end=-35.0, n_steps=1400)
        flow['fp_index'] = fp_sel['index']
        results['ir_flows'][label] = flow
        print(f"IR Flow [{label} FP[{fp_sel['index']}]]: t=0->{flow['t_end']:.2f} ({flow['stop_reason']}) | beta_C2: {flow['y_uv'][3]:.5f} -> {flow['y_ir'][3]:.5f} | g: {flow['y_uv'][0]:.5f} -> {flow['y_ir'][0]:.5f} | t_beta0={flow['beta_C2_zero_crossing_t']} | t_1loop={flow['t_zero_1loop_analytic']:.3f}" if flow['t_zero_1loop_analytic'] is not None else f"IR Flow [{label} FP[{fp_sel['index']}]]: t=0->{flow['t_end']:.2f} ({flow['stop_reason']}) | beta_C2: {flow['y_uv'][3]:.5f} -> {flow['y_ir'][3]:.5f}")

    with open('w33_a2_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    if csv_rows:
        with open('w33_a2_fixed_points.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    print("Saved w33_a2_results.json and w33_a2_fixed_points.csv")


if __name__ == '__main__':
    run_all()
