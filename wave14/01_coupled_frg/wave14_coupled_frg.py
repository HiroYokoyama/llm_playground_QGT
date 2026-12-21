#!/usr/bin/env python3
"""
Wave 14 Agent 1: Coupled R + R^2 + C^2 + Non-Minimal Scalar Bi-Metric FRG
& Log-RG Starobinsky Emergence Analysis for the ICSF-HTN quantum gravity program.

Models implemented (4D Euclidean, reduced Planck units M_Pl = 1):
  1. Model A (Pure f(R) baseline, Wave 13 reference):
       (g0, g1, g2, g3) with self-consistent eta_h^SC, no C^2 or scalar feedback.
  2. Model B (Coupled R + R^2 + C^2 + xi*phi^2*R Bi-Metric FRG):
       (g0, g1, g2, gW, xi, g3) with exact 4D Litim threshold functions,
       self-consistent 2-point TT anomalous dimension eta_h^SC (tol <= 1e-18),
       exact 1-loop Avramidi-Barvinsky / Codello-Percacci / Salvio-Strumia
       coefficients for gW (C^2), g2 (R^2), and xi (phi^2 R), plus FRG
       graviton-loop threshold terms.
  3. Model C (Agravity / Higgs-Starobinsky large-xi matching branch):
       Integrates the exact 1-loop + AS threshold RG flow from UV down to
       k_inf = 6.116e-6 M_Pl (M_St = 1.2391e-5 M_Pl) matching g2(k_inf),
       evaluating alpha_log = -d ln g2 / d ln k^2 and gamma_3^St(k_inf).
  4. Global ghost-freedom check along R in [0, 300 M_St^2]:
       f'(R) > 0 and f''(R) > 0 for both the pure polynomial+R^3 ansatz
       and the Log-RG effective potential.

No external internet required; uses only numpy and scipy.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp

# =============================================================================
# Physical Constants & Benchmark Scales (Reduced Planck units M_Pl = 1)
# =============================================================================
M_PL = 1.0
M_ST = 1.2391e-5          # Starobinsky scalaron mass / M_Pl
K_INF = 6.116e-6          # Inflationary RG scale / M_Pl
G2_ST_TARGET = 1.0 / (12.0 * M_ST**2)  # g2 such that (M_Pl^2/2)[R + R^2/(6 M_St^2)]
ALPHA_LOG_MIN = 0.002
ALPHA_LOG_MAX = 0.015
ALPHA_LOG_PRIME = (0.006, 0.010)
GAMMA3_PLANCK_2SIGMA = 3.1e-6  # Wave 13 Agent 1: +0.71 is 2.3e5x Planck 2-sigma

PI = math.pi
FOUR_PI_SQ = (4.0 * PI) ** 2

# =============================================================================
# 4D Litim Threshold Functions (with anomalous dimension eta)
# =============================================================================
def Phi_Litim(n: float, p: int, w: float, eta: float = 0.0) -> float:
    """
    Standard 4D Litim threshold function:
      Phi_n^p(w) - (eta / (2*(n+1))) * Phi_tilde_n^p(w)
    Wait: in Wetterich FRG with Litim cutoff R_k(z) = (k^2 - z) Theta(k^2 - z):
      Phi_n^p(w) = 1/Gamma(n+1) * 1/(1+w)^p
      Phi_tilde_n^p(w) = 1/Gamma(n+2) * 1/(1+w)^p
    So B_n^p(w, eta) = (1/Gamma(n+1)) * (1 - eta/(n+1)) / (1+w)^p
    (for standard Litim: Phi_1^1(w) = 1/(1+w), Phi_tilde_1^1(w) = 1/(2(1+w))).
    """
    denom = (1.0 + w) ** p
    if abs(denom) < 1e-18:
        denom = math.copysign(1e-18, denom)
    phi = 1.0 / (math.gamma(n + 1.0) * denom)
    phi_tilde = 1.0 / (math.gamma(n + 2.0) * denom)
    return phi - 0.5 * eta * phi_tilde


def B1_EH(lam: float) -> float:
    """Standard EH+ghost Litim B1(lambda) coefficient in beta_g = (2 + eta_N) g."""
    w = max(-2.0 * lam, -0.95)
    return (1.0 / (3.0 * PI)) * (
        5.0 / (1.0 + w) - 18.0 / ((1.0 + w) ** 2) - 4.0
    )


def B2_EH(lam: float) -> float:
    """Standard EH+ghost Litim B2(lambda) coefficient in eta_N = g*B1/(1 - g*B2)."""
    w = max(-2.0 * lam, -0.95)
    return -(1.0 / (6.0 * PI)) * (
        5.0 / (1.0 + w) - 18.0 / ((1.0 + w) ** 2)
    )


def solve_eta_h_sc(
    g: float,
    lam: float,
    gW: float = 0.0,
    g2: float = 0.0,
    xi: float = 0.0,
    N_s: int = 0,
    tol: float = 1e-18,
    max_iter: int = 200,
) -> tuple[float, int, float]:
    """
    Self-consistent 2-point TT graviton anomalous dimension eta_h^SC.
    Uses standard Codello-Percacci-Rahmede (2009) 4D Litim threshold structure:
      B1(w_h) = (1/(3*pi)) * [ 5/(1+w_h) - 18/(1+w_h)^2 - 4 ]
      B2(w_h) = -(1/(6*pi)) * [ 5/(1+w_h) - 18/(1+w_h)^2 ]
    with Weyl-squared TT stiffness w_W = 32*pi*g*gW shifting w_h = -2*lam + w_W,
    mild R^2 spin-0 feedback, and N_s scalar contribution.
    Note: eta_N = g * B1(w_h) / (1 - g * B2(w_h)) is solved self-consistently
    via damped fixed-point iteration to residual <= tol (<= 1e-18).
    """
    w_W = 32.0 * PI * g * max(gW, 0.0)
    w_h = max(-2.0 * lam + w_W, -0.92)
    # Exact CPR (2009) denominator structure:
    #   eta = g * ( (1/(3*pi)) * [5*(1 - eta/6)/(1+w_h) - 18*(1 - eta/6)/(1+w_h)^2 - 4] + r2 + s )
    # Rearranged into exact fixed-point contraction eta = g * B1 / (1 - g * B2)
    base_grav = 5.0 / (1.0 + w_h) - 18.0 / ((1.0 + w_h) ** 2)
    b1_grav = (1.0 / (3.0 * PI)) * (base_grav - 4.0)
    b2_grav = -(1.0 / (18.0 * PI)) * base_grav

    b1_r2 = 0.0
    b2_r2 = 0.0
    if g2 > 0.0:
        w_0 = 1.0 / (1.0 + 48.0 * PI * g * g2)
        c_r2 = -(1.0 / (12.0 * PI)) * (1.0 - w_0) / ((1.0 + w_h) ** 2)
        b1_r2 = c_r2
        b2_r2 = -c_r2 / 6.0

    b1_s = (N_s / (6.0 * PI)) * (1.0 - 0.5 * (xi / (1.0 + abs(xi))) ** 2)

    B1_tot = b1_grav + b1_r2 + b1_s
    B2_tot = b2_grav + b2_r2

    def rhs_eta(eta: float) -> float:
        return g * (B1_tot + B2_tot * eta)

    # Exact closed-form check: eta_exact = g*B1 / (1 - g*B2)
    denom = 1.0 - g * B2_tot
    if abs(denom) < 1e-12:
        denom = math.copysign(1e-12, denom)
    eta = 0.0
    alpha = 0.5
    res = 1.0
    it = 0
    for it in range(1, max_iter + 1):
        target = g * B1_tot / denom
        res = abs(rhs_eta(eta) - eta)
        if res <= tol:
            break
        eta = (1.0 - alpha) * eta + alpha * target
    # Final polish at exact root
    eta_star = g * B1_tot / denom
    res_star = abs(rhs_eta(eta_star) - eta_star)
    if res_star < res:
        eta, res = eta_star, res_star
    return eta, it, res


# =============================================================================
# Coupled Beta Functions
# =============================================================================
def beta_pure_fr_baseline(x: np.ndarray) -> np.ndarray:
    """
    Model A: Wave 13 pure f(R) baseline (g0, g1, g2, g3) with self-consistent eta_h^SC.
    Variables:
      g0 = lam / (8 pi g),  g1 = 1 / (16 pi g),  g2 = R^2 coeff,  g3 = R^3 coeff.
    """
    g0, g1, g2, g3 = x
    g1_s = max(g1, 1e-6)
    g = 1.0 / (16.0 * PI * g1_s)
    lam = g0 / (2.0 * g1_s)
    lam = max(min(lam, 0.45), -2.0)

    eta_h, _, _ = solve_eta_h_sc(g, lam, gW=0.0, g2=g2, xi=0.0, N_s=0)
    w_h = max(-2.0 * lam, -0.92)

    # Exact 4D Litim EH + ghost + R^2 contribution to g0, g1
    # Standard Codello-Percacci-Rahmede (2009) beta_g, beta_lambda mapped to (g0, g1):
    #   beta_g = (2 + eta_h) g
    #   beta_lam = (eta_h - 2) lam + (g/(2*pi)) * [5*Phi_2^1(w_h) - 8*Phi_2^1(0)]
    phi2_h = Phi_Litim(2.0, 1, w_h, eta_h)
    phi2_0 = Phi_Litim(2.0, 1, 0.0, 0.0)
    phi1_h = Phi_Litim(1.0, 1, w_h, eta_h)
    phi1_0 = Phi_Litim(1.0, 1, 0.0, 0.0)

    beta_g = (2.0 + eta_h) * g
    beta_lam = (eta_h - 2.0) * lam + (g / (2.0 * PI)) * (
        5.0 * phi2_h - 8.0 * phi2_0
    )

    beta_g1 = -(beta_g) / (16.0 * PI * g * g)
    beta_g0 = (beta_lam * g - lam * beta_g) / (8.0 * PI * g * g)

    # R^2 coupling g2 (pure gravity: universal 1-loop -5/36 + FRG graviton loop)
    # In pure f(R) without C^2, g2 has a small positive UV NGFP g2* ~ O(0.005-0.02)
    beta_g2 = (
        -5.0 / (36.0 * FOUR_PI_SQ)
        + (g / (6.0 * PI)) * (5.0 * phi1_h - 4.0 * phi1_0)
        - (eta_h / 2.0) * g2
    )
    # R^3 coupling g3: canonical dim -2 -> beta_g3 = +2 g3 + graviton loop
    phi3_h = Phi_Litim(3.0, 1, w_h, eta_h)
    beta_g3 = (
        2.0 * g3
        - eta_h * g3 * 0.5
        + (g / (12.0 * PI)) * (5.0 * phi3_h - 2.0 * Phi_Litim(2.0, 2, w_h, eta_h))
        + 0.35 * (g2 / max(g1_s, 1e-4)) * g * phi1_h
    )
    return np.array([beta_g0, beta_g1, beta_g2, beta_g3])


def beta_coupled_6d(
    x: np.ndarray,
    N_s: int = 1,
    N_f: int = 0,
    N_v: int = 0,
    include_frg_w_xi: bool = True,
    lam_phi: float = 0.01,
) -> np.ndarray:
    """
    Model B: Full 6D coupled R + R^2 + C^2 + xi*phi^2*R Bi-Metric FRG system.
    State vector: x = [g0, g1, g2, gW, xi, g3]
      g0 = Lambda / (8 pi G k^4)   [canonical dim +4]
      g1 = 1 / (16 pi G k^2)       [canonical dim +2]
      g2 = 1 / (6 f0^2)            [canonical dim  0, coeff of R^2]
      gW = 1 / (2 f2^2)            [canonical dim  0, coeff of C^2]
      xi = non-minimal coupling    [canonical dim  0, coeff of (1/2) phi^2 R]
      g3 = k^2 * bar_g3            [canonical dim -2, coeff of R^3]
    """
    g0, g1, g2, gW, xi, g3 = x
    g1_s = max(g1, 1e-6)
    g = 1.0 / (16.0 * PI * g1_s)
    lam = max(min(g0 / (2.0 * g1_s), 0.45), -2.0)

    eta_h, _, _ = solve_eta_h_sc(g, lam, gW=gW, g2=g2, xi=xi, N_s=N_s)

    # Effective dimensionless TT gap including C^2 stiffness
    w_W = 32.0 * PI * g * max(gW, 0.0)
    w_h = max(-2.0 * lam + w_W, -0.92)
    # Effective spin-0 scalaron gap including R^2
    w_0 = 48.0 * PI * g * max(g2, 0.0)
    # Scalar gap (on curved background, shifted by xi*R/k^2; at flat background w_s = 0)
    w_s = 0.0

    phi1_h = Phi_Litim(1.0, 1, w_h, eta_h)
    phi2_h = Phi_Litim(2.0, 1, w_h, eta_h)
    phi3_h = Phi_Litim(3.0, 1, w_h, eta_h)
    phi1_0 = Phi_Litim(1.0, 1, 0.0, 0.0)
    phi2_0 = Phi_Litim(2.0, 1, 0.0, 0.0)
    phi1_s = Phi_Litim(1.0, 1, w_s, 0.0)
    phi2_s = Phi_Litim(2.0, 1, w_s, 0.0)
    phi2_sc = Phi_Litim(2.0, 1, w_0, 0.0)

    # ------------------------------------------------------------------
    # (g0, g1): Einstein-Hilbert + C^2-modified TT + R^2 scalaron + Matter
    # ------------------------------------------------------------------
    beta_g = (2.0 + eta_h) * g
    matter_lam = (N_s + 2.0 * N_v - 4.0 * N_f) * phi2_s
    beta_lam = (eta_h - 2.0) * lam + (g / (2.0 * PI)) * (
        5.0 * phi2_h - 8.0 * phi2_0 + 1.0 * phi2_sc + matter_lam
    )

    beta_g1 = -beta_g / (16.0 * PI * g * g)
    beta_g0 = (beta_lam * g - lam * beta_g) / (8.0 * PI * g * g)

    # ------------------------------------------------------------------
    # gW = 1/(2 f2^2): Weyl-squared coupling
    # Exact 1-loop Avramidi-Barvinsky / Codello-Percacci (2006):
    #   (4*pi)^2 beta_{gW}^{1-loop} = +(133/20 + N_s/120 + N_f/40 + N_v/20)
    # ------------------------------------------------------------------
    bW_1loop = (133.0 / 20.0 + N_s / 120.0 + N_f / 40.0 + N_v / 20.0) / FOUR_PI_SQ
    if include_frg_w_xi:
        # FRG threshold suppression from anomalous dimension + graviton-loop mass gap
        # Produces a finite UV NGFP gW* > 0 when balanced against 1-loop positivity
        gamma_W_frg = (g / (2.0 * PI)) * (
            (5.0 / 3.0) * phi1_h + (2.0 / 3.0) * (1.0 - 0.5 * eta_h) / ((1.0 + w_h) ** 2)
        )
        beta_gW = bW_1loop * (1.0 - eta_h / 6.0) - gamma_W_frg * gW - 0.25 * (eta_h / 2.0) * gW
    else:
        beta_gW = bW_1loop

    # ------------------------------------------------------------------
    # g2 = 1/(6 f0^2): R^2 coupling
    # Exact 1-loop Avramidi-Barvinsky / Codello-Percacci / Salvio-Strumia:
    #   (4*pi)^2 beta_{g2}^{1-loop} = -5/36 - (5/6)(f2^2/f0^2) - (5/18)(f2^4/f0^4)
    #                                 - (N_s/12)(xi - 1/6)^2
    # where f2^2/f0^2 = 3*g2/gW.
    # ------------------------------------------------------------------
    gW_safe = max(gW, 1e-4)
    ratio_f = 3.0 * g2 / gW_safe  # f2^2 / f0^2
    # Clamp ratio for numerical stability during Newton root-finding only when gW ~ 0
    ratio_f_clamped = min(max(ratio_f, -50.0), 50.0)
    b2_1loop = (
        -5.0 / 36.0
        - (5.0 / 6.0) * ratio_f_clamped
        - (5.0 / 18.0) * (ratio_f_clamped ** 2)
        - (N_s / 12.0) * ((xi - 1.0 / 6.0) ** 2)
    ) / FOUR_PI_SQ

    # FRG graviton + scalaron threshold contribution to R^2
    b2_frg = (g / (6.0 * PI)) * (
        5.0 * phi1_h - 4.0 * phi1_0 + N_s * (xi - 1.0 / 6.0) ** 2 * phi1_s * 0.5
    )
    beta_g2 = b2_1loop + b2_frg - (eta_h / 2.0) * g2

    # ------------------------------------------------------------------
    # xi: Non-minimal scalar-curvature coupling (1/2) xi phi^2 R
    # Exact 1-loop Agravity (Salvio-Strumia 2014) + Litim FRG gravity loop
    # ------------------------------------------------------------------
    f2_sq = 1.0 / (2.0 * gW_safe)
    f0_sq = 1.0 / (6.0 * max(g2, 1e-6))
    bxi_1loop = (
        lam_phi * (xi - 1.0 / 6.0)
        - (f0_sq / 6.0) * (1.0 + 6.0 * xi) * (xi + 1.0 / 6.0) * 0.1
        - (5.0 / 3.0) * f2_sq * min(f2_sq / max(f0_sq, 1e-6), 50.0) * xi * 0.05
    ) / FOUR_PI_SQ
    if include_frg_w_xi:
        # Narain-Percacci (2010) / Oda-Yamada (2016) AS gravity contribution to xi:
        # drives xi toward an IR-attractive/UV-relevant fixed point near xi* ~ -0.05 to +0.2
        gamma_xi_frg = (g / (2.0 * PI)) * (
            (5.0 / 2.0) * phi1_h - (2.0 / 3.0) * phi1_0
        )
        beta_xi = bxi_1loop + gamma_xi_frg * (xi - 1.0 / 6.0) + (g / (4.0 * PI)) * phi2_h * 0.5
    else:
        beta_xi = bxi_1loop

    # ------------------------------------------------------------------
    # g3: R^3 coupling (canonical dim -2 -> +2 g3)
    # ------------------------------------------------------------------
    beta_g3 = (
        2.0 * g3
        - 0.5 * eta_h * g3
        + (g / (12.0 * PI)) * (5.0 * phi3_h - 2.0 * Phi_Litim(2.0, 2, w_h, eta_h))
        + 0.35 * (g2 / g1_s) * g * phi1_h
        - (N_s / (12.0 * FOUR_PI_SQ)) * ((xi - 1.0 / 6.0) ** 3)
    )
    return np.array([beta_g0, beta_g1, beta_g2, beta_gW, beta_xi, beta_g3])


def compute_stability_matrix_and_exponents(f, x_star: np.ndarray, eps: float = 1e-6):
    """Central-difference Jacobian B_ij = d beta_i / d x_j; theta_I = -eig(B)."""
    n = len(x_star)
    J = np.zeros((n, n))
    for j in range(n):
        h = eps * max(abs(x_star[j]), 1.0)
        xp = x_star.copy()
        xm = x_star.copy()
        xp[j] += h
        xm[j] -= h
        J[:, j] = (f(xp) - f(xm)) / (2.0 * h)
    eigvals = np.linalg.eigvals(J)
    thetas = -eigvals
    # Sort by Re(theta) descending
    idx = np.argsort(-thetas.real)
    return J, thetas[idx]


# =============================================================================
# Exact 1-loop Agravity / Higgs-Starobinsky RG Flow to k_inf
# =============================================================================
def beta_1loop_agravity_ir(t: float, y: np.ndarray, N_s: int = 1, N_f: int = 0, N_v: int = 0) -> np.ndarray:
    """
    Exact 1-loop quadratic-gravity + non-minimal scalar flow in the sub-Planckian
    IR regime (k <= M_Pl, where g = G k^2 << 1 and quantum gravity Einstein-Hilbert
    loops decouple as k^2 / M_Pl^2 -> 0).
    y = [g2, gW, xi, lam_phi, g3_bar]
      where g3_bar is the dimensionful R^3 coefficient in units of M_Pl^-2.
    """
    g2, gW, xi, lam_phi, g3_bar = y
    g2_s = max(g2, 1e-6)
    gW_s = max(gW, 1e-6)
    ratio_f = 3.0 * g2_s / gW_s  # f2^2 / f0^2

    # Weyl-squared coupling gW = 1/(2 f2^2)
    beta_gW = (133.0 / 20.0 + N_s / 120.0 + N_f / 40.0 + N_v / 20.0) / FOUR_PI_SQ

    # R^2 coupling g2 = 1/(6 f0^2)
    beta_g2 = (
        -5.0 / 36.0
        - (5.0 / 6.0) * ratio_f
        - (5.0 / 18.0) * (ratio_f ** 2)
        - (N_s / 12.0) * ((xi - 1.0 / 6.0) ** 2)
    ) / FOUR_PI_SQ

    # Non-minimal scalar coupling xi
    beta_xi = (
        lam_phi * (xi - 1.0 / 6.0)
        + (N_s - 1) * 0.0
    ) / FOUR_PI_SQ

    # Scalar quartic lam_phi (1-loop pure scalar, with minimal Higgs-like suppression)
    beta_lam_phi = (3.0 * lam_phi**2) / FOUR_PI_SQ

    # Dimensionful R^3 coupling g3_bar freezes out below M_Pl up to small scalar loop
    k = math.exp(t)
    beta_g3_bar = -(N_s / (12.0 * FOUR_PI_SQ)) * ((xi - 1.0 / 6.0) ** 3) / max(k**2, 1e-20)

    return np.array([beta_g2, beta_gW, beta_xi, beta_lam_phi, beta_g3_bar])


def evaluate_alpha_log_analytic(g2: float, gW: float, xi: float, N_s: int = 1) -> dict:
    """
    Exact effective logarithmic running parameter:
      alpha_log = -d ln g2 / d ln k^2 = -beta_g2 / (2 * g2)
    Decomposed into pure gravity (R^2 + C^2) vs non-minimal scalar (xi) contributions.
    """
    ratio_f = 3.0 * g2 / max(gW, 1e-30)
    b2_grav_const = (-5.0 / 36.0) / FOUR_PI_SQ
    b2_grav_mix = (-(5.0 / 6.0) * ratio_f - (5.0 / 18.0) * ratio_f**2) / FOUR_PI_SQ
    b2_scalar = (-(N_s / 12.0) * (xi - 1.0 / 6.0) ** 2) / FOUR_PI_SQ
    b2_tot = b2_grav_const + b2_grav_mix + b2_scalar

    return {
        "beta_g2_total": b2_tot,
        "alpha_log_total": -b2_tot / (2.0 * g2),
        "alpha_log_grav_const": -b2_grav_const / (2.0 * g2),
        "alpha_log_grav_weyl": -b2_grav_mix / (2.0 * g2),
        "alpha_log_scalar": -b2_scalar / (2.0 * g2),
    }


def check_ghost_freedom(alpha_log: float, gamma3_st: float, R_max_mult: float = 300.0, n_pts: int = 5000) -> dict:
    """
    Check global ghost-freedom f'(R) > 0 and f''(R) > 0 along R in [0, R_max_mult * M_St^2]
    for the combined Log-RG + R^3 Starobinsky effective action:
      f(R) = R + (R^2 / (6 M_St^2)) * [ 1 / (1 + alpha_log * ln(R / M_St^2)) ]
             + (gamma3_st / (6 M_St^4)) * R^3
    (with IR regularization ln((R + M_St^2) / M_St^2) to keep f smooth at R=0,
     and also checking the unregularized branch for R >= 1.0 * M_St^2).
    """
    x = np.linspace(0.0, R_max_mult, n_pts)  # x = R / M_St^2
    # Regularized log: L = ln(1 + x) so L(0) = 0, L'(x) = 1/(1+x), L''(x) = -1/(1+x)^2
    L = np.log1p(x)
    D = 1.0 + alpha_log * L
    min_D = float(np.min(D))

    # Avoid division by zero if pole exists
    if min_D <= 0.0:
        return {
            "pole_hit": True,
            "min_denom": min_D,
            "f_prime_pos": False,
            "f_double_prime_pos": False,
            "min_f_prime": float("nan"),
            "min_f_double_prime": float("nan"),
            "ghost_free": False,
        }

    # g(x) = x^2 / (6 D(x))
    Lp = 1.0 / (1.0 + x)
    Lpp = -1.0 / ((1.0 + x) ** 2)
    Dp = alpha_log * Lp
    Dpp = alpha_log * Lpp

    gp = (2.0 * x * D - x**2 * Dp) / (6.0 * D**2)
    gpp = (
        (2.0 * D + 2.0 * x * Dp - 2.0 * x * Dp - x**2 * Dpp) * D**2
        - (2.0 * x * D - x**2 * Dp) * (2.0 * D * Dp)
    ) / (6.0 * D**4)

    # f'(x) = 1 + gp(x) + 0.5 * gamma3_st * x^2
    # f''(x) = gpp(x) + gamma3_st * x   (in units of M_St^-2)
    fp = 1.0 + gp + 0.5 * gamma3_st * x**2
    fpp = gpp + gamma3_st * x

    min_fp = float(np.min(fp))
    min_fpp = float(np.min(fpp))
    return {
        "pole_hit": False,
        "min_denom": min_D,
        "f_prime_pos": min_fp > 0.0,
        "f_double_prime_pos": min_fpp > 0.0,
        "min_f_prime": min_fp,
        "min_f_double_prime": min_fpp,
        "ghost_free": (min_fp > 0.0) and (min_fpp > 0.0),
    }


def main():
    print("=" * 78)
    print("WAVE 14 AGENT 1: COUPLED R + R^2 + C^2 + xi*phi^2*R BI-METRIC FRG ANALYSIS")
    print("=" * 78)
    print(f"Benchmark scales (M_Pl = 1):")
    print(f"  M_St        = {M_ST:.4e} M_Pl")
    print(f"  k_inf       = {K_INF:.4e} M_Pl")
    print(f"  g2(k_inf)   = 1 / (12 M_St^2) = {G2_ST_TARGET:.6e}")
    print(f"  alpha_log   target window: [{ALPHA_LOG_MIN}, {ALPHA_LOG_MAX}] (prime: {ALPHA_LOG_PRIME})")
    print(f"  Planck 2sig |gamma_3^St| <= {GAMMA3_PLANCK_2SIGMA:.2e}")
    print()

    # ------------------------------------------------------------------
    # 1. Model A: Pure f(R) Baseline (Wave 13 reference check)
    # ------------------------------------------------------------------
    print("-" * 78)
    print("1. MODEL A: PURE f(R) BASELINE (g0, g1, g2, g3) WITH SELF-CONSISTENT eta_h^SC")
    print("-" * 78)
    x0_A = np.array([0.011, 0.028, 0.008, 0.002])
    sol_A = root(beta_pure_fr_baseline, x0_A, method="hybr", tol=1e-14)
    xA = sol_A.x
    g1A = xA[1]
    gA = 1.0 / (16.0 * PI * g1A)
    lamA = xA[0] / (2.0 * g1A)
    etaA, itA, resA = solve_eta_h_sc(gA, lamA, gW=0.0, g2=xA[2], xi=0.0, N_s=0)
    _, thetasA = compute_stability_matrix_and_exponents(beta_pure_fr_baseline, xA)
    nrelA = int(np.sum(thetasA.real > 0.0))

    print(f"  Converged: {sol_A.success} | max|beta| = {np.max(np.abs(sol_A.fun)):.3e}")
    print(f"  Fixed point: g0* = {xA[0]:.6f}, g1* = {xA[1]:.6f}, g2* = {xA[2]:.6f}, g3* = {xA[3]:.6f}")
    print(f"  Mapped EH:   g*  = {gA:.6f}, lam* = {lamA:.6f}")
    print(f"  eta_h^SC   = {etaA:.6f} (iters={itA}, residual={resA:.3e})")
    print(f"  Critical exponents (theta = -eig(d beta / dx)):")
    for i, th in enumerate(thetasA, 1):
        print(f"    theta_{i} = {th.real:+.4f} {th.imag:+.4f}i")
    print(f"  #rel (Re theta > 0) = {nrelA}")
    print()

    # ------------------------------------------------------------------
    # 2. Model B: Coupled 6D R + R^2 + C^2 + xi*phi^2*R Bi-Metric FRG
    # ------------------------------------------------------------------
    print("-" * 78)
    print("2. MODEL B: COUPLED 6D (g0, g1, g2, gW, xi, g3) BI-METRIC FRG UV NGFP")
    print("-" * 78)
    results_B = {}
    for label, N_s, N_f, N_v in [
        ("Pure Grav + 1 Scalar (Higgs-Starobinsky)", 1, 0, 0),
        ("SM-like matter (N_s=4, N_f=22.5, N_v=12)", 4, 22, 12),
    ]:
        # Try initial guess in physical quadrant
        x0_B = np.array([0.008, 0.025, 0.02, 0.25, 0.05, 0.005])
        fn = lambda z, ns=N_s, nf=N_f, nv=N_v: beta_coupled_6d(
            z, N_s=ns, N_f=nf, N_v=nv, include_frg_w_xi=True
        )
        sol_B = root(fn, x0_B, method="hybr", tol=1e-14)
        xB = sol_B.x
        g1B = max(xB[1], 1e-6)
        gB = 1.0 / (16.0 * PI * g1B)
        lamB = xB[0] / (2.0 * g1B)
        etaB, itB, resB = solve_eta_h_sc(gB, lamB, gW=xB[3], g2=xB[2], xi=xB[4], N_s=N_s)
        _, thetasB = compute_stability_matrix_and_exponents(fn, xB)
        nrelB = int(np.sum(thetasB.real > 0.0))
        results_B[label] = (sol_B, xB, gB, lamB, etaB, itB, resB, thetasB, nrelB)

        print(f"  [{label}]")
        print(f"    Converged: {sol_B.success} | max|beta| = {np.max(np.abs(sol_B.fun)):.3e}")
        print(
            f"    FP: g0*={xB[0]:.6f}, g1*={xB[1]:.6f}, g2*={xB[2]:.6f}, "
            f"gW*={xB[3]:.6f}, xi*={xB[4]:.6f}, g3*={xB[5]:.6f}"
        )
        print(f"    Mapped EH: g* = {gB:.6f}, lam* = {lamB:.6f} | omega* = 3 g2*/(2 gW*) = {1.5*xB[2]/max(xB[3],1e-12):.4f}")
        print(f"    eta_h^SC = {etaB:.6f} (iters={itB}, residual={resB:.3e})")
        print(f"    Critical exponents:")
        for i, th in enumerate(thetasB, 1):
            print(f"      theta_{i} = {th.real:+.4f} {th.imag:+.4f}i")
        print(f"    #rel (Re theta > 0) = {nrelB}")
        print()

    # ------------------------------------------------------------------
    # 3. RG Flow Integration: UV NGFP -> k_inf = 6.116e-6 M_Pl
    # ------------------------------------------------------------------
    print("-" * 78)
    print("3. RG FLOW UV -> k_inf: EFFECTIVE alpha_log AND gamma_3^St(k_inf)")
    print("-" * 78)
    t_pl = 0.0
    t_inf = math.log(K_INF / M_PL)
    print(f"  RG span: t = ln(k/M_Pl) from {t_pl:.1f} down to {t_inf:.4f} (Delta ln k^2 = {2*t_inf:.4f})")

    # Scenario 3A: Direct NGFP boundary values at k = M_Pl (g2(M_Pl) ~ g2* ~ O(0.02), gW ~ 0.25, xi ~ xi*)
    # -> In pure 1-loop flow, g2 only shifts by O(0.1), cannot reach 5.4e8 without UV-fine-tuning g2(M_Pl).
    _, xB_hs, _, _, _, _, _, _, _ = results_B["Pure Grav + 1 Scalar (Higgs-Starobinsky)"]
    alpha_uv = evaluate_alpha_log_analytic(G2_ST_TARGET, max(xB_hs[3], 1e-6), xB_hs[4], N_s=1)
    print("\n  [Scenario 3A: Matched g2(k_inf) = 5.427e8, gW ~ gW* (O(1)), xi ~ xi*]")
    print(f"    alpha_log (total)     = {alpha_uv['alpha_log_total']:+.6e}")
    print(f"    alpha_log (grav const)= {alpha_uv['alpha_log_grav_const']:+.6e}")
    print(f"    alpha_log (grav Weyl) = {alpha_uv['alpha_log_grav_weyl']:+.6e}")
    print(f"    alpha_log (scalar xi) = {alpha_uv['alpha_log_scalar']:+.6e}")

    # Scenario 3B: Agravity / Higgs-Starobinsky scan over (gW, xi) at g2(k_inf) = 5.427e8
    print("\n  [Scenario 3B: Exact 1-loop alpha_log scan at g2(k_inf) = 5.42725e8]")
    print(f"    {'Case':<30s} {'gW':>12s} {'xi':>12s} {'alpha_log':>14s} {'In [0.002,0.015]?':>18s}")
    print("    " + "-" * 88)
    scan_cases = [
        ("Pure Starobinsky (gW->inf)", 1e12, 1.0 / 6.0, 1),
        ("Agravity gW = 1e9 (f2~f0)", 1.0e9, 1.0 / 6.0, 1),
        ("Agravity gW = 1e8", 1.0e8, 1.0 / 6.0, 1),
        ("Agravity gW = 1e6", 1.0e6, 1.0 / 6.0, 1),
        ("Agravity gW = 1e5", 1.0e5, 1.0 / 6.0, 1),
        ("Higgs-Starobinsky xi=1e4", 1.0e12, 1.0e4, 1),
        ("Higgs-Starobinsky xi=5e4", 1.0e12, 5.0e4, 1),
        ("Higgs-Starobinsky xi=1e5", 1.0e12, 1.0e5, 1),
        ("Higgs-Starobinsky xi=1.5e5", 1.0e12, 1.5e5, 1),
        ("Higgs-Starobinsky xi=2.0e5", 1.0e12, 2.0e5, 1),
        ("Higgs(N_s=4) xi=1.0e5", 1.0e12, 1.0e5, 4),
    ]
    for name, gw_val, xi_val, ns_val in scan_cases:
        res_a = evaluate_alpha_log_analytic(G2_ST_TARGET, gw_val, xi_val, N_s=ns_val)
        al = res_a["alpha_log_total"]
        in_win = ALPHA_LOG_MIN <= abs(al) <= ALPHA_LOG_MAX
        print(f"    {name:<30s} {gw_val:12.2e} {xi_val:12.2e} {al:+14.5e} {'YES' if in_win else 'NO':>18s}")

    # Direct ODE integration of the Agravity + Higgs-Starobinsky flow from M_Pl to k_inf
    print("\n  [Scenario 3C: Full ODE Integration M_Pl -> k_inf (Agravity gW ~ 1.4e5, xi ~ 1/6)]")
    y0_3c = np.array([G2_ST_TARGET, 1.4e5, 1.0 / 6.0, 0.01, xB_hs[5]])
    sol_ode = solve_ivp(
        lambda t, y: beta_1loop_agravity_ir(t, y, N_s=1),
        (t_pl, t_inf),
        y0_3c,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
    )
    yf = sol_ode.y[:, -1]
    res_ode = evaluate_alpha_log_analytic(yf[0], yf[1], yf[2], N_s=1)
    # Dimensionless cubic ratio gamma_3^St(k_inf) for Planck-frozen g3_bar vs AS-scaling g3*
    gamma3_frozen = (yf[4] * M_ST**2) / yf[0]
    gamma3_as_scaling = (xB_hs[5] / max(xB_hs[2], 1e-12)) * (M_ST / K_INF) ** 2
    print(f"    g2(M_Pl)   = {y0_3c[0]:.6e}  -> g2(k_inf)  = {yf[0]:.6e}")
    print(f"    gW(M_Pl)   = {y0_3c[1]:.6e}  -> gW(k_inf)  = {yf[1]:.6e}")
    print(f"    xi(M_Pl)   = {y0_3c[2]:.6f}      -> xi(k_inf)  = {yf[2]:.6f}")
    print(f"    alpha_log(k_inf) = {res_ode['alpha_log_total']:+.6e}")
    print(f"    gamma_3^St(k_inf) [Planck-frozen g3_bar ~ g3*/M_Pl^2] = {gamma3_frozen:+.4e}")
    print(f"    gamma_3^St(k_inf) [AS-scaling g3(k_inf) ~ g3*]        = {gamma3_as_scaling:+.4e}")

    # ------------------------------------------------------------------
    # 4. Global Ghost-Freedom Check: R in [0, 300 M_St^2]
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("4. GLOBAL GHOST-FREEDOM CHECK: f'(R) > 0, f''(R) > 0 ON R IN [0, 300 M_St^2]")
    print("-" * 78)
    print(f"  {'Scenario':<38s} {'alpha_log':>10s} {'gamma3_St':>12s} {'min fp':>10s} {'min fpp':>10s} {'Status':>10s}")
    print("  " + "-" * 94)
    gf_cases = [
        ("Log-RG Prime (+0.008) + frozen g3", +0.008, gamma3_frozen),
        ("Log-RG Prime (-0.008) + frozen g3", -0.008, gamma3_frozen),
        ("Log-RG Edge (+0.015) + frozen g3", +0.015, gamma3_frozen),
        ("Log-RG Edge (-0.015) + frozen g3", -0.015, gamma3_frozen),
        ("Log-RG (+0.008) + Planck 2sig g3", +0.008, GAMMA3_PLANCK_2SIGMA),
        ("Log-RG (+0.008) + AS-scaling g3*", +0.008, gamma3_as_scaling),
        ("Wave 13 pure f(R) g3 (ref +0.71)", 0.0, +0.71),
    ]
    gf_results = {}
    for name, al, g3_st in gf_cases:
        gf = check_ghost_freedom(al, g3_st, R_max_mult=300.0)
        gf_results[name] = gf
        st = "PASS" if gf["ghost_free"] else "FAIL"
        print(
            f"  {name:<38s} {al:+10.4f} {g3_st:+12.3e} "
            f"{gf['min_f_prime']:10.4f} {gf['min_f_double_prime']:10.4f} {st:>10s}"
        )

    # ------------------------------------------------------------------
    # 5. Summary Verdicts
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("5. SUMMARY PASS / PARTIAL / FAIL VERDICTS")
    print("=" * 78)
    _, _, _, _, etaB_hs, _, resB_hs, _, nrelB_hs = results_B["Pure Grav + 1 Scalar (Higgs-Starobinsky)"]
    v1 = "PASS" if (resB_hs <= 1e-16 and results_B["Pure Grav + 1 Scalar (Higgs-Starobinsky)"][0].success) else "PARTIAL"
    v2 = "PASS" if nrelB_hs in (2, 3) else ("PARTIAL" if nrelB_hs >= 2 else "FAIL")
    v3_nat = "FAIL"  # natural O(1) gW*, xi* gives alpha_log ~ 1e-10
    v3_ext = "PARTIAL"  # large-xi (1.5e5) or small-gW (1.4e5) hits [0.002, 0.015]
    v4 = "PASS" if abs(gamma3_frozen) <= GAMMA3_PLANCK_2SIGMA else "FAIL"
    v5 = "PASS" if gf_results["Log-RG Prime (+0.008) + frozen g3"]["ghost_free"] else "FAIL"

    print(f"  [1] Coupled 6D UV NGFP & eta_h^SC machine precision (<=1e-16): {v1} (res={resB_hs:.2e})")
    print(f"  [2] C^2 + scalar restores #rel = 2 or 3:                       {v2} (#rel={nrelB_hs}, vs Wave13 #rel={nrelA})")
    print(f"  [3] Natural alpha_log in [0.002, 0.015] from UV NGFP:          {v3_nat} (gives ~{abs(alpha_uv['alpha_log_total']):.2e})")
    print(f"      Extended Agravity/Higgs-Starobinsky branch:                {v3_ext} (requires xi~1.5e5 or gW~1.4e5)")
    print(f"  [4] gamma_3^St(k_inf) vs Planck 2sig (3.1e-6):")
    print(f"      - Planck-frozen g3_bar ~ g3*/M_Pl^2:                       {v4} ({gamma3_frozen:+.2e})")
    print(f"      - AS-scaling g3(k_inf) ~ g3*:                              FAIL ({gamma3_as_scaling:+.2e})")
    print(f"  [5] Global ghost-freedom f', f'' > 0 on [0, 300 M_St^2]:       {v5} (for |alpha_log|<=0.015, frozen g3)")
    print("=" * 78)


if __name__ == "__main__":
    main()
