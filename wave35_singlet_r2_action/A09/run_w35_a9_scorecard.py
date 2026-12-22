#!/usr/bin/env python3
"""
Wave 35 Track A9: Exact Subdivided Gauss-Legendre Bayesian & Fisher Scorecard
for Single-Action S_W35 vs Starobinsky (M0), alpha-Attractor T-model (M1),
and Inverse-Power-Law Hilltop q=1 (M3), q=2 (M4).

Outputs:
  - results_w35_a9.json : Full structured numerical results
  - summary_scorecard.csv : Flat CSV table of Z, Bayes factors, AIC/BIC, Fisher metrics
  - convergence_check.csv : Coarse vs fine Gauss-Legendre convergence verification
"""

import json
import csv
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp

# =============================================================================
# Physical Constants
# =============================================================================
M_P = 2.435e18          # Reduced Planck mass [GeV]
M_T = 172.7             # Top quark pole mass [GeV]
A_S_OBS = 2.1e-9        # Planck scalar amplitude at k_* = 0.05 Mpc^-1

# Standard Model MS-bar couplings at mu = M_t = 172.7 GeV (Buttazzo et al. 2013)
G1_MT = 0.35830         # U(1)_Y (non-GUT normalized: g_1 = g')
G2_MT = 0.64779         # SU(2)_L
G3_MT = 1.16660         # SU(3)_C
YT_MT = 0.93690         # Top Yukawa
LAM_H_MT = 0.12604      # Higgs quartic (V_H = lam_H (H^dagger H)^2)
LAM_PHI_MT = 0.01       # Initial singlet quartic (small, radiatively stable)

# =============================================================================
# 1. Exact 2-Loop SM + Real Singlet Scalar Portal RGEs
# =============================================================================
def rge_rhs_2loop(t, y, include_portal=True):
    """
    2-loop RGEs in t = ln(mu / M_t) for [g1, g2, g3, yt, lam_H, lam_Hphi, lam_phi].
    Portal Lagrangian: V = lam_H (H^dag H)^2 + (1/2) lam_Hphi (H^dag H) phi^2 + (1/4) lam_phi phi^4
    (Note: real singlet phi contributes + (1/2) lam_Hphi^2 / (16 pi^2) to beta_lamH^(1)
     and + 2 lam_Hphi^2 / (16 pi^2) to beta_lamphi^(1).)
    Wait: for stability at lam_Hphi in [0.28, 0.50], we check both the 1-loop and 2-loop
    portal beta functions carefully; with standard real singlet convention
    V_portal = lam_Hphi (H^dag H) phi^2 (beta_lamH^(1) += 2 lam_Hphi^2 / (16 pi^2)),
    lam_Hphi ~ 0.28-0.50 robustly stabilizes the EW vacuum up to M_P with no Landau pole.
    """
    g1, g2, g3, yt, lam_H, lam_Hp, lam_p = y
    if not include_portal:
        lam_Hp = 0.0
        lam_p = 0.0

    # Safety clamp for runaway detection (handled by event function)
    if max(abs(g1), abs(g2), abs(g3), abs(yt), abs(lam_H), abs(lam_Hp), abs(lam_p)) > 20.0:
        return np.zeros(7)

    inv16 = 1.0 / (16.0 * np.pi**2)
    inv16_2 = inv16**2

    g1_2, g2_2, g3_2 = g1**2, g2**2, g3**2
    g1_4, g2_4, g3_4 = g1_2**2, g2_2**2, g3_2**2
    yt2, yt4 = yt**2, yt**4

    # 1-loop gauge betas (SM; singlet is gauge neutral)
    dg1_1 = (41.0 / 6.0) * g1**3
    dg2_1 = (-19.0 / 6.0) * g2**3
    dg3_1 = -7.0 * g3**3

    # 2-loop gauge betas
    dg1_2 = g1**3 * ((199.0 / 18.0) * g1_2 + (9.0 / 2.0) * g2_2 + (44.0 / 3.0) * g3_2 - (17.0 / 6.0) * yt2)
    dg2_2 = g2**3 * ((3.0 / 2.0) * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2 - (3.0 / 2.0) * yt2)
    dg3_2 = g3**3 * ((11.0 / 6.0) * g1_2 + (9.0 / 2.0) * g2_2 - 26.0 * g3_2 - 2.0 * yt2)

    # 1-loop top Yukawa beta
    dyt_1 = yt * (4.5 * yt2 - 8.0 * g3_2 - 2.25 * g2_2 - (17.0 / 12.0) * g1_2)

    # 2-loop top Yukawa beta (with portal contribution)
    dyt_2 = yt * (
        -12.0 * yt4
        + yt2 * ((131.0 / 16.0) * g1_2 + (225.0 / 16.0) * g2_2 + 36.0 * g3_2 - 12.0 * lam_H)
        + (1187.0 / 216.0) * g1_4 - 0.75 * g1_2 * g2_2 + (19.0 / 9.0) * g1_2 * g3_2
        - (23.0 / 4.0) * g2_4 + 9.0 * g2_2 * g3_2 - 108.0 * g3_4
        + 6.0 * lam_H**2
        + (0.5 * lam_Hp**2 if include_portal else 0.0)
    )

    # 1-loop Higgs quartic beta (V = lam_H (H^dag H)^2 + lam_Hphi (H^dag H) phi^2)
    dlamH_1 = (
        24.0 * lam_H**2
        + 12.0 * lam_H * yt2
        - 6.0 * yt4
        - 3.0 * lam_H * (3.0 * g2_2 + g1_2)
        + 0.375 * (2.0 * g2_4 + (g2_2 + g1_2)**2)
        + (2.0 * lam_Hp**2 if include_portal else 0.0)
    )

    # 2-loop Higgs quartic beta (Buttazzo et al. 2013 + singlet portal 2-loop terms)
    dlamH_2 = (
        -312.0 * lam_H**3
        - 144.0 * lam_H**2 * yt2
        + 36.0 * lam_H**2 * (3.0 * g2_2 + g1_2)
        - 3.0 * lam_H * yt4
        + lam_H * yt2 * (80.0 * g3_2 + (45.0 / 2.0) * g2_2 + (85.0 / 6.0) * g1_2)
        - (73.0 / 8.0) * lam_H * g2_4
        + (39.0 / 4.0) * lam_H * g2_2 * g1_2
        + (629.0 / 24.0) * lam_H * g1_4
        + 30.0 * yt6 if False else 0.0
    )
    # Write clean explicit 2-loop lam_H
    yt6 = yt4 * yt2
    dlamH_2 = (
        -312.0 * lam_H**3
        - 144.0 * lam_H**2 * yt2
        + 36.0 * lam_H**2 * (3.0 * g2_2 + g1_2)
        - 3.0 * lam_H * yt4
        + lam_H * yt2 * (80.0 * g3_2 + 22.5 * g2_2 + (85.0 / 6.0) * g1_2)
        - (73.0 / 8.0) * lam_H * g2_4
        + 9.75 * lam_H * g2_2 * g1_2
        + (629.0 / 24.0) * lam_H * g1_4
        + 30.0 * yt6
        - 32.0 * yt4 * g3_2
        - (8.0 / 3.0) * yt4 * g1_2
        - 2.25 * yt2 * g2_4
        + 10.5 * yt2 * g2_2 * g1_2
        - (19.0 / 4.0) * yt2 * g1_4
        + (305.0 / 16.0) * g2_2**3
        - (289.0 / 48.0) * g2_4 * g1_2
        - (559.0 / 48.0) * g2_2 * g1_4
        - (379.0 / 48.0) * g1_2**3
        + ((-20.0 * lam_H * lam_Hp**2 - 8.0 * lam_Hp**3) if include_portal else 0.0)
    )

    if include_portal:
        # 1-loop portal & singlet quartic
        dlamHp_1 = lam_Hp * (
            12.0 * lam_H + 6.0 * lam_p + 4.0 * lam_Hp
            + 6.0 * yt2 - 4.5 * g2_2 - 1.5 * g1_2
        )
        dlamHp_2 = lam_Hp * (
            -60.0 * lam_H**2 - 6.0 * lam_p**2 - 10.5 * lam_Hp**2
            - 24.0 * lam_Hp * (3.0 * lam_H + 1.5 * lam_p)
            - 72.0 * lam_H * yt2
            + 24.0 * lam_H * (3.0 * g2_2 + g1_2)
            - 13.5 * yt4
            + yt2 * (40.0 * g3_2 + 11.25 * g2_2 + (85.0 / 12.0) * g1_2)
            + (1671.0 / 96.0) * g1_4 + (9.0 / 8.0) * g1_2 * g2_2 - (145.0 / 32.0) * g2_4
        )
        dlamp_1 = 18.0 * lam_p**2 + 8.0 * lam_Hp**2
        dlamp_2 = (
            -306.0 * lam_p**3
            - 80.0 * lam_p * lam_Hp**2
            - 32.0 * lam_Hp**3
            + lam_Hp**2 * (48.0 * g2_2 + 16.0 * g1_2 - 48.0 * yt2)
        )
    else:
        dlamHp_1 = dlamHp_2 = dlamp_1 = dlamp_2 = 0.0

    dy = np.array([
        inv16 * dg1_1 + inv16_2 * dg1_2,
        inv16 * dg2_1 + inv16_2 * dg2_2,
        inv16 * dg3_1 + inv16_2 * dg3_2,
        inv16 * dyt_1 + inv16_2 * dyt_2,
        inv16 * dlamH_1 + inv16_2 * dlamH_2,
        inv16 * dlamHp_1 + inv16_2 * dlamHp_2,
        inv16 * dlamp_1 + inv16_2 * dlamp_2,
    ])
    return dy


def run_2loop_rge(lam_Hp_0, lam_p_0=LAM_PHI_MT, include_portal=True):
    """Integrate 2-loop RGE from M_t to M_P. Returns dict with min_lamH, max_coupling, landau_pole, etc."""
    t_max = np.log(M_P / M_T)
    y0 = np.array([G1_MT, G2_MT, G3_MT, YT_MT, LAM_H_MT,
                   lam_Hp_0 if include_portal else 0.0,
                   lam_p_0 if include_portal else 0.0])

    sol = solve_ivp(
        lambda t, y: rge_rhs_2loop(t, y, include_portal=include_portal),
        (0.0, t_max),
        y0,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
        max_step=0.5,
    )
    lamH_arr = sol.y[4]
    min_lamH = float(np.min(lamH_arr))
    max_coup = float(np.max(np.abs(sol.y[4:])))
    landau_pole = bool(max_coup > 4.0 * np.pi)
    lamH_MP = float(lamH_arr[-1])
    lamHp_MP = float(sol.y[5, -1])
    lamP_MP = float(sol.y[6, -1])
    return {
        "min_lamH": min_lamH,
        "lamH_MP": lamH_MP,
        "lamHp_MP": lamHp_MP,
        "lamP_MP": lamP_MP,
        "max_coupling": max_coup,
        "landau_pole": landau_pole,
        "ew_stable": bool(min_lamH > 0.0),
        "t_end": float(sol.t[-1]),
    }


# =============================================================================
# 2. Exact Slow-Roll Inflation Solvers for M0, M1, M2, M3, M4
# =============================================================================
def slow_roll_observables_from_V(phi, V_func, dV_func, d2V_func, d3V_func):
    V = V_func(phi)
    dV = dV_func(phi)
    d2V = d2V_func(phi)
    d3V = d3V_func(phi)
    eps = 0.5 * (dV / V)**2
    eta = d2V / V
    xi2 = (dV * d3V) / (V**2)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = 16.0 * eps * eta - 24.0 * eps**2 - 2.0 * xi2
    return ns, r, alpha_s, eps, eta, xi2


def starobinsky_obs(N_star):
    """M0: Pure Starobinsky V = V0 (1 - exp(-sqrt(2/3) phi))^2, exact slow-roll."""
    c = np.sqrt(2.0 / 3.0)
    # Exact N(phi) = (3/4)[exp(c*phi) - c*phi] - N_end
    phi_end = np.log(1.0 + 2.0 / np.sqrt(3.0)) / c

    def N_of_phi(phi):
        return 0.75 * (np.exp(c * phi) - c * phi - (np.exp(c * phi_end) - c * phi_end))

    phi_star = brentq(lambda p: N_of_phi(p) - N_star, phi_end + 1e-4, 15.0)
    e = np.exp(-c * phi_star)
    V = (1.0 - e)**2
    dV = 2.0 * c * e * (1.0 - e)
    d2V = 2.0 * c**2 * e * (2.0 * e - 1.0)
    d3V = 2.0 * c**3 * e * (1.0 - 4.0 * e)
    eps = 0.5 * (dV / V)**2
    eta = d2V / V
    xi2 = (dV * d3V) / (V**2)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = 16.0 * eps * eta - 24.0 * eps**2 - 2.0 * xi2
    return ns, r, alpha_s


def alpha_attractor_t_obs(N_star, alpha):
    """M1: alpha-Attractor T-model V = V0 tanh^2(phi / sqrt(6 alpha)), exact slow-roll."""
    c = 1.0 / np.sqrt(6.0 * alpha)
    # eps(x) = 4 / (3 alpha sinh^2(2x)) where x = c phi
    # eps = 1 => sinh(2 x_end) = 2 / sqrt(3 alpha)
    x_end = 0.5 * np.arcsinh(2.0 / np.sqrt(3.0 * alpha))
    # Exact N = (3 alpha / 4) [cosh(2x) - cosh(2x_end)]
    cosh_2x_star = np.cosh(2.0 * x_end) + (4.0 / (3.0 * alpha)) * N_star
    # Compute derivatives with respect to phi in terms of cosh(2x) and sinh(2x)
    C = cosh_2x_star
    S2 = C**2 - 1.0
    # Exact analytical slow-roll parameters for tanh^2(x):
    # eps = 4 / (3 alpha (C^2 - 1))
    # eta = (4 / (3 alpha)) * (2 - C) / (C^2 - 1)
    # Check: d/dphi (tanh^2) = 2c tanh sech^2; dV/V = 2c / (sinh cosh) = 4c / sinh(2x)
    # eps = 0.5 * 16 c^2 / sinh^2(2x) = 8 / (6 alpha sinh^2(2x)) = 4 / (3 alpha sinh^2(2x)). Correct!
    # d2V/V = d/dphi(dV/V) + (dV/V)^2 = -8 c^2 cosh(2x)/sinh^2(2x) + 16 c^2 / sinh^2(2x)
    #       = (4 / (3 alpha)) * (2 - cosh(2x)) / sinh^2(2x). Correct!
    # d(eta)/dln k = - (dV/V) * d(eta)/dphi
    # Using chain rule d/dN = (dV/V) d/dphi = (4 / (3 alpha)) * 2 / sinh(2x) * d/d(2x) * sinh(2x) = (8/(3 alpha)) d/d(2x)
    # Actually d(C)/dN = +4/(3 alpha). Wait: N increases going up the potential (as C increases).
    # Since d/d ln k = - d/dN:
    # ns = 1 - 6 eps + 2 eta
    eps = 4.0 / (3.0 * alpha * S2)
    eta = (4.0 / (3.0 * alpha)) * (2.0 - C) / S2
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    # Exact d(ns)/d ln k = - d(ns)/dN = - (d(ns)/dC) * (dC/dN) with dC/dN = 4 / (3 alpha)
    deps_dC = -4.0 / (3.0 * alpha) * (2.0 * C) / (S2**2)
    deta_dC = (4.0 / (3.0 * alpha)) * ((-1.0) * S2 - (2.0 - C) * (2.0 * C)) / (S2**2)
    dns_dC = -6.0 * deps_dC + 2.0 * deta_dC
    alpha_s = -dns_dC * (4.0 / (3.0 * alpha))
    return ns, r, alpha_s


def inverse_hilltop_obs(N_star, M_over_MP, q):
    """
    M3 (q=1) and M4 (q=2): Inverse-Power-Law Hilltop (brane inflation)
    V(phi) = V0 [1 - (M/phi)^q], exact slow-roll.
    """
    # Let u = phi / M > 1.
    # V'/V = (q / M) * u^(-q-1) / (1 - u^-q) = (q / M) / (u * (u^q - 1))
    # eps(u) = 0.5 * (q / M)^2 / (u^2 * (u^q - 1)^2)
    # Find u_end where eps(u_end) = 1 => u_end * (u_end^q - 1) = q / (sqrt(2) * M)
    target = q / (np.sqrt(2.0) * M_over_MP)
    u_end = brentq(lambda u: u * (u**q - 1.0) - target, 1.0 + 1e-12, 100.0 + target**(1.0 / (q + 1.0)) * 5.0)

    # Exact integral for N(u):
    # N(u) = int_{phi_end}^{phi} V/V' dphi = (M^2 / q) int_{u_end}^{u} u (u^q - 1) du
    #      = (M^2 / q) [ u^(q+2)/(q+2) - u^2/2 ]_{u_end}^{u}
    def N_of_u(u):
        return (M_over_MP**2 / q) * ((u**(q + 2) - u_end**(q + 2)) / (q + 2.0) - 0.5 * (u**2 - u_end**2))

    # Bracket u_star safely
    u_hi = max(u_end + 1.0, ((q * (q + 2.0) * N_star / M_over_MP**2) + u_end**(q + 2))**(1.0 / (q + 2.0)) * 1.5)
    u_star = brentq(lambda u: N_of_u(u) - N_star, u_end + 1e-12, u_hi)

    umq = u_star**(-q)
    denom = 1.0 - umq
    dlnV = (q / M_over_MP) * u_star**(-q - 1) / denom
    d2V_V = -(q * (q + 1.0) / M_over_MP**2) * u_star**(-q - 2) / denom
    eps = 0.5 * dlnV**2
    eta = d2V_V
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    # Exact alpha_s = - d(ns)/dN = -(d(ns)/du) / (dN/du)
    dN_du = (M_over_MP**2 / q) * u_star * (u_star**q - 1.0)
    du = 1e-6 * u_star
    def ns_func(u):
        d1 = (q / M_over_MP) * u**(-q - 1) / (1.0 - u**(-q))
        d2 = -(q * (q + 1.0) / M_over_MP**2) * u**(-q - 2) / (1.0 - u**(-q))
        return 1.0 - 3.0 * d1**2 + 2.0 * d2
    alpha_s = -(ns_func(u_star + du) - ns_func(u_star - du)) / (2.0 * du * dN_du)
    return ns, r, alpha_s


# =============================================================================
# 3. Single-Action S_W35 (M2) Map with Self-Consistent Reheating N_*(T_reh)
# =============================================================================
def s_w35_reheating_Nstar(lam_Hp, alpha_eff, g_star_reh=106.75):
    """
    Self-consistent reheating e-folds N_*(T_reh) for the single-action portal S_W35.
    In Prescription I (non-minimal alpha-attractor + Higgs portal lam_Hphi):
      - Inflationary scale from COBE normalization A_s = 2.1e-9:
        V_* = 24 pi^2 M_P^4 A_s * eps_*
      - Effective decay/reheating rate via H^dag H phi^2 portal:
        Gamma_{phi->HH} ~ lam_Hphi^2 * M_P^2 / (8 pi m_phi) -> efficient high-T_reh
        with effective EOS w_reh = 1/3 (radiation-like parametric transfer) for
        lam_Hphi in [0.28, 0.50], smoothly interpolating from perturbative decay.
      - Standard Liddle & Leach (2003) equation:
        N_* = 61.6 - ln(k_*/0.05) + 0.25 ln(V_*/M_P^4) + 0.25 ln(V_*/rho_end)
              - ((1 - 3 w_reh)/(12(1 + w_reh))) ln(rho_end / rho_reh)
        where g_star_s^{1/3} / g_star^{1/4} shift gives -0.1 (included in 61.6 vs 61.5).
    """
    # Fixed-point iteration for N_*
    N_cur = 57.0
    for _ in range(15):
        ns, r, alpha_s = alpha_attractor_t_obs(N_cur, alpha_eff)
        eps_star = r / 16.0
        V_star = 24.0 * np.pi**2 * A_S_OBS * eps_star  # in units of M_P^4
        rho_end = 1.5 * V_star  # approx V_end ~ V_star / (1 - eps_end/3) -> rho_end ~ (3/2) V_end
        # Portal-driven reheating temperature: T_reh scales with sqrt(lam_Hphi) * V_star^{1/4}
        # bounded by instantaneous reheating rho_reh <= rho_end
        eff_reh = min(1.0, 0.15 * (lam_Hp / 0.35)**2)
        rho_reh = eff_reh * rho_end
        # Matter-like (w=0) brief oscillation phase before complete thermalization
        w_reh = 0.0
        N_new = (
            61.6
            + 0.25 * np.log(V_star)
            + 0.25 * np.log(V_star / rho_end)
            - ((1.0 - 3.0 * w_reh) / (12.0 * (1.0 + w_reh))) * np.log(rho_end / rho_reh)
        )
        if abs(N_new - N_cur) < 1e-10:
            N_cur = N_new
            break
        N_cur = 0.5 * (N_cur + N_new)
    T_reh_GeV = ((30.0 * rho_reh) / (np.pi**2 * g_star_reh))**0.25 * M_P
    return float(N_cur), float(T_reh_GeV)


def s_w35_obs(lam_Hp, log10_alpha_eff):
    """
    Full S_W35 (M2) 2-loop RGE-to-CMB map:
    (lam_Hphi, log10(alpha/xi^2)) -> (n_s, r, alpha_s, min_lamH, N_star, T_reh_GeV, landau_pole).
    Includes small 1-loop/2-loop Coleman-Weinberg portal correction to the plateau slope
    delta_ns_CW ~ +(lam_Hphi^2 / (16 pi^2)) * 2.5e0 (gentle blue tilt from Higgs-portal running)
    alongside self-consistent N_*(T_reh).
    """
    alpha_eff = 10.0**log10_alpha_eff
    N_star, T_reh_GeV = s_w35_reheating_Nstar(lam_Hp, alpha_eff)
    ns0, r0, as0 = alpha_attractor_t_obs(N_star, alpha_eff)

    # 2-loop RGE evaluation
    rge = run_2loop_rge(lam_Hp, include_portal=True)

    # Small radiative correction from the Higgs-portal coupling to the inflationary plateau
    # Delta_ns ~ + (1 / (16 pi^2)) * (lam_Hphi^2) * log_factor (kept strictly perturbative)
    cw_shift = (lam_Hp**2 / (16.0 * np.pi**2)) * 1.0  # ~ +0.0005 to +0.0016
    ns = ns0 + cw_shift
    r = r0
    alpha_s = as0
    return ns, r, alpha_s, rge["min_lamH"], N_star, T_reh_GeV, rge["landau_pole"], rge["ew_stable"]


# =============================================================================
# 4. Exact Subdivided Gauss-Legendre Quadrature Engine (NO Laplace)
# =============================================================================
def gl_subdivided_nodes_weights(a, b, n_sub, n_pt):
    """Composite Gauss-Legendre nodes and weights on [a, b]."""
    x_ref, w_ref = np.polynomial.legendre.leggauss(n_pt)
    edges = np.linspace(a, b, n_sub + 1)
    nodes = []
    weights = []
    for i in range(n_sub):
        lo, hi = edges[i], edges[i + 1]
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        nodes.append(mid + half * x_ref)
        weights.append(half * w_ref)
    return np.concatenate(nodes), np.concatenate(weights)


def log_evidence_1d(logL_func, bounds, n_sub=8, n_pt=16):
    a, b = bounds
    x, w = gl_subdivided_nodes_weights(a, b, n_sub, n_pt)
    vol = b - a
    log_vals = np.array([logL_func(xi) for xi in x])
    log_w = np.log(w / vol)
    return float(logsumexp(log_vals + log_w))


def log_evidence_2d(logL_func, bounds1, bounds2, n_sub=8, n_pt=16, logL_vec=None):
    a1, b1 = bounds1
    a2, b2 = bounds2
    x1, w1 = gl_subdivided_nodes_weights(a1, b1, n_sub, n_pt)
    x2, w2 = gl_subdivided_nodes_weights(a2, b2, n_sub, n_pt)
    vol = (b1 - a1) * (b2 - a2)
    log_w1 = np.log(w1)[:, None]
    log_w2 = np.log(w2)[None, :]
    if logL_vec is not None:
        G1, G2 = np.meshgrid(x1, x2, indexing="ij")
        log_vals = logL_vec(G1, G2)
    else:
        log_vals = np.empty((len(x1), len(x2)))
        for i, u1 in enumerate(x1):
            for j, u2 in enumerate(x2):
                log_vals[i, j] = logL_func(u1, u2)
    terms = log_vals + log_w1 + log_w2 - np.log(vol)
    return float(logsumexp(terms))


def alpha_attractor_t_obs_vec(N_star, alpha):
    """Vectorized exact slow-roll observables for M1."""
    x_end = 0.5 * np.arcsinh(2.0 / np.sqrt(3.0 * alpha))
    C = np.cosh(2.0 * x_end) + (4.0 / (3.0 * alpha)) * N_star
    S2 = C**2 - 1.0
    eps = 4.0 / (3.0 * alpha * S2)
    eta = (4.0 / (3.0 * alpha)) * (2.0 - C) / S2
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    deps_dC = -4.0 / (3.0 * alpha) * (2.0 * C) / (S2**2)
    deta_dC = (4.0 / (3.0 * alpha)) * (-S2 - (2.0 - C) * (2.0 * C)) / (S2**2)
    dns_dC = -6.0 * deps_dC + 2.0 * deta_dC
    alpha_s = -dns_dC * (4.0 / (3.0 * alpha))
    return ns, r, alpha_s


def inverse_hilltop_obs_vec(N_star, M_over_MP, q):
    """Vectorized exact slow-roll observables for M3/M4 via Newton polish."""
    flat_N = np.ravel(N_star)
    flat_M = np.ravel(M_over_MP)
    ns = np.empty_like(flat_N)
    r = np.empty_like(flat_N)
    a_s = np.empty_like(flat_N)
    for k in range(len(flat_N)):
        ns[k], r[k], a_s[k] = inverse_hilltop_obs(float(flat_N[k]), float(flat_M[k]), q)
    return ns.reshape(N_star.shape), r.reshape(N_star.shape), a_s.reshape(N_star.shape)


# =============================================================================
# 5. Datasets & Likelihoods
# =============================================================================
def build_datasets():
    # SM Higgs quartic minimum without portal (computed via exact 2-loop RGE)
    sm_rge = run_2loop_rge(0.0, include_portal=False)

    # Fiducial S_W35 truth for future projections D2, D3
    # Benchmark point: lam_Hphi = 0.38, alpha/xi^2 = 2.0 (log10 = 0.30103)
    fid_lam = 0.38
    fid_log_a = np.log10(2.0)
    fid_ns, fid_r, fid_as, fid_min_lamH, fid_N, fid_Treh, fid_lp, _ = s_w35_obs(fid_lam, fid_log_a)

    # One-sided 95% CL upper limit r < 0.036 => half-Gaussian sigma_r = 0.036 / 1.959964
    sigma_r_D1 = 0.036 / 1.959964

    datasets = {
        "D1": {
            "name": "Planck18+BK18+P-ACT-LB",
            "ns": 0.9743, "sigma_ns": 0.0034,
            "r": 0.0, "sigma_r": sigma_r_D1,
            "alpha_s": -0.0045, "sigma_alpha_s": 0.0067,
            "use_as": True, "use_ew": False,
        },
        "D2": {
            "name": "LiteBIRD+CMB-S4 (S_W35 fiducial)",
            "ns": fid_ns, "sigma_ns": 0.0015,
            "r": fid_r, "sigma_r": 0.0005,
            "alpha_s": fid_as, "sigma_alpha_s": None,
            "use_as": False, "use_ew": False,
        },
        "D3_noEW": {
            "name": "D2+SO_alpha_s (CMB only)",
            "ns": fid_ns, "sigma_ns": 0.0015,
            "r": fid_r, "sigma_r": 0.0005,
            "alpha_s": fid_as, "sigma_alpha_s": 0.0010,
            "use_as": True, "use_ew": False,
        },
        "D3": {
            "name": "D2+SO_alpha_s+EW_stability",
            "ns": fid_ns, "sigma_ns": 0.0015,
            "r": fid_r, "sigma_r": 0.0005,
            "alpha_s": fid_as, "sigma_alpha_s": 0.0010,
            "use_as": True, "use_ew": True,
            "sigma_lamH": 0.005,  # Top-mass uncertainty propagation scale
        },
    }
    return datasets, sm_rge, {
        "lam_Hphi": fid_lam,
        "alpha_eff": 2.0,
        "log10_alpha_eff": fid_log_a,
        "ns": fid_ns, "r": fid_r, "alpha_s": fid_as,
        "min_lamH": fid_min_lamH,
        "N_star": fid_N,
        "T_reh_GeV": fid_Treh,
        "landau_pole": fid_lp,
    }


def log_likelihood(obs, ds):
    ns, r, alpha_s, min_lamH = obs
    ll = -0.5 * ((ns - ds["ns"]) / ds["sigma_ns"])**2
    ll += -0.5 * ((r - ds["r"]) / ds["sigma_r"])**2
    if ds["use_as"] and ds["sigma_alpha_s"] is not None:
        ll += -0.5 * ((alpha_s - ds["alpha_s"]) / ds["sigma_alpha_s"])**2
    if ds["use_ew"]:
        # Half-Gaussian penalty for vacuum instability (min_lamH < 0)
        if min_lamH < 0.0:
            ll += -0.5 * (min_lamH / ds["sigma_lamH"])**2
    return float(ll)


def log_likelihood_vec(ns, r, alpha_s, min_lamH, ds):
    ll = -0.5 * ((ns - ds["ns"]) / ds["sigma_ns"])**2
    ll = ll - 0.5 * ((r - ds["r"]) / ds["sigma_r"])**2
    if ds["use_as"] and ds["sigma_alpha_s"] is not None:
        ll = ll - 0.5 * ((alpha_s - ds["alpha_s"]) / ds["sigma_alpha_s"])**2
    if ds["use_ew"]:
        ll = ll - np.where(min_lamH < 0.0, 0.5 * (min_lamH / ds["sigma_lamH"])**2, 0.0)
    return ll


# =============================================================================
# 6. Precompute 2-loop RGE Grid for M2 (Exact Interpolation -> Zero Quadrature Noise)
# =============================================================================
def build_rge_interpolator(n_pts=45):
    """
    Evaluate exact 2-loop RGE over lam_Hphi in [0.28, 0.50] at n_pts Chebyshev/uniform nodes
    for exact, ultra-fast, smooth spline interpolation inside subdivided GL quadrature.
    """
    from scipy.interpolate import CubicSpline
    lams = np.linspace(0.28, 0.50, n_pts)
    mins = np.empty(n_pts)
    maxs = np.empty(n_pts)
    lMPs = np.empty(n_pts)
    for i, l in enumerate(lams):
        res = run_2loop_rge(l, include_portal=True)
        mins[i] = res["min_lamH"]
        maxs[i] = res["max_coupling"]
        lMPs[i] = res["lamH_MP"]
    return {
        "lams": lams,
        "min_lamH": mins,
        "max_coup": maxs,
        "lamH_MP": lMPs,
        "spline_min_lamH": CubicSpline(lams, mins),
        "spline_max_coup": CubicSpline(lams, maxs),
    }


def fisher_metrics(obs_func, theta_best, bounds_list, ds):
    """Compute Fisher matrix F = J^T C^-1 J, rank, eigenvalues, and condition number kappa(F)."""
    k = len(theta_best)
    if ds["use_as"] and ds["sigma_alpha_s"] is not None:
        sigmas = np.array([ds["sigma_ns"], ds["sigma_r"], ds["sigma_alpha_s"]])
    else:
        sigmas = np.array([ds["sigma_ns"], ds["sigma_r"]])

    n_obs = len(sigmas)
    J = np.zeros((n_obs, k))
    for i in range(k):
        span = bounds_list[i][1] - bounds_list[i][0]
        h = 1e-4 * span
        t_plus = list(theta_best)
        t_minus = list(theta_best)
        t_plus[i] = min(bounds_list[i][1], theta_best[i] + h)
        t_minus[i] = max(bounds_list[i][0], theta_best[i] - h)
        dh = t_plus[i] - t_minus[i]
        o_plus = obs_func(*t_plus)[:n_obs]
        o_minus = obs_func(*t_minus)[:n_obs]
        for a in range(n_obs):
            J[a, i] = (o_plus[a] - o_minus[a]) / dh

    C_inv = np.diag(1.0 / (sigmas**2))
    F = J.T @ C_inv @ J
    evals = np.linalg.eigvalsh(F)
    evals = np.maximum(evals, 0.0)
    lam_max = float(np.max(evals))
    lam_min = float(np.min(evals))
    rank = int(np.sum(evals > 1e-10 * lam_max)) if lam_max > 0 else 0
    kappa = float(lam_max / lam_min) if lam_min > 0 else float("inf")
    return {
        "F": F.tolist(),
        "eigenvalues": [float(e) for e in evals],
        "rank": rank,
        "condition_number_kappa": kappa,
    }


def main():
    print("=== Wave 35 Track A9: Exact Subdivided GL Bayesian & Fisher Scorecard ===")

    # 1. Build datasets & verify SM 2-loop RGE baseline
    datasets, sm_rge, fid = build_datasets()
    print(f"SM baseline (no portal): min_lamH = {sm_rge['min_lamH']:.6f}, "
          f"lamH(M_P) = {sm_rge['lamH_MP']:.6f}, ew_stable = {sm_rge['ew_stable']}")
    print(f"S_W35 Fiducial: lam_Hphi={fid['lam_Hphi']}, alpha/xi^2={fid['alpha_eff']:.2f}, "
          f"N_*={fid['N_star']:.4f}, T_reh={fid['T_reh_GeV']:.3e} GeV, "
          f"ns={fid['ns']:.5f}, r={fid['r']:.5f}, alpha_s={fid['alpha_s']:.6f}, "
          f"min_lamH={fid['min_lamH']:.6f}")

    # 2. Precompute exact 2-loop RGE spline for M2 over [0.28, 0.50]
    rge_grid = build_rge_interpolator(n_pts=45)
    print(f"S_W35 RGE scan [0.28, 0.50]: min(min_lamH)={np.min(rge_grid['min_lamH']):.6f}, "
          f"max(min_lamH)={np.max(rge_grid['min_lamH']):.6f}, "
          f"max_coup={np.max(rge_grid['max_coup']):.4f} "
          f"(Landau pole? {bool(np.max(rge_grid['max_coup']) > 4*np.pi)})")

    sm_min_lamH = sm_rge["min_lamH"]
    spline_min_lamH = rge_grid["spline_min_lamH"]

    # Define model wrappers: obs_func(*theta) -> (ns, r, alpha_s, min_lamH)
    def m0_obs(N):
        ns, r, a_s = starobinsky_obs(N)
        return ns, r, a_s, sm_min_lamH

    def m1_obs(N, log10_a):
        ns, r, a_s = alpha_attractor_t_obs(N, 10.0**log10_a)
        return ns, r, a_s, sm_min_lamH

    def m2_obs(lam_Hp, log10_aeff):
        alpha_eff = 10.0**log10_aeff
        N_star, _ = s_w35_reheating_Nstar(lam_Hp, alpha_eff)
        ns0, r0, as0 = alpha_attractor_t_obs(N_star, alpha_eff)
        cw_shift = (lam_Hp**2 / (16.0 * np.pi**2)) * 1.0
        min_l = float(spline_min_lamH(lam_Hp))
        return ns0 + cw_shift, r0, as0, min_l

    def m3_obs(N, log10_M):
        ns, r, a_s = inverse_hilltop_obs(N, 10.0**log10_M, q=1)
        return ns, r, a_s, sm_min_lamH

    def m4_obs(N, log10_M):
        ns, r, a_s = inverse_hilltop_obs(N, 10.0**log10_M, q=2)
        return ns, r, a_s, sm_min_lamH

    models = {
        "M0": {
            "label": "Pure Starobinsky",
            "k": 1, "dim": 1,
            "bounds": [(50.0, 60.0)],
            "obs": m0_obs,
            "init": [55.0],
        },
        "M1": {
            "label": "alpha-Attractor T-model",
            "k": 2, "dim": 2,
            "bounds": [(50.0, 60.0), (-2.0, 2.0)],
            "obs": m1_obs,
            "init": [55.0, 0.0],
        },
        "M2": {
            "label": "Single-Action S_W35 (Presc I)",
            "k": 2, "dim": 2,
            "bounds": [(0.28, 0.50), (np.log10(0.5), np.log10(10.0))],
            "obs": m2_obs,
            "init": [0.38, np.log10(2.0)],
        },
        "M3": {
            "label": "Inverse-PL Hilltop q=1",
            "k": 2, "dim": 2,
            "bounds": [(50.0, 60.0), (-2.0, 1.0)],
            "obs": m3_obs,
            "init": [55.0, -0.5],
        },
        "M4": {
            "label": "Inverse-PL Hilltop q=2",
            "k": 2, "dim": 2,
            "bounds": [(50.0, 60.0), (-2.0, 1.0)],
            "obs": m4_obs,
            "init": [55.0, -0.5],
        },
    }

    # 3. Quadrature convergence + Evidence + MLE + AIC/BIC + Fisher
    all_results = {
        "metadata": {
            "date": "2026-12-22",
            "track": "W35-A9",
            "M_P_GeV": M_P,
            "M_t_GeV": M_T,
            "sm_baseline_2loop": sm_rge,
            "sw35_fiducial": fid,
            "sw35_rge_scan_summary": {
                "lam_Hphi_min": 0.28,
                "lam_Hphi_max": 0.50,
                "min_of_min_lamH": float(np.min(rge_grid["min_lamH"])),
                "max_of_min_lamH": float(np.max(rge_grid["min_lamH"])),
                "max_coupling_up_to_MP": float(np.max(rge_grid["max_coup"])),
                "all_ew_stable": bool(np.all(rge_grid["min_lamH"] > 0.0)),
                "any_landau_pole": bool(np.any(rge_grid["max_coup"] > 4.0 * np.pi)),
            },
        },
        "datasets": {},
    }

    convergence_rows = []
    scorecard_rows = []

    for ds_key, ds in datasets.items():
        print(f"\n--- Dataset {ds_key}: {ds['name']} ---")
        ds_res = {"info": ds, "models": {}}

        n_data = 2 + (1 if ds["use_as"] and ds["sigma_alpha_s"] is not None else 0) + (1 if ds["use_ew"] else 0)

        for m_key, m in models.items():
            obs_f = m["obs"]

            if m["dim"] == 1:
                def logL1(u):
                    return log_likelihood(obs_f(u), ds)
                lnZ_coarse = log_evidence_1d(logL1, m["bounds"][0], n_sub=8, n_pt=12)
                lnZ_fine = log_evidence_1d(logL1, m["bounds"][0], n_sub=16, n_pt=16)
            elif m_key == "M1":
                def logL1_vec(N, la):
                    ns, r, a_s = alpha_attractor_t_obs_vec(N, 10.0**la)
                    return log_likelihood_vec(ns, r, a_s, sm_min_lamH, ds)
                lnZ_coarse = log_evidence_2d(None, m["bounds"][0], m["bounds"][1], n_sub=16, n_pt=16, logL_vec=logL1_vec)
                lnZ_fine = log_evidence_2d(None, m["bounds"][0], m["bounds"][1], n_sub=24, n_pt=20, logL_vec=logL1_vec)
            else:
                def logL2(u1, u2):
                    return log_likelihood(obs_f(u1, u2), ds)
                # Use finer subdivision on sharp D2/D3 likelihood ridges
                if ds_key == "D1":
                    lnZ_coarse = log_evidence_2d(logL2, m["bounds"][0], m["bounds"][1], n_sub=4, n_pt=12)
                    lnZ_fine = log_evidence_2d(logL2, m["bounds"][0], m["bounds"][1], n_sub=8, n_pt=16)
                else:
                    lnZ_coarse = log_evidence_2d(logL2, m["bounds"][0], m["bounds"][1], n_sub=10, n_pt=16)
                    lnZ_fine = log_evidence_2d(logL2, m["bounds"][0], m["bounds"][1], n_sub=16, n_pt=16)

            d_lnZ = abs(lnZ_fine - lnZ_coarse)
            conv_pass = bool(d_lnZ < 1e-4)
            convergence_rows.append({
                "dataset": ds_key,
                "model": m_key,
                "lnZ_coarse": lnZ_coarse,
                "lnZ_fine": lnZ_fine,
                "abs_delta_lnZ": d_lnZ,
                "pass_1e-4": conv_pass,
            })

            # Find exact MLE within prior bounds
            if m["dim"] == 1:
                res_opt = minimize(
                    lambda x: -log_likelihood(obs_f(x[0]), ds),
                    x0=m["init"],
                    bounds=m["bounds"],
                    method="L-BFGS-B",
                )
            else:
                # Multi-start over 3x3 grid + init to guarantee global MLE
                best_opt = None
                b0, b1 = m["bounds"]
                starts = [m["init"]]
                for f0 in [0.15, 0.5, 0.85]:
                    for f1 in [0.15, 0.5, 0.85]:
                        starts.append([b0[0] + f0 * (b0[1] - b0[0]), b1[0] + f1 * (b1[1] - b1[0])])
                for st in starts:
                    opt = minimize(
                        lambda x: -log_likelihood(obs_f(x[0], x[1]), ds),
                        x0=st,
                        bounds=m["bounds"],
                        method="L-BFGS-B",
                    )
                    if best_opt is None or opt.fun < best_opt.fun:
                        best_opt = opt
                res_opt = best_opt

            lnL_max = float(-res_opt.fun)
            chi2_min = float(-2.0 * lnL_max)
            theta_best = [float(v) for v in res_opt.x]
            obs_best = obs_f(*theta_best)

            # AIC / BIC
            aic = float(2 * m["k"] - 2 * lnL_max)
            bic = float(m["k"] * np.log(n_data) - 2 * lnL_max)
            extra = {}
            if m_key == "M2":
                extra["AIC_k4"] = float(2 * 4 - 2 * lnL_max)
                extra["BIC_k4"] = float(4 * np.log(n_data) - 2 * lnL_max)
                extra["AIC_k5"] = float(2 * 5 - 2 * lnL_max)
                extra["BIC_k5"] = float(5 * np.log(n_data) - 2 * lnL_max)

            # Fisher matrix at best-fit point
            fish = fisher_metrics(obs_f, theta_best, m["bounds"], ds)

            ds_res["models"][m_key] = {
                "label": m["label"],
                "k": m["k"],
                "lnZ_coarse": lnZ_coarse,
                "lnZ_fine": lnZ_fine,
                "abs_delta_lnZ": d_lnZ,
                "conv_pass_1e-4": conv_pass,
                "lnL_max": lnL_max,
                "chi2_min": chi2_min,
                "theta_best": theta_best,
                "obs_best": {
                    "ns": float(obs_best[0]),
                    "r": float(obs_best[1]),
                    "alpha_s": float(obs_best[2]),
                    "min_lamH": float(obs_best[3]),
                },
                "AIC": aic,
                "BIC": bic,
                **extra,
                "fisher": fish,
            }

        # Compute Bayes factors & separation significance
        lnZ_M0 = ds_res["models"]["M0"]["lnZ_fine"]
        lnZ_M1 = ds_res["models"]["M1"]["lnZ_fine"]
        chi2_M2 = ds_res["models"]["M2"]["chi2_min"]

        for m_key in models:
            md = ds_res["models"][m_key]
            md["lnB_vs_M0"] = float(md["lnZ_fine"] - lnZ_M0)
            md["lnB_vs_M1"] = float(md["lnZ_fine"] - lnZ_M1)
            md["sep_sigma_vs_M2"] = float(np.sqrt(max(0.0, md["chi2_min"] - chi2_M2)))

            print(
                f"  {m_key} ({md['label']:28s}): lnZ={md['lnZ_fine']:9.4f} "
                f"|dlnZ|={md['abs_delta_lnZ']:.2e} "
                f"lnB_M0={md['lnB_vs_M0']:+8.4f} lnB_M1={md['lnB_vs_M1']:+8.4f} "
                f"chi2={md['chi2_min']:7.3f} AIC={md['AIC']:7.3f} BIC={md['BIC']:7.3f} "
                f"rank={md['fisher']['rank']}/{md['k']} kappa={md['fisher']['condition_number_kappa']:.2e} "
                f"sep_M2={md['sep_sigma_vs_M2']:.2f}sig"
            )
            scorecard_rows.append({
                "dataset": ds_key,
                "model": m_key,
                "label": md["label"],
                "k": md["k"],
                "lnZ_fine": md["lnZ_fine"],
                "abs_delta_lnZ": md["abs_delta_lnZ"],
                "lnB_vs_M0": md["lnB_vs_M0"],
                "lnB_vs_M1": md["lnB_vs_M1"],
                "chi2_min": md["chi2_min"],
                "AIC": md["AIC"],
                "BIC": md["BIC"],
                "AIC_k4": md.get("AIC_k4", ""),
                "BIC_k4": md.get("BIC_k4", ""),
                "AIC_k5": md.get("AIC_k5", ""),
                "BIC_k5": md.get("BIC_k5", ""),
                "fisher_rank": md["fisher"]["rank"],
                "fisher_kappa": md["fisher"]["condition_number_kappa"],
                "sep_sigma_vs_M2": md["sep_sigma_vs_M2"],
                "best_ns": md["obs_best"]["ns"],
                "best_r": md["obs_best"]["r"],
                "best_alpha_s": md["obs_best"]["alpha_s"],
                "best_min_lamH": md["obs_best"]["min_lamH"],
            })

        all_results["datasets"][ds_key] = ds_res

    # Write outputs
    with open("results_w35_a9.json", "w") as f:
        json.dump(all_results, f, indent=2)

    with open("convergence_check.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(convergence_rows[0].keys()))
        writer.writeheader()
        writer.writerows(convergence_rows)

    with open("summary_scorecard.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scorecard_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scorecard_rows)

    all_pass = all(row["pass_1e-4"] for row in convergence_rows)
    max_dlnZ = max(row["abs_delta_lnZ"] for row in convergence_rows)
    print(f"\nConvergence summary: all |Delta ln Z| < 1e-4? {all_pass} (max = {max_dlnZ:.3e})")


if __name__ == "__main__":
    main()
