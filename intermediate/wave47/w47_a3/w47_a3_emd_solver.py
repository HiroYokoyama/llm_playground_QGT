#!/usr/bin/env python3
"""
Wave 47 Track W47-A3:
Exact 3-Equation Coupled EMD High-Resolution Survival Boundary & BBN/XLZD Pincer.

Integrates the coupled 3-equation Boltzmann system for real singlet scalar
Higgs-portal dark matter S in an early matter-dominated (EMD) phase driven by
a decaying modulus/field phi:
    d rho_phi / da + (3/a) rho_phi = - Gamma_phi rho_phi / (a H)
    d rho_R   / da + (4/a) rho_R   = + Gamma_phi rho_phi / (a H)
    d n_S     / da + (3/a) n_S     = - <sigma v> (n_S^2 - n_{S,eq}^2) / (a H)

Enforces exact relic density matching Omega_S h^2 = 0.1200, then applies:
  (a) BBN bound: T_reh >= 4.7 MeV
  (b) Perturbative unitarity |a_0| <= 1/2 (coupled-channel high-energy J=0)
      and 1-loop Landau pole Lambda_LP > 10 * m_S
  (c) Scheme II EFT-decoupled sigma_SI = sigma_SI^tree * (1 - 0.3019 +- 0.0419)
      against LZ 2024 and XLZD (3.0e-48 * (m_S / TeV) cm^2).
"""

import json
import math
import os
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import kve

# =============================================================================
# Physical Constants (PDG 2024 / Planck 2018)
# =============================================================================
M_PL = 2.43536e18          # Reduced Planck mass [GeV]
V_EW = 246.22              # Higgs VEV [GeV]
M_H = 125.25               # Higgs mass [GeV]
GAMMA_H = 4.07e-3          # Higgs total width [GeV]
M_W = 80.3692              # W mass [GeV]
M_Z = 91.1876              # Z mass [GeV]
M_T = 172.57               # Top quark mass [GeV]
M_N = 0.9389187            # Average nucleon mass [GeV]
F_N = 0.30                 # Higgs-nucleon coupling (central value)
GEV2_TO_CM2 = 3.89379372e-28  # hbar^2 c^2 [GeV^2 cm^2]

# Relic density prefactor: s0 * h^2 / rho_crit0 = 2891.2 / 1.05367e-5
OMEGA_PREF = 2.7439e8      # [GeV^-1]
OMEGA_TARGET = 0.1200

# Scheme II EFT-decoupled shift from W46-A2: -30.19% +- 4.19%
SCHEME2_CENTRAL = 1.0 - 0.3019       # 0.6981
SCHEME2_ERR = 0.0419                 # +- 0.0419
SCHEME2_LOW = SCHEME2_CENTRAL - SCHEME2_ERR   # 0.6562 (most permissive)
SCHEME2_HIGH = SCHEME2_CENTRAL + SCHEME2_ERR  # 0.7400 (most stringent)

# Experimental & cosmological bounds
T_BBN_MIN_GEV = 4.7e-3     # 4.7 MeV BBN lower bound on T_reh

def sigma_lz2024_cm2(m_s_gev: float) -> float:
    """LZ 2024 (4.2 t-yr, arXiv:2410.17036) high-mass SI limit [cm^2]."""
    return 2.8e-47 * (m_s_gev / 1000.0)

def sigma_xlzd_cm2(m_s_gev: float) -> float:
    """XLZD 2050 target SI sensitivity [cm^2] specified in W47-A3."""
    return 3.0e-48 * (m_s_gev / 1000.0)

# =============================================================================
# Relativistic degrees of freedom g_*(T) and g_{*s}(T) (smooth SM parameterization)
# =============================================================================
# Log10(T / GeV) table anchored to Drees-Hajkarim-Schmitz / Borsanyi et al.
_LOGT_GRID = np.array([
    -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.7, -0.5, -0.3, -0.1,
     0.0,  0.3,  0.6,  1.0,  1.5,  2.0,  2.3,  2.6,  3.0,  6.0
])
_GSTAR_GRID = np.array([
     3.36, 3.36, 3.55, 10.75, 10.75, 17.25, 45.0, 61.75, 70.0, 75.0,
     77.0, 82.0, 86.25, 86.25, 92.0, 102.0, 106.75, 106.75, 106.75, 106.75
])
_GSTARS_GRID = np.array([
     3.91, 3.91, 4.10, 10.75, 10.75, 17.25, 45.0, 61.75, 70.0, 75.0,
     77.0, 82.0, 86.25, 86.25, 92.0, 102.0, 106.75, 106.75, 106.75, 106.75
])

def g_star(T_gev: float) -> float:
    return float(np.interp(math.log10(max(T_gev, 1e-4)), _LOGT_GRID, _GSTAR_GRID))

def g_star_s(T_gev: float) -> float:
    return float(np.interp(math.log10(max(T_gev, 1e-4)), _LOGT_GRID, _GSTARS_GRID))

def T_from_rhoR(rho_R: float) -> float:
    """Invert rho_R = (pi^2 / 30) g_*(T) T^4 with 2-step fixed-point polish."""
    if rho_R <= 0.0:
        return 1e-6
    pref = math.pi**2 / 30.0
    T = (rho_R / (pref * 106.75))**0.25
    for _ in range(3):
        gs = g_star(T)
        T = (rho_R / (pref * gs))**0.25
    return T

def rhoR_from_T(T_gev: float) -> float:
    return (math.pi**2 / 30.0) * g_star(T_gev) * T_gev**4

def entropy_from_T(T_gev: float) -> float:
    return (2.0 * math.pi**2 / 45.0) * g_star_s(T_gev) * T_gev**3

def gamma_phi_from_Treh(T_reh: float) -> float:
    """Standard definition Gamma_phi = H(T_reh) in radiation domination."""
    gs = g_star(T_reh)
    return math.sqrt(math.pi**2 * gs / 90.0) * T_reh**2 / M_PL

# =============================================================================
# Real Singlet Scalar Cross Section, Direct Detection, Unitarity & Landau Pole
# =============================================================================
def sigmav_eff(m_s: float, lam_hs: float) -> float:
    """
    Tree-level s-wave annihilation cross section <sigma v> [GeV^-2]
    for real singlet scalar S S -> hh, W+W-, ZZ, t tbar.
    Exact threshold factors included; reproduces lambda_HS^2 / (16 pi m_S^2)
    in the heavy limit m_S >> m_t, m_h, m_W, m_Z.
    """
    s = 4.0 * m_s**2
    prop_denom = (s - M_H**2)**2 + (M_H * GAMMA_H)**2
    # S S -> W+ W-
    sv_ww = 0.0
    if m_s > M_W:
        rw = (M_W / m_s)**2
        sv_ww = (lam_hs**2 / (32.0 * math.pi * m_s**2)) * (16.0 * m_s**4 / prop_denom) * \
                math.sqrt(1.0 - rw) * (1.0 - rw + 0.75 * rw**2)
    # S S -> Z Z
    sv_zz = 0.0
    if m_s > M_Z:
        rz = (M_Z / m_s)**2
        sv_zz = (lam_hs**2 / (64.0 * math.pi * m_s**2)) * (16.0 * m_s**4 / prop_denom) * \
                math.sqrt(1.0 - rz) * (1.0 - rz + 0.75 * rz**2)
    # S S -> h h (contact + s-channel + t/u-channel)
    sv_hh = 0.0
    if m_s > M_H:
        rh = (M_H / m_s)**2
        amp = 1.0 + 3.0 * M_H**2 / (s - M_H**2) - 2.0 * lam_hs * V_EW**2 / (2.0 * m_s**2 - M_H**2)
        sv_hh = (lam_hs**2 / (64.0 * math.pi * m_s**2)) * math.sqrt(1.0 - rh) * amp**2
    # S S -> t tbar
    sv_tt = 0.0
    if m_s > M_T:
        rt = (M_T / m_s)**2
        sv_tt = (3.0 * lam_hs**2 * M_T**2 / (4.0 * math.pi * prop_denom)) * (1.0 - rt)**1.5
    return sv_ww + sv_zz + sv_hh + sv_tt

def sigma_si_tree_cm2(m_s: float, lam_hs: float) -> float:
    """Tree-level Higgs-exchange spin-independent cross section [cm^2]."""
    mu_n = (m_s * M_N) / (m_s + M_N)
    sig_gev2 = (lam_hs**2 * F_N**2 / (4.0 * math.pi)) * (mu_n**2 * M_N**2) / (M_H**4 * m_s**2)
    return sig_gev2 * GEV2_TO_CM2

def max_partial_wave_a0(lam_hs: float, lam_s: float = 0.0) -> float:
    """
    Coupled-channel s-wave perturbative unitarity bound |a_0| <= 1/2
    for the neutral CP-even basis {SS/sqrt(2), hh/sqrt(2), G0G0/sqrt(2), G+G-}.
    With V = lam_H (H^dag H)^2 + (lam_HS/2) (H^dag H) S^2 + (lam_S/4!) S^4.
    """
    lam_h = M_H**2 / (2.0 * V_EW**2)  # ~0.1294
    # Exact largest eigenvalue of 1/(16 pi) * [[6*lam_H, sqrt(3)*lam_HS], [sqrt(3)*lam_HS, lam_S]]
    # Note: singlet combination of (hh/sqrt(2), G0G0/sqrt(2), G+G-) gives sqrt(3)*lam_HS
    # in the off-diagonal (since 1/sqrt(2) * (1 + 1 + 2)/sqrt(2) = sqrt(2),Wait:
    # check normalized singlet |phi_0> = (|hh/sqrt2> + |G0G0/sqrt2> + sqrt(2)|G+G->)/2.
    # <SS/sqrt2 | M | hh/sqrt2> = lam_HS/2, same for G0G0/sqrt2; <SS/sqrt2 | M | G+G-> = lam_HS/sqrt2.
    # Vector norm = sqrt( (1/2)^2 + (1/2)^2 + (1/sqrt2)^2 ) = sqrt(1) = 1!
    # With factor of 2 in symmetry -> |<SS|M|phi_0>| = lam_HS -> matrix element for a_0:
    # 1/(16*pi) * [[6*lam_H, 2*lam_HS], [2*lam_HS, lam_S]]
    # -> as lam_HS >> lam_H, a_0 -> lam_HS / (8 pi), so |a_0| <= 1/2 <=> lam_HS <= 4 pi!
    a = 6.0 * lam_h
    b = lam_s
    c = 2.0 * lam_hs
    eig_max = 0.5 * ((a + b) + math.sqrt((a - b)**2 + 4.0 * c**2))
    return abs(eig_max) / (16.0 * math.pi)

# Cache Landau pole ratio Lambda_LP / m_S for quick lookup
def landau_pole_ratio(m_s: float, lam_hs_0: float, lam_s_0: float = 0.0,
                      target_ratio: float = 10.0) -> tuple[bool, float]:
    """
    Integrate 1-loop SM + real singlet RGEs from mu = m_S to mu = 10^4 m_S
    (stopping early at 4*pi pole). Returns (passes_LP_gt_10mS, Lambda_LP / m_S).
    """
    if lam_hs_0 > 4.0 * math.pi:
        return False, 1.0
    # Approximate SM couplings at mu = 1 TeV (mild logarithmic running from m_Z to m_S)
    # Using exact 1-loop SM values evolved roughly to m_S:
    t_ew = math.log(max(m_s, 173.0) / 172.57)
    g1_0 = math.sqrt(5.0 / 3.0) * 0.357 / math.sqrt(max(0.5, 1.0 - (41.0 / 6.0) * (5.0 / 3.0) * 0.357**2 / (8.0 * math.pi**2) * t_ew))
    g2_0 = 0.652 / math.sqrt(max(0.5, 1.0 + (19.0 / 6.0) * 0.652**2 / (8.0 * math.pi**2) * t_ew))
    g3_0 = 1.166 / math.sqrt(max(0.5, 1.0 + 7.0 * 1.166**2 / (8.0 * math.pi**2) * t_ew))
    yt_0 = 0.935 * (1.0 - 0.04 * math.log10(max(m_s, 173.0) / 173.0))
    lam_h_0 = max(0.05, 0.1294 - 0.03 * math.log10(max(m_s, 173.0) / 173.0))

    inv_16pi2 = 1.0 / (16.0 * math.pi**2)
    def rhs(t, y):
        lh, lhs, ls, yt, g1, g2, g3 = y
        dlh = inv_16pi2 * (
            24.0 * lh**2 + 0.5 * lhs**2 - 6.0 * yt**4 + 12.0 * lh * yt**2
            - lh * (9.0 * g2**2 + 1.8 * g1**2)
            + 1.125 * g2**4 + 0.45 * g1**2 * g2**2 + 0.135 * g1**4
        )
        dlhs = inv_16pi2 * lhs * (
            12.0 * lh + 4.0 * lhs + ls + 6.0 * yt**2 - 4.5 * g2**2 - 0.9 * g1**2
        )
        dls = inv_16pi2 * (3.0 * ls**2 + 12.0 * lhs**2)
        dyt = inv_16pi2 * yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2)
        dg1 = inv_16pi2 * (41.0 / 10.0) * g1**3
        dg2 = inv_16pi2 * (-19.0 / 6.0) * g2**3
        dg3 = inv_16pi2 * (-7.0) * g3**3
        return [dlh, dlhs, dls, dyt, dg1, dg2, dg3]

    def pole_event(t, y):
        return 4.0 * math.pi - max(abs(y[0]), abs(y[1]), abs(y[2]))
    pole_event.terminal = True
    pole_event.direction = -1

    y0 = [lam_h_0, lam_hs_0, lam_s_0, yt_0, g1_0, g2_0, g3_0]
    t_max = math.log(1e4)  # Check up to 10^4 * m_S
    sol = solve_ivp(rhs, (0.0, t_max), y0, method='RK45', events=pole_event,
                    rtol=1e-6, atol=1e-8)
    if sol.t_events[0].size > 0:
        ratio = math.exp(float(sol.t_events[0][0]))
    else:
        ratio = 1e4
    return (ratio > target_ratio), ratio

def n_eq_single(m_s: float, T: float) -> float:
    """Exact Maxwell-Boltzmann equilibrium density n_eq = m^2 T / (2 pi^2) K_2(m/T)."""
    x = m_s / max(T, 1e-12)
    if x > 500.0:
        return 0.0
    return (m_s**2 * T / (2.0 * math.pi**2)) * float(kve(2, x)) * math.exp(-x)

# =============================================================================
# Exact 2-Equation Background Calibration (for target entropy dilution Delta)
# =============================================================================
def _clip(x: float, lo: float = -700.0, hi: float = 700.0) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x

def solve_background_calibration(T_i: float, T_reh: float, target_delta: float):
    """
    Find initial ratio r_i = rho_phi(a_i) / rho_R(a_i) at T = T_i such that
    integrating (d rho_phi/du, d rho_R/du) until phi decays (T_f << T_reh)
    gives exact entropy dilution:
        Delta = (s(a_f) * a_f^3) / (s(a_i) * a_i^3) = target_delta.
    Returns (r_i, u_f, achieved_delta, bg_sol).
    """
    rho_R_i = rhoR_from_T(T_i)
    s_i = entropy_from_T(T_i)
    gamma_phi = gamma_phi_from_Treh(T_reh)
    inv_3mpl2 = 1.0 / (3.0 * M_PL * M_PL)

    def integrate_bg(log10_r_i: float, return_sol: bool = False):
        r_i = 10.0**log10_r_i
        H_i = math.sqrt((1.0 + r_i) * rho_R_i * inv_3mpl2)
        u_reh_est = max(2.0, (2.0 / 3.0) * math.log(max(H_i / gamma_phi, 1.0)))
        u_f = u_reh_est + 6.5

        def rhs(u, y):
            y_phi, y_R = y
            rp_rel = math.exp(_clip(y_phi - 3.0 * u))
            rr_rel = math.exp(_clip(y_R - 4.0 * u))
            H = math.sqrt((rp_rel + rr_rel) * rho_R_i * inv_3mpl2)
            g_over_H = gamma_phi / max(H, 1e-300)
            return [-g_over_H, g_over_H * math.exp(_clip(y_phi - y_R + u))]

        y0 = [math.log(r_i), 0.0]
        sol = solve_ivp(rhs, (0.0, u_f), y0, method='Radau', rtol=1e-7, atol=1e-9,
                        dense_output=return_sol)
        y_R_f = sol.y[1, -1]
        rho_R_f = rho_R_i * math.exp(_clip(y_R_f - 4.0 * u_f))
        T_f = T_from_rhoR(rho_R_f)
        s_f = entropy_from_T(T_f)
        delta = (s_f * math.exp(3.0 * u_f)) / s_i
        if return_sol:
            return delta, u_f, T_f, sol
        return delta

    if target_delta <= 1.0001:
        u_f = math.log(T_i / min(T_reh * 0.1, T_i * 1e-3))
        return 0.0, u_f, 1.0, None

    # Tight empirical/analytic initial guess: Delta ~ 1.3 * r_i * (T_i / T_reh) * (g_*(T_i)/g_*(T_reh))^(1/4)
    g_ratio = (g_star(T_i) / g_star(T_reh))**0.25
    r_guess = max(1e-12, (target_delta - 1.0) * (T_reh / T_i) / (1.3 * g_ratio))
    lr_g = math.log10(r_guess)
    lo, hi = lr_g - 0.8, lr_g + 0.8
    log_td = math.log10(target_delta)
    f_lo = math.log10(max(integrate_bg(lo), 1.0)) - log_td
    f_hi = math.log10(max(integrate_bg(hi), 1.0)) - log_td
    while f_lo > 0.0 and lo > -20.0:
        hi, f_hi = lo, f_lo
        lo -= 1.5
        f_lo = math.log10(max(integrate_bg(lo), 1.0)) - log_td
    while f_hi < 0.0 and hi < 20.0:
        lo, f_lo = hi, f_hi
        hi += 1.5
        f_hi = math.log10(max(integrate_bg(hi), 1.0)) - log_td

    log10_r_opt = brentq(
        lambda lr: math.log10(max(integrate_bg(lr), 1.0)) - log_td,
        lo, hi, xtol=1e-4, rtol=1e-4
    )
    delta_ach, u_f, T_f, bg_sol = integrate_bg(log10_r_opt, return_sol=True)
    return 10.0**log10_r_opt, u_f, delta_ach, bg_sol

# =============================================================================
# Exact 3-Equation Coupled EMD Boltzmann Solver
# =============================================================================
def solve_3eq_relic(m_s: float, T_reh: float, delta: float, lam_hs: float,
                    r_i: float, u_f: float, T_i: float,
                    rtol: float = 1e-6, atol: float = 1e-8) -> tuple[float, float]:
    """
    Simultaneously integrate the 3 coupled equations (y_phi, y_R, y_S) in u = ln(a/a_i)
    using scipy.integrate.solve_ivp(method='Radau').
    Returns (Omega_S h^2, T_final [GeV]).
    """
    rho_R_i = rhoR_from_T(T_i)
    inv_3mpl2 = 1.0 / (3.0 * M_PL * M_PL)
    gamma_phi = gamma_phi_from_Treh(T_reh) if delta > 1.0001 else 0.0
    sv = sigmav_eff(m_s, lam_hs)
    n_ref = n_eq_single(m_s, T_i)
    if n_ref <= 0.0:
        n_ref = T_i**3 / (math.pi * math.pi)
    ln_n_ref = math.log(n_ref)

    # Ensure we integrate far enough past BOTH freeze-out (T ~ m_s/100) AND phi decay
    u_fo_end = math.log(max(T_i / (m_s / 120.0), 10.0)) + 2.0
    u_end = max(u_f, u_fo_end) if delta > 1.0001 else math.log(max(T_i / (m_s / 120.0), 30.0))

    if delta <= 1.0001:
        def rhs_rd(u, y):
            y_R, y_S = y
            rho_R = rho_R_i * math.exp(_clip(y_R - 4.0 * u))
            T = T_from_rhoR(rho_R)
            H = math.sqrt(rho_R * inv_3mpl2)
            n_eq = n_eq_single(m_s, T)
            n_s = n_ref * math.exp(_clip(y_S - 3.0 * u))
            if n_eq > 1e-100 * max(n_s, 1e-300):
                y_eq = math.log(n_eq) + 3.0 * u - ln_n_ref
                d = y_S - y_eq
                if d > 25.0:
                    dy_S = -(sv / H) * n_s
                else:
                    # Smooth equilibrium tracking bound prevents extreme stiffness jitter
                    dy_S = -(sv / H) * n_eq * (math.exp(_clip(d, -40.0, 40.0)) - math.exp(_clip(-d, -40.0, 40.0)))
            else:
                dy_S = -(sv / H) * n_s
            return [0.0, dy_S]

        sol = solve_ivp(rhs_rd, (0.0, u_end), [0.0, 0.0], method='Radau',
                        rtol=rtol, atol=atol)
        rho_R_f = rho_R_i * math.exp(_clip(sol.y[0, -1] - 4.0 * u_end))
        T_f = T_from_rhoR(rho_R_f)
        n_s_f = n_ref * math.exp(_clip(sol.y[1, -1] - 3.0 * u_end))
        Y_f = n_s_f / entropy_from_T(T_f)
        return OMEGA_PREF * m_s * Y_f, T_f

    ln_r_i = math.log(r_i)

    def rhs_3eq(u, y):
        y_phi, y_R, y_S = y
        rp_rel = math.exp(_clip(y_phi - 3.0 * u))
        rr_rel = math.exp(_clip(y_R - 4.0 * u))
        rho_R = rho_R_i * rr_rel
        T = T_from_rhoR(rho_R)
        H = math.sqrt((rp_rel + rr_rel) * rho_R_i * inv_3mpl2)
        H_safe = max(H, 1e-300)
        g_over_H = gamma_phi / H_safe

        dy_phi = -g_over_H
        dy_R = g_over_H * math.exp(_clip(y_phi - y_R + u))

        n_eq = n_eq_single(m_s, T)
        n_s = n_ref * math.exp(_clip(y_S - 3.0 * u))
        if n_eq > 1e-100 * max(n_s, 1e-300):
            y_eq = math.log(n_eq) + 3.0 * u - ln_n_ref
            d = y_S - y_eq
            if d > 25.0:
                dy_S = -(sv / H_safe) * n_s
            else:
                dy_S = -(sv / H_safe) * n_eq * (math.exp(_clip(d, -40.0, 40.0)) - math.exp(_clip(-d, -40.0, 40.0)))
        else:
            dy_S = -(sv / H_safe) * n_s
        return [dy_phi, dy_R, dy_S]

    sol = solve_ivp(rhs_3eq, (0.0, u_end), [ln_r_i, 0.0, 0.0], method='Radau',
                    rtol=rtol, atol=atol)
    rho_R_f = rho_R_i * math.exp(_clip(sol.y[1, -1] - 4.0 * u_end))
    T_f = T_from_rhoR(rho_R_f)
    n_s_f = n_ref * math.exp(_clip(sol.y[2, -1] - 3.0 * u_end))
    Y_f = n_s_f / entropy_from_T(T_f)
    return OMEGA_PREF * m_s * Y_f, T_f

def match_lambda_hs(m_s: float, T_reh: float, delta: float,
                    target_omega: float = OMEGA_TARGET,
                    lam_hint: float | None = None) -> dict:
    """
    Find exact lambda_HS matching Omega_S h^2 = 0.1200 using Brent's method
    on the exact 3-equation coupled EMD Boltzmann solver.
    """
    # Start deep in thermal equilibrium above BOTH m_S and T_reh
    T_i = max(m_s / 3.0, 5.0 * T_reh) if delta > 1.0001 else (m_s / 3.0)
    r_i, u_f, delta_ach, _ = solve_background_calibration(T_i, T_reh, delta)
    log_target = math.log10(target_omega)

    def obj(log10_lam: float) -> float:
        om, _ = solve_3eq_relic(m_s, T_reh, delta, 10.0**log10_lam, r_i, u_f, T_i)
        return math.log10(max(om, 1e-30)) - log_target

    if lam_hint is not None and lam_hint > 0.0:
        lam_guess = lam_hint
    else:
        lam_std_guess = 0.305 * (m_s / 1000.0)
        lam_guess = lam_std_guess / math.sqrt(max(delta, 1.0)) if T_reh < m_s / 20.0 else lam_std_guess

    # Smart bracket: expand only in the needed direction (avoids testing huge lam_HS unnecessarily)
    lg = math.log10(lam_guess)
    fg = obj(lg)
    if fg > 0.0:
        # Omega too large => need LARGER lambda_HS
        lo, f_lo = lg, fg
        hi = lg + 0.35
        f_hi = obj(hi)
        while f_hi > 0.0 and hi < 2.0:
            lo, f_lo = hi, f_hi
            hi += 0.5
            f_hi = obj(hi)
    else:
        # Omega too small => need SMALLER lambda_HS
        hi, f_hi = lg, fg
        lo = lg - 0.35
        f_lo = obj(lo)
        while f_lo < 0.0 and lo > -8.0:
            hi, f_hi = lo, f_lo
            lo -= 0.5
            f_lo = obj(lo)

    log10_lam_opt = brentq(obj, lo, hi, xtol=5e-4, rtol=5e-4)
    lam_opt = 10.0**log10_lam_opt
    om_check, T_f = solve_3eq_relic(m_s, T_reh, delta, lam_opt, r_i, u_f, T_i)

    sig_tree = sigma_si_tree_cm2(m_s, lam_opt)
    sig_s2_c = sig_tree * SCHEME2_CENTRAL
    sig_s2_lo = sig_tree * SCHEME2_LOW
    sig_s2_hi = sig_tree * SCHEME2_HIGH
    a0 = max_partial_wave_a0(lam_opt, 0.0)
    lp_ok, lp_ratio = landau_pole_ratio(m_s, lam_opt, 0.0, target_ratio=10.0)

    lz_lim = sigma_lz2024_cm2(m_s)
    xlzd_lim = sigma_xlzd_cm2(m_s)
    bbn_ok = T_reh >= T_BBN_MIN_GEV
    unit_ok = a0 <= 0.5
    theo_ok = bbn_ok and unit_ok and lp_ok

    return {
        "m_s_gev": m_s,
        "T_reh_gev": T_reh,
        "delta_target": delta,
        "delta_achieved": delta_ach,
        "r_i": r_i,
        "T_i_gev": T_i,
        "T_f_gev": T_f,
        "lam_hs": lam_opt,
        "omega_h2": om_check,
        "sigma_si_tree_cm2": sig_tree,
        "sigma_si_s2_central_cm2": sig_s2_c,
        "sigma_si_s2_low_cm2": sig_s2_lo,
        "sigma_si_s2_high_cm2": sig_s2_hi,
        "a0": a0,
        "lp_ratio": lp_ratio,
        "bbn_ok": bbn_ok,
        "unit_ok": unit_ok,
        "lp_ok": lp_ok,
        "lz_ok_central": sig_s2_c < lz_lim,
        "xlzd_ok_central": sig_s2_c < xlzd_lim,
        "xlzd_ok_low": sig_s2_lo < xlzd_lim,
        "xlzd_ok_high": sig_s2_hi < xlzd_lim,
        "survive_lz_central": theo_ok and (sig_s2_c < lz_lim),
        "survive_xlzd_central": theo_ok and (sig_s2_c < xlzd_lim),
        "survive_xlzd_low": theo_ok and (sig_s2_lo < xlzd_lim),
        "survive_xlzd_high": theo_ok and (sig_s2_hi < xlzd_lim),
    }

# =============================================================================
# Sanity check & benchmark test when run directly
# =============================================================================
if __name__ == "__main__":
    t0 = time.time()
    print("=== W47-A3 Exact 3-Equation EMD Solver Sanity Checks ===")
    # 1. Standard RD check at m_S = 1, 5, 10, 35 TeV
    for m_tev in [1.0, 5.0, 10.0, 35.0]:
        res = match_lambda_hs(m_tev * 1000.0, 100.0, 1.0)
        print(f"RD  m_S={m_tev:4.1f} TeV: lam_HS={res['lam_hs']:.4f}, "
              f"Omega={res['omega_h2']:.5f}, "
              f"sig_tree={res['sigma_si_tree_cm2']:.3e}, "
              f"sig_S2={res['sigma_si_s2_central_cm2']:.3e}, "
              f"a0={res['a0']:.4f}, LP/mS={res['lp_ratio']:.1f}")
    # 2. EMD check at m_S = 10 TeV, Delta = 1000, varying T_reh
    for t_reh in [0.005, 1.0, 50.0, 200.0, 400.0, 500.0]:
        res = match_lambda_hs(10000.0, t_reh, 1000.0)
        print(f"EMD m_S=10 TeV, D=1000, T_reh={t_reh:7.3f} GeV: "
              f"D_ach={res['delta_achieved']:.1f}, lam_HS={res['lam_hs']:.4f}, "
              f"sig_S2={res['sigma_si_s2_central_cm2']:.3e}, "
              f"XLZD={res['survive_xlzd_central']}")
    print(f"Sanity checks finished in {time.time() - t0:.2f} s")
