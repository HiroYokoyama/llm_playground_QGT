#!/usr/bin/env python3
"""
Wave 50 Track W50-A2 (Final Freeze):
Standalone Zero-Hardcoded-Path Package for:
  1. Mass-dependent canonical Scheme II EFT-decoupled EMD closure ceilings
     (exact 3-equation coupled stiff Radau Boltzmann solver, no external grids):
       - m_S in [10, 35] TeV, T_reh in [200, 1500] GeV, Delta in {100, 300, 1000, 10000}
       - W48-A3 T7 locked mass-dependent canonical Scheme II shift (lambda_S = 0):
           10 TeV: -30.65%, 15 TeV: -35.74%, 20 TeV: -39.68%,
           25 TeV: -42.79%, 30 TeV: -45.27%, 35 TeV: -47.26% (+-0.47% scale band)
       - Benchmarks: XLZD 3.0e-48 * (m_S/TeV) cm^2 and XLZD 4.8e-48 * (m_S/TeV) cm^2
       - Theoretical bounds: 1-loop Landau pole Lambda_LP > 10 * m_S,
         coupled-channel J=0 perturbative unitarity |a_0| <= 0.5, BBN T_reh >= 4.7 MeV.
  2. Poltergeist scalar-induced gravitational-wave spectrum Omega_GW h^2(f_peak)
     (Inomata et al., PRD 100, 043532 (2019), arXiv:1904.12879 sudden transition;
      Inomata et al., JCAP 10 (2019) 071, arXiv:1904.12878 gradual exponential decay)
     across T_reh in {50, 200, 500, 1000} GeV and k_max/k_reh in {10, 100, 225, 300, 450},
     with exact LISA (1e-13), DECIGO (1e-16), and ET/CE (1e-10) threshold crossing audit.

Local Python/NumPy/SciPy only. Zero external data files or hardcoded absolute paths.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import kve

# =============================================================================
# Physical Constants (PDG 2024 / Planck 2018)
# =============================================================================
M_PL = 2.43536e18            # Reduced Planck mass [GeV]
V_EW = 246.22                # Higgs VEV [GeV]
M_H = 125.25                 # Higgs mass [GeV]
GAMMA_H = 4.07e-3            # Higgs total width [GeV]
M_W = 80.3692                # W mass [GeV]
M_Z = 91.1876                # Z mass [GeV]
M_T = 172.57                 # Top quark mass [GeV]
M_N = 0.9389187              # Average nucleon mass [GeV]
F_N = 0.30                   # Higgs-nucleon coupling (central value)
GEV2_TO_CM2 = 3.89379372e-28 # hbar^2 c^2 [GeV^2 cm^2]

OMEGA_PREF = 2.7439e8        # s_0 * h^2 / rho_crit,0 [GeV^-1]
OMEGA_TARGET = 0.1200
T_BBN_MIN_GEV = 4.7e-3       # BBN lower bound on T_reh [GeV]

# =============================================================================
# Locked Mass-Dependent Canonical Scheme II Shift (W48-A3 T7, lambda_S = 0)
# =============================================================================
W48_A3_M_TEV = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
W48_A3_SHIFT_PCT = np.array([-30.65, -35.74, -39.68, -42.79, -45.27, -47.26])
W48_A3_MULT_CENTRAL = 1.0 + W48_A3_SHIFT_PCT / 100.0
W48_A3_SCALE_ERR = 0.0047    # +-0.47% on multiplier c

_W48_A3_INTERP = PchipInterpolator(W48_A3_M_TEV, W48_A3_MULT_CENTRAL)

CONST_SCHEMES = {
    "w46_a2_central": 1.0 - 0.3019,  # 0.6981
    "w47_a4_central": 1.0 - 0.3215,  # 0.6785
}

XLZD_BENCHMARKS = {
    "xlzd_3p0": 3.0e-48,  # 3.0e-48 * (m_S / TeV) cm^2
    "xlzd_4p8": 4.8e-48,  # 4.8e-48 * (m_S / TeV) cm^2
}

M_S_TEV_GRID = np.array([10.0, 12.5, 15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0])
T_REH_GEV_GRID = np.array([200.0, 320.0, 500.0, 750.0, 1000.0, 1250.0, 1500.0])
DEFAULT_DELTAS = [10000.0]

# Expected final-freeze reference targets at Delta = 10000
EXPECTED_LOCK = {
    "delta": 10000.0,
    "xlzd_3p0_t_max_gev": 1107.34,
    "xlzd_3p0_binding": "XLZD",
    "xlzd_4p8_t_max_gev": 1204.61,
    "xlzd_4p8_binding": "LP",
    "xlzd_3p0_w1000_min_tev": 32.44,
    "xlzd_3p0_w1000_max_tev": 35.00,
    "xlzd_4p8_w1000_min_tev": 28.98,
    "xlzd_4p8_w1000_max_tev": 35.00,
    "gradual_gw_max_le": 2.3e-18,
}


def c_scheme_w48_a3(m_tev: float, variant: str = "central") -> float:
    c = float(_W48_A3_INTERP(m_tev))
    if variant == "low":
        return c - W48_A3_SCALE_ERR  # most permissive (smaller sigma_SI)
    if variant == "high":
        return c + W48_A3_SCALE_ERR  # most stringent (larger sigma_SI)
    return c


def sigma_xlzd(m_tev: float, coeff: float) -> float:
    return coeff * m_tev


# =============================================================================
# Relativistic Degrees of Freedom g_*(T), g_{*s}(T)
# =============================================================================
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
    if rho_R <= 0.0:
        return 1e-6
    pref = math.pi**2 / 30.0
    T = (rho_R / (pref * 106.75))**0.25
    for _ in range(3):
        T = (rho_R / (pref * g_star(T)))**0.25
    return T


def rhoR_from_T(T_gev: float) -> float:
    return (math.pi**2 / 30.0) * g_star(T_gev) * T_gev**4


def entropy_from_T(T_gev: float) -> float:
    return (2.0 * math.pi**2 / 45.0) * g_star_s(T_gev) * T_gev**3


def gamma_phi_from_Treh(T_reh: float) -> float:
    gs = g_star(T_reh)
    return math.sqrt(math.pi**2 * gs / 90.0) * T_reh**2 / M_PL


# =============================================================================
# Real Singlet Scalar Cross Section, Direct Detection, Unitarity & Landau Pole
# =============================================================================
def sigmav_eff(m_s: float, lam_hs: float) -> float:
    s = 4.0 * m_s**2
    prop_denom = (s - M_H**2)**2 + (M_H * GAMMA_H)**2
    sv_ww = 0.0
    if m_s > M_W:
        rw = (M_W / m_s)**2
        sv_ww = (
            (lam_hs**2 / (32.0 * math.pi * m_s**2))
            * (16.0 * m_s**4 / prop_denom)
            * math.sqrt(1.0 - rw)
            * (1.0 - rw + 0.75 * rw**2)
        )
    sv_zz = 0.0
    if m_s > M_Z:
        rz = (M_Z / m_s)**2
        sv_zz = (
            (lam_hs**2 / (64.0 * math.pi * m_s**2))
            * (16.0 * m_s**4 / prop_denom)
            * math.sqrt(1.0 - rz)
            * (1.0 - rz + 0.75 * rz**2)
        )
    sv_hh = 0.0
    if m_s > M_H:
        rh = (M_H / m_s)**2
        amp = 1.0 + 3.0 * M_H**2 / (s - M_H**2) - 2.0 * lam_hs * V_EW**2 / (2.0 * m_s**2 - M_H**2)
        sv_hh = (lam_hs**2 / (64.0 * math.pi * m_s**2)) * math.sqrt(1.0 - rh) * amp**2
    sv_tt = 0.0
    if m_s > M_T:
        rt = (M_T / m_s)**2
        sv_tt = (3.0 * lam_hs**2 * M_T**2 / (4.0 * math.pi * prop_denom)) * (1.0 - rt)**1.5
    return sv_ww + sv_zz + sv_hh + sv_tt


def sigma_si_tree_cm2(m_s: float, lam_hs: float) -> float:
    mu_n = (m_s * M_N) / (m_s + M_N)
    sig_gev2 = (lam_hs**2 * F_N**2 / (4.0 * math.pi)) * (mu_n**2 * M_N**2) / (M_H**4 * m_s**2)
    return sig_gev2 * GEV2_TO_CM2


def max_partial_wave_a0(lam_hs: float, lam_s: float = 0.0) -> float:
    lam_h = M_H**2 / (2.0 * V_EW**2)
    a = 6.0 * lam_h
    b = lam_s
    c = 2.0 * lam_hs
    eig_max = 0.5 * ((a + b) + math.sqrt((a - b)**2 + 4.0 * c**2))
    return abs(eig_max) / (16.0 * math.pi)


def landau_pole_ratio(
    m_s: float, lam_hs_0: float, lam_s_0: float = 0.0, target_ratio: float = 10.0
) -> tuple[bool, float]:
    if lam_hs_0 > 4.0 * math.pi:
        return False, 1.0
    t_ew = math.log(max(m_s, 173.0) / 172.57)
    g1_0 = math.sqrt(5.0 / 3.0) * 0.357 / math.sqrt(
        max(0.5, 1.0 - (41.0 / 6.0) * (5.0 / 3.0) * 0.357**2 / (8.0 * math.pi**2) * t_ew)
    )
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
    sol = solve_ivp(rhs, (0.0, math.log(1e4)), y0, method="RK45", events=pole_event, rtol=1e-6, atol=1e-8)
    ratio = math.exp(float(sol.t_events[0][0])) if sol.t_events[0].size > 0 else 1e4
    return (ratio > target_ratio), ratio


def n_eq_single(m_s: float, T: float) -> float:
    x = m_s / max(T, 1e-12)
    if x > 500.0:
        return 0.0
    return (m_s**2 * T / (2.0 * math.pi**2)) * float(kve(2, x)) * math.exp(-x)


# =============================================================================
# Exact 2-Eq Background Calibration & 3-Eq Coupled Stiff Radau EMD Solver
# =============================================================================
def _clip(x: float, lo: float = -700.0, hi: float = 700.0) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def solve_background_calibration(T_i: float, T_reh: float, target_delta: float):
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

        sol = solve_ivp(rhs, (0.0, u_f), [math.log(r_i), 0.0], method="Radau", rtol=1e-7, atol=1e-9)
        rho_R_f = rho_R_i * math.exp(_clip(sol.y[1, -1] - 4.0 * u_f))
        T_f = T_from_rhoR(rho_R_f)
        delta = (entropy_from_T(T_f) * math.exp(3.0 * u_f)) / s_i
        if return_sol:
            return delta, u_f, T_f, sol
        return delta

    if target_delta <= 1.0001:
        u_f = math.log(T_i / min(T_reh * 0.1, T_i * 1e-3))
        return 0.0, u_f, 1.0, None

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
        lo, hi, xtol=1e-4, rtol=1e-4,
    )
    delta_ach, u_f, T_f, bg_sol = integrate_bg(log10_r_opt, return_sol=True)
    return 10.0**log10_r_opt, u_f, delta_ach, bg_sol


def solve_3eq_relic(
    m_s: float,
    T_reh: float,
    delta: float,
    lam_hs: float,
    r_i: float,
    u_f: float,
    T_i: float,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> tuple[float, float]:
    rho_R_i = rhoR_from_T(T_i)
    inv_3mpl2 = 1.0 / (3.0 * M_PL * M_PL)
    gamma_phi = gamma_phi_from_Treh(T_reh) if delta > 1.0001 else 0.0
    sv = sigmav_eff(m_s, lam_hs)
    n_ref = n_eq_single(m_s, T_i)
    if n_ref <= 0.0:
        n_ref = T_i**3 / (math.pi * math.pi)
    ln_n_ref = math.log(n_ref)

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
                    dy_S = -(sv / H) * n_eq * (math.exp(_clip(d, -40.0, 40.0)) - math.exp(_clip(-d, -40.0, 40.0)))
            else:
                dy_S = -(sv / H) * n_s
            return [0.0, dy_S]

        sol = solve_ivp(rhs_rd, (0.0, u_end), [0.0, 0.0], method="Radau", rtol=rtol, atol=atol)
        rho_R_f = rho_R_i * math.exp(_clip(sol.y[0, -1] - 4.0 * u_end))
        T_f = T_from_rhoR(rho_R_f)
        n_s_f = n_ref * math.exp(_clip(sol.y[1, -1] - 3.0 * u_end))
        return OMEGA_PREF * m_s * (n_s_f / entropy_from_T(T_f)), T_f

    ln_r_i = math.log(r_i)

    def rhs_3eq(u, y):
        y_phi, y_R, y_S = y
        rp_rel = math.exp(_clip(y_phi - 3.0 * u))
        rr_rel = math.exp(_clip(y_R - 4.0 * u))
        rho_R = rho_R_i * rr_rel
        T = T_from_rhoR(rho_R)
        H = max(math.sqrt((rp_rel + rr_rel) * rho_R_i * inv_3mpl2), 1e-300)
        g_over_H = gamma_phi / H
        dy_phi = -g_over_H
        dy_R = g_over_H * math.exp(_clip(y_phi - y_R + u))

        n_eq = n_eq_single(m_s, T)
        n_s = n_ref * math.exp(_clip(y_S - 3.0 * u))
        if n_eq > 1e-100 * max(n_s, 1e-300):
            y_eq = math.log(n_eq) + 3.0 * u - ln_n_ref
            d = y_S - y_eq
            if d > 25.0:
                dy_S = -(sv / H) * n_s
            else:
                dy_S = -(sv / H) * n_eq * (math.exp(_clip(d, -40.0, 40.0)) - math.exp(_clip(-d, -40.0, 40.0)))
        else:
            dy_S = -(sv / H) * n_s
        return [dy_phi, dy_R, dy_S]

    sol = solve_ivp(rhs_3eq, (0.0, u_end), [ln_r_i, 0.0, 0.0], method="Radau", rtol=rtol, atol=atol)
    rho_R_f = rho_R_i * math.exp(_clip(sol.y[1, -1] - 4.0 * u_end))
    T_f = T_from_rhoR(rho_R_f)
    n_s_f = n_ref * math.exp(_clip(sol.y[2, -1] - 3.0 * u_end))
    return OMEGA_PREF * m_s * (n_s_f / entropy_from_T(T_f)), T_f


def match_lambda_hs(
    m_s: float,
    T_reh: float,
    delta: float,
    target_omega: float = OMEGA_TARGET,
    lam_hint: float | None = None,
) -> dict:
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

    lg = math.log10(lam_guess)
    fg = obj(lg)
    if fg > 0.0:
        lo, f_lo = lg, fg
        hi = lg + 0.35
        f_hi = obj(hi)
        while f_hi > 0.0 and hi < 2.0:
            lo, f_lo = hi, f_hi
            hi += 0.5
            f_hi = obj(hi)
    else:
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
    a0 = max_partial_wave_a0(lam_opt, 0.0)
    lp_ok, lp_ratio = landau_pole_ratio(m_s, lam_opt, 0.0, target_ratio=10.0)
    return {
        "m_s_gev": m_s,
        "T_reh_gev": T_reh,
        "delta_target": delta,
        "delta_achieved": delta_ach,
        "lam_hs": lam_opt,
        "omega_h2": om_check,
        "sigma_si_tree_cm2": sig_tree,
        "a0": a0,
        "lp_ratio": lp_ratio,
        "lp_ok": bool(lp_ok),
        "unit_ok": bool(a0 <= 0.5),
        "bbn_ok": bool(T_reh >= T_BBN_MIN_GEV),
    }


def compute_emd_grid(delta: float, m_s_tev: np.ndarray, t_reh_grid: np.ndarray) -> dict:
    n_m, n_t = len(m_s_tev), len(t_reh_grid)
    lam_grid = np.zeros((n_m, n_t))
    sig_tree_grid = np.zeros((n_m, n_t))
    a0_grid = np.zeros((n_m, n_t))
    lp_ratio_grid = np.zeros((n_m, n_t))
    omega_grid = np.zeros((n_m, n_t))
    delta_ach_grid = np.zeros((n_m, n_t))

    for i, m_tev in enumerate(m_s_tev):
        lam_hint = None
        for j, t_reh in enumerate(t_reh_grid):
            res = match_lambda_hs(m_tev * 1000.0, float(t_reh), delta, lam_hint=lam_hint)
            lam_grid[i, j] = res["lam_hs"]
            sig_tree_grid[i, j] = res["sigma_si_tree_cm2"]
            a0_grid[i, j] = res["a0"]
            lp_ratio_grid[i, j] = res["lp_ratio"]
            omega_grid[i, j] = res["omega_h2"]
            delta_ach_grid[i, j] = res["delta_achieved"]
            lam_hint = res["lam_hs"]

    return {
        "m_s_tev": m_s_tev,
        "T_reh_gev": t_reh_grid,
        "lam_hs": lam_grid,
        "sigma_si_tree_cm2": sig_tree_grid,
        "a0": a0_grid,
        "lp_ratio": lp_ratio_grid,
        "omega_h2": omega_grid,
        "delta_achieved": delta_ach_grid,
    }


# =============================================================================
# Closure Curves & Survival Window Evaluation
# =============================================================================
def eval_closure_for_multiplier_vec(
    m_s_tev, t_reh_grid, sig_tree_grid, a0_grid, lp_ratio_grid, c_vec, xlzd_coeff
):
    log_T = np.log10(t_reh_grid)
    t_max_list, binding_list = [], []
    for i, m_tev in enumerate(m_s_tev):
        xlzd_lim = sigma_xlzd(m_tev, xlzd_coeff)
        c_val = c_vec[i]
        log_ratio_xlzd = np.log10((sig_tree_grid[i, :] * c_val) / xlzd_lim)
        log_lp_margin = np.log10(np.maximum(lp_ratio_grid[i, :], 1e-3) / 10.0)
        f_xlzd = PchipInterpolator(log_T, log_ratio_xlzd)
        f_lp = PchipInterpolator(log_T, -log_lp_margin)

        if log_ratio_xlzd[0] >= 0.0 or log_lp_margin[0] <= 0.0 or a0_grid[i, 0] > 0.5:
            t_max_list.append(None)
            if log_ratio_xlzd[0] >= 0.0:
                binding_list.append("XLZD_below_200GeV")
            elif log_lp_margin[0] <= 0.0:
                binding_list.append("LP_below_200GeV")
            else:
                binding_list.append("UNIT_below_200GeV")
        else:
            t_xlzd = (
                float(10.0 ** brentq(f_xlzd, log_T[0], log_T[-1], xtol=1e-5))
                if log_ratio_xlzd[-1] > 0.0
                else float(t_reh_grid[-1])
            )
            t_lp = (
                float(10.0 ** brentq(f_lp, log_T[0], log_T[-1], xtol=1e-5))
                if -log_lp_margin[-1] > 0.0
                else float(t_reh_grid[-1])
            )
            if t_xlzd <= t_lp:
                t_max_list.append(t_xlzd)
                binding_list.append("XLZD")
            else:
                t_max_list.append(t_lp)
                binding_list.append("LP")
    return t_max_list, binding_list


def check_window_at_T(
    m_s_tev, t_reh_grid, sig_tree_grid, a0_grid, lp_ratio_grid, c_vec, xlzd_coeff, t_target=1000.0
):
    log_T = np.log10(t_reh_grid)
    log_M = np.log10(m_s_tev)
    n_m = len(m_s_tev)
    sig_at_T = np.zeros(n_m)
    lp_at_T = np.zeros(n_m)
    a0_at_T = np.zeros(n_m)
    lt = math.log10(t_target)
    for i in range(n_m):
        f_sig = PchipInterpolator(log_T, np.log10(sig_tree_grid[i, :]))
        f_lp = PchipInterpolator(log_T, np.log10(np.maximum(lp_ratio_grid[i, :], 1e-3)))
        f_a0 = PchipInterpolator(log_T, a0_grid[i, :])
        sig_at_T[i] = 10.0 ** float(f_sig(lt))
        lp_at_T[i] = 10.0 ** float(f_lp(lt))
        a0_at_T[i] = float(f_a0(lt))

    xlzd_vec = np.array([sigma_xlzd(m, xlzd_coeff) for m in m_s_tev])
    log_ratio = np.log10((sig_at_T * c_vec) / xlzd_vec)
    log_lp = np.log10(lp_at_T / 10.0)

    if log_ratio[-1] >= 0.0:
        return {
            "survives": False,
            "m_s_min_tev": None,
            "m_s_max_tev": None,
            "ratio_at_35tev": float(10.0 ** log_ratio[-1]),
            "lp_ratio_at_35tev": float(lp_at_T[-1]),
            "a0_at_35tev": float(a0_at_T[-1]),
            "binding_at_min": None,
            "binding_at_max": None,
        }
    f_r = PchipInterpolator(log_M, log_ratio)
    if log_ratio[0] < 0.0:
        m_min, b_min = float(m_s_tev[0]), "grid_edge_10TeV"
    else:
        m_min, b_min = float(10.0 ** brentq(f_r, log_M[0], log_M[-1], xtol=1e-5)), "XLZD"

    if log_lp[-1] <= 0.0:
        f_l = PchipInterpolator(log_M, log_lp)
        m_max, b_max = float(10.0 ** brentq(f_l, log_M[0], log_M[-1], xtol=1e-5)), "LP"
    else:
        m_max, b_max = float(m_s_tev[-1]), "grid_edge_35TeV"

    return {
        "survives": bool(m_min < m_max),
        "m_s_min_tev": m_min,
        "m_s_max_tev": m_max,
        "ratio_at_35tev": float(10.0 ** log_ratio[-1]),
        "lp_ratio_at_35tev": float(lp_at_T[-1]),
        "a0_at_35tev": float(a0_at_T[-1]),
        "binding_at_min": b_min,
        "binding_at_max": b_max,
    }


# =============================================================================
# Poltergeist Induced GW Spectrum (Inomata et al. 1904.12879 & 1904.12878)
# =============================================================================
def compute_poltergeist_gw() -> dict:
    T_0_GEV = 2.3486e-13
    GSTAR_0 = 3.383
    GSTARS_0 = 3.938
    OMEGA_R0_H2 = 4.18e-5
    A_S = 2.1e-9
    GEV_TO_HZ = 1.5192674e24

    C_SUD = 8.3e-8
    GRADUAL_DAMPING_MID = 1.0e-7
    GRADUAL_DAMPING_RANGE = [1.0e-8, 1.0e-6]

    T_reh_list = [50.0, 200.0, 500.0, 1000.0]
    k_ratios = [10, 100, 225, 300, 450]

    detectors = {
        "LISA": {"f_center_hz": 1.0e-3, "f_band_hz": [1.0e-4, 1.0e-1], "omega_gw_h2_sens": 1.0e-13},
        "DECIGO": {"f_center_hz": 1.0e-1, "f_band_hz": [1.0e-2, 1.0e1], "omega_gw_h2_sens": 1.0e-16},
        "ET_CE": {"f_center_hz": 1.0e1, "f_band_hz": [1.0e0, 1.0e3], "omega_gw_h2_sens": 1.0e-10},
    }

    rows = []
    lisa_thresholds = {}
    for T_reh in T_reh_list:
        gs = g_star(T_reh)
        gss = g_star_s(T_reh)
        H_reh = math.sqrt(math.pi**2 * gs / 90.0) * T_reh**2 / M_PL
        a_ratio = ((GSTARS_0 / gss) ** (1.0 / 3.0)) * (T_0_GEV / T_reh)
        f_reh_hz = (a_ratio * H_reh) * GEV_TO_HZ / (2.0 * math.pi)
        c_g = (gs / GSTAR_0) * ((GSTARS_0 / gss) ** (4.0 / 3.0))
        redshift_fac = c_g * OMEGA_R0_H2

        # Exact sudden-transition threshold where Omega_GW,0 h^2 == LISA sensitivity (1e-13)
        lisa_kr = (detectors["LISA"]["omega_gw_h2_sens"] / (redshift_fac * C_SUD * A_S**2)) ** (1.0 / 7.0)
        lisa_thresholds[f"T_reh_{int(T_reh)}GeV"] = {
            "k_max_over_k_reh_for_LISA_1e-13": float(lisa_kr),
            "f_peak_hz_at_threshold": float(f_reh_hz * lisa_kr),
            "delta_m_lin_at_threshold": float((6.0 / 25.0) * (lisa_kr**2) * math.sqrt(A_S)),
        }

        for kr in k_ratios:
            f_peak_hz = f_reh_hz * kr
            om_c_sud = C_SUD * (kr**7) * (A_S**2)
            om_0_h2_sud = redshift_fac * om_c_sud
            om_0_h2_grad_mid = om_0_h2_sud * GRADUAL_DAMPING_MID
            om_0_h2_grad_lo = om_0_h2_sud * GRADUAL_DAMPING_RANGE[0]
            om_0_h2_grad_hi = om_0_h2_sud * GRADUAL_DAMPING_RANGE[1]
            delta_m_lin = (6.0 / 25.0) * (kr**2) * math.sqrt(A_S)

            det_comp = {}
            for dname, dinfo in detectors.items():
                in_band = dinfo["f_band_hz"][0] <= f_peak_hz <= dinfo["f_band_hz"][1]
                det_comp[dname] = {
                    "in_band": bool(in_band),
                    "ratio_sudden_to_sens": float(om_0_h2_sud / dinfo["omega_gw_h2_sens"]),
                    "ratio_gradual_mid_to_sens": float(om_0_h2_grad_mid / dinfo["omega_gw_h2_sens"]),
                }

            rows.append({
                "T_reh_gev": float(T_reh),
                "g_star": float(gs),
                "g_star_s": float(gss),
                "c_g": float(c_g),
                "k_max_over_k_reh": int(kr),
                "k_max_eta_R": int(2 * kr),
                "f_reh_hz": float(f_reh_hz),
                "f_peak_hz": float(f_peak_hz),
                "delta_m_linear_check": float(delta_m_lin),
                "omega_gw_eta_c_sudden": float(om_c_sud),
                "omega_gw_h2_sudden": float(om_0_h2_sud),
                "omega_gw_h2_gradual_mid": float(om_0_h2_grad_mid),
                "omega_gw_h2_gradual_band": [float(om_0_h2_grad_lo), float(om_0_h2_grad_hi)],
                "detectors": det_comp,
            })

    max_grad_mid = max(r["omega_gw_h2_gradual_mid"] for r in rows)
    return {
        "model_assumptions": {
            "A_s_cmb": A_S,
            "c_sudden_coeff": C_SUD,
            "scaling_sudden": "Omega_GW(eta_c) = c_sud * (k_max/k_reh)^7 * A_s^2",
            "gradual_damping_factor_mid": GRADUAL_DAMPING_MID,
            "gradual_damping_factor_band": GRADUAL_DAMPING_RANGE,
            "omega_r0_h2": OMEGA_R0_H2,
            "references": [
                "Inomata, Kohri, Nakama, Terada, PRD 100, 043532 (2019), arXiv:1904.12879 (sudden transition)",
                "Inomata, Kohri, Nakama, Terada, JCAP 10 (2019) 071, arXiv:1904.12878 (gradual transition)",
            ],
        },
        "detectors": detectors,
        "lisa_sudden_thresholds": lisa_thresholds,
        "max_gradual_mid_omega_gw_h2": float(max_grad_mid),
        "grid_results": rows,
    }


def _verify_zero_hardcoded_paths() -> None:
    forbidden = "/" + "working_dir" + "/"
    src = Path(__file__).read_text(encoding="utf-8")
    if forbidden in src:
        raise RuntimeError(f"Forbidden hardcoded path substring detected in {__file__}")


def main() -> None:
    parser = argparse.ArgumentParser(description="W50-A2 standalone EMD closure + Poltergeist GW freeze")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "w50_a2_summary.json",
        help="Output JSON path (default: w50_a2_summary.json beside this script)",
    )
    parser.add_argument(
        "--deltas",
        type=float,
        nargs="+",
        default=DEFAULT_DELTAS,
        help="Entropy dilution factors Delta to compute (default: 100 300 1000 10000)",
    )
    args = parser.parse_args()

    _verify_zero_hardcoded_paths()
    t0 = time.time()
    print("=== Wave 50 Track W50-A2 (Final Freeze): Standalone Zero-Hardcoded-Path Package ===\n")

    c_vec_map = {
        "w48_a3_central": np.array([c_scheme_w48_a3(m, "central") for m in M_S_TEV_GRID]),
        "w48_a3_low": np.array([c_scheme_w48_a3(m, "low") for m in M_S_TEV_GRID]),
        "w48_a3_high": np.array([c_scheme_w48_a3(m, "high") for m in M_S_TEV_GRID]),
        "w47_a4_central": np.full_like(M_S_TEV_GRID, CONST_SCHEMES["w47_a4_central"]),
        "w46_a2_central": np.full_like(M_S_TEV_GRID, CONST_SCHEMES["w46_a2_central"]),
    }

    results_by_delta = []
    for delta in args.deltas:
        grid = compute_emd_grid(delta, M_S_TEV_GRID, T_REH_GEV_GRID)
        max_om_err = float(np.max(np.abs(grid["omega_h2"] - OMEGA_TARGET) / OMEGA_TARGET) * 100.0)
        max_d_err = float(np.max(np.abs(grid["delta_achieved"] - delta) / delta) * 100.0)

        closure_by_bench = {}
        window_1000_by_bench = {}
        abs_max_35_pchip = {}
        exact_verif = {}

        for bname, xlzd_coeff in XLZD_BENCHMARKS.items():
            closure_by_bench[bname] = {}
            window_1000_by_bench[bname] = {}
            abs_max_35_pchip[bname] = {}
            for sname, c_vec in c_vec_map.items():
                t_max, bind = eval_closure_for_multiplier_vec(
                    grid["m_s_tev"],
                    grid["T_reh_gev"],
                    grid["sigma_si_tree_cm2"],
                    grid["a0"],
                    grid["lp_ratio"],
                    c_vec,
                    xlzd_coeff,
                )
                closure_by_bench[bname][sname] = {
                    "m_s_tev": grid["m_s_tev"].tolist(),
                    "T_reh_max_gev": t_max,
                    "binding_constraint": bind,
                }
                abs_max_35_pchip[bname][sname] = {
                    "m_s_tev": 35.0,
                    "T_reh_abs_max_gev": t_max[-1],
                    "binding_constraint": bind[-1],
                }
                window_1000_by_bench[bname][sname] = check_window_at_T(
                    grid["m_s_tev"],
                    grid["T_reh_gev"],
                    grid["sigma_si_tree_cm2"],
                    grid["a0"],
                    grid["lp_ratio"],
                    c_vec,
                    xlzd_coeff,
                    t_target=1000.0,
                )

        j_1000 = int(np.argmin(np.abs(grid["T_reh_gev"] - 1000.0)))
        c_35_central = c_scheme_w48_a3(35.0, "central")
        for bname, xlzd_coeff in XLZD_BENCHMARKS.items():
            t_test = abs_max_35_pchip[bname]["w48_a3_central"]["T_reh_abs_max_gev"]
            if t_test is not None and t_test < 1500.0:
                r = match_lambda_hs(35000.0, t_test, delta, lam_hint=float(grid["lam_hs"][-1, j_1000]))
                xlzd_35 = sigma_xlzd(35.0, xlzd_coeff)
                exact_verif[bname] = {
                    "m_s_tev": 35.0,
                    "T_reh_tested_gev": float(t_test),
                    "lam_hs": float(r["lam_hs"]),
                    "omega_h2": float(r["omega_h2"]),
                    "delta_achieved": float(r["delta_achieved"]),
                    "sigma_si_eff_cm2": float(r["sigma_si_tree_cm2"] * c_35_central),
                    "xlzd_limit_cm2": float(xlzd_35),
                    "ratio_to_xlzd": float((r["sigma_si_tree_cm2"] * c_35_central) / xlzd_35),
                    "a0": float(r["a0"]),
                    "lp_ratio": float(r["lp_ratio"]),
                    "lp_ok": bool(r["lp_ok"]),
                    "unit_ok": bool(r["unit_ok"]),
                }
            else:
                exact_verif[bname] = {
                    "m_s_tev": 35.0,
                    "T_reh_tested_gev": float(t_test) if t_test is not None else None,
                    "note": "Capped at grid edge 1500 GeV (or below 200 GeV)",
                }

        print(f"Delta = {delta:7.0f} | max|dOmega|={max_om_err:.3f}% | max|dDelta|={max_d_err:.3f}%")
        for bname in ["xlzd_3p0", "xlzd_4p8"]:
            t_lo = abs_max_35_pchip[bname]["w48_a3_low"]["T_reh_abs_max_gev"]
            t_ce = abs_max_35_pchip[bname]["w48_a3_central"]["T_reh_abs_max_gev"]
            t_hi = abs_max_35_pchip[bname]["w48_a3_high"]["T_reh_abs_max_gev"]
            b_ce = abs_max_35_pchip[bname]["w48_a3_central"]["binding_constraint"]
            w_ce = window_1000_by_bench[bname]["w48_a3_central"]
            print(f"  [{bname}] T_reh^abs-max = {t_ce:7.2f} GeV [{t_hi:.2f}, {t_lo:.2f}] ({b_ce})")
            print(f"            T_reh=1000 GeV: [{w_ce['m_s_min_tev']:.2f}, {w_ce['m_s_max_tev']:.2f}] TeV")

        results_by_delta.append({
            "delta": float(delta),
            "max_omega_err_pct": max_om_err,
            "max_delta_err_pct": max_d_err,
            "closure_curves": closure_by_bench,
            "abs_max_at_35tev_pchip": abs_max_35_pchip,
            "exact_radau_verification_at_35tev": exact_verif,
            "window_1000gev": window_1000_by_bench,
        })

    print("\n=== Poltergeist Induced GW Spectrum Audit ===")
    gw = compute_poltergeist_gw()
    print(f"{'T_reh[GeV]':>10s} {'k/k_reh':>7s} {'f_peak[Hz]':>11s} {'d_m(lin)':>8s} {'Oh2_sudden':>11s} {'Oh2_grad(mid)':>13s}")
    for r in gw["grid_results"]:
        print(
            f"{r['T_reh_gev']:10.0f} {r['k_max_over_k_reh']:7d} {r['f_peak_hz']:11.3e} "
            f"{r['delta_m_linear_check']:8.3f} {r['omega_gw_h2_sudden']:11.3e} {r['omega_gw_h2_gradual_mid']:13.3e}"
        )

    # Lock verification against expected W49-A2 / W50-A2 targets at Delta = 10000
    d10k = next((e for e in results_by_delta if abs(e["delta"] - 10000.0) < 1e-6), None)
    checks = {}
    if d10k is not None:
        t3 = d10k["abs_max_at_35tev_pchip"]["xlzd_3p0"]["w48_a3_central"]
        t4 = d10k["abs_max_at_35tev_pchip"]["xlzd_4p8"]["w48_a3_central"]
        w3 = d10k["window_1000gev"]["xlzd_3p0"]["w48_a3_central"]
        w4 = d10k["window_1000gev"]["xlzd_4p8"]["w48_a3_central"]
        checks = {
            "xlzd_3p0_t_max_match": abs(round(t3["T_reh_abs_max_gev"], 2) - EXPECTED_LOCK["xlzd_3p0_t_max_gev"]) <= 0.05,
            "xlzd_3p0_binding_match": t3["binding_constraint"] == EXPECTED_LOCK["xlzd_3p0_binding"],
            "xlzd_4p8_t_max_match": abs(round(t4["T_reh_abs_max_gev"], 2) - EXPECTED_LOCK["xlzd_4p8_t_max_gev"]) <= 0.05,
            "xlzd_4p8_binding_match": t4["binding_constraint"] == EXPECTED_LOCK["xlzd_4p8_binding"],
            "xlzd_3p0_w1000_match": (
                abs(round(w3["m_s_min_tev"], 2) - EXPECTED_LOCK["xlzd_3p0_w1000_min_tev"]) <= 0.05
                and abs(round(w3["m_s_max_tev"], 2) - EXPECTED_LOCK["xlzd_3p0_w1000_max_tev"]) <= 0.05
            ),
            "xlzd_4p8_w1000_match": (
                abs(round(w4["m_s_min_tev"], 2) - EXPECTED_LOCK["xlzd_4p8_w1000_min_tev"]) <= 0.05
                and abs(round(w4["m_s_max_tev"], 2) - EXPECTED_LOCK["xlzd_4p8_w1000_max_tev"]) <= 0.05
            ),
            "gradual_gw_le_2p3e-18": gw["max_gradual_mid_omega_gw_h2"] <= EXPECTED_LOCK["gradual_gw_max_le"],
            "zero_hardcoded_paths": True,
        }
        status = "PASS" if all(checks.values()) else "PARTIAL"
    else:
        status = "PARTIAL"

    summary = {
        "track": "W50-A2",
        "status": status,
        "standalone_zero_hardcoded_paths": True,
        "verification_checks": checks,
        "w48_a3_scheme_II_lock": {
            "m_s_tev": W48_A3_M_TEV.tolist(),
            "shift_pct": W48_A3_SHIFT_PCT.tolist(),
            "multiplier_central": W48_A3_MULT_CENTRAL.tolist(),
            "scale_band_pm": W48_A3_SCALE_ERR,
        },
        "xlzd_benchmarks_cm2_per_tev": XLZD_BENCHMARKS,
        "grid_definition": {
            "m_s_tev": M_S_TEV_GRID.tolist(),
            "T_reh_gev": T_REH_GEV_GRID.tolist(),
            "deltas": [float(d) for d in args.deltas],
        },
        "elapsed_s": time.time() - t0,
        "emd_results_by_delta": results_by_delta,
        "poltergeist_gw_audit": gw,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nStatus: {status} | Checks: {checks}")
    print(f"Saved {args.out} in {summary['elapsed_s']:.2f} s")


if __name__ == "__main__":
    main()
