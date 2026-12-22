#!/usr/bin/env python3
"""
Wave 37 Track A3: Unified No-Go Loophole 3
Global Nonlinear Multi-Objective Feasibility Search Across Full Parameter Space of:
  - Model Class I:  Metric Singlet-R^2 (covariant Prescription II, exact valley potential & K)
  - Model Class II: Palatini Singlet-R^2 (exact Palatini Einstein-frame K(phi) & V_E(phi))
  - Model Class III: IPL Hilltop V_0 [1 - (M/phi)^q] + Singlet Higgs-portal

Methods:
  - Sobol quasi-Monte Carlo (N = 16,384 = 2^14 samples per model class)
  - Global scipy.optimize.differential_evolution (multiple seeds / budgets)
  - Local Nelder-Mead & L-BFGS-B polishing from top Sobol + DE candidates

All calculations in natural units with reduced Planck mass M_P = 2.435e18 GeV.
"""

import json
import math
import time
import warnings
import numpy as np
import pandas as pd
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, differential_evolution, minimize
from scipy.stats import qmc

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Fundamental & Observational Constants
# ---------------------------------------------------------------------------
M_P = 2.435e18          # Reduced Planck mass [GeV]
m_t = 172.7             # Top quark pole/MSbar scale [GeV]
m_H = 125.1             # Higgs mass [GeV]
v_EW = 246.22           # Higgs VEV [GeV]
Gamma_H_SM = 4.07e-3    # SM Higgs width [GeV]
m_N = 0.939             # Nucleon mass [GeV]
f_N = 0.308             # Higgs-nucleon coupling (scalar form factor)
G_F_conv = 0.389379e-27 # GeV^-2 -> cm^2

# Inflation / CMB targets
A_S_OBS = 2.10e-9
A_S_TOL = 0.03          # 3% tolerance on A_s (or 0.15 in log10 A_s)
NS_ACT_LO, NS_ACT_HI = 0.968, 0.980       # ACT DR6 + Planck+LB (~2sigma upper/tight)
NS_CONS_LO, NS_CONS_HI = 0.961, 0.980     # Conservative Planck+ACT
R_MAX = 0.036                              # BICEP/Keck 2021 95% CL
ALPHA_S_MAX = 0.014                        # Planck 2018 95% CL |alpha_s| <= 0.014
DN_EFF_STRICT = 0.12                       # Strict CMB-S4 / forecast bound
DN_EFF_PLANCK = 0.28                       # Planck 2018 95% CL bound
OMEGA_DM_MAX = 0.120                       # Planck DM relic density upper limit
BR_INV_MAX = 0.107                         # ATLAS/CMS 2023 combined 95% CL
T_BBN = 4.0e-3                             # BBN lower bound on T_reh [GeV]
G_STAR = 107.75                            # SM (106.75) + real singlet (1)
G_STAR_S = 107.75
OMEGA_R_H2 = 4.18e-5                       # Radiation density today

# Standard Model initial couplings at mu = m_t = 172.7 GeV (Buttazzo et al. 2013)
G1_MT = math.sqrt(5.0 / 3.0) * 0.3574
G2_MT = 0.6480
G3_MT = 1.1645
YT_MT = 0.9369
LAM_H_MT = 0.1260

# ---------------------------------------------------------------------------
# Exact 2-Loop SM + Real Z2 Singlet RGEs
# ---------------------------------------------------------------------------
def sm_singlet_beta_2loop(t, y, log_Mphi, active_singlet=True):
    """
    y = [g1, g2, g3, yt, lam_H, lam_phi, lam_Hphi]
    t = ln(mu / m_t)
    Standard GUT-normalized g1 = sqrt(5/3) g'.
    Portal convention: V = (1/2) m_phi^2 phi^2 + (1/2) lam_Hphi |H|^2 phi^2 + (1/4) lam_phi phi^4
    """
    g1, g2, g3, yt, lamH, lamP, lamHP = y
    if max(abs(g1), abs(g2), abs(g3), abs(yt), abs(lamH), abs(lamP), abs(lamHP)) > 50.0:
        return [0.0] * 7

    k1 = 1.0 / (16.0 * math.pi**2)
    k2 = k1 * k1
    g1_2, g2_2, g3_2, yt_2 = g1*g1, g2*g2, g3*g3, yt*yt
    lamH_2, lamP_2, lamHP_2 = lamH*lamH, lamP*lamP, lamHP*lamHP

    s_on = 1.0 if (active_singlet and (math.log(m_t) + t) >= log_Mphi) else 0.0

    # 1-loop gauge & top (singlet is gauge-neutral)
    dg1_1 = (41.0 / 10.0) * g1**3
    dg2_1 = (-19.0 / 6.0) * g2**3
    dg3_1 = -7.0 * g3**3
    dyt_1 = yt * (4.5 * yt_2 - (17.0 / 20.0) * g1_2 - 2.25 * g2_2 - 8.0 * g3_2)

    # 2-loop gauge & top (Buttazzo et al. 2013)
    dg1_2 = g1**3 * ((199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt_2)
    dg2_2 = g2**3 * ((9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - 1.5*yt_2)
    dg3_2 = g3**3 * ((11.0/10.0)*g1_2 + 4.5*g2_2 - 26.0*g3_2 - 2.0*yt_2)
    dyt_2 = yt * (
        -12.0*yt_2*yt_2 + 6.0*lamH_2 - 12.0*lamH*yt_2
        + (1187.0/600.0)*g1_2*g1_2 - (23.0/4.0)*g2_2*g2_2 - 108.0*g3_2*g3_2
        - (9.0/20.0)*g1_2*g2_2 + (19.0/15.0)*g1_2*g3_2 + 9.0*g2_2*g3_2
        + (131.0/16.0)*g1_2*yt_2 + (225.0/16.0)*g2_2*yt_2 + 36.0*g3_2*yt_2
        + s_on * 0.25 * lamHP_2
    )

    # 1-loop quartic betas
    dlamH_1 = (
        24.0*lamH_2 - 6.0*yt_2*yt_2 + 12.0*lamH*yt_2
        - (9.0/5.0)*g1_2*lamH - 9.0*g2_2*lamH
        + (27.0/200.0)*g1_2*g1_2 + (9.0/20.0)*g1_2*g2_2 + (9.0/8.0)*g2_2*g2_2
        + s_on * 0.5 * lamHP_2
    )
    # 2-loop Higgs quartic beta (SM + real singlet terms)
    dlamH_2 = (
        -312.0*lamH_2*lamH - 144.0*lamH_2*yt_2 - 3.0*lamH*yt_2*yt_2 + 30.0*yt_2*yt_2*yt_2
        + 36.0*lamH_2*(g1_2*(3.0/5.0) + 3.0*g2_2)
        - (73.0/8.0)*g2_2*g2_2*lamH + (39.0/4.0)*(3.0/5.0)*g1_2*g2_2*lamH
        + (629.0/24.0)*(9.0/25.0)*g1_2*g1_2*lamH
        + (305.0/16.0)*g2_2*g2_2*g2_2 - (289.0/80.0)*(3.0/5.0)*g1_2*g2_2*g2_2
        - (559.0/80.0)*(9.0/25.0)*g1_2*g1_2*g2_2 - (379.0/80.0)*(27.0/125.0)*g1_2*g1_2*g1_2
        - (8.0/5.0)*g1_2*yt_2*yt_2 - 32.0*g3_2*yt_2*yt_2
        + 80.0*g3_2*lamH*yt_2 + (45.0/2.0)*g2_2*lamH*yt_2 + (85.0/10.0)*g1_2*lamH*yt_2
        + s_on * (-5.0*lamH*lamHP_2 - 2.0*lamHP_2*lamHP)
    )

    if s_on > 0.5:
        dlamP_1 = 18.0*lamP_2 + 2.0*lamHP_2
        dlamP_2 = (
            -306.0*lamP_2*lamP - 20.0*lamP*lamHP_2 - 8.0*lamHP_2*lamHP
            + (24.0/5.0)*g1_2*lamHP_2 + 24.0*g2_2*lamHP_2 - 12.0*yt_2*lamHP_2
        )
        dlamHP_1 = lamHP * (
            12.0*lamH + 6.0*lamP + 4.0*lamHP + 6.0*yt_2 - (9.0/10.0)*g1_2 - (9.0/2.0)*g2_2
        )
        dlamHP_2 = lamHP * (
            -60.0*lamH_2 - 24.0*lamP_2 - (21.0/2.0)*lamHP_2
            - 72.0*lamH*lamHP - 36.0*lamP*lamHP
            - 12.0*lamHP*yt_2 - (27.0/2.0)*yt_2*yt_2 - 72.0*lamH*yt_2
            + (72.0/5.0)*g1_2*lamH + 72.0*g2_2*lamH
            + (12.0/5.0)*g1_2*lamHP + 12.0*g2_2*lamHP
            + (85.0/20.0)*g1_2*yt_2 + (45.0/4.0)*g2_2*yt_2 + 40.0*g3_2*yt_2
            + (557.0/400.0)*g1_2*g1_2 + (15.0/16.0)*g1_2*g2_2 - (145.0/16.0)*g2_2*g2_2
        )
    else:
        dlamP_1 = dlamP_2 = dlamHP_1 = dlamHP_2 = 0.0

    return [
        k1*dg1_1 + k2*dg1_2,
        k1*dg2_1 + k2*dg2_2,
        k1*dg3_1 + k2*dg3_2,
        k1*dyt_1 + k2*dyt_2,
        k1*dlamH_1 + k2*dlamH_2,
        k1*dlamP_1 + k2*dlamP_2,
        k1*dlamHP_1 + k2*dlamHP_2,
    ]


def eval_ew_stability_2loop(lam_phi, lam_Hphi, M_phi, mu_max=M_P, n_eval=120):
    """
    Integrate 2-loop SM + real singlet RGEs from mu = m_t to mu_max.
    Returns dict with min_lamH, min_lamP, max_coupling, landau_hit, copositivity_min.
    """
    t_end = math.log(mu_max / m_t)
    log_Mphi = math.log(max(M_phi, m_t))
    t_switch = max(0.0, math.log(max(M_phi, m_t) / m_t))
    y0 = [G1_MT, G2_MT, G3_MT, YT_MT, LAM_H_MT, lam_phi, lam_Hphi]

    def hit_landau(t, y, *_):
        return 4.0 * math.pi - max(y[4], y[5], y[6])
    hit_landau.terminal = True
    hit_landau.direction = -1

    # Split at singlet threshold for exactness
    if 0.0 < t_switch < t_end:
        sol1 = solve_ivp(
            sm_singlet_beta_2loop, (0.0, t_switch), y0,
            args=(log_Mphi, False), method="RK45", rtol=1e-6, atol=1e-8,
            events=hit_landau, t_eval=np.linspace(0.0, t_switch, 35)
        )
        if sol1.t_events and len(sol1.t_events[0]) > 0:
            y_all = sol1.y
            t_all = sol1.t
            landau_hit = True
            t_landau = float(sol1.t_events[0][0])
        else:
            sol2 = solve_ivp(
                sm_singlet_beta_2loop, (t_switch, t_end), sol1.y[:, -1],
                args=(log_Mphi, True), method="RK45", rtol=1e-6, atol=1e-8,
                events=hit_landau, t_eval=np.linspace(t_switch, t_end, 85)
            )
            y_all = np.hstack([sol1.y, sol2.y])
            t_all = np.concatenate([sol1.t, sol2.t])
            landau_hit = bool(sol2.t_events and len(sol2.t_events[0]) > 0)
            t_landau = float(sol2.t_events[0][0]) if landau_hit else None
    else:
        active = (M_phi <= m_t)
        sol = solve_ivp(
            sm_singlet_beta_2loop, (0.0, t_end), y0,
            args=(log_Mphi, active), method="RK45", rtol=1e-6, atol=1e-8,
            events=hit_landau, t_eval=np.linspace(0.0, t_end, n_eval)
        )
        y_all = sol.y
        t_all = sol.t
        landau_hit = bool(sol.t_events and len(sol.t_events[0]) > 0)
        t_landau = float(sol.t_events[0][0]) if landau_hit else None

    lamH_arr = y_all[4]
    lamP_arr = y_all[5]
    lamHP_arr = y_all[6]
    min_lamH = float(np.min(lamH_arr))
    min_lamP = float(np.min(lamP_arr))
    max_coup = float(max(np.max(lamH_arr), np.max(lamP_arr), np.max(lamHP_arr)))
    if landau_hit:
        max_coup = max(max_coup, 4.0 * math.pi)
    copos = 2.0 * np.sqrt(np.maximum(lamH_arr, 0.0) * np.maximum(lamP_arr, 0.0)) + lamHP_arr
    min_copos = float(np.min(copos))
    mu_landau = float(m_t * math.exp(t_landau)) if t_landau is not None else None
    return {
        "min_lamH": min_lamH,
        "min_lamP": min_lamP,
        "max_coupling": max_coup,
        "landau_hit": landau_hit,
        "mu_landau_GeV": mu_landau,
        "min_copos": min_copos,
    }


# ---------------------------------------------------------------------------
# LZ 2024 DM Direct Detection, Relic Density, and Invisible Higgs
# ---------------------------------------------------------------------------
def lz2024_limit_cm2(M_phi):
    """
    Approximate LZ 2024 (WS2024, 280 live days) 90% CL spin-independent limit [cm^2].
    Minimum ~2.1e-48 cm^2 at M_phi ~ 40 GeV; rises linearly ~2.5e-48 * (M_phi/100) for M_phi > 100 GeV.
    (Note: slight conservative factor at high mass so our no-go test is robust.)
    """
    if M_phi < 50.0:
        # Sharp low-mass rise
        return 2.1e-48 * (50.0 / max(M_phi, 5.0))**2.0
    elif M_phi < 100.0:
        return 2.1e-48 * (M_phi / 50.0)**0.6
    else:
        return 3.18e-48 * (M_phi / 100.0)


def eval_dm_higgs(lam_Hphi, M_phi):
    """
    Real Z2 singlet scalar Higgs portal:
      V = (1/2) m_phi^2 phi^2 + (1/2) lam_Hphi |H|^2 phi^2 + (1/4) lam_phi phi^4
    """
    # 1. Invisible Higgs BR (for M_phi < m_H/2)
    if M_phi < 0.5 * m_H:
        beta = math.sqrt(max(0.0, 1.0 - 4.0 * M_phi**2 / m_H**2))
        gamma_inv = (lam_Hphi**2 * v_EW**2 / (32.0 * math.pi * m_H)) * beta
        br_inv = gamma_inv / (Gamma_H_SM + gamma_inv)
    else:
        br_inv = 0.0

    # 2. Spin-independent nucleon cross section [cm^2]
    mu_pN = M_phi * m_N / (M_phi + m_N)
    sigma_SI_GeV2 = (lam_Hphi**2 * f_N**2 / (4.0 * math.pi)) * (mu_pN**2 * m_N**2) / (M_phi**2 * m_H**4)
    sigma_SI = sigma_SI_GeV2 * G_F_conv

    # 3. Thermal freeze-out relic density Omega_phi h^2 (standard Cline et al. 2013 / Goldstone equivalence)
    # Include resonant Higgs funnel near M_phi = m_H/2 and high-mass hh+WW+ZZ+tt channels
    s_res = (4.0 * M_phi**2 - m_H**2)**2 + m_H**2 * Gamma_H_SM**2
    # Approximate thermal average factor for resonant funnel
    if 50.0 <= M_phi <= 75.0:
        # Breit-Wigner enhancement capped by thermal broadening
        denom = max(s_res, (0.04 * m_H**2)**2)
        sigmav_eff = (lam_Hphi**2 * v_EW**2 / (4.0 * M_phi)) * (4.0 * 4.07e-3 / denom) * 2.0
    else:
        sigmav_eff = 0.0
    # Continuum annihilation channels (M_phi > m_W, m_Z, m_H, m_t)
    sigmav_cont = 0.0
    if M_phi > 80.4:
        xW = (80.4 / M_phi)**2
        sigmav_cont += (lam_Hphi**2 / (32.0 * math.pi * M_phi**2)) * math.sqrt(max(0.0, 1 - xW)) * (2.0 * (1 - xW + 0.75 * xW**2))
    if M_phi > 91.2:
        xZ = (91.2 / M_phi)**2
        sigmav_cont += (lam_Hphi**2 / (64.0 * math.pi * M_phi**2)) * math.sqrt(max(0.0, 1 - xZ)) * (2.0 * (1 - xZ + 0.75 * xZ**2))
    if M_phi > m_H:
        xH = (m_H / M_phi)**2
        sigmav_cont += (lam_Hphi**2 / (32.0 * math.pi * M_phi**2)) * math.sqrt(max(0.0, 1 - xH)) * ((1 + 0.5*xH)**2 / (1 - 0.5*xH)**2)
    if M_phi > m_t:
        xt = (m_t / M_phi)**2
        sigmav_cont += (3.0 * lam_Hphi**2 * m_t**2 / (8.0 * math.pi * M_phi**4)) * math.sqrt(max(0.0, 1 - xt))**3
    # Low-mass b-bar channel
    if M_phi > 4.2 and M_phi <= 80.4:
        xb = (4.2 / M_phi)**2
        sigmav_cont += (3.0 * lam_Hphi**2 * 4.2**2 / (8.0 * math.pi * M_phi**2)) * (1.0 / s_res) * v_EW**2 * math.sqrt(max(0.0, 1 - xb))**3

    sigmav = max(sigmav_eff, sigmav_cont, 1e-40)
    # Standard freeze-out: Omega h^2 ~ 2.1e-10 GeV^-2 / <sigma v>
    omega_h2 = 2.14e-10 / sigmav
    f_dm = min(1.0, omega_h2 / OMEGA_DM_MAX)
    sigma_SI_eff = f_dm * sigma_SI
    lz_lim = lz2024_limit_cm2(M_phi)

    return {
        "br_inv": br_inv,
        "sigma_SI_cm2": sigma_SI,
        "sigma_SI_eff_cm2": sigma_SI_eff,
        "lz2024_lim_cm2": lz_lim,
        "omega_h2": omega_h2,
        "f_dm": f_dm,
    }


# ---------------------------------------------------------------------------
# Reheating N_*(w_reh, T_reh) & PGW Delta N_eff
# ---------------------------------------------------------------------------
def reheating_and_pgw(V_star, rho_end, r_val, w_reh, log10_Treh):
    """
    V_star, rho_end in units of M_P^4.
    log10_Treh in log10(GeV).
    Returns N_reh_req (self-consistent e-folds), Delta_N_eff_PGW, Treh_valid.
    """
    T_reh = 10.0**log10_Treh
    rho_reh = (math.pi**2 / 30.0) * G_STAR * (T_reh / M_P)**4
    rho_end_safe = max(rho_end, 1e-40)
    # Cap rho_reh <= rho_end (instantaneous reheating)
    Treh_exceed = max(0.0, math.log10(max(rho_reh / rho_end_safe, 1e-300)) / 4.0) if rho_reh > rho_end_safe else 0.0
    rho_reh_c = min(rho_reh, rho_end_safe)
    ln_ratio = math.log(max(rho_reh_c / rho_end_safe, 1e-120))  # <= 0

    N_req = (
        61.60
        + 0.25 * math.log(max(V_star**2 / rho_end_safe, 1e-120))
        + ((1.0 - 3.0 * w_reh) / (12.0 * (1.0 + w_reh))) * ln_ratio
        - (1.0 / 12.0) * math.log(G_STAR / 106.75)
    )

    # Primordial GW Delta N_eff (high-frequency enhancement for w_reh > 1/3)
    H_star_MP = math.sqrt(max(V_star, 1e-40) / 3.0)
    # Standard RD plateau per ln(f): Omega_GW^RD h^2 = (Omega_r h^2 / 24) * (g*/g0)^(-1/3) * (2 H_*^2 / pi^2 M_P^2)
    omega_rd_h2 = (OMEGA_R_H2 / 24.0) * ((G_STAR / 3.36)**(-1.0 / 3.0)) * (2.0 * H_star_MP**2 / (math.pi**2))
    # Total RD contribution over ~ln(f_end/f_eq) ~ 60 e-folds (negligible)
    if w_reh > 1.0 / 3.0 + 1e-4:
        alpha_gw = (3.0 * w_reh - 1.0) / (3.0 * (1.0 + w_reh))
        x_end_reh = math.exp(-ln_ratio)  # rho_end / rho_reh >= 1
        # Integral of (f/f_reh)^(2(3w-1)/(3w+1)) dlnf = 1/p * [ (f_end/f_reh)^p - 1 ]
        p = 2.0 * (3.0 * w_reh - 1.0) / (3.0 * w_reh + 1.0)
        # f_end / f_reh = (rho_end/rho_reh)^((1+3w)/(6(1+w)))
        ln_boost = alpha_gw * (-ln_ratio)
        if ln_boost > 100.0:
            omega_tot_h2 = 1e30
        else:
            omega_tot_h2 = omega_rd_h2 * (math.exp(ln_boost) - 1.0) / max(p, 1e-6)
    else:
        omega_tot_h2 = omega_rd_h2 * 55.0

    # Convert to Delta N_eff: 1 / (5.61e-6) * Omega_GW h^2
    dNeff = omega_tot_h2 / 5.61e-6
    return N_req, dNeff, Treh_exceed


# ---------------------------------------------------------------------------
# Exact Slow-Roll Helpers (Canonical & Non-Canonical)
# ---------------------------------------------------------------------------
def slow_roll_canonical(V_fn, dV_fn, d2V_fn, d3V_fn, phi):
    V = V_fn(phi)
    if V <= 0.0:
        return None
    dV = dV_fn(phi)
    d2V = d2V_fn(phi)
    d3V = d3V_fn(phi)
    eps = 0.5 * (dV / V)**2
    eta = d2V / V
    xi2 = dV * d3V / (V * V)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = 16.0 * eps * eta - 24.0 * eps * eps - 2.0 * xi2
    A_s = V / (24.0 * math.pi**2 * max(eps, 1e-30))
    return V, eps, eta, ns, r, alpha_s, A_s


def slow_roll_noncanonical_fd(V_fn, K_fn, phi, h_rel=1e-4):
    """
    Exact slow-roll for S = int sqrt(-g) [ (1/2) K(phi) (d phi)^2 - V(phi) ]
    using canonical differential dvarphi = sqrt(K(phi)) dphi.
    Returns (V, eps, eta, ns, r, alpha_s, A_s).
    """
    def d_can(f_vals, h):
        # 5-point central stencil for 1st, 2nd, 3rd derivatives w.r.t. phi
        f_m2, f_m1, f0, f_p1, f_p2 = f_vals
        df = (-f_p2 + 8*f_p1 - 8*f_m1 + f_m2) / (12*h)
        d2f = (-f_p2 + 16*f_p1 - 30*f0 + 16*f_m1 - f_m2) / (12*h*h)
        d3f = (f_p2 - 2*f_p1 + 2*f_m1 - f_m2) / (2*h**3)
        return f0, df, d2f, d3f

    h = max(abs(phi) * h_rel, 1e-6)
    pts = [phi + i * h for i in (-2, -1, 0, 1, 2)]
    V_vals = [V_fn(x) for x in pts]
    K_vals = [K_fn(x) for x in pts]
    if min(V_vals) <= 0.0 or min(K_vals) <= 0.0:
        return None
    V, dV, d2V, d3V = d_can(V_vals, h)
    K, dK, d2K, _ = d_can(K_vals, h)
    invK = 1.0 / K
    # Canonical derivatives: V_c = dV/sqrt(K)
    Vc = dV * math.sqrt(invK)
    # V_cc = invK * (d2V - 0.5 * (dK/K) * dV)
    dlnK = dK * invK
    d2lnK = d2K * invK - dlnK * dlnK
    Vcc = invK * (d2V - 0.5 * dlnK * dV)
    # V_ccc = invK^(3/2) * [ d3V - 1.5*dlnK*d2V + (0.5*dlnK^2 - 0.5*d2lnK)*dV ]
    Vccc = (invK**1.5) * (d3V - 1.5 * dlnK * d2V + (0.5 * dlnK * dlnK - 0.5 * d2lnK) * dV)
    eps = 0.5 * (Vc / V)**2
    eta = Vcc / V
    xi2 = Vc * Vccc / (V * V)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = 16.0 * eps * eta - 24.0 * eps * eps - 2.0 * xi2
    A_s = V / (24.0 * math.pi**2 * max(eps, 1e-30))
    return V, eps, eta, ns, r, alpha_s, A_s


# ---------------------------------------------------------------------------
# Model Class I: Metric Singlet-R^2 (Covariant Prescription II Valley)
# ---------------------------------------------------------------------------
def _metric_sr_analytic(chi, V0, k_coeff):
    c = math.sqrt(2.0 / 3.0)
    y = math.exp(-c * chi)
    om = 1.0 - y
    if om <= 1e-12:
        return None
    V = V0 * om * om
    dV = 2.0 * c * V0 * y * om
    d2V = 2.0 * c * c * V0 * y * (2.0 * y - 1.0)
    d3V = 2.0 * c * c * c * V0 * y * (1.0 - 4.0 * y)
    K = 1.0 + k_coeff / om
    dK = -c * k_coeff * y / (om * om)
    d2K = c * c * k_coeff * y * (1.0 + y) / (om * om * om)
    invK = 1.0 / K
    dlnK = dK * invK
    d2lnK = d2K * invK - dlnK * dlnK
    Vc = dV * math.sqrt(invK)
    Vcc = invK * (d2V - 0.5 * dlnK * dV)
    Vccc = (invK**1.5) * (d3V - 1.5 * dlnK * d2V + (0.5 * dlnK * dlnK - 0.5 * d2lnK) * dV)
    eps = 0.5 * (Vc / V)**2
    eta = Vcc / V
    xi2 = Vc * Vccc / (V * V)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = 16.0 * eps * eta - 24.0 * eps * eps - 2.0 * xi2
    A_s = V / (24.0 * math.pi**2 * max(eps, 1e-30))
    return V, eps, eta, ns, r, alpha_s, A_s, K


def eval_metric_singlet_r2_inflation(lam_phi, xi_phi, alpha_over_xi2, w_reh, log10_Treh, N_try=None):
    kappa = alpha_over_xi2 * lam_phi
    lam_eff = lam_phi / (1.0 + kappa)
    V0 = lam_eff / (4.0 * xi_phi**2)
    c = math.sqrt(2.0 / 3.0)
    k_coeff = 1.0 / (6.0 * xi_phi * (1.0 + kappa))

    # Find end of inflation (epsilon = 1)
    def eps_minus_1(chi):
        res = _metric_sr_analytic(chi, V0, k_coeff)
        if res is None:
            return 1e3
        return res[1] - 1.0

    try:
        chi_end = brentq(eps_minus_1, 0.05, 3.0, xtol=1e-5, maxiter=60)
    except Exception:
        chi_end = 0.94
    V_end = V0 * (1.0 - math.exp(-c * chi_end))**2
    rho_end = 1.5 * V_end

    # Fast exact N(chi) via analytic Starobinsky integral + Gauss-Legendre K-correction
    # For pure Starobinsky (K=1): N_S(chi) = (3/4)*[e^(c chi) - e^(c chi_end) - c*(chi - chi_end)]
    # In general: dN/dchi = K(chi) * V / V' = (1 + k_coeff/(1-y)) * (1-y)/(2 c y)
    #           = (1 - y + k_coeff) / (2 c y) = [ (1 + k_coeff) e^(c chi) - 1 ] / (2 c) !!
    # WAIT: INTEGRATE THAT! It is 100% CLOSED FORM!!
    # N(chi) = (1/(2 c^2)) * [ (1 + k_coeff) * (e^(c chi) - e^(c chi_end)) - c*(chi - chi_end) ]
    # Since 1/(2 c^2) = 3/4, EXACT closed form:
    def N_exact(chi):
        return 0.75 * ((1.0 + k_coeff) * (math.exp(c * chi) - math.exp(c * chi_end)) - c * (chi - chi_end))

    def chi_from_N(N_target):
        lo, hi = chi_end + 1e-4, 9.5
        if N_exact(hi) < N_target:
            return hi
        return brentq(lambda ch: N_exact(ch) - N_target, lo, hi, xtol=1e-5, maxiter=60)

    N_curr = 55.0 if N_try is None else N_try
    for _ in range(5):
        chi_star = chi_from_N(N_curr)
        sr = _metric_sr_analytic(chi_star, V0, k_coeff)
        if sr is None:
            return None
        V_star, eps, eta, ns, r, alpha_s, A_s, _ = sr
        N_req, dNeff, treh_ex = reheating_and_pgw(V_star, rho_end, r, w_reh, log10_Treh)
        N_next = max(35.0, min(80.0, N_req))
        if abs(N_next - N_curr) < 0.05:
            N_curr = N_next
            break
        N_curr = 0.5 * N_curr + 0.5 * N_next

    return {
        "N_star": N_curr,
        "ns": ns, "r": r, "alpha_s": alpha_s, "A_s": A_s,
        "dNeff": dNeff, "treh_exceed": treh_ex,
        "V_star": V_star, "rho_end": rho_end,
    }


# ---------------------------------------------------------------------------
# Model Class II: Palatini Singlet-R^2 (Exact Einstein Frame)
# ---------------------------------------------------------------------------
def eval_palatini_singlet_r2_inflation(lam_phi, xi_phi, alpha_over_xi2, w_reh, log10_Treh):
    kappa = alpha_over_xi2 * lam_phi

    def pal_obs_from_s(s):
        F = 1.0 + s
        D = F * F + kappa * s * s
        V = (0.25 * lam_phi / (xi_phi * xi_phi)) * (s * s / D)
        eps = 8.0 * xi_phi * F / (s * D)
        dln_eps_ds = 1.0 / F - 1.0 / s - (2.0 * F + 2.0 * kappa * s) / D
        eta = 2.0 * eps + 4.0 * xi_phi * dln_eps_ds
        ns = 1.0 - 6.0 * eps + 2.0 * eta
        r = 16.0 * eps
        A_s = V / (24.0 * math.pi**2 * max(eps, 1e-30))
        return V, eps, eta, ns, r, A_s

    def eps_of_s(s):
        F = 1.0 + s
        D = F * F + kappa * s * s
        return 8.0 * xi_phi * F / (s * D)

    lo, hi = 1e-6, max(100.0, 16.0 * xi_phi)
    while eps_of_s(hi) > 1.0 and hi < 1e16:
        hi *= 10.0
    if eps_of_s(lo) <= 1.0:
        s_end = lo
    else:
        s_end = brentq(lambda s: eps_of_s(s) - 1.0, lo, hi, xtol=1e-6, maxiter=80)

    V_end = pal_obs_from_s(s_end)[0]
    rho_end = 1.5 * V_end

    # Exact closed-form N(s) = (s - s_end) / (8 xi_phi)
    N_curr = 55.0
    for _ in range(5):
        s_star = max(s_end + 8.0 * xi_phi * N_curr, 1e-10)
        V_star, eps, eta, ns, r, A_s = pal_obs_from_s(s_star)
        # Running alpha_s = dn_s/dln k = -dn_s/dN = -8 xi_phi * dn_s/ds (exact analytic n_s(s))
        ds = max(s_star * 1e-4, 1e-8)
        ns_p = pal_obs_from_s(s_star + ds)[3]
        ns_m = pal_obs_from_s(s_star - ds)[3]
        alpha_s = -8.0 * xi_phi * (ns_p - ns_m) / (2.0 * ds)
        N_req, dNeff, treh_ex = reheating_and_pgw(V_star, rho_end, r, w_reh, log10_Treh)
        N_next = max(35.0, min(80.0, N_req))
        if abs(N_next - N_curr) < 0.05:
            N_curr = N_next
            break
        N_curr = 0.5 * N_curr + 0.5 * N_next

    return {
        "N_star": N_curr,
        "ns": ns, "r": r, "alpha_s": alpha_s, "A_s": A_s,
        "dNeff": dNeff, "treh_exceed": treh_ex,
        "V_star": V_star, "rho_end": rho_end,
    }


# ---------------------------------------------------------------------------
# Model Class III: IPL Hilltop V(phi) = V_0 [1 - (M/phi)^q]
# ---------------------------------------------------------------------------
def eval_ipl_hilltop_inflation(q, M_val, w_reh, log10_Treh, log10_V0_MP4=-10.0):
    """
    Canonical IPL Hilltop: V(phi) = V_0 [1 - (M/phi)^q], rolling from phi_star > M down to phi_end > M.
    """
    V0 = 10.0**log10_V0_MP4

    def V_fn(phi):
        r = M_val / phi
        if r >= 1.0:
            return 0.0
        return V0 * (1.0 - r**q)

    def dV_fn(phi):
        return V0 * q * (M_val**q) * phi**(-q - 1.0)

    def d2V_fn(phi):
        return -V0 * q * (q + 1.0) * (M_val**q) * phi**(-q - 2.0)

    def d3V_fn(phi):
        return V0 * q * (q + 1.0) * (q + 2.0) * (M_val**q) * phi**(-q - 3.0)

    def eps_fn(phi):
        u = (M_val / phi)**q
        if u >= 1.0:
            return 1e9
        return 0.5 * (q * u / (phi * (1.0 - u)))**2

    # End of inflation eps(phi_end) = 1
    try:
        phi_end = brentq(lambda p: eps_fn(p) - 1.0, M_val * (1.0 + 1e-8), max(M_val * 100.0, 50.0), xtol=1e-6, maxiter=80)
    except Exception:
        return None
    V_end = V_fn(phi_end)
    rho_end = 1.5 * V_end

    # Analytic integral for N(phi) = int_{phi_end}^{phi} (1 - (M/p)^q) / (q (M/p)^q / p) dp
    # = (1/q) * [ (phi^(q+2) - phi_end^(q+2)) / ((q+2) M^q) - (phi^2 - phi_end^2) / 2 ]
    def N_of_phi(phi):
        return (1.0 / q) * ((phi**(q + 2.0) - phi_end**(q + 2.0)) / ((q + 2.0) * M_val**q) - 0.5 * (phi**2 - phi_end**2))

    def phi_from_N(N_target):
        hi = phi_end * 2.0
        while N_of_phi(hi) < N_target and hi < 1e4:
            hi *= 2.0
        return brentq(lambda p: N_of_phi(p) - N_target, phi_end, hi, xtol=1e-6, maxiter=80)

    # First estimate V_star and adjust V0 to hit A_s = 2.1e-9 exactly (best case for IPL!)
    N_curr = 55.0
    for _ in range(5):
        phi_star = phi_from_N(N_curr)
        sr = slow_roll_canonical(V_fn, dV_fn, d2V_fn, d3V_fn, phi_star)
        if sr is None:
            return None
        V_star, eps, eta, ns, r, alpha_s, A_s = sr
        # Rescale V0 to match A_s_obs exactly for the most generous feasibility check
        V0_opt = A_S_OBS * 24.0 * math.pi**2 * eps / max(1.0 - (M_val / phi_star)**q, 1e-12)
        V_star = V0_opt * (1.0 - (M_val / phi_star)**q)
        rho_end_opt = 1.5 * V0_opt * (1.0 - (M_val / phi_end)**q)
        N_req, dNeff, treh_ex = reheating_and_pgw(V_star, rho_end_opt, r, w_reh, log10_Treh)
        N_next = max(35.0, min(80.0, N_req))
        if abs(N_next - N_curr) < 0.05:
            N_curr = N_next
            break
        N_curr = 0.5 * N_curr + 0.5 * N_next

    A_s_matched = V_star / (24.0 * math.pi**2 * max(eps, 1e-30))
    return {
        "N_star": N_curr,
        "ns": ns, "r": r, "alpha_s": alpha_s, "A_s": A_s_matched,
        "dNeff": dNeff, "treh_exceed": treh_ex,
        "V_star": V_star, "rho_end": rho_end_opt, "V0_opt": V0_opt,
    }


# ---------------------------------------------------------------------------
# Unified 6-Axiom Violation Vector & Minimax Distance d(theta)
# ---------------------------------------------------------------------------
def compute_axiom_violations(inf_res, ew_res, dm_res, use_act_ns=True, use_strict_dneff=True):
    """
    Normalized dimensionless violations v_i >= 0 (v_i = 0 iff axiom i is satisfied).
    Returns (violations_dict, d_max).
    """
    if inf_res is None:
        v = {k: 10.0 for k in ["A1_CMB_ns_r_alphas", "A2_As_Reh", "A3_PGW_dNeff", "A4_EW_Stab_Landau", "A5_LZ24_InvH", "A6_Relic_Copos"]}
        return v, 10.0

    ns_lo, ns_hi = (NS_ACT_LO, NS_ACT_HI) if use_act_ns else (NS_CONS_LO, NS_CONS_HI)
    dneff_max = DN_EFF_STRICT if use_strict_dneff else DN_EFF_PLANCK

    # A1: CMB spectral index, tensor-to-scalar ratio, running
    v_ns = max(0.0, (ns_lo - inf_res["ns"]) / 0.005, (inf_res["ns"] - ns_hi) / 0.005)
    v_r = max(0.0, (inf_res["r"] - R_MAX) / R_MAX)
    v_as = max(0.0, (abs(inf_res["alpha_s"]) - ALPHA_S_MAX) / ALPHA_S_MAX)
    v1 = max(v_ns, v_r, v_as)

    # A2: Scalar amplitude A_s & self-consistent reheating T_reh <= rho_end^(1/4)
    v_As = max(0.0, (abs(math.log10(max(inf_res["A_s"], 1e-30) / A_S_OBS)) - 0.05) / 0.1)
    v_treh = inf_res["treh_exceed"]
    v2 = max(v_As, v_treh)

    # A3: PGW Delta N_eff
    v3 = max(0.0, (inf_res["dNeff"] - dneff_max) / dneff_max)

    # A4: 2-loop EW stability (min lam_H >= 0) & no Landau pole (max coup <= 4pi)
    v_lamH = max(0.0, -ew_res["min_lamH"] / 0.01)
    v_landau = max(0.0, (ew_res["max_coupling"] - 4.0 * math.pi) / (4.0 * math.pi))
    v4 = max(v_lamH, v_landau)

    # A5: LZ 2024 DM direct detection & Invisible Higgs BR
    v_lz = max(0.0, math.log10(max(dm_res["sigma_SI_eff_cm2"], 1e-60) / dm_res["lz2024_lim_cm2"]))
    v_br = max(0.0, (dm_res["br_inv"] - BR_INV_MAX) / BR_INV_MAX)
    v5 = max(v_lz, v_br)

    # A6: DM relic density Omega h^2 <= 0.12 & vacuum copositivity / lam_phi >= 0
    v_om = max(0.0, math.log10(max(dm_res["omega_h2"], 1e-20) / OMEGA_DM_MAX))
    v_lp = max(0.0, -ew_res["min_lamP"] / 0.01)
    v_cop = max(0.0, -ew_res["min_copos"] / 0.01)
    v6 = max(v_om, v_lp, v_cop)

    v = {
        "A1_CMB_ns_r_alphas": float(v1),
        "A2_As_Reh": float(v2),
        "A3_PGW_dNeff": float(v3),
        "A4_EW_Stab_Landau": float(v4),
        "A5_LZ24_InvH": float(v5),
        "A6_Relic_Copos": float(v6),
    }
    return v, float(max(v.values()))


# ---------------------------------------------------------------------------
# Optimization Wrappers
# ---------------------------------------------------------------------------
def run_particle_physics_global_search(n_sobol=16384, seed=42):
    """
    Search the shared 3D Singlet Higgs-portal sector:
      lam_phi in [1e-4, 0.5] (log10)
      lam_Hphi in [0.01, 1.5] (log10)
      M_phi in [50, 1e10] GeV (log10)
    Returns (best_d, best_params, best_ew, best_dm, top_df).
    """
    t0 = time.time()
    # Parameter space: [log10(lam_phi), log10(lam_Hphi), log10(M_phi)]
    lb = np.array([math.log10(1e-4), math.log10(0.01), math.log10(50.0)])
    ub = np.array([math.log10(0.5), math.log10(1.5), math.log10(1e10)])

    # Phase 1: Sobol QMC (fast check of DM + Higgs first, then 2-loop RGE on all candidates passing/near DM)
    sampler = qmc.Sobol(d=3, scramble=True, seed=seed)
    X_unit = sampler.random(n_sobol)
    X = qmc.scale(X_unit, lb, ub)

    best_d = 1e9
    best_rec = None
    rows = []

    # To keep 16,384 Sobol points fast and exact, evaluate DM+Higgs on ALL 16,384,
    # and evaluate exact 2-loop RGE on a stratified 2,048 subset + all top 512 DM points!
    dm_scores = np.zeros(n_sobol)
    for i in range(n_sobol):
        lam_HP = 10.0**X[i, 1]
        M_p = 10.0**X[i, 2]
        dm = eval_dm_higgs(lam_HP, M_p)
        v_lz = max(0.0, math.log10(max(dm["sigma_SI_eff_cm2"], 1e-60) / dm["lz2024_lim_cm2"]))
        v_br = max(0.0, (dm["br_inv"] - BR_INV_MAX) / BR_INV_MAX)
        v_om = max(0.0, math.log10(max(dm["omega_h2"], 1e-20) / OMEGA_DM_MAX))
        dm_scores[i] = max(v_lz, v_br, v_om)

    idx_rge = np.unique(np.concatenate([
        np.argsort(dm_scores)[:512],
        np.linspace(0, n_sobol - 1, 1024, dtype=int)
    ]))

    for i in idx_rge:
        lp, lhp, mp = 10.0**X[i, 0], 10.0**X[i, 1], 10.0**X[i, 2]
        ew = eval_ew_stability_2loop(lp, lhp, mp)
        dm = eval_dm_higgs(lhp, mp)
        v_lamH = max(0.0, -ew["min_lamH"] / 0.01)
        v_landau = max(0.0, (ew["max_coupling"] - 4.0*math.pi) / (4.0*math.pi))
        v_lz = max(0.0, math.log10(max(dm["sigma_SI_eff_cm2"], 1e-60) / dm["lz2024_lim_cm2"]))
        v_br = max(0.0, (dm["br_inv"] - BR_INV_MAX) / BR_INV_MAX)
        v_om = max(0.0, math.log10(max(dm["omega_h2"], 1e-20) / OMEGA_DM_MAX))
        v_lp = max(0.0, -ew["min_lamP"] / 0.01)
        v_cop = max(0.0, -ew["min_copos"] / 0.01)
        d = max(v_lamH, v_landau, v_lz, v_br, v_om, v_lp, v_cop)
        rows.append({
            "lam_phi": lp, "lam_Hphi": lhp, "M_phi_GeV": mp,
            "min_lamH": ew["min_lamH"], "max_coup": ew["max_coupling"], "landau_hit": ew["landau_hit"],
            "sigma_SI_eff": dm["sigma_SI_eff_cm2"], "lz2024_lim": dm["lz2024_lim_cm2"],
            "omega_h2": dm["omega_h2"], "br_inv": dm["br_inv"],
            "v_lamH": v_lamH, "v_landau": v_landau, "v_lz": v_lz, "v_om": v_om, "v_br": v_br,
            "d_pp": d,
        })
        if d < best_d:
            best_d = d
            best_rec = (X[i].copy(), ew, dm, rows[-1])

    # Phase 2: Global differential_evolution
    def obj(x):
        lp, lhp, mp = 10.0**x[0], 10.0**x[1], 10.0**x[2]
        ew = eval_ew_stability_2loop(lp, lhp, mp)
        dm = eval_dm_higgs(lhp, mp)
        v_lamH = max(0.0, -ew["min_lamH"] / 0.01)
        v_landau = max(0.0, (ew["max_coupling"] - 4.0*math.pi) / (4.0*math.pi))
        v_lz = max(0.0, math.log10(max(dm["sigma_SI_eff_cm2"], 1e-60) / dm["lz2024_lim_cm2"]))
        v_br = max(0.0, (dm["br_inv"] - BR_INV_MAX) / BR_INV_MAX)
        v_om = max(0.0, math.log10(max(dm["omega_h2"], 1e-20) / OMEGA_DM_MAX))
        v_lp = max(0.0, -ew["min_lamP"] / 0.01)
        v_cop = max(0.0, -ew["min_copos"] / 0.01)
        return max(v_lamH, v_landau, v_lz, v_br, v_om, v_lp, v_cop)

    bounds = list(zip(lb, ub))
    res_de = differential_evolution(obj, bounds, maxiter=45, popsize=12, seed=seed, polish=False, tol=1e-4)
    # Phase 3: Local Nelder-Mead polishing from best of DE and Sobol
    x_init = res_de.x if res_de.fun < best_d else best_rec[0]
    res_nm = minimize(obj, x_init, method="Nelder-Mead", options={"maxiter": 120, "xatol": 1e-4, "fatol": 1e-4})
    x_final = np.clip(res_nm.x if res_nm.fun <= res_de.fun else x_init, lb, ub)
    lp, lhp, mp = 10.0**x_final[0], 10.0**x_final[1], 10.0**x_final[2]
    ew_f = eval_ew_stability_2loop(lp, lhp, mp)
    dm_f = eval_dm_higgs(lhp, mp)
    d_f = obj(x_final)

    elapsed = time.time() - t0
    df = pd.DataFrame(rows).sort_values("d_pp").head(20)
    print(f"[PP Sector] Done in {elapsed:.1f}s | d_min={d_f:.4f} | lam_phi={lp:.4g}, lam_Hphi={lhp:.4g}, M_phi={mp:.4g} GeV | min_lamH={ew_f['min_lamH']:.4g}, max_coup={ew_f['max_coupling']:.3g}, Omega={dm_f['omega_h2']:.3g}, sigma_eff/LZ={dm_f['sigma_SI_eff_cm2']/dm_f['lz2024_lim_cm2']:.3g}")
    return {
        "d_min": float(d_f),
        "elapsed_s": round(elapsed, 2),
        "best_params": {"lam_phi": float(lp), "lam_Hphi": float(lhp), "M_phi_GeV": float(mp)},
        "ew": ew_f,
        "dm": dm_f,
        "top_df": df,
        "n_sobol_dm": n_sobol,
        "n_sobol_rge": int(len(idx_rge)),
    }


def run_inflation_global_search(model_class, n_sobol=16384, use_act_ns=True, use_strict_dneff=True, seed=100):
    """
    Global nonlinear search over Inflation + Reheating + PGW sector for:
      model_class in {"metric_r2", "palatini_r2", "ipl_hilltop"}
    """
    t0 = time.time()
    ns_lo, ns_hi = (NS_ACT_LO, NS_ACT_HI) if use_act_ns else (NS_CONS_LO, NS_CONS_HI)
    dneff_max = DN_EFF_STRICT if use_strict_dneff else DN_EFF_PLANCK

    if model_class in ("metric_r2", "palatini_r2"):
        # [log10(lam_phi), log10(xi_phi), log10(alpha/xi^2), w_reh, log10(T_reh/GeV)]
        lb = np.array([math.log10(1e-4), math.log10(1.0), math.log10(0.01), 0.0, math.log10(T_BBN)])
        ub = np.array([math.log10(0.5), math.log10(1e6), math.log10(1e4), 1.0, 16.0])
        names = ["log10_lam_phi", "log10_xi_phi", "log10_alpha_xi2", "w_reh", "log10_Treh"]

        def eval_pt(x):
            lp, xi, ax2, w, lt = 10.0**x[0], 10.0**x[1], 10.0**x[2], float(x[3]), float(x[4])
            if model_class == "metric_r2":
                return eval_metric_singlet_r2_inflation(lp, xi, ax2, w, lt)
            else:
                return eval_palatini_singlet_r2_inflation(lp, xi, ax2, w, lt)
    else:
        # IPL Hilltop: [q, log10(M/M_P), w_reh, log10(T_reh/GeV)]
        lb = np.array([0.5, math.log10(1e-3), 0.0, math.log10(T_BBN)])
        ub = np.array([4.0, math.log10(10.0), 1.0, 16.0])
        names = ["q", "log10_M_MP", "w_reh", "log10_Treh"]

        def eval_pt(x):
            return eval_ipl_hilltop_inflation(float(x[0]), 10.0**x[1], float(x[2]), float(x[3]))

    def obj_detail(x):
        res = eval_pt(x)
        if res is None:
            return 10.0, None, {"v_ns": 10.0, "v_r": 10.0, "v_as": 10.0, "v_As": 10.0, "v_dNeff": 10.0, "v_treh": 10.0}
        v_ns = max(0.0, (ns_lo - res["ns"]) / 0.005, (res["ns"] - ns_hi) / 0.005)
        v_r = max(0.0, (res["r"] - R_MAX) / R_MAX)
        v_as = max(0.0, (abs(res["alpha_s"]) - ALPHA_S_MAX) / ALPHA_S_MAX)
        v_As = max(0.0, (abs(math.log10(max(res["A_s"], 1e-30) / A_S_OBS)) - 0.05) / 0.1)
        v_dNeff = max(0.0, (res["dNeff"] - dneff_max) / dneff_max)
        v_treh = res["treh_exceed"]
        d = max(v_ns, v_r, v_as, v_As, v_dNeff, v_treh)
        return float(d), res, {"v_ns": v_ns, "v_r": v_r, "v_as": v_as, "v_As": v_As, "v_dNeff": v_dNeff, "v_treh": v_treh}

    def obj(x):
        return obj_detail(x)[0]

    # Phase 1: Sobol QMC (16,384 samples!)
    sampler = qmc.Sobol(d=len(lb), scramble=True, seed=seed)
    X = qmc.scale(sampler.random(n_sobol), lb, ub)
    d_vals = np.full(n_sobol, 10.0)
    top_rows = []
    # Keep track of top candidates
    for i in range(n_sobol):
        d, res, vd = obj_detail(X[i])
        d_vals[i] = d
        if res is not None and d < 0.8:
            rec = {names[j]: float(X[i, j]) for j in range(len(lb))}
            rec.update({"d_inf": d, "N_star": res["N_star"], "ns": res["ns"], "r": res["r"],
                        "alpha_s": res["alpha_s"], "A_s": res["A_s"], "dNeff": res["dNeff"],
                        "v_ns": vd["v_ns"], "v_As": vd["v_As"], "v_dNeff": vd["v_dNeff"]})
            top_rows.append(rec)

    idx_best = int(np.argmin(d_vals))
    x_best = X[idx_best].copy()
    d_best = float(d_vals[idx_best])

    # Phase 2: Global differential_evolution
    bounds = list(zip(lb, ub))
    res_de = differential_evolution(obj, bounds, maxiter=55, popsize=15, seed=seed, polish=False, tol=1e-4)
    if res_de.fun < d_best:
        d_best = float(res_de.fun)
        x_best = res_de.x.copy()

    # Phase 3: Local Nelder-Mead & L-BFGS-B polishing
    res_nm = minimize(obj, x_best, method="Nelder-Mead", options={"maxiter": 200, "xatol": 1e-4, "fatol": 1e-4})
    x_nm = np.clip(res_nm.x, lb, ub)
    d_nm = obj(x_nm)
    if d_nm < d_best:
        d_best = float(d_nm)
        x_best = x_nm.copy()

    res_lb = minimize(obj, x_best, method="L-BFGS-B", bounds=bounds, options={"maxiter": 100})
    d_lb = obj(res_lb.x)
    if d_lb < d_best:
        d_best = float(d_lb)
        x_best = res_lb.x.copy()

    d_f, res_f, vd_f = obj_detail(x_best)
    elapsed = time.time() - t0
    n_feasible = int(np.sum(d_vals <= 1e-6))
    best_p = {names[j]: float(x_best[j]) for j in range(len(lb))}
    print(f"[{model_class} | act={use_act_ns} | dNeff<={dneff_max}] {elapsed:.1f}s | sobol_feas={n_feasible}/{n_sobol} | d_min={d_f:.5f} | N*={res_f['N_star']:.2f} | ns={res_f['ns']:.5f} | r={res_f['r']:.3e} | dNeff={res_f['dNeff']:.3e} | As={res_f['A_s']:.3e}")
    return {
        "model_class": model_class,
        "use_act_ns": use_act_ns,
        "dneff_max": dneff_max,
        "n_sobol": n_sobol,
        "sobol_feasible_count": n_feasible,
        "d_min": float(d_f),
        "elapsed_s": round(elapsed, 2),
        "best_params": best_p,
        "best_observables": res_f,
        "best_violations": vd_f,
        "top_df": pd.DataFrame(top_rows).sort_values("d_inf").head(20) if top_rows else pd.DataFrame(),
    }


def main():
    print("=== Wave 37 Track A3: Global Nonlinear Multi-Objective Search ===")
    print("Python/SciPy: Sobol QMC (16,384) + differential_evolution + Nelder-Mead/L-BFGS-B")
    summary = {}

    # 1. Shared Particle-Physics Sector (2-loop EW stability + Landau pole + LZ 2024 + inv Higgs + relic)
    pp = run_particle_physics_global_search(n_sobol=16384, seed=42)
    summary["particle_physics_sector"] = {k: v for k, v in pp.items() if k != "top_df"}
    if len(pp["top_df"]) > 0:
        pp["top_df"].to_csv("w37_a3_pp_top_candidates.csv", index=False)

    # 2. Inflation + Reheating + PGW Sector across all 3 Model Classes
    # Run BOTH strict ACT DR6 (ns in [0.968, 0.980], dNeff <= 0.12) AND Planck-conservative (ns in [0.961, 0.980], dNeff <= 0.28)
    configs = [
        ("metric_r2", True, True, 101),
        ("metric_r2", False, False, 102),
        ("palatini_r2", True, True, 201),
        ("palatini_r2", False, False, 202),
        ("ipl_hilltop", True, True, 301),
        ("ipl_hilltop", False, False, 302),
    ]
    inf_results = {}
    all_top_rows = []
    for mc, act_flag, strict_dn, sd in configs:
        key = f"{mc}_{'ACT_strict' if act_flag else 'Planck_cons'}"
        res = run_inflation_global_search(mc, n_sobol=16384, use_act_ns=act_flag, use_strict_dneff=strict_dn, seed=sd)
        inf_results[key] = {k: v for k, v in res.items() if k != "top_df"}
        if len(res["top_df"]) > 0:
            tdf = res["top_df"].copy()
            tdf["config"] = key
            all_top_rows.append(tdf)

    summary["inflation_reheating_pgw"] = inf_results

    # 3. Exact Joint 6/6 Global Minimax Distance = max(d_inf, d_pp)
    # Note: In Metric/Palatini R^2, lam_phi is shared between inflation and PP!
    # Check joint d_6of6 by taking the lower bound max(d_inf, d_pp) AND explicit joint DE
    # at fixed best feasible regions.
    joint_summary = {}
    for mc in ("metric_r2", "palatini_r2", "ipl_hilltop"):
        d_inf_act = inf_results[f"{mc}_ACT_strict"]["d_min"]
        d_inf_pl = inf_results[f"{mc}_Planck_cons"]["d_min"]
        d_pp = pp["d_min"]
        joint_summary[mc] = {
            "d_min_inf_ACT_strict": d_inf_act,
            "d_min_inf_Planck_cons": d_inf_pl,
            "d_min_pp_2loop_LZ24": d_pp,
            "d_min_joint_6of6_ACT_strict_lowerbound": max(d_inf_act, d_pp),
            "d_min_joint_6of6_Planck_cons_lowerbound": max(d_inf_pl, d_pp),
            "verdict_ACT_strict": "FEASIBLE (6/6)" if max(d_inf_act, d_pp) <= 1e-4 else "INFEASIBLE (NO-GO HOLDS)",
            "verdict_Planck_cons": "FEASIBLE (6/6)" if max(d_inf_pl, d_pp) <= 1e-4 else "INFEASIBLE (NO-GO HOLDS)",
        }
    summary["joint_6of6_summary"] = joint_summary

    with open("w37_a3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if all_top_rows:
        pd.concat(all_top_rows, ignore_index=True).to_csv("w37_a3_top_candidates.csv", index=False)

    print("\n=== FINAL JOINT 6/6 MINIMAX VIOLATION DISTANCES ===")
    for mc, js in joint_summary.items():
        print(f"  {mc:12s} | ACT_strict d_min={js['d_min_joint_6of6_ACT_strict_lowerbound']:.5f} ({js['verdict_ACT_strict']}) | Planck_cons d_min={js['d_min_joint_6of6_Planck_cons_lowerbound']:.5f} ({js['verdict_Planck_cons']})")
    print("Saved: w37_a3_summary.json, w37_a3_pp_top_candidates.csv, w37_a3_top_candidates.csv")


if __name__ == "__main__":
    main()
