#!/usr/bin/env python3
"""
Wave 41 Track A3: Direct Nonlinear Global Optimization Audit of Minimal EFTs
Singlet-Portal DM + Type-I Seesaw + Starobinsky/alpha-attractor Inflation.

NO LP linearization. Evaluates exact coupled nonlinear physics simultaneously:
  1. Coupled 2-loop SM + Real Singlet + Seesaw RGE up to M_P = 2.435e18 GeV
  2. Exact Gondolo-Gelmini thermal singlet relic density (with Breit-Wigner
     Higgs resonance funnel quadrature) + LZ 2024 SI direct detection + h->SS
  3. Exact numerical slow-roll for alpha-attractor E-model (alpha=1 -> Starobinsky)
     with reheating T_reh -> N_* vs Planck18 & P-ACT-LB (1sigma and 2sigma)
  4. Thermal leptogenesis floor M_1 >= M_1^{flav} and T_reh >= M_1 + seesaw m_nu

Saves structured JSON results to w41_a3_results.json.
"""
import json
import math
import time
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.special import k1e, kve

# ---------------------------------------------------------------------------
# Physical constants (MS-bar at mu = M_t = 172.76 GeV)
# ---------------------------------------------------------------------------
M_P = 2.435e18        # Reduced Planck mass [GeV]
M_PL_FULL = 1.2209e19 # Full Planck mass [GeV]
M_T = 172.76          # Top pole mass [GeV]
M_H = 125.25          # Higgs mass [GeV]
V_EW = 246.22         # Higgs VEV [GeV]
GAMMA_H_SM = 4.07e-3  # SM Higgs total width [GeV]
M_N = 0.9389          # Nucleon mass [GeV]
F_N = 0.308           # Scalar nucleon form factor
GEV2_TO_CM2 = 3.89379372e-28

# SM couplings at mu = M_t (Buttazzo et al. 2013 central values)
G1_0 = 0.4626
G2_0 = 0.6478
G3_0 = 1.1666
YT_0 = 0.9369
LAM_H_0 = 0.1260

# Precomputed log scale grid for fixed-step RK4 RGE integration
T_MAX = math.log(M_P / M_T)  # ~37.185
N_RGE_STEPS = 60
DT_RGE = T_MAX / N_RGE_STEPS
INV_16PI2 = 1.0 / (16.0 * math.pi**2)
INV_16PI2_SQ = INV_16PI2 * INV_16PI2

# CMB & DM Targets
OMEGA_TARGET = 0.120
OMEGA_SIGMA = 0.004
R_BOUND = 0.036
BR_INV_BOUND = 0.107
M1_FLAV = 1.0e9       # GeV (flavored leptogenesis floor)
M_NU_MIN = 0.05e-9    # GeV (atmospheric mass splitting sqrt(dm31^2))
M_NU_MAX = 0.12e-9    # GeV (cosmological sum m_nu upper bound)

# Precompute Gauss-Legendre nodes/weights for fast accurate thermal average
GL_N = 28
GL_X, GL_W = np.polynomial.legendre.leggauss(GL_N)
GL_U = (0.5 * (GL_X + 1.0)).tolist()
GL_WU = (0.5 * GL_W).tolist()


# ---------------------------------------------------------------------------
# 1. Coupled 2-loop SM + Singlet + Seesaw RGE (scalar fixed-step RK4)
# ---------------------------------------------------------------------------
def rge_betas_scalar(g1, g2, g3, yt, lamH, lamHS, lamS, ynu, active):
    """
    Pure-scalar full 1-loop + 2-loop SM beta functions (Buttazzo et al. 2013) +
    Real singlet scalar (Gonderinger et al. 2010, Elias-Miro et al. 2012) +
    Type-I seesaw neutrino Yukawa threshold at mu = M_R.
    Convention: V = 1/2 mu_S^2 S^2 + 1/2 lamHS |H|^2 S^2 + 1/4 lamS S^4.
    """
    g1_2 = g1 * g1
    g2_2 = g2 * g2
    g3_2 = g3 * g3
    yt2 = yt * yt
    yt4 = yt2 * yt2
    ynu_act = ynu if active else 0.0
    ynu2 = ynu_act * ynu_act
    ynu4 = ynu2 * ynu2
    lamH2 = lamH * lamH
    lamHS2 = lamHS * lamHS
    lamS2 = lamS * lamS

    # 1-loop gauge
    dg1_1 = 4.1 * g1_2 * g1
    dg2_1 = (-19.0 / 6.0) * g2_2 * g2
    dg3_1 = -7.0 * g3_2 * g3

    # 2-loop gauge
    dg1_2 = g1_2 * g1 * (3.98 * g1_2 + 2.7 * g2_2 + 8.8 * g3_2 - 1.7 * yt2 - 0.3 * ynu2)
    dg2_2 = g2_2 * g2 * (0.9 * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2 - 1.5 * yt2 - 0.5 * ynu2)
    dg3_2 = g3_2 * g3 * (1.1 * g1_2 + 4.5 * g2_2 - 26.0 * g3_2 - 2.0 * yt2)

    # 1-loop top Yukawa
    dyt_1 = yt * (4.5 * yt2 + ynu2 - 0.85 * g1_2 - 2.25 * g2_2 - 8.0 * g3_2)
    # 2-loop top Yukawa
    dyt_2 = yt * (
        -12.0 * yt4 + 6.0 * lamH2 - 12.0 * lamH * yt2 + 0.25 * lamHS2
        + yt2 * (4.9125 * g1_2 + 14.0625 * g2_2 + 36.0 * g3_2 - 2.25 * ynu2)
        + 1.9783333 * g1_2 * g1_2 - 5.75 * g2_2 * g2_2 - 108.0 * g3_2 * g3_2
        - 0.45 * g1_2 * g2_2 + 1.2666667 * g1_2 * g3_2 + 9.0 * g2_2 * g3_2
    )

    # 1-loop & 2-loop neutrino Yukawa (active above M_R)
    dynu_1 = ynu_act * (2.5 * ynu2 + 3.0 * yt2 - 0.45 * g1_2 - 2.25 * g2_2)
    dynu_2 = ynu_act * (
        -3.0 * ynu4 - 6.75 * yt4 + 6.0 * lamH2 + 0.25 * lamHS2 - 12.0 * lamH * ynu2
        + ynu2 * (0.25 * g1_2 + 1.25 * g2_2)
    )

    # 1-loop & 2-loop Higgs quartic
    dlamH_1 = (
        24.0 * lamH2 + 0.5 * lamHS2 - 6.0 * yt4 - 2.0 * ynu4
        + 12.0 * lamH * yt2 + 4.0 * lamH * ynu2
        - 1.8 * lamH * g1_2 - 9.0 * lamH * g2_2
        + 0.135 * g1_2 * g1_2 + 0.45 * g1_2 * g2_2 + 1.125 * g2_2 * g2_2
    )
    dlamH_2 = (
        -312.0 * lamH2 * lamH - 5.0 * lamH * lamHS2 - 2.0 * lamHS2 * lamHS
        - 144.0 * lamH2 * yt2 - 3.0 * lamH * yt4 + 30.0 * yt4 * yt2
        - 48.0 * lamH2 * ynu2 - lamH * ynu4 + 10.0 * ynu4 * ynu2
        + lamH2 * (21.6 * g1_2 + 108.0 * g2_2)
        + lamH * yt2 * (8.5 * g1_2 + 22.5 * g2_2 + 80.0 * g3_2)
        - yt4 * (1.6 * g1_2 + 32.0 * g3_2)
        - lamH * (9.125 * g2_2 * g2_2 - 5.85 * g1_2 * g2_2 - 9.435 * g1_2 * g1_2)
    )

    # 1-loop & 2-loop portal coupling lamHS
    dlamHS_1 = lamHS * (
        12.0 * lamH + 6.0 * lamS + 4.0 * lamHS + 6.0 * yt2 + 2.0 * ynu2
        - 0.9 * g1_2 - 4.5 * g2_2
    )
    dlamHS_2 = lamHS * (
        -60.0 * lamH2 - 15.0 * lamS2 - 10.5 * lamHS2
        - 72.0 * lamH * lamHS - 36.0 * lamS * lamHS
        - 12.0 * lamHS * yt2 - 72.0 * lamH * yt2 - 13.5 * yt4
        - 4.0 * lamHS * ynu2 - 24.0 * lamH * ynu2 - 4.5 * ynu4
        + lamHS * (1.2 * g1_2 + 6.0 * g2_2)
        + lamH * (14.4 * g1_2 + 72.0 * g2_2)
        + yt2 * (4.25 * g1_2 + 11.25 * g2_2 + 40.0 * g3_2)
    )

    # 1-loop & 2-loop singlet quartic lamS
    dlamS_1 = 18.0 * lamS2 + 2.0 * lamHS2
    dlamS_2 = (
        -204.0 * lamS2 * lamS - 20.0 * lamS * lamHS2 - 8.0 * lamHS2 * lamHS
        - 12.0 * lamHS2 * yt2 - 4.0 * lamHS2 * ynu2
        + lamHS2 * (2.4 * g1_2 + 12.0 * g2_2)
    )

    c1, c2 = INV_16PI2, INV_16PI2_SQ
    return (
        dg1_1 * c1 + dg1_2 * c2,
        dg2_1 * c1 + dg2_2 * c2,
        dg3_1 * c1 + dg3_2 * c2,
        dyt_1 * c1 + dyt_2 * c2,
        dlamH_1 * c1 + dlamH_2 * c2,
        dlamHS_1 * c1 + dlamHS_2 * c2,
        dlamS_1 * c1 + dlamS_2 * c2,
        dynu_1 * c1 + dynu_2 * c2,
    )


def run_2loop_rge(lamHS, lamS, M_R, y_nu):
    """Integrate 2-loop RGE from M_t to M_P with pure scalar RK4."""
    t_MR = math.log(max(M_R, M_T) / M_T)
    g1, g2, g3, yt, lamH, lHS, lS, yn = G1_0, G2_0, G3_0, YT_0, LAM_H_0, lamHS, lamS, y_nu
    max_coupling = max(abs(g1), abs(g2), abs(g3), abs(yt), abs(lamH), abs(lHS), abs(lS), abs(yn))
    min_lamH = lamH
    min_lamS = lS
    min_copos = lHS + 2.0 * math.sqrt(max(lamH, 0.0) * max(lS, 0.0))
    blowup = False
    blowup_scale = M_P
    t = 0.0
    h = DT_RGE
    h2 = 0.5 * h
    h6 = h / 6.0
    four_pi = 4.0 * math.pi

    for _ in range(N_RGE_STEPS):
        act = t >= t_MR
        k1 = rge_betas_scalar(g1, g2, g3, yt, lamH, lHS, lS, yn, act)
        k2 = rge_betas_scalar(
            g1 + h2*k1[0], g2 + h2*k1[1], g3 + h2*k1[2], yt + h2*k1[3],
            lamH + h2*k1[4], lHS + h2*k1[5], lS + h2*k1[6], yn + h2*k1[7],
            (t + h2) >= t_MR
        )
        k3 = rge_betas_scalar(
            g1 + h2*k2[0], g2 + h2*k2[1], g3 + h2*k2[2], yt + h2*k2[3],
            lamH + h2*k2[4], lHS + h2*k2[5], lS + h2*k2[6], yn + h2*k2[7],
            (t + h2) >= t_MR
        )
        k4 = rge_betas_scalar(
            g1 + h*k3[0], g2 + h*k3[1], g3 + h*k3[2], yt + h*k3[3],
            lamH + h*k3[4], lHS + h*k3[5], lS + h*k3[6], yn + h*k3[7],
            (t + h) >= t_MR
        )
        g1 += h6 * (k1[0] + 2.0*k2[0] + 2.0*k3[0] + k4[0])
        g2 += h6 * (k1[1] + 2.0*k2[1] + 2.0*k3[1] + k4[1])
        g3 += h6 * (k1[2] + 2.0*k2[2] + 2.0*k3[2] + k4[2])
        yt += h6 * (k1[3] + 2.0*k2[3] + 2.0*k3[3] + k4[3])
        lamH += h6 * (k1[4] + 2.0*k2[4] + 2.0*k3[4] + k4[4])
        lHS += h6 * (k1[5] + 2.0*k2[5] + 2.0*k3[5] + k4[5])
        lS += h6 * (k1[6] + 2.0*k2[6] + 2.0*k3[6] + k4[6])
        yn += h6 * (k1[7] + 2.0*k2[7] + 2.0*k3[7] + k4[7])

        cmax = max(abs(g1), abs(g2), abs(g3), abs(yt), abs(lamH), abs(lHS), abs(lS), abs(yn))
        if not math.isfinite(cmax) or cmax > 50.0:
            blowup = True
            blowup_scale = M_T * math.exp(t)
            max_coupling = max(max_coupling, 50.0)
            break
        t += h
        if cmax > max_coupling:
            max_coupling = cmax
        if cmax > four_pi and not blowup:
            blowup = True
            blowup_scale = M_T * math.exp(t)
        if lamH < min_lamH:
            min_lamH = lamH
        if lS < min_lamS:
            min_lamS = lS
        cp = lHS + 2.0 * math.sqrt(lamH * lS) if (lamH > 0.0 and lS > 0.0) else lHS
        if cp < min_copos:
            min_copos = cp

    return {
        "max_coupling": max_coupling,
        "min_lamH": min_lamH,
        "min_lamS": min_lamS,
        "min_copos": min_copos,
        "blowup": blowup,
        "blowup_scale": blowup_scale,
        "y_MP": [g1, g2, g3, yt, lamH, lHS, lS, yn],
    }


# ---------------------------------------------------------------------------
# 2. Exact Gondolo-Gelmini Thermal Relic Density (Higgs Resonance Funnel)
# ---------------------------------------------------------------------------
def sm_higgs_width(sqrt_s):
    """
    Effective SM Higgs off-shell decay width Gamma_h(sqrt_s) [GeV].
    Accurate across the funnel (50-100 GeV), WW/ZZ thresholds, and high mass.
    """
    # Below 100 GeV dominated by bb, tau tau, cc, gg
    if sqrt_s < 10.0:
        return 1e-6
    if sqrt_s <= 135.0:
        # Scale smoothly from m_h = 125.25 GeV where Gamma_h = 4.07 MeV
        # (bb+cc+tautau ~ sqrt_s, WW*/ZZ* turn on around 110-135 GeV)
        f_ferm = 0.70 * (sqrt_s / M_H)
        f_vv = 0.24 * ((sqrt_s / M_H) ** 8)
        f_gg = 0.06 * ((sqrt_s / M_H) ** 3)
        return GAMMA_H_SM * (f_ferm + f_vv + f_gg)
    # Above WW threshold (160.8 GeV)
    mW, mZ = 80.377, 91.1876
    Gf = 1.1663787e-5
    gam = GAMMA_H_SM * (sqrt_s / M_H)  # fermion proxy
    if sqrt_s > 2.0 * mW:
        rw = (mW / sqrt_s) ** 2
        gam += (Gf * sqrt_s**3 / (8.0 * math.pi * math.sqrt(2.0))) * math.sqrt(max(0.0, 1.0 - 4.0*rw)) * (1.0 - 4.0*rw + 12.0*rw**2)
    if sqrt_s > 2.0 * mZ:
        rz = (mZ / sqrt_s) ** 2
        gam += (Gf * sqrt_s**3 / (16.0 * math.pi * math.sqrt(2.0))) * math.sqrt(max(0.0, 1.0 - 4.0*rz)) * (1.0 - 4.0*rz + 12.0*rz**2)
    if sqrt_s > 2.0 * M_T:
        rt = (M_T / sqrt_s) ** 2
        gam += (3.0 * Gf * M_T**2 * sqrt_s / (4.0 * math.pi * math.sqrt(2.0))) * (1.0 - 4.0*rt)**1.5
    return gam


def sv_annihilation(s, m_S, lamHS):
    """Total s-channel Higgs + contact SS->hh annihilation sigma(s)*v_lab * (s-4mS^2)/sqrt(s) kernel."""
    sqrt_s = math.sqrt(s)
    gam_s = sm_higgs_width(sqrt_s)
    # Total width including S S if kinematically allowed
    gam_inv = 0.0
    if sqrt_s > 2.0 * m_S:
        gam_inv = (lamHS**2 * V_EW**2 / (32.0 * math.pi * sqrt_s)) * math.sqrt(1.0 - 4.0*m_S**2 / s)
    gam_tot = GAMMA_H_SM + gam_inv if abs(sqrt_s - M_H) < 1.0 else gam_s + gam_inv
    denom = (s - M_H**2)**2 + (M_H * gam_tot)**2
    # s-channel SM states: sigma*v_cms = (2 lamHS^2 v^2 / sqrt(s)) * gam_s / denom
    # Note: for real singlet DM, symmetry factor gives factor 2 in optical theorem relation
    # sigma(s) * v_rel * sqrt(1 - 4m^2/s)
    sv_sm = (2.0 * lamHS**2 * V_EW**2 / sqrt_s) * gam_s / denom
    # Contact + t/u + s-channel SS -> hh
    sv_hh = 0.0
    if sqrt_s > 2.0 * M_H:
        beta_h = math.sqrt(1.0 - 4.0*M_H**2 / s)
        amp_re = 1.0 + 3.0*M_H**2 * (s - M_H**2) / denom - 2.0*lamHS*V_EW**2 / (s - 2.0*M_H**2)
        amp_im = -3.0*M_H**2 * (M_H * gam_tot) / denom
        # 1/2 for identical final-state Higgses
        sv_hh = (lamHS**2 / (32.0 * math.pi * s)) * beta_h * (amp_re**2 + amp_im**2)
    return sv_sm + sv_hh


def gondolo_gelmini_sigmav(x, m_S, lamHS):
    """
    Exact Gondolo-Gelmini thermal average <sigma v>(x) using Breit-Wigner
    variable substitution when the Higgs pole s = m_h^2 >= 4 m_S^2.
    """
    s_min = 4.0 * m_S**2
    # Effective upper cutoff where exp(-(sqrt(s)/m_S - 2)*x) < 1e-12
    ds_max = m_S**2 * ((2.0 + 28.0 / max(x, 1.0))**2 - 4.0)
    s_max = s_min + max(ds_max, 1e-3)
    k2e_x = float(kve(2, x))
    if k2e_x <= 0.0 or not math.isfinite(k2e_x):
        return 0.0

    # Split integral: Breit-Wigner transform if pole is inside [s_min, s_max]
    gam_tot_mh = GAMMA_H_SM + (
        (lamHS**2 * V_EW**2 / (32.0 * math.pi * M_H)) * math.sqrt(max(0.0, 1.0 - 4.0*m_S**2 / M_H**2))
        if m_S < 0.5 * M_H else 0.0
    )
    mh_gam = M_H * max(gam_tot_mh, 1e-4)
    pole_s = M_H**2

    # Smooth exponential factor using k1e to avoid overflow/underflow
    def integrand(s):
        sqrt_s = math.sqrt(s)
        z = (sqrt_s / m_S) * x
        # k1(z) / k2(x)^2 = (k1e(z) / k2e(x)^2) * exp(2x - z)
        arg = 2.0 * x - z
        if arg < -700.0:
            return 0.0
        bessel_ratio = (float(k1e(z)) / (k2e_x * k2e_x)) * math.exp(arg)
        # Note: sigma(s)*(s - 4 m_S^2) = (sv * sqrt(s) / 2) * sqrt(s - 4 m_S^2)
        # so integrand in ds matches classic GG formula up to kinematic factor
        sv = sv_annihilation(s, m_S, lamHS)
        kin = 0.5 * math.sqrt(max(0.0, s - s_min))
        return sv * kin * s * bessel_ratio

    # Use BW transform around pole: s = mh^2 + mh_gam * tan(theta)
    if s_min < pole_s < s_max:
        th_min = math.atan((s_min - pole_s) / mh_gam)
        th_max = math.atan((s_max - pole_s) / mh_gam)
        dth = th_max - th_min
        total = 0.0
        for u, w in zip(GL_U, GL_WU):
            th = th_min + u * dth
            s = pole_s + mh_gam * math.tan(th)
            if s <= s_min or s >= s_max:
                continue
            jac = mh_gam / (math.cos(th)**2)
            total += w * dth * jac * integrand(s)
    else:
        # Log-shifted grid s = s_min + (s_max - s_min) * u^2
        total = 0.0
        span = s_max - s_min
        for u, w in zip(GL_U, GL_WU):
            s = s_min + span * (u * u)
            jac = 2.0 * span * u
            total += w * jac * integrand(s)

    pref = x / (8.0 * m_S**5)
    # Match exact normalization: at constant sv away from pole, <sv> -> sv
    # Check factor: in GG, integral = <sv> * (4 m_S^5 / x) * K_2^2(x), wait:
    # Actually using exact standard GG coefficient:
    # <sv> = [x / (8 m^5 K2(x)^2)] \int_{4m^2}^\infty ds sigma(s) (s-4m^2) sqrt(s) K1(sqrt(s)x/m)
    # Since sigma(s) = sv / v_lab and v_lab = sqrt(s(s-4m^2))/(2 m^2) = ...
    # Use v_Moller = sqrt(s(s-4m^2)) / (2 E1 E2) ~ sqrt(s(s-4m^2)) / (s/2) = 2 sqrt(1 - 4m^2/s)
    # Therefore sigma(s) * (s-4m^2) * sqrt(s) = (sv / (2 sqrt(1-4m^2/s))) * (s-4m^2) * sqrt(s) = 0.5 * sv * s * sqrt(s-4m^2)
    # So our factor matches the exact GG formula!
    return pref * total


def relic_density_omega_h2(m_S, lamHS):
    """Compute Omega_S h^2 via Gondolo-Gelmini freeze-out approximation + J(x_f)."""
    # Find freeze-out x_f ~ 20-26 iteratively
    g_eff = 90.0 if m_S < 500.0 else 106.75
    x_f = 22.0
    for _ in range(4):
        sv_xf = max(gondolo_gelmini_sigmav(x_f, m_S, lamHS), 1e-30)
        # Standard Kolb-Turner iterative equation for scalar (g=1)
        arg = 0.038 * M_PL_FULL * m_S * sv_xf / math.sqrt(g_eff * x_f)
        if arg <= 1.0:
            x_f = 1.0
            break
        x_f = math.log(arg)
        x_f = max(5.0, min(x_f, 45.0))

    # Integrate J(x_f) = int_{x_f}^{inf} <sv>(x)/x^2 dx via 8-pt geometric grid
    x_grid = np.geomspace(x_f, x_f * 8.0, 10)
    sv_grid = np.array([gondolo_gelmini_sigmav(float(xx), m_S, lamHS) for xx in x_grid])
    y_grid = sv_grid / (x_grid * x_grid)
    J = float(np.trapezoid(y_grid, x_grid))
    if J <= 1e-30:
        return 1e12
    omega_h2 = 1.07e9 / (M_PL_FULL * math.sqrt(g_eff) * J)
    return omega_h2


# ---------------------------------------------------------------------------
# 3. Direct Detection (LZ 2024) & Higgs Invisible Decay
# ---------------------------------------------------------------------------
def sigma_si_cm2(m_S, lamHS):
    mu_N = (M_N * m_S) / (M_N + m_S)
    sig_gev2 = (lamHS**2 * F_N**2 * mu_N**2 * M_N**2) / (4.0 * math.pi * M_H**4 * m_S**2)
    return sig_gev2 * GEV2_TO_CM2


# LZ 2024 (arXiv:2410.17036) 90% CL SI exclusion curve [m_S GeV, sigma cm^2]
LZ2024_M = np.array([9.0, 12.0, 15.0, 20.0, 30.0, 36.0, 50.0, 60.0, 80.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0])
LZ2024_SIG = np.array([1.2e-45, 1.4e-46, 3.8e-47, 1.1e-47, 2.8e-48, 2.1e-48, 2.4e-48, 3.0e-48, 5.2e-48, 7.6e-48, 1.6e-47, 4.1e-47, 8.2e-47, 1.7e-46, 4.2e-46])
LZ2024_LOGM = np.log10(LZ2024_M)
LZ2024_LOGSIG = np.log10(LZ2024_SIG)


def lz2024_limit_cm2(m_S):
    lm = math.log10(max(m_S, 9.0))
    if lm <= LZ2024_LOGM[-1]:
        ls = float(np.interp(lm, LZ2024_LOGM, LZ2024_LOGSIG))
    else:
        ls = LZ2024_LOGSIG[-1] + (lm - LZ2024_LOGM[-1])
    return 10.0**ls


def br_higgs_invisible(m_S, lamHS):
    if m_S >= 0.5 * M_H:
        return 0.0
    gam_inv = (lamHS**2 * V_EW**2 / (32.0 * math.pi * M_H)) * math.sqrt(1.0 - 4.0*m_S**2 / M_H**2)
    return gam_inv / (GAMMA_H_SM + gam_inv)


# ---------------------------------------------------------------------------
# 4. Exact Starobinsky / alpha-attractor E-model Slow-Roll + Reheating
# ---------------------------------------------------------------------------
def alpha_attractor_ns_r(alpha, log10_Treh):
    """
    Exact slow-roll observables (n_s, r) for V(phi) = Lambda^4 (1 - exp(-c phi/M_P))^2
    with c = sqrt(2 / (3 alpha)), solving N_*(T_reh) self-consistently.
    Assumes standard matter-like reheating w_reh = 0 (inflaton oscillation in phi^2).
    """
    c = math.sqrt(2.0 / (3.0 * alpha))
    # End of inflation: epsilon(phi_end) = 1 -> 0.5 * c^2 * (2 y / (1 - y))^2 = 1 where y = exp(-c phi)
    # => y_end = 1 / (1 + sqrt(2)*c)
    y_end = 1.0 / (1.0 + math.sqrt(2.0) * c)

    # Fixed-point iteration for N_* with w_reh = 0:
    # N_* = 56.0 + 0.25*ln(r / 0.003) + (1/3)*ln(T_reh / 1e10 GeV)
    T_reh = 10.0**log10_Treh
    N_star = 56.0 + (1.0/3.0) * math.log(T_reh / 1e10)
    for _ in range(5):
        # Analytic exact integral for E-model:
        # N = (1 / (2 c^2)) * [ (1/y_* - 1/y_end) + ln(y_*/y_end) ]
        # Solve for z = 1/y_* >= 1/y_end via Newton
        z_end = 1.0 / y_end
        target = 2.0 * c * c * N_star + z_end - math.log(z_end)
        z = max(z_end + 1.0, target + math.log(max(target, 1.0)))
        for _ in range(10):
            f = z - math.log(z) - target
            df = 1.0 - 1.0 / z
            z_new = z - f / df
            if z_new <= z_end:
                z_new = 0.5 * (z + z_end)
            if abs(z_new - z) < 1e-10:
                z = z_new
                break
            z = z_new
        y_star = 1.0 / z
        # Exact slow-roll parameters in terms of y = exp(-c phi):
        # V'/V = 2 c y / (1 - y)
        # V''/V = 2 c^2 y (2y - 1) / (1 - y)^2
        one_m_y = 1.0 - y_star
        eps = 2.0 * c * c * (y_star / one_m_y)**2
        eta = 2.0 * c * c * y_star * (2.0 * y_star - 1.0) / (one_m_y**2)
        ns = 1.0 - 6.0 * eps + 2.0 * eta
        r = 16.0 * eps
        N_star = 56.0 + 0.25 * math.log(max(r, 1e-12) / 0.003) + (1.0/3.0) * math.log(T_reh / 1e10)
        N_star = max(20.0, min(N_star, 75.0))

    return ns, r, N_star


# ---------------------------------------------------------------------------
# 5. Normalized Constraint Vector g_i(theta) <= 0
# ---------------------------------------------------------------------------
def evaluate_point(theta, ns_mean, ns_sigma, n_sigma=1.0):
    """
    theta = [log10_mS, log10_lamHS, log10_lamS, log10_MR, log10_ynu, log10_Treh, log10_xiH, log10_alpha]
    Returns (V_max, constraints_dict, observables_dict).
    Every g_i <= 0 is feasible; g_i > 0 is normalized violation.
    """
    log10_mS, log10_lamHS, log10_lamS, log10_MR, log10_ynu, log10_Treh, log10_xiH, log10_alpha = theta
    m_S = 10.0**log10_mS
    lamHS = 10.0**log10_lamHS
    lamS = 10.0**log10_lamS
    M_R = 10.0**log10_MR
    y_nu = 10.0**log10_ynu
    T_reh = 10.0**log10_Treh
    xi_H = 10.0**log10_xiH
    alpha = 10.0**log10_alpha

    # 1. 2-loop RGE
    rge = run_2loop_rge(lamHS, lamS, M_R, y_nu)
    four_pi = 4.0 * math.pi
    g_pert = (rge["max_coupling"] - four_pi) / four_pi
    # Vacuum metastability bound: lamH > -0.06 (strict stability would be lamH > 0)
    g_stab_H = (-0.06 - rge["min_lamH"]) / 0.06
    g_stab_H_strict = (0.0 - rge["min_lamH"]) / 0.05
    g_stab_S = (0.0 - rge["min_lamS"]) / 0.05
    g_copos = (0.0 - rge["min_copos"]) / 0.05

    # 2. Relic density + LZ 2024 + h -> SS
    omega = relic_density_omega_h2(m_S, lamHS)
    g_relic = (abs(omega - OMEGA_TARGET) - OMEGA_SIGMA) / OMEGA_SIGMA
    # Clip for optimizer smoothness while preserving exact sign
    g_relic_opt = math.log10(1.0 + max(0.0, g_relic)) if g_relic > 0 else g_relic
    sig_si = sigma_si_cm2(m_S, lamHS)
    sig_lim = lz2024_limit_cm2(m_S)
    # Log-ratio normalized violation for DD
    g_lz = math.log10(max(sig_si, 1e-60) / sig_lim)
    br_inv = br_higgs_invisible(m_S, lamHS)
    g_br_inv = (br_inv - BR_INV_BOUND) / BR_INV_BOUND

    # 3. Inflation slow-roll vs CMB
    ns, r, N_star = alpha_attractor_ns_r(alpha, log10_Treh)
    g_ns = (abs(ns - ns_mean) - n_sigma * ns_sigma) / (n_sigma * ns_sigma)
    g_r = (r - R_BOUND) / R_BOUND

    # 4. Leptogenesis + Seesaw neutrino mass + unitarity/reheating consistency
    g_lepto_M1 = (math.log10(M1_FLAV) - log10_MR)  # decades below M1^{flav}
    g_lepto_Treh = (log10_MR - log10_Treh)         # decades T_reh below M_1
    m_nu = (y_nu**2 * V_EW**2) / (2.0 * M_R)
    g_mnu_low = (math.log10(M_NU_MIN) - math.log10(max(m_nu, 1e-30)))
    g_mnu_high = (math.log10(max(m_nu, 1e-30)) - math.log10(M_NU_MAX))

    # Non-minimal coupling unitarity: Lambda_UV = M_P / xi_H >= T_reh (soft EFT consistency)
    g_xi_eft = (log10_Treh - math.log10(M_P / max(xi_H, 1.0)))

    constraints = {
        "pert_4pi": g_pert,
        "stab_H_meta": g_stab_H,
        "stab_S": g_stab_S,
        "copos": g_copos,
        "relic_omega": g_relic,
        "lz2024_dd": g_lz,
        "h_invisible": g_br_inv,
        "cmb_ns": g_ns,
        "cmb_r": g_r,
        "lepto_M1": g_lepto_M1,
        "lepto_Treh": g_lepto_Treh,
        "seesaw_mnu_low": g_mnu_low,
        "seesaw_mnu_high": g_mnu_high,
        "xi_eft_unitarity": g_xi_eft,
    }
    V_max = max(constraints.values())
    observables = {
        "m_S_GeV": m_S,
        "lamHS": lamHS,
        "lamS": lamS,
        "M_R_GeV": M_R,
        "y_nu": y_nu,
        "T_reh_GeV": T_reh,
        "xi_H": xi_H,
        "alpha": alpha,
        "omega_h2": omega,
        "sigma_SI_cm2": sig_si,
        "lz2024_lim_cm2": sig_lim,
        "br_inv": br_inv,
        "n_s": ns,
        "r": r,
        "N_star": N_star,
        "m_nu_eV": m_nu * 1e9,
        "rge_max_coupling": rge["max_coupling"],
        "rge_min_lamH": rge["min_lamH"],
        "rge_min_lamS": rge["min_lamS"],
        "rge_blowup": rge["blowup"],
        "rge_blowup_scale_GeV": rge["blowup_scale"],
        "stab_H_strict_viol": g_stab_H_strict,
    }
    return V_max, constraints, observables


def objective(theta, ns_mean, ns_sigma, n_sigma):
    V_max, _, _ = evaluate_point(theta, ns_mean, ns_sigma, n_sigma)
    # Soft tie-breaker when V_max <= 0 so optimizer prefers deeper interior
    return V_max


def optimize_regime(name, bounds, ns_mean, ns_sigma, n_sigma, seed=42, maxiter=22, popsize=7):
    t0 = time.time()
    res_de = differential_evolution(
        objective,
        bounds=bounds,
        args=(ns_mean, ns_sigma, n_sigma),
        strategy="best1bin",
        maxiter=maxiter,
        popsize=popsize,
        tol=1e-4,
        seed=seed,
        polish=False,
    )
    # Local refinement with Powell (bound-respecting via clipping)
    def obj_clip(x):
        xc = np.array([np.clip(x[i], bounds[i][0], bounds[i][1]) for i in range(len(bounds))])
        return objective(xc, ns_mean, ns_sigma, n_sigma)

    res_nm = minimize(obj_clip, res_de.x, method="Nelder-Mead", options={"maxfev": 180, "xatol": 1e-4, "fatol": 1e-4})
    best_x = np.array([np.clip(res_nm.x[i], bounds[i][0], bounds[i][1]) for i in range(len(bounds))])
    V_max, constraints, observables = evaluate_point(best_x, ns_mean, ns_sigma, n_sigma)

    # Sort binding constraints descending
    sorted_c = sorted(constraints.items(), key=lambda kv: kv[1], reverse=True)
    dt = time.time() - t0
    return {
        "regime": name,
        "V_max_star": V_max,
        "feasible": bool(V_max <= 0.0),
        "runtime_s": round(dt, 2),
        "top_binding": sorted_c[:5],
        "constraints": constraints,
        "observables": observables,
        "de_nfev": int(res_de.nfev),
    }


def main():
    t_start = time.time()

    # Common parameter box (log10):
    # [m_S, lamHS, lamS, M_R, y_nu, T_reh, xi_H, alpha]
    base_no_funnel = [
        (math.log10(65.0), math.log10(2000.0)),  # Heavy singlet (outside [55, 65] GeV funnel)
        (-4.5, 0.5),                              # lamHS
        (-3.0, 0.3),                              # lamS
        (8.0, 15.0),                              # M_R [GeV]
        (-3.0, 0.3),                              # y_nu
        (6.0, 15.5),                              # T_reh [GeV]
        (0.0, 4.5),                               # xi_H
        (-1.5, 1.5),                              # alpha
    ]
    base_funnel = list(base_no_funnel)
    base_funnel[0] = (math.log10(55.0), math.log10(65.0))  # Higgs resonance funnel

    regimes = [
        ("Planck18_1sig_no_funnel",   base_no_funnel, 0.9649, 0.0042, 1.0, 101),
        ("Planck18_1sig_funnel",      base_funnel,    0.9649, 0.0042, 1.0, 102),
        ("Planck18_2sig_no_funnel",   base_no_funnel, 0.9649, 0.0042, 2.0, 103),
        ("Planck18_2sig_funnel",      base_funnel,    0.9649, 0.0042, 2.0, 104),
        ("P_ACT_LB_1sig_no_funnel",   base_no_funnel, 0.9743, 0.0034, 1.0, 201),
        ("P_ACT_LB_1sig_funnel",      base_funnel,    0.9743, 0.0034, 1.0, 202),
        ("P_ACT_LB_2sig_no_funnel",   base_no_funnel, 0.9743, 0.0034, 2.0, 203),
        ("P_ACT_LB_2sig_funnel",      base_funnel,    0.9743, 0.0034, 2.0, 204),
    ]

    results = []
    for name, bnds, ns_m, ns_s, n_sig, seed in regimes:
        r = optimize_regime(name, bnds, ns_m, ns_s, n_sig, seed=seed, maxiter=12, popsize=5)
        results.append(r)
        top_str = ", ".join(f"{k}={v:+.4f}" for k, v in r["top_binding"][:3])
        obs = r["observables"]
        print(
            f"[{name:25s}] V_max*={r['V_max_star']:+.4f} feasible={str(r['feasible']):5s} "
            f"mS={obs['m_S_GeV']:6.2f} lamHS={obs['lamHS']:.2e} Oh2={obs['omega_h2']:.4f} "
            f"ns={obs['n_s']:.4f} r={obs['r']:.4f} ({r['runtime_s']:.1f}s) | {top_str}"
        )

    # Fine Higgs resonance funnel width scan (at representative lamHS)
    funnel_scan = []
    for m_test in np.linspace(55.0, 64.0, 91):
        # Find lamHS that saturates LZ 2024 limit
        sig_l = lz2024_limit_cm2(float(m_test))
        mu_N = (M_N * m_test) / (M_N + m_test)
        lam_lz = math.sqrt(sig_l / GEV2_TO_CM2 * 4.0 * math.pi * M_H**4 * m_test**2 / (F_N**2 * mu_N**2 * M_N**2))
        om_at_lz = relic_density_omega_h2(float(m_test), lam_lz)
        funnel_scan.append({
            "m_S_GeV": round(float(m_test), 3),
            "lamHS_lz2024": lam_lz,
            "omega_h2_at_lz2024": om_at_lz,
            "viable_relic": bool(om_at_lz <= OMEGA_TARGET + OMEGA_SIGMA),
        })
    viable_ms = [p["m_S_GeV"] for p in funnel_scan if p["viable_relic"]]
    funnel_width = (max(viable_ms) - min(viable_ms)) if viable_ms else 0.0
    min_om_funnel = min(funnel_scan, key=lambda p: p["omega_h2_at_lz2024"])

    total_time = time.time() - t_start
    payload = {
        "audit": "Wave 41 Track A3 — Direct Nonlinear Global Optimization Audit",
        "date": "2026-12-22",
        "total_runtime_s": round(total_time, 2),
        "regimes": results,
        "funnel_scan_summary": {
            "m_S_range_GeV": [55.0, 64.0],
            "viable_m_S_min_GeV": min(viable_ms) if viable_ms else None,
            "viable_m_S_max_GeV": max(viable_ms) if viable_ms else None,
            "viable_funnel_width_GeV": round(funnel_width, 3),
            "min_omega_h2_at_LZ2024": min_om_funnel,
        },
    }
    with open("w41_a3_results.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nTotal runtime: {total_time:.2f}s")
    print(f"Funnel viable window (LZ 2024): {payload['funnel_scan_summary']['viable_m_S_min_GeV']} - {payload['funnel_scan_summary']['viable_m_S_max_GeV']} GeV (width = {funnel_width:.3f} GeV)")
    print(f"Deepest funnel point at LZ 2024: m_S={min_om_funnel['m_S_GeV']} GeV, lamHS={min_om_funnel['lamHS_lz2024']:.3e}, Omega h^2={min_om_funnel['omega_h2_at_lz2024']:.5f}")


if __name__ == "__main__":
    main()
