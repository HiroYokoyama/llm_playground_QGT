#!/usr/bin/env python3
"""
Wave 37 Track A1: Full Production Scan
Exact Higgs-Resonance Funnel (M_phi in [50, 75] GeV) in Unbroken-Z2 S_W35:
  1. Exact Gondolo-Gelmini <sigma v>(T) with arctan Breit-Wigner pole resolution
  2. Exact Boltzmann ODE solver for Omega_phi h^2
  3. ATLAS/CMS 2024 BR(H->inv) < 0.107 (plus HL-LHC 0.025, FCC-ee 0.003)
  4. LZ 2024 & DARWIN spin-independent direct detection (both raw and relic-rescaled)
  5. Exact 2-loop SM + real-singlet RGE EW vacuum stability to M_P = 1.22e19 GeV
"""

import csv
import json
import math
import numpy as np
from scipy import integrate, optimize, special

# ==============================================================================
# 1. PHYSICAL CONSTANTS & PDG 2024 INPUTS
# ==============================================================================
V_EW = 246.21965        # GeV
G_F = 1.1663788e-5      # GeV^-2
M_H = 125.20            # GeV (PDG 2024)
M_H_ERR = 0.11          # GeV
M_T = 172.57            # GeV (PDG 2024 pole mass)
M_T_ERR = 0.29          # GeV
M_Z = 91.1876           # GeV
M_W = 80.3692           # GeV
ALPHA_S_MZ = 0.1180     # PDG 2024
ALPHA_S_ERR = 0.0009
M_PL = 1.2209e19        # Planck mass (GeV)

GAMMA_H_SM_REF = 4.07e-3  # GeV (4.07 MeV)

M_B_MB = 4.18           # GeV MS-bar m_b(m_b)
M_C_MC = 1.27           # GeV MS-bar m_c(m_c)
M_TAU = 1.77686         # GeV pole mass
M_N = 0.93892           # GeV average nucleon mass
F_N = 0.30              # Higgs-nucleon coupling (central; uncertainty 0.26-0.33)
GEV2_TO_CM2 = 3.8937937e-28

OMEGA_DM_TARGET = 0.120

BR_INV_LHC2024 = 0.107
BR_INV_HLLHC = 0.025
BR_INV_FCCEE = 0.003

# ==============================================================================
# 2. DIRECT DETECTION LIMITS (LZ 2024 90% C.L. & DARWIN projected, cm^2)
# ==============================================================================
# Standard digitized LZ 2024 (arXiv:2410.17036, 4.2 t-yr) & DARWIN sensitivity curves
_DD_MASS = np.array([40.0, 50.0, 55.0, 60.0, 62.5, 65.0, 70.0, 75.0, 80.0, 100.0])
_LZ24_CM2 = np.array([2.2e-48, 2.4e-48, 2.6e-48, 2.8e-48, 3.0e-48, 3.1e-48, 3.4e-48, 3.7e-48, 4.0e-48, 5.2e-48])
_DARWIN_CM2 = np.array([2.3e-49, 2.5e-49, 2.7e-49, 2.8e-49, 3.0e-49, 3.1e-49, 3.5e-49, 3.9e-49, 4.2e-49, 5.5e-49])

def lz24_limit_cm2(M_phi):
    return float(np.exp(np.interp(M_phi, _DD_MASS, np.log(_LZ24_CM2))))

def darwin_limit_cm2(M_phi):
    return float(np.exp(np.interp(M_phi, _DD_MASS, np.log(_DARWIN_CM2))))

# ==============================================================================
# 3. RUNNING SM HIGGS WIDTH & OBSERVABLES
# ==============================================================================
def alpha_s_run(mu, alpha_s_mz=ALPHA_S_MZ, nf=5):
    b0 = (33.0 - 2.0 * nf) / (12.0 * math.pi)
    b1 = (153.0 - 19.0 * nf) / (24.0 * math.pi**2)
    t = math.log((mu / M_Z)**2)
    a0 = alpha_s_mz
    a = a0 / (1.0 + b0 * a0 * t)
    for _ in range(5):
        f = 1.0 / a - 1.0 / a0 - b0 * t - (b1 / b0) * math.log(
            (a * (b0 + b1 * a0)) / (a0 * (b0 + b1 * a))
        )
        df = -1.0 / (a * a) - (b1 / b0) * (1.0 / a - b1 / (b0 + b1 * a))
        a -= f / df
    return a

def m_q_run(mu, mq_mq, scale0, nf=5):
    a0 = alpha_s_run(scale0, nf=nf) / math.pi
    a = alpha_s_run(mu, nf=nf) / math.pi
    g0 = 12.0 / (33.0 - 2.0 * nf)
    c_fn = lambda x: (x**g0) * (1.0 + 1.17549 * x + 1.50071 * x**2)
    return mq_mq * (c_fn(a) / c_fn(a0))

def _f_loop(tau):
    if tau <= 1.0:
        return (math.asin(math.sqrt(tau)))**2
    rt = math.sqrt(1.0 - 1.0 / tau)
    val = math.log((1.0 + rt) / (1.0 - rt)) - 1j * math.pi
    return -0.25 * val**2

def _A_half(tau):
    return 2.0 * (tau + (tau - 1.0) * _f_loop(tau)) / (tau**2)

def _A_one(tau):
    return -(2.0 * tau**2 + 3.0 * tau + 3.0 * (2.0 * tau - 1.0) * _f_loop(tau)) / (tau**2)

def _RT_VV(x):
    if x <= 0.25:
        return 0.0
    d1 = 3.0 * (1.0 - 8.0 * x + 20.0 * x**2) / math.sqrt(4.0 * x - 1.0)
    d2 = math.acos((3.0 * x - 1.0) / (2.0 * x**1.5))
    d3 = -((1.0 - x) / (2.0 * x)) * (2.0 - 13.0 * x + 47.0 * x**2)
    d4 = -1.5 * (1.0 - 6.0 * x + 4.0 * x**2) * math.log(x)
    return d1 * d2 + d3 + d4

def gamma_sm_raw_channels(sqrt_s):
    s = sqrt_s**2
    as_mu = alpha_s_run(sqrt_s, nf=5)
    ap = as_mu / math.pi
    delta_qcd = 5.667 * ap + (35.94 - 1.36 * 5) * ap**2

    mb = m_q_run(sqrt_s, M_B_MB, M_B_MB, nf=5)
    g_bb = 0.0
    if sqrt_s > 2.0 * mb:
        beta = math.sqrt(1.0 - 4.0 * mb**2 / s)
        g_bb = (3.0 * G_F * sqrt_s * mb**2 / (4.0 * math.sqrt(2.0) * math.pi)) * beta**3 * (1.0 + delta_qcd)

    mc = m_q_run(sqrt_s, M_C_MC, M_C_MC, nf=5)
    g_cc = 0.0
    if sqrt_s > 2.0 * mc:
        beta = math.sqrt(1.0 - 4.0 * mc**2 / s)
        g_cc = (3.0 * G_F * sqrt_s * mc**2 / (4.0 * math.sqrt(2.0) * math.pi)) * beta**3 * (1.0 + delta_qcd)

    g_tau = 0.0
    if sqrt_s > 2.0 * M_TAU:
        beta = math.sqrt(1.0 - 4.0 * M_TAU**2 / s)
        g_tau = (G_F * sqrt_s * M_TAU**2 / (4.0 * math.sqrt(2.0) * math.pi)) * beta**3

    k_gg = 1.0 + (95.0 / 4.0 - 7.0 / 6.0 * 5.0) * ap
    amp_gg = 0.75 * (_A_half(s / (4.0 * M_T**2)) + _A_half(s / (4.0 * mb**2)) + _A_half(s / (4.0 * mc**2)))
    g_gg = (G_F * as_mu**2 * sqrt_s**3 / (36.0 * math.sqrt(2.0) * math.pi**3)) * (abs(amp_gg)**2) * k_gg

    xw = M_W**2 / s
    if sqrt_s < 2.0 * M_W:
        g_ww = (3.0 * G_F**2 * M_W**4 * sqrt_s / (16.0 * math.pi**3)) * _RT_VV(xw)
    else:
        beta_w = math.sqrt(1.0 - 4.0 * xw)
        g_ww = (G_F * sqrt_s**3 / (8.0 * math.sqrt(2.0) * math.pi)) * beta_w * (1.0 - 4.0 * xw + 12.0 * xw**2)

    xz = M_Z**2 / s
    sin2w = 1.0 - (M_W / M_Z)**2
    delta_z = 7.0 / 12.0 - 10.0 / 9.0 * sin2w + 40.0 / 27.0 * sin2w**2
    if sqrt_s < 2.0 * M_Z:
        g_zz = (3.0 * G_F**2 * M_Z**4 * sqrt_s / (16.0 * math.pi**3)) * delta_z * _RT_VV(xz)
    else:
        beta_z = math.sqrt(1.0 - 4.0 * xz)
        g_zz = (G_F * sqrt_s**3 / (16.0 * math.sqrt(2.0) * math.pi)) * beta_z * (1.0 - 4.0 * xz + 12.0 * xz**2)

    alpha_em = 1.0 / 127.95
    amp_aa = (
        _A_one(s / (4.0 * M_W**2))
        + 3.0 * (2.0 / 3.0)**2 * _A_half(s / (4.0 * M_T**2))
        + 3.0 * (-1.0 / 3.0)**2 * _A_half(s / (4.0 * mb**2))
        + _A_half(s / (4.0 * M_TAU**2))
    )
    g_aa = (G_F * alpha_em**2 * sqrt_s**3 / (128.0 * math.sqrt(2.0) * math.pi**3)) * (abs(amp_aa)**2)

    g_sum = g_bb + g_cc + g_tau + g_gg + g_ww + g_zz + g_aa
    return {"bb": g_bb, "cc": g_cc, "tautau": g_tau, "gg": g_gg, "WW": g_ww, "ZZ": g_zz, "aa": g_aa, "total": g_sum}

_raw_mh = gamma_sm_raw_channels(M_H)
GAMMA_NORM = GAMMA_H_SM_REF / _raw_mh["total"]
_s_grid = np.linspace(80.0, 500.0, 841)
_g_grid = np.array([gamma_sm_raw_channels(x)["total"] * GAMMA_NORM for x in _s_grid])

def gamma_sm_total(sqrt_s):
    if 80.0 <= sqrt_s <= 500.0:
        return float(np.interp(sqrt_s, _s_grid, _g_grid))
    return gamma_sm_raw_channels(sqrt_s)["total"] * GAMMA_NORM

def gamma_inv(M_phi, lam, sqrt_s=M_H):
    if sqrt_s <= 2.0 * M_phi:
        return 0.0
    return (lam**2 * V_EW**2 / (32.0 * math.pi * sqrt_s)) * math.sqrt(1.0 - 4.0 * M_phi**2 / sqrt_s**2)

def br_inv(M_phi, lam):
    g_i = gamma_inv(M_phi, lam, M_H)
    return g_i / (GAMMA_H_SM_REF + g_i)

def max_lam_br_inv(M_phi, br_max):
    """Exact max lambda_{H phi}^{canon} allowed by BR(H -> phi phi) < br_max."""
    if M_phi >= M_H / 2.0:
        return float("inf")
    g_inv_max = (br_max / (1.0 - br_max)) * GAMMA_H_SM_REF
    beta = math.sqrt(1.0 - 4.0 * M_phi**2 / M_H**2)
    return math.sqrt(g_inv_max * 32.0 * math.pi * M_H / (V_EW**2 * beta))

def sigma_si_cm2(M_phi, lam, f_N=F_N):
    mu_N = (M_phi * M_N) / (M_phi + M_N)
    sig_gev2 = (lam**2 * f_N**2 / (4.0 * math.pi)) * (mu_N**2 * M_N**2) / (M_H**4 * M_phi**2)
    return sig_gev2 * GEV2_TO_CM2

def max_lam_dd_raw(M_phi, sig_lim_cm2, f_N=F_N):
    """Max lambda_{H phi} allowed by raw sigma_SI < sig_lim_cm2 (assuming 100% DM)."""
    return math.sqrt(sig_lim_cm2 / sigma_si_cm2(M_phi, 1.0, f_N=f_N))

# ==============================================================================
# 4. EXACT GONDOLO-GELMINI <sigma v>(x) WITH TAN(THETA) POLE TRANSFORMATION
# ==============================================================================
def therm_avg_sv(x, M_phi, lam):
    """
    Exact Gondolo-Gelmini thermal average <sigma v>(x) in GeV^-2, x = M_phi / T.
    Uses exact Breit-Wigner variable transformation:
        s - M_H^2 = M_H * Gamma_pole * tan(theta)
    so ds / ((s - M_H^2)^2 + M_H^2 Gamma_pole^2) = d(theta) / (M_H * Gamma_pole),
    making the integrand completely smooth across the 4.07 MeV Higgs pole!
    """
    s_min = 4.0 * M_phi**2
    # Upper cutoff in sqrt(s) where exp(-(sqrt_s/M_phi - 2)*x) < 1e-18
    sqrt_s_max = M_phi * (2.0 + min(42.0 / x, 2.0))
    s_max = sqrt_s_max**2

    g_pole = GAMMA_H_SM_REF + gamma_inv(M_phi, lam, M_H)
    mg = M_H * g_pole

    theta_min = math.atan((s_min - M_H**2) / mg)
    theta_max = math.atan((s_max - M_H**2) / mg)

    kve2_sq = float(special.kve(2, x))**2
    prefactor = (x / (8.0 * M_phi**5 * kve2_sq)) * (lam**2 * V_EW**2 / mg)

    def integrand_theta(theta):
        s = M_H**2 + mg * math.tan(theta)
        if s <= s_min:
            return 0.0
        sqrt_s = math.sqrt(s)
        exp_arg = -(sqrt_s / M_phi - 2.0) * x
        if exp_arg < -500.0:
            return 0.0
        g_sm = gamma_sm_total(sqrt_s)
        g_tot = g_sm + gamma_inv(M_phi, lam, sqrt_s)
        # Correction factor if Gamma_tot(sqrt_s) differs from Gamma_pole away from pole
        bw_corr = (1.0 + (s - M_H**2)**2 / mg**2) / (((s - M_H**2)**2 + (M_H * g_tot)**2) / mg**2)
        k1_ratio = math.exp(exp_arg) * float(special.kve(1, sqrt_s / M_phi * x))
        return math.sqrt(s * (s - s_min)) * g_sm * bw_corr * k1_ratio

    # Even with tan(theta), if M_phi < M_H/2, the thermal tail peak and pole peak are separated
    # Add breakpoints at theta=0 (exact pole) and thermal peak theta_th
    s_th = s_min * (1.0 + 1.5 / x)
    theta_th = math.atan((s_th - M_H**2) / mg)
    pts = [p for p in [0.0, theta_th] if theta_min < p < theta_max]
    val, _ = integrate.quad(
        integrand_theta, theta_min, theta_max,
        points=pts if pts else None,
        epsabs=0.0, epsrel=1e-5, limit=80
    )
    return prefactor * val

# ==============================================================================
# 5. EXACT BOLTZMANN ODE SOLVER
# ==============================================================================
_T_GRID = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0])
_G_STAR = np.array([10.75, 15.0, 32.0, 62.0, 72.0, 78.5, 81.0, 83.0, 85.0, 86.25, 86.25, 92.0, 100.0, 106.75])

def g_star_s(T):
    return float(np.interp(T, _T_GRID, _G_STAR))

_SV_UNIT_CACHE = {}

def solve_omega_h2(M_phi, lam, x_start=10.0, x_end=250.0):
    """
    Solve d(ln Y)/dx = - C(x) * Y * (1 - (Yeq/Y)^2) stably in log space.
    Uses x_grid tabulation for smooth, rapid <sigma v>(x) evaluation.
    Caches exact unit-coupling <sigma v>(x)/lam^2 whenever gamma_inv(M_H) < 1e-4 * Gamma_SM
    (or M_phi >= M_H/2, where gamma_inv(M_H) = 0 identically).
    """
    def ln_y_eq(x):
        T = M_phi / x
        gs = g_star_s(T)
        return math.log((45.0 / (4.0 * math.pi**4)) * (1.0 / gs) * (x**2) * float(special.kve(2, x))) - x

    x_grid = np.geomspace(x_start, x_end, 20)
    log_x = np.log(x_grid)

    # Exact scaling when M_phi >= M_H/2 and gamma_inv is negligible in the Boltzmann window
    g_i_mh = gamma_inv(M_phi, lam, M_H)
    use_cache = (g_i_mh < 1e-4 * GAMMA_H_SM_REF) and (lam < 0.02 or M_phi >= M_H / 2.0)
    key = round(float(M_phi), 6)
    if use_cache:
        if key not in _SV_UNIT_CACHE:
            lam_ref = 1e-4
            _SV_UNIT_CACHE[key] = np.maximum(
                np.array([therm_avg_sv(xv, M_phi, lam_ref) / (lam_ref**2) for xv in x_grid]),
                1e-50
            )
        sv_grid = _SV_UNIT_CACHE[key] * (lam**2)
    else:
        sv_grid = np.maximum(np.array([therm_avg_sv(xv, M_phi, lam) for xv in x_grid]), 1e-50)
    log_sv = np.log(sv_grid)

    pref = math.sqrt(math.pi / 45.0) * M_PL * M_phi

    def rhs(x, u):
        lnY = u[0]
        T = M_phi / x
        gs = g_star_s(T)
        sv = math.exp(float(np.interp(math.log(x), log_x, log_sv)))
        C = pref * math.sqrt(gs) / (x * x) * sv
        lnyeq = ln_y_eq(x)
        arg_eq = 2.0 * lnyeq - lnY
        term_eq = math.exp(arg_eq) if arg_eq > -700.0 else 0.0
        term_y = math.exp(lnY) if lnY > -700.0 else 0.0
        return [-C * (term_y - term_eq)]

    u0 = [ln_y_eq(x_start)]
    sol = integrate.solve_ivp(rhs, (x_start, x_end), u0, method="Radau", rtol=1e-5, atol=1e-8)
    Y_inf = math.exp(float(sol.y[0, -1]))
    omega_h2 = 2.742e8 * M_phi * Y_inf
    return omega_h2, Y_inf

def find_lam_for_relic(M_phi, target=OMEGA_DM_TARGET):
    """Find lambda_{H phi} in [1e-5, 0.50] giving Omega_phi h^2 = target."""
    lo, hi = 1e-5, 0.50
    om_lo, _ = solve_omega_h2(M_phi, lo)
    om_hi, _ = solve_omega_h2(M_phi, hi)
    if om_lo <= target:
        return lo
    if om_hi >= target:
        return None  # Cannot reach target even at lam = 0.50
    f = lambda log_lam: math.log(solve_omega_h2(M_phi, math.exp(log_lam))[0] / target)
    sol = optimize.brentq(f, math.log(lo), math.log(hi), xtol=1e-3)
    return float(math.exp(sol))

# ==============================================================================
# 6. EXACT 2-LOOP SM + REAL-SINGLET RGEs (EW STABILITY TO M_P)
# ==============================================================================
def sm_msbar_init(m_t=M_T, m_h=M_H, alpha_s=ALPHA_S_MZ):
    dt = m_t - 173.10
    dh = m_h - 125.15
    da = (alpha_s - 0.1184) / 0.0007
    g3 = 1.1666 + 0.00314 * da - 0.00046 * dt
    g2 = 0.64822 + 0.00004 * dt
    g1 = math.sqrt(5.0 / 3.0) * (0.35761 + 0.00011 * dt)
    yt = 0.93558 + 0.00550 * dt - 0.00042 * da - 0.00042 * dh
    lam_h = 0.12711 + 0.00206 * dh - 0.00004 * dt
    return g1, g2, g3, yt, lam_h

def rge_rhs(t, y):
    g1, g2, g3, yt, lh, lhp, lp = y
    pi16 = 1.0 / (16.0 * math.pi**2)
    pi16_2 = pi16 * pi16
    g12, g22, g32, yt2 = g1*g1, g2*g2, g3*g3, yt*yt

    bg1_1 = (41.0 / 10.0) * g1**3
    bg2_1 = (-19.0 / 6.0) * g2**3
    bg3_1 = -7.0 * g3**3

    bg1_2 = g1**3 * (199.0/50.0*g12 + 27.0/10.0*g22 + 44.0/5.0*g32 - 17.0/10.0*yt2)
    bg2_2 = g2**3 * (9.0/10.0*g12 + 35.0/6.0*g22 + 12.0*g32 - 3.0/2.0*yt2)
    bg3_2 = g3**3 * (11.0/10.0*g12 + 9.0/2.0*g22 - 26.0*g32 - 2.0*yt2)

    byt_1 = yt * (9.0/2.0*yt2 - 17.0/20.0*g12 - 9.0/4.0*g22 - 8.0*g32)
    byt_2 = yt * (
        -12.0*yt2**2
        + yt2*(393.0/80.0*g12 + 225.0/16.0*g22 + 36.0*g32 - 12.0*lh)
        + 6.0*lh**2 + 1187.0/600.0*g12**2 - 23.0/4.0*g22**2 - 108.0*g32**2
        - 9.0/20.0*g12*g22 + 19.0/15.0*g12*g32 + 9.0*g22*g32 + 0.25*lhp**2
    )

    blh_1 = (
        24.0*lh**2 + 12.0*lh*yt2 - 6.0*yt2**2 - 9.0/5.0*lh*g12 - 9.0*lh*g22
        + 27.0/200.0*g12**2 + 9.0/20.0*g12*g22 + 9.0/8.0*g22**2 + 0.5*lhp**2
    )
    blh_2 = (
        -312.0*lh**3 - 144.0*lh**2*yt2 - 3.0*lh*yt2**2 + 30.0*yt2**3
        + lh**2*(108.0/5.0*g12 + 108.0*g22)
        + lh*(1887.0/200.0*g12**2 + 117.0/20.0*g12*g22 - 73.0/8.0*g22**2)
        + lh*yt2*(17.0/2.0*g12 + 45.0/2.0*g22 + 80.0*g32)
        - 32.0*g32*yt2**2 - 8.0/5.0*g12*yt2**2
        - 3411.0/2000.0*g12**3 - 1677.0/400.0*g12**2*g22 - 289.0/80.0*g12*g22**2 + 305.0/16.0*g22**3
        - 171.0/100.0*g12**2*yt2 + 63.0/10.0*g12*g22*yt2 - 9.0/4.0*g22**2*yt2
        - 5.0*lh*lhp**2 - 2.0*lhp**3
    )

    blhp_1 = lhp * (12.0*lh + 6.0*lp + 4.0*lhp + 6.0*yt2 - 9.0/10.0*g12 - 9.0/2.0*g22)
    blhp_2 = lhp * (
        -15.0*lh**2 - 15.0*lp**2 - 21.0/2.0*lhp**2
        - 36.0*lh*lhp - 18.0*lp*lhp - 36.0*lh*yt2 - 12.0*lhp*yt2 - 27.0/2.0*yt2**2
        + lhp*(3.0/5.0*g12 + 3.0*g22) + lh*(36.0/5.0*g12 + 36.0*g22)
        + yt2*(17.0/4.0*g12 + 45.0/4.0*g22 + 40.0*g32)
        + 1671.0/400.0*g12**2 + 9.0/8.0*g12*g22 - 145.0/16.0*g22**2
    )

    blp_1 = 18.0*lp**2 + 2.0*lhp**2
    blp_2 = -204.0*lp**3 - 20.0*lp*lhp**2 - 8.0*lhp**3 - 12.0*lhp**2*yt2 + lhp**2*(12.0/5.0*g12 + 12.0*g22)

    return [
        pi16*bg1_1 + pi16_2*bg1_2,
        pi16*bg2_1 + pi16_2*bg2_2,
        pi16*bg3_1 + pi16_2*bg3_2,
        pi16*byt_1 + pi16_2*byt_2,
        pi16*blh_1 + pi16_2*blh_2,
        pi16*blhp_1 + pi16_2*blhp_2,
        pi16*blp_1 + pi16_2*blp_2,
    ]

def check_stability(lhp0, lp0=0.0, m_t=M_T, m_h=M_H, alpha_s=ALPHA_S_MZ, mu_max=M_PL):
    g1, g2, g3, yt, lh = sm_msbar_init(m_t=m_t, m_h=m_h, alpha_s=alpha_s)
    t_max = math.log(mu_max / m_t)

    def landau_event(t, y):
        return 4.0 * math.pi - max(abs(y[4]), abs(y[5]), abs(y[6]))
    landau_event.terminal = True

    sol = integrate.solve_ivp(
        rge_rhs, (0.0, t_max), [g1, g2, g3, yt, lh, lhp0, lp0],
        method="RK45", rtol=1e-7, atol=1e-9, events=landau_event
    )
    lh_arr = sol.y[4]
    idx_min = int(np.argmin(lh_arr))
    hit_landau = bool(sol.t[-1] < t_max - 1e-3)
    return {
        "lhp0": lhp0,
        "lp0": lp0,
        "min_lambda_H": float(lh_arr[idx_min]),
        "mu_min_GeV": float(m_t * math.exp(sol.t[idx_min])),
        "max_coupling": float(max(np.max(np.abs(sol.y[4])), np.max(np.abs(sol.y[5])), np.max(np.abs(sol.y[6])))),
        "hit_landau": hit_landau,
        "mu_landau_GeV": float(m_t * math.exp(sol.t[-1])) if hit_landau else None,
        "stable": (float(lh_arr[idx_min]) >= 0.0) and (not hit_landau) and (float(np.min(sol.y[6])) >= 0.0),
    }

def min_lhp_for_stability(lp0, m_t, m_h, alpha_s):
    f = lambda lhp: check_stability(lhp, lp0=lp0, m_t=m_t, m_h=m_h, alpha_s=alpha_s)["min_lambda_H"]
    # Check if already stable at lhp=0
    if f(0.0) >= 0.0:
        return 0.0
    # Find bracket
    hi = 0.50
    while f(hi) < 0.0 and hi < 2.0:
        hi += 0.25
    if f(hi) < 0.0:
        return None
    return float(optimize.brentq(f, 0.0, hi, xtol=1e-4))

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print("=== Running Wave 37 Track A1 Full Numerical Scan ===")

    # 1. Exact 2-loop EW stability table across PDG 2024 inputs & lambda_phi(m_t)
    stab_configs = [
        ("PDG2024_central", M_T, M_H, ALPHA_S_MZ),
        ("PDG2024_mt+1sig", M_T + M_T_ERR, M_H, ALPHA_S_MZ),
        ("PDG2024_worst1sig", M_T + M_T_ERR, M_H - M_H_ERR, ALPHA_S_MZ - ALPHA_S_ERR),
        ("PDG2024_mt-1sig", M_T - M_T_ERR, M_H, ALPHA_S_MZ),
    ]
    stab_results = {}
    for name, mt_v, mh_v, as_v in stab_configs:
        stab_results[name] = {}
        for lp0 in [0.0, 0.05, 0.10, 0.20, 0.25, 0.30]:
            lhp_min = min_lhp_for_stability(lp0, mt_v, mh_v, as_v)
            if lhp_min is not None:
                info = check_stability(lhp_min, lp0=lp0, m_t=mt_v, m_h=mh_v, alpha_s=as_v)
                stab_results[name][f"lp0={lp0:.2f}"] = {
                    "min_lhp": round(lhp_min, 5),
                    "stable_no_landau": info["stable"],
                    "hit_landau": info["hit_landau"],
                    "max_coupling": round(info["max_coupling"], 4),
                    "mu_landau_GeV": info["mu_landau_GeV"],
                }

    # Reference thresholds for gap computation
    lhp_stab_cen_lp0 = stab_results["PDG2024_central"]["lp0=0.00"]["min_lhp"]
    lhp_stab_1s_lp0 = stab_results["PDG2024_mt+1sig"]["lp0=0.00"]["min_lhp"]
    lhp_stab_worst_lp0 = stab_results["PDG2024_worst1sig"]["lp0=0.00"]["min_lhp"]
    # Also find the absolute lowest perturbative min_lhp (largest lp0 without Landau pole < M_P)
    lp0_max_pert = 0.0
    lhp_stab_cen_min_all_lp = lhp_stab_cen_lp0
    for lp0 in np.linspace(0.0, 0.40, 41):
        val = min_lhp_for_stability(float(lp0), M_T, M_H, ALPHA_S_MZ)
        if val is None:
            continue
        info = check_stability(val, lp0=float(lp0), m_t=M_T, m_h=M_H, alpha_s=ALPHA_S_MZ)
        if info["stable"] and val < lhp_stab_cen_min_all_lp:
            lhp_stab_cen_min_all_lp = val
            lp0_max_pert = float(lp0)

    print(f"\n[2-loop Stability Thresholds, M_P = {M_PL:.2e} GeV]")
    print(f"  PDG2024 central (lp0=0.00): min lam_Hphi = {lhp_stab_cen_lp0:.4f}")
    print(f"  PDG2024 central (best pert lp0={lp0_max_pert:.2f}): min lam_Hphi = {lhp_stab_cen_min_all_lp:.4f}")
    print(f"  PDG2024 mt+1sig (lp0=0.00): min lam_Hphi = {lhp_stab_1s_lp0:.4f}")
    print(f"  PDG2024 worst1s (lp0=0.00): min lam_Hphi = {lhp_stab_worst_lp0:.4f}")
    print(f"  PDG2024 mt-1sig (lp0=0.00): min lam_Hphi = {stab_results['PDG2024_mt-1sig']['lp0=0.00']['min_lhp']:.4f}")

    # 2. 1D High-resolution mass scan across M_phi in [50, 75] GeV
    masses = sorted(set(
        list(np.linspace(50.0, 59.0, 10))
        + [59.5, 60.0, 60.5, 61.0, 61.5, 62.0, 62.2, 62.4, 62.5, 62.55, 62.6, 62.65, 62.7, 62.8, 63.0, 63.2, 63.5, 64.0, 64.5, 65.0]
        + list(np.linspace(66.0, 75.0, 10))
    ))

    funnel_rows = []
    for mp in masses:
        lam_rel = find_lam_for_relic(mp, OMEGA_DM_TARGET)
        lam_br_24 = max_lam_br_inv(mp, BR_INV_LHC2024)
        lam_br_hl = max_lam_br_inv(mp, BR_INV_HLLHC)
        lam_br_fcc = max_lam_br_inv(mp, BR_INV_FCCEE)
        lam_lz_raw = max_lam_dd_raw(mp, lz24_limit_cm2(mp))
        lam_dw_raw = max_lam_dd_raw(mp, darwin_limit_cm2(mp))

        # Check effective sigma_SI at the exact relic coupling (Omega=0.120)
        sig_lz = lz24_limit_cm2(mp)
        sig_dw = darwin_limit_cm2(mp)
        if lam_rel is not None:
            sig_at_rel = sigma_si_cm2(mp, lam_rel)
            br_at_rel = br_inv(mp, lam_rel)
            pass_rel_lz = sig_at_rel <= sig_lz
            pass_rel_dw = sig_at_rel <= sig_dw
            pass_rel_br24 = br_at_rel <= BR_INV_LHC2024
            pass_rel_brhl = br_at_rel <= BR_INV_HLLHC
            pass_rel_brfcc = br_at_rel <= BR_INV_FCCEE
        else:
            sig_at_rel = None
            br_at_rel = None
            pass_rel_lz = pass_rel_dw = pass_rel_br24 = pass_rel_brhl = pass_rel_brfcc = False

        # Check sigma_SI^{eff} at the 2-loop stability threshold lam = lhp_stab_cen_lp0
        om_stab, _ = solve_omega_h2(mp, lhp_stab_cen_lp0)
        sig_raw_stab = sigma_si_cm2(mp, lhp_stab_cen_lp0)
        sig_eff_stab = sig_raw_stab * min(1.0, om_stab / OMEGA_DM_TARGET)
        br_stab = br_inv(mp, lhp_stab_cen_lp0)
        pass_stab_om = om_stab <= OMEGA_DM_TARGET
        pass_stab_br24 = br_stab <= BR_INV_LHC2024
        pass_stab_lz_eff = sig_eff_stab <= sig_lz

        funnel_rows.append({
            "M_phi_GeV": round(mp, 3),
            "lam_relic_0120": lam_rel,
            "sig_SI_at_relic_cm2": sig_at_rel,
            "BR_inv_at_relic": br_at_rel,
            "lam_max_BR_LHC24": lam_br_24 if math.isfinite(lam_br_24) else None,
            "lam_max_BR_HLLHC": lam_br_hl if math.isfinite(lam_br_hl) else None,
            "lam_max_BR_FCCee": lam_br_fcc if math.isfinite(lam_br_fcc) else None,
            "lam_max_LZ24_raw": lam_lz_raw,
            "lam_max_DARWIN_raw": lam_dw_raw,
            "LZ24_lim_cm2": sig_lz,
            "DARWIN_lim_cm2": sig_dw,
            "pass_relic_LZ24": pass_rel_lz,
            "pass_relic_DARWIN": pass_rel_dw,
            "pass_relic_BR24": pass_rel_br24,
            "pass_relic_BR_HLLHC": pass_rel_brhl,
            "pass_relic_BR_FCCee": pass_rel_brfcc,
            "omega_at_stab_cen": om_stab,
            "BR_at_stab_cen": br_stab,
            "sig_SI_eff_at_stab_cen_cm2": sig_eff_stab,
            "ratio_sig_eff_stab_to_LZ24": sig_eff_stab / sig_lz,
            "pass_ALL_at_stab_cen": (pass_stab_om and pass_stab_br24 and pass_stab_lz_eff),
        })

    # Write 1D funnel scan CSV
    csv_1d = "/working_dir/c_7b23c73c2f3e09bd/w37_a1_funnel_scan.csv"
    with open(csv_1d, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(funnel_rows[0].keys()))
        writer.writeheader()
        writer.writerows(funnel_rows)

    # 3. 2D grid scan over M_phi in [50, 75] GeV x lam in [1e-4, 0.50]
    m_grid_2d = np.linspace(50.0, 75.0, 26)
    l_grid_2d = np.geomspace(1e-4, 0.50, 25)
    grid_rows = []
    n_pass_om_br_lz = 0
    n_pass_all_cen = 0
    n_pass_all_1s = 0
    max_lam_pass_om_br_lz = 0.0
    max_lam_pass_om_br_lz_point = None
    best_eff_ratio = float("inf")
    best_eff_point = None

    for mp in m_grid_2d:
        sig_lz = lz24_limit_cm2(mp)
        sig_dw = darwin_limit_cm2(mp)
        for lam in l_grid_2d:
            om, _ = solve_omega_h2(mp, lam)
            bi = br_inv(mp, lam)
            sig_raw = sigma_si_cm2(mp, lam)
            sig_eff = sig_raw * min(1.0, om / OMEGA_DM_TARGET)
            p_om = om <= OMEGA_DM_TARGET
            p_br = bi < BR_INV_LHC2024
            p_lz = sig_eff < sig_lz
            p_dw = sig_eff < sig_dw
            p_stab_cen = lam >= lhp_stab_cen_lp0
            p_stab_1s = lam >= lhp_stab_1s_lp0
            if p_om and p_br and p_lz:
                n_pass_om_br_lz += 1
                if lam > max_lam_pass_om_br_lz:
                    max_lam_pass_om_br_lz = float(lam)
                    max_lam_pass_om_br_lz_point = {"M_phi_GeV": float(mp), "lam": float(lam), "omega_h2": om, "sig_eff_cm2": sig_eff, "BR_inv": bi}
            if p_om and p_br and p_lz and p_stab_cen:
                n_pass_all_cen += 1
            if p_om and p_br and p_lz and p_stab_1s:
                n_pass_all_1s += 1
            if p_stab_cen and p_om and p_br:
                ratio = sig_eff / sig_lz
                if ratio < best_eff_ratio:
                    best_eff_ratio = ratio
                    best_eff_point = {"M_phi_GeV": float(mp), "lam": float(lam), "omega_h2": om, "sig_eff_cm2": sig_eff, "LZ24_lim_cm2": sig_lz, "ratio": ratio}

            grid_rows.append({
                "M_phi_GeV": round(float(mp), 3),
                "lam": float(lam),
                "omega_h2": om,
                "BR_inv": bi,
                "sig_SI_raw_cm2": sig_raw,
                "sig_SI_eff_cm2": sig_eff,
                "pass_omega": p_om,
                "pass_BR_LHC24": p_br,
                "pass_LZ24_eff": p_lz,
                "pass_DARWIN_eff": p_dw,
                "pass_stab_cen_lp0": p_stab_cen,
                "pass_stab_1s_lp0": p_stab_1s,
            })

    csv_2d = "/working_dir/c_7b23c73c2f3e09bd/w37_a1_2d_grid.csv"
    with open(csv_2d, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        writer.writeheader()
        writer.writerows(grid_rows)

    # 4. Also check the exact upper bound on lam from LZ 2024 eff across M_phi in [50, 75] GeV
    # including fine pole points where Omega_phi h^2 is ultra-small!
    print("\n=== CHECKING RELIC-RESCALED sigma_SI^{eff} AT EXACT POLE M_phi = 62.5-63.0 GeV ===")
    pole_checks = []
    for mp in [62.0, 62.4, 62.5, 62.6, 62.7, 63.0, 65.0, 70.0, 75.0]:
        sig_lz = lz24_limit_cm2(mp)
        for lam in [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.2291, 0.25, 0.30, 0.50]:
            om, _ = solve_omega_h2(mp, lam)
            sig_raw = sigma_si_cm2(mp, lam)
            sig_eff = sig_raw * min(1.0, om / OMEGA_DM_TARGET)
            bi = br_inv(mp, lam)
            if lam in [0.001, 0.01, 0.10, 0.2291, 0.50]:
                print(f"  M={mp:5.1f} lam={lam:.4f}: Om={om:.3e}, BR={bi:.3e}, sig_eff={sig_eff:.2e} (ratio/LZ={sig_eff/sig_lz:.2f}x)")
            if om <= OMEGA_DM_TARGET and bi < BR_INV_LHC2024 and sig_eff < sig_lz and lam >= lhp_stab_cen_lp0:
                pole_checks.append((mp, lam, om, sig_eff, sig_lz))

    # 5. Summary metrics & exact gaps
    # Relic-allowed window (Omega = 0.120, BR < 0.107, LZ24)
    surv_relic_lz_br = [r for r in funnel_rows if r["pass_relic_LZ24"] and r["pass_relic_BR24"]]
    surv_relic_dw_br = [r for r in funnel_rows if r["pass_relic_DARWIN"] and r["pass_relic_BR24"]]
    min_lam_relic = min(r["lam_relic_0120"] for r in funnel_rows if r["lam_relic_0120"] is not None)
    max_lam_relic_surv = max(r["lam_relic_0120"] for r in surv_relic_lz_br) if surv_relic_lz_br else None
    max_lam_br24_below = max(r["lam_max_BR_LHC24"] for r in funnel_rows if r["lam_max_BR_LHC24"] is not None)
    max_lam_lz_raw = max(r["lam_max_LZ24_raw"] for r in funnel_rows)

    summary = {
        "inputs": {
            "V_EW_GeV": V_EW, "M_H_GeV": M_H, "M_T_GeV": M_T, "M_T_ERR_GeV": M_T_ERR,
            "ALPHA_S_MZ": ALPHA_S_MZ, "GAMMA_H_SM_MeV": GAMMA_H_SM_REF * 1e3,
            "F_N": F_N, "OMEGA_DM_TARGET": OMEGA_DM_TARGET,
            "BR_INV_LHC2024": BR_INV_LHC2024, "BR_INV_HLLHC": BR_INV_HLLHC, "BR_INV_FCCEE": BR_INV_FCCEE,
        },
        "two_loop_stability_thresholds": stab_results,
        "stability_min_summary": {
            "PDG2024_central_lp0_0": lhp_stab_cen_lp0,
            "PDG2024_central_best_pert_lp0": {"lp0": lp0_max_pert, "min_lhp": lhp_stab_cen_min_all_lp},
            "PDG2024_mt_plus_1sig_lp0_0": lhp_stab_1s_lp0,
            "PDG2024_worst_1sig_lp0_0": lhp_stab_worst_lp0,
        },
        "funnel_relic_lz_br_window": {
            "num_points_surviving_Om_BR24_LZ24": len(surv_relic_lz_br),
            "M_phi_range_GeV": [surv_relic_lz_br[0]["M_phi_GeV"], surv_relic_lz_br[-1]["M_phi_GeV"]] if surv_relic_lz_br else None,
            "lam_min_at_exact_pole": min_lam_relic,
            "lam_max_at_relic_surviving_LZ24_BR24": max_lam_relic_surv,
            "num_points_surviving_Om_BR24_DARWIN": len(surv_relic_dw_br),
            "max_lam_allowed_by_BR24_below_half_MH": max_lam_br24_below,
            "max_lam_allowed_by_LZ24_raw_in_50_75": max_lam_lz_raw,
        },
        "grid_2d_counts": {
            "total_points": len(grid_rows),
            "pass_Om_BR24_LZ24eff": n_pass_om_br_lz,
            "pass_ALL_central_stab": n_pass_all_cen,
            "pass_ALL_1sig_stab": n_pass_all_1s,
            "max_lam_passing_Om_BR24_LZ24eff": max_lam_pass_om_br_lz_point,
            "closest_stab_point_eff_SI": best_eff_point,
            "pole_checks_passing_all": pole_checks,
        },
        "order_of_magnitude_gaps": {
            "gap_vs_LZ24_raw_log10": round(math.log10(lhp_stab_cen_lp0 / max_lam_lz_raw), 3),
            "gap_vs_LZ24_raw_1sig_log10": round(math.log10(lhp_stab_1s_lp0 / max_lam_lz_raw), 3),
            "gap_vs_relic_LZ24_log10": round(math.log10(lhp_stab_cen_lp0 / max_lam_relic_surv), 3) if max_lam_relic_surv else None,
            "gap_vs_BR24_below_half_MH_log10": round(math.log10(lhp_stab_cen_lp0 / max_lam_br24_below), 3),
            "gap_vs_max_2d_grid_eff_log10": round(math.log10(lhp_stab_cen_lp0 / max_lam_pass_om_br_lz), 3) if max_lam_pass_om_br_lz > 0 else None,
        },
    }

    json_path = "/working_dir/c_7b23c73c2f3e09bd/w37_a1_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY ===")
    print(f"Surviving (Omega=0.120, BR<0.107, LZ24) window: M_phi in {summary['funnel_relic_lz_br_window']['M_phi_range_GeV']} GeV")
    print(f"  Min lam at pole: {min_lam_relic:.5e}, Max lam at relic surviving LZ24: {max_lam_relic_surv:.5e}")
    print(f"  Max lam allowed by LZ24 (raw, 100% DM) in [50,75] GeV: {max_lam_lz_raw:.5e}")
    print(f"  2D grid (650 pts): pass(Om<=0.120, BR<0.107, LZ24_eff) = {n_pass_om_br_lz}")
    print(f"  2D grid: pass ALL incl. central 2-loop stability = {n_pass_all_cen}")
    print(f"  2D grid: pass ALL incl. +1sig mt 2-loop stability = {n_pass_all_1s}")
    print(f"  Pole checks passing ALL = {len(pole_checks)}")
    print(f"  GAP (central stab / LZ24 raw): {summary['order_of_magnitude_gaps']['gap_vs_LZ24_raw_log10']:.3f} dex")
    print(f"  GAP (central stab / max relic surviving LZ24): {summary['order_of_magnitude_gaps']['gap_vs_relic_LZ24_log10']:.3f} dex")
    print(f"  GAP (central stab / BR<0.107 for M<M_H/2): {summary['order_of_magnitude_gaps']['gap_vs_BR24_below_half_MH_log10']:.3f} dex")
    print(f"  GAP (central stab / max 2D grid LZ24_eff): {summary['order_of_magnitude_gaps']['gap_vs_max_2d_grid_eff_log10']:.3f} dex")
    if best_eff_point:
        print(f"  Closest point satisfying (stab_cen, Om<=0.120, BR<0.107): M={best_eff_point['M_phi_GeV']} GeV, lam={best_eff_point['lam']:.4f}, sig_eff={best_eff_point['sig_eff_cm2']:.2e} cm^2 ({best_eff_point['ratio']:.2f}x LZ24)")
    print(f"Saved: {csv_1d}, {csv_2d}, {json_path}")
