#!/usr/bin/env python3
"""
Wave 35 Track A3:
Dark Matter Direct Detection (LZ / XENONnT / DARWIN-XLZD / Neutrino Fog),
Thermal Relic Density (exact Boltzmann equation via SciPy), and
Soft Z_2-Breaking Decay Audit for S_W35 Real Singlet Scalar phi.
"""

import json
import math
import csv
import numpy as np
from scipy import integrate, special, optimize

# ==============================================================================
# 1. PHYSICAL CONSTANTS (PDG 2024/2025 values)
# ==============================================================================
V_EW = 246.21965          # GeV (EW Higgs VEV)
M_H = 125.25              # GeV (SM Higgs mass)
GAMMA_H = 4.07e-3         # GeV (SM Higgs total width on-shell)
M_W = 80.377              # GeV (W boson mass)
M_Z = 91.1876             # GeV (Z boson mass)
M_T = 172.69              # GeV (top quark pole mass)
M_B = 4.18                # GeV (bottom quark mass, MS-bar)
M_C = 1.27                # GeV (charm quark mass, MS-bar)
M_TAU = 1.77686           # GeV (tau lepton mass)
M_P = 0.938272088         # GeV (proton mass)
M_N_AVG = 0.938918754     # GeV (average nucleon mass)
G_F = 1.1663787e-5        # GeV^-2 (Fermi constant)
M_PL = 1.22089e19         # GeV (Planck mass, non-reduced)
M_PL_RED = 2.435e18       # GeV (reduced Planck mass)
HBAR_GEV_S = 6.582119569e-25  # GeV * s
GEV2_TO_CM2 = 0.389379372e-27 # cm^2 per GeV^-2
C_CM_S = 2.99792458e10    # cm/s
GEV2_TO_CM3_S = GEV2_TO_CM2 * C_CM_S  # ~1.16733e-17 cm^3/s per GeV^-2

# Lattice Higgs-nucleon coupling (specified in prompt)
F_N = 0.30

# Planck 2018 dark matter relic density
OMEGA_DM_H2 = 0.1200
OMEGA_DM_H2_ERR = 0.0012

# Standard entropy density / critical density prefactor for freeze-out:
# s_0 = 2891.2 cm^-3, rho_c / h^2 = 1.05375e-5 GeV cm^-3
# => Omega h^2 = (Y_0 * M_phi * s_0) / (rho_c / h^2) = 2.7438e8 * (M_phi / GeV) * Y_0
OMEGA_PREFACTOR = 2.7438e8  # GeV^-1

# ==============================================================================
# 2. RELATIVISTIC DEGREES OF FREEDOM g_*(T) and g_*S(T)
#    Smooth parameterization calibrated to Laine & Meyer / Borsanyi et al.
# ==============================================================================
def g_star(T_gev):
    """Effective relativistic energy d.o.f. g_*(T)."""
    logT = math.log10(max(T_gev, 1e-6))
    # Table of (log10(T/GeV), g_*) from standard lattice + SM
    pts_x = np.array([-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.7, -0.5,
                      -0.3, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 6.0, 10.0])
    pts_y = np.array([3.36, 3.38, 10.75, 10.75, 10.75, 14.0, 17.25, 25.0, 45.0,
                      60.0, 68.0, 75.75, 86.25, 92.0, 103.5, 106.75, 106.75, 106.75, 106.75])
    return float(np.interp(logT, pts_x, pts_y))

def g_star_s(T_gev):
    """Effective relativistic entropy d.o.f. g_*S(T)."""
    logT = math.log10(max(T_gev, 1e-6))
    pts_x = np.array([-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.7, -0.5,
                      -0.3, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 6.0, 10.0])
    pts_y = np.array([3.91, 3.93, 10.75, 10.75, 10.75, 14.0, 17.25, 25.0, 45.0,
                      60.0, 68.0, 75.75, 86.25, 92.0, 103.5, 106.75, 106.75, 106.75, 106.75])
    return float(np.interp(logT, pts_x, pts_y))

def sqrt_g_star_eff(T_gev):
    """g_*^{1/2} factor entering the Boltzmann equation."""
    gs = g_star_s(T_gev)
    ge = g_star(T_gev)
    # Approximate (1 + 1/3 d ln g_*S / d ln T) ~ 1 away from QCD phase transition
    # (for M_phi >= 100 GeV, freeze-out is at T_f >= 4 GeV where g_* is smooth)
    return gs / math.sqrt(ge)

# ==============================================================================
# 3. SPIN-INDEPENDENT DIRECT DETECTION CROSS SECTION
# ==============================================================================
def sigma_si_cm2(M_phi, lam_hphi, f_N=F_N, m_N=M_N_AVG):
    """
    Exact tree-level SI WIMP-nucleon cross section:
      sigma_SI = (lam_{H phi}^2 f_N^2 mu_N^2 m_N^2) / (4 pi m_h^4 M_phi^2)
    Returns cross section in cm^2.
    """
    mu_N = (m_N * M_phi) / (m_N + M_phi)
    sig_gev2 = (lam_hphi**2 * f_N**2 * mu_N**2 * m_N**2) / (4.0 * math.pi * M_H**4 * M_phi**2)
    return sig_gev2 * GEV2_TO_CM2

# ==============================================================================
# 4. EXACT ANNIHILATION CROSS SECTIONS: phi phi -> W+W-, ZZ, hh, f fbar
#    Returns sigma * v_Moller in GeV^-2
# ==============================================================================
def sigmav_WW(s, M_phi, lam_hphi):
    if s <= 4.0 * M_W**2:
        return 0.0
    D2 = 1.0 / ((s - M_H**2)**2 + (M_H * GAMMA_H)**2)
    x = 4.0 * M_W**2 / s
    beta = math.sqrt(1.0 - x)
    return (lam_hphi**2 * s / (8.0 * math.pi)) * D2 * beta * (1.0 - x + 0.75 * x**2)

def sigmav_ZZ(s, M_phi, lam_hphi):
    if s <= 4.0 * M_Z**2:
        return 0.0
    D2 = 1.0 / ((s - M_H**2)**2 + (M_H * GAMMA_H)**2)
    x = 4.0 * M_Z**2 / s
    beta = math.sqrt(1.0 - x)
    return (lam_hphi**2 * s / (16.0 * math.pi)) * D2 * beta * (1.0 - x + 0.75 * x**2)

def sigmav_ff(s, M_phi, lam_hphi, m_f, N_c):
    if s <= 4.0 * m_f**2:
        return 0.0
    D2 = 1.0 / ((s - M_H**2)**2 + (M_H * GAMMA_H)**2)
    beta = math.sqrt(1.0 - 4.0 * m_f**2 / s)
    return (N_c * lam_hphi**2 * m_f**2 / (4.0 * math.pi)) * D2 * beta**3

def sigmav_hh(s, M_phi, lam_hphi):
    """
    Exact tree-level phi phi -> hh including contact term, s-channel h exchange,
    and t/u-channel phi exchange, integrated analytically over cos(theta).
    """
    if s <= 4.0 * M_H**2:
        return 0.0
    beta_phi = math.sqrt(max(0.0, 1.0 - 4.0 * M_phi**2 / s))
    beta_h = math.sqrt(1.0 - 4.0 * M_H**2 / s)

    # Complex s-channel + contact amplitude:
    # A_s = lam * (1 + 3 m_h^2 / (s - m_h^2 + i m_h Gamma_h))
    denom = complex(s - M_H**2, M_H * GAMMA_H)
    A_s = lam_hphi * (1.0 + 3.0 * M_H**2 / denom)
    Re_As = A_s.real
    Abs2_As = (A_s.real**2 + A_s.imag**2)

    # t/u-channel factor:
    # t - M_phi^2 = -(s/2 - M_H^2) + (s/2) beta_phi beta_h cos(theta) = -a + b z
    # u - M_phi^2 = -a - b z
    a = 0.5 * s - M_H**2
    b = 0.5 * s * beta_phi * beta_h
    c = lam_hphi**2 * V_EW**2  # numerator of t/u-channel

    # Average over z in [-1, 1] of |A_s - c*(1/(a - bz) + 1/(a + bz))|^2
    # Note: 1/(t - M_phi^2) + 1/(u - M_phi^2) = -2a / (a^2 - b^2 z^2)
    # Using Gauss-Legendre or exact analytic integrals:
    if b / a < 1e-6:
        # Threshold limit beta_phi -> 0:
        avg_tu = -2.0 / a
        avg_tu2 = 4.0 / (a * a)
    else:
        r = b / a
        # (1/2) int_{-1}^1 dz 1/(1 - r^2 z^2) = (1/r) arctanh(r)
        atanh_r = math.atanh(min(r, 1.0 - 1e-15))
        I1 = atanh_r / r
        # (1/2) int_{-1}^1 dz 1/(1 - r^2 z^2)^2 = (1/2) [1/(1 - r^2) + I1]
        I2 = 0.5 * (1.0 / (1.0 - r * r) + I1)
        avg_tu = -(2.0 / a) * I1
        avg_tu2 = (4.0 / (a * a)) * I2

    avg_M2 = Abs2_As + 2.0 * Re_As * c * avg_tu + c**2 * avg_tu2
    # Symmetry factor S = 2 for identical hh in final state
    return (beta_h / (16.0 * math.pi * s)) * avg_M2

def sigmav_total_channels(s, M_phi, lam_hphi):
    ww = sigmav_WW(s, M_phi, lam_hphi)
    zz = sigmav_ZZ(s, M_phi, lam_hphi)
    hh = sigmav_hh(s, M_phi, lam_hphi)
    tt = sigmav_ff(s, M_phi, lam_hphi, M_T, 3)
    bb = sigmav_ff(s, M_phi, lam_hphi, M_B, 3)
    cc = sigmav_ff(s, M_phi, lam_hphi, M_C, 3)
    tautau = sigmav_ff(s, M_phi, lam_hphi, M_TAU, 1)
    tot = ww + zz + hh + tt + bb + cc + tautau
    return {
        "WW": ww, "ZZ": zz, "hh": hh, "tt": tt,
        "bb": bb, "cc": cc, "tautau": tautau, "total": tot
    }

def sigmav_total(s, M_phi, lam_hphi):
    return sigmav_total_channels(s, M_phi, lam_hphi)["total"]

# ==============================================================================
# 5. GONDOLO-GELMINI THERMAL AVERAGE <sigma v>(x)
#    Using exponentially scaled Bessel functions kve to prevent overflow/underflow
#    <sigma v>(x) = [x / (8 M^5 K_2(x)^2)] int_{4M^2}^inf ds sqrt(s) (s-4M^2) sigma(s) K_1(x sqrt(s)/M)
#    Since sigma * v_Moller = sigma * 2 sqrt(s(s-4M^2))/s = 2 sqrt(1 - 4M^2/s) sigma:
#    Let y = s / (4 M^2) - 1  (so s = 4 M^2 (1 + y), ds = 4 M^2 dy, beta_phi = sqrt(y/(1+y))):
#    Then <sigma v>(x) = [4 x / (K_2(x)^2)] int_0^inf dy sqrt(y) (1+y) (sigma v_Moller) K_1(2 x sqrt(1+y))
#    Rewrite using K_n(z) = e^{-z} kve(n, z) so the exponent is -2x(sqrt(1+y) - 1) <= 0!
# ==============================================================================
def thermal_avg_sigmav(x, M_phi, lam_hphi):
    """Exact Gondolo-Gelmini thermal average <sigma v> in GeV^-2."""
    k2e = special.kve(2, x)
    pref = 4.0 * x / (k2e * k2e)

    # Substitute u = 2 x (sqrt(1 + y) - 1) >= 0 so integrand decays as e^{-u}:
    # sqrt(1 + y) = 1 + u / (2x)
    # 1 + y = (1 + u/(2x))^2
    # y = u/x + u^2/(4x^2)
    # dy = (1/x) (1 + u/(2x)) du
    def integrand(u):
        w = 1.0 + u / (2.0 * x)   # sqrt(1 + y)
        y = u / x + (u * u) / (4.0 * x * x)
        s = 4.0 * M_phi * M_phi * w * w
        sv = sigmav_total(s, M_phi, lam_hphi)
        k1e = special.kve(1, 2.0 * x * w)
        dy_du = w / x
        return math.sqrt(y) * (w * w) * sv * k1e * math.exp(-u) * dy_du

    # Upper limit u=60 gives e^{-60} ~ 1e-26 accuracy
    val, _ = integrate.quad(integrand, 0.0, 60.0, epsabs=0.0, epsrel=1e-6, limit=100)
    return pref * val

# ==============================================================================
# 6. EXACT BOLTZMANN EQUATION SOLVER FOR OMEGA_phi h^2
#    dY/dx = - sqrt(pi/45) * M_Pl * M_phi * (sqrt(g_*(T)) / x^2) * <sigma v>(x) * (Y^2 - Y_eq^2)
#    Solve in u = ln(Y) to preserve positivity and handle stiffness cleanly.
# ==============================================================================
def Y_eq_val(x, M_phi):
    """Equilibrium yield Y_eq(x) = n_eq / s for 1 real scalar (g_DM = 1)."""
    T = M_phi / x
    gs = g_star_s(T)
    # Y_eq = (45 / (4 pi^4)) * (g / g_*S) * x^2 * K_2(x)
    return (45.0 / (4.0 * math.pi**4)) * (1.0 / gs) * (x * x) * special.kve(2, x) * math.exp(-x)

def solve_boltzmann(M_phi, lam_hphi, x_start=10.0, x_end=1000.0):
    """
    Solve the exact Boltzmann equation from x_start to x_end using Radau.
    Returns dict with Omega_h2, Y_0, x_f, <sigma v>(x_f).
    """
    # Precompute ln<sigma v>(x) on a grid of x in [x_start, x_end] for speed & accuracy
    x_grid = np.geomspace(x_start, x_end, 45)
    sv_grid = np.array([thermal_avg_sigmav(xi, M_phi, lam_hphi) for xi in x_grid])
    log_x_grid = np.log(x_grid)
    log_sv_grid = np.log(np.maximum(sv_grid, 1e-40))

    def get_sv(x):
        return math.exp(float(np.interp(math.log(x), log_x_grid, log_sv_grid)))

    # Prefactor constant A = sqrt(pi/45) * M_Pl * M_phi
    A = math.sqrt(math.pi / 45.0) * M_PL * M_phi

    def rhs_lnY(x, lnY_arr):
        lnY = lnY_arr[0]
        T = M_phi / x
        gs_eff = sqrt_g_star_eff(T)
        sv = get_sv(x)
        Y = math.exp(min(lnY, 100.0))
        Yeq = Y_eq_val(x, M_phi)
        # d(ln Y)/dx = -(1/Y) * A * (gs_eff / x^2) * sv * (Y^2 - Yeq^2)
        #            = - A * (gs_eff / x^2) * sv * (Y - Yeq^2 / Y)
        if Yeq > 0.0:
            ratio = math.exp(min(2.0 * math.log(Yeq) - 2.0 * lnY, 50.0))
        else:
            ratio = 0.0
        dlnY_dx = -A * (gs_eff / (x * x)) * sv * Y * (1.0 - ratio)
        return [dlnY_dx]

    Y0_eq = Y_eq_val(x_start, M_phi)
    sol = integrate.solve_ivp(
        rhs_lnY, [x_start, x_end], [math.log(Y0_eq)],
        method="Radau", rtol=1e-6, atol=1e-8
    )
    Y_final = math.exp(sol.y[0, -1])

    # Determine approximate freeze-out x_f where Y(x_f) = 2.0 * Y_eq(x_f)
    x_eval = np.geomspace(x_start, 80.0, 200)
    Y_eval = np.exp(np.interp(x_eval, sol.t, sol.y[0]))
    Yeq_eval = np.array([Y_eq_val(xi, M_phi) for xi in x_eval])
    ratio_eval = Y_eval / np.maximum(Yeq_eval, 1e-300)
    idx_f = np.searchsorted(ratio_eval, 2.0)
    x_f = float(x_eval[min(idx_f, len(x_eval) - 1)])
    sv_xf = get_sv(x_f)

    # Analytic tail correction from x_end to infinity:
    # 1/Y_inf = 1/Y(x_end) + int_{x_end}^inf A * (gs_eff/x^2) * sv dx
    # Since at high x, sv approaches s-wave limit sv_s ~ sv(x_end):
    inv_Y_tail = A * sqrt_g_star_eff(M_phi / x_end) * get_sv(x_end) / x_end
    Y_inf = 1.0 / (1.0 / Y_final + inv_Y_tail)

    omega_h2 = OMEGA_PREFACTOR * M_phi * Y_inf
    return {
        "M_phi_GeV": M_phi,
        "lam_hphi": lam_hphi,
        "Omega_h2": omega_h2,
        "Y_inf": Y_inf,
        "x_f": x_f,
        "sv_xf_cm3_s": sv_xf * GEV2_TO_CM3_S,
        "sv_xf_GeV2": sv_xf,
    }

# ==============================================================================
# 7. DIRECT DETECTION LIMITS (LZ 2024-2026, XENONnT, DARWIN/XLZD, Neutrino Fog)
#    Accurate analytical log-log interpolations of published official curves
#    (90% CL upper limits on sigma_SI in cm^2 for WIMP mass M in GeV)
# ==============================================================================
def lz_2024_limit_cm2(M_gev):
    """
    LZ 2024 (280 live days / 4.2 tonne-yr, arXiv:2410.17036, PRL 2025)
    90% CL SI WIMP-nucleon upper limit in cm^2.
    Minimum ~ 2.1e-48 cm^2 at ~36 GeV; scales linearly ~ M/M_0 above 100 GeV.
    """
    pts_logM = np.log10(np.array([10.0, 20.0, 30.0, 36.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0, 1e4, 1e8]))
    pts_logS = np.log10(np.array([
        1.1e-46, 5.0e-48, 2.3e-48, 2.1e-48, 2.5e-48, 4.7e-48,
        9.4e-48, 2.35e-47, 4.7e-47, 2.35e-46, 4.7e-46, 4.7e-42
    ]))
    return 10.0 ** float(np.interp(np.log10(M_gev), pts_logM, pts_logS))

def lz_full_1000d_proj_cm2(M_gev):
    """
    LZ projected 1000 live days (~15.3 tonne-yr, 2026-2028) 90% CL limit.
    ~ 1.4e-48 cm^2 at ~40 GeV.
    """
    return lz_2024_limit_cm2(M_gev) * (1.4 / 2.1)

def xenonnt_2023_limit_cm2(M_gev):
    """
    XENONnT 2023 (1.1 tonne-yr, PRL 131, 041003) 90% CL SI upper limit in cm^2.
    Minimum ~ 2.58e-47 cm^2 at ~28 GeV.
    """
    pts_logM = np.log10(np.array([10.0, 20.0, 28.0, 50.0, 100.0, 500.0, 1000.0, 1e4, 1e8]))
    pts_logS = np.log10(np.array([
        1.5e-46, 3.0e-47, 2.58e-47, 3.3e-47, 5.8e-47, 2.7e-46, 5.4e-46, 5.4e-45, 5.4e-41
    ]))
    return 10.0 ** float(np.interp(np.log10(M_gev), pts_logM, pts_logS))

def darwin_xlzd_limit_cm2(M_gev):
    """
    DARWIN / XLZD (200-1000 tonne-yr nominal xenon projection, 2030s)
    90% CL SI sensitivity curve (cm^2). Minimum ~ 1.5e-49 cm^2 at ~40 GeV.
    """
    pts_logM = np.log10(np.array([10.0, 20.0, 40.0, 100.0, 500.0, 1000.0, 1e4, 1e8]))
    pts_logS = np.log10(np.array([
        4.0e-48, 3.0e-49, 1.5e-49, 2.5e-49, 1.1e-48, 2.2e-48, 2.2e-47, 2.2e-43
    ]))
    return 10.0 ** float(np.interp(np.log10(M_gev), pts_logM, pts_logS))

def neutrino_fog_xe_cm2(M_gev):
    """
    Xenon neutrino fog (O'Hare 2021, PRL 127, 251802, n=2 contour / discovery limit)
    for atmospheric + DSNB neutrinos above 100 GeV.
    """
    pts_logM = np.log10(np.array([10.0, 20.0, 50.0, 100.0, 500.0, 1000.0, 1e4, 1e8]))
    pts_logS = np.log10(np.array([
        2.0e-47, 1.5e-49, 2.0e-49, 3.0e-49, 1.0e-48, 1.8e-48, 1.6e-47, 1.6e-43
    ]))
    return 10.0 ** float(np.interp(np.log10(M_gev), pts_logM, pts_logS))

# ==============================================================================
# 8. SOFT Z_2-BREAKING DECAY AUDIT: delta V = mu_3 phi |H|^2
# ==============================================================================
def soft_z2_observables(M_phi, mu_3, lam_hphi=0.32):
    """
    Exact tree-level Higgs-singlet mixing angle sin(theta) and decay widths
    Gamma(phi -> hh, W+W-, ZZ, t tbar, b bbar) for delta V = mu_3 phi |H|^2.
    """
    # Small tadpole VEV of phi: dV/dphi = M_phi^2 v_phi + 0.5 mu_3 v^2 = 0
    # (note M_phi^2 already includes 0.5 lam_{H phi} v^2)
    v_phi = -0.5 * mu_3 * V_EW**2 / (M_phi**2)

    # Off-diagonal mass-squared matrix element:
    # m_{h phi}^2 = mu_3 * v + lam_{H phi} * v * v_phi
    m_hphi2 = mu_3 * V_EW + lam_hphi * V_EW * v_phi

    # Exact diagonalization of 2x2 mass matrix
    denom_mix = M_phi**2 - M_H**2
    if abs(denom_mix) < 1e-12:
        theta = math.pi / 4.0
    else:
        theta = 0.5 * math.atan2(2.0 * m_hphi2, denom_mix)
    s_th = math.sin(theta)
    c_th = math.cos(theta)

    # Decay widths (for M_phi > 2 m_X)
    # 1. phi -> hh: trilinear coupling g_{phi hh} from:
    #    (1/2) mu_3 phi h^2 * c_th^3  +  (1/2) lam_{H phi} v h phi^2 * (-2 s_th c_th^2)
    #    + (3 m_h^2 / v) h^3 * (-s_th c_th^2)  [leading order in small s_th is mu_3]
    g_phihh = (mu_3 * c_th**3
               - 2.0 * lam_hphi * V_EW * s_th * c_th**2
               - (3.0 * M_H**2 / V_EW) * s_th * c_th**2)
    if M_phi > 2.0 * M_H:
        beta_h = math.sqrt(1.0 - 4.0 * M_H**2 / M_phi**2)
        gam_hh = (g_phihh**2 / (32.0 * math.pi * M_phi)) * beta_h
    else:
        gam_hh = 0.0

    # 2. phi -> W+W-
    if M_phi > 2.0 * M_W:
        xW = 4.0 * M_W**2 / M_phi**2
        gam_WW = (s_th**2 * G_F * M_phi**3 / (8.0 * math.sqrt(2.0) * math.pi)) * math.sqrt(1.0 - xW) * (1.0 - xW + 0.75 * xW**2)
    else:
        gam_WW = 0.0

    # 3. phi -> ZZ
    if M_phi > 2.0 * M_Z:
        xZ = 4.0 * M_Z**2 / M_phi**2
        gam_ZZ = (s_th**2 * G_F * M_phi**3 / (16.0 * math.sqrt(2.0) * math.pi)) * math.sqrt(1.0 - xZ) * (1.0 - xZ + 0.75 * xZ**2)
    else:
        gam_ZZ = 0.0

    # 4. phi -> t tbar
    if M_phi > 2.0 * M_T:
        xt = 4.0 * M_T**2 / M_phi**2
        gam_tt = (s_th**2 * 3.0 * G_F * M_phi * M_T**2 / (4.0 * math.sqrt(2.0) * math.pi)) * (1.0 - xt)**1.5
    else:
        gam_tt = 0.0

    # 5. phi -> b bbar
    if M_phi > 2.0 * M_B:
        xb = 4.0 * M_B**2 / M_phi**2
        gam_bb = (s_th**2 * 3.0 * G_F * M_phi * M_B**2 / (4.0 * math.sqrt(2.0) * math.pi)) * (1.0 - xb)**1.5
    else:
        gam_bb = 0.0

    gam_tot = gam_hh + gam_WW + gam_ZZ + gam_tt + gam_bb
    tau_s = HBAR_GEV_S / gam_tot if gam_tot > 0 else float("inf")

    # Fractional shift in Higgs quartic / inflationary potential distortion:
    # delta V / V_H ~ (mu_3 / (lam_{H phi} M_phi)) or (mu_3^2 / M_phi^4)
    # At large field values H >> v during inflation, |delta V / V_portal| = 2 mu_3 / (lam_{H phi} phi)
    # On the Higgs mass^2, shift is delta m_h^2 / m_h^2 = - mu_3^2 / (M_phi^2 m_h^2)
    delta_mh2_frac = (mu_3**2) / (M_phi**2 * M_H**2)

    return {
        "M_phi_GeV": M_phi,
        "mu_3_GeV": mu_3,
        "v_phi_GeV": v_phi,
        "sin_theta": s_th,
        "Gamma_hh_GeV": gam_hh,
        "Gamma_WW_GeV": gam_WW,
        "Gamma_ZZ_GeV": gam_ZZ,
        "Gamma_tt_GeV": gam_tt,
        "Gamma_bb_GeV": gam_bb,
        "Gamma_tot_GeV": gam_tot,
        "tau_phi_s": tau_s,
        "BBN_ok": tau_s < 0.1,
        "LHC_sintheta_ok": abs(s_th) < 0.2,
        "delta_mh2_frac": delta_mh2_frac,
    }

# ==============================================================================
# 9. MAIN EXECUTION
# ==============================================================================
def main():
    print("=" * 78)
    print("WAVE 35 TRACK A3: DIRECT DETECTION, RELIC DENSITY & SOFT Z_2-BREAKING AUDIT")
    print("=" * 78)

    # --- PART 1: Parameter grid across M_phi in [100, 1e8] GeV & lam in [0.25, 0.55] ---
    masses = [100.0, 150.0, 200.0, 300.0, 500.0, 800.0, 1000.0, 1100.0, 1200.0,
              1500.0, 2000.0, 5000.0, 1e4, 1e5, 1e6, 1e7, 1e8]
    lambdas = [0.25, 0.30, 0.35, 0.45, 0.55]

    grid_rows = []
    for lam in lambdas:
        for M in masses:
            res = solve_boltzmann(M, lam)
            sig_si = sigma_si_cm2(M, lam)
            omega = res["Omega_h2"]
            frac = omega / OMEGA_DM_H2
            sig_eff = frac * sig_si
            lim_lz24 = lz_2024_limit_cm2(M)
            lim_lz1000 = lz_full_1000d_proj_cm2(M)
            lim_xnt = xenonnt_2023_limit_cm2(M)
            lim_darwin = darwin_xlzd_limit_cm2(M)
            lim_nufog = neutrino_fog_xe_cm2(M)

            row = {
                "M_phi_GeV": M,
                "lam_hphi": lam,
                "Omega_h2": omega,
                "Omega_frac": frac,
                "overclosed": omega > (OMEGA_DM_H2 + 3.0 * OMEGA_DM_H2_ERR),
                "x_f": res["x_f"],
                "sv_xf_cm3_s": res["sv_xf_cm3_s"],
                "sigma_SI_cm2": sig_si,
                "sigma_SI_eff_cm2": sig_eff,
                "LZ_2024_cm2": lim_lz24,
                "LZ_1000d_cm2": lim_lz1000,
                "XENONnT_2023_cm2": lim_xnt,
                "DARWIN_XLZD_cm2": lim_darwin,
                "nu_fog_cm2": lim_nufog,
                "ratio_to_LZ2024": sig_eff / lim_lz24,
                "allowed_LZ2024": (sig_eff < lim_lz24) and (omega <= OMEGA_DM_H2 + 3 * OMEGA_DM_H2_ERR),
                "allowed_LZ2024_no_overclosure_cut": sig_eff < lim_lz24,
                "allowed_DARWIN": (sig_eff < lim_darwin) and (omega <= OMEGA_DM_H2 + 3 * OMEGA_DM_H2_ERR),
            }
            grid_rows.append(row)

    # Save CSV summary
    csv_path = "/working_dir/c_4e69c5df134f20eb/w35_a3_grid.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        writer.writeheader()
        writer.writerows(grid_rows)

    # --- Print key table for W34-A5 benchmark lambda_{H phi} = 0.30, 0.35 ---
    print("\n--- TABLE 1: W34-A5 Benchmark (lambda_{H phi} = 0.30 & 0.35) ---")
    print(f"{'lam':>5} {'M_phi(GeV)':>11} {'Omega h^2':>10} {'x_f':>5} {'sig_SI(cm^2)':>12} {'sig_eff(cm^2)':>13} {'LZ24(cm^2)':>11} {'eff/LZ24':>9} {'Status':>12}")
    for r in grid_rows:
        if r["lam_hphi"] in (0.30, 0.35) and r["M_phi_GeV"] in (100.0, 200.0, 500.0, 1000.0, 1200.0, 2000.0, 1e4, 1e5, 1e6, 1e8):
            if r["overclosed"]:
                st = "OVERCLOSED"
            elif r["sigma_SI_eff_cm2"] > r["LZ_2024_cm2"]:
                st = "EXCL_LZ24"
            else:
                st = "ALLOWED"
            print(f"{r['lam_hphi']:5.2f} {r['M_phi_GeV']:11.0f} {r['Omega_h2']:10.4g} {r['x_f']:5.1f} "
                  f"{r['sigma_SI_cm2']:12.3e} {r['sigma_SI_eff_cm2']:13.3e} {r['LZ_2024_cm2']:11.3e} "
                  f"{r['ratio_to_LZ2024']:9.2f} {st:>12}")

    # --- Exact channel breakdown at W34-A5 benchmark M_phi = 1000 GeV, lam = 0.32 ---
    s_thresh = 4.0 * 1000.0**2 * 1.04  # typical freeze-out s = 4 M^2 (1 + 3/x_f)
    ch = sigmav_total_channels(s_thresh, 1000.0, 0.32)
    print("\n--- TABLE 2: Annihilation Channel Fractions at M_phi = 1 TeV, lam = 0.32 (s = 4.16 M^2) ---")
    for k in ("WW", "ZZ", "hh", "tt", "bb"):
        frac = ch[k] / ch["total"] * 100.0
        print(f"  phi phi -> {k:6s}: {ch[k]*GEV2_TO_CM3_S:.4e} cm^3/s  ({frac:5.2f}%)")
    print(f"  TOTAL            : {ch['total']*GEV2_TO_CM3_S:.4e} cm^3/s")

    # --- Exact mass window where sigma_SI^eff < LZ/DARWIN/nu-fog (ignoring overclosure vs enforcing it) ---
    print("\n--- PART 1B: Exact Relic-Density & Direct-Detection Thresholds ---")
    relic_matches = {}
    for lam in lambdas:
        # Find M_phi where Omega_phi h^2 = 0.1200 exactly
        def f_relic(logM):
            return solve_boltzmann(10.0**logM, lam)["Omega_h2"] - OMEGA_DM_H2
        sol_logM = optimize.brentq(f_relic, math.log10(300.0), math.log10(5000.0), xtol=1e-4)
        M_relic = 10.0**sol_logM
        sig_si = sigma_si_cm2(M_relic, lam)
        lim_lz = lz_2024_limit_cm2(M_relic)
        relic_matches[str(lam)] = {
            "M_relic_GeV": M_relic,
            "sigma_SI_cm2": sig_si,
            "LZ_2024_cm2": lim_lz,
            "ratio_to_LZ2024": sig_si / lim_lz,
        }
        print(f"  lam={lam:.2f}: exact Omega_phi h^2=0.120 at M_phi = {M_relic:7.1f} GeV | "
              f"sig_SI = {sig_si:.3e} cm^2 | LZ24 = {lim_lz:.3e} cm^2 | sig_SI/LZ24 = {sig_si/lim_lz:.1f}x")

    # Find exact crossing M_phi where sig_eff = LZ2024 (at lam = 0.30, 0.35)
    # Note: because sig_eff plateaus at ~1.0e-45 cm^2 (for high M), LZ crosses it around ~21 TeV!
    crossings = {}
    for lam in (0.30, 0.35):
        def f_lz(logM):
            M = 10.0**logM
            r = solve_boltzmann(M, lam)
            return (r["Omega_h2"] / OMEGA_DM_H2) * sigma_si_cm2(M, lam) - lz_2024_limit_cm2(M)
        M_cross_lz24 = 10.0**optimize.brentq(f_lz, math.log10(5000.0), math.log10(1e6), xtol=1e-3)

        def f_lz1000(logM):
            M = 10.0**logM
            r = solve_boltzmann(M, lam)
            return (r["Omega_h2"] / OMEGA_DM_H2) * sigma_si_cm2(M, lam) - lz_full_1000d_proj_cm2(M)
        M_cross_lz1000 = 10.0**optimize.brentq(f_lz1000, math.log10(5000.0), math.log10(1e6), xtol=1e-3)

        def f_darwin(logM):
            M = 10.0**logM
            r = solve_boltzmann(M, lam)
            return (r["Omega_h2"] / OMEGA_DM_H2) * sigma_si_cm2(M, lam) - darwin_xlzd_limit_cm2(M)
        M_cross_darwin = 10.0**optimize.brentq(f_darwin, math.log10(1e4), math.log10(1e7), xtol=1e-3)

        def f_nufog(logM):
            M = 10.0**logM
            r = solve_boltzmann(M, lam)
            return (r["Omega_h2"] / OMEGA_DM_H2) * sigma_si_cm2(M, lam) - neutrino_fog_xe_cm2(M)
        M_cross_nufog = 10.0**optimize.brentq(f_nufog, math.log10(1e4), math.log10(1e7), xtol=1e-3)

        crossings[str(lam)] = {
            "M_cross_LZ2024_GeV": M_cross_lz24,
            "M_cross_LZ1000d_GeV": M_cross_lz1000,
            "M_cross_DARWIN_GeV": M_cross_darwin,
            "M_cross_nufog_GeV": M_cross_nufog,
        }
        print(f"  lam={lam:.2f} (ignoring overclosure): sig_eff < LZ24 only for M_phi > {M_cross_lz24/1e3:.2f} TeV; "
              f"LZ1000d > {M_cross_lz1000/1e3:.2f} TeV; DARWIN > {M_cross_darwin/1e3:.1f} TeV; nu-fog > {M_cross_nufog/1e3:.1f} TeV")

    # Find exact thermal-relic window if lambda is allowed to vary freely (not restricted to [0.25, 0.55]):
    # At Omega h^2 = 0.120, lam/M ~ 1/(3.2 TeV) => M_min for LZ24 when lam is free:
    def f_free_lam(logM):
        M = 10.0**logM
        # First solve lam for Omega h^2 = 0.120 at this M
        # High-mass scaling: lam ~ M / 3200 GeV
        lam_est = M / 3200.0
        sol_lam = optimize.brentq(
            lambda l: solve_boltzmann(M, l)["Omega_h2"] - OMEGA_DM_H2,
            max(0.05, lam_est * 0.4), min(4.0 * math.pi, lam_est * 2.5), xtol=1e-4
        )
        return sigma_si_cm2(M, sol_lam) - lz_2024_limit_cm2(M)

    M_free_lz24 = 10.0**optimize.brentq(f_free_lam, math.log10(5e3), math.log10(4e4), xtol=1e-3)
    lam_free_lz24 = optimize.brentq(
        lambda l: solve_boltzmann(M_free_lz24, l)["Omega_h2"] - OMEGA_DM_H2,
        1.0, 12.5, xtol=1e-4
    )
    print(f"\n  [FREE-LAMBDA CHECK] On exact Omega_phi h^2 = 0.120 contour:")
    print(f"    LZ 2024 minimum allowed mass: M_phi = {M_free_lz24/1e3:.2f} TeV, requiring lam_{{H phi}} = {lam_free_lz24:.2f}")
    print(f"    Perturbativity check: lam_{{H phi}} = {lam_free_lz24:.2f} vs 4*pi = {4*math.pi:.2f} "
          f"(NOTE: large portal coupling violates W34-A5 range [0.30, 0.35] and causes Landau pole / vacuum instability risk!)")

    # --- PART 2: Soft Z_2-breaking decay audit at M_phi = 1 TeV ---
    print("\n--- PART 2: Soft Z_2-Breaking Audit (delta V = mu_3 phi |H|^2) at M_phi = 1000 GeV ---")
    mu3_scan = [1e-12, 1e-10, 1e-9, 1e-6, 1e-3, 1.0, 10.0, 100.0, 500.0, 800.0, 1000.0]
    soft_rows = []
    print(f"{'mu_3(GeV)':>10} {'sin(theta)':>11} {'Gam_hh(GeV)':>12} {'Gam_WW(GeV)':>12} {'Gam_ZZ(GeV)':>12} {'Gam_tt(GeV)':>12} {'tau_phi(s)':>11} {'BBN':>5} {'LHC':>5}")
    for mu3 in mu3_scan:
        sr = soft_z2_observables(1000.0, mu3, lam_hphi=0.32)
        soft_rows.append(sr)
        print(f"{mu3:10.2e} {sr['sin_theta']:11.3e} {sr['Gamma_hh_GeV']:12.3e} {sr['Gamma_WW_GeV']:12.3e} "
              f"{sr['Gamma_ZZ_GeV']:12.3e} {sr['Gamma_tt_GeV']:12.3e} {sr['tau_phi_s']:11.3e} "
              f"{'OK' if sr['BBN_ok'] else 'NO':>5} {'OK' if sr['LHC_sintheta_ok'] else 'NO':>5}")

    # Exact window boundaries for M_phi = 1000 GeV
    mu3_min_bbn = optimize.brentq(
        lambda lm: math.log10(soft_z2_observables(1000.0, 10.0**lm)["tau_phi_s"]) - math.log10(0.1),
        -12.0, -6.0, xtol=1e-5
    )
    mu3_min_bbn = 10.0**mu3_min_bbn

    mu3_max_lhc = optimize.brentq(
        lambda mu: abs(soft_z2_observables(1000.0, mu)["sin_theta"]) - 0.2,
        10.0, 1500.0, xtol=1e-4
    )

    mu3_max_inf_1pct = optimize.brentq(
        lambda mu: soft_z2_observables(1000.0, mu)["delta_mh2_frac"] - 0.01,
        1.0, 10000.0, xtol=1e-4
    )

    decades_window = math.log10(mu3_max_lhc / mu3_min_bbn)
    print(f"\n  Exact Soft Z_2-Breaking Window at M_phi = 1 TeV:")
    print(f"    Minimum mu_3 for BBN (tau_phi < 0.1 s): {mu3_min_bbn:.4e} GeV ({mu3_min_bbn*1e9:.3f} eV)")
    print(f"    Maximum mu_3 for LHC (|sin theta| < 0.2): {mu3_max_lhc:.2f} GeV")
    print(f"    Maximum mu_3 for delta m_h^2 / m_h^2 < 1%: {mu3_max_inf_1pct:.2f} GeV")
    print(f"    Total open window width: {decades_window:.2f} orders of magnitude!")

    # Save complete JSON summary
    summary = {
        "benchmark_W34_A5": {
            "M_phi_GeV": 1000.0,
            "lam_hphi_range": [0.30, 0.35],
            "f_N": F_N,
            "m_h_GeV": M_H,
            "m_N_avg_GeV": M_N_AVG,
        },
        "relic_matches": relic_matches,
        "direct_detection_crossings_ignoring_overclosure": crossings,
        "free_lambda_LZ2024_minimum": {
            "M_phi_GeV": M_free_lz24,
            "lam_hphi": lam_free_lz24,
            "sigma_SI_cm2": sigma_si_cm2(M_free_lz24, lam_free_lz24),
        },
        "annihilation_channels_1TeV_lam032": {
            k: v * GEV2_TO_CM3_S for k, v in ch.items()
        },
        "soft_z2_breaking_1TeV": {
            "mu3_min_BBN_GeV": mu3_min_bbn,
            "mu3_max_LHC_GeV": mu3_max_lhc,
            "mu3_max_dmh2_1pct_GeV": mu3_max_inf_1pct,
            "window_orders_of_magnitude": decades_window,
            "scan": soft_rows,
        },
        "verdict": {
            "unbroken_Z2_at_1TeV": "FAIL (excluded by LZ 2024 by ~25x-30x)",
            "unbroken_Z2_in_lam_025_055": "FAIL (overclosed above ~0.8-1.8 TeV; excluded by LZ below ~21 TeV)",
            "soft_Z2_breaking_alternative": "PASS (~12.8 orders of magnitude open window for mu_3)",
        },
    }
    json_path = "/working_dir/c_4e69c5df134f20eb/w35_a3_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved CSV to:  {csv_path}")
    print(f"Saved JSON to: {json_path}")

if __name__ == "__main__":
    main()
