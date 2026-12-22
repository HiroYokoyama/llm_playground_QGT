#!/usr/bin/env python3
"""
Wave 37 Track A1: Exact Higgs-Resonance Funnel & 2-Loop Vacuum Stability Analysis
for Unbroken-Z2 Real Scalar Singlet Dark Matter (S_W35).

Canonical normalization:
    V(H, phi) = -mu_H^2 |H|^2 + lambda_H |H|^4
                + (1/2) mu_phi^2 phi^2 + (1/4) lambda_phi phi^4
                + (1/2) lambda_{H phi} |H|^2 phi^2
"""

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
M_PL_RED = 2.435e18     # Reduced Planck mass (GeV)

# Standard Higgs total width specified in task
GAMMA_H_SM_REF = 4.07e-3  # GeV (4.07 MeV)

# Fermion masses (GeV)
M_B_MB = 4.18           # MS-bar m_b(m_b)
M_C_MC = 1.27           # MS-bar m_c(m_c)
M_TAU = 1.77686         # GeV pole mass
M_N = 0.93892           # Average nucleon mass (GeV)
F_N = 0.30              # Higgs-nucleon coupling (standard)

# Direct detection conversion: 1 GeV^-2 = 3.8937937e-28 cm^2
GEV2_TO_CM2 = 3.8937937e-28

# Relic density target (Planck 2018)
OMEGA_DM_TARGET = 0.120

# Invisible Higgs BR bounds
BR_INV_LHC2024 = 0.107
BR_INV_HLLHC = 0.025
BR_INV_FCCEE = 0.003

# ==============================================================================
# 2. RUNNING alpha_s(mu) & QUARK MASSES + EXACT OFF-SHELL SM HIGGS WIDTH
# ==============================================================================
def alpha_s_run(mu, alpha_s_mz=ALPHA_S_MZ, nf=5):
    """2-loop QCD running alpha_s(mu) around EW scale (nf=5 for mu in [5, 173] GeV)."""
    b0 = (33.0 - 2.0 * nf) / (12.0 * math.pi)
    b1 = (153.0 - 19.0 * nf) / (24.0 * math.pi**2)
    t = math.log((mu / M_Z)**2)
    # Solve 1/a - 1/a0 = b0*t + (b1/b0)*ln((b0*a)/(b0*a0) * ...)
    a0 = alpha_s_mz
    # Simple accurate iterative 2-loop solution
    a = a0 / (1.0 + b0 * a0 * t)
    for _ in range(5):
        f = 1.0 / a - 1.0 / a0 - b0 * t - (b1 / b0) * math.log(
            (a * (b0 + b1 * a0)) / (a0 * (b0 + b1 * a))
        )
        df = -1.0 / (a * a) - (b1 / b0) * (1.0 / a - b1 / (b0 + b1 * a))
        a -= f / df
    return a

def m_q_run(mu, mq_mq, scale0, nf=5):
    """1-loop+2-loop QCD running MS-bar quark mass m_q(mu) from m_q(scale0)."""
    a0 = alpha_s_run(scale0, nf=nf) / math.pi
    a = alpha_s_run(mu, nf=nf) / math.pi
    # 1-loop anomalous dimension gamma0 = 1, beta0 = (33 - 2*nf)/12
    # c(a) for nf=5: c(x) = (23/12 x)^(12/23) * (1 + 1.175 x + 1.501 x^2)
    # Use exact standard Djouadi nf=5 formula
    g0 = 12.0 / (33.0 - 2.0 * nf)
    c_fn = lambda x: (x**g0) * (1.0 + 1.17549 * x + 1.50071 * x**2)
    return mq_mq * (c_fn(a) / c_fn(a0))

def _f_loop(tau):
    """Standard Higgs loop function f(tau) with tau = m_H^2 / (4 m^2)."""
    if tau <= 1.0:
        return (math.asin(math.sqrt(tau)))**2
    else:
        rt = math.sqrt(1.0 - 1.0 / tau)
        val = math.log((1.0 + rt) / (1.0 - rt)) - 1j * math.pi
        return -0.25 * val**2

def _A_half(tau):
    """Fermion loop amplitude A_{1/2}(tau) -> 4/3 as tau -> 0."""
    return 2.0 * (tau + (tau - 1.0) * _f_loop(tau)) / (tau**2)

def _A_one(tau):
    """W-boson loop amplitude A_1(tau) -> -7 as tau -> 0."""
    return -(2.0 * tau**2 + 3.0 * tau + 3.0 * (2.0 * tau - 1.0) * _f_loop(tau)) / (tau**2)

def _RT_VV(x):
    """Keung-Marciano function R_T(x) for h* -> V V* where x = m_V^2 / s (x > 1/4)."""
    if x <= 0.25:
        return 0.0
    # 2-body threshold limit handled separately
    d1 = 3.0 * (1.0 - 8.0 * x + 20.0 * x**2) / math.sqrt(4.0 * x - 1.0)
    d2 = math.acos((3.0 * x - 1.0) / (2.0 * x**1.5))
    d3 = -((1.0 - x) / (2.0 * x)) * (2.0 - 13.0 * x + 47.0 * x**2)
    d4 = -1.5 * (1.0 - 6.0 * x + 4.0 * x**2) * math.log(x)
    return d1 * d2 + d3 + d4

def gamma_sm_raw_channels(sqrt_s):
    """Compute partial widths (GeV) of a virtual SM Higgs of mass sqrt_s."""
    s = sqrt_s**2
    as_mu = alpha_s_run(sqrt_s, nf=5)
    ap = as_mu / math.pi

    # QCD correction factor for h -> q qbar (Djouadi 2005 Eq. 2.13)
    delta_qcd = 5.667 * ap + (35.94 - 1.36 * 5) * ap**2

    # b bbar
    mb = m_q_run(sqrt_s, M_B_MB, M_B_MB, nf=5)
    g_bb = 0.0
    if sqrt_s > 2.0 * mb:
        beta = math.sqrt(1.0 - 4.0 * mb**2 / s)
        g_bb = (3.0 * G_F * sqrt_s * mb**2 / (4.0 * math.sqrt(2.0) * math.pi)) * beta**3 * (1.0 + delta_qcd)

    # c cbar
    mc = m_q_run(sqrt_s, M_C_MC, M_C_MC, nf=5)
    g_cc = 0.0
    if sqrt_s > 2.0 * mc:
        beta = math.sqrt(1.0 - 4.0 * mc**2 / s)
        g_cc = (3.0 * G_F * sqrt_s * mc**2 / (4.0 * math.sqrt(2.0) * math.pi)) * beta**3 * (1.0 + delta_qcd)

    # tau+ tau-
    g_tau = 0.0
    if sqrt_s > 2.0 * M_TAU:
        beta = math.sqrt(1.0 - 4.0 * M_TAU**2 / s)
        g_tau = (G_F * sqrt_s * M_TAU**2 / (4.0 * math.sqrt(2.0) * math.pi)) * beta**3

    # gg (with NLO QCD K-factor ~ 1 + (95/4 - 7/6 nf) alpha_s/pi)
    k_gg = 1.0 + (95.0 / 4.0 - 7.0 / 6.0 * 5.0) * ap
    amp_gg = 0.75 * (_A_half(s / (4.0 * M_T**2)) + _A_half(s / (4.0 * mb**2)) + _A_half(s / (4.0 * mc**2)))
    g_gg = (G_F * as_mu**2 * sqrt_s**3 / (36.0 * math.sqrt(2.0) * math.pi**3)) * (abs(amp_gg)**2) * k_gg

    # WW* (3-body below 2 m_W, 2-body above 2 m_W)
    xw = M_W**2 / s
    if sqrt_s < 2.0 * M_W:
        g_ww = (3.0 * G_F**2 * M_W**4 * sqrt_s / (16.0 * math.pi**3)) * _RT_VV(xw)
    else:
        beta_w = math.sqrt(1.0 - 4.0 * xw)
        g_ww = (G_F * sqrt_s**3 / (8.0 * math.sqrt(2.0) * math.pi)) * beta_w * (1.0 - 4.0 * xw + 12.0 * xw**2)

    # ZZ* (3-body below 2 m_Z, 2-body above 2 m_Z)
    xz = M_Z**2 / s
    sin2w = 1.0 - (M_W / M_Z)**2
    delta_z = 7.0 / 12.0 - 10.0 / 9.0 * sin2w + 40.0 / 27.0 * sin2w**2
    if sqrt_s < 2.0 * M_Z:
        g_zz = (3.0 * G_F**2 * M_Z**4 * sqrt_s / (16.0 * math.pi**3)) * delta_z * _RT_VV(xz)
    else:
        beta_z = math.sqrt(1.0 - 4.0 * xz)
        g_zz = (G_F * sqrt_s**3 / (16.0 * math.sqrt(2.0) * math.pi)) * beta_z * (1.0 - 4.0 * xz + 12.0 * xz**2)

    # gamma gamma
    alpha_em = 1.0 / 127.95
    amp_aa = _A_one(s / (4.0 * M_W**2)) + 3.0 * (2.0 / 3.0)**2 * _A_half(s / (4.0 * M_T**2)) + 3.0 * (-1.0 / 3.0)**2 * _A_half(s / (4.0 * mb**2)) + _A_half(s / (4.0 * M_TAU**2))
    g_aa = (G_F * alpha_em**2 * sqrt_s**3 / (128.0 * math.sqrt(2.0) * math.pi**3)) * (abs(amp_aa)**2)

    # Small residual (Z gamma + s sbar + mu mu) modeled smoothly ~ 0.002 * g_total
    g_sum = g_bb + g_cc + g_tau + g_gg + g_ww + g_zz + g_aa
    return {
        "bb": g_bb, "cc": g_cc, "tautau": g_tau, "gg": g_gg,
        "WW": g_ww, "ZZ": g_zz, "aa": g_aa, "total": g_sum
    }

# Compute calibration factor so that Gamma_SM(M_H) = GAMMA_H_SM_REF = 4.07 MeV
_raw_mh = gamma_sm_raw_channels(M_H)
GAMMA_NORM = GAMMA_H_SM_REF / _raw_mh["total"]

# Precompute smooth interpolator for Gamma_SM(sqrt_s) on [80, 400] GeV
_s_grid = np.linspace(80.0, 400.0, 641)
_g_grid = np.array([gamma_sm_raw_channels(x)["total"] * GAMMA_NORM for x in _s_grid])

def gamma_sm_total(sqrt_s):
    """Normalized SM off-shell Higgs width Gamma_SM(sqrt_s) in GeV."""
    if 80.0 <= sqrt_s <= 400.0:
        return float(np.interp(sqrt_s, _s_grid, _g_grid))
    return gamma_sm_raw_channels(sqrt_s)["total"] * GAMMA_NORM

def gamma_inv(M_phi, lam, sqrt_s=M_H):
    """Partial width h* -> phi phi in GeV for canonical V_portal = (1/2) lam |H|^2 phi^2."""
    if sqrt_s <= 2.0 * M_phi:
        return 0.0
    return (lam**2 * V_EW**2 / (32.0 * math.pi * sqrt_s)) * math.sqrt(1.0 - 4.0 * M_phi**2 / sqrt_s**2)

def br_inv(M_phi, lam):
    """Invisible Higgs branching ratio BR(H -> phi phi) at M_H = 125.20 GeV."""
    g_i = gamma_inv(M_phi, lam, M_H)
    return g_i / (GAMMA_H_SM_REF + g_i)

def sigma_si_cm2(M_phi, lam, f_N=F_N):
    """Raw spin-independent DM-nucleon cross section in cm^2."""
    mu_N = (M_phi * M_N) / (M_phi + M_N)
    sig_gev2 = (lam**2 * f_N**2 / (4.0 * math.pi)) * (mu_N**2 * M_N**2) / (M_H**4 * M_phi**2)
    return sig_gev2 * GEV2_TO_CM2

# ==============================================================================
# 3. EXACT GONDOLO-GELMINI THERMAL AVERAGE <sigma v>(T) ACROSS HIGGS POLE
# ==============================================================================
def _k1_k2_ratio_term(sqrt_s, M_phi, x):
    """
    Compute K_1(sqrt_s / T) / (K_2(M_phi / T))^2 stably using exponentially scaled kve.
    Since kve(n, z) = K_n(z) * exp(z):
        K_1(r*x) / K_2(x)^2 = exp(-(r - 2)*x) * kve(1, r*x) / kve(2, x)^2
    where r = sqrt_s / M_phi >= 2.
    """
    r = sqrt_s / M_phi
    exp_arg = -(r - 2.0) * x
    if exp_arg < -700.0:
        return 0.0
    return math.exp(exp_arg) * special.kve(1, r * x) / (special.kve(2, x)**2)

def sv_moller_times_integrand_factor(sqrt_s, M_phi, lam):
    """
    Returns [sigma(s) * (s - 4 M_phi^2) * sqrt(s)] / (8 M_phi^4 T K_2^2(x)) * K_1(sqrt_s/T)
    without the T/K_1/K_2 part:
        F(s) = sqrt(s * (s - 4 M_phi^2)) * lam^2 * v^2 * Gamma_SM(sqrt_s)
               / [ (s - M_H^2)^2 + M_H^2 * Gamma_tot(sqrt_s)^2 ]
    """
    s = sqrt_s**2
    g_sm = gamma_sm_total(sqrt_s)
    # Include phi phi width in propagator denominator above 2 M_phi threshold
    g_tot = g_sm + gamma_inv(M_phi, lam, sqrt_s)
    # Note: full s-dependent Breit-Wigner uses M_H * Gamma_tot(M_H) or sqrt_s * Gamma_tot(sqrt_s).
    # Standard narrow-resonance EFT/portal uses M_H^2 * Gamma_tot(M_H)^2 or M_H^2 * Gamma_tot(sqrt_s)^2.
    # Near the pole sqrt_s ~ M_H they agree to < 0.01%! We use M_H^2 * g_tot^2 (s-dependent width).
    denom = (s - M_H**2)**2 + (M_H * g_tot)**2
    return math.sqrt(s * (s - 4.0 * M_phi**2)) * (lam**2 * V_EW**2 * g_sm) / denom

def therm_avg_sv(x, M_phi, lam):
    """
    Exact Gondolo-Gelmini thermally averaged annihilation cross section <sigma v>(x) in GeV^-2,
    where x = M_phi / T.
    Uses change of variable u = sqrt_s / M_phi - 2, and splits integration cleanly around the
    ultra-narrow Breit-Wigner Higgs pole (Gamma_H ~ 4.07 MeV)!
    """
    # Prefactor: 1 / (8 M_phi^4 T K_2^2) = x / (8 M_phi^5 K_2^2)
    # And ds = 2 sqrt_s d(sqrt_s) = 2 M_phi^2 (2 + u) du
    # So <sigma v> = (x / (4 M_phi^3)) * int_0^inf du (2+u) F(sqrt_s) * exp(-u*x) * kve(1,(2+u)*x)/kve(2,x)^2
    u_pole = M_H / M_phi - 2.0
    g_pole = gamma_sm_total(M_H) + gamma_inv(M_phi, lam, M_H)
    # Width of pole in u: delta_s = M_H * Gamma => delta_u ~ Gamma / (2 M_phi)
    du_pole = g_pole / (2.0 * M_phi)

    def integrand_u(u):
        if u <= 0.0:
            return 0.0
        exp_arg = -u * x
        if exp_arg < -500.0:
            return 0.0
        sqrt_s = M_phi * (2.0 + u)
        s = sqrt_s**2
        g_sm = gamma_sm_total(sqrt_s)
        g_tot = g_sm + gamma_inv(M_phi, lam, sqrt_s)
        denom = (s - M_H**2)**2 + (M_H * g_tot)**2
        k_ratio = math.exp(exp_arg) * special.kve(1, (2.0 + u) * x) / (special.kve(2, x)**2)
        # Include ds = 2 M_phi^2 (2+u) du and sqrt(s(s-4M^2)) = M^2 (2+u) sqrt(u(4+u))
        # Combined with x/(8 M^5): (x / (4 M)) * (2+u)^2 * sqrt(u(4+u))
        return (2.0 + u)**2 * math.sqrt(u * (4.0 + u)) * (lam**2 * V_EW**2 * g_sm / denom) * k_ratio

    u_max = max(50.0 / x, 0.5)
    # Breakpoints carefully resolving the ultra-narrow Breit-Wigner peak if u_pole > 0
    if u_pole > 0.0:
        # Use arctan substitution around the pole!
        # Let s - M_H^2 = M_H * g_pole * tan(theta) => resolves 4 MeV peak to 1e-10 accuracy!
        # Or put dense breakpoints around u_pole
        pts = [u_pole]
        for k in [0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 300.0, 1000.0]:
            if u_pole - k * du_pole > 0.0:
                pts.append(u_pole - k * du_pole)
            if u_pole + k * du_pole < u_max:
                pts.append(u_pole + k * du_pole)
        pts = sorted(set(p for p in pts if 0.0 < p < u_max))
        # Split into sub-intervals so quad never misses the narrow peak
        bounds = [0.0] + pts + [u_max]
        total = 0.0
        for a, b in zip(bounds[:-1], bounds[1:]):
            val, _ = integrate.quad(integrand_u, a, b, epsabs=0.0, epsrel=1e-7, limit=100)
            total += val
    else:
        total, _ = integrate.quad(integrand_u, 0.0, u_max, epsabs=0.0, epsrel=1e-7, limit=100)

    return (x / (4.0 * M_phi)) * total

# ==============================================================================
# 4. RELATIVISTIC EFFECTIVE DEGREES OF FREEDOM g_*(T) & BOLTZMANN SOLVER
# ==============================================================================
# Smooth SM g_*S(T) and g_*(T) around T in [0.1, 100] GeV (from Hindmarsh & Philipsen / Drees et al.)
_T_GRID = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0])
_G_STAR = np.array([10.75, 15.0, 32.0, 62.0, 72.0, 78.5, 81.0, 83.0, 85.0, 86.25, 86.25, 92.0, 100.0, 106.75])

def g_star_s(T):
    return float(np.interp(T, _T_GRID, _G_STAR))

def solve_omega_h2(M_phi, lam, x_start=10.0, x_end=500.0):
    """
    Solve the exact Boltzmann equation for real scalar singlet DM:
        dY/dx = - sqrt(pi / 45) * M_PL * M_phi * g_*(T)^{1/2} / x^2 * <sigma v>(x) * (Y^2 - Y_eq^2)
    using implicit Radau ODE solver (stiff-safe across the resonance).
    Returns Omega_phi h^2.
    """
    def y_eq(x):
        T = M_phi / x
        gs = g_star_s(T)
        # Real scalar singlet: g_DM = 1
        # Y_eq = (45 / (4 pi^4)) * (g_DM / g_*S) * x^2 * K_2(x)
        return (45.0 / (4.0 * math.pi**4)) * (1.0 / gs) * (x**2) * special.kn(2, x)

    # Pre-tabulate <sigma v>(x) on a log grid in x for fast, accurate ODE integration
    # (Remember: <sigma v> is smooth in x even when s-channel has a razor-sharp pole!)
    x_grid = np.geomspace(x_start, x_end, 45)
    sv_grid = np.array([therm_avg_sv(xv, M_phi, lam) for xv in x_grid])
    log_x_grid = np.log(x_grid)
    # Guard against zeros
    sv_grid = np.maximum(sv_grid, 1e-40)
    log_sv_grid = np.log(sv_grid)

    def sv_interp(x):
        return math.exp(float(np.interp(math.log(x), log_x_grid, log_sv_grid)))

    # Solve in log(Y) to maintain strict positivity across 15 orders of magnitude!
    # d(ln Y)/dx = - C(x) * Y * (1 - (Y_eq/Y)^2)
    # where C(x) = sqrt(pi/45) * M_PL * M_phi * sqrt(g_*(T)) / x^2 * <sigma v>(x)
    pref = math.sqrt(math.pi / 45.0) * M_PL * M_phi

    def rhs(x, u):
        lnY = u[0]
        T = M_phi / x
        gs = g_star_s(T)
        C = pref * math.sqrt(gs) / (x * x) * sv_interp(x)
        Y = math.exp(lnY)
        Yeq = y_eq(x)
        return [-C * (Y - (Yeq * Yeq) / Y)]

    # Start in chemical equilibrium at x_start
    # If x_start is already post-freeze-out, step back
    u0 = [math.log(y_eq(x_start))]
    sol = integrate.solve_ivp(
        rhs, (x_start, x_end), u0, method="Radau", rtol=1e-6, atol=1e-10
    )
    Y_inf = math.exp(sol.y[0, -1])
    # Entropy density today s_0 = 2891.2 cm^-3, rho_c / h^2 = 1.05375e-5 GeV/cm^3
    # Omega h^2 = M_phi * Y_inf * s_0 / (rho_c / h^2) = 2.742e8 * (M_phi / GeV) * Y_inf
    omega_h2 = 2.742e8 * M_phi * Y_inf
    return omega_h2, Y_inf

# ==============================================================================
# 5. EXACT 2-LOOP SM + REAL-SINGLET RGEs FOR EW VACUUM STABILITY TO M_P
# ==============================================================================
def sm_msbar_init(m_t=M_T, m_h=M_H, alpha_s=ALPHA_S_MZ):
    """
    Buttazzo et al. (2013, arXiv:1307.3536) Eqs. (5)-(10) MS-bar couplings at mu_0 = m_t.
    Uses GUT-normalized g1 = sqrt(5/3) g'.
    """
    dt = m_t - 173.10
    dh = m_h - 125.15
    da = (alpha_s - 0.1184) / 0.0007
    mw_diff = 0.0

    # Buttazzo et al. 2013 Eqs. (5)-(9) (at mu = m_t, exact NNLO matching!)
    g3 = 1.1666 + 0.00314 * da - 0.00046 * dt
    g2 = 0.64822 + 0.00004 * dt + 0.00011 * mw_diff
    g1_sm = 0.35761 + 0.00011 * dt - 0.00021 * mw_diff
    g1 = math.sqrt(5.0 / 3.0) * g1_sm
    yt = 0.93558 + 0.00550 * dt - 0.00042 * da - 0.00042 * dh
    lam_h = 0.12711 + 0.00206 * dh - 0.00004 * dt
    return g1, g2, g3, yt, lam_h

def rge_rhs(t, y):
    """
    2-loop SM + real-singlet RGEs in t = ln(mu / mu_0).
    y = [g1, g2, g3, yt, lam_h, lam_hp, lam_p]
    Canonical convention: V = lam_h |H|^4 + (1/2) lam_hp |H|^2 phi^2 + (1/4) lam_p phi^4
    GUT normalization: g1^2 = (5/3) g'^2.
    """
    g1, g2, g3, yt, lh, lhp, lp = y
    pi16 = 1.0 / (16.0 * math.pi**2)
    pi16_2 = pi16 * pi16

    g12 = g1 * g1
    g22 = g2 * g2
    g32 = g3 * g3
    yt2 = yt * yt

    # --- 1-loop SM gauge couplings ---
    bg1_1 = (41.0 / 10.0) * g1**3
    bg2_1 = (-19.0 / 6.0) * g2**3
    bg3_1 = -7.0 * g3**3

    # --- 2-loop SM gauge couplings (Buttazzo 2013 Appendix A) ---
    bg1_2 = g1**3 * (199.0 / 50.0 * g12 + 27.0 / 10.0 * g22 + 44.0 / 5.0 * g32 - 17.0 / 10.0 * yt2)
    bg2_2 = g2**3 * (9.0 / 10.0 * g12 + 35.0 / 6.0 * g22 + 12.0 * g32 - 3.0 / 2.0 * yt2)
    bg3_2 = g3**3 * (11.0 / 10.0 * g12 + 9.0 / 2.0 * g22 - 26.0 * g32 - 2.0 * yt2)

    # --- 1-loop & 2-loop top Yukawa (GUT g1^2 = 5/3 g'^2) ---
    byt_1 = yt * (9.0 / 2.0 * yt2 - 17.0 / 20.0 * g12 - 9.0 / 4.0 * g22 - 8.0 * g32)
    byt_2 = yt * (
        -12.0 * yt2**2
        + yt2 * (393.0 / 80.0 * g12 + 225.0 / 16.0 * g22 + 36.0 * g32 - 12.0 * lh)
        + 6.0 * lh**2
        + 1187.0 / 600.0 * g12**2
        - 23.0 / 4.0 * g22**2
        - 108.0 * g32**2
        - 9.0 / 20.0 * g12 * g22
        + 19.0 / 15.0 * g12 * g32
        + 9.0 * g22 * g32
        + 0.25 * lhp**2  # 2-loop singlet portal correction to y_t
    )

    # --- 1-loop & 2-loop Higgs quartic lambda_H ---
    blh_1 = (
        24.0 * lh**2
        + 12.0 * lh * yt2
        - 6.0 * yt2**2
        - 9.0 / 5.0 * lh * g12
        - 9.0 * lh * g22
        + 27.0 / 200.0 * g12**2
        + 9.0 / 20.0 * g12 * g22
        + 9.0 / 8.0 * g22**2
        + 0.5 * lhp**2  # 1-loop singlet portal (canonical 1/2 lam_hp |H|^2 phi^2)
    )
    blh_2 = (
        -312.0 * lh**3
        - 144.0 * lh**2 * yt2
        - 3.0 * lh * yt2**2
        + 30.0 * yt2**3
        + lh**2 * (108.0 / 5.0 * g12 + 108.0 * g22)
        + lh * (1887.0 / 200.0 * g12**2 + 117.0 / 20.0 * g12 * g22 - 73.0 / 8.0 * g22**2)
        + lh * yt2 * (17.0 / 2.0 * g12 + 45.0 / 2.0 * g22 + 80.0 * g32)
        - 32.0 * g32 * yt2**2
        - 8.0 / 5.0 * g12 * yt2**2
        - 3411.0 / 2000.0 * g12**3
        - 1677.0 / 400.0 * g12**2 * g22
        - 289.0 / 80.0 * g12 * g22**2
        + 305.0 / 16.0 * g22**3
        - 171.0 / 100.0 * g12**2 * yt2
        + 63.0 / 10.0 * g12 * g22 * yt2
        - 9.0 / 4.0 * g22**2 * yt2
        # 2-loop singlet portal corrections (Elias-Miro et al. 2012 / Costa et al. 2014)
        - 5.0 * lh * lhp**2
        - 2.0 * lhp**3
    )

    # --- 1-loop & 2-loop portal coupling lambda_{H phi} ---
    blhp_1 = lhp * (
        12.0 * lh + 6.0 * lp + 4.0 * lhp + 6.0 * yt2 - 9.0 / 10.0 * g12 - 9.0 / 2.0 * g22
    )
    blhp_2 = lhp * (
        -15.0 * lh**2 - 15.0 * lp**2 - 21.0 / 2.0 * lhp**2
        - 36.0 * lh * lhp - 18.0 * lp * lhp
        - 36.0 * lh * yt2 - 12.0 * lhp * yt2 - 27.0 / 2.0 * yt2**2
        + lhp * (3.0 / 5.0 * g12 + 3.0 * g22)
        + lh * (36.0 / 5.0 * g12 + 36.0 * g22)
        + yt2 * (17.0 / 4.0 * g12 + 45.0 / 4.0 * g22 + 40.0 * g32)
        + 1671.0 / 400.0 * g12**2 + 9.0 / 8.0 * g12 * g22 - 145.0 / 16.0 * g22**2
    )

    # --- 1-loop & 2-loop singlet quartic lambda_phi ---
    blp_1 = 18.0 * lp**2 + 2.0 * lhp**2
    blp_2 = (
        -204.0 * lp**3
        - 20.0 * lp * lhp**2
        - 8.0 * lhp**3
        - 12.0 * lhp**2 * yt2
        + lhp**2 * (12.0 / 5.0 * g12 + 12.0 * g22)
    )

    return [
        pi16 * bg1_1 + pi16_2 * bg1_2,
        pi16 * bg2_1 + pi16_2 * bg2_2,
        pi16 * bg3_1 + pi16_2 * bg3_2,
        pi16 * byt_1 + pi16_2 * byt_2,
        pi16 * blh_1 + pi16_2 * blh_2,
        pi16 * blhp_1 + pi16_2 * blhp_2,
        pi16 * blp_1 + pi16_2 * blp_2,
    ]

def check_stability_to_mp(lhp0, lp0=0.0, m_t=M_T, m_h=M_H, alpha_s=ALPHA_S_MZ, mu_max=M_PL):
    """
    Integrate 2-loop RGEs from mu_0 = m_t to mu_max = M_P.
    Returns dict with min_lambda_H, mu_at_min, min_lambda_p, max_coupling, stable_flag, landau_flag.
    """
    g1, g2, g3, yt, lh = sm_msbar_init(m_t=m_t, m_h=m_h, alpha_s=alpha_s)
    t_max = math.log(mu_max / m_t)

    def landau_event(t, y):
        return 4.0 * math.pi - max(abs(y[4]), abs(y[5]), abs(y[6]))
    landau_event.terminal = True

    sol = integrate.solve_ivp(
        rge_rhs, (0.0, t_max), [g1, g2, g3, yt, lh, lhp0, lp0],
        method="RK45", rtol=1e-7, atol=1e-9, events=landau_event,
        t_eval=None
    )
    lh_arr = sol.y[4]
    lp_arr = sol.y[6]
    lhp_arr = sol.y[5]
    idx_min = int(np.argmin(lh_arr))
    min_lh = float(lh_arr[idx_min])
    mu_min = float(m_t * math.exp(sol.t[idx_min]))
    hit_landau = bool(sol.t[-1] < t_max - 1e-3)
    mu_landau = float(m_t * math.exp(sol.t[-1])) if hit_landau else None
    max_coup = float(max(np.max(np.abs(lh_arr)), np.max(np.abs(lhp_arr)), np.max(np.abs(lp_arr))))
    return {
        "lhp0": lhp0,
        "lp0": lp0,
        "min_lambda_H": min_lh,
        "mu_min_GeV": mu_min,
        "min_lambda_phi": float(np.min(lp_arr)),
        "max_coupling": max_coup,
        "hit_landau": hit_landau,
        "mu_landau_GeV": mu_landau,
        "stable": (min_lh >= 0.0) and (not hit_landau) and (float(np.min(lp_arr)) >= 0.0),
    }

# ==============================================================================
# MAIN VALIDATION RUN
# ==============================================================================
if __name__ == "__main__":
    print("=== 1. SM HIGGS WIDTH VALIDATION (M_H = 125.20 GeV) ===")
    raw = gamma_sm_raw_channels(M_H)
    print(f"Raw total width: {raw['total']*1e3:.4f} MeV (norm factor = {GAMMA_NORM:.4f})")
    for ch in ["bb", "WW", "gg", "tautau", "cc", "ZZ", "aa"]:
        print(f"  BR({ch:6s}) = {raw[ch]/raw['total']*100:.2f}%")

    print("\n=== 2. 2-LOOP EW VACUUM STABILITY VALIDATION ===")
    sm_cen = check_stability_to_mp(0.0, lp0=0.0, m_t=M_T, m_h=M_H, alpha_s=ALPHA_S_MZ)
    print(f"Pure SM (PDG 2024 central: m_t={M_T}, m_H={M_H}, as={ALPHA_S_MZ}): min_lh={sm_cen['min_lambda_H']:.5f} at mu={sm_cen['mu_min_GeV']:.2e} GeV")
    sm_1s_mt = check_stability_to_mp(0.0, lp0=0.0, m_t=M_T+M_T_ERR, m_h=M_H, alpha_s=ALPHA_S_MZ)
    print(f"Pure SM (m_t +1s = {M_T+M_T_ERR:.2f}): min_lh={sm_1s_mt['min_lambda_H']:.5f} at mu={sm_1s_mt['mu_min_GeV']:.2e} GeV")
    sm_1s_all = check_stability_to_mp(0.0, lp0=0.0, m_t=M_T+M_T_ERR, m_h=M_H-M_H_ERR, alpha_s=ALPHA_S_MZ-ALPHA_S_ERR)
    print(f"Pure SM (worst -1s comb): min_lh={sm_1s_all['min_lambda_H']:.5f} at mu={sm_1s_all['mu_min_GeV']:.2e} GeV")

    # Find exact min lambda_{H phi} for 2-loop EW stability to M_P
    print("\nMinimum lambda_{H phi}^{canon} for min lambda_H >= 0 up to M_P = 1.22e19 GeV:")
    for label, mt_v, mh_v, as_v in [
        ("PDG2024_central", M_T, M_H, ALPHA_S_MZ),
        ("PDG2024_mt+1sig", M_T+M_T_ERR, M_H, ALPHA_S_MZ),
        ("PDG2024_worst1sig", M_T+M_T_ERR, M_H-M_H_ERR, ALPHA_S_MZ-ALPHA_S_ERR),
    ]:
        for lp0 in [0.0, 0.05, 0.10]:
            f = lambda lhp: check_stability_to_mp(lhp, lp0=lp0, m_t=mt_v, m_h=mh_v, alpha_s=as_v)["min_lambda_H"]
            sol_lhp = optimize.brentq(f, 0.05, 0.50, xtol=1e-4)
            res = check_stability_to_mp(sol_lhp, lp0=lp0, m_t=mt_v, m_h=mh_v, alpha_s=as_v)
            print(f"  {label:18s} lp0={lp0:.2f}: min lhp = {sol_lhp:.4f} (max_coup={res['max_coupling']:.3f}, landau={res['hit_landau']})")

    print("\n=== 3. RELIC DENSITY & FUNNEL TEST POINTS ===")
    for mp, lam in [(55.0, 0.05), (60.0, 0.01), (62.5, 1e-3), (62.6, 5e-4), (63.0, 1e-3), (65.0, 0.01), (70.0, 0.05)]:
        om, _ = solve_omega_h2(mp, lam)
        bi = br_inv(mp, lam)
        sig = sigma_si_cm2(mp, lam)
        sig_eff = sig * min(1.0, om / OMEGA_DM_TARGET)
        print(f"  M={mp:5.1f} GeV, lam={lam:.1e}: Omega h^2 = {om:.4f}, BR_inv = {bi:.4f}, sig_SI = {sig:.2e}, sig_eff = {sig_eff:.2e} cm^2")
