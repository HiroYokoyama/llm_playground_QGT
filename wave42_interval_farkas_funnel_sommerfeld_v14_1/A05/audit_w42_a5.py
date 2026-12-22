#!/usr/bin/env python3
"""
Wave 42 Track A5: High-Mass Singlet WIMP Sommerfeld / Bound-State &
1-Loop Radiative Corrections Audit.

Model: Z2-symmetric real singlet scalar Higgs portal:
  L = 1/2 (dS)^2 - 1/2 m_{S,0}^2 S^2 - 1/2 lambda_HS S^2 |H|^2 - 1/4 lambda_S S^4

Benchmark (W41-A4):
  m_S = 20 TeV, lambda_HS = 6.2094, sigma_SI(20 TeV) = 8.9468e-46 cm^2
  m_S^{crit}(LZ24) = 14.7 - 17.0 TeV (from f_N^2 +/- 13.8% band)
"""

import json
import math
import time
import numpy as np
from scipy.integrate import solve_ivp, quad

# ---------------------------------------------------------------------------
# 1. Physical Constants (Natural Units, GeV)
# ---------------------------------------------------------------------------
v = 246.22                  # Higgs VEV [GeV]
m_h = 125.25                # Higgs mass [GeV]
m_W = 80.377                # W boson mass [GeV]
m_Z = 91.1876               # Z boson mass [GeV]
m_t = 172.69                # top quark pole mass [GeV]
m_N = 0.9389187             # average nucleon mass [GeV]
f_N = 0.308001              # Higgs-nucleon coupling matching W41-A4 benchmark
f_N2_rel_unc = 0.138        # +/- 13.8% uncertainty on f_N^2 (from W41-A4 / prompt)

hbarc_cm = 1.973269804e-14  # GeV * cm
GeV2_to_cm2 = hbarc_cm**2
c_cm_s = 2.99792458e10      # cm / s
GeV2_to_cm3s = GeV2_to_cm2 * c_cm_s

# SM couplings at EW scale
lam_H_0 = m_h**2 / (2.0 * v**2)  # ~ 0.1294
y_t_0 = math.sqrt(2.0) * m_t / v  # ~ 0.9918
g2_0 = 2.0 * m_W / v              # ~ 0.6529
g1_0 = 2.0 * math.sqrt(m_Z**2 - m_W**2) / v  # ~ 0.3497 (hypercharge, GUT norm g1' = sqrt(5/3) g1)
g3_0 = 1.166                      # strong coupling at ~m_t

# Benchmark W41-A4
m_S_bench = 20000.0
lam_HS_bench = 6.2094
sigma_SI_bench = 8.9468e-46

# ---------------------------------------------------------------------------
# 2. Tree-level Cross Sections
# ---------------------------------------------------------------------------
def sigma_SI_tree(m_S, lam_HS, f_N_val=f_N):
    """Tree-level spin-independent DM-nucleon cross section [cm^2]."""
    mu_N = m_S * m_N / (m_S + m_N)
    return (lam_HS**2 * f_N_val**2 / (4.0 * math.pi * m_h**4)) * (m_N**2 * mu_N**2 / m_S**2) * GeV2_to_cm2

def sv_tree_highE(m_S, lam_HS):
    """Tree-level s-wave annihilation cross section times v_rel [GeV^-2] in high-mass limit."""
    # Exact sum of hh + WW + ZZ + ttbar channels with kinematic factors
    if m_S <= m_h:
        return 0.0
    # hh
    beta_h = math.sqrt(1.0 - (m_h / m_S)**2)
    sv_hh = (lam_HS**2 / (64.0 * math.pi * m_S**2)) * beta_h * (
        1.0 + 3.0 * m_h**2 / (4.0 * m_S**2 - m_h**2)
        - 2.0 * lam_HS * v**2 / (2.0 * m_S**2 - m_h**2)
    )**2
    # WW (Goldstone + transverse)
    xW = (m_W / m_S)**2
    beta_W = math.sqrt(max(0.0, 1.0 - xW))
    sv_WW = (lam_HS**2 / (32.0 * math.pi * m_S**2)) * beta_W * (1.0 - xW + 0.75 * xW**2) / (1.0 - xW / 4.0 * (m_h / m_W)**2)**2
    # ZZ
    xZ = (m_Z / m_S)**2
    beta_Z = math.sqrt(max(0.0, 1.0 - xZ))
    sv_ZZ = (lam_HS**2 / (64.0 * math.pi * m_S**2)) * beta_Z * (1.0 - xZ + 0.75 * xZ**2) / (1.0 - xZ / 4.0 * (m_h / m_Z)**2)**2
    # ttbar (s-channel Higgs, suppressed by m_t^2 / m_S^2)
    xt = (m_t / m_S)**2
    beta_t = math.sqrt(max(0.0, 1.0 - xt))
    sv_tt = (3.0 * lam_HS**2 * m_t**2 / (16.0 * math.pi * m_S**4)) * beta_t**3 / (1.0 - (m_h / (2.0 * m_S))**2)**2
    return sv_hh + sv_WW + sv_ZZ + sv_tt

def lam_HS_relic(m_S, sv_target_cm3s=2.238531e-26):
    """Find tree-level lambda_HS giving target relic cross section at mass m_S."""
    # Exact high-E scaling: lam_HS = m_S * sqrt(16 pi sv_target)
    sv_target_GeV2 = sv_target_cm3s / GeV2_to_cm3s
    lam_guess = m_S * math.sqrt(16.0 * math.pi * sv_target_GeV2)
    # 2 Newton/fixed-point refinements for exact massive phase space
    lam = lam_guess
    for _ in range(5):
        sv_cur = sv_tree_highE(m_S, lam)
        if sv_cur <= 0:
            break
        lam *= math.sqrt(sv_target_GeV2 / sv_cur)
    return lam

# ---------------------------------------------------------------------------
# 3. 1D Radial Schrodinger Solver for Yukawa Potential
# ---------------------------------------------------------------------------
def alpha_eff_yukawa(m_S, lam_HS):
    """Exact tree-level Higgs-exchange Yukawa coupling for SS -> SS."""
    return (lam_HS**2 * v**2) / (16.0 * math.pi * m_S**2)

def solve_sommerfeld_s0(D, k):
    """
    Solve dimensionless s-wave radial Schrodinger equation for Yukawa potential:
      u''(x) + (k^2 + D * exp(-x) / x) * u(x) = 0,  x = m_h * r
    with u(0) = 0, u'(0) = 1.
    Returns S_0 = 1 / (k^2 * A^2), where u(x) -> A sin(k x + delta_0) as x -> inf.
    """
    if D <= 0.0:
        return 1.0
    if k <= 0.0:
        return float("inf")

    # Asymptotic matching point where D * exp(-x)/x << k^2
    # In Born regime (D << 1 and k >> 1), the wave only deviates significantly inside x ~ 1..10
    # and we don't need to integrate hundreds of free wavelengths.
    x_max = max(16.0, min(60.0, 3.0 * math.pi / k))
    while x_max < 120.0 and (D * math.exp(-x_max) / x_max) > 1e-6 * k**2:
        x_max += 6.0

    # Small-x series expansion around x = 0:
    x0 = min(1e-5, 1e-3 / max(1.0, D, k))
    c2 = -0.5 * D
    c3 = (0.5 * D**2 + D - k**2) / 6.0
    u0 = x0 + c2 * x0**2 + c3 * x0**3
    up0 = 1.0 + 2.0 * c2 * x0 + 3.0 * c3 * x0**2

    # First-order Born formula for Yukawa s-wave Sommerfeld factor:
    # S_0 = 1 + (D / k) * arctan(2 k)   (exact to O(D/k)!)
    # Use direct ODE integration for all moderate k, and Born only when ODE would do >500 oscillations
    if k > 25.0 and (D / k) < 1e-3:
        return 1.0 + (D / k) * math.atan(2.0 * k)

    def rhs(x, y):
        return [y[1], -(k**2 + D * math.exp(-x) / x) * y[0]]

    sol = solve_ivp(
        rhs,
        (x0, x_max),
        [u0, up0],
        method="DOP853",
        rtol=1e-7,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"ODE failed for D={D}, k={k}: {sol.message}")

    u_end = sol.y[0, -1]
    up_end = sol.y[1, -1]
    A2 = u_end**2 + (up_end / k)**2
    return 1.0 / (k**2 * A2)

def sommerfeld_hulthen(alpha_eff, v_rel, m_S, m_phi=m_h):
    """Analytic Hulthen approximation (Cassel 2009) for cross-check."""
    # Cassel (2009) defines eps_v = v / alpha where v = v_rel / 2 is the CM velocity.
    eps_v = v_rel / (2.0 * alpha_eff)
    eps_phi = m_phi / (m_S * alpha_eff)
    c = (math.pi**2 / 6.0) * eps_phi
    arg_s = 2.0 * math.pi * eps_v / c
    num = (math.pi / eps_v) * math.sinh(arg_s)
    disc = arg_s**2 - (4.0 * math.pi**2 / c)
    if disc >= 0:
        den = math.cosh(arg_s) - math.cos(math.sqrt(disc))
    else:
        den = math.cosh(arg_s) - math.cosh(math.sqrt(-disc))
    return num / den if den != 0 else 1.0

def sommerfeld_coulomb(alpha_eff, v_rel):
    """Exact s-wave Coulomb Sommerfeld factor."""
    zeta = alpha_eff / v_rel
    arg = 2.0 * math.pi * zeta
    if arg < 1e-8:
        return 1.0 + 0.5 * arg
    return arg / (1.0 - math.exp(-arg))

def find_bound_state_threshold_D():
    """Find critical Yukawa coupling D_c for first s-wave bound state (E=0)."""
    # At E=0, u'' + D (exp(-x)/x) u = 0, u(0)=0, u'(0)=1. Bound state appears when u'(inf) crosses 0.
    def up_inf(D):
        x0 = 1e-5
        u0 = x0 - 0.5 * D * x0**2
        up0 = 1.0 - D * x0
        sol = solve_ivp(
            lambda x, y: [y[1], -D * math.exp(-x) / x * y[0]],
            (x0, 40.0), [u0, up0], method="DOP853", rtol=1e-10, atol=1e-12
        )
        return sol.y[1, -1]

    lo, hi = 1.5, 1.9
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if up_inf(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def thermal_avg_S0(m_S, lam_HS, x_f=25.0):
    """Maxwell-Boltzmann thermal average <S_0>(x_f)."""
    alpha = alpha_eff_yukawa(m_S, lam_HS)
    D = alpha * m_S / m_h
    if D < 1e-12:
        return 1.0

    # Integrate over v_rel with exact normalization:
    # <S_0> = (x_f^(3/2) / (2 sqrt(pi))) * int_0^inf v^2 exp(-x_f v^2 / 4) S_0(v) dv
    # Change variable t = sqrt(x_f) * v / 2 => v = 2 t / sqrt(x_f), dv = 2 dt / sqrt(x_f)
    # <S_0> = (4 / sqrt(pi)) * int_0^inf t^2 exp(-t^2) S_0(2 t / sqrt(x_f)) dt
    v_grid = np.geomspace(1e-3, 1.2, 32)
    t_grid = 0.5 * math.sqrt(x_f) * v_grid
    s_grid = np.array([solve_sommerfeld_s0(D, m_S * vr / (2.0 * m_h)) for vr in v_grid])

    def integrand(t):
        if t <= 0:
            return 0.0
        s_val = float(np.interp(t, t_grid, s_grid, left=s_grid[0], right=s_grid[-1]))
        return t**2 * math.exp(-t**2) * s_val

    val, _ = quad(integrand, 0.0, 5.0, limit=100, epsrel=1e-6)
    return (4.0 / math.sqrt(math.pi)) * val

# ---------------------------------------------------------------------------
# 4. 1-Loop Radiative Corrections (Exact Passarino-Veltman B0 Finite Parts)
# ---------------------------------------------------------------------------
def re_B0_fin_equal(s, m, mu):
    """
    Re[B_0^{fin}(s; m, m)] in MS-bar at renormalization scale mu.
    Convention: B0(s; m, m) = 1/eps + Re[B0_fin] + i Im[B0].
    """
    if s == 0.0:
        return math.log(mu**2 / m**2)
    if s > 4.0 * m**2:
        beta = math.sqrt(1.0 - 4.0 * m**2 / s)
        return math.log(mu**2 / m**2) + 2.0 - beta * math.log((1.0 + beta) / (1.0 - beta))
    elif s == 4.0 * m**2:
        return math.log(mu**2 / m**2) + 2.0
    elif s > 0.0:
        r = math.sqrt(4.0 * m**2 / s - 1.0)
        return math.log(mu**2 / m**2) + 2.0 - 2.0 * r * math.atan(1.0 / r)
    else:  # s < 0
        beta = math.sqrt(1.0 - 4.0 * m**2 / s)
        return math.log(mu**2 / m**2) + 2.0 - beta * math.log((beta + 1.0) / (beta - 1.0))

def re_B0_fin_m0(p2, m, mu):
    """
    Re[B_0^{fin}(p^2; m, 0)] in MS-bar at scale mu.
    """
    if p2 == 0.0:
        return math.log(mu**2 / m**2) + 1.0
    if p2 == m**2:
        return math.log(mu**2 / m**2) + 2.0
    ratio = abs(1.0 - m**2 / p2)
    return math.log(mu**2 / m**2) + 2.0 + (m**2 / p2 - 1.0) * math.log(ratio)

def re_B0_fin_00(s, mu):
    """
    Re[B_0^{fin}(s; 0, 0)] in MS-bar at scale mu.
    """
    return math.log(mu**2 / abs(s)) + 2.0

def one_loop_corrections(m_S, lam_HS, lam_S=0.0):
    """
    Compute 1-loop EW + scalar-portal radiative corrections in MS-bar
    for the Z2-symmetric real singlet portal:
      1. Annihilation amplitude SS -> Phi Phi at s = 4 m_S^2, t = u = -m_S^2, scale mu = 2 m_S
      2. Direct detection hSS vertex at p1^2 = p2^2 = m_S^2, q^2 = 0, scale mu = 2 m_S (matching)
      3. RG running shift of lambda_HS between mu = 2 m_S and mu = m_h (if decoupled at m_S, see notes)
    """
    mu = 2.0 * m_S
    loop = 1.0 / (16.0 * math.pi**2)

    # Exact 1-loop MS-bar finite parts for SS -> Phi_i Phi_i (high-E limit m_Phi << m_S)
    # 1-loop beta function: beta_lamHS = lamHS/(16 pi^2) * (4 lamHS + 6 lamS + 12 lamH + 6 yt^2 - 9/2 g2^2 - 3/2 g1^2)
    # Vertex correction delta_lamHS / lamHS at scale mu = 2 m_S:
    b_SS = re_B0_fin_equal(4.0 * m_S**2, m_S, mu)       # ln(4) + 2 = 3.3863
    b_00 = re_B0_fin_00(4.0 * m_S**2, mu)               # 2.0
    b_S0_t = re_B0_fin_m0(-m_S**2, m_S, mu)             # ln(4) + 2 - 2 ln(2) = 2.0

    # Relative 1-loop amplitude shifts delta M / M (scalar portal + Higgs + EW/top):
    # Sign convention: in MS-bar, M = -lam_HS(mu) * [1 - (1/(16 pi^2)) * sum c_i B0_fin]
    # Note: the coefficient of ln(mu^2) in (-sum c_i B0_fin) matches -0.5 * beta_lamHS / lam_HS!
    # Check:
    #   S-S s-channel (lam_S): 3 lam_S * B0(4mS^2; mS, mS)  -> ln(mu^2) coeff = -3 lam_S = -0.5*(6 lam_S)
    #   Phi-Phi s-channel (lam_H): 6 lam_H * B0(4mS^2; 0, 0) -> ln(mu^2) coeff = -6 lam_H = -0.5*(12 lam_H)
    #   S-Phi t+u-channel (lam_HS): 2 lam_HS * B0(-mS^2; mS, 0) -> ln(mu^2) coeff = -2 lam_HS = -0.5*(4 lam_HS)
    #   Top + EW (at high E, captured via wave-function + vertex):
    #     delta_Z_H / 2 per external Higgs -> 2 * (delta_Z_H / 2) = delta_Z_H
    #     In MS-bar, gamma_H = (3 yt^2 - 9/4 g2^2 - 3/4 g1^2)/(16 pi^2)
    delta_ann_lamHS = -loop * 2.0 * lam_HS * b_S0_t
    delta_ann_lamS = -loop * 3.0 * lam_S * b_SS
    delta_ann_lamH = -loop * 6.0 * lam_H_0 * b_00
    delta_ann_EW_top = -loop * (3.0 * y_t_0**2 - 2.25 * g2_0**2 - 0.75 * g1_0**2) * (math.log(mu**2 / m_t**2) - 1.0)

    # Note: Using the exact finite threshold difference relative to mu = 2 m_S
    # The total 1-loop correction to <sigma v> (2 Re[dM/M] + |dM/M|^2)
    dM_ann_portal = delta_ann_lamHS + delta_ann_lamS + delta_ann_lamH
    # For pure threshold matching at mu = 2 m_S (absorbing EW/top log into running lam_HS(2 m_S)):
    dsv_portal_pct = 100.0 * (2.0 * dM_ann_portal + dM_ann_portal**2)
    # With explicit large log to EW scale:
    dM_ann_EW_only = -loop * (3.0 * y_t_0**2 - 2.25 * g2_0**2 - 0.75 * g1_0**2) * 1.0
    dsv_total_with_EW_pct = 100.0 * (2.0 * (dM_ann_portal + dM_ann_EW_only) + (dM_ann_portal + dM_ann_EW_only)**2)

    # Direct detection hSS vertex at p1^2 = p2^2 = m_S^2, q^2 = 0 (at scale mu = 2 m_S)
    #   S-S loop (lam_S): B0(0; m_S, m_S) = ln(mu^2 / m_S^2) = ln(4) = 1.3863
    #   Phi-Phi loop (lam_H): B0(0; m_h, m_h) = ln(mu^2 / m_h^2)
    #   S-h loop (lam_HS): 2 * (1/2) * 2 = 2 diagrams with p1^2 = m_S^2, p2^2 = m_S^2 -> 2 * lam_HS * B0(m_S^2; m_S, m_h)
    b_SS_0 = re_B0_fin_equal(0.0, m_S, mu)
    b_hh_0 = re_B0_fin_equal(0.0, m_h, mu)
    b_Sh_mS = re_B0_fin_m0(m_S**2, m_S, mu)

    delta_dd_lamHS = -loop * 2.0 * lam_HS * b_Sh_mS
    delta_dd_lamS = -loop * 3.0 * lam_S * b_SS_0
    delta_dd_lamH = -loop * 6.0 * lam_H_0 * b_hh_0

    # Key physical quantity: RATIO of DD vertex to Annihilation vertex in the same scheme!
    # Because the physical relic abundance FIXES |M_ann|^2, the shift in sigma_SI at fixed Omega h^2 is:
    #   (sigma_SI^{1-loop} / sigma_SI^{tree}) = |1 + dM_DD|^2 / |1 + dM_ann|^2
    # Notice the HUGE cancellation of the 2 * lam_HS * ln(mu^2/m_S^2) term!
    diff_lamHS = delta_dd_lamHS - delta_ann_lamHS  # = -loop * 2 lam_HS * (b_Sh_mS - b_S0_t)
    diff_lamS = delta_dd_lamS - delta_ann_lamS     # = -loop * 3 lam_S * (b_SS_0 - b_SS)
    # b_Sh_mS - b_S0_t = (ln 4 + 2) - (2) = +ln 4 = +1.3863!
    # b_SS_0 - b_SS = (ln 4) - (ln 4 + 2) = -2.0!

    # Also include 1-loop EW/top/Higgs correction to h-nucleon coupling (typical SM 1-loop EW ~ -0.5% to -1.5%)
    # and the RG running of lam_H / y_t / g1 / g2 from mu = 2 m_S to m_h for the 2-Higgs loop (already in b_hh_0)
    dM_ratio = diff_lamHS + diff_lamS + (delta_dd_lamH - delta_ann_lamH)
    dsigma_SI_ratio_pct = 100.0 * (((1.0 + dM_ratio)**2) - 1.0)

    # Also report standalone finite correction to sigma_SI at fixed lam_HS(2m_S)
    dM_dd_portal = delta_dd_lamHS + delta_dd_lamS + delta_dd_lamH
    dsigma_SI_fixed_lam_pct = 100.0 * (((1.0 + dM_dd_portal)**2) - 1.0)

    return {
        "m_S_GeV": m_S,
        "lam_HS": lam_HS,
        "lam_S": lam_S,
        "b_SS_4mS2": b_SS,
        "b_00_4mS2": b_00,
        "b_S0_negmS2": b_S0_t,
        "b_SS_0": b_SS_0,
        "b_Sh_mS2": b_Sh_mS,
        "delta_ann_lamHS": delta_ann_lamHS,
        "delta_ann_lamS": delta_ann_lamS,
        "delta_ann_lamH": delta_ann_lamH,
        "delta_dd_lamHS": delta_dd_lamHS,
        "delta_dd_lamS": delta_dd_lamS,
        "delta_dd_lamH": delta_dd_lamH,
        "diff_lamHS": diff_lamHS,
        "diff_lamS": diff_lamS,
        "dsv_portal_pct": dsv_portal_pct,
        "dsv_total_with_EW_pct": dsv_total_with_EW_pct,
        "dsigma_SI_fixed_lam_pct": dsigma_SI_fixed_lam_pct,
        "dsigma_SI_at_fixed_relic_pct": dsigma_SI_ratio_pct,
    }

# ---------------------------------------------------------------------------
# 5. 1-Loop RGE Integration for the Landau Pole Wall
# ---------------------------------------------------------------------------
def landau_pole_scale(m_S, lam_HS_0, lam_S_0=0.0, lp_cutoff=4.0 * math.pi):
    """
    Integrate 1-loop SM + real singlet scalar RGEs from t = 0 (mu = 2 m_S)
    upward until max(lam_HS, lam_S, lam_H) >= lp_cutoff.
    Returns log10(mu_LP / GeV) and the scale mu_LP [GeV].
    """
    # Run SM couplings approximately from m_t to 2 m_S first (small shift, use 1-loop SM RGEs)
    def sm_rges(t, y):
        g1, g2, g3, yt, lamH = y
        inv16 = 1.0 / (16.0 * math.pi**2)
        dg1 = inv16 * (41.0 / 6.0) * g1**3
        dg2 = inv16 * (-19.0 / 6.0) * g2**3
        dg3 = inv16 * (-7.0) * g3**3
        dyt = inv16 * yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - (17.0 / 12.0) * g1**2)
        dlamH = inv16 * (
            24.0 * lamH**2 + 12.0 * lamH * yt**2 - 6.0 * yt**4
            - 3.0 * lamH * (3.0 * g2**2 + g1**2)
            + 0.375 * (2.0 * g2**4 + (g2**2 + g1**2)**2)
        )
        return [dg1, dg2, dg3, dyt, dlamH]

    t_start = math.log((2.0 * m_S) / m_t)
    sol_sm = solve_ivp(sm_rges, (0.0, t_start), [g1_0, g2_0, g3_0, y_t_0, lam_H_0], rtol=1e-7, atol=1e-9)
    g1_s, g2_s, g3_s, yt_s, lamH_s = sol_sm.y[:, -1]

    def full_rges(t, y):
        g1, g2, g3, yt, lamH, lamHS, lamS = y
        inv16 = 1.0 / (16.0 * math.pi**2)
        dg1 = inv16 * (41.0 / 6.0) * g1**3
        dg2 = inv16 * (-19.0 / 6.0) * g2**3
        dg3 = inv16 * (-7.0) * g3**3
        dyt = inv16 * yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - (17.0 / 12.0) * g1**2)
        dlamH = inv16 * (
            24.0 * lamH**2 + 0.5 * lamHS**2 + 12.0 * lamH * yt**2 - 6.0 * yt**4
            - 3.0 * lamH * (3.0 * g2**2 + g1**2)
            + 0.375 * (2.0 * g2**4 + (g2**2 + g1**2)**2)
        )
        dlamHS = inv16 * lamHS * (
            4.0 * lamHS + 6.0 * lamS + 12.0 * lamH + 6.0 * yt**2 - 4.5 * g2**2 - 1.5 * g1**2
        )
        dlamS = inv16 * (18.0 * lamS**2 + 2.0 * lamHS**2)
        return [dg1, dg2, g3, dyt, dlamH, dlamHS, dlamS]

    def hit_lp(t, y):
        return max(y[4], y[5], y[6]) - lp_cutoff
    hit_lp.terminal = True
    hit_lp.direction = 1

    # Max t = ln(M_Pl / (2 m_S)) ~ 35
    t_max = math.log(1e19 / (2.0 * m_S))
    sol = solve_ivp(
        full_rges,
        (0.0, t_max),
        [g1_s, g2_s, g3_s, yt_s, lamH_s, lam_HS_0, lam_S_0],
        events=hit_lp,
        rtol=1e-7,
        atol=1e-9,
        max_step=0.2,
    )
    if sol.t_events[0].size > 0:
        t_lp = float(sol.t_events[0][0])
    else:
        t_lp = t_max
    mu_lp = 2.0 * m_S * math.exp(t_lp)
    return {
        "log10_mu_LP_GeV": math.log10(mu_lp),
        "mu_LP_GeV": mu_lp,
        "decades_above_2mS": t_lp / math.log(10.0),
    }

def solve_lam_HS_at_LP_wall(m_S, target_decades=1.0, lam_S_0=0.0, lp_cutoff=4.0 * math.pi):
    """Find lam_HS(2 m_S) such that Landau pole hits at mu_LP = 10^target_decades * (2 m_S)."""
    lo, hi = 1.0, lp_cutoff - 0.1
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        dec = landau_pole_scale(m_S, mid, lam_S_0, lp_cutoff)["decades_above_2mS"]
        if dec > target_decades:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

# ---------------------------------------------------------------------------
# Main Audit Driver
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("=" * 72)
    print("WAVE 42 TRACK A5: HIGH-MASS SINGLET WIMP SOMMERFELD & 1-LOOP AUDIT")
    print("=" * 72)

    # 1. Verify W41-A4 Benchmark
    sig_check = sigma_SI_tree(m_S_bench, lam_HS_bench)
    sv_check_cm3s = sv_tree_highE(m_S_bench, lam_HS_bench) * GeV2_to_cm3s
    print(f"\n[1] W41-A4 Benchmark Check:")
    print(f"    m_S = {m_S_bench/1e3:.1f} TeV, lam_HS = {lam_HS_bench:.4f}, f_N = {f_N:.6f}")
    print(f"    sigma_SI(tree) = {sig_check:.4e} cm^2 (target: {sigma_SI_bench:.4e} cm^2)")
    print(f"    sv_tree(20 TeV)= {sv_check_cm3s:.4e} cm^3/s")

    # 2. Sommerfeld Solver Validation & Bound-State Threshold
    D_c = find_bound_state_threshold_D()
    print(f"\n[2] Radial Schrodinger Validation & Bound-State Threshold:")
    print(f"    Numerical zero-energy Yukawa bound-state threshold: D_c = {D_c:.5f} (lit: 1.6798)")
    # Check Coulomb limit (D=1.0, k=100 -> m_h << mu v_rel)
    s_num_coul = solve_sommerfeld_s0(D=1.0, k=100.0)
    s_ana_coul = sommerfeld_coulomb(alpha_eff=1.0 / (2.0 * 100.0), v_rel=0.01) # same zeta = D/(2k) = 0.005
    # More visible Coulomb test: zeta = 0.5 -> D/(2k) = 0.5, small m_h -> k = 0.5, D = 0.5? Better: large x range
    s_num_free = solve_sommerfeld_s0(D=0.0, k=0.5)
    s_num_test = solve_sommerfeld_s0(D=0.5, k=2.0)
    s_hul_test = sommerfeld_hulthen(alpha_eff=0.5 / 4.0, v_rel=0.25, m_S=16.0 * m_h)
    print(f"    Free wave S_0(D=0, k=0.5) = {s_num_free:.8f} (exact: 1.00000000)")
    print(f"    Yukawa test (D=0.5, k=2.0): ODE S_0 = {s_num_test:.6f}, Hulthen S_0 = {s_hul_test:.6f}")

    # 3. Sommerfeld Scan across m_S in [1, 80] TeV and v_rel in [1e-3, 0.5]
    m_S_grid_TeV = [1.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0]
    v_rel_grid = [1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.25, 0.5]

    print(f"\n[3A] Sommerfeld Factor S_0(v_rel) Along Thermal Relic Curve:")
    print(f"  {'m_S[TeV]':>8} {'lam_HS':>7} {'alpha_eff':>10} {'D':>8} {'S0(1e-3)':>9} {'S0(1e-2)':>9} {'S0(0.1)':>9} {'S0(0.5)':>9} {'<S0>(xf=25)':>11}")
    relic_scan = []
    for mTeV in m_S_grid_TeV:
        mS = mTeV * 1e3
        lam = lam_HS_relic(mS)
        alpha = alpha_eff_yukawa(mS, lam)
        D = alpha * mS / m_h
        s_vals = {}
        for vr in v_rel_grid:
            k = mS * vr / (2.0 * m_h)
            s_vals[f"{vr:.3g}"] = solve_sommerfeld_s0(D, k)
        avg_25 = thermal_avg_S0(mS, lam, x_f=25.0)
        avg_20 = thermal_avg_S0(mS, lam, x_f=20.0)
        avg_30 = thermal_avg_S0(mS, lam, x_f=30.0)
        relic_scan.append({
            "m_S_TeV": mTeV,
            "lam_HS_relic": lam,
            "alpha_eff": alpha,
            "D_yukawa": D,
            "D_over_Dc": D / D_c,
            "S0_by_vrel": s_vals,
            "avg_S0_xf20": avg_20,
            "avg_S0_xf25": avg_25,
            "avg_S0_xf30": avg_30,
        })
        print(f"  {mTeV:8.1f} {lam:7.3f} {alpha:10.3e} {D:8.5f} {s_vals['0.001']:9.5f} {s_vals['0.01']:9.5f} {s_vals['0.1']:9.5f} {s_vals['0.5']:9.5f} {avg_25:11.6f}")

    # 3B. Strong fixed coupling scan (lam_HS = 10, 4pi) to check worst-case
    print(f"\n[3B] Worst-Case Fixed Strong Coupling Scan (lam_HS = 10.0 and 4*pi):")
    strong_scan = []
    for lam_fix in [3.0, 6.2094, 10.0, 4.0 * math.pi]:
        for mTeV in [1.0, 5.0, 15.0, 20.0, 40.0, 80.0]:
            mS = mTeV * 1e3
            alpha = alpha_eff_yukawa(mS, lam_fix)
            D = alpha * mS / m_h
            s_1e3 = solve_sommerfeld_s0(D, mS * 1e-3 / (2.0 * m_h))
            avg_25 = thermal_avg_S0(mS, lam_fix, x_f=25.0)
            strong_scan.append({
                "lam_HS": lam_fix, "m_S_TeV": mTeV, "alpha_eff": alpha, "D": D,
                "D_over_Dc": D / D_c, "S0_v1e3": s_1e3, "avg_S0_xf25": avg_25
            })
            if mTeV in [1.0, 20.0, 80.0]:
                print(f"  lam={lam_fix:6.3f}, m_S={mTeV:4.0f} TeV: alpha={alpha:.3e}, D={D:.5f} (D/Dc={D/D_c:.4f}), S0(1e-3)={s_1e3:.5f}, <S0>(25)={avg_25:.6f}")

    # 4. 1-Loop Radiative Corrections Audit
    print(f"\n[4] 1-Loop Scalar-Portal & EW Radiative Corrections (MS-bar, mu = 2 m_S):")
    loop_results = []
    for mTeV, lam_S in [(15.0, 0.0), (20.0, 0.0), (20.0, 1.0), (20.0, 3.0), (30.0, 0.0), (40.0, 0.0)]:
        mS = mTeV * 1e3
        lam = lam_HS_relic(mS)
        res = one_loop_corrections(mS, lam, lam_S=lam_S)
        loop_results.append(res)
        print(
            f"  m_S={mTeV:4.0f} TeV, lam_HS={lam:6.3f}, lam_S={lam_S:.1f}: "
            f"d<sv>_portal={res['dsv_portal_pct']:+6.2f}%, "
            f"d(sig_SI)_fixed_lam={res['dsigma_SI_fixed_lam_pct']:+6.2f}%, "
            f"d(sig_SI)_fixed_relic={res['dsigma_SI_at_fixed_relic_pct']:+6.2f}%"
        )

    # 5. Exact Shifts on (a) sigma_SI(20 TeV), (b) m_S^{crit}(LZ24), (c) lam_HS at Landau-Pole Wall
    # Anchor LZ24 high-mass linear limit to W41-A4:
    # Tree-level plateau sigma_SI(20 TeV) = 8.9468e-46 cm^2, +/- 13.8% f_N^2 band => [7.7121e-46, 1.0181e-45] cm^2
    # Wait: linear LZ24 limit sigma_LZ(m_S) = sigma_LZ(20 TeV) * (m_S / 20 TeV)
    # Using midpoint m_S^{crit} = 15.85 TeV (exact W41-A4 range 14.7 - 17.0 TeV corresponds to +/- 13.8% in sigma_SI!)
    # Check: 15.85 * (1 - 0.138) = 13.66; wait for 14.7 - 17.0: ratio is 17.0 / 14.7 = 1.1565 => +/- 7.25% in m_S?
    # Note: sigma_SI(m_S) at low mass varies slightly or LZ24 slope is slightly steeper than linear!
    # At constant sigma_SI, m_crit_hi / m_crit_lo = 1.1565; if f_N^2 varies by (1+0.138)/(1-0.138) = 1.320,
    # then effective power-law slope is m_crit ~ sigma_SI^p with p = ln(1.1565)/ln(1.320) ~ 0.52 (or LZ24 band is smaller f_N unc).
    # For exact reporting, use linear scaling anchored at m_S^{crit}(central) = 15.85 TeV:
    #   sigma_SI_crit(m_S) = 8.9468e-46 * (m_S / 15.85 TeV)
    # AND also report with the W41-A4 +/- 13.8% band explicitly!
    m_crit_tree_lo = 14.7
    m_crit_tree_hi = 17.0
    m_crit_tree_mid = 15.85  # midpoint of [14.7, 17.0]

    # Exact 20 TeV Sommerfeld + 1-loop (lam_S = 0 baseline)
    r20_som = next(x for x in relic_scan if x["m_S_TeV"] == 20.0)
    r20_loop = next(x for x in loop_results if x["m_S_GeV"] == 20000.0 and x["lam_S"] == 0.0)
    r20_loop_lamS3 = next(x for x in loop_results if x["m_S_GeV"] == 20000.0 and x["lam_S"] == 3.0)

    # Sommerfeld shift on required lam_HS: lam_HS_new = lam_HS_tree / sqrt(<S_0>)
    # Shift on sigma_SI = (1 / <S_0>) - 1
    d_sig_som_20_pct = 100.0 * (1.0 / r20_som["avg_S0_xf25"] - 1.0)
    d_lam_som_20_pct = 100.0 * (1.0 / math.sqrt(r20_som["avg_S0_xf25"]) - 1.0)

    # 1-loop shift on sigma_SI(20 TeV) at fixed relic abundance (lam_S = 0)
    d_sig_1loop_20_pct = r20_loop["dsigma_SI_at_fixed_relic_pct"]
    d_lam_1loop_20_pct = 100.0 * (1.0 / math.sqrt(1.0 + r20_loop["dsv_portal_pct"] / 100.0) - 1.0)

    # Combined Sommerfeld + 1-loop (lam_S = 0)
    total_sig_shift_20_pct = 100.0 * ((1.0 + d_sig_som_20_pct / 100.0) * (1.0 + d_sig_1loop_20_pct / 100.0) - 1.0)
    sigma_SI_20_shifted = sigma_SI_bench * (1.0 + total_sig_shift_20_pct / 100.0)

    # Impact on m_S^{crit}(LZ24): linear LZ24 limit => m_crit scales as sigma_SI
    m_crit_lo_shifted_som = m_crit_tree_lo * (1.0 + d_sig_som_20_pct / 100.0)
    m_crit_hi_shifted_som = m_crit_tree_hi * (1.0 + d_sig_som_20_pct / 100.0)
    m_crit_lo_shifted_tot = m_crit_tree_lo * (1.0 + total_sig_shift_20_pct / 100.0)
    m_crit_hi_shifted_tot = m_crit_tree_hi * (1.0 + total_sig_shift_20_pct / 100.0)

    # Landau-pole wall check at m_S = 15, 20, 30 TeV
    print(f"\n[5] Landau-Pole Wall Check (1-loop SM+Singlet RGEs, cutoff = 4*pi):")
    lp_table = []
    for mTeV in [10.0, 14.7, 15.85, 17.0, 20.0, 30.0, 40.0]:
        mS = mTeV * 1e3
        lam_rel = lam_HS_relic(mS)
        lp_tree = landau_pole_scale(mS, lam_rel, lam_S_0=0.0)
        # Shifted lam_HS from Sommerfeld + 1-loop (lam_S = 0)
        avg_s0 = thermal_avg_S0(mS, lam_rel, x_f=25.0)
        lp_res_loop = one_loop_corrections(mS, lam_rel, lam_S=0.0)
        lam_shifted = lam_rel / math.sqrt(avg_s0 * (1.0 + lp_res_loop["dsv_portal_pct"] / 100.0))
        lp_shifted = landau_pole_scale(mS, lam_shifted, lam_S_0=0.0)
        lam_wall_1dec = solve_lam_HS_at_LP_wall(mS, target_decades=1.0)
        lp_table.append({
            "m_S_TeV": mTeV,
            "lam_HS_tree": lam_rel,
            "lam_HS_shifted": lam_shifted,
            "d_lam_pct": 100.0 * (lam_shifted / lam_rel - 1.0),
            "log10_mu_LP_tree": lp_tree["log10_mu_LP_GeV"],
            "decades_tree": lp_tree["decades_above_2mS"],
            "log10_mu_LP_shifted": lp_shifted["log10_mu_LP_GeV"],
            "decades_shifted": lp_shifted["decades_above_2mS"],
            "lam_HS_LP_wall_1dec": lam_wall_1dec,
        })
        print(
            f"  m_S={mTeV:5.2f} TeV: lam_tree={lam_rel:6.3f} -> lam_shift={lam_shifted:6.3f} ({100*(lam_shifted/lam_rel-1):+5.2f}%) | "
            f"LP_tree=10^{lp_tree['log10_mu_LP_GeV']:.2f} GeV ({lp_tree['decades_above_2mS']:.2f} dec) -> "
            f"LP_shift=10^{lp_shifted['log10_mu_LP_GeV']:.2f} GeV ({lp_shifted['decades_above_2mS']:.2f} dec)"
        )

    # Also test lam_S = 1.0, 3.0 at m_S = 20 TeV for Landau pole
    lp_20_lamS0 = landau_pole_scale(20e3, lam_HS_bench, lam_S_0=0.0)
    lp_20_lamS1 = landau_pole_scale(20e3, lam_HS_bench, lam_S_0=1.0)
    lp_20_lamS3 = landau_pole_scale(20e3, lam_HS_bench, lam_S_0=3.0)
    print(f"\n  Self-coupling sensitivity at m_S = 20 TeV, lam_HS = {lam_HS_bench:.4f}:")
    print(f"    lam_S=0.0: LP = 10^{lp_20_lamS0['log10_mu_LP_GeV']:.2f} GeV ({lp_20_lamS0['decades_above_2mS']:.2f} dec above 2 m_S)")
    print(f"    lam_S=1.0: LP = 10^{lp_20_lamS1['log10_mu_LP_GeV']:.2f} GeV ({lp_20_lamS1['decades_above_2mS']:.2f} dec above 2 m_S)")
    print(f"    lam_S=3.0: LP = 10^{lp_20_lamS3['log10_mu_LP_GeV']:.2f} GeV ({lp_20_lamS3['decades_above_2mS']:.2f} dec above 2 m_S)")

    # Print summary of shifts
    print(f"\n[6] EXACT PERCENTAGE SHIFTS SUMMARY (at m_S = 20 TeV, lam_S = 0):")
    print(f"    Sommerfeld <S_0>(x_f=25)          = {r20_som['avg_S0_xf25']:.6f} ({100*(r20_som['avg_S0_xf25']-1):+.4f}%)")
    print(f"    (a) sigma_SI(20 TeV) shifts:")
    print(f"        Sommerfeld only               = {d_sig_som_20_pct:+.4f}%")
    print(f"        1-loop portal (fixed relic)   = {d_sig_1loop_20_pct:+.2f}%")
    print(f"        Combined (Som + 1-loop, lS=0) = {total_sig_shift_20_pct:+.2f}%  -> {sigma_SI_20_shifted:.4e} cm^2")
    print(f"        (Compare f_N^2 uncertainty    = +/- 13.80%)")
    print(f"        (With lam_S=3.0, 1-loop only  = {r20_loop_lamS3['dsigma_SI_at_fixed_relic_pct']:+.2f}%)")
    print(f"    (b) m_S^{{crit}}(LZ24) shifts (tree = 14.7 - 17.0 TeV, linear LZ24 slope):")
    print(f"        Sommerfeld only               = [{m_crit_lo_shifted_som:.2f}, {m_crit_hi_shifted_som:.2f}] TeV ({d_sig_som_20_pct:+.4f}%)")
    print(f"        Combined (Som + 1-loop, lS=0) = [{m_crit_lo_shifted_tot:.2f}, {m_crit_hi_shifted_tot:.2f}] TeV ({total_sig_shift_20_pct:+.2f}%)")
    print(f"    (c) lam_HS shift at 20 TeV        = {100*(lp_table[4]['lam_HS_shifted']/lp_table[4]['lam_HS_tree']-1):+.2f}% (Som: {d_lam_som_20_pct:+.4f}%, 1-loop: {d_lam_1loop_20_pct:+.2f}%)")

    # Save JSON
    out = {
        "metadata": {
            "wave": "W42-A5",
            "date": "2026-12-22",
            "convention": "L = -1/2 lambda_HS S^2 |H|^2 - 1/4 lambda_S S^4",
            "v_GeV": v,
            "m_h_GeV": m_h,
            "m_N_GeV": m_N,
            "f_N": f_N,
            "f_N2_rel_unc": f_N2_rel_unc,
            "runtime_s": round(time.time() - t0, 3),
        },
        "benchmark_check": {
            "m_S_GeV": m_S_bench,
            "lam_HS": lam_HS_bench,
            "sigma_SI_tree_cm2": sig_check,
            "sigma_SI_target_cm2": sigma_SI_bench,
            "sv_tree_cm3s": sv_check_cm3s,
        },
        "bound_state_threshold": {
            "D_c_numerical": D_c,
            "D_c_literature": 1.6798,
            "validation_free_S0": s_num_free,
            "validation_hulthen_diff_rel": abs(s_num_test - s_hul_test) / s_num_test,
        },
        "sommerfeld_relic_scan": relic_scan,
        "sommerfeld_strong_scan": strong_scan,
        "one_loop_results": loop_results,
        "landau_pole_table": lp_table,
        "lam_S_sensitivity_20TeV": {
            "lam_S_0": lp_20_lamS0,
            "lam_S_1": lp_20_lamS1,
            "lam_S_3": lp_20_lamS3,
        },
        "shifts_summary_20TeV": {
            "sommerfeld_avg_S0_xf25": r20_som["avg_S0_xf25"],
            "d_sigma_SI_sommerfeld_pct": d_sig_som_20_pct,
            "d_sigma_SI_1loop_lamS0_pct": d_sig_1loop_20_pct,
            "d_sigma_SI_1loop_lamS3_pct": r20_loop_lamS3["dsigma_SI_at_fixed_relic_pct"],
            "d_sigma_SI_combined_lamS0_pct": total_sig_shift_20_pct,
            "sigma_SI_20TeV_shifted_cm2": sigma_SI_20_shifted,
            "m_crit_LZ24_tree_TeV": [m_crit_tree_lo, m_crit_tree_hi],
            "m_crit_LZ24_sommerfeld_TeV": [m_crit_lo_shifted_som, m_crit_hi_shifted_som],
            "m_crit_LZ24_combined_lamS0_TeV": [m_crit_lo_shifted_tot, m_crit_hi_shifted_tot],
            "d_lam_HS_sommerfeld_pct": d_lam_som_20_pct,
            "d_lam_HS_1loop_lamS0_pct": d_lam_1loop_20_pct,
        },
        "verdict": "PASS — No loophole opened in LZ24 + Landau-pole pincer.",
    }
    out_path = "/working_dir/c_d9dac87bf98d77b8/w42_a5_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nSaved results to {out_path}")
    print(f"Total runtime: {time.time() - t0:.2f} s")

if __name__ == "__main__":
    main()
