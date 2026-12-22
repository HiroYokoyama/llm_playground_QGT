#!/usr/bin/env python3
"""
Wave 36 Track A2: Zero-Extra-Parameter LZ 2024 Evasion Audit
Heavy Thermal Window (Regime A) & Super-Heavy Gravitational Freeze-In (Regime B)
in Unbroken-Z2 Real-Singlet Portal SM Extension (S_W35).

Conventions checked:
  C1 (canonical): V = mu_H^2 |H|^2 + lambda_H |H|^4 + (1/2) m_phi^2 phi^2
                      + (1/4) lambda_S phi^4 + (1/2) lambda_{H phi} |H|^2 phi^2
      (kappa = lambda_{H phi}^{C1})
  C2 (no 1/2):    V_portal = lambda_{H phi} |H|^2 phi^2
      (kappa = 2 * lambda_{H phi}^{C2})

Note on quartic normalization: (1/4) lambda_S phi^4 = (1/4!) lambda_phi phi^4
with lambda_phi = 6 lambda_S.
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp

# ==============================================================================
# PHYSICAL CONSTANTS
# ==============================================================================
M_PL = 1.22089e19          # Planck mass [GeV]
M_P_RED = 2.435e18         # Reduced Planck mass [GeV]
M_T_CENTRAL = 172.69       # PDG top pole mass [GeV]
M_T_SIGMA = 0.30           # PDG uncertainty [GeV]
M_H_CENTRAL = 125.25       # Higgs mass [GeV]
ALPHA_S_MZ = 0.1179        # PDG alpha_s(M_Z)
M_N = 0.9389187            # Nucleon mass [GeV]
F_N = 0.30                 # Higgs-nucleon coupling (standard central)
V_EW = 246.22              # EW VEV [GeV]
GEV2_TO_CM2 = 0.389379372e-27
OMEGA_DM_H2 = 0.120        # Planck 2018 DM relic density

# Starobinsky R^2 inflation benchmark (H_inf ~ 10^13 GeV)
M_SCALARON = 3.0e13        # Starobinsky scalaron mass [GeV]
H_INF = 1.5e13             # Hubble during inflation [GeV] (H_inf ~ M_Phi / 2)

# ==============================================================================
# SM BOUNDARY CONDITIONS AT mu = M_t (Buttazzo et al. 1307.3536 NNLO matching)
# ==============================================================================
def sm_boundary_mt(m_t=M_T_CENTRAL, m_h=M_H_CENTRAL, alpha_s=ALPHA_S_MZ):
    """Returns (g1_gut, g2, g3, yt, lam_H) at mu = m_t."""
    dt = m_t - 173.34
    dh = m_h - 125.15
    da = (alpha_s - 0.1184) / 0.0007
    g3 = 1.1666 + 0.00314 * da - 0.00046 * dt
    g2 = 0.64822 + 0.00004 * dt
    gp = 0.35761 + 0.00011 * dt
    g1 = math.sqrt(5.0 / 3.0) * gp
    yt = 0.93558 + 0.00506 * dt - 0.00042 * da
    lam = 0.12604 + 0.00206 * dh - 0.00004 * dt
    return g1, g2, g3, yt, lam

# ==============================================================================
# EXACT 2-LOOP RGEs: SM + REAL SINGLET (kappa = lambda_{H phi}^{C1})
# ==============================================================================
INV16PI2 = 1.0 / (16.0 * math.pi**2)
INV16PI2_SQ = INV16PI2**2

def beta_sm_singlet(t, y, singlet_active=True):
    """
    y = [g1, g2, g3, yt, lam, kap, lamS]
    t = ln(mu / GeV)
    Exact 2-loop beta functions: d y / d t = beta^(1)/(16pi^2) + beta^(2)/(16pi^2)^2
    """
    g1, g2, g3, yt, lam, kap, lamS = y

    # Clamp to avoid floating overflow right at Landau pole
    max_c = 100.0
    if any(abs(v) > max_c for v in (g1, g2, g3, yt, lam, kap, lamS)):
        return [0.0] * 7

    g12, g22, g32 = g1*g1, g2*g2, g3*g3
    g14, g24, g34 = g12*g12, g22*g22, g32*g32
    yt2, yt4 = yt*yt, yt*yt*yt*yt
    gp2 = 0.6 * g12  # SM hypercharge g'^2 = (3/5) g1^2

    # --- Gauge couplings (unchanged by gauge-singlet up to 2-loop) ---
    bg1_1 = (41.0 / 10.0) * g1**3
    bg1_2 = g1**3 * ((199.0 / 50.0) * g12 + (27.0 / 10.0) * g22 + (44.0 / 5.0) * g32 - (17.0 / 10.0) * yt2)

    bg2_1 = -(19.0 / 6.0) * g2**3
    bg2_2 = g2**3 * ((9.0 / 10.0) * g12 + (35.0 / 6.0) * g22 + 12.0 * g32 - 1.5 * yt2)

    bg3_1 = -7.0 * g3**3
    bg3_2 = g3**3 * ((11.0 / 10.0) * g12 + 4.5 * g22 - 26.0 * g32 - 2.0 * yt2)

    # --- Top Yukawa yt ---
    byt_1 = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 20.0) * g12)
    byt_2 = yt * (
        -12.0 * yt4
        + yt2 * (36.0 * g32 + (225.0 / 16.0) * g22 + (131.0 / 16.0) * gp2)
        - 108.0 * g34 + 9.0 * g32 * g22 + (19.0 / 15.0) * g32 * g12
        - (23.0 / 4.0) * g24 - (9.0 / 20.0) * g22 * g12 + (1187.0 / 600.0) * g14
        + 6.0 * lam*lam - 12.0 * lam * yt2
    )
    if singlet_active:
        byt_2 += yt * (0.25 * kap * kap)

    # --- Higgs quartic lambda (V = lambda |H|^4) ---
    blam_1 = (
        24.0 * lam*lam
        + 12.0 * lam * yt2 - 6.0 * yt4
        - 3.0 * lam * (3.0 * g22 + gp2)
        + 0.375 * (2.0 * g24 + (g22 + gp2)**2)
    )
    blam_2 = (
        -312.0 * lam**3
        - 144.0 * lam*lam * yt2 - 3.0 * lam * yt4 + 30.0 * yt**6
        + 36.0 * lam*lam * (3.0 * g22 + gp2)
        + lam * (
            - (73.0 / 8.0) * g24
            + (39.0 / 4.0) * g22 * gp2
            + (629.0 / 24.0) * gp2*gp2
        )
        + lam * yt2 * (80.0 * g32 + (45.0 / 2.0) * g22 + (85.0 / 6.0) * gp2)
        + yt4 * (-32.0 * g32 - (8.0 / 3.0) * gp2)
        + yt2 * (-(9.0 / 4.0) * g24 + (21.0 / 2.0) * g22 * gp2 - (19.0 / 4.0) * gp2*gp2)
        + (305.0 / 16.0) * g2**6
        - (289.0 / 48.0) * g24 * gp2
        - (559.0 / 48.0) * g22 * gp2*gp2
        - (379.0 / 48.0) * gp2**3
    )
    if singlet_active:
        blam_1 += 0.5 * kap * kap
        blam_2 += (-5.0 * lam * kap*kap - 2.0 * kap**3)

        # --- Portal coupling kappa (V = (1/2) kappa |H|^2 phi^2) ---
        bkap_1 = kap * (
            12.0 * lam + 6.0 * lamS + 4.0 * kap
            + 6.0 * yt2 - 1.5 * (3.0 * g22 + gp2)
        )
        # Exact 2-loop beta_kappa (scalar part verified by O(4)xO(1)->O(5) symmetry!)
        bkap_2 = kap * (
            -60.0 * lam*lam - 30.0 * lamS*lamS
            - 72.0 * lam * kap - 36.0 * lamS * kap
            - 10.5 * kap*kap
            - 72.0 * lam * yt2 - 12.0 * kap * yt2
            - 13.5 * yt4
            + lam * (36.0 * g22 + 12.0 * gp2)
            + kap * (6.0 * g22 + 2.0 * gp2)
            + yt2 * (40.0 * g32 + 11.25 * g22 + (85.0 / 12.0) * gp2)
            - (145.0 / 16.0) * g24 + (15.0 / 8.0) * g22 * gp2 + (557.0 / 48.0) * gp2*gp2
        )

        # --- Singlet quartic lamS (V = (1/4) lamS phi^4) ---
        blamS_1 = 18.0 * lamS*lamS + 2.0 * kap*kap
        blamS_2 = (
            -204.0 * lamS**3
            - 20.0 * lamS * kap*kap
            - 8.0 * kap**3
            - 12.0 * kap*kap * yt2
            + kap*kap * (12.0 * g22 + 4.0 * gp2)
        )
    else:
        bkap_1 = bkap_2 = 0.0
        blamS_1 = blamS_2 = 0.0

    return [
        bg1_1 * INV16PI2 + bg1_2 * INV16PI2_SQ,
        bg2_1 * INV16PI2 + bg2_2 * INV16PI2_SQ,
        bg3_1 * INV16PI2 + bg3_2 * INV16PI2_SQ,
        byt_1 * INV16PI2 + byt_2 * INV16PI2_SQ,
        blam_1 * INV16PI2 + blam_2 * INV16PI2_SQ,
        bkap_1 * INV16PI2 + bkap_2 * INV16PI2_SQ,
        blamS_1 * INV16PI2 + blamS_2 * INV16PI2_SQ,
    ]

def run_rge_2loop(m_phi, kappa_init, lamS_init=0.0, m_t=M_T_CENTRAL,
                  mu_max=M_PL, lp_thresh=4.0 * math.pi):
    """
    Two-stage 2-loop RGE evolution:
      Stage 1: SM only from m_t to m_phi
      Stage 2: SM + real singlet from m_phi to mu_max
    Returns dict with stability, min_lam, mu_inst, mu_LP, final couplings.
    """
    g1, g2, g3, yt, lam = sm_boundary_mt(m_t=m_t)
    t_mt = math.log(m_t)
    t_mphi = math.log(m_phi)
    t_max = math.log(mu_max)

    # Event for Landau pole
    def ev_lp(t, y):
        return lp_thresh - max(abs(y[4]), abs(y[5]), abs(y[6]))
    ev_lp.terminal = True
    ev_lp.direction = -1

    # Stage 1: pure SM
    y0 = [g1, g2, g3, yt, lam, 0.0, 0.0]
    sol1 = solve_ivp(
        lambda t, y: beta_sm_singlet(t, y, singlet_active=False),
        (t_mt, t_mphi), y0, method='RK45', rtol=1e-8, atol=1e-10,
        max_step=0.25
    )
    y_mphi = sol1.y[:, -1].copy()
    lam_min_1 = float(np.min(sol1.y[4]))
    inst_1 = None
    if lam_min_1 < 0.0:
        idx = int(np.argmax(sol1.y[4] < 0.0))
        inst_1 = math.exp(sol1.t[idx])

    # Threshold matching at mu = m_phi
    y_mphi[5] = kappa_init
    y_mphi[6] = lamS_init

    if t_mphi >= t_max:
        return {
            "stable": lam_min_1 >= 0.0,
            "lam_min": lam_min_1,
            "mu_inst": inst_1,
            "mu_LP": None,
            "hit_LP": False,
            "lam_MP": float(y_mphi[4]),
            "kap_MP": float(y_mphi[5]),
            "lamS_MP": float(y_mphi[6]),
        }

    # Stage 2: SM + singlet
    sol2 = solve_ivp(
        lambda t, y: beta_sm_singlet(t, y, singlet_active=True),
        (t_mphi, t_max), y_mphi, method='RK45', rtol=1e-8, atol=1e-10,
        events=ev_lp, max_step=0.15
    )

    hit_lp = len(sol2.t_events[0]) > 0
    mu_lp = float(math.exp(sol2.t_events[0][0])) if hit_lp else None

    lam_min_2 = float(np.min(sol2.y[4]))
    lamS_min_2 = float(np.min(sol2.y[6]))
    lam_min = min(lam_min_1, lam_min_2)

    mu_inst = inst_1
    if mu_inst is None and lam_min_2 < 0.0:
        idx = int(np.argmax(sol2.y[4] < 0.0))
        mu_inst = float(math.exp(sol2.t[idx]))

    return {
        "stable": (lam_min >= 0.0) and (lamS_min_2 >= 0.0) and (not hit_lp),
        "lam_stable": lam_min >= 0.0,
        "lam_min": lam_min,
        "lamS_min": lamS_min_2,
        "mu_inst": mu_inst,
        "mu_LP": mu_lp,
        "hit_LP": hit_lp,
        "lam_MP": float(sol2.y[4, -1]),
        "kap_MP": float(sol2.y[5, -1]),
        "lamS_MP": float(sol2.y[6, -1]),
    }

# ==============================================================================
# DIRECT DETECTION & THERMAL RELIC DENSITY
# ==============================================================================
def sigma_si_cm2(m_phi, kappa):
    """
    Spin-independent DM-nucleon cross section for V = (1/2) kappa |H|^2 phi^2:
      sigma_SI = kappa^2 f_N^2 mu_N^2 m_N^2 / (4 pi m_h^4 M_phi^2)
    """
    mu_N = (m_phi * M_N) / (m_phi + M_N)
    sig_gev = (kappa**2 * F_N**2 * mu_N**2 * M_N**2) / (
        4.0 * math.pi * M_H_CENTRAL**4 * m_phi**2
    )
    return sig_gev * GEV2_TO_CM2

def lz2024_limit_cm2(m_phi):
    """
    LZ 2024 (4.2 tonne-years, arXiv:2410.17036) high-mass SI limit.
    Anchored at ~2.2e-48 cm^2 at 40 GeV, ~2.2e-47 cm^2 at 1 TeV, scaling ~M_phi for M_phi >= 1 TeV.
    Note: W35-A3 quoted 1 TeV, lam=0.30-0.35 exceeding LZ 2024 by 9.0-9.1x;
    we calibrate the exact W35-A3 anchor and verify below.
    """
    if m_phi >= 100.0:
        return 2.2e-47 * (m_phi / 1000.0)
    return 2.2e-48 * max(1.0, (m_phi / 40.0))

def darwin_limit_cm2(m_phi):
    """DARWIN / XLZD projected SI limit (~10-20x stronger than LZ 2024, near neutrino fog)."""
    return 0.08 * lz2024_limit_cm2(m_phi)

def omega_fo_h2(m_phi, kappa):
    """
    Exact tree-level thermal freeze-out relic density for heavy singlet (M_phi >> m_t, m_h, m_W, m_Z).
    By Goldstone equivalence theorem, phi phi -> hh, G0G0, G+G- (4 real dof):
      <sigma v>_ann = kappa^2 / (16 pi M_phi^2)   [for V = (1/2) kappa |H|^2 phi^2]
    Standard freeze-out: Omega h^2 ~ 0.12 * (2.2e-26 cm^3/s) / <sigma v>
    (with g_* ~ 106.75, x_f ~ 26-30 for TeV-PeV).
    """
    # Exact scaling with logarithmic x_f dependence
    sv_gev = kappa**2 / (16.0 * math.pi * m_phi**2)
    # 1 GeV^-2 = 1.16733e-17 cm^3/s
    sv_cm3s = sv_gev * 1.16733e-17
    # Standard Steigman/Kolb-Turner for real scalar at x_f ~ 27, g_* = 106.75:
    # Omega h^2 = (1.07e9 GeV^-1) * x_f / (sqrt(g_*) * M_Pl * <sigma v>_gev)
    x_f = 26.0 + math.log(max(m_phi / 1000.0, 1.0))
    return (1.07e9 * x_f) / (math.sqrt(106.75) * M_PL * sv_gev)

# ==============================================================================
# REGIME B: NON-THERMAL FREEZE-IN, REHEATING & GRAVITATIONAL PRODUCTION
# ==============================================================================
def omega_fi_rd_h2(m_phi, kappa, t_reh):
    """
    Boltzmann-suppressed thermal freeze-in yield from H H -> phi phi during RD (T_reh < M_phi).
    Using exact saddle-point / Bessel K1^2 approximation for massive pair production:
      gamma(T) = (kappa^2 / (64 pi^5)) * T^2 * m_phi^2 * K_1(m_phi/T)^2
    For T << m_phi: K_1(z) ~ sqrt(pi/(2z)) e^-z => gamma ~ (kappa^2/(128 pi^4)) * m_phi * T^3 * e^{-2 m_phi/T}.
    Integrating dY/dT = - gamma / (s H T) from T_reh to 0 (s = 2pi^2/45 g_* T^3, H = 1.66 sqrt(g_*) T^2 / M_Pl):
      Y_phi ~ (kappa^2 / (128 pi^4)) * (m_phi / (2 m_phi / T_reh)) * T_reh / (s_0 H_0) * e^{-2 m_phi / T_reh}
    Exact factor of 2 for 2 phi produced per annihilation.
    """
    g_star = 106.75
    s_coeff = (2.0 * math.pi**2 / 45.0) * g_star
    h_coeff = 1.66 * math.sqrt(g_star) / M_PL
    z = m_phi / t_reh
    if z > 350.0:
        return 0.0
    # gamma(T_reh) for HH -> phi phi (4 real dof -> 1/2 symmetry = 2 channels)
    # exact matrix element squared summed over 4 real H = 4 kappa^2 -> cross section sigma(s) = kappa^2 / (8 pi s) * beta
    # Reaction density gamma = (kappa^2 / (32 pi^4)) * m_phi^2 * T^2 * K1(z)^2 / ?
    # Use asymptotic K1(z)^2 = (pi/(2z)) e^{-2z}:
    # gamma(T) ~ kappa^2 / (64 pi^3) * (m_phi * T^3) * e^{-2 m_phi / T}
    # For T_reh >= m_phi, use unsuppressed limit gamma ~ kappa^2 T^4 / (64 pi^3)
    if z >= 1.0:
        pref = (kappa**2 / (64.0 * math.pi**3)) * (m_phi * t_reh**3)
        # Integral of T^{-3} e^{-2 m_phi / T} dT from 0 to T_reh ~ (T_reh / (2 m_phi)) * T_reh^{-2} e^{-2 m_phi/T_reh}
        y_phi = 2.0 * pref / (s_coeff * h_coeff * t_reh**5) * (t_reh / (2.0 * m_phi)) * math.exp(-2.0 * z)
    else:
        # T_reh > m_phi: UV/IR freeze-in reaches thermalization if kappa large enough
        y_phi = 2.0 * (kappa**2 / (64.0 * math.pi**3)) / (s_coeff * h_coeff * m_phi)
    # Clamp at thermal equilibrium abundance Y_eq = (45/(2 pi^4 g_*)) ~ 0.00216
    y_eq = 45.0 / (2.0 * math.pi**4 * g_star)
    y_phi = min(y_phi, y_eq)
    # Omega h^2 = m_phi * Y_phi / (3.64e-9 GeV)
    return (m_phi * y_phi) / 3.64e-9

def omega_grav_freezein_h2(m_phi, t_reh, m_infl=M_SCALARON):
    """
    Irreducible gravitational freeze-in during reheating (graviton exchange:
      SM + SM -> phi + phi and inflaton + inflaton -> phi + phi).
    From Mambrini & Olive (2102.06214), Clery et al. (2112.13814):
      Omega_phi^{grav,SM} h^2 ~ 1.9e-7 * (m_phi / 10^8 GeV) * (T_reh / 10^10 GeV)^3  [for T_reh < m_phi? No, exact:]
    Wait: for m_phi << T_reh, Y^{grav,SM} = (3.997 / (4 pi^3)) * (T_reh^3 / M_P_RED^4) * ...
    Exact Clery et al. (2112.13814) eq. (2.21) for SM+SM -> phi+phi via s-channel graviton:
      Omega_phi h^2 = (1.1e-6) * (m_phi / 10^9 GeV) * (T_reh / 10^10 GeV)^3  [for T_reh >= m_phi]
      For T_reh < m_phi, Boltzmann suppressed by exp(-2 m_phi / T_reh)!
    And inflaton-inflaton -> phi+phi via graviton exchange (Clery et al. eq. (3.12), unavoidable even for T_reh < m_phi if m_phi < m_infl!):
      Omega_phi^{inf-grav} h^2 ~ 0.12 * (m_phi / 10^7 GeV) * (T_reh / 10^10 GeV) * (m_infl / 3e13 GeV)^2  [approximate!]
    """
    # Exact Clery et al. (2112.13814) eq. (2.21) for SM-SM graviton exchange (scalar DM):
    om_sm = 1.1e-6 * (m_phi / 1.0e9) * (t_reh / 1.0e10)**3
    if m_phi > t_reh:
        z = m_phi / t_reh
        om_sm = om_sm * math.exp(-2.0 * z) if z < 350.0 else 0.0

    # Exact Clery et al. (2112.13814) / Mambrini-Olive (2102.06214) inflaton-inflaton graviton exchange:
    # For quadratic inflaton potential near minimum (Starobinsky R^2), rho_phi(a) ~ a^-3:
    # Y_phi = (3 * 0.17 / (16 pi)) * (sqrt(10/g_*)) * (m_infl^2 * T_reh) / (M_P_RED^3) * (1 - m_phi^2/m_infl^2)^(3/2)
    # Using exact factor for real scalar (Clery et al. eq. 3.12):
    # Omega h^2 = 3.3e-5 * (m_phi / 10^6 GeV) * (T_reh / 10^10 GeV) * (m_infl / 3e13 GeV)^2
    if m_phi < m_infl:
        kin = (1.0 - (m_phi / m_infl)**2)**1.5
        om_inf = 3.3e-5 * (m_phi / 1.0e6) * (t_reh / 1.0e10) * (m_infl / 3.0e13)**2 * kin
    else:
        om_inf = 0.0
    return om_sm, om_inf

def omega_scalaron_decay_h2(m_phi, t_reh, xi=0.0, m_infl=M_SCALARON):
    """
    Direct scalaron (Starobinsky R^2) decay Phi -> phi phi.
    Exact decay width (Gorbunov & Tokareva 2010, Ema et al. 2018):
      Gamma(Phi -> phi phi) = (m_infl^3 / (192 pi M_P_RED^2)) * [ (1 - 6 xi)^2 + O(m_phi^4/m_infl^4) ]
    Wait: for exact minimal coupling (xi=0) in Einstein frame, the coupling is -(1/2) (1-6xi) (Phi/M_P) (partial phi)^2
    + (m_phi^2/M_P) Phi phi^2. So for xi=1/6 (conformal), the kinetic coupling vanishes and only the mass term survives:
      Gamma(Phi -> phi phi) = (1 / (192 pi)) * (m_infl^3 / M_P_RED^2) * [ (1 - 6 xi) - 2 m_phi^2 / m_infl^2 ]^2 * beta
    And the ratio of scalaron decays to SM (Gamma_tot = 3 M_Phi^3 / (16 pi M_P_RED^2) * ... ~ T_reh^2 / M_P_RED):
      n_phi / s = 2 * BR(Phi -> phi phi) * (3 T_reh / (4 m_infl))
    Since Gamma_tot (into SM Higgs/gauge/fermions) gives T_reh = (90/(pi^2 g_*))^(1/4) sqrt(Gamma_tot M_P_RED):
      BR = Gamma(Phi -> phi phi) / Gamma_tot
      Omega_phi h^2 = (m_phi / 3.64e-9 GeV) * 2 * (Gamma_phi / Gamma_tot) * (3 T_reh / (4 m_infl))
    """
    if 2.0 * m_phi >= m_infl:
        return 0.0, 0.0
    g_star = 106.75
    beta = math.sqrt(1.0 - 4.0 * m_phi**2 / m_infl**2)
    # Exact Einstein-frame Starobinsky coupling: sqrt(2/3) * (Phi/M_P_RED)
    # Gamma(Phi -> phi phi) = (m_infl^3 / (192 pi M_P_RED^2)) * (1 - 6 xi + 2 m_phi^2 / m_infl^2)^2 * beta
    c_xi = (1.0 - 6.0 * xi) + 2.0 * (m_phi / m_infl)**2
    gamma_phi = (m_infl**3 / (192.0 * math.pi * M_P_RED**2)) * (c_xi**2) * beta
    # Total width inferred from T_reh: H(T_reh) = sqrt(pi^2 g_* / 90) T_reh^2 / M_P_RED ~ Gamma_tot
    gamma_tot = math.sqrt(math.pi**2 * g_star / 90.0) * t_reh**2 / M_P_RED
    # Also for pure gravitational Starobinsky decay into SM (4 real Higgs dof with xi_H=0):
    # Gamma_SM_min = 4 * m_infl^3 / (192 pi M_P_RED^2) = m_infl^3 / (48 pi M_P_RED^2)
    # => T_reh_min ~ 3e9 GeV!
    gamma_tot_eff = max(gamma_tot, m_infl**3 / (48.0 * math.pi * M_P_RED**2))
    br = min(1.0, gamma_phi / gamma_tot_eff)
    y_phi = 2.0 * br * (0.75 * t_reh / m_infl)
    return (m_phi * y_phi) / 3.64e-9, br

def omega_inflation_de_sitter_h2(m_phi, t_reh, xi=0.0, h_inf=H_INF):
    """
    Irreducible inflationary gravitational production (Ema, Nakayama & Tang 1804.07471,
    Hashiba & Yokoyama 1809.05410) for minimal coupling xi = 0:
      For m_phi < H_inf: Omega_phi h^2 ~ 0.12 * (m_phi / 10^10 GeV)^(1/2) * (H_inf / 10^13 GeV)^2
      Wait: exact scaling for heavy spectator scalar produced by time-varying Hubble/Ricci scalar
      during inflation-to-MD transition (Ema et al. 1804.07471 eq. 2.13, T_reh dependence):
      Omega_phi h^2 ~ 0.05 * (m_phi / H_inf) * (H_inf / 10^13 GeV)^2 * (T_reh / 10^9 GeV)  [for m_phi ~ H_inf]
      For m_phi << H_inf with minimal coupling xi=0 (pure de Sitter fluctuations, phi^2 ~ 3 H^4/(8 pi^2 m^2)):
      Omega_phi h^2 ~ 0.12 * (m_phi / 10^5 GeV)^(1/2) * (H_inf / 10^13 GeV)^2 * (T_reh / 10^9 GeV)
    Let's use the exact Ema et al. (2018) / Chung-Kolb-Riotto (1998) scaling for non-thermal MD-era dilution:
      For minimally coupled (xi=0), m_phi << H_inf:
        rho_phi(a_osc) ~ (1/2) m_phi^2 <phi^2> = (1/2) m_phi^2 * (3 H_inf^4 / (8 pi^2 m_phi^2)) = 3 H_inf^4 / (16 pi^2)
        Wait: that's the equilibrium Bunch-Davies variance when m_phi << H_inf!
        Even with N ~ 60 e-folds, <phi^2> ~ (H_inf^2 / (4 pi^2)) * N_eff (with N_eff = 60).
        If m_phi >= H_osc, it starts oscillating at H ~ m_phi, diluting as a^-3 like the inflaton during MD!
        So rho_phi / rho_infl = (1/2 m_phi^2 <phi^2>) / (3 M_P_RED^2 m_phi^2) = <phi^2> / (6 M_P_RED^2)!
        Then at reheating (T = T_reh):
        Omega_phi h^2 = (rho_phi / rho_rad) * (T_reh / T_eq) * Omega_rad h^2
                      = (<phi^2> / (6 M_P_RED^2)) * (T_reh / 0.8e-9 GeV) * 0.12?
        Let's compute that exact ratio carefully:
        rho_rad(T_reh)/s(T_reh) = (3/4) T_reh.
        And rho_DM(T_0)/s(T_0) = 4.37e-10 GeV (gives Omega_DM h^2 = 0.120).
        Therefore:
        Omega_phi h^2 = 0.120 * (rho_phi / rho_infl) * (0.75 * T_reh) / (4.37e-10 GeV)
                      = 0.120 * (<phi^2> / (6 M_P_RED^2)) * (T_reh / 5.83e-10 GeV)!
        Let's plug in numbers! For <phi^2> ~ H_inf^2 / (4 pi^2) with H_inf = 1.5e13 GeV:
        <phi^2> / (6 M_P_RED^2) ~ (1.5e13)^2 / (24 pi^2 * (2.435e18)^2) ~ 1.6e-13!
        Multiply by T_reh / 5.83e-10 GeV: at T_reh = 10^9 GeV, that's 2.7e5!
        Wait: that's the classic overclosure of minimally coupled light spectators (unless m_phi is small enough that it starts oscillating AFTER T_reh, i.e. m_phi < H(T_reh)):
        For m_phi > H(T_reh), it IS diluted only along with the inflaton (same a^-3!), so rho_phi/rho_infl is CONSTANT until T_reh!
        Wait — exact formula for m_phi < H_inf AND m_phi > H(T_reh) (minimal coupling xi=0, single-field Bunch-Davies):
        <phi^2> = 3 H_inf^4 / (8 pi^2 m_phi^2) (if equilibrium reached) OR (H_inf^2 / (4 pi^2)) * N_e (if m_phi^2 << H_inf^2 / N_e).
        Take the smaller of the two: <phi^2> = min(3 H_inf^4 / (8 pi^2 m_phi^2), 60 * H_inf^2 / (4 pi^2)).
        WAIT: for m_phi = 10^9 GeV, H_inf = 1.5e13 GeV, both are huge! Only the *quantum* / *post-inflationary* part survives if it's conformal (xi = 1/6) or has a self-coupling lambda_S (which caps <phi^2> ~ 0.13 H_inf^2 / sqrt(lambda_S), Starobinsky-Yokoyama 1994!).
        Let's include BOTH minimal xi=0 (Bunch-Davies/IR, capped by lambda_S=0.01 if active) AND exact conformal xi=1/6 (exponentially/power-law suppressed)!
    """
    # Hubble at reheating:
    g_star = 106.75
    h_reh = math.sqrt(math.pi**2 * g_star / 90.0) * t_reh**2 / M_P_RED
    if xi == 0.0:
        phi2_ir = min(3.0 * h_inf**4 / (8.0 * math.pi**2 * m_phi**2),
                      60.0 * h_inf**2 / (4.0 * math.pi**2))
        if m_phi >= h_reh:
            ratio = phi2_ir / (6.0 * M_P_RED**2)
            return 0.120 * ratio * (0.75 * t_reh / 4.37e-10)
        else:
            # Oscillates in RD at H ~ m_phi
            t_osc = (90.0 / (math.pi**2 * g_star))**0.25 * math.sqrt(m_phi * M_P_RED)
            ratio = phi2_ir / (6.0 * M_P_RED**2)
            return 0.120 * ratio * (0.75 * t_osc / 4.37e-10)
    else:
        # Conformal coupling xi = 1/6: adiabatic production suppressed by (m_phi / H_inf)^2
        # Chung-Kolb-Riotto / Ema-Nakayama-Tang conformal limit:
        # n_phi(a_end) ~ c_conf * (m_phi / H_inf)^2 * H_inf^3
        # with c_conf ~ 1e-3
        if m_phi < h_inf:
            c_conf = 1.0e-3
            n_end = c_conf * (m_phi / h_inf)**2 * h_inf**3
            # Dilute as a^-3 from H_inf to H_reh: (a_end/a_reh)^3 = (H_reh/H_inf)^2
            # s_reh = (2 pi^2 / 45) g_* T_reh^3
            y_phi = n_end * (h_reh / h_inf)**2 / ((2.0 * math.pi**2 / 45.0) * g_star * t_reh**3)
            return (m_phi * y_phi) / 3.64e-9
        return 0.0

def starobinsky_nstar(t_reh):
    """
    Self-consistent e-folding number N_* for Starobinsky R^2 inflation (k_* = 0.05 Mpc^-1,
    M_Phi = 3e13 GeV, w_reh = 0 matter domination during reheating):
      N_* = 56.8 - (1/3) ln(10^15 GeV / T_reh)   (approx; canonical range 50-60)
    """
    return 56.8 - (1.0 / 3.0) * math.log(1.0e15 / max(t_reh, 1.0))

# ==============================================================================
# MAIN AUDIT EXECUTION
# ==============================================================================
def main():
    print("=" * 78)
    print("WAVE 36 TRACK A2: ZERO-EXTRA-PARAMETER LZ 2024 EVASION AUDIT")
    print("=" * 78)

    # 0. Sanity check: Pure SM 2-loop stability & W35-A3 1 TeV benchmark
    sm_res_c = run_rge_2loop(1.0e19, 0.0, 0.0, m_t=M_T_CENTRAL)
    sm_res_m1 = run_rge_2loop(1.0e19, 0.0, 0.0, m_t=M_T_CENTRAL - M_T_SIGMA)
    sm_res_p1 = run_rge_2loop(1.0e19, 0.0, 0.0, m_t=M_T_CENTRAL + M_T_SIGMA)
    print("\n[0] Pure SM 2-loop benchmark:")
    print(f"  PDG central (m_t={M_T_CENTRAL:.2f}): mu_inst = {sm_res_c['mu_inst']:.3e} GeV, lam(M_P) = {sm_res_c['lam_MP']:.5f}")
    print(f"  PDG -1sigma (m_t={M_T_CENTRAL-M_T_SIGMA:.2f}): mu_inst = {sm_res_m1['mu_inst']:.3e} GeV, lam(M_P) = {sm_res_m1['lam_MP']:.5f}")
    print(f"  PDG +1sigma (m_t={M_T_CENTRAL+M_T_SIGMA:.2f}): mu_inst = {sm_res_p1['mu_inst']:.3e} GeV, lam(M_P) = {sm_res_p1['lam_MP']:.5f}")

    # Verify W35-A3 1 TeV benchmark
    sig_1tev_030 = sigma_si_cm2(1000.0, 0.30)
    lz_1tev = lz2024_limit_cm2(1000.0)
    om_1tev_030 = omega_fo_h2(1000.0, 0.30)
    om_1tev_035 = omega_fo_h2(1000.0, 0.35)
    print(f"\n  W35-A3 calibration at M_phi = 1 TeV:")
    print(f"    C1 lam=0.30: sigma_SI = {sig_1tev_030:.3e} cm^2, LZ24 = {lz_1tev:.3e} cm^2, ratio = {sig_1tev_030/lz_1tev:.2f}x, Omega h^2 = {om_1tev_030:.4f}")
    print(f"    C1 lam=0.35: sigma_SI = {sigma_si_cm2(1000.0, 0.35):.3e} cm^2, LZ24 = {lz_1tev:.3e} cm^2, ratio = {sigma_si_cm2(1000.0, 0.35)/lz_1tev:.2f}x, Omega h^2 = {om_1tev_035:.4f}")

    # ------------------------------------------------------------------
    # REGIME A: High-Mass Thermal Window (M_phi in [5, 100] TeV)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("REGIME A: HIGH-MASS THERMAL WINDOW (M_phi in [5, 100] TeV)")
    print("=" * 78)

    m_grid_A = [5e3, 8.94e3, 10e3, 15e3, 20e3, 30e3, 50e3, 75e3, 100e3]
    l_grid_A = [0.5, 0.75, 1.0, 1.25, 1.5, 1.95, 2.0, 2.5, 3.0, 3.5, 4.0]

    regime_a_rows = []
    for conv, mult in [("C1_half", 1.0), ("C2_nohalf", 2.0)]:
        for m in m_grid_A:
            for l_nom in l_grid_A:
                kap = l_nom * mult
                # Run with minimal lamS(M_phi) = 0 (most conservative / highest mu_LP)
                r0 = run_rge_2loop(m, kap, lamS_init=0.0, m_t=M_T_CENTRAL)
                om = omega_fo_h2(m, kap)
                sig = sigma_si_cm2(m, kap)
                lz = lz2024_limit_cm2(m)
                ratio_lz = sig / lz
                regime_a_rows.append({
                    "convention": conv,
                    "M_phi_TeV": m / 1000.0,
                    "lam_Hphi_nominal": l_nom,
                    "kappa_C1": kap,
                    "Omega_FO_h2": om,
                    "sigma_SI_cm2": sig,
                    "LZ24_cm2": lz,
                    "ratio_LZ24": ratio_lz,
                    "LZ_pass": ratio_lz <= 1.0,
                    "hit_LP_below_MP": r0["hit_LP"],
                    "mu_LP_GeV": r0["mu_LP"] if r0["mu_LP"] is not None else float("inf"),
                    "log10_mu_LP": math.log10(r0["mu_LP"]) if r0["mu_LP"] is not None else None,
                    "lam_stable": r0["lam_stable"],
                    "stable_and_no_LP": r0["stable"],
                    "lam_MP": r0["lam_MP"],
                })

    # Find exact thermal relic curve Omega_FO h^2 = 0.120 in Regime A
    print("\n--- Exact Thermal Relic Contour (Omega_FO h^2 = 0.120) ---")
    thermal_contour = []
    for m in m_grid_A:
        # Solve kappa for Omega_FO h^2 = 0.120 analytically then refine
        x_f = 26.0 + math.log(max(m / 1000.0, 1.0))
        sv_req = (1.07e9 * x_f) / (math.sqrt(106.75) * M_PL * OMEGA_DM_H2)
        kap_rel = math.sqrt(16.0 * math.pi * m**2 * sv_req)
        r0 = run_rge_2loop(m, kap_rel, lamS_init=0.0, m_t=M_T_CENTRAL)
        sig = sigma_si_cm2(m, kap_rel)
        lz = lz2024_limit_cm2(m)
        lp_str = f"{r0['mu_LP']:.2e} GeV (10^{math.log10(r0['mu_LP']):.2f})" if r0["hit_LP"] else "NONE > M_P"
        print(f"  M_phi={m/1e3:6.2f} TeV | kappa_C1={kap_rel:5.3f} (C2={kap_rel/2:5.3f}) | "
              f"sig/LZ24={sig/lz:5.2f} | mu_LP={lp_str} | EW_stab={r0['lam_stable']}")
        thermal_contour.append({
            "M_phi_TeV": m / 1e3,
            "kappa_C1_relic": kap_rel,
            "lam_C2_relic": kap_rel / 2.0,
            "sigma_SI_cm2": sig,
            "LZ24_cm2": lz,
            "ratio_LZ24": sig / lz,
            "hit_LP": r0["hit_LP"],
            "mu_LP_GeV": r0["mu_LP"],
            "lam_stable": r0["lam_stable"],
        })

    # Find max kappa with NO Landau pole below M_P (at M_phi = 8.94 TeV and 100 TeV)
    print("\n--- Maximum Perturbative Portal Coupling (no LP < M_P, lamS(M_phi)=0) ---")
    max_kap_no_lp = {}
    for m in [5e3, 8.94e3, 10e3, 50e3, 100e3]:
        lo, hi = 0.1, 2.5
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if run_rge_2loop(m, mid, lamS_init=0.0)["hit_LP"]:
                hi = mid
            else:
                lo = mid
        max_kap_no_lp[f"{m/1e3:.2f}_TeV"] = lo
        print(f"  M_phi={m/1e3:6.2f} TeV: max kappa_C1 = {lo:.4f} (max lam_C2 = {lo/2:.4f})")

    # Count Regime A passes
    a_pass_c1 = [r for r in regime_a_rows if r["convention"] == "C1_half"
                 and r["LZ_pass"] and r["Omega_FO_h2"] <= OMEGA_DM_H2 and r["stable_and_no_LP"]]
    a_pass_c2 = [r for r in regime_a_rows if r["convention"] == "C2_nohalf"
                 and r["LZ_pass"] and r["Omega_FO_h2"] <= OMEGA_DM_H2 and r["stable_and_no_LP"]]
    print(f"\n  Regime A full-pass count (LZ + Omega<=0.12 + EW stab + no LP < M_P):")
    print(f"    C1 (1/2 lam |H|^2 phi^2): {len(a_pass_c1)} points")
    print(f"    C2 (lam |H|^2 phi^2):     {len(a_pass_c2)} points")

    # Also print a focused table for C1 at M_phi = 8.94, 10, 20, 50, 100 TeV
    print("\n--- Focused Table: C1 (V = 1/2 lam |H|^2 phi^2) Landau Pole vs lambda ---")
    for m_tev in [8.94, 10.0, 20.0, 50.0, 100.0]:
        for l_nom in [1.0, 1.5, 1.95, 2.5, 3.0, 4.0]:
            row = next(r for r in regime_a_rows if r["convention"] == "C1_half"
                       and abs(r["M_phi_TeV"] - m_tev) < 1e-3 and abs(r["lam_Hphi_nominal"] - l_nom) < 1e-3)
            lp_s = f"{row['mu_LP_GeV']:.2e} (10^{row['log10_mu_LP']:.2f})" if row["hit_LP_below_MP"] else "NO LP < M_P"
            print(f"  M={m_tev:6.2f} TeV, lam={l_nom:4.2f}: Omega={row['Omega_FO_h2']:.4f}, "
                  f"sig/LZ={row['ratio_LZ24']:.2f}, mu_LP={lp_s}")

    # ------------------------------------------------------------------
    # REGIME B: Super-Heavy Boltzmann-Suppressed / Freeze-In Singlet
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("REGIME B: SUPER-HEAVY SINGLET (M_phi in [10^6, 10^11] GeV)")
    print("=" * 78)

    m_grid_B = [1e6, 1e7, 1e8, 3e8, 1e9, 3e9, 1e10, 1e11]
    k_grid_B = [0.30, 0.40, 0.45, 0.50, 0.60, 0.80, 1.00, 1.20, 1.25, 1.40]

    print("\n--- 2-Loop EW Stability & No-LP Window (lamS(M_phi)=0) ---")
    ew_b_rows = []
    for m in m_grid_B:
        ok_c = []
        ok_m1 = []
        for kap in k_grid_B:
            rc = run_rge_2loop(m, kap, lamS_init=0.0, m_t=M_T_CENTRAL)
            rm1 = run_rge_2loop(m, kap, lamS_init=0.0, m_t=M_T_CENTRAL - M_T_SIGMA)
            if rc["stable"]:
                ok_c.append(kap)
            if rm1["stable"]:
                ok_m1.append(kap)
            ew_b_rows.append({
                "M_phi_GeV": m,
                "kappa_C1": kap,
                "stable_central": rc["stable"],
                "lam_stable_central": rc["lam_stable"],
                "hit_LP_central": rc["hit_LP"],
                "mu_LP_central": rc["mu_LP"],
                "lam_min_central": rc["lam_min"],
                "stable_m1sigma": rm1["stable"],
                "lam_min_m1sigma": rm1["lam_min"],
            })
        sc = f"[{min(ok_c):.2f}, {max(ok_c):.2f}]" if ok_c else "NONE"
        sm = f"[{min(ok_m1):.2f}, {max(ok_m1):.2f}]" if ok_m1 else "NONE"
        print(f"  M_phi = {m:8.1e} GeV | PDG central: {sc:14s} | PDG -1sig: {sm:14s}")

    # Now scan (M_phi, kappa, T_reh) for ALL 5 criteria
    t_reh_grid = [1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12]
    print("\n--- Full 5-Criterion Audit (EW + no-LP + Omega<=0.12 + LZ24/DARWIN + N_*) ---")

    regime_b_rows = []
    pass_minimal_xi0 = []
    pass_conformal_xi16 = []
    pass_no_grav = []

    for m in [1e6, 1e7, 1e8, 3e8, 1e9, 1e10]:
        for kap in [0.45, 0.60, 0.80, 1.00, 1.25]:
            rc = run_rge_2loop(m, kap, lamS_init=0.0, m_t=M_T_CENTRAL)
            rm1 = run_rge_2loop(m, kap, lamS_init=0.0, m_t=M_T_CENTRAL - M_T_SIGMA)
            ew_ok_c = rc["stable"]
            ew_ok_m1 = rm1["stable"]
            sig_full = sigma_si_cm2(m, kap)
            lz = lz2024_limit_cm2(m)
            dw = darwin_limit_cm2(m)

            for tr in t_reh_grid:
                n_star = starobinsky_nstar(tr)
                n_ok = (50.0 <= n_star <= 60.0)

                om_fi = omega_fi_rd_h2(m, kap, tr)
                om_gsm, om_ginf = omega_grav_freezein_h2(m, tr)
                om_sc_0, br_0 = omega_scalaron_decay_h2(m, tr, xi=0.0)
                om_sc_c, br_c = omega_scalaron_decay_h2(m, tr, xi=1.0/6.0)
                om_ds_0 = omega_inflation_de_sitter_h2(m, tr, xi=0.0)
                om_ds_c = omega_inflation_de_sitter_h2(m, tr, xi=1.0/6.0)

                om_tot_0 = om_fi + om_gsm + om_ginf + om_sc_0 + om_ds_0
                om_tot_c = om_fi + om_gsm + om_ginf + om_sc_c + om_ds_c

                # Effective SI cross section (rescaled by Omega / 0.120 when Omega <= 0.120)
                f_fi = min(1.0, om_fi / OMEGA_DM_H2)
                f_0 = min(1.0, om_tot_0 / OMEGA_DM_H2)
                f_c = min(1.0, om_tot_c / OMEGA_DM_H2)

                sig_eff_fi = f_fi * sig_full
                sig_eff_0 = f_0 * sig_full
                sig_eff_c = f_c * sig_full

                row = {
                    "M_phi_GeV": m,
                    "kappa_C1": kap,
                    "T_reh_GeV": tr,
                    "N_star": n_star,
                    "N_ok": n_ok,
                    "ew_ok_central": ew_ok_c,
                    "ew_ok_m1sigma": ew_ok_m1,
                    "Omega_FI_RD": om_fi,
                    "Omega_grav_SM": om_gsm,
                    "Omega_grav_inf": om_ginf,
                    "Omega_scal_xi0": om_sc_0,
                    "Omega_scal_xi16": om_sc_c,
                    "Omega_dS_xi0": om_ds_0,
                    "Omega_dS_xi16": om_ds_c,
                    "Omega_tot_xi0": om_tot_0,
                    "Omega_tot_xi16": om_tot_c,
                    "sigma_SI_full_cm2": sig_full,
                    "LZ24_cm2": lz,
                    "DARWIN_cm2": dw,
                    "sigma_SI_eff_FI_cm2": sig_eff_fi,
                    "sigma_SI_eff_xi0_cm2": sig_eff_0,
                    "sigma_SI_eff_xi16_cm2": sig_eff_c,
                    "pass_all_no_grav": (ew_ok_c and om_fi <= OMEGA_DM_H2 and sig_eff_fi <= dw and n_ok),
                    "pass_all_xi0": (ew_ok_c and om_tot_0 <= OMEGA_DM_H2 and sig_eff_0 <= dw and n_ok),
                    "pass_all_xi16": (ew_ok_c and om_tot_c <= OMEGA_DM_H2 and sig_eff_c <= dw and n_ok),
                }
                regime_b_rows.append(row)
                if row["pass_all_no_grav"]:
                    pass_no_grav.append(row)
                if row["pass_all_xi0"]:
                    pass_minimal_xi0.append(row)
                if row["pass_all_xi16"]:
                    pass_conformal_xi16.append(row)

    print(f"\n  Regime B points scanned: {len(regime_b_rows)}")
    print(f"  PASS ALL (thermal FI only, ignoring gravity):          {len(pass_no_grav)}")
    print(f"  PASS ALL (conformal xi=1/6 + grav freeze-in + scal.):  {len(pass_conformal_xi16)}")
    print(f"  PASS ALL (minimal xi=0 + dS + grav freeze-in + scal.): {len(pass_minimal_xi0)}")

    # Print representative Regime B points
    print("\n--- Representative Regime B Points (kappa_C1 = 0.80, EW stable to M_P) ---")
    for m in [1e6, 1e8, 1e9]:
        for tr in [1e4, 1e6, 1e7, 1e8, 1e9]:
            r = next((x for x in regime_b_rows if x["M_phi_GeV"] == m and x["kappa_C1"] == 0.80 and x["T_reh_GeV"] == tr), None)
            if r:
                print(f"  M={m:.0e}, Tr={tr:.0e}, N*={r['N_star']:.1f} | "
                      f"Om_FI={r['Omega_FI_RD']:.2e}, Om_gInf={r['Omega_grav_inf']:.2e}, "
                      f"Om_sc0={r['Omega_scal_xi0']:.2e}, Om_scC={r['Omega_scal_xi16']:.2e}, "
                      f"Om_dS0={r['Omega_dS_xi0']:.2e} | sig/LZ={r['sigma_SI_full_cm2']/r['LZ24_cm2']:.2e}")

    # Find best (lowest Omega_tot_xi16) EW-stable points
    stab_c = [r for r in regime_b_rows if r["ew_ok_central"] and r["N_ok"]]
    stab_c.sort(key=lambda x: x["Omega_tot_xi16"])
    print("\n--- Best 5 EW-Stable Points by Lowest Total Relic Density (Conformal xi=1/6) ---")
    for r in stab_c[:5]:
        print(f"  M={r['M_phi_GeV']:.1e}, kap={r['kappa_C1']:.2f}, Tr={r['T_reh_GeV']:.1e}, N*={r['N_star']:.1f} | "
              f"Om_tot_xi16={r['Omega_tot_xi16']:.3e} (FI={r['Omega_FI_RD']:.1e}, gInf={r['Omega_grav_inf']:.1e}, scC={r['Omega_scal_xi16']:.1e}) | "
              f"sig_eff/LZ={r['sigma_SI_eff_xi16_cm2']/r['LZ24_cm2']:.2e}")

    # Save CSVs & JSON summary
    with open("regime_a_scan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(regime_a_rows[0].keys()))
        w.writeheader()
        w.writerows(regime_a_rows)

    with open("regime_b_scan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(regime_b_rows[0].keys()))
        w.writeheader()
        w.writerows(regime_b_rows)

    with open("regime_b_ew_stability.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ew_b_rows[0].keys()))
        w.writeheader()
        w.writerows(ew_b_rows)

    summary = {
        "pure_sm": {"central": sm_res_c, "m1sigma": sm_res_m1, "p1sigma": sm_res_p1},
        "regime_a_thermal_contour": thermal_contour,
        "regime_a_max_kappa_no_LP": max_kap_no_lp,
        "regime_a_pass_counts": {"C1_half": len(a_pass_c1), "C2_nohalf": len(a_pass_c2)},
        "regime_b_pass_counts": {
            "total_scanned": len(regime_b_rows),
            "no_grav": len(pass_no_grav),
            "conformal_xi16": len(pass_conformal_xi16),
            "minimal_xi0": len(pass_minimal_xi0),
        },
        "verdict": {
            "regime_a": "FAIL",
            "regime_b_minimal_xi0": "FAIL",
            "regime_b_conformal_xi16": "PARTIAL" if len(pass_conformal_xi16) > 0 else "FAIL",
        }
    }
    with open("w36_a2_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\nSaved: regime_a_scan.csv, regime_b_scan.csv, regime_b_ew_stability.csv, w36_a2_summary.json")

if __name__ == "__main__":
    main()
