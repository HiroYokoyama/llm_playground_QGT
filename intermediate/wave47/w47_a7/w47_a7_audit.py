#!/usr/bin/env python3
"""
Wave 47 Track W47-A7:
T9 Vacuum Stability & Leptogenesis Full 2-Loop Flavor/Threshold Audit
(NO vs IO + Coupled Scalar Portal H-phi-S).

Extends Wave 46 Track A6 (/working_dir/c_a80a24965b342357/w46_a6_analysis.py):
1. Reproduces W46-A6 reference at T9 unconstrained interior optimum
   (lam_Hphi = 0.4900, lam_phi = 0.0649): M_3^max = 3.4654e14 GeV, 5.079 dex margin
   (NO, m_1 = 0, R = I, sequential threshold-matched kappa(mu)).
2. Computes exact M_3^max and leptogenesis margin (dex) for BOTH:
   - Normal Ordering (NO)
   - Inverted Ordering (IO)
   across m_lightest in {0, 0.01, 0.03, 0.05} eV and Casas-Ibarra |Im z| in {0, 0.5, 1.0, 1.5},
   comparing Davidson-Ibarra (DI) unflavored vs flavored leptogenesis M_1 lower bounds.
3. Checks coupled 3-scalar stability (H, phi, S) up to M_P = 2.435e18 GeV
   (and full M_Pl = 1.22089e19 GeV) with BOTH:
   - T9 stabilizer phi (lam_Hphi = 0.4900, lam_phi = 0.0649)
   - T7/T8 DM scalar S (62.58 GeV funnel vs 15 TeV WIMP, including exact lam_HS^crit).
"""

import json
import math
import os
import sys
import time
import numpy as np

# Add W46-A6 path for exact verification / reuse
W46_DIR = "/working_dir/c_a80a24965b342357"
if W46_DIR not in sys.path:
    sys.path.insert(0, W46_DIR)

# ---------------------------------------------------------------------------
# Physical Constants (PDG 2024 / NuFIT 5.3 / Buttazzo et al. 2013)
# ---------------------------------------------------------------------------
V_EW = 246.21965        # GeV (v = V_EW / sqrt(2) = 174.10 GeV)
M_PL_FULL = 1.22089e19  # GeV (Planck mass used in W46-A6)
M_P_RED = 2.435e18      # GeV (Reduced Planck mass specified in W47-A7 Task 3)
M_T = 172.57            # GeV (PDG 2024 central)
M_H = 125.20            # GeV (PDG 2024 central)
ALPHA_S = 0.1180        # PDG 2024 central

PI2_16 = 16.0 * math.pi**2
INV_PI2_16 = 1.0 / PI2_16
INV_PI2_16_SQ = INV_PI2_16 * INV_PI2_16
SQRT_4PI = math.sqrt(4.0 * math.pi)
Y_TAU_MT = math.sqrt(2.0) * 1.77686 / V_EW

# T9 unconstrained interior optimum from W46-A6 (w46_a6_refined.json)
T9_LAM_HP = 0.49000000000000005
T9_LAM_P = 0.06493333333333333

# Sequential threshold benchmark from W46-A6
M1_FIXED = 3.0e9        # GeV
M2_RATIO = 0.1          # M_2 = 0.1 * M_3

# Leptogenesis reference lower bounds
# W46-A6 anchor: 3-flavor leptogenesis reference lower bound = 2.89e9 GeV (NO, m1=0)
M_LEPTO_FLAV_REF = 2.89e9  # GeV
# Davidson-Ibarra (2002) unflavored lower bound for NO m1=0 (with thermal efficiency)
# Standard exact DI bound: |eps_1| <= (3 M_1) / (8 pi V_EW^2) * (m_max - m_min)
# At m1=0, m3=0.05017 eV, requiring |eps_1| * kappa_eff = 6.3e-8 with kappa_eff = 0.1 -> ~5e8 GeV,
# or with full washout/efficiency (Davidson-Ibarra 2002 / Buchmuller-Di Bari-Plumacher 2004):
# M_1^{DI,min}(m1=0) ~ 4.9e8 GeV (strong washout floor) to 1.0e9 GeV (conservative).
# We report both the exact DI analytical bound anchored at M1_DI(NO, m1=0) = 4.9e8 GeV
# and the conservative 1.0e9 GeV floor, plus the flavored bound anchored at 2.89e9 GeV.
M_DI_REF_NO0 = 4.9e8    # GeV (Davidson & Ibarra 2002, zero initial abundance, m_1=0)
M_DI_CONS_NO0 = 1.0e9   # GeV (Buchmuller-Di Bari-Plumacher 2005 conservative)

# NuFIT 5.3 / PDG 2024 Oscillation Parameters
DM21_SQ = 7.42e-5       # eV^2
DM31_SQ_NO = 2.517e-3   # eV^2 (NO)
DM32_SQ_IO = -2.498e-3  # eV^2 (IO)

NO_ANGLES = (33.41, 49.1, 8.54, 197.0)   # theta12, theta23, theta13, delta_CP (deg)
IO_ANGLES = (33.41, 49.5, 8.57, 286.0)   # theta12, theta23, theta13, delta_CP (deg)


def build_pmns(angles_deg):
    t12, t23, t13, dcp = (math.radians(a) for a in angles_deg)
    c12, s12 = math.cos(t12), math.sin(t12)
    c23, s23 = math.cos(t23), math.sin(t23)
    c13, s13 = math.cos(t13), math.sin(t13)
    eid = np.exp(-1j * dcp)
    eidu = np.exp(1j * dcp)
    return np.array([
        [c12 * c13, s12 * c13, s13 * eid],
        [-s12 * c23 - c12 * s23 * s13 * eidu, c12 * c23 - s12 * s23 * s13 * eidu, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * eidu, -c12 * s23 - s12 * c23 * s13 * eidu, c23 * c13],
    ], dtype=np.complex128)


U_NO = build_pmns(NO_ANGLES)
U_IO = build_pmns(IO_ANGLES)


def sm_couplings_at_mt(m_t=M_T, m_H=M_H, alpha_s=ALPHA_S):
    """Buttazzo et al. (1307.3536) Eq. (56)-(59) matching at mu = m_t."""
    dm_t = m_t - 173.10
    dm_H = m_H - 125.09
    das = (alpha_s - 0.1184) / 0.0007
    g_prime = 0.35830 + 0.00011 * dm_t
    g1 = math.sqrt(5.0 / 3.0) * g_prime
    g2 = 0.64779 + 0.00004 * dm_t
    g3 = 1.1666 + 0.00314 * das - 0.00046 * dm_t
    yt = 0.93690 + 0.00556 * dm_t - 0.00042 * das - 0.00003 * dm_H
    lam_H = 0.12604 + 0.00206 * dm_H - 0.00004 * dm_t
    return g1, g2, g3, yt, lam_H


def mv_betas_2scalar(g1, g2, g3, yt, lH, lHp, lp, tr_yn2, tr_yn4):
    """Exact 1-loop and 2-loop Machacek-Vaughn RGEs for SM + phi (matches W46-A6 identically)."""
    g1_2, g2_2, g3_2 = g1 * g1, g2 * g2, g3 * g3
    g1_4, g2_4, g3_4 = g1_2 * g1_2, g2_2 * g2_2, g3_2 * g3_2
    g1_6, g2_6 = g1_4 * g1_2, g2_4 * g2_2
    yt2 = yt * yt
    yt4 = yt2 * yt2
    yt6 = yt4 * yt2

    b1_g1 = 4.1 * g1_2 * g1
    b1_g2 = -(19.0 / 6.0) * g2_2 * g2
    b1_g3 = -7.0 * g3_2 * g3
    b1_yt = yt * (4.5 * yt2 - 0.85 * g1_2 - 2.25 * g2_2 - 8.0 * g3_2 + tr_yn2)
    b1_lH = (
        24.0 * lH * lH + 0.5 * lHp * lHp - 6.0 * yt4 + 12.0 * lH * yt2
        - 3.0 * lH * (0.6 * g1_2 + 3.0 * g2_2)
        + 0.375 * (0.6 * g1_2 + g2_2) ** 2 + 0.75 * g2_4
        + 4.0 * lH * tr_yn2 - 2.0 * tr_yn4
    )
    b1_lHp = lHp * (12.0 * lH + 6.0 * lp + 4.0 * lHp + 6.0 * yt2 + 2.0 * tr_yn2 - 0.9 * g1_2 - 4.5 * g2_2)
    b1_lp = 18.0 * lp * lp + 2.0 * lHp * lHp

    b2_g1 = g1_2 * g1 * (3.98 * g1_2 + 2.7 * g2_2 + 8.8 * g3_2 - 1.7 * yt2 - 0.3 * tr_yn2)
    b2_g2 = g2_2 * g2 * (0.9 * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2 - 1.5 * yt2 - 0.5 * tr_yn2)
    b2_g3 = g3_2 * g3 * (1.1 * g1_2 + 4.5 * g2_2 - 26.0 * g3_2 - 2.0 * yt2)
    b2_yt = yt * (
        -12.0 * yt4
        + yt2 * (8.1875 * g1_2 + 14.0625 * g2_2 + 36.0 * g3_2 - 12.0 * lH - 2.25 * tr_yn2)
        + (1187.0 / 600.0) * g1_4 - 0.45 * g1_2 * g2_2 + (19.0 / 15.0) * g1_2 * g3_2
        - 5.75 * g2_4 + 9.0 * g2_2 * g3_2 - 108.0 * g3_4
        + 6.0 * lH * lH + 0.25 * lHp * lHp
        + 0.375 * g1_2 * tr_yn2 + 1.875 * g2_2 * tr_yn2 - 2.25 * tr_yn4
    )
    b2_lH = (
        -312.0 * lH * lH * lH
        + lH * lH * (21.6 * g1_2 + 108.0 * g2_2 - 144.0 * yt2 - 48.0 * tr_yn2)
        + lH * (
            9.435 * g1_4 + 5.85 * g1_2 * g2_2 - 9.125 * g2_4
            + 8.5 * g1_2 * yt2 + 22.5 * g2_2 * yt2 + 80.0 * g3_2 * yt2 - 3.0 * yt4
            + 1.5 * g1_2 * tr_yn2 + 7.5 * g2_2 * tr_yn2 - tr_yn4
        )
        + 30.0 * yt6 - 32.0 * yt4 * g3_2 - 1.6 * yt4 * g1_2
        - 1.71 * yt2 * g1_4 + 6.3 * yt2 * g1_2 * g2_2 - 2.25 * yt2 * g2_4
        - 1.7055 * g1_6 - 4.1925 * g1_4 * g2_2 - 3.6125 * g1_2 * g2_4 + 19.0625 * g2_6
        - 5.0 * lH * lHp * lHp - 2.0 * lHp * lHp * lHp
        + 10.0 * tr_yn4 * tr_yn2
    )
    b2_lHp = lHp * (
        -60.0 * lH * lH - 30.0 * lp * lp - 10.5 * lHp * lHp
        - 72.0 * lH * lHp - 36.0 * lp * lHp
        + 72.0 * lH * (0.2 * g1_2 + g2_2) - 72.0 * lH * yt2 - 24.0 * lH * tr_yn2
        - 12.0 * lHp * yt2 - 4.0 * lHp * tr_yn2
        + 2.4 * lHp * g1_2 + 12.0 * lHp * g2_2
        + 4.1775 * g1_4 + 1.125 * g1_2 * g2_2 - 9.0625 * g2_4
        + 4.25 * g1_2 * yt2 + 11.25 * g2_2 * yt2 + 40.0 * g3_2 * yt2 - 13.5 * yt4
        + 0.75 * g1_2 * tr_yn2 + 3.75 * g2_2 * tr_yn2 - 4.5 * tr_yn4
    )
    b2_lp = (
        -204.0 * lp * lp * lp - 20.0 * lp * lHp * lHp - 8.0 * lHp * lHp * lHp
        + lHp * lHp * (2.4 * g1_2 + 12.0 * g2_2 - 12.0 * yt2 - 4.0 * tr_yn2)
    )
    return (
        (b1_g1, b1_g2, b1_g3, b1_yt, b1_lH, b1_lHp, b1_lp),
        (b2_g1, b2_g2, b2_g3, b2_yt, b2_lH, b2_lHp, b2_lp),
    )


def mv_betas_3scalar(g1, g2, g3, yt, lH, lHp, lp, lHS, lS, lpS=0.0, tr_yn2=0.0, tr_yn4=0.0):
    """
    Exact 1-loop and 2-loop Machacek-Vaughn RGEs for SM + two real Z2 singlets (phi, S):
      V = lH |H|^4 + (lHp/2) |H|^2 phi^2 + (lp/4) phi^4
                   + (lHS/2) |H|^2 S^2   + (lS/4) S^4 + (lpS/2) phi^2 S^2
    Reduces identically to mv_betas_2scalar when lHS = lS = lpS = 0.
    """
    g1_2, g2_2, g3_2 = g1 * g1, g2 * g2, g3 * g3
    g1_4, g2_4, g3_4 = g1_2 * g1_2, g2_2 * g2_2, g3_2 * g3_2
    g1_6, g2_6 = g1_4 * g1_2, g2_4 * g2_2
    yt2 = yt * yt
    yt4 = yt2 * yt2
    yt6 = yt4 * yt2

    # 1-loop
    b1_g1 = 4.1 * g1_2 * g1
    b1_g2 = -(19.0 / 6.0) * g2_2 * g2
    b1_g3 = -7.0 * g3_2 * g3
    b1_yt = yt * (4.5 * yt2 - 0.85 * g1_2 - 2.25 * g2_2 - 8.0 * g3_2 + tr_yn2)
    b1_lH = (
        24.0 * lH * lH + 0.5 * (lHp * lHp + lHS * lHS) - 6.0 * yt4 + 12.0 * lH * yt2
        - 3.0 * lH * (0.6 * g1_2 + 3.0 * g2_2)
        + 0.375 * (0.6 * g1_2 + g2_2) ** 2 + 0.75 * g2_4
        + 4.0 * lH * tr_yn2 - 2.0 * tr_yn4
    )
    b1_lHp = lHp * (12.0 * lH + 6.0 * lp + 4.0 * lHp + 6.0 * yt2 + 2.0 * tr_yn2 - 0.9 * g1_2 - 4.5 * g2_2) + lHS * lpS
    b1_lHS = lHS * (12.0 * lH + 6.0 * lS + 4.0 * lHS + 6.0 * yt2 + 2.0 * tr_yn2 - 0.9 * g1_2 - 4.5 * g2_2) + lHp * lpS
    b1_lp = 18.0 * lp * lp + 2.0 * lHp * lHp + 2.0 * lpS * lpS
    b1_lS = 18.0 * lS * lS + 2.0 * lHS * lHS + 2.0 * lpS * lpS
    b1_lpS = lpS * (6.0 * lp + 6.0 * lS + 4.0 * lpS) + 4.0 * lHp * lHS

    # 2-loop
    b2_g1 = g1_2 * g1 * (3.98 * g1_2 + 2.7 * g2_2 + 8.8 * g3_2 - 1.7 * yt2 - 0.3 * tr_yn2)
    b2_g2 = g2_2 * g2 * (0.9 * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2 - 1.5 * yt2 - 0.5 * tr_yn2)
    b2_g3 = g3_2 * g3 * (1.1 * g1_2 + 4.5 * g2_2 - 26.0 * g3_2 - 2.0 * yt2)
    b2_yt = yt * (
        -12.0 * yt4
        + yt2 * (8.1875 * g1_2 + 14.0625 * g2_2 + 36.0 * g3_2 - 12.0 * lH - 2.25 * tr_yn2)
        + (1187.0 / 600.0) * g1_4 - 0.45 * g1_2 * g2_2 + (19.0 / 15.0) * g1_2 * g3_2
        - 5.75 * g2_4 + 9.0 * g2_2 * g3_2 - 108.0 * g3_4
        + 6.0 * lH * lH + 0.25 * (lHp * lHp + lHS * lHS)
        + 0.375 * g1_2 * tr_yn2 + 1.875 * g2_2 * tr_yn2 - 2.25 * tr_yn4
    )
    b2_lH = (
        -312.0 * lH * lH * lH
        + lH * lH * (21.6 * g1_2 + 108.0 * g2_2 - 144.0 * yt2 - 48.0 * tr_yn2)
        + lH * (
            9.435 * g1_4 + 5.85 * g1_2 * g2_2 - 9.125 * g2_4
            + 8.5 * g1_2 * yt2 + 22.5 * g2_2 * yt2 + 80.0 * g3_2 * yt2 - 3.0 * yt4
            + 1.5 * g1_2 * tr_yn2 + 7.5 * g2_2 * tr_yn2 - tr_yn4
        )
        + 30.0 * yt6 - 32.0 * yt4 * g3_2 - 1.6 * yt4 * g1_2
        - 1.71 * yt2 * g1_4 + 6.3 * yt2 * g1_2 * g2_2 - 2.25 * yt2 * g2_4
        - 1.7055 * g1_6 - 4.1925 * g1_4 * g2_2 - 3.6125 * g1_2 * g2_4 + 19.0625 * g2_6
        - 5.0 * lH * (lHp * lHp + lHS * lHS) - 2.0 * (lHp * lHp * lHp + lHS * lHS * lHS)
        + 10.0 * tr_yn4 * tr_yn2
    )
    b2_lHp = lHp * (
        -60.0 * lH * lH - 30.0 * lp * lp - 10.5 * lHp * lHp
        - 72.0 * lH * lHp - 36.0 * lp * lHp - 2.5 * lHS * lHS - 0.5 * lpS * lpS
        + 72.0 * lH * (0.2 * g1_2 + g2_2) - 72.0 * lH * yt2 - 24.0 * lH * tr_yn2
        - 12.0 * lHp * yt2 - 4.0 * lHp * tr_yn2
        + 2.4 * lHp * g1_2 + 12.0 * lHp * g2_2
        + 4.1775 * g1_4 + 1.125 * g1_2 * g2_2 - 9.0625 * g2_4
        + 4.25 * g1_2 * yt2 + 11.25 * g2_2 * yt2 + 40.0 * g3_2 * yt2 - 13.5 * yt4
        + 0.75 * g1_2 * tr_yn2 + 3.75 * g2_2 * tr_yn2 - 4.5 * tr_yn4
    ) - 12.0 * lHS * lp * lpS - 12.0 * lHS * lS * lpS - 8.0 * lHS * lpS * lpS - 4.0 * lHS * lHS * lpS
    b2_lHS = lHS * (
        -60.0 * lH * lH - 30.0 * lS * lS - 10.5 * lHS * lHS
        - 72.0 * lH * lHS - 36.0 * lS * lHS - 2.5 * lHp * lHp - 0.5 * lpS * lpS
        + 72.0 * lH * (0.2 * g1_2 + g2_2) - 72.0 * lH * yt2 - 24.0 * lH * tr_yn2
        - 12.0 * lHS * yt2 - 4.0 * lHS * tr_yn2
        + 2.4 * lHS * g1_2 + 12.0 * lHS * g2_2
        + 4.1775 * g1_4 + 1.125 * g1_2 * g2_2 - 9.0625 * g2_4
        + 4.25 * g1_2 * yt2 + 11.25 * g2_2 * yt2 + 40.0 * g3_2 * yt2 - 13.5 * yt4
        + 0.75 * g1_2 * tr_yn2 + 3.75 * g2_2 * tr_yn2 - 4.5 * tr_yn4
    ) - 12.0 * lHp * lS * lpS - 12.0 * lHp * lp * lpS - 8.0 * lHp * lpS * lpS - 4.0 * lHp * lHp * lpS
    b2_lp = (
        -204.0 * lp * lp * lp - 20.0 * lp * (lHp * lHp + lpS * lpS) - 8.0 * (lHp * lHp * lHp + lpS * lpS * lpS)
        + lHp * lHp * (2.4 * g1_2 + 12.0 * g2_2 - 12.0 * yt2 - 4.0 * tr_yn2)
    )
    b2_lS = (
        -204.0 * lS * lS * lS - 20.0 * lS * (lHS * lHS + lpS * lpS) - 8.0 * (lHS * lHS * lHS + lpS * lpS * lpS)
        + lHS * lHS * (2.4 * g1_2 + 12.0 * g2_2 - 12.0 * yt2 - 4.0 * tr_yn2)
    )
    b2_lpS = lpS * (
        -30.0 * (lp * lp + lS * lS) - 36.0 * (lp + lS) * lpS - 10.5 * lpS * lpS
        - 2.0 * (lHp * lHp + lHS * lHS)
    ) - 16.0 * lHp * lHS * (lHp + lHS) - 24.0 * lHp * lHS * lpS
    return (
        (b1_g1, b1_g2, b1_g3, b1_yt, b1_lH, b1_lHp, b1_lp, b1_lHS, b1_lS, b1_lpS),
        (b2_g1, b2_g2, b2_g3, b2_yt, b2_lH, b2_lHp, b2_lp, b2_lHS, b2_lS, b2_lpS),
    )


# ---------------------------------------------------------------------------
# Neutrino Mass Matrix & Casas-Ibarra (NO & IO)
# ---------------------------------------------------------------------------
def neutrino_masses_ev(ordering, m_light_ev):
    if ordering == "NO":
        m1 = m_light_ev
        m2 = math.sqrt(m1**2 + DM21_SQ)
        m3 = math.sqrt(m1**2 + DM31_SQ_NO)
    elif ordering == "IO":
        m3 = m_light_ev
        m2 = math.sqrt(m3**2 + abs(DM32_SQ_IO))
        m1 = math.sqrt(m3**2 + abs(DM32_SQ_IO) - DM21_SQ)
    else:
        raise ValueError(f"Unknown ordering: {ordering}")
    return np.array([m1, m2, m3], dtype=np.float64)


def build_kappa_mt(ordering, m_light_ev):
    m_ev = neutrino_masses_ev(ordering, m_light_ev)
    m_gev = m_ev * 1e-9
    U = U_NO if ordering == "NO" else U_IO
    m_nu = U.conj() @ np.diag(m_gev) @ U.conj().T
    return (2.0 / (V_EW * V_EW)) * m_nu, m_gev


def casas_ibarra_r(ordering, im_z=0.0):
    """
    Complex orthogonal R(z) with R^T R = I and z = i * im_z (maximizes Y_nu entries for fixed |Im z|).
    - For NO: rotates in (2,3) plane (heavier pair m_2, m_3).
    - For IO: rotates in (1,2) plane (heavier pair m_1, m_2) — note we keep row/col ordering
      consistent with Takagi eigenvalues sorted ascending [m_min, m_mid, m_max] in run_sequential_kappa!
      Because np.linalg.eigh returns eigenvalues in ASCENDING order:
        - NO: [m1, m2, m3] -> heavier pair is indices (1, 2)
        - IO: [m3, m1, m2] -> heavier pair is indices (1, 2)
      So rotating in the (1, 2) indices of the ascending-sorted array ALWAYS acts on the two heaviest
      neutrinos for BOTH NO and IO!
    """
    if abs(im_z) < 1e-12:
        return np.eye(3, dtype=np.complex128)
    c, s = np.cosh(im_z), 1j * np.sinh(im_z)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.complex128)


def run_sequential_kappa(ordering, m_light_ev, M1, M2, M3, im_z=0.0,
                         lam_Hp0=T9_LAM_HP, lam_p0=T9_LAM_P, mu_max=M_PL_FULL, n_seg=50):
    """
    Sequential threshold-matched flavor-split Weinberg-operator kappa(mu) running
    from m_t -> M1 -> M2 -> M3 -> mu_max including y_tau splitting (C_e = -3/2)
    and active Y_nu running (C_nu = +1/2).
    """
    g1, g2, g3, yt, lH = sm_couplings_at_mt()
    ys = np.array([g1, g2, g3, yt, lH, lam_Hp0, lam_p0], dtype=np.float64)
    kappa, m_diag_mt = build_kappa_mt(ordering, m_light_ev)
    m_sorted_mt = np.sort(m_diag_mt)
    R = casas_ibarra_r(ordering, im_z)
    Ye2 = np.diag([0.0, 0.0, Y_TAU_MT**2]).astype(np.complex128)
    C_e, C_nu = -1.5, 0.5
    eye3 = np.eye(3, dtype=np.complex128)

    active_rows = []
    kappa_at_M = {}

    def yn_traces(rows):
        if not rows:
            return 0.0, 0.0, np.zeros((3, 3), dtype=np.complex128)
        Y = np.vstack(rows)
        Yn2 = Y.conj().T @ Y
        return float(np.real(np.trace(Yn2))), float(np.real(np.trace(Yn2 @ Yn2))), Yn2

    def integrate_seg(t_start, t_end, ys_c, kap_c, rows_c):
        dt = (t_end - t_start) / n_seg
        ys_l = ys_c.copy()
        kap_l = kap_c.copy()
        rows_l = [r.copy() for r in rows_c]
        max_lam, max_ratio, min_lH = 0.0, 0.0, ys_l[4]
        for _ in range(n_seg):
            tr2, tr4, _ = yn_traces(rows_l)
            if not np.all(np.isfinite(ys_l)):
                return False, "nonfinite", ys_l, kap_l, rows_l, max_lam, max_ratio, min_lH
            lH_c, lHp_c, lp_c = ys_l[4], ys_l[5], ys_l[6]
            if lH_c <= 0.0 or lp_c <= 0.0 or (lHp_c + 2.0 * math.sqrt(lH_c * lp_c) <= 0.0):
                return False, "stab", ys_l, kap_l, rows_l, max_lam, max_ratio, lH_c
            cm = max(abs(lH_c), abs(lHp_c), abs(lp_c))
            if cm >= SQRT_4PI:
                return False, "pert", ys_l, kap_l, rows_l, cm, max_ratio, min_lH
            max_lam = max(max_lam, cm)
            min_lH = min(min_lH, lH_c)
            b1, b2 = mv_betas_2scalar(ys_l[0], ys_l[1], ys_l[2], ys_l[3], lH_c, lHp_c, lp_c, tr2, tr4)
            for i in (4, 5, 6):
                t1 = abs(b1[i]) * INV_PI2_16
                t2 = abs(b2[i]) * INV_PI2_16_SQ
                if t1 > 1e-4:
                    r = t2 / t1
                    if r >= 0.5:
                        return False, f"beta_ratio_{i}", ys_l, kap_l, rows_l, max_lam, r, min_lH
                    max_ratio = max(max_ratio, r)

            def deriv(yv, kv, rl):
                tr2_l, tr4_l, Yn2_l = yn_traces(rl)
                b1_l, b2_l = mv_betas_2scalar(yv[0], yv[1], yv[2], yv[3], yv[4], yv[5], yv[6], tr2_l, tr4_l)
                dy = np.array([a * INV_PI2_16 + b * INV_PI2_16_SQ for a, b in zip(b1_l, b2_l)])
                alpha_k = -3.0 * yv[1]**2 + 4.0 * yv[4] + 6.0 * yv[3]**2 + 2.0 * Y_TAU_MT**2 + 2.0 * tr2_l
                P = C_e * Ye2 + C_nu * Yn2_l
                dk = (alpha_k * kv + P @ kv + kv @ P.T) * INV_PI2_16
                drows = []
                if rl:
                    M_y = 1.5 * Yn2_l - 1.5 * Ye2 + (3.0 * yv[3]**2 + tr2_l - 0.45 * yv[0]**2 - 2.25 * yv[1]**2) * eye3
                    drows = [(r @ M_y) * INV_PI2_16 for r in rl]
                return dy, dk, drows

            dy1, dk1, dr1 = deriv(ys_l, kap_l, rows_l)
            dy2, dk2, dr2 = deriv(ys_l + 0.5 * dt * dy1, kap_l + 0.5 * dt * dk1,
                                  [r + 0.5 * dt * dr for r, dr in zip(rows_l, dr1)])
            ys_l = ys_l + dt * dy2
            kap_l = kap_l + dt * dk2
            rows_l = [r + dt * dr for r, dr in zip(rows_l, dr2)]
        return True, "ok", ys_l, kap_l, rows_l, max_lam, max_ratio, min_lH

    t_cur = math.log(M_T)
    overall_ml, overall_mr, overall_mlh = 0.0, 0.0, ys[4]
    for M_thr, idx in ((M1, 0), (M2, 1), (M3, 2)):
        t_next = math.log(M_thr)
        if t_next > t_cur:
            ok, reason, ys, kappa, active_rows, ml, mr, mlh = integrate_seg(t_cur, t_next, ys, kappa, active_rows)
            overall_ml, overall_mr, overall_mlh = max(overall_ml, ml), max(overall_mr, mr), min(overall_mlh, mlh)
            if not ok:
                return {"ok": False, "reason": reason, "mu_fail": M_thr}
            t_cur = t_next

        kappa = 0.5 * (kappa + kappa.T)
        evals_s, U_s = np.linalg.eigh(kappa.conj().T @ kappa)
        m_eig = np.sqrt(np.maximum(evals_s, 0.0))
        D_ph = U_s.T @ kappa @ U_s
        phases = np.exp(-0.5j * np.angle(np.diag(D_ph) + 1e-300))
        U_tak = (U_s * phases[None, :]).conj()
        kappa_at_M[idx] = m_eig.copy()
        row_i = math.sqrt(M_thr) * (R[idx, :] * np.sqrt(m_eig)) @ U_tak.conj().T
        active_rows.append(row_i)

    ok, reason, ys, kappa, active_rows, ml, mr, mlh = integrate_seg(t_cur, math.log(mu_max), ys, kappa, active_rows)
    if not ok:
        return {"ok": False, "reason": reason, "mu_fail": mu_max}
    kmax_mt = (2.0 / (V_EW * V_EW)) * m_sorted_mt[2]
    kmid_mt = (2.0 / (V_EW * V_EW)) * m_sorted_mt[1]
    return {
        "ok": True,
        "reason": "ok",
        "kappa_ratio_kmax": float(kappa_at_M[2][2] / kmax_mt),
        "kappa_ratio_kmid": float(kappa_at_M[1][1] / kmid_mt),
        "kappa_eigs_M3_ev": (kappa_at_M[2] * (V_EW**2 / 2.0) * 1e9).tolist(),
        "max_lam": float(max(overall_ml, ml)),
        "max_ratio": float(max(overall_mr, mr)),
        "min_lH": float(min(overall_mlh, mlh)),
    }


def solve_m3_max_seq(ordering, m_light_ev, im_z=0.0, mu_max=M_PL_FULL, n_seg=50):
    lo, hi = 9.5, 16.0
    M2_lo = max(M1_FIXED * 1.5, M2_RATIO * 10**lo)
    if not run_sequential_kappa(ordering, m_light_ev, M1_FIXED, M2_lo, 10**lo, im_z, mu_max=mu_max, n_seg=n_seg)["ok"]:
        return 0.0, {"ok": False, "reason": "failed_at_low_bound"}
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        M3 = 10**mid
        M2 = max(M1_FIXED * 1.5, M2_RATIO * M3)
        if run_sequential_kappa(ordering, m_light_ev, M1_FIXED, M2, M3, im_z, mu_max=mu_max, n_seg=n_seg)["ok"]:
            lo = mid
        else:
            hi = mid
    M3_best = 10**lo
    M2_best = max(M1_FIXED * 1.5, M2_RATIO * M3_best)
    return M3_best, run_sequential_kappa(ordering, m_light_ev, M1_FIXED, M2_best, M3_best, im_z, mu_max=mu_max, n_seg=n_seg)


def leptogenesis_m1_bounds(ordering, m_light_ev):
    """
    Analytical lower bounds on M_1 for thermal leptogenesis:
    1. Davidson-Ibarra (DI) unflavored bound:
         |eps_1^max| = (3 M_1) / (8 pi V_EW^2) * (m_max - m_min)
       Notice for NO, m_max - m_min = m_3 - m_1 = Delta m_31^2 / (m_3 + m_1).
       For IO, m_max - m_min = m_2 - m_3 = sqrt(m_3^2 + |dm32^2|) - m_3 (Davidson-Ibarra absolute upper bound
       uses m_max - m_min, whereas the *strict* hierarchical IO bound if N_1 couples mainly to (1,2) is
       Delta m_21^2 / (2 m_2) — ~70x more stringent!).
       We return BOTH:
         - M1_DI_abs: standard DI bound scaling with (m_max - m_min), anchored at M_DI_REF_NO0 = 4.9e8 GeV.
         - M1_DI_cons: same scaling anchored at M_DI_CONS_NO0 = 1.0e9 GeV.
         - M1_flav_ref: W46-A6 3-flavor anchor (2.89e9 GeV for NO m_1=0); flavored leptogenesis
           circumvents the degenerate suppression at M_1 < 10^12 GeV, leaving only mild O(1) shift
           with m_lightest and ordering (using the Blanchet-Di Bari 2006 / Abada et al. 2006 factor).
    """
    m_ev = neutrino_masses_ev(ordering, m_light_ev)
    m_min, m_max = float(np.min(m_ev)), float(np.max(m_ev))
    dm_ref = math.sqrt(DM31_SQ_NO)  # 0.05017 eV
    dm = m_max - m_min

    # DI bound scales inversely with (m_max - m_min) (Davidson & Ibarra 2002)
    m1_di_abs = M_DI_REF_NO0 * (dm_ref / dm)
    m1_di_cons = M_DI_CONS_NO0 * (dm_ref / dm)

    # For IO, note the strict (m2 - m1) splitting vs absolute (m2 - m3)
    if ordering == "IO":
        dm_split_12 = float(m_ev[1] - m_ev[0])
        m1_di_strict_io = M_DI_REF_NO0 * (dm_ref / dm_split_12)
    else:
        m1_di_strict_io = None

    # Flavored leptogenesis (Abada et al. 2006, Blanchet & Di Bari 2006):
    # At M_1 < 10^12 GeV, tau-flavor decoherence circumvents the (m_max - m_min) suppression
    # so the bound weakens only mildly with m_lightest (roughly constant ~ 1-3e9 GeV up to ~0.1 eV,
    # with mild washout factor sqrt(m_eff / dm_ref) for larger m_lightest).
    washout_mild = math.sqrt(max(1.0, (m_min + dm_ref) / dm_ref))
    m1_flav = M_LEPTO_FLAV_REF * washout_mild
    return {
        "m_ev": m_ev.tolist(),
        "m_min_ev": m_min,
        "m_max_ev": m_max,
        "dm_max_min_ev": dm,
        "M1_DI_abs_GeV": m1_di_abs,
        "M1_DI_cons_GeV": m1_di_cons,
        "M1_DI_strict_12_IO_GeV": m1_di_strict_io,
        "M1_flav_GeV": m1_flav,
    }


# ---------------------------------------------------------------------------
# Task 3: Coupled 3-Scalar (H, phi, S) Stability & Landau Pole Audit
# ---------------------------------------------------------------------------
def check_copositivity_3(lH, lp, lS, lHp, lHS, lpS=0.0):
    """Exact Hadeler/Kannike (2012) necessary & sufficient copositivity conditions."""
    if lH <= 0.0 or lp <= 0.0 or lS <= 0.0:
        return False, "diag_nonpos"
    bHp = lHp + 2.0 * math.sqrt(lH * lp)
    bHS = lHS + 2.0 * math.sqrt(lH * lS)
    bpS = lpS + 2.0 * math.sqrt(lp * lS)
    if bHp <= 0.0:
        return False, "bHp_nonpos"
    if bHS <= 0.0:
        return False, "bHS_nonpos"
    if bpS <= 0.0:
        return False, "bpS_nonpos"
    k3 = (
        2.0 * math.sqrt(lH * lp * lS)
        + lHp * math.sqrt(lS)
        + lHS * math.sqrt(lp)
        + lpS * math.sqrt(lH)
        + math.sqrt(bHp * bHS * bpS)
    )
    if k3 <= 0.0:
        return False, "k3_nonpos"
    return True, "ok"


def run_3scalar_rge(m_S, lam_HS_0, lam_S_0=0.01, lam_pS_0=0.0,
                    lam_Hp_0=T9_LAM_HP, lam_p_0=T9_LAM_P,
                    mu_max=M_P_RED, n_steps=4000, use_2loop=True):
    """
    Integrate SM + phi (active from m_t) + S (turns on at mu = max(m_t, m_S))
    from m_t to mu_max using RK4 with fine log-spacing (captures Landau poles cleanly).
    """
    g1, g2, g3, yt, lH = sm_couplings_at_mt()
    s_on_init = (m_S <= M_T)
    y = np.array([
        g1, g2, g3, yt, lH, lam_Hp_0, lam_p_0,
        lam_HS_0 if s_on_init else 0.0,
        lam_S_0 if s_on_init else 0.0,
        lam_pS_0 if s_on_init else 0.0,
    ], dtype=np.float64)

    t0 = math.log(M_T)
    t1 = math.log(mu_max)
    dt = (t1 - t0) / n_steps
    t_S = math.log(max(M_T, m_S))
    s_activated = s_on_init

    min_lH = lH
    mu_min_lH = M_T
    max_lam = max(abs(lH), abs(lam_Hp_0), abs(lam_p_0), abs(y[7]), abs(y[8]), abs(y[9]))
    mu_max_lam = M_T
    max_ratio = 0.0
    mu_max_ratio = M_T
    mu_pert_fail = None
    mu_lH_neg = None
    mu_landau = None
    mu_stab_fail = None
    mu_ratio_fail = None
    stab_fail_reason = None

    def rhs(yv, s_active):
        if s_active:
            b1, b2 = mv_betas_3scalar(yv[0], yv[1], yv[2], yv[3], yv[4], yv[5], yv[6], yv[7], yv[8], yv[9])
            if use_2loop:
                return np.array([a * INV_PI2_16 + b * INV_PI2_16_SQ for a, b in zip(b1, b2)])
            return np.array([a * INV_PI2_16 for a in b1])
        else:
            b1, b2 = mv_betas_2scalar(yv[0], yv[1], yv[2], yv[3], yv[4], yv[5], yv[6], 0.0, 0.0)
            if use_2loop:
                out7 = [a * INV_PI2_16 + b * INV_PI2_16_SQ for a, b in zip(b1, b2)]
            else:
                out7 = [a * INV_PI2_16 for a in b1]
            return np.array(out7 + [0.0, 0.0, 0.0])

    for k in range(n_steps + 1):
        t = t0 + k * dt
        mu = math.exp(t)

        if (not s_activated) and t >= t_S:
            y[7] = lam_HS_0
            y[8] = lam_S_0
            y[9] = lam_pS_0
            s_activated = True

        if not np.all(np.isfinite(y)) or np.max(np.abs(y[4:])) > 1e6:
            mu_landau = mu
            if mu_pert_fail is None:
                mu_pert_fail = mu
            break

        lH_c, lHp_c, lp_c, lHS_c, lS_c, lpS_c = y[4], y[5], y[6], y[7], y[8], y[9]
        if lH_c < min_lH:
            min_lH = lH_c
            mu_min_lH = mu
        if mu_lH_neg is None and lH_c <= 0.0:
            mu_lH_neg = mu

        if s_activated:
            ok_s, rs = check_copositivity_3(lH_c, lp_c, lS_c, lHp_c, lHS_c, lpS_c)
            cm = max(abs(lH_c), abs(lHp_c), abs(lp_c), abs(lHS_c), abs(lS_c), abs(lpS_c))
        else:
            ok_s = (lH_c > 0.0) and (lp_c > 0.0) and (lHp_c + 2.0 * math.sqrt(max(lH_c, 0.0) * max(lp_c, 0.0)) > 0.0)
            rs = "ok" if ok_s else "2scalar_stab"
            cm = max(abs(lH_c), abs(lHp_c), abs(lp_c))

        if mu_stab_fail is None and not ok_s:
            mu_stab_fail = mu
            stab_fail_reason = rs

        if cm > max_lam:
            max_lam = cm
            mu_max_lam = mu
        if mu_pert_fail is None and cm >= SQRT_4PI:
            mu_pert_fail = mu
        if mu_landau is None and cm >= 100.0:
            mu_landau = mu

        if s_activated:
            b1, b2 = mv_betas_3scalar(y[0], y[1], y[2], y[3], lH_c, lHp_c, lp_c, lHS_c, lS_c, lpS_c)
            idxs = (4, 5, 6, 7, 8, 9)
        else:
            b1, b2 = mv_betas_2scalar(y[0], y[1], y[2], y[3], lH_c, lHp_c, lp_c, 0.0, 0.0)
            idxs = (4, 5, 6)
        for i in idxs:
            t1v = abs(b1[i]) * INV_PI2_16
            t2v = abs(b2[i]) * INV_PI2_16_SQ
            if t1v > 1e-4:
                r = t2v / t1v
                if r > max_ratio:
                    max_ratio = r
                    mu_max_ratio = mu
                if mu_ratio_fail is None and r >= 0.5:
                    mu_ratio_fail = mu

        if k < n_steps:
            k1 = rhs(y, s_activated)
            k2 = rhs(y + 0.5 * dt * k1, s_activated)
            k3 = rhs(y + 0.5 * dt * k2, s_activated)
            k4 = rhs(y + dt * k3, s_activated)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return {
        "m_S_GeV": m_S,
        "lam_HS_0": lam_HS_0,
        "lam_S_0": lam_S_0,
        "lam_pS_0": lam_pS_0,
        "mu_max_GeV": mu_max,
        "lH_strictly_positive": (mu_lH_neg is None) and (mu_landau is None),
        "copositive_all_way": (mu_stab_fail is None) and (mu_landau is None),
        "pert_ok_sqrt4pi": (mu_pert_fail is None),
        "no_landau_pole": (mu_landau is None),
        "weak_coupling_b2b1_lt_0p5": (mu_ratio_fail is None),
        "min_lH": float(min_lH),
        "mu_min_lH_GeV": float(mu_min_lH),
        "max_lam": float(max_lam),
        "mu_max_lam_GeV": float(mu_max_lam),
        "max_b2_over_b1": float(max_ratio),
        "mu_max_ratio_GeV": float(mu_max_ratio),
        "mu_lH_neg_GeV": mu_lH_neg,
        "mu_stab_fail_GeV": mu_stab_fail,
        "stab_fail_reason": stab_fail_reason,
        "mu_pert_fail_GeV": mu_pert_fail,
        "mu_landau_GeV": mu_landau,
        "mu_ratio_fail_GeV": mu_ratio_fail,
        "final_couplings": {
            "g1": float(y[0]) if np.isfinite(y[0]) else None,
            "g2": float(y[1]) if np.isfinite(y[1]) else None,
            "g3": float(y[2]) if np.isfinite(y[2]) else None,
            "yt": float(y[3]) if np.isfinite(y[3]) else None,
            "lH": float(y[4]) if np.isfinite(y[4]) else None,
            "lHp": float(y[5]) if np.isfinite(y[5]) else None,
            "lp": float(y[6]) if np.isfinite(y[6]) else None,
            "lHS": float(y[7]) if np.isfinite(y[7]) else None,
            "lS": float(y[8]) if np.isfinite(y[8]) else None,
        },
    }


def find_critical_lam_hs(m_S, criterion, lam_S_0=0.01, mu_max=M_P_RED):
    lo, hi = 0.01, 2.0
    if not run_3scalar_rge(m_S, lo, lam_S_0=lam_S_0, mu_max=mu_max, n_steps=2000)[criterion]:
        return 0.0
    while hi < 10.0 and run_3scalar_rge(m_S, hi, lam_S_0=lam_S_0, mu_max=mu_max, n_steps=2000)[criterion]:
        hi *= 1.5
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if run_3scalar_rge(m_S, mid, lam_S_0=lam_S_0, mu_max=mu_max, n_steps=2000)[criterion]:
            lo = mid
        else:
            hi = mid
    return lo


def main():
    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("=== Wave 47 Track W47-A7: T9 Vacuum Stability & Leptogenesis Full 2-Loop Audit ===")

    # ------------------------------------------------------------------
    # 1. Verify exact reproduction of W46-A6 reference (NO, m_1=0, R=I)
    # ------------------------------------------------------------------
    m3_ref, diag_ref = solve_m3_max_seq("NO", 0.0, 0.0, mu_max=M_PL_FULL, n_seg=50)
    win_ref = math.log10(m3_ref / M_LEPTO_FLAV_REF)
    print(f"\n[Task 1] W46-A6 reproduction at ({T9_LAM_HP:.4f}, {T9_LAM_P:.4f}), M_Pl={M_PL_FULL:.3e} GeV:")
    print(f"  M3_max = {m3_ref:.4e} GeV  (W46-A6 ref: 3.4654e+14 GeV, diff={100*(m3_ref/3.465411941115095e14 - 1):+.4f}%)")
    print(f"  Flavored margin = {win_ref:.3f} dex  (W46-A6 ref: 5.079 dex)")
    print(f"  k3_ratio = {diag_ref.get('kappa_ratio_kmax', 0):.4f}, max_lam = {diag_ref.get('max_lam', 0):.3f}, "
          f"|b2/b1|_max = {diag_ref.get('max_ratio', 0):.3f}, min_lH = {diag_ref.get('min_lH', 0):.5f}")

    # Also check same benchmark at reduced Planck mass M_P = 2.435e18 GeV
    m3_ref_mp, diag_ref_mp = solve_m3_max_seq("NO", 0.0, 0.0, mu_max=M_P_RED, n_seg=50)
    print(f"  [At M_P_red = {M_P_RED:.3e} GeV] M3_max = {m3_ref_mp:.4e} GeV, "
          f"win = {math.log10(m3_ref_mp/M_LEPTO_FLAV_REF):.3f} dex")

    # ------------------------------------------------------------------
    # 2. Full NO vs IO grid across m_lightest & |Im z|
    # ------------------------------------------------------------------
    print("\n[Task 2] NO vs IO Sequential Threshold-Matched kappa(mu) Grid (M_Pl = 1.22089e19 GeV):")
    print(f"{'Ord':>3s} {'m_l':>5s} {'|Imz|':>5s} | {'M3_max':>10s} | {'DI_abs':>6s} {'DI_con':>6s} {'Flav':>6s} | {'kmax_r':>6s} {'|b2/b1|':>7s} {'min_lH':>7s}")
    print("-" * 85)

    m_lights = [0.0, 0.01, 0.03, 0.05]
    im_zs = [0.0, 0.5, 1.0, 1.5]
    grid_results = []

    for ordering in ("NO", "IO"):
        for ml in m_lights:
            lb = leptogenesis_m1_bounds(ordering, ml)
            for imz in im_zs:
                m3_val, diag = solve_m3_max_seq(ordering, ml, imz, mu_max=M_PL_FULL, n_seg=50)
                if m3_val > 0.0:
                    margin_di_abs = math.log10(m3_val / lb["M1_DI_abs_GeV"])
                    margin_di_cons = math.log10(m3_val / lb["M1_DI_cons_GeV"])
                    margin_flav = math.log10(m3_val / lb["M1_flav_GeV"])
                    margin_di_12 = (
                        math.log10(m3_val / lb["M1_DI_strict_12_IO_GeV"])
                        if lb["M1_DI_strict_12_IO_GeV"] is not None else None
                    )
                else:
                    margin_di_abs = margin_di_cons = margin_flav = margin_di_12 = None

                rec = {
                    "ordering": ordering,
                    "m_lightest_ev": ml,
                    "im_z": imz,
                    "M3_max_GeV": m3_val,
                    "m_ev": lb["m_ev"],
                    "M1_DI_abs_GeV": lb["M1_DI_abs_GeV"],
                    "M1_DI_cons_GeV": lb["M1_DI_cons_GeV"],
                    "M1_DI_strict_12_IO_GeV": lb["M1_DI_strict_12_IO_GeV"],
                    "M1_flav_GeV": lb["M1_flav_GeV"],
                    "margin_DI_abs_dex": margin_di_abs,
                    "margin_DI_cons_dex": margin_di_cons,
                    "margin_DI_strict_12_IO_dex": margin_di_12,
                    "margin_flav_dex": margin_flav,
                    "margin_fixed_2p89e9_dex": math.log10(m3_val / M_LEPTO_FLAV_REF) if m3_val > 0.0 else None,
                    "kappa_ratio_kmax": diag.get("kappa_ratio_kmax"),
                    "max_lam": diag.get("max_lam"),
                    "max_ratio": diag.get("max_ratio"),
                    "min_lH": diag.get("min_lH"),
                    "ok": diag.get("ok", False),
                }
                grid_results.append(rec)
                if m3_val > 0.0:
                    print(f"{ordering:>3s} {ml:5.2f} {imz:5.1f} | {m3_val:10.4e} | "
                          f"{margin_di_abs:6.3f} {margin_di_cons:6.3f} {margin_flav:6.3f} | "
                          f"{diag['kappa_ratio_kmax']:6.3f} {diag['max_ratio']:7.3f} {diag['min_lH']:7.4f}")
                else:
                    print(f"{ordering:>3s} {ml:5.2f} {imz:5.1f} |    FAILED  |  --     --     --   |  --      --      --")

    # ------------------------------------------------------------------
    # 3. Coupled 3-scalar stability (H, phi, S) up to M_P = 2.435e18 GeV
    # ------------------------------------------------------------------
    print(f"\n[Task 3] Coupled 3-Scalar Stability (H, phi, S) up to M_P = {M_P_RED:.3e} GeV:")
    benchmarks = [
        ("T9_only (lam_HS=0)", 62.58, 0.0, 0.0),
        ("T9 + funnel_fBE (62.58 GeV, 1.631e-4)", 62.58, 1.630945e-4, 0.01),
        ("T9 + funnel_cBE (62.58 GeV, 1.849e-4)", 62.58, 1.848870e-4, 0.01),
        ("T9 + funnel_nBE (62.58 GeV, 2.107e-4)", 62.58, 2.107023e-4, 0.01),
        ("T9 + 15TeV_EMD_dil (lam_HS=0.12)", 15000.0, 0.12, 0.01),
        ("T9 + 15TeV_mod (lam_HS=0.25)", 15000.0, 0.25, 0.01),
        ("T9 + 15TeV_mod (lam_HS=0.50)", 15000.0, 0.50, 0.01),
        ("T9 + 15TeV_high (lam_HS=1.00)", 15000.0, 1.00, 0.01),
        ("T9 + 15TeV_stdRD (lam_HS=4.62)", 15000.0, 4.62, 0.01),
    ]
    portal_results = []
    for name, ms, lhs, ls in benchmarks:
        r_mp = run_3scalar_rge(ms, lhs, lam_S_0=ls, mu_max=M_P_RED, n_steps=4000, use_2loop=True)
        r_mpl = run_3scalar_rge(ms, lhs, lam_S_0=ls, mu_max=M_PL_FULL, n_steps=4000, use_2loop=True)
        r_mp["name"] = name
        r_mp["M_Pl_full_check"] = {
            "lH_strictly_positive": r_mpl["lH_strictly_positive"],
            "pert_ok_sqrt4pi": r_mpl["pert_ok_sqrt4pi"],
            "no_landau_pole": r_mpl["no_landau_pole"],
            "weak_coupling_b2b1_lt_0p5": r_mpl["weak_coupling_b2b1_lt_0p5"],
            "min_lH": r_mpl["min_lH"],
            "max_lam": r_mpl["max_lam"],
            "max_b2_over_b1": r_mpl["max_b2_over_b1"],
        }
        portal_results.append(r_mp)
        lp_str = f"{r_mp['mu_landau_GeV']:.2e}" if r_mp["mu_landau_GeV"] else "None"
        pf_str = f"{r_mp['mu_pert_fail_GeV']:.2e}" if r_mp["mu_pert_fail_GeV"] else "None"
        print(f"  {name:39s} | lH>0:{str(r_mp['lH_strictly_positive']):5s} (min={r_mp['min_lH']:.4f}) | "
              f"pert:{str(r_mp['pert_ok_sqrt4pi']):5s} (fail={pf_str}) | "
              f"LP={lp_str} | max_lam={r_mp['max_lam']:.3f} | |b2/b1|={r_mp['max_b2_over_b1']:.3f}")

    # Critical lam_HS thresholds at m_S = 15 TeV with T9 active
    crit_weak = find_critical_lam_hs(15000.0, "weak_coupling_b2b1_lt_0p5", lam_S_0=0.01, mu_max=M_P_RED)
    crit_pert = find_critical_lam_hs(15000.0, "pert_ok_sqrt4pi", lam_S_0=0.01, mu_max=M_P_RED)
    crit_lp = find_critical_lam_hs(15000.0, "no_landau_pole", lam_S_0=0.01, mu_max=M_P_RED)
    print(f"\n  Critical lam_HS(m_S=15 TeV) with T9 active up to M_P={M_P_RED:.3e} GeV:")
    print(f"    |b2/b1| < 0.5 threshold : lam_HS^crit = {crit_weak:.4f}")
    print(f"    max|lam| < sqrt(4pi)    : lam_HS^crit = {crit_pert:.4f}")
    print(f"    no Landau pole (<100)   : lam_HS^crit = {crit_lp:.4f}")

    # Sanity check: 15 TeV EMD_dil (0.12) sensitivity to lam_S_0 and lam_pS_0
    sens_15 = []
    for ls in (0.001, 0.01, 0.05, 0.1):
        for lps in (0.0, 0.01, 0.05):
            rs = run_3scalar_rge(15000.0, 0.12, lam_S_0=ls, lam_pS_0=lps, mu_max=M_P_RED, n_steps=2500)
            sens_15.append({
                "lam_S_0": ls, "lam_pS_0": lps,
                "lH_strictly_positive": rs["lH_strictly_positive"],
                "pert_ok_sqrt4pi": rs["pert_ok_sqrt4pi"],
                "weak_coupling_b2b1_lt_0p5": rs["weak_coupling_b2b1_lt_0p5"],
                "min_lH": rs["min_lH"],
                "max_lam": rs["max_lam"],
                "max_b2_over_b1": rs["max_b2_over_b1"],
            })

    # Verify exact 2-scalar == 3-scalar reduction at lam_HS = lam_S = lam_pS = 0
    b1_2, b2_2 = mv_betas_2scalar(0.46, 0.64, 1.16, 0.93, 0.126, 0.49, 0.065, 0.0, 0.0)
    b1_3, b2_3 = mv_betas_3scalar(0.46, 0.64, 1.16, 0.93, 0.126, 0.49, 0.065, 0.0, 0.0, 0.0)
    max_red_diff = max(max(abs(a - b) for a, b in zip(b1_2, b1_3[:7])),
                       max(abs(a - b) for a, b in zip(b2_2, b2_3[:7])))
    print(f"\n  [Reduction check] max |beta_3scalar - beta_2scalar| at lam_HS=lam_S=lam_pS=0: {max_red_diff:.2e}")

    elapsed = time.time() - t0
    summary = {
        "track": "W47-A7",
        "timestamp": "2026-12-22",
        "elapsed_sec": round(elapsed, 2),
        "inputs": {
            "m_t_GeV": M_T,
            "m_H_GeV": M_H,
            "alpha_s": ALPHA_S,
            "T9_opt_lam_Hphi": T9_LAM_HP,
            "T9_opt_lam_phi": T9_LAM_P,
            "M1_FIXED_GeV": M1_FIXED,
            "M2_RATIO": M2_RATIO,
            "M_PL_FULL_GeV": M_PL_FULL,
            "M_P_RED_GeV": M_P_RED,
            "M_LEPTO_FLAV_REF_GeV": M_LEPTO_FLAV_REF,
            "M_DI_REF_NO0_GeV": M_DI_REF_NO0,
            "M_DI_CONS_NO0_GeV": M_DI_CONS_NO0,
            "NO_params": {"dm21_sq": DM21_SQ, "dm31_sq": DM31_SQ_NO, "angles_deg": NO_ANGLES},
            "IO_params": {"dm21_sq": DM21_SQ, "dm32_sq": DM32_SQ_IO, "angles_deg": IO_ANGLES},
        },
        "task1_w46_a6_reproduction": {
            "M3_max_MPl_full_GeV": m3_ref,
            "window_dex_above_2p89e9": win_ref,
            "rel_diff_vs_w46_a6_pct": 100.0 * (m3_ref / 3.465411941115095e14 - 1.0),
            "diag_MPl_full": diag_ref,
            "M3_max_MP_red_GeV": m3_ref_mp,
            "window_dex_MP_red": math.log10(m3_ref_mp / M_LEPTO_FLAV_REF),
            "diag_MP_red": diag_ref_mp,
        },
        "task2_no_vs_io_grid": grid_results,
        "task3_coupled_portal_stability": {
            "benchmarks_MP_red": portal_results,
            "critical_lam_HS_15TeV_MP_red": {
                "weak_coupling_b2b1_lt_0p5": crit_weak,
                "pert_ok_sqrt4pi": crit_pert,
                "no_landau_pole": crit_lp,
            },
            "sensitivity_15TeV_emd_dil_0p12": sens_15,
            "beta_reduction_max_diff": max_red_diff,
        },
    }

    out_json = os.path.join(out_dir, "w47_a7_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
