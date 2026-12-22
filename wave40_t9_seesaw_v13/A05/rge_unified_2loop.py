#!/usr/bin/env python3
"""
Wave 40 Track A5: Unified 2-Loop SM + Real Singlet + Type-I Seesaw + xi_H(mu) RGE Solver
and Validated Preheating / dS Survival Envelope.

Conventions:
  V(H, phi) = -mu_H^2 |H|^2 + lambda_H |H|^4
              + (1/2) m_phi^2 phi^2 + (lambda_phi / 4) phi^4
              + (lambda_{Hphi} / 2) |H|^2 phi^2
              + xi_H R |H|^2 + (1/2) xi_phi R phi^2
  (Conformal coupling: xi_H = xi_phi = -1/6 in this sign convention.)

  GUT-normalized hypercharge: g_1 = sqrt(5/3) * g'
  RGE: dX / d(ln mu) = beta_X^(1) / (16 pi^2) + beta_X^(2) / (16 pi^2)^2

  Type-I Seesaw matching at mu = M_R:
    m_nu = (y_nu^2 v^2) / (2 M_R)  =>  S_nu = Tr(y_nu^dag y_nu) = 2 M_R sum(m_nu) / v^2
    Active for mu >= M_R; decoupled (y_nu = 0) for mu < M_R.

  Inputs: PDG 2024
    m_t     = 172.57 +/- 0.29 GeV
    m_H     = 125.20 +/- 0.11 GeV
    alpha_s = 0.1180 +/- 0.0009
    M_W     = 80.3692 GeV
    M_Z     = 91.1880 GeV
    v       = 246.21965 GeV
    M_P     = 2.435e18 GeV
    H_*     = 1.3e13 GeV
    T_U     = 13.79 Gyr = 6.597e41 GeV^-1
"""

import json
import math
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ==============================================================================
# Constants & PDG 2024 Inputs
# ==============================================================================
PI = math.pi
FOUR_PI = 4.0 * PI
ONE_OVER_16PI2 = 1.0 / (16.0 * PI * PI)

MT_CENTRAL = 172.57
MT_ERR = 0.29
MH_CENTRAL = 125.20
MH_ERR = 0.11
ALPHAS_CENTRAL = 0.1180
ALPHAS_ERR = 0.0009
MW_CENTRAL = 80.3692
V_EW = 246.21965
M_P = 2.435e18
H_STAR = 1.3e13
M_NU_EFF = 0.050e-9  # 0.050 eV in GeV (sqrt(Delta m_atm^2), normal ordering)
T_U_GEV_INV = 13.79e9 * 365.25 * 24 * 3600 / 6.582119569e-25  # ~6.605e41 GeV^-1

LN_MT = math.log(MT_CENTRAL)
LN_MP = math.log(M_P)
LN_HSTAR = math.log(H_STAR)


def sm_msbar_at_mt(m_t=MT_CENTRAL, m_H=MH_CENTRAL, alpha_s=ALPHAS_CENTRAL, m_W=MW_CENTRAL):
    """
    NNLO MS-bar SM couplings at mu = m_t using Buttazzo et al. (2013) [arXiv:1307.3536]
    linearized threshold matching around (M_t=173.34, M_h=125.15, alpha_s=0.1184, M_W=80.384).
    Returns (g1, g2, g3, y_t, lam_H) with GUT-normalized g1 = sqrt(5/3) * g'.
    """
    d_mt = m_t - 173.34
    d_mh = m_H - 125.15
    d_as = (alpha_s - 0.1184) / 0.0007
    d_mw = (m_W - 80.384) / 0.014

    g3 = 1.1666 + 0.00314 * d_as - 0.00046 * d_mt
    g2 = 0.64779 + 0.00004 * d_mt + 0.00011 * d_mw
    gp = 0.35830 + 0.00011 * d_mt - 0.00020 * d_mw
    g1 = math.sqrt(5.0 / 3.0) * gp

    y_t = 0.93690 + 0.00556 * d_mt - 0.00042 * d_as - 0.00001 * d_mh
    lam_H = 0.12604 + 0.00206 * d_mh - 0.00004 * d_mt
    return g1, g2, g3, y_t, lam_H


# ==============================================================================
# Full 2-Loop Beta Functions: SM + Real Singlet + Type-I Seesaw + xi_H, xi_phi
# ==============================================================================
def beta_all(t, y, ln_MR, y_nu_at_MR, n_R=1, y_nu_2loop=True, two_loop=True, portal_2loop=True):
    """
    State vector y:
      [g1, g2, g3, y_t, y_nu, lam_H, lam_Hp, lam_p, xi_H, xi_p]
    For t < ln_MR, neutrino Yukawa is decoupled (y_nu_eff = 0).
    """
    g1, g2, g3, yt, ynu, lamH, lamHp, lamp, xiH, xip = y

    # Guard against runaway divergence during ODE trial steps
    if (abs(g1) > 25 or abs(g2) > 25 or abs(g3) > 25 or abs(yt) > 25
            or abs(ynu) > 25 or abs(lamH) > 25 or abs(lamHp) > 25 or abs(lamp) > 25):
        return np.zeros(10)

    active_nu = (t >= ln_MR) and (y_nu_at_MR > 0.0)
    yn = ynu if active_nu else 0.0

    # Traces for n_R degenerate right-handed neutrinos with Yukawa y_n each
    # (for n_R=1, S_nu = y_n^2, S_nu4 = y_n^4, S_nu6 = y_n^6)
    g1_2, g2_2, g3_2 = g1 * g1, g2 * g2, g3 * g3
    g1_4, g2_4, g3_4 = g1_2 * g1_2, g2_2 * g2_2, g3_2 * g3_2
    yt2, yt4, yt6 = yt * yt, yt * yt * yt * yt, yt ** 6
    yn2 = yn * yn
    S_nu = n_R * yn2
    S_nu4 = n_R * yn2 * yn2
    S_nu6 = n_R * yn2 * yn2 * yn2

    lamH2, lamH3 = lamH * lamH, lamH * lamH * lamH
    lamHp2, lamHp3 = lamHp * lamHp, lamHp * lamHp * lamHp
    lamp2, lamp3 = lamp * lamp, lamp * lamp * lamp

    # ---- 1-loop ----
    dg1_1 = (41.0 / 10.0) * g1_2 * g1
    dg2_1 = (-19.0 / 6.0) * g2_2 * g2
    dg3_1 = -7.0 * g3_2 * g3

    dyt_1 = yt * (4.5 * yt2 + S_nu - 8.0 * g3_2 - 2.25 * g2_2 - 0.85 * g1_2)
    dyn_1 = yn * (1.5 * yn2 + S_nu + 3.0 * yt2 - 2.25 * g2_2 - 0.45 * g1_2) if active_nu else 0.0

    dlamH_1 = (
        24.0 * lamH2 + 0.5 * lamHp2
        + 4.0 * lamH * (3.0 * yt2 + S_nu)
        - 6.0 * yt4 - 2.0 * S_nu4
        - 3.0 * lamH * (3.0 * g2_2 + 0.6 * g1_2)
        + 0.375 * (2.0 * g2_4 + (g2_2 + 0.6 * g1_2) ** 2)
    )
    dlamHp_1 = lamHp * (
        12.0 * lamH + 6.0 * lamp + 4.0 * lamHp
        + 6.0 * yt2 + 2.0 * S_nu
        - 4.5 * g2_2 - 0.9 * g1_2
    )
    dlamp_1 = 18.0 * lamp2 + 2.0 * lamHp2

    dxiH_1 = (xiH + 1.0 / 6.0) * (
        12.0 * lamH + 6.0 * yt2 + 2.0 * S_nu - 4.5 * g2_2 - 0.9 * g1_2
    ) + (xip + 1.0 / 6.0) * lamHp
    dxip_1 = (xip + 1.0 / 6.0) * (6.0 * lamp) + 4.0 * (xiH + 1.0 / 6.0) * lamHp

    if not two_loop:
        return ONE_OVER_16PI2 * np.array([
            dg1_1, dg2_1, dg3_1, dyt_1, dyn_1, dlamH_1, dlamHp_1, dlamp_1, dxiH_1, dxip_1
        ])

    # ---- 2-loop ----
    dg1_2 = g1_2 * g1 * (
        (199.0 / 50.0) * g1_2 + 2.7 * g2_2 + 8.8 * g3_2
        - 1.7 * yt2 - (0.3 * S_nu if y_nu_2loop else 0.0)
    )
    dg2_2 = g2_2 * g2 * (
        0.9 * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2
        - 1.5 * yt2 - (0.5 * S_nu if y_nu_2loop else 0.0)
    )
    dg3_2 = g3_2 * g3 * (
        1.1 * g1_2 + 4.5 * g2_2 - 26.0 * g3_2 - 2.0 * yt2
    )

    dyt_2_nu = (
        -2.25 * S_nu4 - 6.75 * yt2 * S_nu + (0.375 * g1_2 + 1.875 * g2_2) * S_nu
    ) if y_nu_2loop else 0.0
    dyt_2_p = 0.25 * lamHp2 if portal_2loop else 0.0

    dyt_2 = yt * (
        -12.0 * yt4 + 6.0 * lamH2 - 12.0 * lamH * yt2
        + yt2 * ((393.0 / 80.0) * g1_2 + (225.0 / 16.0) * g2_2 + 36.0 * g3_2)
        + (1187.0 / 600.0) * g1_4 - 0.45 * g1_2 * g2_2 + (19.0 / 15.0) * g1_2 * g3_2
        - 5.75 * g2_4 + 9.0 * g2_2 * g3_2 - 108.0 * g3_4
        + dyt_2_nu + dyt_2_p
    )

    if active_nu and y_nu_2loop:
        dyn_2 = yn * (
            -1.5 * yn2 * yn2 - 2.25 * S_nu4 - 2.25 * yn2 * S_nu
            - 6.75 * yt4 - 6.75 * yt2 * yn2
            + 6.0 * lamH2 - 12.0 * lamH * yn2 + (0.25 * lamHp2 if portal_2loop else 0.0)
            + yt2 * ((17.0 / 8.0) * g1_2 + (45.0 / 8.0) * g2_2 + 20.0 * g3_2)
            + yn2 * ((93.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2)
            + S_nu * (0.375 * g1_2 + 1.875 * g2_2)
            + (21.0 / 200.0) * g1_4 - 1.35 * g1_2 * g2_2 - 5.75 * g2_4
        )
    else:
        dyn_2 = 0.0

    # SM 2-loop beta_lamH written directly in g1 = sqrt(5/3)*g'
    # Exact conversion from Buttazzo et al. (2013) Eq. (40) using g'^2 = (3/5) g1^2:
    #   -379/48 g'^6 = -379/48 * (27/125) g1^6 = -3411/2000 g1^6
    #   -559/48 g'^4 g2^2 = -559/48 * (9/25) g1^4 g2^2 = -1677/400 g1^4 g2^2
    #   -289/48 g'^2 g2^4 = -289/48 * (3/5) g1^2 g2^4 = -289/80 g1^2 g2^4
    #   +305/16 g2^6
    #   +629/24 g'^4 lam = +629/24 * (9/25) g1^4 lam = +1887/200 g1^4 lam
    #   +39/4 g'^2 g2^2 lam = +39/4 * (3/5) g1^2 g2^2 lam = +117/20 g1^2 g2^2 lam
    #   -73/8 g2^4 lam
    #   +108/5 g1^2 lam^2 + 108 g2^2 lam^2
    #   -171/100 g1^4 yt^2 + 63/10 g1^2 g2^2 yt^2 - 9/4 g2^4 yt^2
    #   -16/5 * (3/5) = -48/25 -> actually Buttazzo has -8/5 g'^2 yt^4? Let's use gp2 directly!
    gp2 = 0.6 * g1_2
    gp4 = gp2 * gp2
    gp6 = gp4 * gp2

    dlamH_2_sm = (
        -312.0 * lamH3 - 144.0 * lamH2 * yt2 - 3.0 * lamH * yt4 + 30.0 * yt6
        + lamH2 * (36.0 * gp2 + 108.0 * g2_2)
        + lamH * yt2 * ((85.0 / 6.0) * gp2 + 22.5 * g2_2 + 80.0 * g3_2)
        + yt4 * (-(8.0 / 3.0) * gp2 - 32.0 * g3_2)
        + lamH * ((629.0 / 24.0) * gp4 + (39.0 / 4.0) * gp2 * g2_2 - (73.0 / 8.0) * g2_4)
        + yt2 * (-(19.0 / 4.0) * gp4 + (21.0 / 2.0) * gp2 * g2_2 - 2.25 * g2_4)
        + (305.0 / 16.0) * g2_4 * g2_2
        - (289.0 / 48.0) * gp2 * g2_4
        - (559.0 / 48.0) * gp4 * g2_2
        - (379.0 / 48.0) * gp6
    )

    dlamH_2_p = (-10.0 * lamH * lamHp2 - 2.0 * lamHp3) if portal_2loop else 0.0
    dlamH_2_nu = (
        -48.0 * lamH2 * S_nu - lamH * S_nu4 + 10.0 * S_nu6
        + lamH * S_nu * (1.5 * g1_2 + 7.5 * g2_2)
        + S_nu * (-(9.0 / 100.0) * g1_4 + 0.3 * g1_2 * g2_2 - 0.75 * g2_4)
    ) if y_nu_2loop else 0.0

    dlamH_2 = dlamH_2_sm + dlamH_2_p + dlamH_2_nu

    if portal_2loop:
        dlamHp_2 = lamHp * (
            -60.0 * lamH2 - 15.0 * lamp2 - 10.5 * lamHp2
            - 72.0 * lamH * lamHp - 36.0 * lamp * lamHp
            - 72.0 * lamH * yt2 - 24.0 * lamH * (S_nu if y_nu_2loop else 0.0)
            - 12.0 * lamHp * yt2 - 4.0 * lamHp * (S_nu if y_nu_2loop else 0.0)
            - 13.5 * yt4 - (4.5 * S_nu4 if y_nu_2loop else 0.0)
            + yt2 * (4.25 * g1_2 + 11.25 * g2_2 + 40.0 * g3_2)
            + (S_nu * (0.75 * g1_2 + 3.75 * g2_2) if y_nu_2loop else 0.0)
            + lamH * (7.2 * g1_2 + 36.0 * g2_2)
            + lamHp * (1.2 * g1_2 + 6.0 * g2_2)
            + (1671.0 / 400.0) * g1_4 + (9.0 / 8.0) * g1_2 * g2_2 - (145.0 / 16.0) * g2_4
        )
        dlamp_2 = (
            -204.0 * lamp3 - 20.0 * lamp * lamHp2 - 8.0 * lamHp3
            - 24.0 * lamHp2 * yt2 - 8.0 * lamHp2 * (S_nu if y_nu_2loop else 0.0)
            + lamHp2 * (4.8 * g1_2 + 24.0 * g2_2)
        )
    else:
        dlamHp_2 = 0.0
        dlamp_2 = 0.0

    dxiH_2 = (xiH + 1.0 / 6.0) * (
        -60.0 * lamH2 - (1.5 * lamHp2 if portal_2loop else 0.0)
        - 72.0 * lamH * yt2 - 24.0 * lamH * (S_nu if y_nu_2loop else 0.0)
        - 13.5 * yt4 - (4.5 * S_nu4 if y_nu_2loop else 0.0)
        + yt2 * (4.25 * g1_2 + 11.25 * g2_2 + 40.0 * g3_2)
        + (S_nu * (0.75 * g1_2 + 3.75 * g2_2) if y_nu_2loop else 0.0)
        + lamH * (7.2 * g1_2 + 36.0 * g2_2)
        + (1671.0 / 400.0) * g1_4 + (9.0 / 8.0) * g1_2 * g2_2 - (145.0 / 16.0) * g2_4
    ) - (6.0 * (xip + 1.0 / 6.0) * lamHp * (lamHp + lamp) if portal_2loop else 0.0)

    dxip_2 = (xip + 1.0 / 6.0) * (-30.0 * lamp2 - (6.0 * lamHp2 if portal_2loop else 0.0))

    b1 = np.array([dg1_1, dg2_1, dg3_1, dyt_1, dyn_1, dlamH_1, dlamHp_1, dlamp_1, dxiH_1, dxip_1])
    b2 = np.array([dg1_2, dg2_2, dg3_2, dyt_2, dyn_2, dlamH_2, dlamHp_2, dlamp_2, dxiH_2, dxip_2])
    return ONE_OVER_16PI2 * b1 + (ONE_OVER_16PI2 * ONE_OVER_16PI2) * b2


# ==============================================================================
# Integration & Survival Analysis
# ==============================================================================
def integrate_rge(M_R, lamHp_0, xiH_0, lamp_0=0.05, xip_0=0.0,
                  m_t=MT_CENTRAL, m_H=MH_CENTRAL, alpha_s=ALPHAS_CENTRAL,
                  n_R=1, y_nu_2loop=True, two_loop=True, portal_2loop=True,
                  m_nu=M_NU_EFF, n_grid=250):
    """
    Integrates the RGE system from mu = m_t to mu = M_P with exact matching at mu = M_R.
    Returns dict with arrays and diagnostics.
    """
    g1, g2, g3, yt, lamH = sm_msbar_at_mt(m_t=m_t, m_H=m_H, alpha_s=alpha_s)
    ln_MR = math.log(M_R) if M_R > 0 else LN_MP + 10.0

    # Seesaw Yukawa at mu = M_R: S_nu = 2 M_R m_nu / v^2, y_nu = sqrt(S_nu / n_R)
    if M_R > 0 and M_R < M_P:
        S_nu_MR = 2.0 * M_R * m_nu / (V_EW * V_EW)
        y_nu_MR = math.sqrt(S_nu_MR / n_R)
    else:
        y_nu_MR = 0.0

    def landau_event(t, y, *args):
        return FOUR_PI - np.max(np.abs(y[:8]))
    landau_event.terminal = True
    landau_event.direction = -1

    y0 = np.array([g1, g2, g3, yt, 0.0, lamH, lamHp_0, lamp_0, xiH_0, xip_0])

    has_seesaw = (M_R > m_t) and (M_R < M_P) and (y_nu_MR > 0.0)
    if has_seesaw:
        t1_eval = np.linspace(LN_MT, ln_MR, max(40, int(n_grid * (ln_MR - LN_MT) / (LN_MP - LN_MT))))
        sol1 = solve_ivp(
            beta_all, (LN_MT, ln_MR), y0,
            args=(LN_MP + 10.0, 0.0, n_R, y_nu_2loop, two_loop, portal_2loop),
            method="RK45", t_eval=t1_eval, rtol=1e-8, atol=1e-10, events=landau_event
        )
        if sol1.t_events[0].size > 0 or not sol1.success:
            return {
                "landau": True,
                "landau_scale": math.exp(sol1.t[-1]),
                "t": sol1.t, "y": sol1.y,
                "y_nu_MR": y_nu_MR,
            }
        y_mid = sol1.y[:, -1].copy()
        y_mid[4] = y_nu_MR

        # Check immediate Landau pole from y_nu_MR
        if np.max(np.abs(y_mid[:8])) >= FOUR_PI:
            return {
                "landau": True,
                "landau_scale": M_R,
                "t": sol1.t, "y": sol1.y,
                "y_nu_MR": y_nu_MR,
            }

        t2_eval = np.linspace(ln_MR, LN_MP, max(40, n_grid - len(t1_eval)))
        sol2 = solve_ivp(
            beta_all, (ln_MR, LN_MP), y_mid,
            args=(ln_MR, y_nu_MR, n_R, y_nu_2loop, two_loop, portal_2loop),
            method="RK45", t_eval=t2_eval, rtol=1e-8, atol=1e-10, events=landau_event
        )
        t_all = np.concatenate([sol1.t, sol2.t[1:]])
        y_all = np.concatenate([sol1.y, sol2.y[:, 1:]], axis=1)
        landau = (sol2.t_events[0].size > 0) or (not sol2.success) or (np.max(np.abs(y_all[:8])) >= FOUR_PI)
        landau_scale = math.exp(sol2.t_events[0][0]) if sol2.t_events[0].size > 0 else (math.exp(sol2.t[-1]) if landau else None)
    else:
        t_eval = np.linspace(LN_MT, LN_MP, n_grid)
        sol = solve_ivp(
            beta_all, (LN_MT, LN_MP), y0,
            args=(LN_MP + 10.0, 0.0, n_R, y_nu_2loop, two_loop, portal_2loop),
            method="RK45", t_eval=t_eval, rtol=1e-8, atol=1e-10, events=landau_event
        )
        t_all = sol.t
        y_all = sol.y
        landau = (sol.t_events[0].size > 0) or (not sol.success) or (np.max(np.abs(y_all[:8])) >= FOUR_PI)
        landau_scale = math.exp(sol.t_events[0][0]) if sol.t_events[0].size > 0 else (math.exp(sol.t[-1]) if landau else None)

    return {
        "landau": bool(landau),
        "landau_scale": float(landau_scale) if landau_scale is not None else None,
        "t": t_all,
        "y": y_all,
        "y_nu_MR": float(y_nu_MR),
    }


def evaluate_point(M_R, lamHp_0, xiH_0, lamp_0=0.05, xip_0=0.0,
                   m_t=MT_CENTRAL, m_H=MH_CENTRAL, alpha_s=ALPHAS_CENTRAL,
                   n_R=1, y_nu_2loop=True, two_loop=True, portal_2loop=True,
                   xi_preheat_max=10.0, m_nu=M_NU_EFF):
    """
    Evaluates all 4 survival criteria for (M_R, lamHp_0, xiH_0):
      (i)   No Landau pole below M_P (all couplings < 4*pi)
      (ii)  Starobinsky dS vacuum survival (H_* = 1.3e13 GeV, e^180-patch HM bounce B_HM > 180)
      (iii) Expanding-universe preheating stability (xi_H(H_*) <= xi_preheat_max, default 10.0)
      (iv)  Flat-space metastability (log10(Gamma_0 T_U^4) < 0) vs absolute stability (lam_H > 0)
    """
    res = integrate_rge(
        M_R, lamHp_0, xiH_0, lamp_0=lamp_0, xip_0=xip_0,
        m_t=m_t, m_H=m_H, alpha_s=alpha_s,
        n_R=n_R, y_nu_2loop=y_nu_2loop, two_loop=two_loop,
        portal_2loop=portal_2loop, m_nu=m_nu, n_grid=200
    )

    if res["landau"]:
        return {
            "M_R": M_R, "lamHp_0": lamHp_0, "xiH_0": xiH_0,
            "y_nu_MR": res["y_nu_MR"],
            "pass_landau": False,
            "landau_scale": res["landau_scale"],
            "pass_ds": False,
            "pass_preheat": False,
            "pass_preheat_8": False,
            "pass_flat": False,
            "pass_all": False,
            "flat_status": "LANDAU",
        }

    t = res["t"]
    y = res["y"]
    lamH_arr = y[5]
    xiH_arr = y[8]

    # (i) Landau pole check
    max_coupling = float(np.max(np.abs(y[:8])))
    pass_landau = (max_coupling < FOUR_PI)

    # Interpolate at H_*
    lamH_Hstar = float(np.interp(LN_HSTAR, t, lamH_arr))
    xiH_Hstar = float(np.interp(LN_HSTAR, t, xiH_arr))
    Z_xi = xiH_Hstar / xiH_0 if abs(xiH_0) > 1e-12 else 0.0

    # (iii) Preheating stability ceiling
    pass_preheat = (xiH_Hstar <= xi_preheat_max)
    pass_preheat_8 = (xiH_Hstar <= 8.0)

    # Instability scale Lambda_I
    min_idx = int(np.argmin(lamH_arr))
    lamH_min = float(lamH_arr[min_idx])
    mu_min = float(math.exp(t[min_idx]))
    lamH_MP = float(lamH_arr[-1])

    neg_idxs = np.where(lamH_arr < 0.0)[0]
    if neg_idxs.size == 0:
        Lambda_I = None
        flat_status = "STABLE"
        log10_GT4 = -np.inf
        pass_flat = True
        B_HM = np.inf
        pass_ds = True
        h_max_GeV = None
    else:
        i0 = int(neg_idxs[0])
        if i0 > 0:
            t_inst = float(np.interp(0.0, [lamH_arr[i0], lamH_arr[i0 - 1]], [t[i0], t[i0 - 1]]))
            Lambda_I = float(math.exp(t_inst))
        else:
            Lambda_I = float(math.exp(t[0]))

        # (iv) Flat-space bounce action B_0 = 8 pi^2 / (3 |lam_H(mu_min)|)
        B0_min = (8.0 * PI * PI) / (3.0 * abs(lamH_min))
        log10_GT4 = 4.0 * math.log10(T_U_GEV_INV * mu_min) - B0_min / math.log(10.0)
        if log10_GT4 < 0.0:
            flat_status = "METASTABLE"
            pass_flat = True
        else:
            flat_status = "UNSTABLE"
            pass_flat = False

        # (ii) Starobinsky dS vacuum survival: HM bounce action for
        # V_eff(h) = 6 * xi_H(mu) * H_*^2 * h^2 + 0.25 * lam_H(mu) * h^4
        # evaluated at RG scale mu = h on [H_*, M_P]
        h_grid = np.exp(np.linspace(LN_HSTAR, LN_MP, 400))
        t_h = np.log(h_grid)
        xi_h = np.interp(t_h, t, xiH_arr)
        lam_h = np.interp(t_h, t, lamH_arr)
        V_over_H4 = 6.0 * xi_h * (h_grid / H_STAR) ** 2 + 0.25 * lam_h * (h_grid / H_STAR) ** 4

        # Check if V(h) has a local maximum before turning negative (or monotonically increases up to M_P)
        neg_V = np.where(V_over_H4 < 0.0)[0]
        if neg_V.size == 0:
            # Check if there's any local max; if monotonic up to M_P, barrier is at M_P
            imax = int(np.argmax(V_over_H4))
            V_max = float(V_over_H4[imax])
            h_max_GeV = float(h_grid[imax])
            # If xi_H > 0 and V stays positive all the way to M_P, B_HM is astronomically huge
            if imax == len(h_grid) - 1:
                B_HM = float((8.0 * PI * PI / 3.0) * V_max)
            else:
                B_HM = float((8.0 * PI * PI / 3.0) * V_max)
        else:
            iv0 = int(neg_V[0])
            if iv0 == 0:
                B_HM = 0.0
                h_max_GeV = float(H_STAR)
            else:
                imax = int(np.argmax(V_over_H4[:iv0 + 1]))
                V_max = float(V_over_H4[imax])
                h_max_GeV = float(h_grid[imax])
                B_HM = float((8.0 * PI * PI / 3.0) * max(0.0, V_max))

        pass_ds = (B_HM > 180.0)

    pass_all = pass_landau and pass_ds and pass_preheat and pass_flat
    return {
        "M_R": float(M_R),
        "lamHp_0": float(lamHp_0),
        "xiH_0": float(xiH_0),
        "y_nu_MR": float(res["y_nu_MR"]),
        "max_coupling": max_coupling,
        "lamH_Hstar": lamH_Hstar,
        "lamH_min": lamH_min,
        "lamH_MP": lamH_MP,
        "mu_min": mu_min,
        "Lambda_I": Lambda_I,
        "xiH_Hstar": xiH_Hstar,
        "Z_xi": Z_xi,
        "B_HM": float(B_HM) if np.isfinite(B_HM) else "inf",
        "h_max_GeV": h_max_GeV,
        "log10_GT4": float(log10_GT4) if np.isfinite(log10_GT4) else "-inf",
        "flat_status": flat_status,
        "pass_landau": bool(pass_landau),
        "pass_ds": bool(pass_ds),
        "pass_preheat": bool(pass_preheat),
        "pass_preheat_8": bool(pass_preheat_8),
        "pass_flat": bool(pass_flat),
        "pass_all": bool(pass_all),
    }


def find_MR_max(lamHp_0, xiH_0, lamp_0=0.05, n_R=1, y_nu_2loop=True,
                two_loop=True, portal_2loop=True, require_flat_only=False,
                require_abs_stability=False, m_t=MT_CENTRAL, m_H=MH_CENTRAL,
                alpha_s=ALPHAS_CENTRAL, xi_preheat_max=10.0):
    """
    Bisects log10(M_R) on [10^11, 10^16.5] GeV to find the exact maximum M_R
    satisfying the specified survival criterion.
    """
    def ok(log10_mr):
        r = evaluate_point(
            10.0 ** log10_mr, lamHp_0, xiH_0, lamp_0=lamp_0,
            n_R=n_R, y_nu_2loop=y_nu_2loop, two_loop=two_loop,
            portal_2loop=portal_2loop, m_t=m_t, m_H=m_H, alpha_s=alpha_s,
            xi_preheat_max=xi_preheat_max
        )
        if require_abs_stability:
            return r["pass_landau"] and (r["flat_status"] == "STABLE")
        if require_flat_only:
            return r["pass_landau"] and r["pass_flat"]
        return r["pass_all"]

    lo, hi = 11.0, 16.5
    if not ok(lo):
        return None
    # If ok at hi, return 10^hi
    if ok(hi):
        return 10.0 ** hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return 10.0 ** lo


def main():
    t0 = time.time()
    print("=" * 72)
    print("Wave 40 Track A5: Unified 2-Loop SM + Singlet + Type-I Seesaw + xi_H RGE")
    print("=" * 72)

    g1, g2, g3, yt, lamH = sm_msbar_at_mt()
    print(f"\n[1] PDG 2024 MS-bar inputs at mu = m_t = {MT_CENTRAL} GeV:")
    print(f"    g1={g1:.5f} (g'={g1*math.sqrt(0.6):.5f}), g2={g2:.5f}, g3={g3:.5f}")
    print(f"    y_t={yt:.5f}, lam_H={lamH:.5f}")

    # Pure SM baseline check
    sm = evaluate_point(0.0, 0.0, 1.0, lamp_0=0.0, two_loop=True, portal_2loop=False)
    print(f"\n[2] Pure SM 2-loop baseline (M_R=0, lam_Hp=0, xi_H(m_t)=1.0):")
    print(f"    Lambda_I = {sm['Lambda_I']:.3e} GeV, lam_H(H_*) = {sm['lamH_Hstar']:.5f}, "
          f"lam_H(M_P) = {sm['lamH_MP']:.5f}, lam_H_min = {sm['lamH_min']:.5f}")
    print(f"    Z_xi(H_*/m_t) = {sm['Z_xi']:.4f} (cf. W39-A3: 1.1842)")
    print(f"    Flat status = {sm['flat_status']}, log10(Gamma_0 T_U^4) = {sm['log10_GT4']:.2f}")

    # Check Z_xi across xi_H(m_t)
    z_xi_table = []
    for xi0 in [0.5, 1.0, 2.0, 5.0, 8.0, 8.44, 10.0]:
        r = evaluate_point(0.0, 0.0, xi0, lamp_0=0.0, two_loop=True, portal_2loop=False)
        z_xi_table.append({
            "xiH_0": xi0, "xiH_Hstar": r["xiH_Hstar"], "Z_xi": r["Z_xi"],
            "B_HM": r["B_HM"], "pass_ds": r["pass_ds"],
            "pass_preheat_10": r["pass_preheat"], "pass_preheat_8": r["pass_preheat_8"]
        })

    # [3] 1-loop vs 2-loop y_nu shift in M_R^max (pure SM + Type-I Seesaw, lam_Hp=0)
    print("\n[3] 1-loop vs 2-loop y_nu shift in M_R^max (lam_Hp=0, xi_H(m_t)=5.0, n_R=1):")
    mr_1loop_flat = find_MR_max(0.0, 5.0, lamp_0=0.0, n_R=1, y_nu_2loop=False, require_flat_only=True)
    mr_2loop_flat = find_MR_max(0.0, 5.0, lamp_0=0.0, n_R=1, y_nu_2loop=True, require_flat_only=True)
    mr_1loop_all = find_MR_max(0.0, 5.0, lamp_0=0.0, n_R=1, y_nu_2loop=False, require_flat_only=False)
    mr_2loop_all = find_MR_max(0.0, 5.0, lamp_0=0.0, n_R=1, y_nu_2loop=True, require_flat_only=False)

    # Also test n_R=3 (degenerate)
    mr_1loop_n3 = find_MR_max(0.0, 5.0, lamp_0=0.0, n_R=3, y_nu_2loop=False, require_flat_only=True)
    mr_2loop_n3 = find_MR_max(0.0, 5.0, lamp_0=0.0, n_R=3, y_nu_2loop=True, require_flat_only=True)

    shift_flat_pct = 100.0 * (mr_2loop_flat - mr_1loop_flat) / mr_1loop_flat
    shift_all_pct = 100.0 * (mr_2loop_all - mr_1loop_all) / mr_1loop_all
    print(f"    Flat-space metastability (n_R=1): 1-loop y_nu = {mr_1loop_flat:.4e} GeV, "
          f"2-loop y_nu = {mr_2loop_flat:.4e} GeV (shift = {shift_flat_pct:+.2f}%)")
    print(f"    Full 4-cond (n_R=1, xi_H0=5.0):   1-loop y_nu = {mr_1loop_all:.4e} GeV, "
          f"2-loop y_nu = {mr_2loop_all:.4e} GeV (shift = {shift_all_pct:+.2f}%)")
    print(f"    Flat-space metastability (n_R=3): 1-loop y_nu = {mr_1loop_n3:.4e} GeV, "
          f"2-loop y_nu = {mr_2loop_n3:.4e} GeV (shift = {100.0*(mr_2loop_n3-mr_1loop_n3)/mr_1loop_n3:+.2f}%)")
    print(f"    Comparison to W39-A1 (1.1452e15 GeV): ratio(2-loop n_R=1) = {mr_2loop_flat/1.1452e15:.4f}, "
          f"delta = {(mr_2loop_flat - 1.1452e15):.4e} GeV")

    # Find exact min xi_H(m_t) for dS survival (B_HM > 180) as a function of (M_R, lam_Hp)
    def find_xi_min(M_R, lamHp_0, lamp_0=0.05, y_nu_2loop=True, n_R=1):
        def ok(xi0):
            r = evaluate_point(M_R, lamHp_0, xi0, lamp_0=lamp_0,
                               n_R=n_R, y_nu_2loop=y_nu_2loop, xi_preheat_max=100.0)
            return r["pass_landau"] and r["pass_ds"] and r["pass_flat"]
        if not ok(100.0):
            return None
        if ok(0.0):
            return 0.0
        lo, hi = 0.0, 100.0
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if ok(mid):
                hi = mid
            else:
                lo = mid
        return hi

    # [4] Map 3D Survival Envelope slice table for Paper v13
    print("\n[4] Coupled 3D Survival Envelope (M_R, lam_Hp(m_t), xi_H(m_t)):")
    print(f"    {'lam_Hp':>7s} | {'M_R [GeV]':>10s} | {'xi_min(m_t)':>11s} | {'xi_max(m_t)':>11s} | "
          f"{'xi_H(H*)@min':>12s} | {'Status':>10s} | {'lamH_min':>9s} | {'B_HM@min':>8s}")
    print("-" * 98)

    lamHp_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    MR_grid = [0.0, 1e13, 1e14, 3e14, 6e14, 1e15, 1.2e15, 1.5e15, 2e15]
    envelope_rows = []
    max_lamHp_no_landau = 0.0

    for lhp in lamHp_grid:
        lamp0 = 0.0 if lhp == 0.0 else 0.05
        # Find xi_max(m_t) from xi_H(H_*) <= 10.0
        r_ref = evaluate_point(0.0, lhp, 1.0, lamp_0=lamp0)
        if not r_ref["pass_landau"]:
            print(f"    {lhp:7.2f} | {'ALL':>10s} | {'--':>11s} | {'--':>11s} | {'--':>12s} | {'LANDAU':>10s} | {'--':>9s} | {'--':>8s}")
            continue
        max_lamHp_no_landau = lhp
        for mr in MR_grid:
            r_base = evaluate_point(mr, lhp, 1.0, lamp_0=lamp0, xi_preheat_max=100.0)
            if not r_base["pass_landau"]:
                row = {
                    "lamHp_0": lhp, "M_R": mr, "status": "LANDAU",
                    "xi_min": None, "xi_max_10": None, "xi_max_8": None, "pass_window": False
                }
                envelope_rows.append(row)
                continue
            xi_max_10 = 10.0 / r_base["Z_xi"]
            xi_max_8 = 8.0 / r_base["Z_xi"]
            xi_min = find_xi_min(mr, lhp, lamp_0=lamp0)
            if xi_min is None:
                status = "NO_DS" if r_base["pass_flat"] else "UNSTABLE"
                pass_win = False
                b_hm_min = None
                xi_hstar_min = None
            elif r_base["flat_status"] == "STABLE":
                status = "ABS_STABLE"
                pass_win = (xi_min <= xi_max_10)
                b_hm_min = "inf"
                xi_hstar_min = 0.0
            else:
                r_m = evaluate_point(mr, lhp, xi_min, lamp_0=lamp0, xi_preheat_max=100.0)
                status = "METASTABLE" if xi_min <= xi_max_10 else "PREHEAT_X"
                pass_win = (xi_min <= xi_max_10)
                b_hm_min = r_m["B_HM"]
                xi_hstar_min = r_m["xiH_Hstar"]

            row = {
                "lamHp_0": lhp,
                "M_R": mr,
                "y_nu_MR": r_base["y_nu_MR"],
                "Z_xi": r_base["Z_xi"],
                "lamH_min": r_base["lamH_min"],
                "lamH_Hstar": r_base["lamH_Hstar"],
                "Lambda_I": r_base["Lambda_I"],
                "flat_status": r_base["flat_status"],
                "log10_GT4": r_base["log10_GT4"],
                "xi_min": xi_min,
                "xi_max_10": xi_max_10,
                "xi_max_8": xi_max_8,
                "xi_hstar_min": xi_hstar_min,
                "B_HM_at_min": b_hm_min,
                "status": status,
                "pass_window": pass_win,
                "pass_window_8": (xi_min is not None and xi_min <= xi_max_8),
            }
            envelope_rows.append(row)

            # Print representative subset
            if mr in [0.0, 1e14, 3e14, 6e14, 1e15]:
                s_mr = f"{mr:.2e}" if mr > 0 else "0 (SM+phi)"
                s_ximin = f"{xi_min:.4f}" if xi_min is not None else "--"
                s_xh = f"{xi_hstar_min:.4f}" if xi_hstar_min is not None else "--"
                s_b = f"{b_hm_min:.1f}" if isinstance(b_hm_min, float) else str(b_hm_min)
                print(f"    {lhp:7.2f} | {s_mr:>10s} | {s_ximin:>11s} | {xi_max_10:11.4f} | "
                      f"{s_xh:>12s} | {status:>10s} | {r_base['lamH_min']:9.5f} | {s_b:>8s}")

    # Bisect exact lam_Hp_max before Landau pole below M_P (M_R=0, lamp_0=0.05)
    lo_l, hi_l = 0.55, 0.70
    for _ in range(30):
        mid_l = 0.5 * (lo_l + hi_l)
        if evaluate_point(0.0, mid_l, 1.0, lamp_0=0.05)["pass_landau"]:
            lo_l = mid_l
        else:
            hi_l = mid_l
    exact_lamHp_landau_max = lo_l
    print(f"\n    Exact lam_Hp^max(m_t) before Landau pole < M_P (lam_phi=0.05, M_R=0): {exact_lamHp_landau_max:.4f}")

    # [5] Find exact M_R^max across lam_Hp(m_t)
    print("\n[5] Exact M_R^max vs lam_Hp(m_t) (full 2-loop, n_R=1, xi_H(H_*)<=10.0):")
    mr_max_curve = []
    for lhp in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        lamp0 = 0.0 if lhp == 0.0 else 0.05
        mr_m_all = find_MR_max(lhp, 1.0, lamp_0=lamp0, y_nu_2loop=True, require_flat_only=False)
        mr_m_flat = find_MR_max(lhp, 1.0, lamp_0=lamp0, y_nu_2loop=True, require_flat_only=True)
        mr_m_abs = find_MR_max(lhp, 1.0, lamp_0=lamp0, y_nu_2loop=True, require_abs_stability=True)
        mr_m_1l = find_MR_max(lhp, 1.0, lamp_0=lamp0, y_nu_2loop=False, require_flat_only=True)
        mr_max_curve.append({
            "lamHp_0": lhp,
            "M_R_max_all_xi1": mr_m_all,
            "M_R_max_flat_2loop": mr_m_flat,
            "M_R_max_flat_1loop": mr_m_1l,
            "M_R_max_abs_stability": mr_m_abs,
            "shift_2l_vs_1l_pct": (100.0 * (mr_m_flat - mr_m_1l) / mr_m_1l) if (mr_m_flat and mr_m_1l) else None,
        })
        s_abs = f"{mr_m_abs:.3e}" if mr_m_abs else "None"
        s_all = f"{mr_m_all:.3e}" if mr_m_all else "None"
        s_flt = f"{mr_m_flat:.3e}" if mr_m_flat else "None"
        print(f"    lam_Hp={lhp:.2f}: flat_2L={s_flt}, all(xi0=1)={s_all}, abs_stab={s_abs}, "
              f"2L-1L={100*(mr_m_flat-mr_m_1l)/mr_m_1l if (mr_m_flat and mr_m_1l) else 0:+.2f}%")

    # [6] PDG 2024 1-sigma uncertainty band for pure SM+Seesaw M_R^max (lam_Hp=0)
    print("\n[6] PDG 2024 1-sigma sensitivity (m_t, m_H, alpha_s) for lam_Hp=0, n_R=1:")
    mr_mt_lo = find_MR_max(0.0, 5.0, lamp_0=0.0, m_t=MT_CENTRAL - MT_ERR, require_flat_only=True)
    mr_mt_hi = find_MR_max(0.0, 5.0, lamp_0=0.0, m_t=MT_CENTRAL + MT_ERR, require_flat_only=True)
    mr_as_lo = find_MR_max(0.0, 5.0, lamp_0=0.0, alpha_s=ALPHAS_CENTRAL - ALPHAS_ERR, require_flat_only=True)
    mr_as_hi = find_MR_max(0.0, 5.0, lamp_0=0.0, alpha_s=ALPHAS_CENTRAL + ALPHAS_ERR, require_flat_only=True)
    mr_mh_lo = find_MR_max(0.0, 5.0, lamp_0=0.0, m_H=MH_CENTRAL - MH_ERR, require_flat_only=True)
    mr_mh_hi = find_MR_max(0.0, 5.0, lamp_0=0.0, m_H=MH_CENTRAL + MH_ERR, require_flat_only=True)
    print(f"    m_t +/- 0.29 GeV:     [{mr_mt_hi:.4e}, {mr_mt_lo:.4e}] GeV")
    print(f"    alpha_s +/- 0.0009:   [{mr_as_lo:.4e}, {mr_as_hi:.4e}] GeV")
    print(f"    m_H +/- 0.11 GeV:     [{mr_mh_lo:.4e}, {mr_mh_hi:.4e}] GeV")

    elapsed = time.time() - t0
    print(f"\nCompleted in {elapsed:.2f} s.")

    out = {
        "metadata": {
            "wave": "Wave 40 Track A5",
            "date": "2026-12-22",
            "pdg_2024_inputs": {
                "m_t": MT_CENTRAL, "m_t_err": MT_ERR,
                "m_H": MH_CENTRAL, "m_H_err": MH_ERR,
                "alpha_s": ALPHAS_CENTRAL, "alpha_s_err": ALPHAS_ERR,
                "M_W": MW_CENTRAL, "v_EW": V_EW, "M_P": M_P, "H_star": H_STAR,
                "m_nu_eff_eV": 0.050,
            },
            "msbar_at_mt": {"g1": g1, "g2": g2, "g3": g3, "y_t": yt, "lam_H": lamH},
            "runtime_s": elapsed,
        },
        "sm_baseline": sm,
        "z_xi_table": z_xi_table,
        "y_nu_2loop_shift": {
            "n_R_1_flat_1loop_GeV": mr_1loop_flat,
            "n_R_1_flat_2loop_GeV": mr_2loop_flat,
            "n_R_1_flat_shift_pct": shift_flat_pct,
            "n_R_1_all_xi5_1loop_GeV": mr_1loop_all,
            "n_R_1_all_xi5_2loop_GeV": mr_2loop_all,
            "n_R_1_all_xi5_shift_pct": shift_all_pct,
            "n_R_3_flat_1loop_GeV": mr_1loop_n3,
            "n_R_3_flat_2loop_GeV": mr_2loop_n3,
            "n_R_3_flat_shift_pct": 100.0 * (mr_2loop_n3 - mr_1loop_n3) / mr_1loop_n3,
            "w39_a1_ref_GeV": 1.1452e15,
            "delta_vs_w39_a1_GeV": mr_2loop_flat - 1.1452e15,
            "ratio_vs_w39_a1": mr_2loop_flat / 1.1452e15,
        },
        "max_lamHp_no_landau": exact_lamHp_landau_max,
        "mr_max_curve": mr_max_curve,
        "envelope_rows": envelope_rows,
        "pdg2024_1sigma_MR_max": {
            "m_t_minus_1s": mr_mt_lo, "m_t_plus_1s": mr_mt_hi,
            "alpha_s_minus_1s": mr_as_lo, "alpha_s_plus_1s": mr_as_hi,
            "m_H_minus_1s": mr_mh_lo, "m_H_plus_1s": mr_mh_hi,
        },
    }

    out_path = "/working_dir/c_5aaabdd150589cf9/w40_a5_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved JSON results to {out_path}")


if __name__ == "__main__":
    main()
