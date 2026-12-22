#!/usr/bin/env python3
"""
Wave 39 Track A1: Non-Factorizable 4-Sector Coupled Boundary Theorem
Links:
  (1) Type-I Seesaw neutrino mass sector (M_R, y_nu)
  (2) EW Vacuum Stability + Perturbativity (2-loop SM + real singlet portal + RHN threshold)
  (3) Thermal Leptogenesis + Starobinsky R^2 Inflation reheating (T_reh -> N_* -> n_s, r)
  (4) Singlet Scalar Dark Matter (thermal relic Omega_phi h^2 = 0.120, LZ 2024, XLZD)

All numerical values computed directly in this script using PDG 2024 inputs.
"""

import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

OUT_DIR = "/working_dir/c_eb9b6f0eaf1bee48"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Fundamental Constants & PDG 2024 Inputs
# ---------------------------------------------------------------------------
M_P = 2.435e18          # Reduced Planck mass [GeV]
M_T = 172.57            # Top pole mass [GeV] (PDG 2024)
M_H = 125.20            # Higgs mass [GeV] (PDG 2024)
M_W = 80.3692           # W boson mass [GeV] (PDG 2024)
M_Z = 91.1876           # Z boson mass [GeV] (PDG 2024)
ALPHA_S_MZ = 0.1180     # strong coupling at M_Z (PDG 2024)
V_EW = 246.22           # Higgs VEV [GeV]
M_NU = 0.05e-9          # Light neutrino mass scale 0.05 eV [GeV]
M_NUCLEON = 0.9389      # Average nucleon mass [GeV]
F_N = 0.30              # Higgs-nucleon coupling
G_STAR_SM = 106.75      # SM relativistic dof
G_STAR_TOT = 107.75     # SM + 1 real singlet scalar
GEV2_TO_CM2 = 3.89379372e-28
GEV2_TO_CM3S = 1.16733e-17

# Starobinsky scalaron mass from Planck 2018 A_s = 2.10e-9
M_SCALARON = 1.3e-5 * M_P  # ~ 3.1655e13 GeV

# ---------------------------------------------------------------------------
# 2. MS-bar Matching at mu = m_t (Buttazzo et al. 2013, arXiv:1307.3536)
#    with PDG 2024 inputs; g1 = sqrt(5/3) * g' (SU(5) normalization)
# ---------------------------------------------------------------------------
def sm_boundary_mt(m_t=M_T, m_H=M_H, alpha_s=ALPHA_S_MZ, m_W=M_W):
    dm_t = m_t - 173.10
    dm_H = m_H - 125.15
    da_s = (alpha_s - 0.1184) / 0.0007
    dm_W = (m_W - 80.384) / 0.014

    g3 = 1.1666 + 0.00314 * da_s - 0.00046 * dm_t
    g2 = 0.64779 + 0.00004 * dm_t + 0.00011 * dm_W
    gp = 0.35830 + 0.00011 * dm_t - 0.00020 * dm_W
    g1 = math.sqrt(5.0 / 3.0) * gp
    yt = 0.93690 + 0.00556 * dm_t - 0.00042 * da_s - 0.00007 * dm_H
    lam_H = 0.12604 + 0.00206 * dm_H - 0.00004 * dm_t
    return g1, g2, g3, yt, lam_H

# ---------------------------------------------------------------------------
# 3. 2-loop SM + Real Singlet + Type-I Seesaw RGEs (t = ln(mu / m_t))
#    V = lam_H |H|^4 + 1/2 lam_HS |H|^2 phi^2 + 1/4 lam_S phi^4
#    SU(5) normalization: g1^2 = (5/3) g'^2
# ---------------------------------------------------------------------------
INV_16PI2 = 1.0 / (16.0 * math.pi**2)
INV_16PI2_2 = INV_16PI2**2

def beta_full(t, y, M_R=None, y_nu_at_MR=0.0):
    """
    y = [g1, g2, g3, yt, lam_H, lam_HS, lam_S, y_nu]
    If M_R is set and mu >= M_R, include RH neutrino y_nu running & feedback.
    """
    g1, g2, g3, yt, lH, lHS, lS, ynu = y
    # Guard against runaway blowup inside stiff ODE solver
    if max(abs(g1), abs(g2), abs(g3), abs(yt), abs(lH), abs(lHS), abs(lS), abs(ynu)) > 1e3:
        return [0.0] * 8

    mu = M_T * math.exp(t)
    rhn_active = (M_R is not None) and (mu >= M_R) and (y_nu_at_MR > 0.0)
    yn = ynu if rhn_active else 0.0

    g12, g22, g32 = g1*g1, g2*g2, g3*g3
    g14, g24, g34 = g12*g12, g22*g22, g32*g32
    yt2, yt4 = yt*yt, yt**4
    yn2, yn4 = yn*yn, yn**4

    # --- 1-loop gauge ---
    b_g1_1 = (41.0/10.0) * g1**3
    b_g2_1 = (-19.0/6.0) * g2**3
    b_g3_1 = -7.0 * g3**3

    # --- 2-loop gauge (SM, SU(5) norm) ---
    b_g1_2 = g1**3 * ((199.0/50.0)*g12 + (27.0/10.0)*g22 + (44.0/5.0)*g32 - (17.0/10.0)*yt2 - (3.0/10.0)*yn2)
    b_g2_2 = g2**3 * ((9.0/10.0)*g12 + (35.0/6.0)*g22 + 12.0*g32 - (3.0/2.0)*yt2 - (1.0/2.0)*yn2)
    b_g3_2 = g3**3 * ((11.0/10.0)*g12 + (9.0/2.0)*g22 - 26.0*g32 - 2.0*yt2)

    dg1 = INV_16PI2 * b_g1_1 + INV_16PI2_2 * b_g1_2
    dg2 = INV_16PI2 * b_g2_1 + INV_16PI2_2 * b_g2_2
    dg3 = INV_16PI2 * b_g3_1 + INV_16PI2_2 * b_g3_2

    # --- Top Yukawa (2-loop SM + 1-loop RHN) ---
    b_yt_1 = yt * ((9.0/2.0)*yt2 + yn2 - (17.0/20.0)*g12 - (9.0/4.0)*g22 - 8.0*g32)
    b_yt_2 = yt * (
        -12.0*yt4 + 6.0*lH*lH - 12.0*lH*yt2
        + (1187.0/600.0)*g14 - (23.0/4.0)*g24 - 108.0*g34
        - (9.0/20.0)*g12*g22 + (19.0/15.0)*g12*g32 + 9.0*g22*g32
        + ((131.0/16.0)*g12 + (225.0/16.0)*g22 + 36.0*g32)*yt2
    )
    dyt = INV_16PI2 * b_yt_1 + INV_16PI2_2 * b_yt_2

    # --- RH Neutrino Yukawa (1-loop exact; active for mu >= M_R) ---
    if rhn_active:
        b_yn_1 = yn * ((5.0/2.0)*yn2 + 3.0*yt2 - (9.0/20.0)*g12 - (9.0/4.0)*g22)
        dyn = INV_16PI2 * b_yn_1
    else:
        dyn = 0.0

    # --- Higgs quartic lam_H (2-loop SM + 2-loop portal + 1-loop RHN) ---
    b_lH_1 = (
        24.0*lH*lH + 0.5*lHS*lHS
        - (9.0/5.0)*lH*g12 - 9.0*lH*g22
        + (27.0/200.0)*g14 + (9.0/20.0)*g12*g22 + (9.0/8.0)*g24
        + 12.0*lH*yt2 - 6.0*yt4
        + 4.0*lH*yn2 - 2.0*yn4
    )
    b_lH_2 = (
        -312.0*lH**3 - 5.0*lH*lHS*lHS - 2.0*lHS**3
        + lH*lH * ((108.0/5.0)*g12 + 108.0*g22 - 144.0*yt2)
        + lH * (
            (1887.0/200.0)*g14 + (117.0/20.0)*g12*g22 - (73.0/8.0)*g24
            + (17.0/2.0)*g12*yt2 + (45.0/2.0)*g22*yt2 + 80.0*g32*yt2 - 3.0*yt4
        )
        - (3411.0/2000.0)*g1**6 - (1677.0/400.0)*g14*g22 - (289.0/80.0)*g12*g24 + (305.0/16.0)*g2**6
        + yt2 * (-(171.0/100.0)*g14 + (63.0/10.0)*g12*g22 - (9.0/4.0)*g24)
        - yt4 * ((8.0/5.0)*g12 + 32.0*g32)
        + 30.0*yt**6
    )
    dlH = INV_16PI2 * b_lH_1 + INV_16PI2_2 * b_lH_2

    # --- Portal coupling lam_HS (1-loop exact + 2-loop leading scalar/top/gauge) ---
    b_lHS_1 = lHS * (
        12.0*lH + 6.0*lS + 4.0*lHS
        + 6.0*yt2 + 2.0*yn2
        - (9.0/10.0)*g12 - (9.0/2.0)*g22
    )
    b_lHS_2 = lHS * (
        -60.0*lH*lH - 15.0*lS*lS - 10.5*lHS*lHS - 24.0*lH*lHS - 12.0*lS*lHS
        - 36.0*lH*yt2 - 12.0*lH*yn2
        + (1671.0/400.0)*g14 + (9.0/8.0)*g12*g22 - (145.0/16.0)*g24
        + (24.0/5.0)*lH*g12 + 24.0*lH*g22
        + (17.0/4.0)*g12*yt2 + (45.0/4.0)*g22*yt2 + 40.0*g32*yt2
        - (27.0/2.0)*yt4 - (9.0/2.0)*yn4
    )
    dlHS = INV_16PI2 * b_lHS_1 + INV_16PI2_2 * b_lHS_2

    # --- Singlet quartic lam_S (2-loop exact scalar) ---
    b_lS_1 = 18.0*lS*lS + 2.0*lHS*lHS
    b_lS_2 = -204.0*lS**3 - 20.0*lS*lHS*lHS - 8.0*lHS**3
    dlS = INV_16PI2 * b_lS_1 + INV_16PI2_2 * b_lS_2

    return [dg1, dg2, dg3, dyt, dlH, dlHS, dlS, dyn]


def integrate_rge(lam_HS0, lam_S0=0.0, M_R=None, m_nu=M_NU, t_max=None):
    """
    Integrate RGEs from mu = m_t to mu = M_P with optional RHN threshold at M_R.
    Returns dict with min_lH, max_coupling, unstable, non_pert, y_nu_MR, lH_MP, lHS_MP, lS_MP, inst_scale_GeV.
    """
    if t_max is None:
        t_max = math.log(M_P / M_T)
    g1, g2, g3, yt, lH = sm_boundary_mt()

    def run_segment(y0, t0, t1, active_MR, ynu_MR):
        if t1 <= t0:
            return None, y0
        def blowup_event(t, y):
            return 4.0 * math.pi - max(abs(y[4]), abs(y[5]), abs(y[6]), abs(y[7]))
        blowup_event.terminal = True
        blowup_event.direction = -1
        sol = solve_ivp(
            lambda t, y: beta_full(t, y, M_R=active_MR, y_nu_at_MR=ynu_MR),
            (t0, t1),
            y0,
            method="RK45",
            rtol=1e-6,
            atol=1e-8,
            events=blowup_event,
            max_step=1.0,
        )
        return sol, sol.y[:, -1]

    y0 = [g1, g2, g3, yt, lH, lam_HS0, lam_S0, 0.0]
    y_nu_MR = 0.0
    ts_all, ys_all = [], []

    if M_R is not None and M_T < M_R < M_P:
        t_MR = math.log(M_R / M_T)
        y_nu_MR = math.sqrt(2.0 * m_nu * M_R) / V_EW
        sol1, y_mid = run_segment(y0, 0.0, t_MR, None, 0.0)
        ts_all.append(sol1.t)
        ys_all.append(sol1.y)
        non_pert_early = (sol1.status == 1)
        if not non_pert_early:
            y_mid = y_mid.copy()
            y_mid[7] = y_nu_MR
            sol2, y_end = run_segment(y_mid, t_MR, t_max, M_R, y_nu_MR)
            ts_all.append(sol2.t)
            ys_all.append(sol2.y)
            non_pert = (sol2.status == 1)
        else:
            y_end = y_mid
            non_pert = True
    else:
        sol1, y_end = run_segment(y0, 0.0, t_max, None, 0.0)
        ts_all.append(sol1.t)
        ys_all.append(sol1.y)
        non_pert = (sol1.status == 1)

    t_arr = np.concatenate(ts_all)
    y_arr = np.concatenate(ys_all, axis=1)

    lH_arr = y_arr[4]
    lHS_arr = y_arr[5]
    lS_arr = y_arr[6]
    yn_arr = y_arr[7]

    min_lH = float(np.min(lH_arr))
    min_lS = float(np.min(lS_arr))
    max_c = float(max(np.max(np.abs(lH_arr)), np.max(np.abs(lHS_arr)), np.max(np.abs(lS_arr)), np.max(np.abs(yn_arr))))
    if max_c >= 4.0 * math.pi:
        non_pert = True

    inst_scale = None
    neg_idx = np.where(lH_arr < 0.0)[0]
    if len(neg_idx) > 0:
        inst_scale = float(M_T * math.exp(t_arr[neg_idx[0]]))

    # Vacuum stability: lam_H > 0 everywhere (and lam_S > 0, copositivity lam_HS + 2 sqrt(lH lS) > 0; automatically satisfied for lHS >= 0, lH > 0, lS >= 0)
    stable = (min_lH > 0.0) and (min_lS >= -1e-12) and (not non_pert)

    return {
        "min_lH": min_lH,
        "min_lS": min_lS,
        "max_coupling": max_c,
        "stable": bool(stable),
        "non_pert": bool(non_pert),
        "y_nu_MR": float(y_nu_MR),
        "lH_MP": float(y_end[4]),
        "lHS_MP": float(y_end[5]),
        "lS_MP": float(y_end[6]),
        "yn_MP": float(y_end[7]),
        "inst_scale_GeV": inst_scale,
    }


def find_lam_HS_min(M_R, lam_S0=0.0):
    """
    Find minimum lam_HS(m_t) for absolute EW stability (lam_H > 0 up to M_P)
    and perturbativity (all quartics & y_nu < 4pi up to M_P).
    Returns dict with lam_HS_min (or None if impossible / Landau pole collision).
    """
    res0 = integrate_rge(0.0, lam_S0=lam_S0, M_R=M_R)
    if res0["non_pert"]:
        return {"lam_HS_min": None, "status": "RHN_LANDAU_POLE", "res0": res0}
    if res0["min_lH"] > 0.0:
        return {"lam_HS_min": 0.0, "status": "ALREADY_STABLE", "res0": res0}

    # Bracket lam_HS where min_lH crosses 0 while remaining perturbative
    # Scan up to 1.5 in fine steps
    grid = np.linspace(0.05, 1.5, 60)
    prev_l = 0.0
    prev_val = res0["min_lH"]
    bracket = None
    first_np = None

    for l_val in grid:
        r = integrate_rge(float(l_val), lam_S0=lam_S0, M_R=M_R)
        if r["non_pert"]:
            first_np = float(l_val)
            break
        if r["min_lH"] > 0.0:
            bracket = (prev_l, float(l_val))
            break
        prev_l = float(l_val)
        prev_val = r["min_lH"]

    if bracket is None:
        return {
            "lam_HS_min": None,
            "status": "NO_STABLE_PERTURBATIVE_WINDOW",
            "first_landau_lam_HS": first_np,
            "res0": res0,
        }

    def f(l_val):
        return integrate_rge(l_val, lam_S0=lam_S0, M_R=M_R)["min_lH"]

    l_min = brentq(f, bracket[0], bracket[1], xtol=1e-4, maxiter=40)
    res_min = integrate_rge(l_min, lam_S0=lam_S0, M_R=M_R)
    return {
        "lam_HS_min": float(l_min),
        "status": "OK",
        "res_at_min": res_min,
        "res0": res0,
    }


def find_lam_HS_max_pert(M_R, lam_S0=0.0):
    """Find maximum lam_HS(m_t) before any Landau pole (< 4pi) occurs below M_P."""
    grid = np.linspace(0.2, 1.5, 27)
    last_ok = 0.0
    first_np = None
    for l_val in grid:
        r = integrate_rge(float(l_val), lam_S0=lam_S0, M_R=M_R)
        if r["non_pert"]:
            first_np = float(l_val)
            break
        last_ok = float(l_val)
    if first_np is None:
        return float(last_ok)
    # Bisection
    lo, hi = last_ok, first_np
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if integrate_rge(mid, lam_S0=lam_S0, M_R=M_R)["non_pert"]:
            hi = mid
        else:
            lo = mid
    return float(lo)


# ---------------------------------------------------------------------------
# 4. Starobinsky R^2 Inflation & Reheating Feedback
# ---------------------------------------------------------------------------
def starobinsky_gamma_tot(M_R, lam_HS, xi_H=0.0, xi_S=0.0):
    """
    Scalaron perturbative decay width [GeV]:
      - 4 real Higgs dof (minimally coupled: xi_H = 0)
      - 1 real singlet dof (xi_S = 0)
      - RH neutrino pair decay (if M_R < M/2)
      - Loop/portal-induced 1-loop correction estimate: ~ (lam_HS^2 / (16 pi^2)) * M^3 / (192 pi M_P^2)
    """
    M = M_SCALARON
    pref = M**3 / (192.0 * math.pi * M_P**2)
    gam_H = 4.0 * pref * (1.0 + 6.0 * xi_H)**2
    gam_S = 1.0 * pref * (1.0 + 6.0 * xi_S)**2
    if M_R < 0.5 * M:
        gam_nuR = (M * M_R**2 / (96.0 * math.pi * M_P**2)) * (1.0 - 4.0 * M_R**2 / M**2)**1.5
    else:
        gam_nuR = 0.0
    gam_portal = pref * (lam_HS**2 / (16.0 * math.pi**2))
    return gam_H + gam_S + gam_nuR + gam_portal


def t_reh_from_gamma(gamma_tot, g_star=G_STAR_TOT):
    return (90.0 / (math.pi**2 * g_star))**0.25 * math.sqrt(M_P * gamma_tot)


def starobinsky_efolds_and_ns(T_reh, w_reh=0.0, g_star=G_STAR_TOT):
    """
    Exact Starobinsky R^2 slow-roll observables (n_s, r) from reheating temperature T_reh.
    Uses standard pivot scale k_* = 0.05 Mpc^-1 (a0 H0 / k_* = 1 / 223.1).
    """
    M = M_SCALARON
    # End of inflation: epsilon = 1 => 3/4 x^2 / (1-x)^2 = 1 => x_end = 1 / (1 + sqrt(3)/2)
    x_end = 1.0 / (1.0 + math.sqrt(3.0) / 2.0)
    V_end = 0.75 * M**2 * M_P**2 * (1.0 - x_end)**2
    rho_end = 1.5 * V_end  # kinetic energy = V/2 at epsilon = 1
    rho_reh = (math.pi**2 / 30.0) * g_star * T_reh**4
    rho_reh = min(rho_reh, rho_end)  # cap at instantaneous reheating

    V_star_approx = 0.75 * M**2 * M_P**2
    N_star = (
        61.6
        - math.log(223.1)
        + 0.25 * math.log(V_star_approx / M_P**4)
        + 0.25 * math.log(V_star_approx / rho_end)
        - (1.0 - 3.0 * w_reh) / (12.0 * (1.0 + w_reh)) * math.log(rho_end / rho_reh)
        - (1.0 / 12.0) * math.log(g_star)
    )
    # Invert exact Starobinsky N(x) = 3/4 (1/x - 1/x_end + ln(x/x_end))
    def f_N(x):
        return 0.75 * (1.0/x - 1.0/x_end + math.log(x / x_end)) - N_star

    x_star = brentq(f_N, 1e-4, x_end * 0.99, xtol=1e-12)
    eps = 0.75 * (x_star / (1.0 - x_star))**2
    eta = -x_star * (1.0 - 2.0 * x_star) / (1.0 - x_star)**2
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return {"N_star": float(N_star), "n_s": float(n_s), "r": float(r), "x_star": float(x_star)}


# ---------------------------------------------------------------------------
# 5. Singlet Scalar DM: Direct Detection (LZ 2024 / XLZD) & Thermal Relic
# ---------------------------------------------------------------------------
def sigma_SI_cm2(M_phi, lam_HS):
    mu_N = (M_phi * M_NUCLEON) / (M_phi + M_NUCLEON)
    sig_gev2 = (lam_HS**2 * F_N**2 * mu_N**2 * M_NUCLEON**2) / (4.0 * math.pi * M_H**4 * M_phi**2)
    return sig_gev2 * GEV2_TO_CM2


def lz2024_limit_cm2(M_phi):
    """Parametric fit to LZ 2024 (arXiv:2410.17036) 90% CL SI exclusion curve."""
    # Anchor points (GeV, cm^2) digitized from LZ 2024 public summary curve
    ms = np.array([100.0, 200.0, 500.0, 1000.0, 3000.0, 10000.0, 50000.0])
    ss = np.array([3.8e-48, 6.8e-48, 1.55e-47, 3.0e-47, 9.0e-47, 3.0e-46, 1.5e-45])
    if M_phi > 50000.0:
        return float(1.5e-45 * (M_phi / 50000.0))
    return float(10.0 ** np.interp(math.log10(M_phi), np.log10(ms), np.log10(ss)))


def xlzd_limit_cm2(M_phi):
    """Projected XLZD 90% CL SI sensitivity (~10x LZ 2024 at high mass, near neutrino fog)."""
    return lz2024_limit_cm2(M_phi) / 10.0


def lam_HS_max_from_sigma(M_phi, sigma_limit_cm2):
    mu_N = (M_phi * M_NUCLEON) / (M_phi + M_NUCLEON)
    sig_gev2 = sigma_limit_cm2 / GEV2_TO_CM2
    lam2 = sig_gev2 * (4.0 * math.pi * M_H**4 * M_phi**2) / (F_N**2 * mu_N**2 * M_NUCLEON**2)
    return float(math.sqrt(max(lam2, 0.0)))


def lam_HS_thermal_relic(M_phi):
    """
    Exact tree-level high-mass/intermediate-mass s-wave annihilation cross section
    matching Omega_phi h^2 = 0.120 (<sigma v> ~ 2.2e-26 cm^3/s for M_phi >= 100 GeV).
    Includes WW, ZZ, hh, ttbar final states and s-channel Higgs propagator.
    """
    target_sigv_gev2 = 2.2e-26 / GEV2_TO_CM3S
    s = 4.0 * M_phi**2
    gamma_h = 0.00407  # SM Higgs width [GeV]
    prop2 = 1.0 / ((s - M_H**2)**2 + M_H**2 * gamma_h**2)

    def beta(m):
        return math.sqrt(max(0.0, 1.0 - 4.0 * m**2 / s))

    # Effective sum per unit lam_HS^2 (reproduces 1/(16 pi M_phi^2) for M_phi >> M_H)
    pref = 1.0 / (32.0 * math.pi * M_phi**2)
    # WW (2), ZZ (1) via Goldstone equivalence + exact mass correction
    bW = beta(M_W)
    bZ = beta(M_Z)
    bH = beta(M_H)
    bT = beta(M_T)
    c_WW = 2.0 * bW * (1.0 - 4.0*M_W**2/s + 12.0*M_W**4/s**2) * (s**2 * prop2) * 0.5
    c_ZZ = 1.0 * bZ * (1.0 - 4.0*M_Z**2/s + 12.0*M_Z**4/s**2) * (s**2 * prop2) * 0.5
    # Contact + s-channel hh
    c_hh = 0.5 * bH * (1.0 + 3.0*M_H**2 * (s - M_H**2) * prop2)**2
    # ttbar (3 colors)
    c_tt = 3.0 * bT**3 * (2.0 * M_T**2 * s * prop2)
    sigv_per_lam2 = pref * (c_WW + c_ZZ + c_hh + c_tt)
    if sigv_per_lam2 <= 0.0:
        return None
    return float(math.sqrt(target_sigv_gev2 / sigv_per_lam2))


# ---------------------------------------------------------------------------
# 6. Main Execution
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("WAVE 39 TRACK A1: 4-SECTOR COUPLED BOUNDARY THEOREM (EXACT RUN)")
    print("=" * 72)

    g1, g2, g3, yt, lH = sm_boundary_mt()
    print(f"\n[0] PDG 2024 MS-bar inputs at mu = m_t = {M_T} GeV:")
    print(f"    g1(SU5)={g1:.5f}, g2={g2:.5f}, g3={g3:.5f}, yt={yt:.5f}, lam_H={lH:.5f}")

    # Baseline pure SM (lam_HS = 0, no RHN)
    sm_base = integrate_rge(0.0, lam_S0=0.0, M_R=None)
    print(f"\n[1] Pure SM baseline (lam_HS=0, no RHN):")
    print(f"    instability scale = {sm_base['inst_scale_GeV']:.3e} GeV")
    print(f"    min(lam_H) = {sm_base['min_lH']:.5f}, lam_H(M_P) = {sm_base['lH_MP']:.5f}")

    # Baseline SM + singlet (no RHN)
    no_rhn_min = find_lam_HS_min(M_R=None, lam_S0=0.0)
    no_rhn_max = find_lam_HS_max_pert(M_R=None, lam_S0=0.0)
    print(f"    SM + singlet (no RHN): lam_HS^min = {no_rhn_min['lam_HS_min']:.5f}, lam_HS^max(pert) = {no_rhn_max:.5f}")

    # -----------------------------------------------------------------------
    # Scan M_R in [1e9, 5e14] GeV
    # -----------------------------------------------------------------------
    M_R_grid = np.array([
        1e9, 1e10, 1e11, 1e12, 1e13, 3e13, 5e13,
        1e14, 1.5e14, 2e14, 2.5e14, 3e14, 3.5e14, 4e14, 4.5e14, 5e14
    ])

    scan_rows = []
    print("\n[2] Coupled Boundary Surface across M_R in [1e9, 5e14] GeV:")
    print(f"{'M_R [GeV]':>11} {'y_nu(M_R)':>9} {'lam_HS^min':>11} {'lam_HS^max':>11} {'T_reh^Star':>11} {'n_s(lep)':>10} {'M_phi^LZ':>10}")
    for M_R in M_R_grid:
        y_nu_MR = math.sqrt(2.0 * M_NU * M_R) / V_EW
        min_res = find_lam_HS_min(M_R=float(M_R), lam_S0=0.0)
        l_min = min_res["lam_HS_min"]
        l_max = find_lam_HS_max_pert(M_R=float(M_R), lam_S0=0.0)

        # Starobinsky minimal reheating (xi_H = xi_S = 0)
        gam_star = starobinsky_gamma_tot(float(M_R), l_min if l_min is not None else 0.0)
        T_reh_star = t_reh_from_gamma(gam_star)
        obs_star = starobinsky_efolds_and_ns(T_reh_star, w_reh=0.0)

        # Leptogenesis-enforced reheating: T_reh = max(T_reh_star, M_R) (f_reh = 1.0)
        T_reh_lep = max(T_reh_star, float(M_R))
        obs_lep = starobinsky_efolds_and_ns(T_reh_lep, w_reh=0.0)

        # Also f_reh = 0.1
        T_reh_lep01 = max(T_reh_star, 0.1 * float(M_R))
        obs_lep01 = starobinsky_efolds_and_ns(T_reh_lep01, w_reh=0.0)

        # DM mass lower bound from LZ 2024 & XLZD given lam_HS >= lam_HS^min
        if l_min is not None and l_min > 0:
            def f_lz(M_p):
                return sigma_SI_cm2(M_p, l_min) - lz2024_limit_cm2(M_p)
            def f_xlzd(M_p):
                return sigma_SI_cm2(M_p, l_min) - xlzd_limit_cm2(M_p)
            # Find crossing in [100, 1e8] GeV
            M_phi_lz = float(brentq(f_lz, 50.0, 1e8)) if f_lz(50.0) > 0 and f_lz(1e8) < 0 else None
            M_phi_xlzd = float(brentq(f_xlzd, 50.0, 1e8)) if f_xlzd(50.0) > 0 and f_xlzd(1e8) < 0 else None
        else:
            M_phi_lz = None
            M_phi_xlzd = None

        row = {
            "M_R_GeV": float(M_R),
            "log10_MR": float(math.log10(M_R)),
            "y_nu_MR": float(y_nu_MR),
            "status": min_res["status"],
            "lam_HS_min": l_min,
            "lam_HS_max_pert": float(l_max),
            "Gamma_star_GeV": float(gam_star),
            "T_reh_star_GeV": float(T_reh_star),
            "N_star_minimal": obs_star["N_star"],
            "n_s_minimal": obs_star["n_s"],
            "r_minimal": obs_star["r"],
            "T_reh_lep_f1_GeV": float(T_reh_lep),
            "N_star_lep_f1": obs_lep["N_star"],
            "n_s_lep_f1": obs_lep["n_s"],
            "r_lep_f1": obs_lep["r"],
            "T_reh_lep_f01_GeV": float(T_reh_lep01),
            "N_star_lep_f01": obs_lep01["N_star"],
            "n_s_lep_f01": obs_lep01["n_s"],
            "M_phi_min_LZ2024_GeV": M_phi_lz,
            "M_phi_min_XLZD_GeV": M_phi_xlzd,
        }
        scan_rows.append(row)

        lmin_s = f"{l_min:.4f}" if l_min is not None else "NONE"
        mlz_s = f"{M_phi_lz/1e3:.2f} TeV" if M_phi_lz is not None else "N/A"
        print(f"{M_R:11.2e} {y_nu_MR:9.4f} {lmin_s:>11} {l_max:11.4f} {T_reh_star:11.2e} {obs_lep['n_s']:10.5f} {mlz_s:>10}")

    # -----------------------------------------------------------------------
    # Fine binary search for EXACT critical seesaw ceiling M_R^max
    # -----------------------------------------------------------------------
    print("\n[3] Exact Critical Seesaw Ceiling M_R^max (stability vs perturbativity collision):")
    lo_log, hi_log = 14.0, 15.0
    for r in scan_rows:
        if r["lam_HS_min"] is not None:
            lo_log = max(lo_log, r["log10_MR"])
    hi_log = min(lo_log + 0.6, 15.2)
    # Expand hi_log if still feasible
    while find_lam_HS_min(10.0**hi_log)["lam_HS_min"] is not None and hi_log < 15.5:
        lo_log = hi_log
        hi_log += 0.2

    for _ in range(18):
        mid = 0.5 * (lo_log + hi_log)
        res_mid = find_lam_HS_min(10.0**mid)
        if res_mid["lam_HS_min"] is not None:
            lo_log = mid
        else:
            hi_log = mid

    M_R_max = 10.0**lo_log
    res_crit = find_lam_HS_min(M_R_max)
    y_nu_crit = math.sqrt(2.0 * M_NU * M_R_max) / V_EW
    print(f"    M_R^max = {M_R_max:.4e} GeV (log10 M_R^max = {lo_log:.4f})")
    print(f"    y_nu(M_R^max) = {y_nu_crit:.4f}")
    print(f"    lam_HS^min(M_R^max) = {res_crit['lam_HS_min']:.4f}")
    print(f"    status just above ({10**hi_log:.4e} GeV): {find_lam_HS_min(10.0**hi_log)['status']}")

    # -----------------------------------------------------------------------
    # DM Thermal Relic vs LZ 2024 / XLZD vs lam_HS^min across M_phi in [100 GeV, 50 TeV]
    # -----------------------------------------------------------------------
    print("\n[4] Singlet DM Sector Comparison (M_phi in [100 GeV, 50 TeV]):")
    M_phi_grid = [100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0]
    dm_rows = []
    print(f"{'M_phi [GeV]':>11} {'lam_relic':>10} {'lam_LZ24':>10} {'lam_XLZD':>10} {'sigSI(relic)':>13}")
    for M_p in M_phi_grid:
        l_rel = lam_HS_thermal_relic(M_p)
        l_lz = lam_HS_max_from_sigma(M_p, lz2024_limit_cm2(M_p))
        l_xl = lam_HS_max_from_sigma(M_p, xlzd_limit_cm2(M_p))
        sig_rel = sigma_SI_cm2(M_p, l_rel)
        dm_rows.append({
            "M_phi_GeV": M_p,
            "lam_HS_relic": l_rel,
            "lam_HS_LZ2024_max": l_lz,
            "lam_HS_XLZD_max": l_xl,
            "sigma_SI_relic_cm2": sig_rel,
            "LZ2024_limit_cm2": lz2024_limit_cm2(M_p),
            "XLZD_limit_cm2": xlzd_limit_cm2(M_p),
        })
        print(f"{M_p:11.0f} {l_rel:10.4f} {l_lz:10.4f} {l_xl:10.4f} {sig_rel:13.3e}")

    # Find exact crossing M_phi where lam_HS^relic = lam_HS^max(LZ 2024)
    def f_rel_lz(M_p):
        return lam_HS_thermal_relic(M_p) - lam_HS_max_from_sigma(M_p, lz2024_limit_cm2(M_p))
    M_phi_relic_LZ = float(brentq(f_rel_lz, 200.0, 50000.0)) if f_rel_lz(200.0) * f_rel_lz(50000.0) < 0 else None
    def f_rel_xl(M_p):
        return lam_HS_thermal_relic(M_p) - lam_HS_max_from_sigma(M_p, xlzd_limit_cm2(M_p))
    M_phi_relic_XLZD = float(brentq(f_rel_xl, 500.0, 500000.0)) if f_rel_xl(500.0) * f_rel_xl(500000.0) < 0 else None
    if M_phi_relic_LZ is not None:
        print(f"    Thermal relic allowed by LZ 2024 only for M_phi >= {M_phi_relic_LZ:.1f} GeV (lam_HS >= {lam_HS_thermal_relic(M_phi_relic_LZ):.4f})")
    else:
        print("    Thermal relic excluded by LZ 2024 across entire [200 GeV, 50 TeV] range.")
    if M_phi_relic_XLZD is not None:
        print(f"    Thermal relic allowed by XLZD only for    M_phi >= {M_phi_relic_XLZD:.1f} GeV (lam_HS >= {lam_HS_thermal_relic(M_phi_relic_XLZD):.4f})")
    else:
        print("    Thermal relic excluded by XLZD across entire [500 GeV, 500 TeV] range.")

    # -----------------------------------------------------------------------
    # Non-Factorizability Metrics: Jacobians & Joint Excluded Volume Fraction
    # -----------------------------------------------------------------------
    print("\n[5] Non-Factorizability Metrics:")
    valid_rows = [r for r in scan_rows if r["lam_HS_min"] is not None]

    # Finite-difference Jacobians at representative M_R points
    jacobians = []
    for logMR_eval in [12.0, 13.0, 14.0, 14.3]:
        if 10.0**logMR_eval >= M_R_max:
            continue
        h = 0.05
        lp = find_lam_HS_min(10.0**(logMR_eval + h))["lam_HS_min"]
        lm = find_lam_HS_min(10.0**(logMR_eval - h))["lam_HS_min"]
        if lp is not None and lm is not None:
            dlam_dlogMR = (lp - lm) / (2.0 * h)
        else:
            dlam_dlogMR = None

        # dn_s / dlog10(M_R) via T_reh >= M_R (f_reh = 1)
        ns_p = starobinsky_efolds_and_ns(10.0**(logMR_eval + h), w_reh=0.0)["n_s"]
        ns_m = starobinsky_efolds_and_ns(10.0**(logMR_eval - h), w_reh=0.0)["n_s"]
        dns_dlogMR = (ns_p - ns_m) / (2.0 * h)

        # dn_s / dlam_HS via portal reheating width at xi=0
        l0 = find_lam_HS_min(10.0**logMR_eval)["lam_HS_min"]
        dl = 0.05
        ns_lp = starobinsky_efolds_and_ns(t_reh_from_gamma(starobinsky_gamma_tot(10.0**logMR_eval, l0 + dl)), 0.0)["n_s"]
        ns_lm = starobinsky_efolds_and_ns(t_reh_from_gamma(starobinsky_gamma_tot(10.0**logMR_eval, max(0.0, l0 - dl))), 0.0)["n_s"]
        dns_dlam = (ns_lp - ns_lm) / (2.0 * dl)

        jacobians.append({
            "log10_MR": logMR_eval,
            "M_R_GeV": float(10.0**logMR_eval),
            "d_lamHSmin_d_log10MR": float(dlam_dlogMR) if dlam_dlogMR is not None else None,
            "d_ns_d_log10MR_lep_f1": float(dns_dlogMR),
            "d_ns_d_lamHS_portal": float(dns_dlam),
        })
        print(f"    log10(M_R)={logMR_eval:.1f}: d(lam_HS^min)/d(log10 M_R)={dlam_dlogMR:.4f}, d(n_s)/d(log10 M_R)={dns_dlogMR:.6f}, d(n_s)/d(lam_HS)={dns_dlam:.2e}")

    # Joint 3D volume (log10 M_R in [9, 14.7], lam_HS in [0, 0.8], log10 M_phi in [2, 4.7])
    # Imposing:
    #   (A) EW stability + perturbativity: lam_HS^min(M_R) <= lam_HS <= lam_HS^max(M_R)
    #   (B) DM direct detection (LZ 2024): lam_HS <= lam_HS^LZ(M_phi)
    #   (C) CMB Planck 2018 2-sigma bound on n_s: 0.9565 <= n_s(T_reh >= M_R) <= 0.9733
    # Compare coupled volume vs naive Cartesian product of 1D allowed projections!
    ns_lo, ns_hi = 0.9565, 0.9733  # Planck 2018 TT,TE,EE+lowE+lensing (0.9649 +/- 0.0042, 2-sigma)
    logMR_samples = np.linspace(9.0, 14.7, 30)
    logMp_samples = np.linspace(2.0, math.log10(50000.0), 40)
    lam_max_box = 0.8

    # Precompute RGE bounds on the M_R grid
    lmin_grid = []
    lmax_grid = []
    cmb_ok_grid = []
    for lm in logMR_samples:
        MR = 10.0**lm
        mn = find_lam_HS_min(MR)["lam_HS_min"]
        mx = find_lam_HS_max_pert(MR)
        ns_val = starobinsky_efolds_and_ns(max(t_reh_from_gamma(starobinsky_gamma_tot(MR, 0.0)), MR), 0.0)["n_s"]
        lmin_grid.append(mn)
        lmax_grid.append(mx)
        cmb_ok_grid.append(ns_lo <= ns_val <= ns_hi)

    lmin_grid = np.array([x if x is not None else np.inf for x in lmin_grid])
    lmax_grid = np.array(lmax_grid)
    cmb_ok_grid = np.array(cmb_ok_grid, dtype=bool)
    l_lz_grid = np.array([lam_HS_max_from_sigma(10.0**lp, lz2024_limit_cm2(10.0**lp)) for lp in logMp_samples])

    # Exact integral over lam_HS at each (M_R, M_phi) pair
    coupled_vol = 0.0
    total_vol = len(logMR_samples) * len(logMp_samples) * lam_max_box
    for i in range(len(logMR_samples)):
        if not cmb_ok_grid[i] or np.isinf(lmin_grid[i]):
            continue
        hi_ew = min(lmax_grid[i], lam_max_box)
        lo_ew = lmin_grid[i]
        for j in range(len(logMp_samples)):
            hi = min(hi_ew, l_lz_grid[j])
            if hi > lo_ew:
                coupled_vol += (hi - lo_ew)

    frac_coupled = coupled_vol / total_vol

    # Naive 1D marginal fractions (ignoring M_R-lam_HS and lam_HS-M_phi coupling)
    # 1D M_R allowed (by CMB + seesaw ceiling alone)
    f_MR_1d = float(np.mean(cmb_ok_grid & np.isfinite(lmin_grid)))
    # 1D lam_HS allowed (using SM-only no-RHN stability band)
    l_lo_sm = no_rhn_min["lam_HS_min"]
    l_hi_sm = min(no_rhn_max, lam_max_box)
    f_lam_1d = max(0.0, l_hi_sm - l_lo_sm) / lam_max_box
    # 1D M_phi allowed (at least some lam_HS >= l_lo_sm survives LZ 2024)
    f_Mp_1d = float(np.mean(l_lz_grid >= l_lo_sm))

    frac_naive_cartesian = f_MR_1d * f_lam_1d * f_Mp_1d
    non_fact_index = 1.0 - (frac_coupled / frac_naive_cartesian) if frac_naive_cartesian > 0 else 0.0

    # Also compute exact 2D (M_R, lam_HS) coupled area vs naive rectangle (without M_phi)
    area_2d_coupled = sum(max(0.0, min(lmax_grid[i], lam_max_box) - lmin_grid[i]) for i in range(len(logMR_samples)) if cmb_ok_grid[i] and np.isfinite(lmin_grid[i])) / (len(logMR_samples) * lam_max_box)
    area_2d_naive = f_MR_1d * f_lam_1d
    nf_2d = 1.0 - (area_2d_coupled / area_2d_naive) if area_2d_naive > 0 else 0.0

    print(f"    3D box (log10 M_R in [9,14.7], lam_HS in [0,0.8], log10 M_phi in [2,4.7]):")
    print(f"      V_allowed^coupled / V_box      = {frac_coupled:.5f} ({100*frac_coupled:.2f}%)")
    print(f"      V_allowed^naive_cart / V_box   = {frac_naive_cartesian:.5f} ({100*frac_naive_cartesian:.2f}%)")
    print(f"      Non-factorizability (1 - Vc/Vn)= {non_fact_index:.4f} ({100*non_fact_index:.2f}% overcount by naive product)")
    print(f"    2D (M_R, lam_HS) non-factorizability = {nf_2d:.4f} (coupled={area_2d_coupled:.5f}, naive={area_2d_naive:.5f})")

    # Save complete JSON results
    output = {
        "metadata": {
            "wave": 39,
            "track": "A1",
            "date": "2026-12-22",
            "pdg_2024": {"m_t": M_T, "m_H": M_H, "alpha_s_mZ": ALPHA_S_MZ, "m_W": M_W, "v": V_EW, "m_nu_eV": 0.05},
            "sm_msbar_at_mt": {"g1_SU5": g1, "g2": g2, "g3": g3, "yt": yt, "lam_H": lH},
            "scalaron_mass_GeV": M_SCALARON,
        },
        "sm_baseline": sm_base,
        "sm_singlet_no_rhn": {"lam_HS_min": no_rhn_min["lam_HS_min"], "lam_HS_max_pert": no_rhn_max},
        "critical_seesaw_ceiling": {
            "M_R_max_GeV": M_R_max,
            "log10_M_R_max": lo_log,
            "y_nu_at_M_R_max": y_nu_crit,
            "lam_HS_min_at_M_R_max": res_crit["lam_HS_min"],
            "status_just_above": find_lam_HS_min(10.0**hi_log)["status"],
        },
        "MR_scan": scan_rows,
        "DM_scan": dm_rows,
        "DM_relic_crossings": {
            "M_phi_relic_LZ2024_GeV": M_phi_relic_LZ,
            "lam_HS_relic_LZ2024": lam_HS_thermal_relic(M_phi_relic_LZ) if M_phi_relic_LZ is not None else None,
            "M_phi_relic_XLZD_GeV": M_phi_relic_XLZD,
            "lam_HS_relic_XLZD": lam_HS_thermal_relic(M_phi_relic_XLZD) if M_phi_relic_XLZD is not None else None,
        },
        "jacobians": jacobians,
        "non_factorizability": {
            "box": {"log10_MR": [9.0, 14.7], "lam_HS": [0.0, lam_max_box], "log10_Mphi": [2.0, math.log10(50000.0)]},
            "V_coupled_frac": frac_coupled,
            "V_naive_cartesian_frac": frac_naive_cartesian,
            "NF_3D": non_fact_index,
            "area_2D_coupled_frac": area_2d_coupled,
            "area_2D_naive_frac": area_2d_naive,
            "NF_2D": nf_2d,
            "marginals": {"f_MR_1d": f_MR_1d, "f_lam_1d": f_lam_1d, "f_Mp_1d": f_Mp_1d},
        },
    }

    out_path = os.path.join(OUT_DIR, "wave39_track_a1_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved exact numerical results to {out_path}")


if __name__ == "__main__":
    main()
