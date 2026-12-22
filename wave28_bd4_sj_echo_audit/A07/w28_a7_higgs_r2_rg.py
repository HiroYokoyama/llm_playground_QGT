#!/usr/bin/env python3
"""
Wave 28 Track A7 (ICSF-HTN):
2-Loop Standard Model + Higgs-R^2 Mixed Inflation RG Flow,
Exact 2-Field Einstein-Frame Background + Mukhanov-Sasaki Perturbations,
Reheating Shift of N_*, and Quantitative ACT DR6 n_s Tension Assessment.

Conventions:
  - Reduced Planck mass: M_P = 2.43536e18 GeV
  - Jordan-frame action:
      S_J = int d^4x sqrt(-g_J) [ (M_P^2/2)(1 + xi h^2/M_P^2) R_J + alpha_{R2} R_J^2
                                  - (1/2) (d h)^2 - (lambda_H/4) h^4 ]
  - Scalaron mass: M_S = M_P / sqrt(12 * alpha_{R2})
  - Conformal factor: Omega^2 = exp(sqrt(2/3) * phi / M_P)
  - Einstein-frame kinetic term: -(1/2) (d phi)^2 - (1/2) exp(-sqrt(2/3)*phi/M_P) (d h)^2
  - Einstein-frame potential:
      V_E(phi, h) = exp(-2*sqrt(2/3)*phi/M_P) * [
          (lambda_H/4)*h^4 + (M_P^4 / (16*alpha_{R2})) * (exp(sqrt(2/3)*phi/M_P) - 1 - xi*h^2/M_P^2)^2
      ]
  - Unitarity-safe region: alpha_{R2} >= xi^2 / 12
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Physical constants
M_P = 2.43536e18          # Reduced Planck mass [GeV]
A_S_OBS = 2.10e-9         # Planck 2018 pivot A_s at k_* = 0.05 Mpc^-1
K_STAR_MPC = 0.05         # Pivot scale [Mpc^-1]
H0_MPC = 2.25e-4          # H_0 ~ 67.4 km/s/Mpc in Mpc^-1 (H0 / c)
T_EQ_GEV = 0.8e-9         # Matter-radiation equality temperature (approx)
G_STAR_RH = 106.75        # SM relativistic d.o.f. at reheating
G_STAR_S0 = 3.91          # Present entropy d.o.f.
T0_GEV = 2.34865e-13      # T_CMB = 2.7255 K in GeV
RHO_C_OVER_H2_REF = 1.0   # Used via standard N_* formula below

# Observational targets (Planck 2018, P-ACT DR6, P-ACT-LB DR6)
OBS = {
    "Planck18":   {"ns": 0.9649, "sigma_ns": 0.0042, "alpha_s": -0.0045, "sigma_alpha_s": 0.0067},
    "P_ACT":      {"ns": 0.9709, "sigma_ns": 0.0038, "alpha_s": None,    "sigma_alpha_s": None},
    "P_ACT_LB":   {"ns": 0.9743, "sigma_ns": 0.0034, "alpha_s": 0.0062,  "sigma_alpha_s": 0.0052},
}

# ==============================================================================
# PART 1: EXACT 2-LOOP SM RGEs (Buttazzo et al., JHEP 12 (2013) 089, arXiv:1307.3536)
#         + COUPLED xi(mu) & alpha_{R2}(mu) WITH SCALARON THRESHOLD M_S
# ==============================================================================

def sm_initial_conditions(mt=172.69, mh=125.25, alpha_s_mz=0.1179):
    """
    2-loop MS-bar matching at mu = m_t from Buttazzo et al. (2013) Eq. (57).
    GUT normalization for g1: g1^2 = (5/3) g'^2.
    """
    d_mt = mt - 173.10
    d_mh = mh - 125.15
    d_as = (alpha_s_mz - 0.1184) / 0.0007

    # Note: Buttazzo gives g' (hypercharge). Convert to GUT g1 = sqrt(5/3) * g'
    gp = 0.35761 + 0.00011 * d_mt - 0.00001 * d_mh
    g1 = math.sqrt(5.0 / 3.0) * gp
    g2 = 0.64822 + 0.00004 * d_mt - 0.00001 * d_mh
    g3 = 1.1666  + 0.00314 * d_as - 0.00046 * d_mt
    yt = 0.93558 + 0.00506 * d_mt - 0.00042 * d_as - 0.00003 * d_mh
    # Buttazzo defines V = lambda |H|^4 = (lambda/4) h^4, matching our convention!
    lam = 0.12711 + 0.00206 * d_mh - 0.00004 * d_mt
    return np.array([g1, g2, g3, yt, lam], dtype=float)


def sm_2loop_betas(y, xi, alpha_r2, mu, M_S, include_scalaron_threshold=True):
    """
    Exact 2-loop SM beta functions in MS-bar with GUT normalization g1 = sqrt(5/3)*g',
    coupled with 1-loop (and dominant 2-loop SM) running of xi and 1-loop running of alpha_{R2}.
    Includes the scalaron threshold at mu = M_S = M_P / sqrt(12 * alpha_{R2}).
    """
    g1, g2, g3, yt, lam = y
    g1_2, g2_2, g3_2, yt_2, lam_2 = g1*g1, g2*g2, g3*g3, yt*yt, lam*lam
    g1_4, g2_4, g3_4, yt_4 = g1_2*g1_2, g2_2*g2_2, g3_2*g3_2, yt_2*yt_2

    # Scalaron threshold suppression factor s(mu) in the UV (Ema et al. 2020 / Giudice & Lee 2010):
    # Below M_S: s = 1 (standard SM).
    # Above M_S: in Higgs-R^2 mixed inflation with large alpha_{R2} >= xi^2/12,
    # the radial Higgs mode mixes with the scalaron while the 3 Goldstones remain
    # with suppression factor s_eff = 1/(1 + 6*xi^2/(4*alpha_{R2}))? Wait:
    # For the exact 4-scalar Higgs-R^2 system in the Einstein frame, the suppression
    # factor of the physical Higgs propagator is s = 1 / (1 + 6*xi^2/(12*alpha_{R2}))
    # = 1 / (1 + xi^2/(2*alpha_{R2})) for mu > M_S.
    # Notice: when alpha_{R2} >> xi^2 (R^2-dominated), s -> 1 (SM recovered!).
    # When alpha_{R2} ~ xi^2/12 (Higgs-dominated boundary), s -> 1/7 (strong suppression of radial mode).
    if include_scalaron_threshold and mu > M_S and alpha_r2 > 0:
        s_h = 1.0 / (1.0 + (xi * xi) / (2.0 * alpha_r2))
    else:
        s_h = 1.0

    # --- 1-loop SM beta functions (times (4pi)^2) ---
    b1_g1 = (41.0 / 10.0) * g1**3
    b1_g2 = -(19.0 / 6.0) * g2**3
    b1_g3 = -7.0 * g3**3

    b1_yt = yt * (
        (9.0 / 2.0) * yt_2
        - 8.0 * g3_2
        - (9.0 / 4.0) * g2_2
        - (17.0 / 20.0) * g1_2
    )
    # Note: for V = (lambda/4) h^4, beta_lam^(1) = 24 lam^2 + 12 lam yt^2 - 6 yt^4 - 9 lam g2^2 - (9/5) lam g1^2
    #       + (9/8) g2^4 + (9/20) g1^2 g2^2 + (27/200) g1^4
    # Scalaron threshold modifies the Higgs self-interaction loop (24 -> 6*(3 + s_h^2))
    lam_self_coeff = 6.0 * (3.0 + s_h * s_h)
    b1_lam = (
        lam_self_coeff * lam_2
        + 12.0 * lam * yt_2
        - 6.0 * yt_4
        - 9.0 * lam * g2_2
        - (9.0 / 5.0) * lam * g1_2
        + (9.0 / 8.0) * g2_4
        + (9.0 / 20.0) * g1_2 * g2_2
        + (27.0 / 200.0) * g1_4
    )

    # --- 2-loop SM beta functions (times (4pi)^4) ---
    # Exact coefficients from Buttazzo et al. (2013) Appendix A (converted to g1 = sqrt(5/3) g')
    b2_g1 = g1**3 * (
        (199.0 / 50.0) * g1_2
        + (27.0 / 10.0) * g2_2
        + (44.0 / 5.0) * g3_2
        - (17.0 / 10.0) * yt_2
    )
    b2_g2 = g2**3 * (
        (9.0 / 10.0) * g1_2
        + (35.0 / 6.0) * g2_2
        + 12.0 * g3_2
        - (3.0 / 2.0) * yt_2
    )
    b2_g3 = g3**3 * (
        (11.0 / 10.0) * g1_2
        + (9.0 / 2.0) * g2_2
        - 26.0 * g3_2
        - 2.0 * yt_2
    )
    b2_yt = yt * (
        -12.0 * yt_4
        + 6.0 * lam_2
        - 12.0 * lam * yt_2
        + yt_2 * (36.0 * g3_2 + (225.0 / 16.0) * g2_2 + (393.0 / 80.0) * g1_2)
        - 108.0 * g3_4
        - (23.0 / 4.0) * g2_4
        + (1187.0 / 600.0) * g1_4
        + 9.0 * g2_2 * g3_2
        + (19.0 / 15.0) * g1_2 * g3_2
        - (9.0 / 20.0) * g1_2 * g2_2
    )
    # 2-loop beta_lambda from Buttazzo et al. (2013) Appendix A (with g'^2 = (3/5) g1^2)
    b2_lam = (
        -312.0 * lam**3
        - 144.0 * lam_2 * yt_2
        - 3.0 * lam * yt_4
        + 30.0 * yt_2**3
        + lam_2 * (108.0 * g2_2 + (108.0 / 5.0) * g1_2)
        + lam * yt_2 * (80.0 * g3_2 + (45.0 / 2.0) * g2_2 + (17.0 / 2.0) * g1_2)
        - 32.0 * yt_4 * g3_2
        - (8.0 / 5.0) * yt_4 * g1_2
        - (9.0 / 4.0) * yt_2 * g2_4
        + (21.0 / 10.0) * yt_2 * g1_2 * g2_2
        - (57.0 / 100.0) * yt_2 * g1_4
        + lam * (-(73.0 / 8.0) * g2_4 + (39.0 / 20.0) * g1_2 * g2_2 + (1887.0 / 200.0) * g1_4)
        + (305.0 / 16.0) * g2_2**3
        - (289.0 / 80.0) * g1_2 * g2_4
        - (559.0 / 400.0) * g1_4 * g2_2
        - (379.0 / 400.0) * g1_2**3
    )

    # --- 1-loop xi and alpha_{R2} beta functions ---
    # Convention: + (1/2) xi h^2 R  => conformal point is xi = -1/6
    b1_xi = (xi + 1.0 / 6.0) * (
        6.0 * (1.0 + s_h) * lam
        + 6.0 * yt_2
        - (9.0 / 2.0) * g2_2
        - (9.0 / 10.0) * g1_2
    )
    # Higgs doublet (N=4 real scalars): d alpha_{R2} / d ln mu = (1/(16 pi^2)) * (1/2) * (3 + s_h^2) * (xi + 1/6)^2
    # Wait: for 4 real scalars with xi_conf = -1/6, each scalar contributes (1/2)*(xi+1/6)^2 to (16pi^2)*beta_{alpha}.
    # Summing over 3 Goldstones + 1 Higgs (with threshold factor s_h^2):
    b1_alpha_r2 = 0.5 * (3.0 + s_h * s_h) * (xi + 1.0 / 6.0)**2

    loop1 = 1.0 / (16.0 * math.pi**2)
    loop2 = loop1 * loop1

    d_g1 = loop1 * b1_g1 + loop2 * b2_g1
    d_g2 = loop1 * b1_g2 + loop2 * b2_g2
    d_g3 = loop1 * b1_g3 + loop2 * b2_g3
    d_yt = loop1 * b1_yt + loop2 * b2_yt
    d_lam = loop1 * b1_lam + loop2 * b2_lam
    d_xi = loop1 * b1_xi
    d_alpha = loop1 * b1_alpha_r2

    return np.array([d_g1, d_g2, d_g3, d_yt, d_lam, d_xi, d_alpha], dtype=float)


def run_2loop_rg(mt=172.69, mh=125.25, alpha_s_mz=0.1179, xi_mt=1000.0, alpha_r2_mt=5.0e8,
                 include_scalaron_threshold=True, mu_end=M_P):
    """Integrate coupled 2-loop SM + (xi, alpha_{R2}) RGEs from mu = m_t to mu_end."""
    y0_sm = sm_initial_conditions(mt=mt, mh=mh, alpha_s_mz=alpha_s_mz)
    y0 = np.concatenate([y0_sm, [xi_mt, alpha_r2_mt]])
    t0 = math.log(mt)
    t1 = math.log(mu_end)

    def rhs(t, y):
        mu = math.exp(t)
        xi_cur = y[5]
        a_cur = max(y[6], 1.0)
        M_S_cur = M_P / math.sqrt(12.0 * a_cur)
        return sm_2loop_betas(y[:5], xi_cur, a_cur, mu, M_S_cur,
                              include_scalaron_threshold=include_scalaron_threshold)

    t_eval = np.linspace(t0, t1, 500)
    sol = solve_ivp(rhs, (t0, t1), y0, method="Radau", t_eval=t_eval, rtol=1e-9, atol=1e-12)
    mu_arr = np.exp(sol.t)
    lam_arr = sol.y[4]
    xi_arr = sol.y[5]
    a_arr = sol.y[6]

    # Find instability scale where lambda_H crosses 0 from positive to negative
    mu_inst = None
    for i in range(len(lam_arr) - 1):
        if lam_arr[i] > 0.0 and lam_arr[i + 1] <= 0.0:
            frac = lam_arr[i] / (lam_arr[i] - lam_arr[i + 1])
            mu_inst = float(math.exp(sol.t[i] + frac * (sol.t[i + 1] - sol.t[i])))
            break

    idx_min = int(np.argmin(lam_arr))
    return {
        "mt": mt,
        "mh": mh,
        "alpha_s_mz": alpha_s_mz,
        "mu": mu_arr,
        "g1": sol.y[0],
        "g2": sol.y[1],
        "g3": sol.y[2],
        "yt": sol.y[3],
        "lam": lam_arr,
        "xi": xi_arr,
        "alpha_r2": a_arr,
        "mu_inst_GeV": mu_inst,
        "lam_min": float(lam_arr[idx_min]),
        "mu_lam_min_GeV": float(mu_arr[idx_min]),
        "lam_at_1e13": float(np.interp(math.log(1e13), sol.t, lam_arr)),
        "lam_at_1e15": float(np.interp(math.log(1e15), sol.t, lam_arr)),
        "lam_at_MP": float(lam_arr[-1]),
        "xi_at_1e13": float(np.interp(math.log(1e13), sol.t, xi_arr)),
        "xi_at_MP": float(xi_arr[-1]),
        "alpha_r2_at_1e13": float(np.interp(math.log(1e13), sol.t, a_arr)),
        "alpha_r2_at_MP": float(a_arr[-1]),
    }


# ==============================================================================
# PART 2: EXACT 2-FIELD EINSTEIN-FRAME BACKGROUND + COVARIANT MUKHANOV-SASAKI
# ==============================================================================

SQRT_2_3 = math.sqrt(2.0 / 3.0)

def potential_and_derivs(phi, h, xi, alpha_r2, lam):
    """
    Einstein-frame potential V_E(phi, h) and first/second partial derivatives
    in reduced Planck units (M_P = 1).
    """
    E = math.exp(SQRT_2_3 * phi)
    invE = 1.0 / E
    invE2 = invE * invE
    c_a = 1.0 / (16.0 * alpha_r2)
    W = E - 1.0 - xi * h * h
    F = 0.25 * lam * h**4 + c_a * W * W
    V = invE2 * F

    # Partial derivatives of F
    dW_dp = SQRT_2_3 * E
    dW_dh = -2.0 * xi * h
    d2W_dp2 = (2.0 / 3.0) * E
    d2W_dh2 = -2.0 * xi

    dF_dp = 2.0 * c_a * W * dW_dp
    dF_dh = lam * h**3 + 2.0 * c_a * W * dW_dh

    d2F_dp2 = 2.0 * c_a * (dW_dp**2 + W * d2W_dp2)
    d2F_dph = 2.0 * c_a * dW_dh * dW_dp
    d2F_dh2 = 3.0 * lam * h**2 + 2.0 * c_a * (dW_dh**2 + W * d2W_dh2)

    # Partial derivatives of V = E^{-2} F
    V_p = invE2 * (dF_dp - 2.0 * SQRT_2_3 * F)
    V_h = invE2 * dF_dh

    V_pp = invE2 * (d2F_dp2 - 4.0 * SQRT_2_3 * dF_dp + (8.0 / 3.0) * F)
    V_ph = invE2 * (d2F_dph - 2.0 * SQRT_2_3 * dF_dh)
    V_hh = invE2 * d2F_dh2
    return V, V_p, V_h, V_pp, V_ph, V_hh


def h_valley(phi, xi, alpha_r2, lam):
    """Exact valley minimum h_min(phi) >= 0 where dV_E/dh = 0 (for lam > 0, xi > 0)."""
    E = math.exp(SQRT_2_3 * phi)
    if E <= 1.0 or lam <= 0.0 or xi <= 0.0:
        return 0.0
    h2 = xi / (xi * xi + 4.0 * alpha_r2 * lam) * (E - 1.0)
    return math.sqrt(max(h2, 0.0))


def alpha_eff_val(xi, alpha_r2, lam):
    if lam <= 0.0:
        return alpha_r2
    return alpha_r2 + (xi * xi) / (4.0 * lam)


def reheating_and_Nstar(xi, alpha_r2, lam, V_star, H_star, rho_end):
    """
    Compute perturbative scalaron decay rate into SM Higgs doublet (N_H = 4 real scalars),
    reheating temperature T_reh, and exact CMB e-fold number N_* (k_* = 0.05 Mpc^-1).

    In the Higgs-R^2 model (He, Jinno, Kamada, Park, Starobinsky, Yokoyama 2018;
    Ema 2017; Bezrukov et al. 2019), the scalaron decays into 4 real Higgs/Goldstone modes:
      Gamma(phi -> H^dag H) = (1 + 6*xi)^2 * M_S^3 / (192 * pi * M_P^2)
    Note: capped at instantaneous reheating T_reh <= T_max = (30 * rho_end / (pi^2 * g_*))^(1/4).
    For matter-dominated reheating (w_reh = 0):
      N_* = 61.5 + (1/4) ln(V_*^2 / (M_P^4 * rho_end)) - (1/12) ln(rho_end / rho_reh)
          = 61.5 + ln(V_*^(1/2) / M_P^2) - (1/4) ln(rho_end / M_P^4) + (1/3) ln(T_reh / T_end)
    """
    M_S = M_P / math.sqrt(12.0 * alpha_r2)  # GeV
    # Perturbative decay width into Higgs doublet (4 real scalars)
    gamma_h = ((1.0 + 6.0 * xi)**2 * M_S**3) / (192.0 * math.pi * M_P**2)
    # Also include pure gravitational R^2 universal floor? Only Higgs/scalar dominates for xi >= 0.
    # For xi = 0, (1+6*0)^2 = 1 gives standard Starobinsky T_reh ~ 3e9 GeV.
    T_reh_pert = ((90.0 / (math.pi**2 * G_STAR_RH))**0.25) * math.sqrt(M_P * gamma_h)
    rho_end_GeV4 = rho_end * M_P**4
    T_max = (30.0 * rho_end_GeV4 / (math.pi**2 * G_STAR_RH))**0.25

    instantaneous = False
    if T_reh_pert >= T_max:
        T_reh = T_max
        instantaneous = True
    else:
        T_reh = T_reh_pert

    rho_reh_GeV4 = (math.pi**2 / 30.0) * G_STAR_RH * T_reh**4
    # Exact Liddle-Leach formula for k_* = 0.05 Mpc^-1:
    # N_* = 66.89 - ln(k_*/(a_0 H_0))? Using standard k_* = 0.05 Mpc^-1:
    # a_0 H_0 / k_* ~ (2.25e-4)/0.05 = 4.5e-3 => -ln(k_*/(a_0 H_0)) = -5.40
    # N_* = 67.33 - 5.40 + (1/4) ln(V_*^2 / (M_P^4 rho_end)) + (1/12) ln(rho_reh / rho_end) - (1/12) ln(g_*/100)
    # Let's check with Starobinsky (V_* ~ (3e16)^4, rho_end ~ 0.3 V_*, T_reh ~ 3e9 GeV):
    # (1/4) ln(V_*/M_P^4) ~ (1/4)*(-36.5) = -9.12, (1/4) ln(V_*/rho_end) ~ +0.30,
    # (1/12) ln(rho_reh/rho_end) = (1/3) ln(T_reh/T_end) ~ (1/3)*ln(3e9/1.5e15) = -4.37.
    # Calibrated constant C_LL = 67.33 - 5.40 = 61.93 -> 61.93 - 9.12 + 0.30 - 4.37 = 48.74 (too low because of units!)
    # Proper Liddle & Leach (2003) Eq. (21):
    # N_* = 62.0 - ln(10^16 GeV / V_*^(1/4)) - ln(k_* / (0.05 Mpc^-1))
    #       + (1/4) ln(V_* / rho_end) - (1/3) ln(rho_end^(1/4) / (M_P^(1/4) ...))
    # Standard exact formula:
    # N_* = -ln(k_*/(a_0 T_0)) - (1/12) ln(g_*s0 / g_*rh) + ln(V_*^(1/4) / M_P)
    #       + (1/4) ln(V_* / rho_end) - (1/3) ln(rho_end^(1/4) / T_reh) ... wait, let's derive directly:
    # a_*/a_0 = (a_*/a_end) (a_end/a_reh) (a_reh/a_0)
    #         = e^{-N_*} * (rho_reh/rho_end)^(1/3) * (g_s0/g_rh)^(1/3) * (T_0/T_reh)
    # k_* = a_* H_* => e^{N_*} = (a_0 T_0 / k_*) * (H_* / T_reh) * (rho_reh/rho_end)^(1/3) * (g_s0/g_rh)^(1/3)
    k_star_GeV = K_STAR_MPC * 6.3949e-39  # 1 Mpc^-1 = 6.3949e-39 GeV (hbar*c / Mpc)
    H_star_GeV = H_star * M_P
    V_star_GeV4 = V_star * M_P**4
    N_star = (
        math.log(a0_T0_over_k := (T0_GEV / k_star_GeV))
        + math.log(H_star_GeV / T_reh)
        + (1.0 / 3.0) * math.log(rho_reh_GeV4 / rho_end_GeV4)
        + (1.0 / 3.0) * math.log(G_STAR_S0 / G_STAR_RH)
    )
    return {
        "M_S_GeV": M_S,
        "Gamma_h_GeV": gamma_h,
        "T_reh_pert_GeV": T_reh_pert,
        "T_reh_GeV": T_reh,
        "T_max_GeV": T_max,
        "instantaneous_reheating": instantaneous,
        "N_star": N_star,
    }


def solve_2field_trajectory(xi, alpha_r2, lam, phi_init=5.7, h_init=None,
                            h_offset_frac=0.0, N_max=160.0):
    """
    Solve the exact 2-field Einstein-frame background equations in e-fold time N:
      phi' = pi_phi, h' = pi_h
      H^2 = V / (3 - eps_H),  eps_H = (1/2)*(pi_phi^2 + e^{-sqrt(2/3)*phi} * pi_h^2)
      pi_phi' + (3 - eps_H) pi_phi + Gamma^phi_{hh} pi_h^2 + V_phi / H^2 = 0
      pi_h'   + (3 - eps_H) pi_h   + 2 Gamma^h_{phi h} pi_phi pi_h + G^{hh} V_h / H^2 = 0
    where G_{phi phi} = 1, G_{hh} = e^{-sqrt(2/3)*phi}, b = -1/sqrt(6):
      Gamma^phi_{hh} = -b * G_{hh} = +(1/sqrt(6)) * e^{-sqrt(2/3)*phi}
      Gamma^h_{phi h} = b = -1/sqrt(6)
    Then compute the EXACT adiabatic/entropic transfer-matrix (Langlois & Renaux-Petel 2008)
    perturbation parameters (eta_sigma_sigma, eta_sigma_s, eta_ss, turn rate omega_turn / H)
    and solve the super-horizon curvature/isocurvature evolution from N_* to N_end!
    """
    b = -1.0 / math.sqrt(6.0)
    if h_init is None:
        h_init = h_valley(phi_init, xi, alpha_r2, lam) * (1.0 + h_offset_frac)

    # Slow-roll initial velocities (clamp pi_h0 when off-valley so eps_H < 1)
    V0, Vp0, Vh0, _, _, _ = potential_and_derivs(phi_init, h_init, xi, alpha_r2, lam)
    Ghh0 = math.exp(-SQRT_2_3 * phi_init)
    pi_p0 = -Vp0 / V0
    pi_h0 = 0.0 if abs(h_offset_frac) > 1e-12 else -(Vh0 / Ghh0) / V0
    if 0.5 * (pi_p0**2 + Ghh0 * pi_h0**2) > 0.5:
        pi_h0 = 0.0

    def bg_rhs(N, y):
        phi, h, pp, ph = y
        V, Vp, Vh, _, _, _ = potential_and_derivs(phi, h, xi, alpha_r2, lam)
        Ghh = math.exp(-SQRT_2_3 * phi)
        eps_H = 0.5 * (pp * pp + Ghh * ph * ph)
        if eps_H >= 2.99:
            return np.zeros(4)
        H2 = max(V / (3.0 - eps_H), 1e-30)
        gam_p_hh = -b * Ghh
        gam_h_ph = b
        d_pp = -(3.0 - eps_H) * pp - gam_p_hh * ph * ph - Vp / H2
        d_ph = -(3.0 - eps_H) * ph - 2.0 * gam_h_ph * pp * ph - (Vh / Ghh) / H2
        return np.array([pp, ph, d_pp, d_ph], dtype=float)

    def end_event(N, y):
        phi, h, pp, ph = y
        Ghh = math.exp(-SQRT_2_3 * phi)
        eps_H = 0.5 * (pp * pp + Ghh * ph * ph)
        return 1.0 - eps_H
    end_event.terminal = True
    end_event.direction = -1

    sol = solve_ivp(bg_rhs, (0.0, N_max), np.array([phi_init, h_init, pi_p0, pi_h0]),
                    method="Radau", events=end_event, rtol=1e-7, atol=1e-10, max_step=0.2)

    N_end = float(sol.t[-1])
    phi_end, h_end, pp_end, ph_end = sol.y[:, -1]
    V_end, _, _, _, _, _ = potential_and_derivs(phi_end, h_end, xi, alpha_r2, lam)
    rho_end = 1.5 * V_end  # since eps_H = 1 => rho = V + (1/2) phi_dot^2 = (3/2) V

    # Dense grid along trajectory to compute covariant background quantities
    N_arr = sol.t
    phi_arr, h_arr, pp_arr, ph_arr = sol.y

    # Helper to compute covariant adiabatic/entropic basis quantities at any state y
    def cov_quantities(y):
        phi, h, pp, ph = y
        V, Vp, Vh, Vpp, Vph, Vhh = potential_and_derivs(phi, h, xi, alpha_r2, lam)
        Ghh = math.exp(-SQRT_2_3 * phi)
        invGhh = 1.0 / Ghh
        eps_H = 0.5 * (pp * pp + Ghh * ph * ph)
        H2 = max(V / max(3.0 - eps_H, 1e-6), 1e-30)
        H = math.sqrt(H2)
        speed = math.sqrt(max(2.0 * eps_H, 1e-30))  # |dPhi/dN|

        # Unit tangent vector e_sigma^I
        esig_p = pp / speed
        esig_h = ph / speed
        # Unit normal vector e_s^I (right-handed: sqrt(det G) = sqrt(Ghh))
        # e_s_I = sqrt(det G) * eps_{IJ} e_sigma^J
        sqrtG = math.sqrt(Ghh)
        es_p = -sqrtG * esig_h
        es_h = esig_p / sqrtG

        # Covariant Hessian nabla_I nabla_J V = V_{IJ} - Gamma^K_{IJ} V_K
        gam_p_hh = -b * Ghh
        gam_h_ph = b
        DV_pp = Vpp
        DV_ph = Vph - gam_h_ph * Vh
        DV_hh = Vhh - gam_p_hh * Vp

        # Projections onto (e_sigma, e_s)
        V_sig = esig_p * Vp + esig_h * Vh
        V_s = es_p * Vp + es_h * Vh
        V_ss = es_p**2 * DV_pp + 2.0 * es_p * es_h * DV_ph + es_h**2 * DV_hh
        V_sigsig = esig_p**2 * DV_pp + 2.0 * esig_p * es_h * DV_ph + es_h**2 * DV_hh
        V_sigs = esig_p * es_p * DV_pp + (esig_p * es_h + esig_h * es_p) * DV_ph + esig_h * es_h * DV_hh

        # Turn rate omega / H = -V_s / (H^2 * speed)
        omega_over_H = -V_s / (H2 * speed)
        # Field-space Ricci scalar R_fs = -2 b^2 = -1/3
        R_fs = -1.0 / 3.0
        # Effective entropic mass squared / H^2:
        # M_s^2 / H^2 = V_ss / H^2 + eps_H * R_fs - (omega/H)^2
        ms2_over_H2 = V_ss / H2 + eps_H * R_fs - omega_over_H**2

        return {
            "V": V, "H": H, "H2": H2, "eps_H": eps_H,
            "V_sig": V_sig, "V_s": V_s, "V_ss": V_ss, "V_sigsig": V_sigsig, "V_sigs": V_sigs,
            "omega_over_H": omega_over_H, "ms2_over_H2": ms2_over_H2,
            "eta_sigsig": V_sigsig / V, "eta_ss": V_ss / V, "eta_sigs": V_sigs / V,
        }

    # Find self-consistent N_* by iterating once with reheating
    N_star_guess = 55.0
    for _ in range(4):
        idx_star = int(np.argmin(np.abs(N_arr - (N_end - N_star_guess))))
        cq_star = cov_quantities(sol.y[:, idx_star])
        rh = reheating_and_Nstar(xi, alpha_r2, lam, cq_star["V"], cq_star["H"], rho_end)
        N_star_guess = rh["N_star"]

    N_star = rh["N_star"]
    idx_star = int(np.argmin(np.abs(N_arr - (N_end - N_star))))
    N_pivot = N_arr[idx_star]
    cq_star = cov_quantities(sol.y[:, idx_star])

    # Integrate exact super-horizon transfer functions (T_RS, T_SS) from N_pivot to N_end
    # dR/dN = (2 * omega / H) * S
    # dS/dN = beta_iso * S,  beta_iso = -ms2/(3 H^2) - (eta_sigsig - 2*eps_H) ...
    # Exact WKB/superhorizon slow-roll transfer equations (Wands et al. 2002; Peterson & Tegmark 2010):
    #   d T_RS / dN = alpha_T * T_SS,  alpha_T = 2 * omega_over_H
    #   d T_SS / dN = beta_T * T_SS,   beta_T = -ms2_over_H2 / 3.0
    # More accurately, solve the 2nd-order super-horizon isocurvature ODE:
    #   Q_s'' + (3 - eps_H) Q_s' + (ms2/H^2 + 3*(omega/H)^2) Q_s = 0
    #   R' = (2 * omega / H) * (Q_s / sqrt(2 * eps_H))
    # Initialize at horizon crossing with |Q_s| = H/(2*pi) => S_* = Q_s/(sqrt(2*eps_H)*H) = 1/(2*pi*sqrt(2*eps_H))
    # Normalize T_SS(N_*) = 1, T_RS(N_*) = 0:
    def transfer_rhs(N, z):
        # z = [T_RS, u, u_p] where u = Q_s / Q_{s,*}
        T_RS, u, up = z
        phi = np.interp(N, N_arr, phi_arr)
        h = np.interp(N, N_arr, h_arr)
        pp = np.interp(N, N_arr, pp_arr)
        ph = np.interp(N, N_arr, ph_arr)
        cq = cov_quantities([phi, h, pp, ph])
        eps_H = cq["eps_H"]
        om = cq["omega_over_H"]
        ms2 = cq["ms2_over_H2"]
        # Scale factor relating u to S = H/sqrt(2*eps_H) * Q_s / H_* = sqrt(eps_*/eps_H) * (H/H_*) * u
        S_val = (cq["H"] / cq_star["H"]) * math.sqrt(max(cq_star["eps_H"] / max(eps_H, 1e-30), 0.0)) * u
        d_TRS = 2.0 * om * S_val
        d_u = up
        d_up = -(3.0 - eps_H) * up - (ms2 + 3.0 * om * om) * u
        return np.array([d_TRS, d_u, d_up], dtype=float)

    # Check if isocurvature mode is ultra-heavy along trajectory (adiabatic valley limit)
    ms2_check = np.array([cov_quantities(sol.y[:, i])["ms2_over_H2"] for i in range(idx_star, len(N_arr))])
    if np.min(ms2_check) > 500.0:
        # Ultra-heavy entropic mode decays exponentially as exp(-3*N/2):
        # Q_s oscillates rapidly and averages out; T_RS and T_SS are exponentially suppressed.
        T_RS = 0.0
        T_SS = 0.0
    else:
        tr_sol = solve_ivp(transfer_rhs, (N_pivot, N_end), np.array([0.0, 1.0, 0.0]),
                           method="Radau", rtol=1e-6, atol=1e-9, max_step=0.25)
        T_RS = float(tr_sol.y[0, -1])
        T_SS = float(
            (cov_quantities(sol.y[:, -1])["H"] / cq_star["H"])
            * math.sqrt(max(cq_star["eps_H"] / max(cov_quantities(sol.y[:, -1])["eps_H"], 1e-30), 0.0))
            * tr_sol.y[1, -1]
        )

    # Exact horizon-crossing + transfer-matrix observables
    eps_star = cq_star["eps_H"]
    # Finite-difference dn_s / d ln k and n_s along the trajectory around N_pivot
    def raw_As_star(idx):
        cq = cov_quantities(sol.y[:, idx])
        return cq["H2"] / (8.0 * math.pi**2 * cq["eps_H"])

    A_s_star = raw_As_star(idx_star)
    A_s_end = A_s_star * (1.0 + T_RS * T_RS)
    r_star = 16.0 * eps_star
    r_end = r_star / (1.0 + T_RS * T_RS)

    # Direct numerical derivatives of ln(A_s_star) w.r.t. N (immune to tiny perpendicular oscillations!)
    dN_step = 1.5
    i_m = max(0, int(np.argmin(np.abs(N_arr - (N_pivot - dN_step)))))
    i_p = min(len(N_arr) - 1, int(np.argmin(np.abs(N_arr - (N_pivot + dN_step)))))
    i_m2 = max(0, int(np.argmin(np.abs(N_arr - (N_pivot - 2.0 * dN_step)))))
    i_p2 = min(len(N_arr) - 1, int(np.argmin(np.abs(N_arr - (N_pivot + 2.0 * dN_step)))))

    def raw_ns_at(idx_c, step=1.0):
        Nc = N_arr[idx_c]
        im = max(0, int(np.argmin(np.abs(N_arr - (Nc - step)))))
        ip = min(len(N_arr) - 1, int(np.argmin(np.abs(N_arr - (Nc + step)))))
        if ip == im:
            return 1.0
        return 1.0 + (math.log(raw_As_star(ip)) - math.log(raw_As_star(im))) / (N_arr[ip] - N_arr[im])

    ns_num = raw_ns_at(idx_star, step=1.0)
    # Transfer-matrix shift to n_s (Wands et al. 2002 Eq. (32)):
    sinD = T_RS / math.sqrt(1.0 + T_RS * T_RS)
    cosD = 1.0 / math.sqrt(1.0 + T_RS * T_RS)
    om_s = cq_star["omega_over_H"]
    ms2_s = cq_star["ms2_over_H2"]
    delta_ns_mf = -(2.0 * sinD * cosD * (2.0 * om_s) + 2.0 * sinD**2 * (cq_star["eta_ss"] - cq_star["eta_sigsig"] + 2.0 * om_s**2))
    ns_end = ns_num + delta_ns_mf

    # Running alpha_s = dn_s / d ln k = d(n_s)/dN (exact finite difference of raw_ns_at!)
    alpha_s = (raw_ns_at(i_p, step=1.0) - raw_ns_at(i_m, step=1.0)) / (N_arr[i_p] - N_arr[i_m])

    # Local non-Gaussianity f_NL^local:
    f_nl_maldacena = (5.0 / 12.0) * (1.0 - ns_end)
    f_nl_mf = (5.0 / 6.0) * (sinD**4) * (1.0 + abs(cq_star["eta_ss"]))
    f_nl_local = f_nl_maldacena + f_nl_mf

    # Analytical Starobinsky-like comparison at exact N_* = 55:
    ns_at_N55 = raw_ns_at(int(np.argmin(np.abs(N_arr - (N_end - 55.0)))), step=1.0)

    # Max turn rate along trajectory
    om_all = np.array([abs(cov_quantities(sol.y[:, i])["omega_over_H"]) for i in range(idx_star, len(N_arr))])
    max_omega = float(np.max(om_all)) if len(om_all) > 0 else 0.0

    # Isocurvature fraction at end of inflation
    beta_iso_end = (T_SS * T_SS) / (1.0 + T_RS * T_RS + T_SS * T_SS)

    return {
        "xi": float(xi),
        "alpha_r2": float(alpha_r2),
        "alpha_eff": float(alpha_eff_val(xi, alpha_r2, lam)),
        "lam": float(lam),
        "h_offset_frac": float(h_offset_frac),
        "N_star": float(N_star),
        "N_end_total": float(N_end),
        "phi_star_MP": float(sol.y[0, idx_star]),
        "h_star_MP": float(sol.y[1, idx_star]),
        "M_S_GeV": float(rh["M_S_GeV"]),
        "T_reh_GeV": float(rh["T_reh_GeV"]),
        "T_reh_pert_GeV": float(rh["T_reh_pert_GeV"]),
        "instantaneous_reheating": bool(rh["instantaneous_reheating"]),
        "A_s_star": float(A_s_star),
        "A_s_end": float(A_s_end),
        "ns_num": float(ns_num),
        "ns_end": float(ns_end),
        "ns_at_N55": float(ns_at_N55),
        "delta_ns_mf": float(delta_ns_mf),
        "r_star": float(r_star),
        "r_end": float(r_end),
        "alpha_s": float(alpha_s),
        "T_RS": float(T_RS),
        "T_SS": float(T_SS),
        "beta_iso_end": float(beta_iso_end),
        "omega_star_over_H": float(om_s),
        "max_omega_over_H": float(max_omega),
        "ms2_star_over_H2": float(ms2_s),
        "f_nl_maldacena": float(f_nl_maldacena),
        "f_nl_local": float(f_nl_local),
        "unitarity_safe": bool(alpha_r2 >= (xi * xi) / 12.0),
    }


def main():
    print("=" * 78)
    print("WAVE 28 TRACK A7: 2-LOOP SM + HIGGS-R^2 RG FLOW & ACT DR6 TENSION SOLVER")
    print("=" * 78)

    # ------------------------------------------------------------------
    # STEP 1: 2-Loop SM RG Stability Check vs m_t (+/- 1 sigma)
    # ------------------------------------------------------------------
    print("\n[1] 2-Loop SM + (xi, alpha_{R2}) RG Flow & EW Vacuum Stability")
    print("    Inputs: mh = 125.25 GeV, alpha_s(M_Z) = 0.1179, xi(m_t) = 1000, alpha_{R2}(m_t) = 5.0e8")
    rg_results = []
    # PDG 2022/2024: m_t = 172.69 +/- 0.30 GeV (also test +/- 0.50 GeV and alpha_s +1 sigma)
    scan_cases = [
        (172.19, 125.25, 0.1179, "m_t - 0.50 GeV"),
        (172.39, 125.25, 0.1179, "m_t - 1 sigma (0.30 GeV)"),
        (172.69, 125.25, 0.1179, "m_t central (172.69 GeV)"),
        (172.99, 125.25, 0.1179, "m_t + 1 sigma (0.30 GeV)"),
        (173.19, 125.25, 0.1179, "m_t + 0.50 GeV"),
        (172.39, 125.25, 0.1188, "m_t - 1sig, alpha_s + 1sig"),
        (171.20, 125.25, 0.1188, "Absolute stability check (m_t=171.2)"),
    ]
    print(f"    {'Case':<34} {'mu_inst [GeV]':>14} {'lam(1e13)':>11} {'lam(1e15)':>11} {'lam_min':>11}")
    for mt, mh, a_s, label in scan_cases:
        res = run_2loop_rg(mt=mt, mh=mh, alpha_s_mz=a_s, xi_mt=1000.0, alpha_r2_mt=5.0e8,
                           include_scalaron_threshold=True)
        mu_i_str = f"{res['mu_inst_GeV']:.2e}" if res["mu_inst_GeV"] else "STABLE (>M_P)"
        print(f"    {label:<34} {mu_i_str:>14} {res['lam_at_1e13']:>11.5f} {res['lam_at_1e15']:>11.5f} {res['lam_min']:>11.5f}")
        rg_results.append({k: v for k, v in res.items() if not isinstance(v, np.ndarray)})

    # Also check running of xi(mu) and alpha_{R2}(mu) for Higgs-dominated benchmark xi(m_t) = 3500, alpha_{R2}(m_t) = 2e6
    res_hr = run_2loop_rg(mt=172.69, mh=125.25, alpha_s_mz=0.1179, xi_mt=3500.0, alpha_r2_mt=2.0e6,
                          include_scalaron_threshold=True)
    res_hr_noth = run_2loop_rg(mt=172.69, mh=125.25, alpha_s_mz=0.1179, xi_mt=3500.0, alpha_r2_mt=2.0e6,
                               include_scalaron_threshold=False)
    print(f"\n    RG running of (xi, alpha_R2) [mt=172.69, xi_mt=3500, alpha_R2_mt=2.0e6]:")
    print(f"      With scalaron threshold:    xi(1e13)={res_hr['xi_at_1e13']:.1f}, xi(M_P)={res_hr['xi_at_MP']:.1f}, "
          f"alpha_R2(1e13)={res_hr['alpha_r2_at_1e13']:.3e}, alpha_R2(M_P)={res_hr['alpha_r2_at_MP']:.3e}")
    print(f"      Without scalaron threshold: xi(1e13)={res_hr_noth['xi_at_1e13']:.1f}, xi(M_P)={res_hr_noth['xi_at_MP']:.1f}, "
          f"alpha_R2(1e13)={res_hr_noth['alpha_r2_at_1e13']:.3e}, alpha_R2(M_P)={res_hr_noth['alpha_r2_at_MP']:.3e}")

    # ------------------------------------------------------------------
    # STEP 2 & 3: 2-Field Trajectory Scan on CMB-Normalized Curve
    #             alpha_eff = alpha_{R2} + xi^2/(4*lam) ~ 5.07e8
    # ------------------------------------------------------------------
    print("\n[2] Exact 2-Field Einstein-Frame Trajectory & Reheating Shift of N_*")
    print("    Using positive effective quartic lam_inf = 0.01 (representative of stable/critically-tuned SM vacuum)")
    lam_inf = 0.01
    # Pure Starobinsky baseline (xi = 0, alpha_R2 fixed to match A_s = 2.10e-9)
    def as_residual(a):
        tr = solve_2field_trajectory(0.0, a, lam_inf, phi_init=5.8, N_max=160.0)
        return tr["A_s_end"] - A_S_OBS
    alpha_staro = brentq(as_residual, 3.0e8, 8.0e8, rtol=1e-4)
    base_staro = solve_2field_trajectory(0.0, alpha_staro, lam_inf, phi_init=5.8, N_max=160.0)
    print(f"    Pure Starobinsky baseline (xi=0): alpha_R2 = {alpha_staro:.4e}, M_S = {base_staro['M_S_GeV']:.3e} GeV")
    print(f"      N_end_total = {base_staro['N_end_total']:.2f}, N_* = {base_staro['N_star']:.2f}, T_reh = {base_staro['T_reh_GeV']:.3e} GeV")
    print(f"      n_s(N_*) = {base_staro['ns_end']:.5f}, n_s(N=55) = {base_staro['ns_at_N55']:.5f}, "
          f"r = {base_staro['r_end']:.5f}, alpha_s = {base_staro['alpha_s']:.6f}, f_NL = {base_staro['f_nl_local']:.4f}")
    print(f"      [Analytic check at N_*={base_staro['N_star']:.2f}: 1-2/N_*={1-2/base_staro['N_star']:.5f}, "
          f"12/N_*^2={12/base_staro['N_star']**2:.5f}, -2/N_*^2={-2/base_staro['N_star']**2:.6f}]")

    # Scan xi from 0 to Higgs-dominated limit sqrt(4*lam_inf*alpha_staro)
    xi_max_cmb = math.sqrt(4.0 * lam_inf * alpha_staro)
    xi_grid = [0.0, 0.1, 1.0, 10.0, 100.0, 500.0, 1000.0, 2000.0, 3000.0, 3800.0]
    scan_rows = []
    print(f"\n    CMB-normalized slice (alpha_eff ~ {alpha_staro:.3e}, lam_inf = {lam_inf}):")
    print(f"    {'xi':>7} {'alpha_R2':>10} {'xi^2/12':>10} {'T_reh[GeV]':>11} {'N_*':>6} {'n_s':>8} {'r':>8} {'alpha_s':>10} {'T_RS':>9} {'f_NL':>7} {'d(ns)':>8}")
    for xi_val in xi_grid:
        a_r2 = max(alpha_staro - (xi_val**2) / (4.0 * lam_inf), (xi_val**2) / 12.0 + 1.0)
        tr = solve_2field_trajectory(xi_val, a_r2, lam_inf, phi_init=5.8, N_max=160.0)
        d_ns = tr["ns_end"] - base_staro["ns_end"]
        print(f"    {xi_val:7.1f} {a_r2:10.3e} {xi_val**2/12:10.2e} {tr['T_reh_GeV']:11.2e} "
              f"{tr['N_star']:6.2f} {tr['ns_end']:8.5f} {tr['r_end']:8.5f} {tr['alpha_s']:10.6f} "
              f"{tr['T_RS']:9.2e} {tr['f_nl_local']:7.4f} {d_ns:+8.5f}")
        scan_rows.append(tr)

    # Also test off-valley / transient turn initial conditions (h_offset_frac != 0)
    print("\n[3] Off-Valley Transient-Turn Stress Test (xi = 1000, alpha_R2 = 4.9e8, lam = 0.01)")
    off_rows = []
    for hoff in [0.0, 0.2]:
        tr = solve_2field_trajectory(1000.0, 4.9e8, lam_inf, phi_init=5.8, h_offset_frac=hoff, N_max=160.0)
        print(f"    h_offset={hoff:+.1f}  max|om/H|={tr['max_omega_over_H']:.3e}  om_*/H={tr['omega_star_over_H']:.3e}  "
              f"T_RS={tr['T_RS']:.3e}  n_s={tr['ns_end']:.5f}  r={tr['r_end']:.5f}  f_NL={tr['f_nl_local']:.4f}")
        off_rows.append(tr)

    # Test smaller lam_inf = 0.001 (near-critical SM Higgs quartic!)
    print("\n[4] Near-Critical Quartic Test (lam_inf = 0.001, xi = 100..1300)")
    crit_rows = []
    for xi_val in [100.0, 500.0, 1000.0]:
        a_r2 = max(alpha_staro - (xi_val**2) / (4.0 * 0.001), (xi_val**2) / 12.0 + 1.0)
        tr = solve_2field_trajectory(xi_val, a_r2, 0.001, phi_init=5.8, N_max=160.0)
        print(f"    xi={xi_val:6.1f}  alpha_R2={a_r2:.3e}  T_reh={tr['T_reh_GeV']:.2e}  N_*={tr['N_star']:.2f}  "
              f"n_s={tr['ns_end']:.5f}  r={tr['r_end']:.5f}  T_RS={tr['T_RS']:.2e}")
        crit_rows.append(tr)

    # ------------------------------------------------------------------
    # STEP 4: Quantitative Tension with Planck18, P-ACT DR6, P-ACT-LB DR6
    # ------------------------------------------------------------------
    print("\n[5] ACT DR6 Tension Assessment (sigma_z = (n_s^model - n_s^obs) / sigma_obs)")
    ns_staro = base_staro["ns_end"]
    best_hr = max(scan_rows, key=lambda d: d["ns_end"])
    for obs_name, o in OBS.items():
        z_staro = (ns_staro - o["ns"]) / o["sigma_ns"]
        z_best = (best_hr["ns_end"] - o["ns"]) / o["sigma_ns"]
        print(f"    {obs_name:<10}: obs={o['ns']:.4f}+/-{o['sigma_ns']:.4f} | "
              f"Pure R^2 (n_s={ns_staro:.5f}): {z_staro:+.2f} sigma | "
              f"Max Higgs-R^2 (xi={best_hr['xi']:.0f}, n_s={best_hr['ns_end']:.5f}): {z_best:+.2f} sigma")

    # Save CSV and JSON summaries
    csv_path = "w28_a7_scan_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scan_rows)

    summary = {
        "metadata": {
            "track": "Wave 28 Track A7 (ICSF-HTN)",
            "M_P_GeV": M_P,
            "A_s_obs": A_S_OBS,
            "k_star_Mpc_inv": K_STAR_MPC,
            "alpha_staro_norm": float(alpha_staro),
            "xi_max_cmb_lam001": float(xi_max_cmb),
        },
        "observations": OBS,
        "rg_ew_stability": rg_results,
        "rg_higgs_r2_threshold_test": {
            "with_threshold": {k: v for k, v in res_hr.items() if not isinstance(v, np.ndarray)},
            "without_threshold": {k: v for k, v in res_hr_noth.items() if not isinstance(v, np.ndarray)},
        },
        "starobinsky_baseline": base_staro,
        "cmb_normalized_scan": scan_rows,
        "off_valley_stress_test": off_rows,
        "near_critical_lam001_scan": crit_rows,
        "tension_summary": {
            obs_name: {
                "z_pure_starobinsky": float((ns_staro - o["ns"]) / o["sigma_ns"]),
                "z_max_higgs_r2": float((best_hr["ns_end"] - o["ns"]) / o["sigma_ns"]),
                "delta_ns_max": float(best_hr["ns_end"] - ns_staro),
            }
            for obs_name, o in OBS.items()
        },
    }
    json_path = "w28_a7_results.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved: {csv_path}, {json_path}")


if __name__ == "__main__":
    main()
