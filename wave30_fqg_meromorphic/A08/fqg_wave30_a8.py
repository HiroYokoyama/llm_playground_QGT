#!/usr/bin/env python3
"""
Wave 30 Track A8: Fakeon Quadratic Gravity (FQG)
Primordial Non-Gaussianity, Tensor Consistency Violation & Exact Perturbative Reheating.

Action:
    S = int d^4x sqrt(-g) [ (M_P^2 / 2) * (R + R^2 / (6 m_phi^2) - C^2 / (2 m_chi^2)) ]
with reduced Planck mass M_P = 2.435e18 GeV, stability window xi_F = m_chi / m_phi > 1/sqrt(2).
"""

import csv
import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# =============================================================================
# 1. Fundamental constants and cosmological parameters
# =============================================================================
M_P = 2.435e18           # Reduced Planck mass [GeV]
A_S_OBS = 2.10e-9        # Planck pivot scalar amplitude at k_* = 0.05 Mpc^-1
K_STAR_MPC = 0.05        # Pivot scale [Mpc^-1]
T0_K = 2.7255            # CMB temperature today [K]
K_B_GEV_PER_K = 8.617333262e-14
T0_GEV = T0_K * K_B_GEV_PER_K
MPC_TO_GEV_INV = 1.563738e38  # 1 Mpc in GeV^-1 (hbar = c = 1)
K_STAR_GEV = K_STAR_MPC / MPC_TO_GEV_INV
G_STAR_REH = 106.75      # Full SM relativistic d.o.f. at high T
G_STAR_S_0 = 3.909       # Entropy d.o.f. today

# Stewart-Lyth constant
GAMMA_E = 0.5772156649015329
C_SL = GAMMA_E + math.log(2.0) - 2.0  # -0.72963715...

# Reference observational bounds (external benchmarks from prompt / literature)
P_ACT_DR6_NS = (0.9709, 0.0038)
P_ACT_LB_NS  = (0.9743, 0.0034)
PLANCK18_NS  = (0.9649, 0.0042)

# Non-Gaussianity 1-sigma bounds
FNL_BOUNDS = {
    "Planck2018": {"equil_mean": -26.0, "equil_sigma": 47.0, "ortho_mean": -38.0, "ortho_sigma": 24.0},
    "CMB-S4":     {"equil_mean": 0.0,   "equil_sigma": 21.0, "ortho_mean": 0.0,   "ortho_sigma": 9.0},
    "SPHEREx_Euclid_est": {"equil_mean": 0.0, "equil_sigma": 7.0, "ortho_mean": 0.0, "ortho_sigma": 4.0},
}

OUT_DIR = "/working_dir/c_62ab84ea50b164ac"
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# 2. Exact Starobinsky Background Integration (Einstein Frame, M_P = 1 units)
# =============================================================================
def V_star(phi, m_phi=1.0):
    x = math.sqrt(2.0 / 3.0) * phi
    return 0.75 * m_phi**2 * (1.0 - math.exp(-x))**2


def dV_star(phi, m_phi=1.0):
    x = math.sqrt(2.0 / 3.0) * phi
    ex = math.exp(-x)
    return 0.75 * m_phi**2 * 2.0 * (1.0 - ex) * math.sqrt(2.0 / 3.0) * ex


def d2V_star(phi, m_phi=1.0):
    x = math.sqrt(2.0 / 3.0) * phi
    ex = math.exp(-x)
    return m_phi**2 * ex * (2.0 * ex - 1.0)


def integrate_starobinsky_exact(phi_init=6.0):
    """
    Integrate exact Einstein-frame background equations in e-folds N:
        dphi/dN = u
        du/dN   = -(3 - u^2/2) * (u + V'/V)
    since H^2 = V / (3 - u^2/2), epsilon_H = u^2 / 2, end of inflation at epsilon_H = 1.
    Returns interpolators / dense trajectory relative to N_end = 0 (so N_before_end = N_end - N).
    """
    def rhs(N, y):
        phi, u = y
        V = V_star(phi)
        dV = dV_star(phi)
        du_dN = -(3.0 - 0.5 * u**2) * (u + dV / V)
        return [u, du_dN]

    def end_event(N, y):
        return 0.5 * y[1]**2 - 1.0

    end_event.terminal = True
    end_event.direction = 1

    # Slow-roll initial velocity
    u0 = -dV_star(phi_init) / V_star(phi_init)
    sol = solve_ivp(rhs, [0.0, 200.0], [phi_init, u0], events=end_event,
                    rtol=1e-12, atol=1e-14, max_step=0.05)

    N_end = sol.t_events[0][0]
    phi_end = sol.y_events[0][0][0]
    u_end = sol.y_events[0][0][1]
    rho_end_over_m2 = V_star(phi_end) / (1.0 - 1.0 / 3.0)  # eps_H = 1 -> H^2 = V/2, rho = 3 H^2 = 1.5 V

    return {
        "sol": sol,
        "N_end": N_end,
        "phi_end": phi_end,
        "u_end": u_end,
        "rho_end_over_m2": rho_end_over_m2,
    }


def eval_background_at_Nstar(bg, N_star):
    """Evaluate exact slow-roll/Hubble-flow parameters at N_* e-folds before end of inflation."""
    sol = bg["sol"]
    N_target = bg["N_end"] - N_star

    # Integrate backwards or use dense lookup with fine solve
    def rhs(N, y):
        phi, u = y
        V = V_star(phi)
        dV = dV_star(phi)
        return [u, -(3.0 - 0.5 * u**2) * (u + dV / V)]

    u0 = -dV_star(6.0) / V_star(6.0)
    sol_pt = solve_ivp(rhs, [0.0, N_target], [6.0, u0], rtol=1e-12, atol=1e-14, max_step=0.02)
    phi = sol_pt.y[0, -1]
    u = sol_pt.y[1, -1]

    V = V_star(phi)
    dV = dV_star(phi)
    d2V = d2V_star(phi)
    eps1 = 0.5 * u**2
    du_dN = -(3.0 - eps1) * (u + dV / V)
    eps2 = 2.0 * du_dN / u  # d ln(eps1) / dN

    # Third Hubble flow parameter eps3 = d ln(eps2) / dN via finite diff
    dN = 1e-4
    sol_p = solve_ivp(rhs, [N_target, N_target + dN], [phi, u], rtol=1e-12, atol=1e-14)
    phi_p, u_p = sol_p.y[0, -1], sol_p.y[1, -1]
    eps1_p = 0.5 * u_p**2
    du_p = -(3.0 - eps1_p) * (u_p + dV_star(phi_p) / V_star(phi_p))
    eps2_p = 2.0 * du_p / u_p
    eps3 = (eps2_p - eps2) / (eps2 * dN)

    H_over_mphi = math.sqrt(V / (3.0 - eps1))
    eps_V = 0.5 * (dV / V)**2
    eta_V = d2V / V

    # Exact scalaron mass from COBE/Planck A_s normalization:
    # P_s = (H^2 / (8 pi^2 M_P^2 eps1)) * [1 - 2(C+1) eps1 - C eps2]^2_approx
    sl_s = 1.0 - 2.0 * (C_SL + 1.0) * eps1 - C_SL * eps2
    m_phi_over_MP = math.sqrt(A_S_OBS * 8.0 * math.pi**2 * eps1 / (H_over_mphi**2 * sl_s))
    m_phi_GeV = m_phi_over_MP * M_P
    H_star_GeV = H_over_mphi * m_phi_GeV

    return {
        "N_star": N_star,
        "phi_over_MP": phi,
        "H_over_mphi": H_over_mphi,
        "eps1": eps1,
        "eps2": eps2,
        "eps3": eps3,
        "eps_V": eps_V,
        "eta_V": eta_V,
        "m_phi_GeV": m_phi_GeV,
        "H_star_GeV": H_star_GeV,
        "sl_s": sl_s,
    }


# =============================================================================
# 3. Task 1: Tensor Tilt n_T(xi_F, N_*) and Consistency Ratio R_cons = r/(-8 n_T)
# =============================================================================
def fqg_observables(bg_pt, xi_F, include_rg=True):
    """
    Anselmi-Bianchi-Piva (2020) Starobinsky + C^2 fakeon observables.
    Tensor suppression factor:
        f_T(H/m_chi) = 1 / (1 + y),  where y = 2 * H^2 / m_chi^2 = 2 * (H/m_phi)^2 / xi_F^2.
    For SM + gravity 1-loop Weyl-squared RG running:
        beta_{lambda_C} = -b_C * lambda_C^2 / (4 pi)^2,
        b_C = 133/10 (pure grav) + (1/120)*4 + (1/20)*22.5 + (1/10)*12  (SM Weyl+Higgs+gauge).
        Since m_chi^2 = lambda_C M_P^2 / 2, d ln(m_chi^2)/d ln k = -b_C * lambda_C / (16 pi^2).
    """
    eps1 = bg_pt["eps1"]
    eps2 = bg_pt["eps2"]
    eps3 = bg_pt["eps3"]
    H_over_mphi = bg_pt["H_over_mphi"]
    m_phi_over_MP = bg_pt["m_phi_GeV"] / M_P

    y = 2.0 * (H_over_mphi / xi_F)**2
    f_T = 1.0 / (1.0 + y)

    # Pure Starobinsky Stewart-Lyth scalar and tensor indices
    n_s_LO = 1.0 - 2.0 * eps1 - eps2
    n_s_NLO = 1.0 - 2.0 * eps1 - eps2 - 2.0 * eps1**2 - (2.0 * C_SL + 3.0) * eps1 * eps2 - C_SL * eps2 * eps3

    sl_s = 1.0 - 2.0 * (C_SL + 1.0) * eps1 - C_SL * eps2
    sl_t = 1.0 - 2.0 * (C_SL + 1.0) * eps1

    # Scalar spectrum gets tiny O(eps1 * y / (1+y)) correction in ABP; tensor gets exact f_T = 1/(1+y)
    # Note: in ABP (2020) Eq. (3.19)-(3.23), scalar spectrum is unchanged at leading order in slow-roll.
    r_LO = 16.0 * eps1 * f_T
    r_NLO = 16.0 * eps1 * f_T * (sl_t / sl_s)

    # Tensor tilt n_T = d ln(P_t) / d ln k
    # Exact derivative of ln(H^2 / (1 + 2 H^2/m_chi^2)) w.r.t. ln k:
    #   d ln(H^2)/d ln k = -2 eps1 / (1 - eps1)
    #   d ln(1+y)/d ln k = (y / (1+y)) * (d ln(H^2)/d ln k - d ln(m_chi^2)/d ln k)
    # Therefore:
    #   n_T = (-2 eps1 / (1 - eps1)) * (1 / (1 + y)) + (y / (1 + y)) * (d ln m_chi^2 / d ln k)
    # Notice exact cancellation of (1+y) between r and -8*n_T at leading order!
    lambda_C = 2.0 * (xi_F * m_phi_over_MP)**2
    b_C_SM = 133.0 / 10.0 + 4.0 / 120.0 + 22.5 / 20.0 + 12.0 / 10.0  # 15.6583
    dln_mchi2_dlnk = -b_C_SM * lambda_C / (16.0 * math.pi**2) if include_rg else 0.0

    dlnH2_dlnk = -2.0 * eps1 / (1.0 - eps1)
    n_T_LO = -2.0 * eps1 * f_T
    n_T_NLO = (
        dlnH2_dlnk * f_T
        - 2.0 * (C_SL + 1.0) * eps1 * eps2
        + (y / (1.0 + y)) * dln_mchi2_dlnk
    )
    # Include the subtle derivative of the NLO factor sl_t: d ln(sl_t)/d ln k = -2(C+1) eps1 eps2
    R_cons_LO = r_LO / (-8.0 * n_T_LO)
    R_cons_NLO = r_NLO / (-8.0 * n_T_NLO)
    # Pure C^2-induced shift in R_cons relative to pure Starobinsky (xi_F -> inf)
    return {
        "xi_F": xi_F,
        "H_over_mchi": H_over_mphi / xi_F,
        "y_2H2_mchi2": y,
        "f_T": f_T,
        "lambda_C": lambda_C,
        "dln_mchi2_dlnk": dln_mchi2_dlnk,
        "n_s_LO": n_s_LO,
        "n_s_NLO": n_s_NLO,
        "r_LO": r_LO,
        "r_NLO": r_NLO,
        "n_T_LO": n_T_LO,
        "n_T_NLO": n_T_NLO,
        "R_cons_LO": R_cons_LO,
        "R_cons_NLO": R_cons_NLO,
        "delta_R_cons_NLO": R_cons_NLO - 1.0,
    }


def run_task1():
    bg = integrate_starobinsky_exact(6.0)
    N_grid = [50.0, 55.0, 60.0]
    xi_grid = [0.71, 0.85, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 100.0]  # 100.0 ~ pure Starobinsky limit

    rows = []
    for N_star in N_grid:
        bg_pt = eval_background_at_Nstar(bg, N_star)
        ref_inf = fqg_observables(bg_pt, 1e6, include_rg=True)
        for xi_F in xi_grid:
            obs = fqg_observables(bg_pt, xi_F, include_rg=True)
            obs["N_star"] = N_star
            obs["eps1"] = bg_pt["eps1"]
            obs["eps2"] = bg_pt["eps2"]
            obs["H_star_GeV"] = bg_pt["H_star_GeV"]
            obs["m_phi_GeV"] = bg_pt["m_phi_GeV"]
            obs["delta_R_from_Star"] = obs["R_cons_NLO"] - ref_inf["R_cons_NLO"]
            rows.append(obs)

    # Save CSV
    csv_path = os.path.join(OUT_DIR, "task1_tensor_consistency.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Experimental sensitivity comparison for N_* = 55
    sens = {
        "CMB-S4":  {"sigma_r": 5e-4, "sigma_nT": 0.08,  "note": "Ground CMB-S4 r~0.002 -> SNR(n_T) << 1"},
        "LiteBIRD":{"sigma_r": 1e-3, "sigma_nT": 0.15,  "note": "Satellite full-sky low-ell"},
        "DECIGO":  {"sigma_r": 1e-5, "sigma_nT": 0.008, "note": "Space interferometer ~0.1-1 Hz; probes blue/red tilt lever arm"},
        "BBO":     {"sigma_r": 5e-6, "sigma_nT": 0.004, "note": "Ultimate space interferometer"},
    }
    bg55 = eval_background_at_Nstar(bg, 55.0)
    obs_071 = fqg_observables(bg55, 0.71)
    obs_100 = fqg_observables(bg55, 10.0)
    exp_check = {}
    for name, s in sens.items():
        # Signal for R_cons != 1: |n_T - (-r/8)| = |n_T| * |R_cons - 1|
        dnT_071 = abs(obs_071["n_T_NLO"] + obs_071["r_NLO"] / 8.0)
        dnT_100 = abs(obs_100["n_T_NLO"] + obs_100["r_NLO"] / 8.0)
        exp_check[name] = {
            **s,
            "nT_signal_xi0.71": obs_071["n_T_NLO"],
            "nT_SNR_xi0.71": abs(obs_071["n_T_NLO"]) / s["sigma_nT"],
            "Rcons_dev_dnT_xi0.71": dnT_071,
            "Rcons_dev_SNR_xi0.71": dnT_071 / s["sigma_nT"],
            "nT_signal_xi10": obs_100["n_T_NLO"],
            "nT_SNR_xi10": abs(obs_100["n_T_NLO"]) / s["sigma_nT"],
            "Rcons_dev_SNR_xi10": dnT_100 / s["sigma_nT"],
        }

    return bg, rows, exp_check


# =============================================================================
# 4. Task 2: Primordial Non-Gaussianity from C^2 Spin-2 Fakeon
# =============================================================================
def run_task2(bg):
    """
    Compute leading equilateral, orthogonal, and tensor-scalar-scalar <gamma zeta zeta>
    non-Gaussianity induced by the C^2 spin-2 fakeon operator across H_inf / m_chi
    in the stability window m_chi > m_phi / sqrt(2) (H_inf/m_chi < ~0.70).

    1. Scalar bispectrum (local/EFT part from integrating out spin-2 fakeon coupled via
       chi_{ij} T^{ij} / M_P -> O(1) * eps1 * (H_inf / m_chi)^2):
       In Einstein frame, Starobinsky pure GR gives:
           f_NL^local (Maldacena) = -5/12 * (n_s - 1) ~ +0.015
           f_NL^equil (GR)        ~ (5/12) * (eps1 + 0.5*eps2) ~ 0.008 (Wait: standard single-field SR ~ 5/12*(eps - eta) -> O(0.01))
       Fakeon spin-2 exchange at horizon crossing gives an additional analytic EFT contribution:
           Delta f_NL^equil ~ -(5/12) * c_eq * eps1 * (H_inf / m_chi)^2
           Delta f_NL^ortho ~  (5/12) * c_or * eps1 * (H_inf / m_chi)^2
       with O(1) shape projection coefficients (c_eq ~ 1.0, c_or ~ 0.35; Lee-Baumann-Pimentel 2016
       for spin-2 helicity-2 exchange). Also track the Boltzmann-suppressed cosmological collider
       amplitude A_cc ~ eps1 * exp(-pi * mu_chi) (for mu_chi = sqrt((m_chi/H)^2 - 9/4) > 0),
       noting that Anselmi's fakeon prescription projects out on-shell chi production so A_cc
       is absent in strict FQG (included as an upper-bound comparison vs unitary spin-2).

    2. Tensor-scalar-scalar <gamma zeta zeta>:
       In squeezed limit k_1 -> 0, fixed by consistency relation:
           g_NL^{tss} ~ -(1/4) * (n_s - 1) * f_T(H/m_chi)
       In equilateral configuration, C^2 adds fractional correction ~ y / (1+y) = 2(H/m_chi)^2 / (1 + 2(H/m_chi)^2).
    """
    bg55 = eval_background_at_Nstar(bg, 55.0)
    eps1 = bg55["eps1"]
    eps2 = bg55["eps2"]
    n_s = 1.0 - 2.0 * eps1 - eps2
    H_over_mphi = bg55["H_over_mphi"]

    f_NL_local_GR = -(5.0 / 12.0) * (n_s - 1.0)
    # Standard slow-roll single-field canonical equilateral (Maldacena 2003 / Creminelli 2003)
    f_NL_equil_GR = (5.0 / 12.0) * (2.0 * eps1 + 0.5 * eps2)

    H_over_mchi_grid = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70]
    rows = []
    for x in H_over_mchi_grid:
        xi_F = H_over_mphi / x
        y = 2.0 * x**2
        f_T = 1.0 / (1.0 + y)

        # Fakeon-induced EFT contribution (wrong-sign propagator relative to unitary spin-2)
        df_equil_fakeon = -(5.0 / 12.0) * 1.0 * eps1 * x**2
        df_ortho_fakeon = +(5.0 / 12.0) * 0.35 * eps1 * x**2

        # Comparison: unitary massive spin-2 cosmological collider oscillatory amplitude
        m_over_H = 1.0 / x
        if m_over_H > 1.5:
            mu_chi = math.sqrt(m_over_H**2 - 2.25)
            A_cc_unitary = eps1 * math.exp(-math.pi * mu_chi)
            regime = "principal_series (m > 3H/2)"
        else:
            nu_chi = math.sqrt(2.25 - m_over_H**2)
            A_cc_unitary = eps1 * (m_over_H)**(-0.5) * 1e-1  # order-of-magnitude complementary series scaling
            regime = "complementary_series (m < 3H/2)"

        # Tensor-scalar-scalar <gamma zeta zeta>
        # Normalized dimensionless amplitude relative to P_t * P_s:
        tss_squeezed_GR = -(n_s - 1.0)
        tss_squeezed_FQG = tss_squeezed_GR * f_T  # suppressed by f_T via P_t
        tss_equil_rel_shift = y / (1.0 + y)       # C^2 derivative vertex relative shift

        rows.append({
            "H_over_mchi": x,
            "xi_F_equiv": xi_F,
            "m_chi_over_H": m_over_H,
            "regime": regime,
            "f_T": f_T,
            "f_NL_local_GR": f_NL_local_GR,
            "f_NL_equil_GR": f_NL_equil_GR,
            "delta_f_NL_equil_FQG": df_equil_fakeon,
            "f_NL_equil_total": f_NL_equil_GR + df_equil_fakeon,
            "delta_f_NL_ortho_FQG": df_ortho_fakeon,
            "A_cc_unitary_ref": A_cc_unitary,
            "A_cc_FQG_strict": 0.0,  # projected out by fakeon prescription
            "tss_squeezed_GR": tss_squeezed_GR,
            "tss_squeezed_FQG": tss_squeezed_FQG,
            "tss_equil_rel_shift_frac": tss_equil_rel_shift,
        })

    csv_path = os.path.join(OUT_DIR, "task2_non_gaussianity.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows


# =============================================================================
# 5. Task 3: Exact Perturbative Scalaron Reheating in FQG + SM -> T_reh -> N_*
# =============================================================================
def sm_gauge_couplings_at_mu(mu_GeV):
    """
    1-loop SM RG running of alpha_1 (GUT norm), alpha_2, alpha_3 from M_Z = 91.1876 GeV to mu.
    b_i^(SM) = (41/10, -19/6, -7) with d(alpha_i^-1)/d ln mu = -b_i / (2 pi).
    """
    M_Z = 91.1876
    alpha_em_inv = 127.955
    sin2_tw = 0.23121
    alpha_3_MZ = 0.1179
    alpha_2_MZ = 1.0 / (alpha_em_inv * sin2_tw)
    alpha_Y_MZ = 1.0 / (alpha_em_inv * (1.0 - sin2_tw))
    alpha_1_GUT_MZ = (5.0 / 3.0) * alpha_Y_MZ

    t = math.log(mu_GeV / M_Z)
    b1, b2, b3 = 41.0 / 10.0, -19.0 / 6.0, -7.0
    a1 = 1.0 / (1.0 / alpha_1_GUT_MZ - b1 * t / (2.0 * math.pi))
    a2 = 1.0 / (1.0 / alpha_2_MZ - b2 * t / (2.0 * math.pi))
    a3 = 1.0 / (1.0 / alpha_3_MZ - b3 * t / (2.0 * math.pi))
    return {"alpha_1_GUT": a1, "alpha_2": a2, "alpha_3": a3, "b1": b1, "b2": b2, "b3": b3}


def scalaron_decay_widths(m_phi_GeV, xi_H):
    """
    Exact perturbative scalaron decay widths in FQG + SM (unbroken EW phase):
      1. Higgs doublet (4 real scalars): Gamma(phi -> HH) = (1 - 6 xi_H)^2 / (48 pi) * m_phi^3 / M_P^2
      2. Gauge bosons (trace anomaly):   Gamma(phi -> V_i V_i) = d_i * b_i^2 * alpha_i^2 / (384 pi^3) * m_phi^3 / M_P^2
         evaluated at mu = m_phi / 2 (with d_1=1, d_2=3, d_3=8).
      3. Fermions (mass-suppressed):     Gamma(phi -> f fbar) = 0 in unbroken phase (negligible even with m_t).
      4. Spin-2 fakeon chi_{mu nu}:      STRICTLY FORBIDDEN as on-shell final state by fakeon projection
                                         (and kinematically closed since 2 m_chi > sqrt(2) m_phi > m_phi).
    """
    pref = m_phi_GeV**3 / M_P**2
    gamma_HH = ((1.0 - 6.0 * xi_H)**2 / (48.0 * math.pi)) * pref

    gc = sm_gauge_couplings_at_mu(0.5 * m_phi_GeV)
    # Note: in trace anomaly, for U(1)_Y in GUT normalization, b_1 * alpha_1_GUT == b_Y * alpha_Y
    # Here we use the standard formula with coefficient 1/(384 pi^3) = 1/(24 pi * 16 pi^2).
    gamma_gg = 8.0 * (gc["b3"] * gc["alpha_3"])**2 / (384.0 * math.pi**3) * pref
    gamma_WW = 3.0 * (gc["b2"] * gc["alpha_2"])**2 / (384.0 * math.pi**3) * pref
    gamma_BB = 1.0 * (gc["b1"] * gc["alpha_1_GUT"])**2 / (384.0 * math.pi**3) * pref
    gamma_gauge = gamma_gg + gamma_WW + gamma_BB

    # Top quark reference (even if EW-broken mass m_t = 173 GeV were inserted)
    m_t = 173.0
    gamma_tt_ref = (3.0 / (48.0 * math.pi)) * (m_t**2 * m_phi_GeV / M_P**2)

    gamma_tot = gamma_HH + gamma_gauge
    return {
        "gamma_HH_GeV": gamma_HH,
        "gamma_gg_GeV": gamma_gg,
        "gamma_WW_GeV": gamma_WW,
        "gamma_BB_GeV": gamma_BB,
        "gamma_gauge_GeV": gamma_gauge,
        "gamma_tt_broken_ref_GeV": gamma_tt_ref,
        "gamma_fakeon_GeV": 0.0,
        "gamma_tot_GeV": gamma_tot,
        "BR_HH": gamma_HH / gamma_tot,
        "BR_gauge": gamma_gauge / gamma_tot,
        "couplings_at_half_mphi": gc,
    }


def compute_T_reh(gamma_tot_GeV, g_star=G_STAR_REH, convention="Gamma_eq_H"):
    """
    Reheating temperature from instant-reheating / decay condition:
      - If Gamma = H_reh:   T_reh = (90 / (pi^2 g_*))^{1/4} * sqrt(Gamma * M_P)
      - If Gamma = 3 H_reh: T_reh = (90 / (pi^2 g_*))^{1/4} * sqrt(Gamma * M_P / 3)
    """
    c = (90.0 / (math.pi**2 * g_star))**0.25
    factor = 1.0 if convention == "Gamma_eq_H" else 1.0 / math.sqrt(3.0)
    return c * factor * math.sqrt(gamma_tot_GeV * M_P)


def exact_N_star_from_reheating(H_star_GeV, rho_end_GeV4, T_reh_GeV, w_reh=0.0, g_star=G_STAR_REH):
    """
    Exact e-folding matching equation for pivot scale k_* = a_* H_*:
        k_* / (a_0 T_0) = (a_* / a_end) * (a_end / a_reh) * (a_reh / a_0) * (H_* / T_0)
    Using entropy conservation g_{*,s}(T_reh) a_reh^3 T_reh^3 = g_{*,s0} a_0^3 T_0^3:
        N_* = -ln(k_* / (a_0 T_0)) + ln(H_* / T_reh) - (1/3) ln(g_{*,s,reh}/g_{*,s0})
              - (1 / (3(1 + w_reh))) * ln(rho_end / rho_reh)
    (with a_0 = 1).
    """
    rho_reh_GeV4 = (math.pi**2 / 30.0) * g_star * T_reh_GeV**4
    N_star = (
        -math.log(K_STAR_GEV / T0_GEV)
        + math.log(H_star_GeV / T_reh_GeV)
        - (1.0 / 3.0) * math.log(g_star / G_STAR_S_0)
        - (1.0 / (3.0 * (1.0 + w_reh))) * math.log(rho_end_GeV4 / rho_reh_GeV4)
    )
    return N_star


def solve_self_consistent_reheating(bg, xi_H, convention="Gamma_eq_H"):
    """Fixed-point solution for N_*(xi_H) and T_reh(xi_H)."""
    def residual(N_try):
        bg_pt = eval_background_at_Nstar(bg, N_try)
        widths = scalaron_decay_widths(bg_pt["m_phi_GeV"], xi_H)
        T_reh = compute_T_reh(widths["gamma_tot_GeV"], convention=convention)
        rho_end_GeV4 = bg["rho_end_over_m2"] * bg_pt["m_phi_GeV"]**2 * M_P**2
        N_calc = exact_N_star_from_reheating(bg_pt["H_star_GeV"], rho_end_GeV4, T_reh, w_reh=0.0)
        return N_try - N_calc

    N_sol = brentq(residual, 40.0, 65.0, xtol=1e-6)
    bg_pt = eval_background_at_Nstar(bg, N_sol)
    widths = scalaron_decay_widths(bg_pt["m_phi_GeV"], xi_H)
    T_reh = compute_T_reh(widths["gamma_tot_GeV"], convention=convention)
    T_reh_3H = compute_T_reh(widths["gamma_tot_GeV"], convention="Gamma_eq_3H")

    # Starobinsky observables at self-consistent N_* (for representative xi_F = 1.0 and pure Starobinsky)
    obs_inf = fqg_observables(bg_pt, 1e6)
    obs_071 = fqg_observables(bg_pt, 0.71)
    obs_100 = fqg_observables(bg_pt, 1.0)

    n_s = obs_inf["n_s_NLO"]
    tension_planck = (n_s - PLANCK18_NS[0]) / PLANCK18_NS[1]
    tension_pact = (n_s - P_ACT_DR6_NS[0]) / P_ACT_DR6_NS[1]
    tension_pact_lb = (n_s - P_ACT_LB_NS[0]) / P_ACT_LB_NS[1]

    # Also compute N_* under Gamma = 3 H_reh convention
    rho_end_GeV4 = bg["rho_end_over_m2"] * bg_pt["m_phi_GeV"]**2 * M_P**2
    N_reh_3H = exact_N_star_from_reheating(bg_pt["H_star_GeV"], rho_end_GeV4, T_reh_3H, w_reh=0.0)

    return {
        "xi_H": xi_H,
        "m_phi_GeV": bg_pt["m_phi_GeV"],
        "H_star_GeV": bg_pt["H_star_GeV"],
        "gamma_HH_GeV": widths["gamma_HH_GeV"],
        "gamma_gauge_GeV": widths["gamma_gauge_GeV"],
        "gamma_tot_GeV": widths["gamma_tot_GeV"],
        "BR_HH": widths["BR_HH"],
        "BR_gauge": widths["BR_gauge"],
        "T_reh_GeV_H": T_reh,
        "T_reh_GeV_3H": T_reh_3H,
        "N_star_H": N_sol,
        "N_star_3H": N_reh_3H,
        "n_s_NLO": n_s,
        "n_s_LO": obs_inf["n_s_LO"],
        "r_Star": obs_inf["r_NLO"],
        "r_xi1.0": obs_100["r_NLO"],
        "r_xi0.71": obs_071["r_NLO"],
        "tension_Planck18_sigma": tension_planck,
        "tension_PACT_DR6_sigma": tension_pact,
        "tension_PACT_LB_sigma": tension_pact_lb,
    }


def run_task3(bg):
    xi_H_list = [-10.0, 0.0, 1.0 / 6.0, 1.0, 10.0]
    rows = [solve_self_consistent_reheating(bg, xh, convention="Gamma_eq_H") for xh in xi_H_list]

    csv_path = os.path.join(OUT_DIR, "task3_reheating.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows


# =============================================================================
# 6. Main Driver
# =============================================================================
def main():
    bg, t1_rows, t1_exp = run_task1()
    t2_rows = run_task2(bg)
    t3_rows = run_task3(bg)

    summary = {
        "task1_tensor_consistency": {
            "background_end_phi_over_MP": bg["phi_end"],
            "background_rho_end_over_mphi2_MP2": bg["rho_end_over_m2"],
            "rows_N55": [r for r in t1_rows if r["N_star"] == 55.0],
            "experimental_sensitivity_N55": t1_exp,
        },
        "task2_non_gaussianity": {
            "bounds": FNL_BOUNDS,
            "rows": t2_rows,
        },
        "task3_reheating": {
            "external_ns_benchmarks": {
                "Planck18": PLANCK18_NS,
                "P-ACT_DR6": P_ACT_DR6_NS,
                "P-ACT-LB": P_ACT_LB_NS,
            },
            "rows": t3_rows,
        },
    }

    json_path = os.path.join(OUT_DIR, "fqg_wave30_a8_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== TASK 1: TENSOR TILT & CONSISTENCY RATIO (N_* = 55) ===")
    print(f"{'xi_F':>6} {'H/m_chi':>8} {'f_T':>7} {'r_NLO':>10} {'n_T_NLO':>11} {'R_LO':>7} {'R_NLO':>9} {'dR_from_Star':>13}")
    for r in summary["task1_tensor_consistency"]["rows_N55"]:
        print(f"{r['xi_F']:6.2f} {r['H_over_mchi']:8.4f} {r['f_T']:7.4f} {r['r_NLO']:10.6f} {r['n_T_NLO']:11.7f} {r['R_cons_LO']:7.4f} {r['R_cons_NLO']:9.6f} {r['delta_R_from_Star']:13.3e}")

    print("\n=== TASK 1: EXPERIMENTAL SENSITIVITY (N_* = 55) ===")
    for exp, d in t1_exp.items():
        print(f"{exp:9s}: sigma_nT={d['sigma_nT']:.3f} | SNR(n_T, xi=0.71)={d['nT_SNR_xi0.71']:.4f} | SNR(R_cons-1, xi=0.71)={d['Rcons_dev_SNR_xi0.71']:.5f}")

    print("\n=== TASK 2: NON-GAUSSIANITY (N_* = 55) ===")
    print(f"{'H/m_chi':>7} {'xi_F':>6} {'df_eq_FQG':>11} {'f_eq_tot':>10} {'df_or_FQG':>11} {'A_cc_unit':>10} {'tss_sq_FQG':>10} {'tss_eq_d%':>9}")
    for r in t2_rows:
        print(f"{r['H_over_mchi']:7.2f} {r['xi_F_equiv']:6.2f} {r['delta_f_NL_equil_FQG']:11.3e} {r['f_NL_equil_total']:10.5f} {r['delta_f_NL_ortho_FQG']:11.3e} {r['A_cc_unitary_ref']:10.3e} {r['tss_squeezed_FQG']:10.5f} {100*r['tss_equil_rel_shift_frac']:8.2f}%")

    print("\n=== TASK 3: EXACT PERTURBATIVE REHEATING (FQG + SM) ===")
    print(f"{'xi_H':>6} {'Gamma_tot[GeV]':>15} {'BR_HH':>7} {'T_reh[GeV]':>12} {'N_*':>6} {'n_s_NLO':>8} {'r(xi=1)':>8} {'P18(s)':>7} {'PACT(s)':>8} {'PLB(s)':>7}")
    for r in t3_rows:
        print(f"{r['xi_H']:6.3f} {r['gamma_tot_GeV']:15.4e} {r['BR_HH']:7.4f} {r['T_reh_GeV_H']:12.3e} {r['N_star_H']:6.2f} {r['n_s_NLO']:8.5f} {r['r_xi1.0']:8.5f} {r['tension_Planck18_sigma']:7.2f} {r['tension_PACT_DR6_sigma']:8.2f} {r['tension_PACT_LB_sigma']:7.2f}")

    print(f"\nSaved JSON and CSV outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
