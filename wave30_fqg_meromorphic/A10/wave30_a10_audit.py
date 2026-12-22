#!/usr/bin/env python3
"""
Wave 30 Track A10: Ruthless Adversarial Peer Review Audit of the Pivot to
Meromorphic Fakeon Quadratic Gravity (FQG).

Outputs:
  - /working_dir/c_0c580b60e0e7c2a3/audit_summary.json
  - /working_dir/c_0c580b60e0e7c2a3/originality_inventory.csv
  - /working_dir/c_0c580b60e0e7c2a3/observational_degeneracy.csv
  - /working_dir/c_0c580b60e0e7c2a3/rg_flow_trace.csv
"""

import csv
import json
import math
import os
from typing import Dict, List, Tuple

OUT_DIR = "/working_dir/c_0c580b60e0e7c2a3"

# Physical constants (natural units where hbar = c = 1, energy in GeV)
M_PL_REDUCED = 2.435e18       # GeV (reduced Planck mass 1/sqrt(8*pi*G))
M_PL_FULL = 1.2209e19         # GeV (1/sqrt(G))
HBAR_GEV_S = 6.582119569e-25  # GeV * s
HBAR_C_GEV_M = 1.973269804e-16  # GeV * m
L_PL_M = 1.616255e-35         # m
M_SUN_G = 1.98847e33          # g
GEV_TO_G = 1.78266192e-24     # g/GeV

# Wave 30 / Prompt benchmark parameters
M_PHI = 3.16e13               # GeV (scalaron mass)
MU_INST = 5.46e10             # GeV (SM EW vacuum instability scale)
R_STAR_BENCH = 0.0036         # Starobinsky benchmark tensor-to-scalar ratio
R_OBS_TEST = 0.0013           # Hypothetical LiteBIRD measurement


def pillar_1_originality_audit() -> Tuple[Dict, List[Dict]]:
    """
    Equation-by-equation and prediction-by-prediction inventory comparing
    Meromorphic FQG (k_eff = 2) against published Anselmi & Piva (2017-2024)
    and Salvio & Strumia (2014-2018).
    """
    inventory = [
        {
            "id": "EQ-01",
            "item": "Local quadratic gravity action S = int d^4x sqrt(-g) [-(1/2k^2)R + alpha_R R^2 - (1/(2*lambda_C)) C^2]",
            "category": "Action",
            "published_source": "Stelle (1977); Salvio-Strumia (2014); Anselmi (2017)",
            "icsf_htn_unique": False,
            "notes": "Standard renormalizable 4-derivative gravity action; k_eff=2 matches local derivative order exactly."
        },
        {
            "id": "EQ-02",
            "item": "Decomposition into massless graviton + scalaron phi (m_phi) + spin-2 Weyl ghost chi_{mu nu} (m_chi)",
            "category": "Spectrum",
            "published_source": "Stelle (1977); Salvio-Strumia (2014)",
            "icsf_htn_unique": False,
            "notes": "Exact tree-level mass-eigenstate decomposition; zero modification from causal sets."
        },
        {
            "id": "EQ-03",
            "item": "Fakeon average analytic continuation prescription A_f = 1/2 (A_+ + A_-) for spin-2 pole",
            "category": "Quantization",
            "published_source": "Anselmi & Piva (2017, 2018); Anselmi (2018)",
            "icsf_htn_unique": False,
            "notes": "Defines the meromorphic/fakeon projection eliminating chi_{mu nu} from asymptotic spectrum."
        },
        {
            "id": "EQ-04",
            "item": "Perturbative optical theorem & unitarity of projected S-matrix S^dagger S = 1",
            "category": "Unitarity",
            "published_source": "Anselmi (2017, 2018) JHEP",
            "icsf_htn_unique": False,
            "notes": "Proven perturbatively using diagram-by-diagram threshold cuts in Anselmi (2017-2021)."
        },
        {
            "id": "EQ-05",
            "item": "Microcausality violation scale tau_chi ~ 1/m_chi",
            "category": "Causality",
            "published_source": "Anselmi & Piva (2018); Anselmi (2020)",
            "icsf_htn_unique": False,
            "notes": "Generic consequence of Lee-Wick/fakeon contour."
        },
        {
            "id": "EQ-06",
            "item": "1-loop RG beta functions for f_2^2 (asymptotically free) and f_0^2 (positive self-term)",
            "category": "RG Flow",
            "published_source": "Avramidi-Barvinsky (1985); Salvio-Strumia (2014)",
            "icsf_htn_unique": False,
            "notes": "Exact same matter+gravity 1-loop coefficients."
        },
        {
            "id": "EQ-07",
            "item": "Cosmological perturbation suppression P_T / P_T^{GR} = (1 + 2 H^2 / m_chi^2)^{-1}",
            "category": "Inflation",
            "published_source": "Anselmi (2020) 'Cosmic inflation with fakeons' JCAP",
            "icsf_htn_unique": False,
            "notes": "Directly yields r = r_Star / (1 + m_phi^2 / (2 m_chi^2)) < 0.0036."
        },
        {
            "id": "EQ-08",
            "item": "Inflationary consistency lower bound on fakeon mass m_chi >= (1/4 to 1/2) m_phi",
            "category": "Inflation",
            "published_source": "Anselmi (2020); Anselmi, Bianchi & Piva (2020)",
            "icsf_htn_unique": False,
            "notes": "Already derived in Anselmi's inflationary fakeon papers."
        },
        {
            "id": "EQ-09",
            "item": "UV-finiteness / renormalizability power counting (superficial degree omega <= 4)",
            "category": "UV Structure",
            "published_source": "Stelle (1977); Anselmi (2017)",
            "icsf_htn_unique": False,
            "notes": "Direct consequence of 1/p^4 graviton propagator."
        },
        {
            "id": "EQ-10",
            "item": "Classical GR Einstein-Hilbert limit at E << m_chi, m_phi",
            "category": "IR Limit",
            "published_source": "Stelle (1977); Anselmi & Piva (2018)",
            "icsf_htn_unique": False,
            "notes": "Standard decoupling of massive spin-2 and spin-0 states."
        },
        {
            "id": "EQ-11",
            "item": "SM EW vacuum instability tension (m_phi vs mu_inst ~ 5e10 GeV)",
            "category": "SM Coupling",
            "published_source": "Salvio-Strumia (2014); Espinosa et al. (2015)",
            "icsf_htn_unique": False,
            "notes": "Well-known tension of high-scale R^2 inflation with pure SM."
        },
        {
            "id": "EQ-12",
            "item": "Qualitative label 'Meromorphic FQG' / Wave 29 falsification of BD4 causal-set EFT",
            "category": "Framing/Path",
            "published_source": "User Wave 29/30 program (novel negative result only)",
            "icsf_htn_unique": True,
            "notes": "The only unique element is the negative exclusion of BD4/SJ-HTN; it adds ZERO new equations to FQG itself."
        },
    ]

    total_items = len(inventory)
    physics_eqs = [x for x in inventory if x["category"] != "Framing/Path"]
    unique_total = sum(1 for x in inventory if x["icsf_htn_unique"])
    unique_physics = sum(1 for x in physics_eqs if x["icsf_htn_unique"])

    summary = {
        "total_items_audited": total_items,
        "physics_equations_and_predictions": len(physics_eqs),
        "unique_to_icsf_htn_total": unique_total,
        "unique_to_icsf_htn_physics": unique_physics,
        "unique_fraction_total_pct": round(100.0 * unique_total / total_items, 2),
        "unique_fraction_physics_pct": round(100.0 * unique_physics / len(physics_eqs), 2),
        "published_overlap_physics_pct": round(100.0 * (len(physics_eqs) - unique_physics) / len(physics_eqs), 2),
        "verdict": "FAIL",
        "key_finding": (
            "0.0% of the mathematical equations, quantization prescriptions, or observable predictions "
            "of Meromorphic FQG (k_eff=2) are original to ICSF-HTN. 11/11 physics items (100.0%) are "
            "already published in Stelle (1977), Avramidi-Barvinsky (1985), Salvio-Strumia (2014-2018), "
            "and Anselmi & Piva (2017-2024). Only the negative path exclusion (Wave 29 falsification of "
            "BD4 causal-set EFT) is program-specific."
        ),
    }
    return summary, inventory


def pillar_2_nonperturbative_breakdown() -> Dict:
    """
    Quantify curved-space, horizon, microcausality, and non-perturbative
    breakdown scales for FQG matched to r = 0.0013 < r_Star = 0.0036.
    """
    # Starobinsky e-folds implied by r_Star = 12 / N^2
    N_efolds = math.sqrt(12.0 / R_STAR_BENCH)
    # Slow-roll Hubble scale during Starobinsky inflation: H_inf ~ (m_phi / 2) * sqrt(1 - 1/(2N))
    H_inf = 0.5 * M_PHI * math.sqrt(1.0 - 0.5 / N_efolds)

    # Anselmi (2020) tensor suppression: r / r_Star = 1 / (1 + 2 H_inf^2 / m_chi^2)
    suppression_factor = R_STAR_BENCH / R_OBS_TEST
    x_ratio = suppression_factor - 1.0  # 2 H_inf^2 / m_chi^2
    m_chi = H_inf * math.sqrt(2.0 / x_ratio)
    m_chi_over_m_phi = m_chi / M_PHI

    # Ricci scalar during inflation (de Sitter approximation R ~ 12 H^2)
    R_inf = 12.0 * H_inf**2
    R_inf_over_m_chi_sq = R_inf / m_chi**2
    sqrt_R_over_m_chi = math.sqrt(R_inf_over_m_chi_sq)
    H_over_m_chi = H_inf / m_chi

    # Microcausality violation scales
    tau_chi_s = HBAR_GEV_S / m_chi
    l_chi_m = HBAR_C_GEV_M / m_chi
    l_chi_over_l_pl = l_chi_m / L_PL_M

    # Schwarzschild BH horizon breakdown: Kretschmann scalar K(r_s) = 12 / r_s^4 = 3 / (4 (G M)^4)
    # Set K(r_s)^{1/4} = m_chi => r_s = 12^{1/4} / m_chi => M = 12^{1/4} M_Pl_full^2 / (2 m_chi)
    r_s_crit_gev_inv = (12.0 ** 0.25) / m_chi
    r_s_crit_m = r_s_crit_gev_inv * HBAR_C_GEV_M
    M_bh_crit_gev = 0.5 * r_s_crit_gev_inv * (M_PL_FULL ** 2)
    M_bh_crit_g = M_bh_crit_gev * GEV_TO_G
    M_bh_crit_msun = M_bh_crit_g / M_SUN_G

    # Curvature breakdown for a solar-mass BH (K^{1/4} / m_chi)
    M_sun_gev = M_SUN_G / GEV_TO_G
    r_s_sun_gev_inv = 2.0 * M_sun_gev / (M_PL_FULL ** 2)
    K_sun_fourth_gev = (12.0 ** 0.25) / r_s_sun_gev_inv

    # Structural obstructions (qualitative + quantitative count)
    return {
        "N_efolds_for_r_Star_0.0036": round(N_efolds, 2),
        "H_inf_GeV": H_inf,
        "m_phi_GeV": M_PHI,
        "m_chi_required_for_r_0.0013_GeV": m_chi,
        "m_chi_over_m_phi": round(m_chi_over_m_phi, 4),
        "R_inf_over_m_chi_sq": round(R_inf_over_m_chi_sq, 3),
        "sqrt_R_inf_over_m_chi": round(sqrt_R_over_m_chi, 3),
        "H_inf_over_m_chi": round(H_over_m_chi, 3),
        "microcausality_tau_chi_s": tau_chi_s,
        "microcausality_l_chi_m": l_chi_m,
        "microcausality_l_chi_over_l_pl": round(l_chi_over_l_pl, 1),
        "bh_horizon_breakdown_M_crit_g": M_bh_crit_g,
        "bh_horizon_breakdown_M_crit_Msun": M_bh_crit_msun,
        "bh_horizon_breakdown_r_s_crit_m": r_s_crit_m,
        "solar_mass_bh_K_fourth_GeV": K_sun_fourth_gev,
        "solar_mass_bh_K_fourth_over_m_chi": K_sun_fourth_gev / m_chi,
        "hilbert_space_exists": False,
        "hamiltonian_bounded_below": False,
        "nonperturbative_instanton_definition_exists": False,
        "verdict": "FAIL",
        "key_finding": (
            f"At the r = 0.0013 benchmark, the required spin-2 fakeon mass is m_chi = {m_chi:.3e} GeV "
            f"(m_chi/m_phi = {m_chi_over_m_phi:.3f}). Consequently, during inflation R ~ 12 H^2 = "
            f"{R_inf_over_m_chi_sq:.2f} m_chi^2 (sqrt(R)/m_chi = {sqrt_R_over_m_chi:.2f}), directly "
            f"inside the strong-curvature regime where the flat-space perturbative fakeon prescription "
            f"has no proven non-perturbative completion. Microcausality breaks at l_chi ~ "
            f"{l_chi_over_l_pl:.0f} l_Pl ({tau_chi_s:.2e} s). For BH horizons, K^{{1/4}} >= m_chi for "
            f"primordial BHs with M <= {M_bh_crit_g:.2e} g (r_s <= {r_s_crit_m:.2e} m)."
        ),
    }


def pillar_3_rg_sm_positivity(m_chi: float) -> Tuple[Dict, List[Dict]]:
    """
    1-loop RG flow of quadratic gravity couplings (Salvio & Strumia 2014),
    SM EW vacuum instability check, and gravitational positivity-bound violation.
    """
    # Action convention (Salvio-Strumia 2014):
    # S = int sqrt(-g) [ -M_Pl^2/2 R + (1/(2 f_2^2))(R_munu^2 - 1/3 R^2) - (1/(6 f_0^2)) R^2 ]
    # Mapping to prompt parameters:
    # alpha_R = 1 / (6 f_0^2) = M_Pl^2 / (12 m_phi^2)  =>  f_0^2 = 2 m_phi^2 / M_Pl^2
    # m_chi^2 = f_2^2 M_Pl^2 / 2  =>  f_2^2 = 2 m_chi^2 / M_Pl^2
    alpha_R_star = (M_PL_REDUCED ** 2) / (12.0 * M_PHI ** 2)
    f0_sq_init = 2.0 * (M_PHI ** 2) / (M_PL_REDUCED ** 2)
    f2_sq_init = 2.0 * (m_chi ** 2) / (M_PL_REDUCED ** 2)
    lambda_C_init = 2.0 * f2_sq_init  # since (1/(2 f_2^2)) (C^2/2) = (1/(4 f_2^2)) C^2 = (1/(2 lambda_C)) C^2

    # 1-loop beta functions with SM field content: N_s = 4, N_f = 45, N_v = 12
    # (4 pi)^2 df2^2/dt = - c2 f2^4
    # (4 pi)^2 df0^2/dt = (5/3) f2^4 + 5 f2^2 f0^2 + (5/6) f0^4 + (1/12) f0^4 * sum_s (1 + 6 xi_s)^2
    N_s, N_f, N_v = 4, 45, 12
    c2_pure = 133.0 / 10.0
    c2_sm = c2_pure + N_s / 60.0 + N_f / 20.0 + N_v / 5.0
    sixteen_pi_sq = (4.0 * math.pi) ** 2

    def integrate_rg(f0_sq_0: float, f2_sq_0: float, xi_h: float, t_max: float = 1e12, dt_base: float = 1.0):
        """
        Simple adaptive-step RK4 in t = ln(mu / mu_0) to find Landau pole or asymptotic behavior.
        """
        t = 0.0
        f0 = f0_sq_0
        f2 = f2_sq_0
        xi_term = (1.0 / 12.0) * 4.0 * (1.0 + 6.0 * xi_h) ** 2  # 4 real Higgs dof

        def derivs(y0, y2):
            df2 = -c2_sm * (y2 ** 2) / sixteen_pi_sq
            df0 = ((5.0 / 3.0) * (y2 ** 2) + 5.0 * y2 * y0 + ((5.0 / 6.0) + xi_term) * (y0 ** 2)) / sixteen_pi_sq
            return df0, df2

        trace = []
        landau_t = None
        step = 0
        while t < t_max and step < 20000:
            if step % 200 == 0 or t < 50:
                trace.append({"t": t, "log10_mu_GeV": math.log10(M_PHI) + t / math.log(10.0), "f0_sq": f0, "f2_sq": f2})
            # Adaptive step so fractional change is small
            d0, d2 = derivs(f0, f2)
            rate = max(abs(d0) / max(abs(f0), 1e-30), abs(d2) / max(abs(f2), 1e-30), 1e-30)
            dt = min(0.05 / rate, max(dt_base, t * 0.05))
            if t + dt > t_max:
                dt = t_max - t
            k1_0, k1_2 = derivs(f0, f2)
            k2_0, k2_2 = derivs(f0 + 0.5 * dt * k1_0, f2 + 0.5 * dt * k1_2)
            k3_0, k3_2 = derivs(f0 + 0.5 * dt * k2_0, f2 + 0.5 * dt * k2_2)
            k4_0, k4_2 = derivs(f0 + dt * k3_0, f2 + dt * k3_2)
            f0_next = f0 + (dt / 6.0) * (k1_0 + 2 * k2_0 + 2 * k3_0 + k4_0)
            f2_next = f2 + (dt / 6.0) * (k1_2 + 2 * k2_2 + 2 * k3_2 + k4_2)
            t += dt
            if f0_next > 16.0 * math.pi ** 2 or not math.isfinite(f0_next):
                landau_t = t
                break
            f0, f2 = f0_next, f2_next
            step += 1
        return landau_t, trace

    # Case A: Minimal Starobinsky benchmark (xi_H = 0, tiny f0^2 ~ 3.4e-10)
    t_lp_star, trace_star = integrate_rg(f0_sq_init, f2_sq_init, xi_h=0.0, t_max=5e12)
    # Case B: Stabilized Higgs (xi_H = 0.1, tiny f0^2 ~ 3.4e-10)
    t_lp_xi01, _ = integrate_rg(f0_sq_init, f2_sq_init, xi_h=0.1, t_max=5e12)
    # Case C: O(1) coupling regime (f0^2 = 1.0, f2^2 = 1.0, xi_H = 0)
    t_lp_o1, _ = integrate_rg(1.0, 1.0, xi_h=0.0, t_max=500.0, dt_base=0.1)

    # Pure f0^2 analytic Landau pole estimate: t_LP = (4 pi)^2 / ( (5/6 + xi_term) * f0_sq_0 )
    t_lp_analytic_star = sixteen_pi_sq / ((5.0 / 6.0 + 4.0 / 12.0) * f0_sq_init)
    t_lp_analytic_o1 = sixteen_pi_sq / ((5.0 / 6.0 + 4.0 / 12.0) * 1.0)

    # SM EW vacuum instability comparison
    H_inf = 0.5 * M_PHI * math.sqrt(1.0 - 0.5 / math.sqrt(12.0 / R_STAR_BENCH))
    delta_h_rms = H_inf / (2.0 * math.pi)
    # Rough bound on non-minimal coupling xi_H to prevent de Sitter fluctuations from destabilizing Higgs:
    # m_{H,eff}^2 = 12 xi_H H^2 >= (few) * H^2 => xi_H >= 0.05 to 0.1 (Herranen et al. 2014)
    xi_h_min_stability = 0.05

    # Tree-level gravitational positivity bound diagnostic:
    # In forward 2->2 scalar scattering via graviton + spin-2 fakeon:
    # M(s, t) ~ -G s^2 / t + G s^2 / (t - m_chi^2)
    # Regular part (after subtracting GR t-channel pole) at t -> 0:
    # Wait: the massive spin-2 exchange in t-channel contributes -1/m_chi^2 * s^2 (opposite sign to standard unitary massive spin-2!)
    # Express ratio to unitary spin-2 bound: -1.0 (strictly negative residue => violation of standard positivity sign).
    positivity_c2_sign_unitary = +1.0
    positivity_c2_sign_fakeon = -1.0

    # Save a compact subset of RG trace
    rg_trace_out = []
    for row in trace_star:
        if row["log10_mu_GeV"] <= 1e12:
            rg_trace_out.append(row)

    summary = {
        "alpha_R_starobinsky": alpha_R_star,
        "f0_sq_init_at_m_phi": f0_sq_init,
        "f2_sq_init_at_m_phi": f2_sq_init,
        "lambda_C_init_at_m_phi": lambda_C_init,
        "c2_1loop_pure_gravity": c2_pure,
        "c2_1loop_with_SM": round(c2_sm, 4),
        "landau_pole_t_star_xi0_numeric": t_lp_star,
        "landau_pole_log10_mu_star_xi0": (math.log10(M_PHI) + t_lp_star / math.log(10.0)) if t_lp_star else None,
        "landau_pole_t_star_xi0_analytic_f0_only": t_lp_analytic_star,
        "landau_pole_t_star_xi0.1_numeric": t_lp_xi01,
        "landau_pole_t_O1_numeric": t_lp_o1,
        "landau_pole_log10_mu_O1": (math.log10(M_PHI) + t_lp_o1 / math.log(10.0)) if t_lp_o1 else None,
        "landau_pole_t_O1_analytic_f0_only": t_lp_analytic_o1,
        "m_phi_over_mu_inst": round(M_PHI / MU_INST, 2),
        "log10_m_phi_over_mu_inst": round(math.log10(M_PHI / MU_INST), 3),
        "H_inf_over_mu_inst": round(H_inf / MU_INST, 2),
        "de_sitter_higgs_rms_GeV": delta_h_rms,
        "de_sitter_higgs_rms_over_mu_inst": round(delta_h_rms / MU_INST, 2),
        "xi_H_min_for_stability_approx": xi_h_min_stability,
        "positivity_bound_c2_sign_unitary_spin2": positivity_c2_sign_unitary,
        "positivity_bound_c2_sign_fakeon_spin2": positivity_c2_sign_fakeon,
        "verdict": "PARTIAL",
        "key_finding": (
            f"Crucial correction to naive Landau-pole fear: at the Starobinsky benchmark "
            f"(alpha_R = {alpha_R_star:.3e}, f_0^2 = {f0_sq_init:.3e}, f_2^2 = {f2_sq_init:.3e}), "
            f"the 1-loop Landau pole of f_0^2 is exponentially super-Planckian "
            f"(t_LP ~ {t_lp_analytic_star:.2e}, log10(mu_LP/GeV) >> 10^10), NOT at the Planck scale! "
            f"Only for O(1) couplings does f_0^2 hit a Landau pole near t_LP ~ {t_lp_o1:.1f} "
            f"(mu_LP ~ 10^{math.log10(M_PHI) + t_lp_o1 / math.log(10.0):.1f} GeV if starting at m_phi). "
            f"However, TWO fatal/severe SM & EFT issues remain: (1) EW vacuum instability is severe "
            f"(m_phi / mu_inst = {M_PHI/MU_INST:.1f}, Higgs dS fluctuation H_inf/(2pi) = {delta_h_rms:.2e} GeV "
            f"= {delta_h_rms/MU_INST:.1f} * mu_inst), forcing an extra non-minimal coupling xi_H >= {xi_h_min_stability} "
            f"or extra BSM singlet; (2) the spin-2 fakeon's negative residue violates standard "
            f"Lorentz-invariant unitary gravitational positivity bounds (wrong sign for forward s^2 coefficient)."
        ),
    }
    return summary, rg_trace_out


def pillar_4_observational_degeneracy(m_chi: float) -> Tuple[Dict, List[Dict]]:
    """
    Compare FQG (r = 0.0013) against alpha-attractors, hilltop inflation, and
    Starobinsky inflation across n_s, r, alpha_s, n_T, n_T / (-r/8).
    """
    N = math.sqrt(12.0 / R_STAR_BENCH)  # ~57.735
    # Slow-roll epsilon for Starobinsky: eps = 3 / (4 N^2)
    eps_star = 3.0 / (4.0 * N ** 2)
    eta_star = -1.0 / N
    ns_star = 1.0 - 2.0 / N
    alpha_s_star = -2.0 / (N ** 2)

    # FQG:
    # P_T = P_T^{GR} / (1 + x), x = 2 H^2 / m_chi^2
    H_inf = 0.5 * M_PHI * math.sqrt(1.0 - 0.5 / N)
    x = 2.0 * (H_inf ** 2) / (m_chi ** 2)
    r_fqg = 16.0 * eps_star / (1.0 + x)
    # Leading-order tensor tilt in FQG:
    # d(ln P_T)/d(ln k) = -2 eps - (1/(1+x)) * (dx/dln k)
    # Since dx/dln k = x * d(ln H^2)/d(ln k) = -2 eps x:
    nT_fqg = -2.0 * eps_star + (2.0 * eps_star * x) / (1.0 + x)
    # Check: nT_fqg == -2 eps_star / (1+x) == -r_fqg / 8!
    consistency_ratio_fqg = nT_fqg / (-r_fqg / 8.0)

    # Second-order running of tensor tilt (difference signal?):
    # alpha_T = d(n_T)/d(ln k)
    # In alpha-attractor: n_T = -r/8 = -3 alpha / (2 N^2), dN/dln k = -1 => alpha_T = -3 alpha / N^3 = -r / (4 N)
    # In FQG: d(eps)/d(ln k) = 2 eps / N (approx), dx/dln k = -2 eps x
    alpha_T_attractor = -r_fqg / (4.0 * N)
    deps_dlnk = 3.0 / (2.0 * N ** 3)  # d(3/(4N^2))/d(-N) = 3/(2N^3)
    dx_dlnk = -2.0 * eps_star * x
    alpha_T_fqg = -2.0 * (deps_dlnk * (1.0 + x) - eps_star * dx_dlnk) / ((1.0 + x) ** 2)

    # Alpha-attractor matching r = 0.0013 at same N:
    alpha_val = R_OBS_TEST * (N ** 2) / 12.0
    ns_attractor = 1.0 - 2.0 / N
    alpha_s_attractor = -2.0 / (N ** 2)
    nT_attractor = -R_OBS_TEST / 8.0

    # Hilltop inflation (p = 4): V = V0 (1 - (phi/mu)^4)
    # Standard small-field approx: n_s = 1 - 3/N (for p=4), r ~ 8 p^2 (mu/M_Pl)^{2p/(p-2)} ...
    # Use p=4 exact small-field N ~ (mu^2)/(8 M_Pl^2) * (M_Pl/phi)^2 => r = 16 eps = 2^7 (mu/M_Pl)^4 / (2 N)^3?
    # Clean formula: for p=4, eps = (8 / N^3) * (mu/M_Pl)^4? Let's verify:
    # V'/V = -4 phi^3/mu^4, V''/V = -12 phi^2/mu^4
    # N = int_{phi_end}^{phi} V/(V' M_Pl^2) dphi = (mu^4 / (8 M_Pl^2)) * (1/phi^2)
    # => phi^2 / mu^2 = mu^2 / (8 N M_Pl^2)
    # => eps = (M_Pl^2/2) (V'/V)^2 = 8 (M_Pl/mu)^2 (phi/mu)^6 = 8 (M_Pl/mu)^2 (mu^2 / (8 N M_Pl^2))^3 = (mu/M_Pl)^4 / (64 N^3)
    # => r = 16 eps = (mu/M_Pl)^4 / (4 N^3)
    mu_hilltop_p4 = (R_OBS_TEST * 4.0 * (N ** 3)) ** 0.25  # in units of M_Pl_reduced
    ns_hilltop_p4 = 1.0 - 3.0 / N  # note: 0.948 for N=57.7 (requires p>=6 or N~80 to hit 0.965)
    nT_hilltop_p4 = -R_OBS_TEST / 8.0

    # Non-minimal Higgs + R^2 admixture (schematic interpolated benchmark)
    ns_higgs_r2 = 1.0 - 2.0 / N
    nT_higgs_r2 = -R_OBS_TEST / 8.0

    models = [
        {
            "model": "Starobinsky R+R^2 (GR)",
            "key_param": f"alpha_R = {(M_PL_REDUCED**2)/(12*M_PHI**2):.2e}",
            "N_efolds": round(N, 2),
            "r": R_STAR_BENCH,
            "n_s": round(ns_star, 5),
            "alpha_s": round(alpha_s_star, 6),
            "n_T": round(-R_STAR_BENCH / 8.0, 6),
            "n_T_over_minus_r_over_8": 1.0,
            "alpha_T": round(-R_STAR_BENCH / (4.0 * N), 8),
            "distinguishable_by_LiteBIRD": "Excluded if r=0.0013 (sigma_r ~ 0.001)",
        },
        {
            "model": "Meromorphic FQG (k_eff=2)",
            "key_param": f"m_chi = {m_chi:.2e} GeV (m_chi/m_phi={m_chi/M_PHI:.3f})",
            "N_efolds": round(N, 2),
            "r": round(r_fqg, 6),
            "n_s": round(ns_star, 5),
            "alpha_s": round(alpha_s_star, 6),
            "n_T": round(nT_fqg, 6),
            "n_T_over_minus_r_over_8": round(consistency_ratio_fqg, 6),
            "alpha_T": round(alpha_T_fqg, 8),
            "distinguishable_by_LiteBIRD": "NO — exact (r, n_s, alpha_s, n_T) degeneracy with alpha-attractor",
        },
        {
            "model": "T/E-model alpha-attractor",
            "key_param": f"alpha = {alpha_val:.3f}",
            "N_efolds": round(N, 2),
            "r": R_OBS_TEST,
            "n_s": round(ns_attractor, 5),
            "alpha_s": round(alpha_s_attractor, 6),
            "n_T": round(nT_attractor, 6),
            "n_T_over_minus_r_over_8": 1.0,
            "alpha_T": round(alpha_T_attractor, 8),
            "distinguishable_by_LiteBIRD": "Baseline degenerate twin",
        },
        {
            "model": "Quartic Hilltop (p=4)",
            "key_param": f"mu = {mu_hilltop_p4:.2f} M_Pl",
            "N_efolds": round(N, 2),
            "r": R_OBS_TEST,
            "n_s": round(ns_hilltop_p4, 5),
            "alpha_s": round(-3.0 / (N ** 2), 6),
            "n_T": round(nT_hilltop_p4, 6),
            "n_T_over_minus_r_over_8": 1.0,
            "alpha_T": round(-R_OBS_TEST / (4.0 * N), 8),
            "distinguishable_by_LiteBIRD": "Separable by n_s (0.948 vs 0.965), NOT by r",
        },
        {
            "model": "Non-minimal / Higgs+R^2",
            "key_param": "effective alpha_eff ~ 0.36",
            "N_efolds": round(N, 2),
            "r": R_OBS_TEST,
            "n_s": round(ns_higgs_r2, 5),
            "alpha_s": round(alpha_s_attractor, 6),
            "n_T": round(nT_higgs_r2, 6),
            "n_T_over_minus_r_over_8": 1.0,
            "alpha_T": round(-R_OBS_TEST / (4.0 * N), 8),
            "distinguishable_by_LiteBIRD": "NO — degenerate in (r, n_s, alpha_s, n_T)",
        },
    ]

    delta_alpha_T = abs(alpha_T_fqg - alpha_T_attractor)
    summary = {
        "N_efolds": round(N, 2),
        "r_obs_test": R_OBS_TEST,
        "alpha_attractor_alpha_equivalent": round(alpha_val, 4),
        "delta_n_s_fqg_vs_alpha_attractor": 0.0,
        "delta_alpha_s_fqg_vs_alpha_attractor": 0.0,
        "delta_n_T_fqg_vs_alpha_attractor": round(abs(nT_fqg - nT_attractor), 12),
        "consistency_ratio_fqg_nT_over_minus_r_8": round(consistency_ratio_fqg, 6),
        "alpha_T_fqg": alpha_T_fqg,
        "alpha_T_attractor": alpha_T_attractor,
        "delta_alpha_T_abs": delta_alpha_T,
        "hilltop_p4_mu_Mpl": round(mu_hilltop_p4, 3),
        "verdict": "FAIL",
        "key_finding": (
            f"Measuring r = 0.0013 < r_Star = 0.0036 is NOT a smoking gun of FQG. It is exactly "
            f"degenerate at leading slow-roll order in ALL four primary observables (r, n_s, alpha_s, n_T) "
            f"with an alpha-attractor having alpha = {alpha_val:.3f}! Even the single-field consistency "
            f"relation n_T = -r/8 holds identically in FQG (ratio = {consistency_ratio_fqg:.6f}). "
            f"The tiny second-order tensor running difference |Delta alpha_T| = {delta_alpha_T:.2e} is "
            f"many orders of magnitude below LiteBIRD/CMB-S4 sensitivity. Only an independent "
            f"high-energy/microcausality signature (e.g., primordial tensor bispectrum/non-Gaussianity, "
            f"post-inflationary reheating / GW spectral tilt above f ~ 10^8 Hz, or collider/precision "
            f"gravitational-wave tests of m_chi) can break this degeneracy."
        ),
    }
    return summary, models


def pillar_5_strategic_recommendation() -> Dict:
    return {
        "overall_wave_30_pivot_verdict": "FAIL (as an original QG framework) / PARTIAL (as a benchmark EFT baseline)",
        "pillar_verdicts": {
            "1_originality_rebranding": "FAIL",
            "2_nonperturbative_curved_space": "FAIL",
            "3_classical_gr_sm_uv_limits": "PARTIAL",
            "4_observational_falsifiability": "FAIL",
            "5_strategic_viability_unchanged": "FAIL",
        },
        "options_comparison": [
            {
                "option": "(a) Original extension/test of Fakeon or IDG",
                "target_unsolved_problem": (
                    "1. Non-perturbative curved-space fakeon definition on BH/dS backgrounds (beyond flat-space Feynman diagrams); "
                    "2. Gravitational positivity-bound generalization / dispersion-relation sum rules for fakeons; "
                    "3. Ghost-free nonlocal IDG inflationary tensor bispectrum vs FQG."
                ),
                "scientific_roi": "HIGH (if solving curved-space/non-perturbative obstruction)",
                "risk": "HIGH (hard formal QFT/QG problem)",
            },
            {
                "option": "(b) Alternative QG completion",
                "target_unsolved_problem": (
                    "Asymptotic Safety (FRG flows with matter), Causal Dynamical Triangulations (CDT), "
                    "or Nonlocal Infinite-Derivative Gravity (IDG)."
                ),
                "scientific_roi": "MEDIUM (crowded, existing benchmarks)",
                "risk": "MEDIUM-HIGH (similar observational degeneracy risk)",
            },
            {
                "option": "(c) Narrow falsifiable phenomenology niche",
                "target_unsolved_problem": (
                    "Quantify the exact observable separator between FQG and alpha-attractors: "
                    "(i) primordial tensor 3-point function <gamma gamma gamma> / <zeta gamma gamma>, "
                    "(ii) reheating / high-frequency stochastic GW background at m_chi ~ 1.7e13 GeV, "
                    "(iii) exact SM Higgs stability phase diagram (xi_H vs m_chi vs lambda_HS)."
                ),
                "scientific_roi": "HIGH (publishable, concrete, directly falsifiable)",
                "risk": "LOW-MEDIUM",
            },
        ],
        "recommended_path_wave_31_50": (
            "ABANDON presenting Meromorphic FQG (k_eff=2) as a novel ICSF-HTN survivor. "
            "Treat it strictly as Anselmi-Piva Fakeon Gravity (published baseline). "
            "For Wave 31-50, combine (c) for near-term quantitative output (primordial tensor/mixed "
            "non-Gaussianity + SM EW stability phase diagram with xi_H/singlet) with targeted (a) "
            "attacking the ONE genuine open mathematical problem: curved-space / non-perturbative "
            "fakeon prescription near R ~ m_chi^2 and BH horizons."
        ),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    p1_summary, p1_inventory = pillar_1_originality_audit()
    p2_summary = pillar_2_nonperturbative_breakdown()
    m_chi_req = p2_summary["m_chi_required_for_r_0.0013_GeV"]
    p3_summary, p3_rg_trace = pillar_3_rg_sm_positivity(m_chi_req)
    p4_summary, p4_models = pillar_4_observational_degeneracy(m_chi_req)
    p5_summary = pillar_5_strategic_recommendation()

    full_report = {
        "audit_title": "Wave 30 Track A10 - Adversarial Audit of Meromorphic FQG Pivot",
        "audit_date": "2026-12-22",
        "overall_verdict": "FAIL",
        "pillar_1_originality": p1_summary,
        "pillar_2_nonperturbative": p2_summary,
        "pillar_3_gr_sm_positivity": p3_summary,
        "pillar_4_degeneracy": p4_summary,
        "pillar_5_strategy": p5_summary,
    }

    # Save JSON
    with open(os.path.join(OUT_DIR, "audit_summary.json"), "w") as f:
        json.dump(full_report, f, indent=2)

    # Save CSVs
    with open(os.path.join(OUT_DIR, "originality_inventory.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(p1_inventory[0].keys()))
        writer.writeheader()
        writer.writerows(p1_inventory)

    with open(os.path.join(OUT_DIR, "observational_degeneracy.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(p4_models[0].keys()))
        writer.writeheader()
        writer.writerows(p4_models)

    with open(os.path.join(OUT_DIR, "rg_flow_trace.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["t", "log10_mu_GeV", "f0_sq", "f2_sq"])
        writer.writeheader()
        writer.writerows(p3_rg_trace)

    # Print dense numeric summary
    print("=== WAVE 30 TRACK A10 AUDIT COMPLETE ===")
    print(f"OVERALL VERDICT: {full_report['overall_verdict']}")
    print(f"P1 ORIGINALITY: {p1_summary['verdict']} | Unique physics eqs: {p1_summary['unique_to_icsf_htn_physics']}/{p1_summary['physics_equations_and_predictions']} ({p1_summary['unique_fraction_physics_pct']}%) | Published overlap: {p1_summary['published_overlap_physics_pct']}%")
    print(f"P2 NON-PERTURBATIVE: {p2_summary['verdict']} | m_chi={m_chi_req:.3e} GeV | m_chi/m_phi={p2_summary['m_chi_over_m_phi']} | R_inf/m_chi^2={p2_summary['R_inf_over_m_chi_sq']} | H_inf/m_chi={p2_summary['H_inf_over_m_chi']} | l_chi={p2_summary['microcausality_l_chi_m']:.3e} m ({p2_summary['microcausality_l_chi_over_l_pl']} l_Pl) | BH M_crit={p2_summary['bh_horizon_breakdown_M_crit_g']:.3e} g")
    print(f"P3 GR/SM/POSITIVITY: {p3_summary['verdict']} | alpha_R={p3_summary['alpha_R_starobinsky']:.3e} | f0^2={p3_summary['f0_sq_init_at_m_phi']:.3e} | f2^2={p3_summary['f2_sq_init_at_m_phi']:.3e} | c2_SM={p3_summary['c2_1loop_with_SM']} | t_LP(Star,xi=0)={p3_summary['landau_pole_t_star_xi0_numeric']} | t_LP(O1)={p3_summary['landau_pole_t_O1_numeric']:.2f} | m_phi/mu_inst={p3_summary['m_phi_over_mu_inst']} | dS_Higgs_rms/mu_inst={p3_summary['de_sitter_higgs_rms_over_mu_inst']}")
    print(f"P4 DEGENERACY: {p4_summary['verdict']} | alpha_equiv={p4_summary['alpha_attractor_alpha_equivalent']} | delta_n_s={p4_summary['delta_n_s_fqg_vs_alpha_attractor']} | delta_n_T={p4_summary['delta_n_T_fqg_vs_alpha_attractor']} | n_T/(-r/8)={p4_summary['consistency_ratio_fqg_nT_over_minus_r_8']} | |delta_alpha_T|={p4_summary['delta_alpha_T_abs']:.3e}")
    print(f"SAVED ARTIFACTS in {OUT_DIR}")


if __name__ == "__main__":
    main()
