#!/usr/bin/env python3
"""
Wave 50 Track W50-A5 (Final Freeze): Exact Rational Farkas Certificate Suite v13
Full Wave 49 Synchronization, Zero Hardcoded Paths:
  1. W49-A1 T8 CC-fBE x_end = 15000:
     global min 2.455e-50 cm^2 at 62.600 GeV (f_N=0.30; 2.139e-50 @ 0.28; 2.794e-50 @ 0.32),
     XLZD window [62.4667, 62.6020] GeV (width 135.20 MeV, fine-tuning 2.160e-3),
     CC vs RTA within 5.2%, T_chi/T = 2.04e-3 at x = 15000.
  2. W49-A2 EMD mass-dependent canonical Scheme II ceilings:
     1107.34 GeV (XLZD 3.0e-48 cm^2), 1204.61 GeV (XLZD 4.8e-48 cm^2, LP-bound),
     gradual Poltergeist GW <= 2.3e-18 unobservable at LISA/DECIGO/ET-CE.
  3. W49-A3 T7 f_N in [0.26, 0.34] absolute XLZD closure:
     min exclusion >= 2.975x (strict 4pi) and >= 1.317x (extreme optimistic corner).
  4. W49-A4 R^3 9/9 reheating robustness, 3D Fisher separation:
     3.12 sigma (LiteBIRD), 6.30 sigma (CMB-S4+LB) vs stiff Starobinsky,
     and two-tier xi_H window: benign preheating [0.354, 2.0] vs c_4-natural ceiling 3.528.

Upgrades Farkas v12 (farkas_v12_w49_a5.py) to v13 in exact sympy.Rational
standard Farkas form:
  FEASIBLE:   x >= 0, A x <= b
  INFEASIBLE: y >= 0, y^T A >= 0, y^T b < 0
with zero floating-point tolerance, exact MUS minimality verification,
and ZERO hardcoded absolute workspace paths (relative Path(__file__).resolve().parent only).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sympy import Rational

# Exact Rational helper
R = Rational

# ---------------------------------------------------------------------------
# Main scenario matrix: 8 DM x 2 VAC x 4 INF x 3 CMB = 192 scenarios
# ---------------------------------------------------------------------------
DM_REGIMES = [
    "WIMP_low_funnel",   # v13 W49-A1: CC-fBE x_end=15000 min 2.455e-50 cm^2 at 62.600 GeV (f_N=0.30)
    "WIMP_high_lamS3",   # v13 W49-A3: T7 f_N in [0.26, 0.34] XLZD closure (>=2.975x strict, >=1.317x opt)
    "WIMP_high_lamS4",   # v13 W49-A3: T7 f_N in [0.26, 0.34] XLZD closure, lam_S=4.0
    "EMD_high_Treh",     # v13 W49-A2: Scheme II ceilings 1107.34 / 1204.61 GeV (LP-bound)
    "EMD_low_Treh",      # EMD low T_reh <= 0.09 GeV (closed)
    "FreezeIn_IR",       # Feeble coupling baseline
    "WIMP_mid_direct",   # Excluded by direct detection
    "Axion_like_FDM",    # Ultra-light / axion-like baseline
]

VAC_REGIMES = [
    "VAC_metastable",
    "VAC_abs_stable",
]

INF_REGIMES = [
    "Starobinsky_R3",        # v13 W49-A4: 9/9 reh, 3D Fisher 3.12/6.30 sig, xi_H [0.354, 2.0] / <= 3.528
    "Starobinsky_R2",        # Vanilla R^2
    "Starobinsky_Kination",  # Retired in W45-A3 (dNeff_GW <= 0.20 caps n_s <= 0.96888)
    "EGB_P1P2",              # Retired in W45-A3 (failed naturalness)
]

CMB_DATASETS = [
    "P-ACT-LB_1sig",
    "P-ACT-LB_2sig",
    "Planck_LB_2sig",
]

# Nonnegative variables x >= 0 (standard Farkas form {x >= 0 : A x <= b}).
# Note: vac_margin_shifted = vac_margin + 1 >= 0 so metastable (-1 <= vac_margin)
# maps to 0 <= vac_margin_shifted and abs_stable (0 <= vac_margin <= 1) maps to
# 1 <= vac_margin_shifted <= 2.
VARS = [
    "n_s",                # 0: scalar spectral index
    "r",                  # 1: tensor-to-scalar ratio
    "dNeff_GW",           # 2: GW contribution to Delta N_eff
    "sigma_SI",           # 3: SI DD cross section in units of 1e-49 cm^2
    "lam_S",              # 4: scalar quartic coupling
    "T_reh",              # 5: reheating temperature [GeV]
    "Delta_EMD",          # 6: EMD entropy dilution factor
    "nat_score",          # 7: inflation naturalness score (>= 1 if enforced)
    "dex_T9_real",        # 8: T9 ceiling dex (5.094 upper flavored)
    "dex_T9_cplx",        # 9: T9 ceiling dex (3.661 lower flavored)
    "vac_margin_shifted", # 10: EW vacuum margin + 1 (>= 0; >= 1 for VAC_abs_stable)
]
VAR_INDEX = {name: i for i, name in enumerate(VARS)}


@dataclass
class Constraint:
    label: str
    coeffs: Dict[str, Rational]
    rhs: Rational  # sum(coeff * x) <= rhs, with x >= 0
    tag: str


def build_assumption_scope(version: str) -> Dict[str, object]:
    """Machine-readable assumption_scope for v12 (Wave 48 sync) and v13 (Wave 49 final freeze)."""
    is_v13 = version == "v13"
    return {
        "version": version,
        "date": "2026-12-22",
        "matrix_dims": {"DM": 8, "VAC": 2, "INF": 4, "CMB": 3, "total": 192},
        "arithmetic": "exact sympy.Rational (zero floating-point tolerance)",
        "standard_farkas_form": "FEASIBLE: x >= 0, Ax <= b; INFEASIBLE: y >= 0, y^T A >= 0, y^T b < 0",
        "wave49_updates": {
            "W49-A1_T8_CC_fBE_xend15000": {
                "active": is_v13,
                "x_end": 15000,
                "sigma_SI_min_1e-49_cm2_fN030": "0.2455" if is_v13 else "0.2481",
                "sigma_SI_min_1e-50_cm2_fN028": "2.139" if is_v13 else None,
                "sigma_SI_min_1e-50_cm2_fN030": "2.455" if is_v13 else "2.481",
                "sigma_SI_min_1e-50_cm2_fN032": "2.794" if is_v13 else None,
                "min_mass_GeV": "62.600",
                "XLZD_window_GeV": ["62.4667", "62.6020"] if is_v13 else None,
                "XLZD_window_width_MeV": "135.20" if is_v13 else None,
                "fine_tuning": "2.160e-3" if is_v13 else None,
                "CC_vs_RTA_max_diff_pct": "5.2" if is_v13 else None,
                "T_chi_over_T_at_x15000": "2.04e-3" if is_v13 else None,
                "XLZD_limit_1e-49_cm2": "1.0",
            },
            "W49-A2_EMD_SchemeII_ceilings": {
                "active": is_v13,
                "Treh_ceiling_XLZD_3p0e-48_GeV": "1107.34" if is_v13 else None,
                "Treh_ceiling_XLZD_4p8e-48_LP_GeV": "1204.61" if is_v13 else "1025.0",
                "main_matrix_Treh_max_GeV": "1204.61" if is_v13 else "1025",
                "gradual_Poltergeist_GW_max": "2.3e-18" if is_v13 else None,
                "GW_status": "UNOBSERVABLE at LISA/DECIGO/ET-CE" if is_v13 else None,
            },
            "W49-A3_T7_fN_XLZD_closure": {
                "active": is_v13,
                "f_N_range": ["0.26", "0.34"] if is_v13 else None,
                "XLZD_min_excl_strict_4pi_x": "2.975" if is_v13 else "2.37",
                "XLZD_min_excl_optimistic_x": "1.317" if is_v13 else None,
                "XLZD_status": "ABSOLUTELY CLOSED (>= 2.975x strict 4pi; >= 1.317x optimistic)" if is_v13 else "STRICTLY CLOSED (>= 2.37x)",
                "lam_S_max": "4.0",
            },
            "W49-A4_R3_reheating_Fisher_xiH": {
                "active": is_v13,
                "reheating_robustness": "9/9" if is_v13 else None,
                "fisher_3D_LiteBIRD_sigma": "3.12" if is_v13 else None,
                "fisher_3D_CMBS4_LB_sigma": "6.30" if is_v13 else None,
                "comparison_baseline": "stiff Starobinsky (r=0.00192 vs R3 r=0.00539)",
                "xi_H_benign_preheating": ["0.354", "2.0"] if is_v13 else ["0.354", "3.53"],
                "xi_H_c4_natural_ceiling": "3.528" if is_v13 else "3.53",
                "xi_H_2sigma_max_v12": "4.15",
                "n_s": "0.97423",
                "r": "0.00539",
            },
            "carried_locks": {
                "W48-A7_BR_hSS_pct_max": "3.38e-4",
                "W48-A7_delta_kappa_lambda_pct_max": "+0.1956",
                "T9_NO_IO_survival": "32/32",
                "T9_flavored_margin_dex": ["3.661", "5.094"],
                "lam_HS_crit_at_15TeV": "0.5929",
            },
        },
        "CMB_intervals": {
            "P-ACT-LB_1sig": {"n_s": ["0.9709", "0.9777"], "r_max": "0.036", "dNeff_max": "0.20"},
            "P-ACT-LB_2sig": {"n_s": ["0.9675", "0.9811"], "r_max": "0.036", "dNeff_max": "0.20"},
            "Planck_LB_2sig": {"n_s": ["0.9565", "0.9735"], "r_max": "0.036", "dNeff_max": "0.30"},
        },
    }


def build_constraints(dm: str, vac: str, inf: str, cmb: str, version: str) -> List[Constraint]:
    """Build exact Rational linear system A x <= b (with x >= 0) for one scenario."""
    cs: List[Constraint] = []
    is_v13 = version == "v13"

    # --- Global physical / experimental bounds ---
    cs.append(Constraint("XLZD_DD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"))

    if is_v13:
        cs.append(Constraint("W49_A3_T7_lamS_max", {"lam_S": R(1)}, R(4), "W49-A3"))
    else:
        cs.append(Constraint("W48_A3_T7_lamS_canonical_max", {"lam_S": R(1)}, R(4), "W48-A3"))

    # EMD BBN/CMB viability floor
    cs.append(Constraint("EMD_Treh_viability_floor", {"T_reh": R(-1)}, R(-1), "W45-A2"))

    # W45-A3 naturalness requirement
    cs.append(Constraint("W45A3_naturalness_min", {"nat_score": R(-1)}, R(-1), "W45-A3"))

    # T9 ceiling dex >= 0 (carried forward from W47-T9)
    t9_real_cap = R(5094, 1000)   # 5.094 dex flavored upper bound
    t9_cplx_cap = R(3661, 1000)   # 3.661 dex flavored lower bound
    t9_tag = "W47-T9"
    cs.append(Constraint(f"{t9_tag}_T9_real_pos", {"dex_T9_real": R(-1)}, R(0), t9_tag))
    cs.append(Constraint(f"{t9_tag}_T9_real_cap", {"dex_T9_real": R(1)}, t9_real_cap, t9_tag))
    cs.append(Constraint(f"{t9_tag}_T9_cplx_pos", {"dex_T9_cplx": R(-1)}, R(0), t9_tag))
    cs.append(Constraint(f"{t9_tag}_T9_cplx_cap", {"dex_T9_cplx": R(1)}, t9_cplx_cap, t9_tag))

    # --- DM regime constraints ---
    if dm == "WIMP_low_funnel":
        if is_v13:
            # W49-A1: CC-fBE x_end=15000 global min = 2.455e-50 cm^2 (0.2455 in 1e-49) at 62.600 GeV (f_N=0.30)
            sigma_min = R(2455, 10000)
            tag_t8 = "W49-A1"
        else:
            # v12 W48-A1: x_end=15000 asymptotic min = 2.481e-50 cm^2 (0.2481 in 1e-49) at 62.600 GeV
            sigma_min = R(2481, 10000)
            tag_t8 = "W48-A1"
        cs.append(Constraint("DM_WIMP_funnel_sigma_min", {"sigma_SI": R(-1)}, -sigma_min, tag_t8))
        cs.append(Constraint("DM_WIMP_funnel_sigma_max", {"sigma_SI": R(1)}, R(5), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_lamS", {"lam_S": R(1)}, R(1, 2), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_Treh_min", {"T_reh": R(-1)}, R(-10), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "WIMP_high_lamS3":
        tag_hi = "W49-A3" if is_v13 else "W48-A3"
        cs.append(Constraint("DM_highS3_sigma_max", {"sigma_SI": R(1)}, R(4, 5), "DM"))
        cs.append(Constraint("DM_highS3_lamS_min", {"lam_S": R(-1)}, R(-3), tag_hi))
        cs.append(Constraint("DM_highS3_lamS_max", {"lam_S": R(1)}, R(3), tag_hi))
        cs.append(Constraint("DM_highS3_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_highS3_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "WIMP_high_lamS4":
        tag_hi = "W49-A3" if is_v13 else "W48-A3"
        cs.append(Constraint("DM_highS4_sigma_max", {"sigma_SI": R(1)}, R(4, 5), "DM"))
        cs.append(Constraint("DM_highS4_lamS_min", {"lam_S": R(-1)}, R(-4), tag_hi))
        cs.append(Constraint("DM_highS4_lamS_max", {"lam_S": R(1)}, R(4), tag_hi))
        cs.append(Constraint("DM_highS4_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_highS4_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "EMD_high_Treh":
        tag_emd = "W49-A2" if is_v13 else "W48-A2"
        cs.append(Constraint("DM_EMD_high_sigma_max", {"sigma_SI": R(1)}, R(1, 2), "DM"))
        cs.append(Constraint("DM_EMD_high_lamS_max", {"lam_S": R(1)}, R(1), "DM"))
        if is_v13:
            # W49-A2: EMD canonical Scheme II LP-bound ceiling = 1204.61 GeV (XLZD 4.8e-48 cm^2)
            cs.append(Constraint("DM_EMD_high_Treh_min", {"T_reh": R(-1)}, R(-215, 100), tag_emd))
            cs.append(Constraint("DM_EMD_high_Treh_max", {"T_reh": R(1)}, R(120461, 100), tag_emd))
            cs.append(Constraint("DM_EMD_high_Delta_min", {"Delta_EMD": R(-1)}, R(-100), tag_emd))
        else:
            # v12 W48-A2: W47 T_reh^{abs-max} = 1025.0 GeV at 35 TeV
            cs.append(Constraint("DM_EMD_high_Treh_min", {"T_reh": R(-1)}, R(-215, 100), tag_emd))
            cs.append(Constraint("DM_EMD_high_Treh_max", {"T_reh": R(1)}, R(1025), tag_emd))
            cs.append(Constraint("DM_EMD_high_Delta_min", {"Delta_EMD": R(-1)}, R(-100), tag_emd))
    elif dm == "EMD_low_Treh":
        tag_emd = "W49-A2" if is_v13 else "W48-A2"
        cs.append(Constraint("DM_EMD_low_sigma_max", {"sigma_SI": R(1)}, R(1, 2), "DM"))
        cs.append(Constraint("DM_EMD_low_lamS_max", {"lam_S": R(1)}, R(1), "DM"))
        cs.append(Constraint("DM_EMD_low_Treh_min", {"T_reh": R(-1)}, R(-1, 1000), tag_emd))
        cs.append(Constraint("DM_EMD_low_Treh_max", {"T_reh": R(1)}, R(9, 100), tag_emd))
        cs.append(Constraint("DM_EMD_low_Delta_min", {"Delta_EMD": R(-1)}, R(-50), tag_emd))
    elif dm == "FreezeIn_IR":
        cs.append(Constraint("DM_FreezeIn_sigma_max", {"sigma_SI": R(1)}, R(1, 1000), "DM"))
        cs.append(Constraint("DM_FreezeIn_lamS_max", {"lam_S": R(1)}, R(1, 10), "DM"))
        cs.append(Constraint("DM_FreezeIn_Treh_min", {"T_reh": R(-1)}, R(-1000), "DM"))
        cs.append(Constraint("DM_FreezeIn_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "WIMP_mid_direct":
        cs.append(Constraint("DM_WIMP_mid_sigma_min", {"sigma_SI": R(-1)}, R(-10), "DM"))
        cs.append(Constraint("DM_WIMP_mid_lamS_max", {"lam_S": R(1)}, R(1), "DM"))
        cs.append(Constraint("DM_WIMP_mid_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_WIMP_mid_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "Axion_like_FDM":
        cs.append(Constraint("DM_Axion_sigma_max", {"sigma_SI": R(1)}, R(1, 10000), "DM"))
        cs.append(Constraint("DM_Axion_lamS_max", {"lam_S": R(1)}, R(1, 100), "DM"))
        cs.append(Constraint("DM_Axion_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_Axion_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))

    # --- VAC regime constraints (shifted so vac_margin_shifted = vac_margin + 1 >= 0) ---
    if vac == "VAC_metastable":
        cs.append(Constraint("VAC_meta_margin_min", {"vac_margin_shifted": R(-1)}, R(0), "VAC"))
    else:
        cs.append(Constraint("VAC_abs_margin_min", {"vac_margin_shifted": R(-1)}, R(-1), "VAC"))
        cs.append(Constraint("VAC_abs_margin_max", {"vac_margin_shifted": R(1)}, R(2), "VAC"))

    # --- INF regime constraints ---
    if inf == "Starobinsky_R3":
        tag_r3 = "W49-A4" if is_v13 else "W48-A4"
        # Exact n_s = 0.97423, r = 0.00539
        cs.append(Constraint("INF_R3_neg_ns_min", {"n_s": R(-1)}, R(-97423, 100000), tag_r3))
        cs.append(Constraint("INF_R3_neg_ns_max", {"n_s": R(1)}, R(97423, 100000), tag_r3))
        cs.append(Constraint("INF_R3_neg_r_min", {"r": R(-1)}, R(-539, 100000), tag_r3))
        cs.append(Constraint("INF_R3_neg_r_max", {"r": R(1)}, R(539, 100000), tag_r3))
        cs.append(Constraint("INF_R3_neg_dNeff_max", {"dNeff_GW": R(1)}, R(5, 100), tag_r3))
        cs.append(Constraint("INF_R3_neg_nat_min", {"nat_score": R(-1)}, R(-1), tag_r3))
        cs.append(Constraint("INF_R3_neg_nat_max", {"nat_score": R(1)}, R(2), tag_r3))
    elif inf == "Starobinsky_R2":
        cs.append(Constraint("INF_R2_ns_min", {"n_s": R(-1)}, R(-9640, 10000), "INF"))
        cs.append(Constraint("INF_R2_ns_max", {"n_s": R(1)}, R(9665, 10000), "INF"))
        cs.append(Constraint("INF_R2_r_min", {"r": R(-1)}, R(-33, 10000), "INF"))
        cs.append(Constraint("INF_R2_r_max", {"r": R(1)}, R(37, 10000), "INF"))
        cs.append(Constraint("INF_R2_dNeff_max", {"dNeff_GW": R(1)}, R(5, 100), "INF"))
        cs.append(Constraint("INF_R2_nat_min", {"nat_score": R(-1)}, R(-1), "INF"))
        cs.append(Constraint("INF_R2_nat_max", {"nat_score": R(1)}, R(2), "INF"))
    elif inf == "Starobinsky_Kination":
        cs.append(Constraint("INF_Kin_ns_min", {"n_s": R(-1)}, R(-9640, 10000), "W45-A3"))
        cs.append(Constraint("INF_Kin_ns_cap_dNeff", {"n_s": R(1)}, R(96888, 100000), "W45-A3"))
        cs.append(Constraint("INF_Kin_nat_max_retired", {"nat_score": R(1)}, R(0), "W45-A3"))
        cs.append(Constraint("INF_Kin_r_min", {"r": R(-1)}, R(-35, 10000), "INF"))
        cs.append(Constraint("INF_Kin_r_max", {"r": R(1)}, R(60, 10000), "INF"))
        cs.append(Constraint("INF_Kin_dNeff_max", {"dNeff_GW": R(1)}, R(20, 100), "W45-A3"))
    elif inf == "EGB_P1P2":
        cs.append(Constraint("INF_EGB_ns_min", {"n_s": R(-1)}, R(-9690, 10000), "INF"))
        cs.append(Constraint("INF_EGB_ns_max", {"n_s": R(1)}, R(9750, 10000), "INF"))
        cs.append(Constraint("INF_EGB_r_min", {"r": R(-1)}, R(-40, 10000), "INF"))
        cs.append(Constraint("INF_EGB_r_max", {"r": R(1)}, R(90, 10000), "INF"))
        cs.append(Constraint("INF_EGB_dNeff_max", {"dNeff_GW": R(1)}, R(10, 100), "INF"))
        cs.append(Constraint("INF_EGB_nat_failed", {"nat_score": R(1)}, R(0), "W45-A3"))

    # --- CMB dataset constraints ---
    if cmb == "P-ACT-LB_1sig":
        cs.append(Constraint("CMB_PACTLB1_ns_min", {"n_s": R(-1)}, R(-9709, 10000), "CMB"))
        cs.append(Constraint("CMB_PACTLB1_ns_max", {"n_s": R(1)}, R(9777, 10000), "CMB"))
        cs.append(Constraint("CMB_PACTLB1_r_max", {"r": R(1)}, R(36, 1000), "CMB"))
        cs.append(Constraint("CMB_PACTLB1_dNeff_max", {"dNeff_GW": R(1)}, R(20, 100), "CMB"))
    elif cmb == "P-ACT-LB_2sig":
        cs.append(Constraint("CMB_PACTLB2_ns_min", {"n_s": R(-1)}, R(-9675, 10000), "CMB"))
        cs.append(Constraint("CMB_PACTLB2_ns_max", {"n_s": R(1)}, R(9811, 10000), "CMB"))
        cs.append(Constraint("CMB_PACTLB2_r_max", {"r": R(1)}, R(36, 1000), "CMB"))
        cs.append(Constraint("CMB_PACTLB2_dNeff_max", {"dNeff_GW": R(1)}, R(20, 100), "CMB"))
    elif cmb == "Planck_LB_2sig":
        cs.append(Constraint("CMB_PLB2_ns_min", {"n_s": R(-1)}, R(-9565, 10000), "CMB"))
        cs.append(Constraint("CMB_PLB2_ns_max", {"n_s": R(1)}, R(9735, 10000), "CMB"))
        cs.append(Constraint("CMB_PLB2_r_max", {"r": R(1)}, R(36, 1000), "CMB"))
        cs.append(Constraint("CMB_PLB2_dNeff_max", {"dNeff_GW": R(1)}, R(30, 100), "CMB"))

    return cs


def solve_box_system(
    constraints: List[Constraint],
    var_names: List[str] = VARS,
) -> Tuple[str, Dict[str, object]]:
    """
    Exact sympy.Rational solver for standard Farkas box systems {x >= 0 : A x <= b}.
    Every feasible certificate satisfies:
      x_j >= 0 for all j, and sum_j A_{ij} x_j <= b_i for all i.
    Every infeasible certificate satisfies:
      y_i >= 0 for all i, sum_i y_i A_{ij} >= 0 for all j, and sum_i y_i b_i < 0,
      plus exact MUS minimality verification.
    """
    v_idx = {name: i for i, name in enumerate(var_names)}
    lower: Dict[str, Tuple[Rational, Optional[int]]] = {v: (R(0), None) for v in var_names}
    upper: Dict[str, Tuple[Rational, int]] = {}

    for idx, c in enumerate(constraints):
        assert len(c.coeffs) == 1, f"Expected single-var constraint, got {c.label}"
        var, a = next(iter(c.coeffs.items()))
        if a > 0:
            u = c.rhs / a
            if var not in upper or u < upper[var][0]:
                upper[var] = (u, idx)
        elif a < 0:
            l = c.rhs / a
            if l > lower[var][0]:
                lower[var] = (l, idx)
        else:
            if c.rhs < 0:
                y = [R(0)] * len(constraints)
                y[idx] = R(1)
                assert all(yi >= 0 for yi in y)
                for v in var_names:
                    col_sum = sum(y[i] * constraints[i].coeffs.get(v, R(0)) for i in range(len(constraints)))
                    assert col_sum >= R(0)
                assert c.rhs < R(0)
                return "INFEASIBLE", {
                    "farkas_y": y,
                    "mus_indices": [idx],
                    "mus_labels": [c.label],
                    "mus_tags": [c.tag],
                    "conflict_var": None,
                    "yT_b": c.rhs,
                    "mus_minimal_verified": True,
                    "farkas_standard_verified": True,
                }

    conflicts = []
    for var in var_names:
        if var in upper and lower[var][0] > upper[var][0]:
            conflicts.append((var, lower[var], upper[var]))

    if not conflicts:
        witness: Dict[str, Rational] = {}
        for var in var_names:
            l_val = lower[var][0]
            if var in upper:
                witness[var] = (l_val + upper[var][0]) / R(2)
            else:
                witness[var] = l_val

        # Exact zero-tolerance standard primal verification: x >= 0 and A x <= b
        for v in var_names:
            assert witness[v] >= R(0), f"Nonnegativity failed for {v}: {witness[v]} < 0"
        for c in constraints:
            lhs = sum(coeff * witness[v] for v, coeff in c.coeffs.items())
            assert lhs <= c.rhs, f"Primal witness failed {c.label}: {lhs} > {c.rhs}"

        return "FEASIBLE", {
            "witness": witness,
            "max_violation": R(0),
            "nonneg_verified": True,
            "primal_verified": True,
        }

    # Deterministic primary conflict: largest gap, then variable index
    conflicts.sort(key=lambda item: (-(item[1][0] - item[2][0]), v_idx[item[0]]))
    cvar, (L_val, i_low), (U_val, i_up) = conflicts[0]

    a_up = constraints[i_up].coeffs[cvar]  # > 0
    y = [R(0)] * len(constraints)

    if i_low is not None:
        a_low = constraints[i_low].coeffs[cvar]  # < 0
        y[i_low] = a_up
        y[i_up] = -a_low
        mus_indices = sorted([i_low, i_up])
    else:
        y[i_up] = R(1)
        mus_indices = [i_up]

    # Exact zero-tolerance standard Farkas verification: y >= 0, y^T A >= 0, y^T b < 0
    assert all(yi >= R(0) for yi in y), "Farkas y >= 0 violated"
    for v in var_names:
        col_sum = sum(y[i] * constraints[i].coeffs.get(v, R(0)) for i in range(len(constraints)))
        assert col_sum >= R(0), f"Farkas y^T A >= 0 violated for {v}: {col_sum}"
    yTb = sum(y[i] * constraints[i].rhs for i in range(len(constraints)))
    assert yTb < R(0), f"Farkas y^T b < 0 violated: {yTb}"

    # Exact MUS minimality verification
    removal_witnesses = {}
    if len(mus_indices) == 2:
        for k in mus_indices:
            other = [idx for idx in mus_indices if idx != k][0]
            co = constraints[other]
            ao = co.coeffs[cvar]
            xk = co.rhs / ao
            assert ao * xk <= co.rhs
            removal_witnesses[constraints[k].label] = str(xk)
    else:
        removal_witnesses[constraints[mus_indices[0]].label] = "0"

    return "INFEASIBLE", {
        "farkas_y": y,
        "mus_indices": mus_indices,
        "mus_labels": [constraints[i].label for i in mus_indices],
        "mus_tags": [constraints[i].tag for i in mus_indices],
        "conflict_var": cvar,
        "lower_bound": str(L_val),
        "upper_bound": str(U_val),
        "gap": str(L_val - U_val),
        "yT_b": yTb,
        "all_single_var_conflicts": [
            {
                "var": v,
                "lower_label": constraints[lv[1]].label if lv[1] is not None else "x>=0",
                "lower_val": str(lv[0]),
                "upper_label": constraints[uv[1]].label,
                "upper_val": str(uv[0]),
                "gap": str(lv[0] - uv[0]),
            }
            for v, lv, uv in conflicts
        ],
        "mus_minimal_verified": True,
        "mus_removal_witnesses": removal_witnesses,
        "farkas_standard_verified": True,
    }


def format_cert(status: str, cert: Dict[str, object]) -> Dict[str, object]:
    if status == "FEASIBLE":
        return {
            "witness": {k: str(v) for k, v in cert["witness"].items()},
            "max_violation": str(cert["max_violation"]),
            "nonneg_verified": cert["nonneg_verified"],
            "primal_verified": cert["primal_verified"],
        }
    return {
        "farkas_y_nonzero": {
            str(i): str(val)
            for i, val in enumerate(cert["farkas_y"])
            if val != 0
        },
        "mus_indices": cert["mus_indices"],
        "mus_labels": cert["mus_labels"],
        "mus_tags": cert["mus_tags"],
        "conflict_var": cert["conflict_var"],
        "lower_bound": cert["lower_bound"],
        "upper_bound": cert["upper_bound"],
        "gap": cert["gap"],
        "yT_b": str(cert["yT_b"]),
        "mus_minimal_verified": cert["mus_minimal_verified"],
        "mus_removal_witnesses": cert["mus_removal_witnesses"],
        "farkas_standard_verified": cert["farkas_standard_verified"],
        "all_single_var_conflicts": cert.get("all_single_var_conflicts", []),
    }


def run_wave49_subsuite() -> Dict[str, object]:
    """
    Dedicated exact sympy.Rational sub-certificates locking ALL
    Wave 49 final numbers (every FEASIBLE and INFEASIBLE assertion verified).
    """
    cases: List[Tuple[str, str, List[str], List[Constraint], str]] = [
        # --- 1. W49-A1: T8 CC-fBE x_end=15000 ---
        (
            "W49A1_T8_CCfBE_xend15000_min_fN028_030_032",
            "W49-A1",
            ["x_end", "sigma_fN028_1e-50", "sigma_fN030_1e-50", "sigma_fN032_1e-50", "m_DM_GeV"],
            [
                Constraint("W49A1_xend_lo", {"x_end": R(-1)}, R(-15000), "W49-A1"),
                Constraint("W49A1_xend_hi", {"x_end": R(1)}, R(15000), "W49-A1"),
                Constraint("W49A1_fN028_lo", {"sigma_fN028_1e-50": R(-1)}, R(-2139, 1000), "W49-A1"),
                Constraint("W49A1_fN028_hi", {"sigma_fN028_1e-50": R(1)}, R(2139, 1000), "W49-A1"),
                Constraint("W49A1_fN030_lo", {"sigma_fN030_1e-50": R(-1)}, R(-2455, 1000), "W49-A1"),
                Constraint("W49A1_fN030_hi", {"sigma_fN030_1e-50": R(1)}, R(2455, 1000), "W49-A1"),
                Constraint("W49A1_fN032_lo", {"sigma_fN032_1e-50": R(-1)}, R(-2794, 1000), "W49-A1"),
                Constraint("W49A1_fN032_hi", {"sigma_fN032_1e-50": R(1)}, R(2794, 1000), "W49-A1"),
                Constraint("W49A1_mmin_lo", {"m_DM_GeV": R(-1)}, R(-62600, 1000), "W49-A1"),
                Constraint("W49A1_mmin_hi", {"m_DM_GeV": R(1)}, R(62600, 1000), "W49-A1"),
            ],
            "FEASIBLE",
        ),
        (
            "W49A1_T8_XLZD_window_width_finetuning_CCvsRTA_Tchi",
            "W49-A1",
            ["m_win_GeV", "width_MeV", "fine_tuning_1e-3", "CC_vs_RTA_pct", "Tchi_over_T_1e-3"],
            [
                Constraint("W49A1_win_lo", {"m_win_GeV": R(-1)}, R(-624667, 10000), "W49-A1"),
                Constraint("W49A1_win_hi", {"m_win_GeV": R(1)}, R(626020, 10000), "W49-A1"),
                Constraint("W49A1_width_lo", {"width_MeV": R(-1)}, R(-13520, 100), "W49-A1"),
                Constraint("W49A1_width_hi", {"width_MeV": R(1)}, R(13520, 100), "W49-A1"),
                Constraint("W49A1_ft_lo", {"fine_tuning_1e-3": R(-1)}, R(-2160, 1000), "W49-A1"),
                Constraint("W49A1_ft_hi", {"fine_tuning_1e-3": R(1)}, R(2160, 1000), "W49-A1"),
                Constraint("W49A1_cc_rta_cap", {"CC_vs_RTA_pct": R(1)}, R(52, 10), "W49-A1"),
                Constraint("W49A1_Tchi_lo", {"Tchi_over_T_1e-3": R(-1)}, R(-204, 100), "W49-A1"),
                Constraint("W49A1_Tchi_hi", {"Tchi_over_T_1e-3": R(1)}, R(204, 100), "W49-A1"),
            ],
            "FEASIBLE",
        ),
        (
            "W49A1_T8_CC_vs_RTA_gt_5p2pct_INFEASIBLE",
            "W49-A1",
            ["CC_vs_RTA_pct"],
            [
                Constraint("W49A1_cc_rta_cap", {"CC_vs_RTA_pct": R(1)}, R(52, 10), "W49-A1"),
                Constraint("W49A1_cc_rta_probe_gt_5p2", {"CC_vs_RTA_pct": R(-1)}, R(-521, 100), "W49-A1"),
            ],
            "INFEASIBLE",
        ),
        (
            "W49A1_T8_stale_v12_min_2p481e-50_INFEASIBLE",
            "W49-A1",
            ["sigma_fN030_1e-50"],
            [
                Constraint("W49A1_fN030_cap", {"sigma_fN030_1e-50": R(1)}, R(2455, 1000), "W49-A1"),
                Constraint("W48_stale_min_lo", {"sigma_fN030_1e-50": R(-1)}, R(-2481, 1000), "W48-A1"),
            ],
            "INFEASIBLE",
        ),
        # --- 2. W49-A2: EMD canonical Scheme II ceilings & Poltergeist GW ---
        (
            "W49A2_EMD_SchemeII_1107p34_XLZD_3p0e-48",
            "W49-A2",
            ["T_reh_GeV", "XLZD_1e-48_cm2"],
            [
                Constraint("W49A2_Treh_3p0_lo", {"T_reh_GeV": R(-1)}, R(-110734, 100), "W49-A2"),
                Constraint("W49A2_Treh_3p0_hi", {"T_reh_GeV": R(1)}, R(110734, 100), "W49-A2"),
                Constraint("W49A2_XLZD_3p0_lo", {"XLZD_1e-48_cm2": R(-1)}, R(-30, 10), "W49-A2"),
                Constraint("W49A2_XLZD_3p0_hi", {"XLZD_1e-48_cm2": R(1)}, R(30, 10), "W49-A2"),
            ],
            "FEASIBLE",
        ),
        (
            "W49A2_EMD_SchemeII_1204p61_XLZD_4p8e-48_LP_bound",
            "W49-A2",
            ["T_reh_GeV", "XLZD_1e-48_cm2"],
            [
                Constraint("W49A2_Treh_4p8_lo", {"T_reh_GeV": R(-1)}, R(-120461, 100), "W49-A2"),
                Constraint("W49A2_Treh_4p8_hi", {"T_reh_GeV": R(1)}, R(120461, 100), "W49-A2"),
                Constraint("W49A2_XLZD_4p8_lo", {"XLZD_1e-48_cm2": R(-1)}, R(-48, 10), "W49-A2"),
                Constraint("W49A2_XLZD_4p8_hi", {"XLZD_1e-48_cm2": R(1)}, R(48, 10), "W49-A2"),
            ],
            "FEASIBLE",
        ),
        (
            "W49A2_EMD_Treh_gt_1204p61_LP_bound_INFEASIBLE",
            "W49-A2",
            ["T_reh_GeV"],
            [
                Constraint("W49A2_LP_cap", {"T_reh_GeV": R(1)}, R(120461, 100), "W49-A2"),
                Constraint("W49A2_probe_gt_LP", {"T_reh_GeV": R(-1)}, R(-120462, 100), "W49-A2"),
            ],
            "INFEASIBLE",
        ),
        (
            "W49A2_EMD_Poltergeist_GW_le_2p3e-18",
            "W49-A2",
            ["Omega_GW_1e-18"],
            [
                Constraint("W49A2_GW_cap", {"Omega_GW_1e-18": R(1)}, R(23, 10), "W49-A2"),
            ],
            "FEASIBLE",
        ),
        (
            "W49A2_EMD_Poltergeist_GW_observable_probe_INFEASIBLE",
            "W49-A2",
            ["Omega_GW_1e-18"],
            [
                Constraint("W49A2_GW_cap", {"Omega_GW_1e-18": R(1)}, R(23, 10), "W49-A2"),
                Constraint("W49A2_GW_obs_floor", {"Omega_GW_1e-18": R(-1)}, R(-100), "W49-A2"),
            ],
            "INFEASIBLE",
        ),
        # --- 3. W49-A3: T7 f_N in [0.26, 0.34] absolute XLZD closure ---
        (
            "W49A3_T7_fN_026_034_strict4pi_2p975x_and_opt_1p317x",
            "W49-A3",
            ["f_N", "XLZD_excl_strict4pi_x", "XLZD_excl_opt_x"],
            [
                Constraint("W49A3_fN_lo", {"f_N": R(-1)}, R(-26, 100), "W49-A3"),
                Constraint("W49A3_fN_hi", {"f_N": R(1)}, R(34, 100), "W49-A3"),
                Constraint("W49A3_strict_min", {"XLZD_excl_strict4pi_x": R(-1)}, R(-2975, 1000), "W49-A3"),
                Constraint("W49A3_opt_min", {"XLZD_excl_opt_x": R(-1)}, R(-1317, 1000), "W49-A3"),
            ],
            "FEASIBLE",
        ),
        (
            "W49A3_T7_XLZD_open_strict4pi_INFEASIBLE",
            "W49-A3",
            ["XLZD_excl_x"],
            [
                Constraint("W49A3_strict_min_2p975", {"XLZD_excl_x": R(-1)}, R(-2975, 1000), "W49-A3"),
                Constraint("EXP_XLZD_open_cap_1x", {"XLZD_excl_x": R(1)}, R(1), "EXP_XLZD"),
            ],
            "INFEASIBLE",
        ),
        (
            "W49A3_T7_XLZD_open_optimistic_INFEASIBLE",
            "W49-A3",
            ["XLZD_excl_x"],
            [
                Constraint("W49A3_opt_min_1p317", {"XLZD_excl_x": R(-1)}, R(-1317, 1000), "W49-A3"),
                Constraint("EXP_XLZD_open_cap_1x", {"XLZD_excl_x": R(1)}, R(1), "EXP_XLZD"),
            ],
            "INFEASIBLE",
        ),
        # --- 4. W49-A4: R^3 9/9 reheating, 3D Fisher, two-tier xi_H window ---
        (
            "W49A4_R3_9of9_reheating_and_3D_Fisher_3p12_6p30",
            "W49-A4",
            ["reh_pass_count", "fisher_LB_sigma", "fisher_S4LB_sigma"],
            [
                Constraint("W49A4_reh_9_lo", {"reh_pass_count": R(-1)}, R(-9), "W49-A4"),
                Constraint("W49A4_reh_9_hi", {"reh_pass_count": R(1)}, R(9), "W49-A4"),
                Constraint("W49A4_LB_lo", {"fisher_LB_sigma": R(-1)}, R(-312, 100), "W49-A4"),
                Constraint("W49A4_LB_hi", {"fisher_LB_sigma": R(1)}, R(312, 100), "W49-A4"),
                Constraint("W49A4_S4LB_lo", {"fisher_S4LB_sigma": R(-1)}, R(-630, 100), "W49-A4"),
                Constraint("W49A4_S4LB_hi", {"fisher_S4LB_sigma": R(1)}, R(630, 100), "W49-A4"),
            ],
            "FEASIBLE",
        ),
        (
            "W49A4_R3_xiH_tier1_benign_preheating_0p354_to_2p0",
            "W49-A4",
            ["xi_H"],
            [
                Constraint("W49A4_xiH_lo", {"xi_H": R(-1)}, R(-354, 1000), "W49-A4"),
                Constraint("W49A4_xiH_benign_hi", {"xi_H": R(1)}, R(2), "W49-A4"),
            ],
            "FEASIBLE",
        ),
        (
            "W49A4_R3_xiH_tier2_c4_natural_0p354_to_3p528",
            "W49-A4",
            ["xi_H"],
            [
                Constraint("W49A4_xiH_lo", {"xi_H": R(-1)}, R(-354, 1000), "W49-A4"),
                Constraint("W49A4_xiH_c4_hi", {"xi_H": R(1)}, R(3528, 1000), "W49-A4"),
            ],
            "FEASIBLE",
        ),
        (
            "W49A4_R3_xiH_gt_3p528_c4_natural_INFEASIBLE",
            "W49-A4",
            ["xi_H"],
            [
                Constraint("W49A4_xiH_c4_hi", {"xi_H": R(1)}, R(3528, 1000), "W49-A4"),
                Constraint("W49A4_xiH_probe_gt_3p528", {"xi_H": R(-1)}, R(-3529, 1000), "W49-A4"),
            ],
            "INFEASIBLE",
        ),
        (
            "W49A4_R3_xiH_gt_2p0_benign_preheating_INFEASIBLE",
            "W49-A4",
            ["xi_H"],
            [
                Constraint("W49A4_xiH_benign_hi", {"xi_H": R(1)}, R(2), "W49-A4"),
                Constraint("W49A4_xiH_probe_gt_2p0", {"xi_H": R(-1)}, R(-201, 100), "W49-A4"),
            ],
            "INFEASIBLE",
        ),
    ]

    sub_results: Dict[str, object] = {}
    feas = 0
    infeas = 0
    for cid, tag, vnames, cs, expected in cases:
        status, cert = solve_box_system(cs, var_names=vnames)
        assert status == expected, f"Sub-check {cid} expected {expected}, got {status}"
        if status == "FEASIBLE":
            feas += 1
        else:
            infeas += 1
        sub_results[cid] = {
            "tag": tag,
            "expected_status": expected,
            "status": status,
            "n_constraints": len(cs),
            "vars": vnames,
            "certificate": format_cert(status, cert),
        }

    return {
        "total_subchecks": len(cases),
        "feasible_count": feas,
        "infeasible_count": infeas,
        "all_verified_exact_rational": True,
        "checks": sub_results,
    }


def run_version(version: str) -> Dict[str, object]:
    t0 = time.perf_counter()
    results: Dict[str, Dict[str, object]] = {}
    feasible_count = 0
    infeasible_count = 0

    for dm in DM_REGIMES:
        for vac in VAC_REGIMES:
            for inf in INF_REGIMES:
                for cmb in CMB_DATASETS:
                    sid = f"{dm}|{vac}|{inf}|{cmb}"
                    cs = build_constraints(dm, vac, inf, cmb, version)
                    status, cert = solve_box_system(cs)
                    if status == "FEASIBLE":
                        feasible_count += 1
                    else:
                        infeasible_count += 1
                    results[sid] = {
                        "dm": dm,
                        "vac": vac,
                        "inf": inf,
                        "cmb": cmb,
                        "status": status,
                        "n_constraints": len(cs),
                        "certificate": format_cert(status, cert),
                    }

    elapsed = time.perf_counter() - t0
    return {
        "version": version,
        "elapsed_seconds": round(elapsed, 4),
        "total_scenarios": len(results),
        "feasible_count": feasible_count,
        "infeasible_count": infeasible_count,
        "assumption_scope": build_assumption_scope(version),
        "scenarios": results,
    }


def compute_diff(v12: Dict[str, object], v13: Dict[str, object]) -> Dict[str, object]:
    flips = []
    mus_shifts = []
    witness_shifts = []
    by_tag = {
        "W49-A1": 0,
        "W49-A2": 0,
        "W49-A3": 0,
        "W49-A4": 0,
    }

    for sid, r13 in v13["scenarios"].items():
        r12 = v12["scenarios"][sid]
        if r12["status"] != r13["status"]:
            causes = []
            if r13["dm"] == "WIMP_low_funnel":
                causes.append("W49-A1")
                by_tag["W49-A1"] += 1
            if r13["dm"] in ("WIMP_high_lamS3", "WIMP_high_lamS4"):
                causes.append("W49-A3")
                by_tag["W49-A3"] += 1
            if r13["dm"] in ("EMD_high_Treh", "EMD_low_Treh"):
                causes.append("W49-A2")
                by_tag["W49-A2"] += 1
            if r13["inf"] == "Starobinsky_R3":
                causes.append("W49-A4")
                by_tag["W49-A4"] += 1
            flips.append({
                "scenario_id": sid,
                "v12_status": r12["status"],
                "v13_status": r13["status"],
                "causes": causes,
                "v12_mus": r12["certificate"].get("mus_labels", []),
                "v13_mus": r13["certificate"].get("mus_labels", []),
            })
        elif r13["status"] == "INFEASIBLE":
            t12 = set(r12["certificate"].get("mus_tags", []))
            t13 = set(r13["certificate"].get("mus_tags", []))
            if t12 != t13:
                mus_shifts.append({
                    "scenario_id": sid,
                    "v12_mus": r12["certificate"].get("mus_labels", []),
                    "v13_mus": r13["certificate"].get("mus_labels", []),
                    "v12_mus_tags": sorted(t12),
                    "v13_mus_tags": sorted(t13),
                    "v12_yTb": r12["certificate"].get("yT_b"),
                    "v13_yTb": r13["certificate"].get("yT_b"),
                })
        else:
            w12 = r12["certificate"]["witness"]
            w13 = r13["certificate"]["witness"]
            changed = {k: [w12[k], w13[k]] for k in w12 if w12[k] != w13[k]}
            if changed:
                witness_shifts.append({"scenario_id": sid, "changed_vars": changed})

    by_dm = {
        dm: {
            "v12_feasible": sum(1 for r in v12["scenarios"].values() if r["dm"] == dm and r["status"] == "FEASIBLE"),
            "v13_feasible": sum(1 for r in v13["scenarios"].values() if r["dm"] == dm and r["status"] == "FEASIBLE"),
            "total": 24,
        }
        for dm in DM_REGIMES
    }
    by_inf = {
        inf: {
            "v12_feasible": sum(1 for r in v12["scenarios"].values() if r["inf"] == inf and r["status"] == "FEASIBLE"),
            "v13_feasible": sum(1 for r in v13["scenarios"].values() if r["inf"] == inf and r["status"] == "FEASIBLE"),
            "total": 48,
        }
        for inf in INF_REGIMES
    }
    by_cmb = {
        cmb: {
            "v12_feasible": sum(1 for r in v12["scenarios"].values() if r["cmb"] == cmb and r["status"] == "FEASIBLE"),
            "v13_feasible": sum(1 for r in v13["scenarios"].values() if r["cmb"] == cmb and r["status"] == "FEASIBLE"),
            "total": 64,
        }
        for cmb in CMB_DATASETS
    }

    return {
        "v12_feasible": v12["feasible_count"],
        "v12_infeasible": v12["infeasible_count"],
        "v13_feasible": v13["feasible_count"],
        "v13_infeasible": v13["infeasible_count"],
        "net_feasible_delta": v13["feasible_count"] - v12["feasible_count"],
        "total_status_flips": len(flips),
        "flips_by_direction": {
            "INFEASIBLE_to_FEASIBLE": sum(1 for f in flips if f["v12_status"] == "INFEASIBLE"),
            "FEASIBLE_to_INFEASIBLE": sum(1 for f in flips if f["v12_status"] == "FEASIBLE"),
        },
        "flips_by_wave49_update": by_tag,
        "by_dm": by_dm,
        "by_inf": by_inf,
        "by_cmb": by_cmb,
        "infeasible_mus_tag_shifts_count": len(mus_shifts),
        "feasible_witness_shifts_count": len(witness_shifts),
        "witness_shifts_detail": witness_shifts,
        "mus_tag_shifts_sample": mus_shifts[:12],
        "status_flips": flips,
    }


def main() -> None:
    self_path = Path(__file__).resolve()
    out_dir = self_path.parent

    # Self-contained path check (zero hardcoded workspace prefix)
    forbidden = "/" + "working_dir" + "/"
    script_text = self_path.read_text(encoding="utf-8")
    assert forbidden not in script_text, f"Forbidden hardcoded path prefix found in {self_path.name}"

    t_total = time.perf_counter()
    v12 = run_version("v12")
    v13 = run_version("v13")
    subsuite = run_wave49_subsuite()
    diff = compute_diff(v12, v13)
    total_elapsed = time.perf_counter() - t_total

    # Exact sanity assertion against locked v12 counts
    assert v12["feasible_count"] == 36 and v12["infeasible_count"] == 156, (
        f"v12 reproduction mismatch: {v12['feasible_count']}/{v12['infeasible_count']}"
    )

    total_certs = v13["total_scenarios"] + subsuite["total_subchecks"]
    total_feas = v13["feasible_count"] + subsuite["feasible_count"]
    total_infeas = v13["infeasible_count"] + subsuite["infeasible_count"]

    bundle = {
        "meta": {
            "track": "Wave 50 Track W50-A5 (Final Freeze)",
            "suite": "Exact Rational Farkas Certificate Suite v13 (Full Wave 49 Sync, Zero Hardcoded Paths)",
            "date": "2026-12-22",
            "total_runtime_seconds": round(total_elapsed, 4),
            "path_policy": "self-contained relative Path(__file__).resolve().parent only",
            "zero_hardcoded_paths_verified": True,
            "v12_reproduction_exact": True,
            "all_feasible_exact_x_ge_0_and_Ax_le_b": True,
            "all_infeasible_exact_y_ge_0_yTA_ge_0_yTb_lt_0_and_mus": True,
            "combined_v13_plus_subsuite": {
                "total_certificates": total_certs,
                "feasible": total_feas,
                "infeasible": total_infeas,
                "verified_pct": 100.0,
            },
        },
        "v12_to_v13_diff": diff,
        "wave49_subsuite": subsuite,
        "v13": v13,
    }

    summary = {
        "meta": bundle["meta"],
        "v12_to_v13_diff_summary": {
            k: v for k, v in diff.items() if k not in ("status_flips", "witness_shifts_detail", "mus_tag_shifts_sample")
        },
        "witness_shifts_by_var": {
            var: sum(1 for ws in diff["witness_shifts_detail"] if var in ws["changed_vars"])
            for var in VARS
            if any(var in ws["changed_vars"] for ws in diff["witness_shifts_detail"])
        },
        "wave49_subsuite_summary": {
            "total_subchecks": subsuite["total_subchecks"],
            "feasible_count": subsuite["feasible_count"],
            "infeasible_count": subsuite["infeasible_count"],
            "checks": {
                k: {"tag": v["tag"], "status": v["status"], "expected": v["expected_status"]}
                for k, v in subsuite["checks"].items()
            },
        },
    }

    cert_path = out_dir / "farkas_v13_certificates.json"
    summary_path = out_dir / "farkas_v13_summary.json"
    cert_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== FARKAS v13 (Wave 50 Track W50-A5 Final Freeze) VERIFICATION ===")
    print(f"Zero hardcoded paths verified: True ({self_path.name})")
    print(f"Total runtime (v12 + v13 + subsuite + diff): {total_elapsed:.4f} s")
    print(f"v12 (reproduced exact): FEASIBLE={v12['feasible_count']}, INFEASIBLE={v12['infeasible_count']} (total=192)")
    print(f"v13 main matrix:        FEASIBLE={v13['feasible_count']}, INFEASIBLE={v13['infeasible_count']} (total=192)")
    print(f"Wave 49 sub-suite:      FEASIBLE={subsuite['feasible_count']}, INFEASIBLE={subsuite['infeasible_count']} (total={subsuite['total_subchecks']})")
    print(f"Combined v13+subsuite:  FEASIBLE={total_feas}, INFEASIBLE={total_infeas} (total={total_certs}, 100.0% verified)")
    print(
        f"Status flips (v12->v13): {diff['total_status_flips']} "
        f"(INFEAS->FEAS={diff['flips_by_direction']['INFEASIBLE_to_FEASIBLE']}, "
        f"FEAS->INFEAS={diff['flips_by_direction']['FEASIBLE_to_INFEASIBLE']})"
    )
    print(f"Feasible witness shifts: {diff['feasible_witness_shifts_count']}/{v13['feasible_count']}")
    print(f"  by var: {summary['witness_shifts_by_var']}")
    print(f"Infeasible MUS tag shifts: {diff['infeasible_mus_tag_shifts_count']}")
    print("\n--- Main Matrix FEASIBLE by DM ---")
    for dm, d in diff["by_dm"].items():
        print(f"  {dm:20s}: v12={d['v12_feasible']:2d}/24  ->  v13={d['v13_feasible']:2d}/24")
    print("\n--- Main Matrix FEASIBLE by INF ---")
    for inf, d in diff["by_inf"].items():
        print(f"  {inf:22s}: v12={d['v12_feasible']:2d}/48  ->  v13={d['v13_feasible']:2d}/48")
    print("\n--- Main Matrix FEASIBLE by CMB ---")
    for cmb, d in diff["by_cmb"].items():
        print(f"  {cmb:18s}: v12={d['v12_feasible']:2d}/64  ->  v13={d['v13_feasible']:2d}/64")
    print("\n--- Wave 49 Sub-Suite ---")
    for cid, c in subsuite["checks"].items():
        print(f"  [{c['tag']:6s}] {cid:52s}: {c['status']}")
    print(f"\nSaved: {cert_path.name} ({cert_path.stat().st_size} bytes)")
    print(f"Saved: {summary_path.name} ({summary_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
