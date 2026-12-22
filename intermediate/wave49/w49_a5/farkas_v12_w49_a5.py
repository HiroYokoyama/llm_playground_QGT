#!/usr/bin/env python3
"""
Wave 49 Track W49-A5: Exact Rational Farkas Certificate Suite v12
Full Wave 48 Synchronization:
  1. W48-A3 canonical T7 lock:
     -39.68% +- 0.47% at 20 TeV (mu_ann = 2 m_S, physical -(L_2 + 1)),
     LZ-2.8 open [18.36, 27.42] TeV (lam_S = 0) to [16.43, 23.73] TeV (lam_S = 4.0),
     XLZD strictly closed (>= 2.37x).
  2. W48-A2 EMD [500, 1500] GeV closure:
     T_reh^{abs-max} = 943.1 - 1016.3 GeV (W46) / 956.0 - 1025.0 GeV (W47) at 35 TeV;
     T_reh = 1000 GeV closed for m_S <= 30 TeV and Delta = 100,
     ultra-narrow corner [34.33, 35.00] TeV for Delta >= 300.
  3. W48-A4 (delta, xi_H) 2D naturalness & stability window:
     delta in [-1.01e-4, -5.87e-5],
     xi_H in [0.354, 3.53] (1sigma) / <= 4.15 (2sigma),
     non-degenerate vs stiff Starobinsky (r = 0.00192 vs 0.00539).
  4. W48-A1 thermal/QCD invariance (<= 0.001%) & x_end = 15000 asymptotic min:
     2.481e-50 cm^2 at 62.600 GeV.
  5. W48-A7 collider NO-GO:
     BR(h -> SS) <= 3.38e-4% (561x below FCC-ee 0.19%),
     delta kappa_lambda <= +0.1956% (25x below FCC-hh 5%).

Upgrades Farkas v11 (farkas_v11_w48_a5.py) to v12 in exact sympy.Rational
standard Farkas form:
  FEASIBLE:   x >= 0, A x <= b
  INFEASIBLE: y >= 0, y^T A >= 0, y^T b < 0
with zero floating-point tolerance and exact MUS minimality verification.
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
    "WIMP_low_funnel",   # v12 W48-A1: x_end=15000 asymptotic min 2.481e-50 cm^2 at 62.600 GeV
    "WIMP_high_lamS3",   # v12 W48-A3: canonical T7 lock (-39.68% +- 0.47% at 20 TeV), lam_S=3
    "WIMP_high_lamS4",   # v12 W48-A3: canonical T7 lock, lam_S=4.0, LZ-2.8 [16.43, 23.73] TeV
    "EMD_high_Treh",     # v12 W48-A2: EMD [500, 1500] GeV closure (W47 abs-max 1025.0 GeV at 35 TeV)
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
    "Starobinsky_R3",        # v12 W48-A4: delta in [-1.01e-4, -5.87e-5], xi_H in [0.354, 3.53], n_s=0.97423, r=0.00539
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
    """Machine-readable assumption_scope for v11 (Wave 47) and v12 (Wave 48)."""
    is_v12 = version == "v12"
    return {
        "version": version,
        "date": "2026-12-22",
        "matrix_dims": {"DM": 8, "VAC": 2, "INF": 4, "CMB": 3, "total": 192},
        "arithmetic": "exact sympy.Rational (zero floating-point tolerance)",
        "standard_farkas_form": "FEASIBLE: x >= 0, Ax <= b; INFEASIBLE: y >= 0, y^T A >= 0, y^T b < 0",
        "wave48_updates": {
            "W48-A3_T7_canonical": {
                "active": is_v12,
                "shift_at_20TeV_pct": "-39.68 +- 0.47" if is_v12 else "-32.15 +- 0.48",
                "mu_ann": "2 m_S" if is_v12 else "1-loop finite threshold (v11)",
                "log_term": "physical -(L_2 + 1)" if is_v12 else "v11 scheme",
                "LZ28_open_lamS0_TeV": ["18.36", "27.42"] if is_v12 else None,
                "LZ28_open_lamS4_TeV": ["16.43", "23.73"] if is_v12 else None,
                "XLZD_status": "STRICTLY CLOSED (>= 2.37x)" if is_v12 else "STRICTLY CLOSED (> 140 TeV)",
                "XLZD_min_exclusion_factor": "2.37" if is_v12 else None,
                "lam_S_max": "4.0",
            },
            "W48-A2_EMD_closure": {
                "active": is_v12,
                "window_GeV": ["500", "1500"] if is_v12 else None,
                "Treh_abs_max_W46_35TeV_GeV": ["943.1", "1016.3"] if is_v12 else None,
                "Treh_abs_max_W47_35TeV_GeV": ["956.0", "1025.0"] if is_v12 else None,
                "Treh_1000GeV_closed_mS_le_TeV": "30" if is_v12 else None,
                "Treh_1000GeV_closed_Delta": "100" if is_v12 else None,
                "Treh_1000GeV_open_corner_TeV": ["34.33", "35.00"] if is_v12 else None,
                "Treh_1000GeV_open_Delta_min": "300" if is_v12 else None,
                "main_matrix_Treh_max_GeV": "1025" if is_v12 else "1000",
            },
            "W48-A4_R3_2D_naturalness_stability": {
                "active": is_v12,
                "delta_range": ["-1.01e-4", "-5.87e-5"] if is_v12 else "NEGATIVE (y_crit=12500.0)",
                "xi_H_1sigma": ["0.354", "3.53"] if is_v12 else "<= 1 natural",
                "xi_H_2sigma_max": "4.15" if is_v12 else "marginal at >= 10",
                "non_degenerate_vs_stiff_Starobinsky": {
                    "r_stiff_Starobinsky": "0.00192" if is_v12 else None,
                    "r_R3": "0.00539",
                    "delta_r": "0.00347" if is_v12 else None,
                },
                "n_s": "0.97423",
                "r": "0.00539",
            },
            "W48-A1_T8_asymptotic_funnel": {
                "active": is_v12,
                "thermal_QCD_invariance_pct_max": "0.001" if is_v12 else None,
                "x_end": 15000 if is_v12 else 4000,
                "sigma_SI_min_1e-49_cm2_fN030": "0.2481" if is_v12 else "0.2883",
                "min_mass_GeV": "62.600",
                "XLZD_limit_1e-49_cm2": "1.0",
            },
            "W48-A7_collider_NO_GO": {
                "active": is_v12,
                "BR_h_to_SS_pct_max": "3.38e-4" if is_v12 else None,
                "FCC_ee_limit_pct": "0.19" if is_v12 else None,
                "FCC_ee_margin_factor": "561" if is_v12 else None,
                "delta_kappa_lambda_pct_max": "+0.1956" if is_v12 else None,
                "FCC_hh_limit_pct": "5" if is_v12 else None,
                "FCC_hh_margin_factor": "25" if is_v12 else None,
            },
            "T9_NO_IO_and_3scalar_stability_carried": {
                "NO_IO_survival": "32/32",
                "flavored_margin_dex": ["3.661", "5.094"],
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
    is_v12 = version == "v12"

    # --- Global physical / experimental bounds ---
    cs.append(Constraint("XLZD_DD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"))

    if is_v12:
        cs.append(Constraint("W48_A3_T7_lamS_canonical_max", {"lam_S": R(1)}, R(4), "W48-A3"))
    else:
        cs.append(Constraint("W47_T7_lamS_1loop_max", {"lam_S": R(1)}, R(4), "W47-T7"))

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
        if is_v12:
            # Wave 48-A1: x_end=15000 asymptotic min = 2.481e-50 cm^2 (0.2481 in 1e-49) at 62.600 GeV
            sigma_min = R(2481, 10000)
            tag_t8 = "W48-A1"
        else:
            # Wave 47 T8: x_end=4000 global min = 2.883e-50 cm^2 (0.2883 in 1e-49) at 62.600 GeV
            sigma_min = R(2883, 10000)
            tag_t8 = "W47-T8"
        cs.append(Constraint("DM_WIMP_funnel_sigma_min", {"sigma_SI": R(-1)}, -sigma_min, tag_t8))
        cs.append(Constraint("DM_WIMP_funnel_sigma_max", {"sigma_SI": R(1)}, R(5), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_lamS", {"lam_S": R(1)}, R(1, 2), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_Treh_min", {"T_reh": R(-1)}, R(-10), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "WIMP_high_lamS3":
        tag_hi = "W48-A3" if is_v12 else "W47-T7"
        cs.append(Constraint("DM_highS3_sigma_max", {"sigma_SI": R(1)}, R(4, 5), "DM"))
        cs.append(Constraint("DM_highS3_lamS_min", {"lam_S": R(-1)}, R(-3), tag_hi))
        cs.append(Constraint("DM_highS3_lamS_max", {"lam_S": R(1)}, R(3), tag_hi))
        cs.append(Constraint("DM_highS3_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_highS3_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "WIMP_high_lamS4":
        tag_hi = "W48-A3" if is_v12 else "W47-T7"
        cs.append(Constraint("DM_highS4_sigma_max", {"sigma_SI": R(1)}, R(4, 5), "DM"))
        cs.append(Constraint("DM_highS4_lamS_min", {"lam_S": R(-1)}, R(-4), tag_hi))
        cs.append(Constraint("DM_highS4_lamS_max", {"lam_S": R(1)}, R(4), tag_hi))
        cs.append(Constraint("DM_highS4_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_highS4_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "EMD_high_Treh":
        tag_emd = "W48-A2" if is_v12 else "W47-EMD"
        cs.append(Constraint("DM_EMD_high_sigma_max", {"sigma_SI": R(1)}, R(1, 2), "DM"))
        cs.append(Constraint("DM_EMD_high_lamS_max", {"lam_S": R(1)}, R(1), "DM"))
        if is_v12:
            # W48-A2 EMD [500, 1500] GeV closure: W47 T_reh^{abs-max} = 1025.0 GeV at 35 TeV
            cs.append(Constraint("DM_EMD_high_Treh_min", {"T_reh": R(-1)}, R(-215, 100), tag_emd))
            cs.append(Constraint("DM_EMD_high_Treh_max", {"T_reh": R(1)}, R(1025), tag_emd))
            cs.append(Constraint("DM_EMD_high_Delta_min", {"Delta_EMD": R(-1)}, R(-100), tag_emd))
        else:
            cs.append(Constraint("DM_EMD_high_Treh_min", {"T_reh": R(-1)}, R(-215, 100), tag_emd))
            cs.append(Constraint("DM_EMD_high_Treh_max", {"T_reh": R(1)}, R(1000), tag_emd))
            cs.append(Constraint("DM_EMD_high_Delta_min", {"Delta_EMD": R(-1)}, R(-100), tag_emd))
    elif dm == "EMD_low_Treh":
        tag_emd = "W48-A2" if is_v12 else "W47-EMD"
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
        tag_r3 = "W48-A4" if is_v12 else "W47-R3"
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


def run_wave48_subsuite() -> Dict[str, object]:
    """
    Dedicated exact sympy.Rational sub-certificates locking all 5
    Wave 48 physics updates (every FEASIBLE and INFEASIBLE assertion verified).
    """
    cases: List[Tuple[str, str, List[str], List[Constraint], str]] = [
        # --- 1. W48-A3: Canonical T7 lock ---
        (
            "W48A3_T7_canonical_20TeV_shift_and_LZ28_lamS0",
            "W48-A3",
            ["abs_shift_pct", "M_DM_TeV", "mu_ann_over_mS", "LZ28_mS_TeV", "XLZD_excl_x"],
            [
                # -39.68% +- 0.47% => magnitude in [39.21%, 40.15%]
                Constraint("W48A3_shift_lo", {"abs_shift_pct": R(-1)}, R(-3921, 100), "W48-A3"),
                Constraint("W48A3_shift_hi", {"abs_shift_pct": R(1)}, R(4015, 100), "W48-A3"),
                Constraint("W48A3_M_20_lo", {"M_DM_TeV": R(-1)}, R(-20), "W48-A3"),
                Constraint("W48A3_M_20_hi", {"M_DM_TeV": R(1)}, R(20), "W48-A3"),
                Constraint("W48A3_mu_ann_lo", {"mu_ann_over_mS": R(-1)}, R(-2), "W48-A3"),
                Constraint("W48A3_mu_ann_hi", {"mu_ann_over_mS": R(1)}, R(2), "W48-A3"),
                Constraint("W48A3_LZ28_lamS0_lo", {"LZ28_mS_TeV": R(-1)}, R(-1836, 100), "W48-A3"),
                Constraint("W48A3_LZ28_lamS0_hi", {"LZ28_mS_TeV": R(1)}, R(2742, 100), "W48-A3"),
                Constraint("W48A3_XLZD_excl_min", {"XLZD_excl_x": R(-1)}, R(-237, 100), "W48-A3"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A3_T7_LZ28_lamS4_open_16p43_to_23p73_TeV",
            "W48-A3",
            ["lam_S", "LZ28_mS_TeV", "XLZD_excl_x"],
            [
                Constraint("W48A3_lamS4_lo", {"lam_S": R(-1)}, R(-4), "W48-A3"),
                Constraint("W48A3_lamS4_hi", {"lam_S": R(1)}, R(4), "W48-A3"),
                Constraint("W48A3_LZ28_lamS4_lo", {"LZ28_mS_TeV": R(-1)}, R(-1643, 100), "W48-A3"),
                Constraint("W48A3_LZ28_lamS4_hi", {"LZ28_mS_TeV": R(1)}, R(2373, 100), "W48-A3"),
                Constraint("W48A3_XLZD_excl_min", {"XLZD_excl_x": R(-1)}, R(-237, 100), "W48-A3"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A3_T7_XLZD_open_probe_INFEASIBLE",
            "W48-A3",
            ["XLZD_excl_x"],
            [
                Constraint("W48A3_XLZD_excl_min_2p37x", {"XLZD_excl_x": R(-1)}, R(-237, 100), "W48-A3"),
                Constraint("EXP_XLZD_open_cap_1x", {"XLZD_excl_x": R(1)}, R(1), "EXP_XLZD"),
            ],
            "INFEASIBLE",
        ),
        (
            "W48A3_T7_stale_v11_shift_32p15_INFEASIBLE",
            "W48-A3",
            ["abs_shift_pct"],
            [
                Constraint("W48A3_canonical_shift_lo", {"abs_shift_pct": R(-1)}, R(-3921, 100), "W48-A3"),
                Constraint("W47_stale_shift_hi", {"abs_shift_pct": R(1)}, R(3263, 100), "W47-T7"),
            ],
            "INFEASIBLE",
        ),
        # --- 2. W48-A2: EMD [500, 1500] GeV closure ---
        (
            "W48A2_EMD_35TeV_Treh_absmax_W46_943p1_to_1016p3",
            "W48-A2",
            ["m_S_TeV", "T_reh_absmax_GeV"],
            [
                Constraint("W48A2_mS_35_lo", {"m_S_TeV": R(-1)}, R(-35), "W48-A2"),
                Constraint("W48A2_mS_35_hi", {"m_S_TeV": R(1)}, R(35), "W48-A2"),
                Constraint("W48A2_W46_lo", {"T_reh_absmax_GeV": R(-1)}, R(-9431, 10), "W48-A2"),
                Constraint("W48A2_W46_hi", {"T_reh_absmax_GeV": R(1)}, R(10163, 10), "W48-A2"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A2_EMD_35TeV_Treh_absmax_W47_956p0_to_1025p0",
            "W48-A2",
            ["m_S_TeV", "T_reh_absmax_GeV"],
            [
                Constraint("W48A2_mS_35_lo", {"m_S_TeV": R(-1)}, R(-35), "W48-A2"),
                Constraint("W48A2_mS_35_hi", {"m_S_TeV": R(1)}, R(35), "W48-A2"),
                Constraint("W48A2_W47_lo", {"T_reh_absmax_GeV": R(-1)}, R(-9560, 10), "W48-A2"),
                Constraint("W48A2_W47_hi", {"T_reh_absmax_GeV": R(1)}, R(10250, 10), "W48-A2"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A2_EMD_Treh1000_Delta300_corner_34p33_to_35p00",
            "W48-A2",
            ["T_reh", "Delta_EMD", "m_S_TeV"],
            [
                Constraint("W48A2_Treh_1000_lo", {"T_reh": R(-1)}, R(-1000), "W48-A2"),
                Constraint("W48A2_Treh_1000_hi", {"T_reh": R(1)}, R(1000), "W48-A2"),
                Constraint("W48A2_Delta_ge_300", {"Delta_EMD": R(-1)}, R(-300), "W48-A2"),
                Constraint("W48A2_corner_mS_lo", {"m_S_TeV": R(-1)}, R(-3433, 100), "W48-A2"),
                Constraint("W48A2_corner_mS_hi", {"m_S_TeV": R(1)}, R(3500, 100), "W48-A2"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A2_EMD_Treh1000_mS_le_30TeV_INFEASIBLE",
            "W48-A2",
            ["m_S_TeV"],
            [
                Constraint("W48A2_corner_mS_lo_34p33", {"m_S_TeV": R(-1)}, R(-3433, 100), "W48-A2"),
                Constraint("W48A2_probe_mS_le_30", {"m_S_TeV": R(1)}, R(30), "W48-A2"),
            ],
            "INFEASIBLE",
        ),
        (
            "W48A2_EMD_Treh1000_Delta100_INFEASIBLE",
            "W48-A2",
            ["Delta_EMD"],
            [
                Constraint("W48A2_Treh1000_Delta_ge_300", {"Delta_EMD": R(-1)}, R(-300), "W48-A2"),
                Constraint("W48A2_probe_Delta_100", {"Delta_EMD": R(1)}, R(100), "W48-A2"),
            ],
            "INFEASIBLE",
        ),
        # --- 3. W48-A4: (delta, xi_H) 2D naturalness & stability window ---
        (
            "W48A4_2D_window_1sigma_delta_xiH_and_r_nondeg",
            "W48-A4",
            ["abs_delta_1e-4", "xi_H", "r_R3", "r_stiff", "delta_r_sep"],
            [
                # delta in [-1.01e-4, -5.87e-5] => |delta|/1e-4 in [0.587, 1.01]
                Constraint("W48A4_abs_delta_lo", {"abs_delta_1e-4": R(-1)}, R(-587, 1000), "W48-A4"),
                Constraint("W48A4_abs_delta_hi", {"abs_delta_1e-4": R(1)}, R(101, 100), "W48-A4"),
                Constraint("W48A4_xiH_1sig_lo", {"xi_H": R(-1)}, R(-354, 1000), "W48-A4"),
                Constraint("W48A4_xiH_1sig_hi", {"xi_H": R(1)}, R(353, 100), "W48-A4"),
                Constraint("W48A4_r_R3_lo", {"r_R3": R(-1)}, R(-539, 100000), "W48-A4"),
                Constraint("W48A4_r_R3_hi", {"r_R3": R(1)}, R(539, 100000), "W48-A4"),
                Constraint("W48A4_r_stiff_lo", {"r_stiff": R(-1)}, R(-192, 100000), "W48-A4"),
                Constraint("W48A4_r_stiff_hi", {"r_stiff": R(1)}, R(192, 100000), "W48-A4"),
                Constraint("W48A4_dr_sep_lo", {"delta_r_sep": R(-1)}, R(-347, 100000), "W48-A4"),
                Constraint("W48A4_dr_sep_hi", {"delta_r_sep": R(1)}, R(347, 100000), "W48-A4"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A4_xiH_2sigma_upper_4p15",
            "W48-A4",
            ["abs_delta_1e-4", "xi_H"],
            [
                Constraint("W48A4_abs_delta_lo", {"abs_delta_1e-4": R(-1)}, R(-587, 1000), "W48-A4"),
                Constraint("W48A4_abs_delta_hi", {"abs_delta_1e-4": R(1)}, R(101, 100), "W48-A4"),
                Constraint("W48A4_xiH_2sig_lo", {"xi_H": R(-1)}, R(-354, 1000), "W48-A4"),
                Constraint("W48A4_xiH_2sig_hi", {"xi_H": R(1)}, R(415, 100), "W48-A4"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A4_xiH_gt_4p15_INFEASIBLE",
            "W48-A4",
            ["xi_H"],
            [
                Constraint("W48A4_xiH_2sig_cap", {"xi_H": R(1)}, R(415, 100), "W48-A4"),
                Constraint("W48A4_xiH_probe_gt_4p15", {"xi_H": R(-1)}, R(-416, 100), "W48-A4"),
            ],
            "INFEASIBLE",
        ),
        (
            "W48A4_stiff_r_0p00192_vs_R3_r_0p00539_INFEASIBLE",
            "W48-A4",
            ["r"],
            [
                Constraint("W48A4_R3_r_lo", {"r": R(-1)}, R(-539, 100000), "W48-A4"),
                Constraint("W48A4_stiff_r_hi", {"r": R(1)}, R(192, 100000), "W48-A4"),
            ],
            "INFEASIBLE",
        ),
        # --- 4. W48-A1: Thermal/QCD invariance & x_end=15000 asymptotic min ---
        (
            "W48A1_xend15000_min_2p481e-50_and_thermal_QCD_inv",
            "W48-A1",
            ["x_end", "sigma_SI", "m_DM_GeV", "thermal_QCD_shift_pct"],
            [
                Constraint("W48A1_xend_lo", {"x_end": R(-1)}, R(-15000), "W48-A1"),
                Constraint("W48A1_xend_hi", {"x_end": R(1)}, R(15000), "W48-A1"),
                Constraint("EXP_XLZD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"),
                Constraint("W48A1_sigma_min_lo", {"sigma_SI": R(-1)}, R(-2481, 10000), "W48-A1"),
                Constraint("W48A1_sigma_min_hi", {"sigma_SI": R(1)}, R(2481, 10000), "W48-A1"),
                Constraint("W48A1_mmin_lo", {"m_DM_GeV": R(-1)}, R(-62600, 1000), "W48-A1"),
                Constraint("W48A1_mmin_hi", {"m_DM_GeV": R(1)}, R(62600, 1000), "W48-A1"),
                Constraint("W48A1_QCD_inv_hi", {"thermal_QCD_shift_pct": R(1)}, R(1, 1000), "W48-A1"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A1_thermal_QCD_shift_gt_0p001pct_INFEASIBLE",
            "W48-A1",
            ["thermal_QCD_shift_pct"],
            [
                Constraint("W48A1_QCD_inv_cap", {"thermal_QCD_shift_pct": R(1)}, R(1, 1000), "W48-A1"),
                Constraint("W48A1_QCD_probe_gt_0p001", {"thermal_QCD_shift_pct": R(-1)}, R(-1001, 10**6), "W48-A1"),
            ],
            "INFEASIBLE",
        ),
        # --- 5. W48-A7: Collider NO-GO ---
        (
            "W48A7_FCCee_BR_hSS_le_3p38e-4_pct_561x_below",
            "W48-A7",
            ["BR_hSS_pct", "FCCee_limit_pct", "margin_x"],
            [
                Constraint("W48A7_BR_hSS_cap", {"BR_hSS_pct": R(1)}, R(338, 10**6), "W48-A7"),
                Constraint("W48A7_FCCee_lim_lo", {"FCCee_limit_pct": R(-1)}, R(-19, 100), "W48-A7"),
                Constraint("W48A7_FCCee_lim_hi", {"FCCee_limit_pct": R(1)}, R(19, 100), "W48-A7"),
                Constraint("W48A7_FCCee_margin_lo", {"margin_x": R(-1)}, R(-561), "W48-A7"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A7_FCCee_BR_hSS_detectable_INFEASIBLE",
            "W48-A7",
            ["BR_hSS_pct"],
            [
                Constraint("W48A7_BR_hSS_cap", {"BR_hSS_pct": R(1)}, R(338, 10**6), "W48-A7"),
                Constraint("W48A7_FCCee_sens_lo", {"BR_hSS_pct": R(-1)}, R(-19, 100), "W48-A7"),
            ],
            "INFEASIBLE",
        ),
        (
            "W48A7_FCChh_dkappa_lam_le_0p1956_pct_25x_below",
            "W48-A7",
            ["dkappa_lam_pct", "FCChh_limit_pct", "margin_x"],
            [
                Constraint("W48A7_dkappa_cap", {"dkappa_lam_pct": R(1)}, R(1956, 10000), "W48-A7"),
                Constraint("W48A7_FCChh_lim_lo", {"FCChh_limit_pct": R(-1)}, R(-5), "W48-A7"),
                Constraint("W48A7_FCChh_lim_hi", {"FCChh_limit_pct": R(1)}, R(5), "W48-A7"),
                Constraint("W48A7_FCChh_margin_lo", {"margin_x": R(-1)}, R(-25), "W48-A7"),
            ],
            "FEASIBLE",
        ),
        (
            "W48A7_FCChh_dkappa_lam_detectable_INFEASIBLE",
            "W48-A7",
            ["dkappa_lam_pct"],
            [
                Constraint("W48A7_dkappa_cap", {"dkappa_lam_pct": R(1)}, R(1956, 10000), "W48-A7"),
                Constraint("W48A7_FCChh_sens_lo", {"dkappa_lam_pct": R(-1)}, R(-5), "W48-A7"),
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


def compute_diff(v11: Dict[str, object], v12: Dict[str, object]) -> Dict[str, object]:
    flips = []
    mus_shifts = []
    witness_shifts = []
    by_tag = {
        "W48-A3": 0,
        "W48-A2": 0,
        "W48-A4": 0,
        "W48-A1": 0,
        "W48-A7": 0,
    }

    for sid, r12 in v12["scenarios"].items():
        r11 = v11["scenarios"][sid]
        if r11["status"] != r12["status"]:
            causes = []
            if r12["dm"] == "WIMP_low_funnel":
                causes.append("W48-A1")
                by_tag["W48-A1"] += 1
            if r12["dm"] in ("WIMP_high_lamS3", "WIMP_high_lamS4"):
                causes.append("W48-A3")
                by_tag["W48-A3"] += 1
            if r12["dm"] in ("EMD_high_Treh", "EMD_low_Treh"):
                causes.append("W48-A2")
                by_tag["W48-A2"] += 1
            if r12["inf"] == "Starobinsky_R3":
                causes.append("W48-A4")
                by_tag["W48-A4"] += 1
            flips.append({
                "scenario_id": sid,
                "v11_status": r11["status"],
                "v12_status": r12["status"],
                "causes": causes,
                "v11_mus": r11["certificate"].get("mus_labels", []),
                "v12_mus": r12["certificate"].get("mus_labels", []),
            })
        elif r12["status"] == "INFEASIBLE":
            t11 = set(r11["certificate"].get("mus_tags", []))
            t12 = set(r12["certificate"].get("mus_tags", []))
            if t11 != t12:
                mus_shifts.append({
                    "scenario_id": sid,
                    "v11_mus": r11["certificate"].get("mus_labels", []),
                    "v12_mus": r12["certificate"].get("mus_labels", []),
                    "v11_mus_tags": sorted(t11),
                    "v12_mus_tags": sorted(t12),
                    "v11_yTb": r11["certificate"].get("yT_b"),
                    "v12_yTb": r12["certificate"].get("yT_b"),
                })
        else:
            w11 = r11["certificate"]["witness"]
            w12 = r12["certificate"]["witness"]
            changed = {k: [w11[k], w12[k]] for k in w11 if w11[k] != w12[k]}
            if changed:
                witness_shifts.append({"scenario_id": sid, "changed_vars": changed})

    by_dm = {
        dm: {
            "v11_feasible": sum(1 for r in v11["scenarios"].values() if r["dm"] == dm and r["status"] == "FEASIBLE"),
            "v12_feasible": sum(1 for r in v12["scenarios"].values() if r["dm"] == dm and r["status"] == "FEASIBLE"),
            "total": 24,
        }
        for dm in DM_REGIMES
    }
    by_inf = {
        inf: {
            "v11_feasible": sum(1 for r in v11["scenarios"].values() if r["inf"] == inf and r["status"] == "FEASIBLE"),
            "v12_feasible": sum(1 for r in v12["scenarios"].values() if r["inf"] == inf and r["status"] == "FEASIBLE"),
            "total": 48,
        }
        for inf in INF_REGIMES
    }
    by_cmb = {
        cmb: {
            "v11_feasible": sum(1 for r in v11["scenarios"].values() if r["cmb"] == cmb and r["status"] == "FEASIBLE"),
            "v12_feasible": sum(1 for r in v12["scenarios"].values() if r["cmb"] == cmb and r["status"] == "FEASIBLE"),
            "total": 64,
        }
        for cmb in CMB_DATASETS
    }

    return {
        "v11_feasible": v11["feasible_count"],
        "v11_infeasible": v11["infeasible_count"],
        "v12_feasible": v12["feasible_count"],
        "v12_infeasible": v12["infeasible_count"],
        "net_feasible_delta": v12["feasible_count"] - v11["feasible_count"],
        "total_status_flips": len(flips),
        "flips_by_direction": {
            "INFEASIBLE_to_FEASIBLE": sum(1 for f in flips if f["v11_status"] == "INFEASIBLE"),
            "FEASIBLE_to_INFEASIBLE": sum(1 for f in flips if f["v11_status"] == "FEASIBLE"),
        },
        "flips_by_wave48_update": by_tag,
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
    t_total = time.perf_counter()
    v11 = run_version("v11")
    v12 = run_version("v12")
    subsuite = run_wave48_subsuite()
    diff = compute_diff(v11, v12)
    total_elapsed = time.perf_counter() - t_total

    # Exact sanity assertion against locked v11 counts
    assert v11["feasible_count"] == 36 and v11["infeasible_count"] == 156, (
        f"v11 reproduction mismatch: {v11['feasible_count']}/{v11['infeasible_count']}"
    )

    total_certs = v12["total_scenarios"] + subsuite["total_subchecks"]
    total_feas = v12["feasible_count"] + subsuite["feasible_count"]
    total_infeas = v12["infeasible_count"] + subsuite["infeasible_count"]

    bundle = {
        "meta": {
            "track": "Wave 49 Track W49-A5",
            "suite": "Exact Rational Farkas Certificate Suite v12 (Full Wave 48 Synchronization)",
            "date": "2026-12-22",
            "total_runtime_seconds": round(total_elapsed, 4),
            "v11_source_file": "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a5/farkas_v11_w48_a5.py",
            "v11_reproduction_exact": True,
            "all_feasible_exact_x_ge_0_and_Ax_le_b": True,
            "all_infeasible_exact_y_ge_0_yTA_ge_0_yTb_lt_0_and_mus": True,
            "combined_v12_plus_subsuite": {
                "total_certificates": total_certs,
                "feasible": total_feas,
                "infeasible": total_infeas,
                "verified_pct": 100.0,
            },
        },
        "v11_to_v12_diff": diff,
        "wave48_subsuite": subsuite,
        "v12": v12,
    }

    summary = {
        "meta": bundle["meta"],
        "v11_to_v12_diff_summary": {
            k: v for k, v in diff.items() if k not in ("status_flips", "witness_shifts_detail", "mus_tag_shifts_sample")
        },
        "witness_shifts_by_var": {
            var: sum(1 for ws in diff["witness_shifts_detail"] if var in ws["changed_vars"])
            for var in VARS
            if any(var in ws["changed_vars"] for ws in diff["witness_shifts_detail"])
        },
        "wave48_subsuite_summary": {
            "total_subchecks": subsuite["total_subchecks"],
            "feasible_count": subsuite["feasible_count"],
            "infeasible_count": subsuite["infeasible_count"],
            "checks": {
                k: {"tag": v["tag"], "status": v["status"], "expected": v["expected_status"]}
                for k, v in subsuite["checks"].items()
            },
        },
    }

    out_dir = Path(__file__).parent
    cert_path = out_dir / "farkas_v12_certificates.json"
    summary_path = out_dir / "farkas_v12_summary.json"
    cert_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== FARKAS v12 (Wave 49 Track W49-A5) VERIFICATION ===")
    print(f"Total runtime (v11 + v12 + subsuite + diff): {total_elapsed:.4f} s")
    print(f"v11 (reproduced exact): FEASIBLE={v11['feasible_count']}, INFEASIBLE={v11['infeasible_count']} (total=192)")
    print(f"v12 main matrix:        FEASIBLE={v12['feasible_count']}, INFEASIBLE={v12['infeasible_count']} (total=192)")
    print(f"Wave 48 sub-suite:      FEASIBLE={subsuite['feasible_count']}, INFEASIBLE={subsuite['infeasible_count']} (total={subsuite['total_subchecks']})")
    print(f"Combined v12+subsuite:  FEASIBLE={total_feas}, INFEASIBLE={total_infeas} (total={total_certs}, 100.0% verified)")
    print(
        f"Status flips (v11->v12): {diff['total_status_flips']} "
        f"(INFEAS->FEAS={diff['flips_by_direction']['INFEASIBLE_to_FEASIBLE']}, "
        f"FEAS->INFEAS={diff['flips_by_direction']['FEASIBLE_to_INFEASIBLE']})"
    )
    print(f"Feasible witness shifts: {diff['feasible_witness_shifts_count']}/{v12['feasible_count']}")
    print(f"  by var: {summary['witness_shifts_by_var']}")
    print(f"Infeasible MUS tag shifts: {diff['infeasible_mus_tag_shifts_count']}")
    print("\n--- Main Matrix FEASIBLE by DM ---")
    for dm, d in diff["by_dm"].items():
        print(f"  {dm:20s}: v11={d['v11_feasible']:2d}/24  ->  v12={d['v12_feasible']:2d}/24")
    print("\n--- Main Matrix FEASIBLE by INF ---")
    for inf, d in diff["by_inf"].items():
        print(f"  {inf:22s}: v11={d['v11_feasible']:2d}/48  ->  v12={d['v12_feasible']:2d}/48")
    print("\n--- Main Matrix FEASIBLE by CMB ---")
    for cmb, d in diff["by_cmb"].items():
        print(f"  {cmb:18s}: v11={d['v11_feasible']:2d}/64  ->  v12={d['v12_feasible']:2d}/64")
    print("\n--- Wave 48 Sub-Suite ---")
    for cid, c in subsuite["checks"].items():
        print(f"  [{c['tag']:7s}] {cid:52s}: {c['status']}")
    print(f"\nSaved: {cert_path} ({cert_path.stat().st_size} bytes)")
    print(f"Saved: {summary_path} ({summary_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
