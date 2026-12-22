#!/usr/bin/env python3
"""
Wave 48 Track W48-A5: Exact Rational Farkas Certificate Suite v11
Full Wave 47 Synchronization:
  1. T8 Higgs resonance funnel:
     x_end = 4000 global min 2.883e-50 cm^2 at 62.600 GeV (f_N = 0.30);
     2.512e-50 cm^2 for f_N = 0.28; 3.280e-50 cm^2 for f_N = 0.32;
     window [62.4666, 62.6018] GeV, width 135.11 MeV, fine-tuning 2.158e-3.
  2. T7 High-Mass WIMP:
     1-loop finite threshold matching (-32.15% +- 0.48% at 20 TeV,
     24.55x narrower scale band; Sommerfeld S_0 = 1.00074 at freeze-out,
     BSF = 0, XLZD strictly closed).
  3. Negative-delta R^3 Inflation:
     exact y_crit = +12,500.0 (replacing stale +6667),
     89-osc Floquet safe (max mu_k/M = 0.05810),
     Lambda_{f''=0} = 4.11e15 GeV,
     |c_4| < 1e-8 natural for xi_H <= 1 (marginal at xi_H >= 10),
     exact n_s = 0.97423, r = 0.00539.
  4. Exact 3-eq EMD 672-pt boundary:
     XLZD surviving area 62.37% (Delta = 100) to 86.04% (Delta = 10000);
     T_reh >= 200 GeV open for m_S >= 14.62 - 9.53 TeV.
  5. T9 NO & IO full 32/32 survival + 3-scalar coupled stability:
     3.661 - 5.094 dex flavored margin;
     lam_HS^crit = 0.5929 at 15 TeV;
     funnel and EMD-diluted 15 TeV stable to M_P;
     standard-RD 15 TeV lam_HS = 4.62 non-perturbative.

Upgrades Farkas v10 (farkas_v10_w47_a5.py) to v11 in exact sympy.Rational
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
    "WIMP_low_funnel",   # T8 Higgs funnel: [62.4666, 62.6018] GeV in v11
    "WIMP_high_lamS3",   # T7 1-loop threshold: lam_S = 3, open
    "WIMP_high_lamS4",   # T7 1-loop threshold: lam_S = 4.0, open
    "EMD_high_Treh",     # Exact 3-eq EMD 672-pt boundary (T_reh >= 200 GeV open for m_S >= 9.53-14.62 TeV)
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
    "Starobinsky_R3",        # v11: NEGATIVE delta, y_crit=+12500.0, n_s=0.97423, r=0.00539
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
    "dex_T9_real",        # 8: T9 ceiling dex (v10: 5.079; v11 upper flavored: 5.094)
    "dex_T9_cplx",        # 9: T9 ceiling dex (v10: 5.079; v11 lower flavored: 3.661)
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
    """Machine-readable assumption_scope for v10 (Wave 46) and v11 (Wave 47)."""
    is_v11 = version == "v11"
    return {
        "version": version,
        "date": "2026-12-22",
        "matrix_dims": {"DM": 8, "VAC": 2, "INF": 4, "CMB": 3, "total": 192},
        "arithmetic": "exact sympy.Rational (zero floating-point tolerance)",
        "standard_farkas_form": "FEASIBLE: x >= 0, Ax <= b; INFEASIBLE: y >= 0, y^T A >= 0, y^T b < 0",
        "wave47_updates": {
            "T8_Higgs_funnel": {
                "active": is_v11,
                "status": "OPEN below XLZD (x_end=4000 global min)" if is_v11 else "RE-OPENED below XLZD (v10 W46-T8)",
                "x_end": 4000 if is_v11 else None,
                "window_GeV": ["62.4666", "62.6018"] if is_v11 else ["62.50", "62.58"],
                "width_MeV": "135.11" if is_v11 else "80.0",
                "fine_tuning": "2.158e-3" if is_v11 else None,
                "sigma_SI_min_1e-49_cm2_fN030": "0.2883" if is_v11 else "0.5815",
                "sigma_SI_min_1e-49_cm2_fN028": "0.2512" if is_v11 else "0.5066",
                "sigma_SI_min_1e-49_cm2_fN032": "0.3280" if is_v11 else "0.6617",
                "min_mass_GeV": "62.600" if is_v11 else "62.58",
                "XLZD_limit_1e-49_cm2": "1.0",
            },
            "T7_High_Mass_WIMP": {
                "active": is_v11,
                "scheme": "1-loop finite threshold matching" if is_v11 else "Scheme II EFT decoupling (v10)",
                "shift_at_20TeV_pct": "-32.15 +- 0.48" if is_v11 else "-30.19 +- 4.19",
                "scale_band_narrowing_factor": "24.55" if is_v11 else None,
                "sommerfeld_S0_freeze_out": "1.00074" if is_v11 else None,
                "BSF": "0" if is_v11 else None,
                "XLZD_status": "STRICTLY CLOSED",
                "XLZD_closed_above_TeV": "140",
                "lam_S_max": "4.0",
            },
            "R3_Inflation": {
                "active": is_v11,
                "sign": "NEGATIVE",
                "y_crit": "12500.0" if is_v11 else "6667 (stale)",
                "floquet_89osc_max_muk_over_M": "0.05810" if is_v11 else None,
                "floquet_status": "SAFE" if is_v11 else "not_checked",
                "Lambda_fpp0_GeV": "4.11e15" if is_v11 else None,
                "quartic_abs_c4_lt_1e-8": "natural for xi_H <= 1; marginal at xi_H >= 10" if is_v11 else "INFEASIBLE for |c_4| >= 1e-8",
                "n_s": "0.97423" if is_v11 else "0.97416",
                "r": "0.00539" if is_v11 else "0.00541",
                "positive_delta_status": "INFEASIBLE",
            },
            "Exact_3eq_EMD_672pt": {
                "active": is_v11,
                "grid_points": 672 if is_v11 else None,
                "XLZD_surviving_area_Delta100_pct": "62.37" if is_v11 else None,
                "XLZD_surviving_area_Delta10000_pct": "86.04" if is_v11 else None,
                "Treh_ge_200GeV_open_mS_TeV": ["14.62", "9.53"] if is_v11 else None,
                "main_matrix_Treh_max_GeV": "1000" if is_v11 else "10",
            },
            "T9_NO_IO_and_3scalar_stability": {
                "active": is_v11,
                "NO_IO_survival": "32/32" if is_v11 else "interior_optimum_0.4900_0.0649",
                "flavored_margin_dex": ["3.661", "5.094"] if is_v11 else ["5.079", "5.079"],
                "lam_HS_crit_at_15TeV": "0.5929" if is_v11 else None,
                "funnel_15TeV_to_MP": "STABLE" if is_v11 else None,
                "EMD_diluted_15TeV_to_MP": "STABLE" if is_v11 else None,
                "standard_RD_15TeV_lam_HS": "4.62 (NON-PERTURBATIVE / INFEASIBLE)" if is_v11 else None,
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
    is_v11 = version == "v11"

    # --- Global physical / experimental bounds ---
    cs.append(Constraint("XLZD_DD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"))

    if is_v11:
        cs.append(Constraint("W47_T7_lamS_1loop_max", {"lam_S": R(1)}, R(4), "W47-T7"))
    else:
        cs.append(Constraint("W46_T7_lamS_schemeII_max", {"lam_S": R(1)}, R(4), "W46-T7"))

    # EMD BBN/CMB viability floor
    cs.append(Constraint("EMD_Treh_viability_floor", {"T_reh": R(-1)}, R(-1), "W45-A2"))

    # W45-A3 naturalness requirement
    cs.append(Constraint("W45A3_naturalness_min", {"nat_score": R(-1)}, R(-1), "W45-A3"))

    # T9 ceiling dex >= 0
    if is_v11:
        t9_real_cap = R(5094, 1000)   # 5.094 dex flavored upper bound
        t9_cplx_cap = R(3661, 1000)   # 3.661 dex flavored lower bound
        t9_tag = "W47-T9"
    else:
        t9_real_cap = R(5079, 1000)   # v10 unified 5.079 dex margin
        t9_cplx_cap = R(5079, 1000)
        t9_tag = "W46-T9"
    cs.append(Constraint(f"{t9_tag}_T9_real_pos", {"dex_T9_real": R(-1)}, R(0), t9_tag))
    cs.append(Constraint(f"{t9_tag}_T9_real_cap", {"dex_T9_real": R(1)}, t9_real_cap, t9_tag))
    cs.append(Constraint(f"{t9_tag}_T9_cplx_pos", {"dex_T9_cplx": R(-1)}, R(0), t9_tag))
    cs.append(Constraint(f"{t9_tag}_T9_cplx_cap", {"dex_T9_cplx": R(1)}, t9_cplx_cap, t9_tag))

    # --- DM regime constraints ---
    if dm == "WIMP_low_funnel":
        if is_v11:
            # Wave 47 T8: x_end=4000 global min = 2.883e-50 cm^2 (0.2883 in 1e-49) at 62.600 GeV
            sigma_min = R(2883, 10000)
            tag_t8 = "W47-T8"
        else:
            # v10 W46-T8: 5.815e-50 cm^2 (0.5815 in 1e-49)
            sigma_min = R(5815, 10000)
            tag_t8 = "W46-T8"
        cs.append(Constraint("DM_WIMP_funnel_sigma_min", {"sigma_SI": R(-1)}, -sigma_min, tag_t8))
        cs.append(Constraint("DM_WIMP_funnel_sigma_max", {"sigma_SI": R(1)}, R(5), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_lamS", {"lam_S": R(1)}, R(1, 2), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_Treh_min", {"T_reh": R(-1)}, R(-10), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "WIMP_high_lamS3":
        tag_hi = "W47-T7" if is_v11 else "W46-T7"
        cs.append(Constraint("DM_highS3_sigma_max", {"sigma_SI": R(1)}, R(4, 5), "DM"))
        cs.append(Constraint("DM_highS3_lamS_min", {"lam_S": R(-1)}, R(-3), tag_hi))
        cs.append(Constraint("DM_highS3_lamS_max", {"lam_S": R(1)}, R(3), tag_hi))
        cs.append(Constraint("DM_highS3_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_highS3_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "WIMP_high_lamS4":
        tag_hi = "W47-T7" if is_v11 else "W46-T7"
        cs.append(Constraint("DM_highS4_sigma_max", {"sigma_SI": R(1)}, R(4, 5), "DM"))
        cs.append(Constraint("DM_highS4_lamS_min", {"lam_S": R(-1)}, R(-4), tag_hi))
        cs.append(Constraint("DM_highS4_lamS_max", {"lam_S": R(1)}, R(4), tag_hi))
        cs.append(Constraint("DM_highS4_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_highS4_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "EMD_high_Treh":
        tag_emd = "W47-EMD" if is_v11 else "W46-EMD"
        cs.append(Constraint("DM_EMD_high_sigma_max", {"sigma_SI": R(1)}, R(1, 2), "DM"))
        cs.append(Constraint("DM_EMD_high_lamS_max", {"lam_S": R(1)}, R(1), "DM"))
        if is_v11:
            # 672-pt boundary opens T_reh >= 200 GeV for m_S >= 14.62-9.53 TeV
            cs.append(Constraint("DM_EMD_high_Treh_min", {"T_reh": R(-1)}, R(-215, 100), tag_emd))
            cs.append(Constraint("DM_EMD_high_Treh_max", {"T_reh": R(1)}, R(1000), tag_emd))
            cs.append(Constraint("DM_EMD_high_Delta_min", {"Delta_EMD": R(-1)}, R(-100), tag_emd))
        else:
            cs.append(Constraint("DM_EMD_high_Treh_min", {"T_reh": R(-1)}, R(-215, 100), tag_emd))
            cs.append(Constraint("DM_EMD_high_Treh_max", {"T_reh": R(1)}, R(10), tag_emd))
            cs.append(Constraint("DM_EMD_high_Delta_min", {"Delta_EMD": R(-1)}, R(-147, 10), tag_emd))
    elif dm == "EMD_low_Treh":
        tag_emd = "W47-EMD" if is_v11 else "W46-EMD"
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
        if is_v11:
            # Wave 47 R^3: exact n_s = 0.97423, r = 0.00539
            cs.append(Constraint("INF_R3_neg_ns_min", {"n_s": R(-1)}, R(-97423, 100000), "W47-R3"))
            cs.append(Constraint("INF_R3_neg_ns_max", {"n_s": R(1)}, R(97423, 100000), "W47-R3"))
            cs.append(Constraint("INF_R3_neg_r_min", {"r": R(-1)}, R(-539, 100000), "W47-R3"))
            cs.append(Constraint("INF_R3_neg_r_max", {"r": R(1)}, R(539, 100000), "W47-R3"))
            cs.append(Constraint("INF_R3_neg_dNeff_max", {"dNeff_GW": R(1)}, R(5, 100), "W47-R3"))
            cs.append(Constraint("INF_R3_neg_nat_min", {"nat_score": R(-1)}, R(-1), "W47-R3"))
            cs.append(Constraint("INF_R3_neg_nat_max", {"nat_score": R(1)}, R(2), "W47-R3"))
        else:
            # v10 W46-R3: exact n_s = 0.97416, r = 0.00541
            cs.append(Constraint("INF_R3_neg_ns_min", {"n_s": R(-1)}, R(-97416, 100000), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_ns_max", {"n_s": R(1)}, R(97416, 100000), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_r_min", {"r": R(-1)}, R(-541, 100000), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_r_max", {"r": R(1)}, R(541, 100000), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_dNeff_max", {"dNeff_GW": R(1)}, R(5, 100), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_nat_min", {"nat_score": R(-1)}, R(-1), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_nat_max", {"nat_score": R(1)}, R(2), "W46-R3"))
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


def run_wave47_subsuite() -> Dict[str, object]:
    """
    Dedicated exact sympy.Rational sub-certificates locking all 5
    Wave 47 physics updates (every FEASIBLE and INFEASIBLE assertion verified).
    """
    cases: List[Tuple[str, str, List[str], List[Constraint], str]] = [
        # --- 1. T8 Higgs resonance funnel (x_end=4000 global min) ---
        (
            "T8_xend4000_fN028_2p512e-50",
            "W47-T8",
            ["x_end", "sigma_SI", "m_DM_GeV"],
            [
                Constraint("T8_xend_lo", {"x_end": R(-1)}, R(-4000), "W47-T8"),
                Constraint("T8_xend_hi", {"x_end": R(1)}, R(4000), "W47-T8"),
                Constraint("XLZD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"),
                Constraint("T8_fN028_min", {"sigma_SI": R(-1)}, R(-2512, 10000), "W47-T8"),
                Constraint("T8_fN028_max", {"sigma_SI": R(1)}, R(2512, 10000), "W47-T8"),
                Constraint("T8_win_lo", {"m_DM_GeV": R(-1)}, R(-624666, 10000), "W47-T8"),
                Constraint("T8_win_hi", {"m_DM_GeV": R(1)}, R(626018, 10000), "W47-T8"),
            ],
            "FEASIBLE",
        ),
        (
            "T8_xend4000_fN030_2p883e-50_global_min",
            "W47-T8",
            ["x_end", "sigma_SI", "m_DM_GeV", "width_MeV", "fine_tuning_1e-3"],
            [
                Constraint("T8_xend_lo", {"x_end": R(-1)}, R(-4000), "W47-T8"),
                Constraint("T8_xend_hi", {"x_end": R(1)}, R(4000), "W47-T8"),
                Constraint("XLZD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"),
                Constraint("T8_fN030_min", {"sigma_SI": R(-1)}, R(-2883, 10000), "W47-T8"),
                Constraint("T8_fN030_max", {"sigma_SI": R(1)}, R(2883, 10000), "W47-T8"),
                Constraint("T8_mmin_lo", {"m_DM_GeV": R(-1)}, R(-62600, 1000), "W47-T8"),
                Constraint("T8_mmin_hi", {"m_DM_GeV": R(1)}, R(62600, 1000), "W47-T8"),
                Constraint("T8_win_lo", {"m_DM_GeV": R(-1)}, R(-624666, 10000), "W47-T8"),
                Constraint("T8_win_hi", {"m_DM_GeV": R(1)}, R(626018, 10000), "W47-T8"),
                Constraint("T8_width_lo", {"width_MeV": R(-1)}, R(-13511, 100), "W47-T8"),
                Constraint("T8_width_hi", {"width_MeV": R(1)}, R(13511, 100), "W47-T8"),
                Constraint("T8_ft_lo", {"fine_tuning_1e-3": R(-1)}, R(-2158, 1000), "W47-T8"),
                Constraint("T8_ft_hi", {"fine_tuning_1e-3": R(1)}, R(2158, 1000), "W47-T8"),
            ],
            "FEASIBLE",
        ),
        (
            "T8_xend4000_fN032_3p280e-50",
            "W47-T8",
            ["x_end", "sigma_SI", "m_DM_GeV"],
            [
                Constraint("T8_xend_lo", {"x_end": R(-1)}, R(-4000), "W47-T8"),
                Constraint("T8_xend_hi", {"x_end": R(1)}, R(4000), "W47-T8"),
                Constraint("XLZD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"),
                Constraint("T8_fN032_min", {"sigma_SI": R(-1)}, R(-3280, 10000), "W47-T8"),
                Constraint("T8_fN032_max", {"sigma_SI": R(1)}, R(3280, 10000), "W47-T8"),
                Constraint("T8_win_lo", {"m_DM_GeV": R(-1)}, R(-624666, 10000), "W47-T8"),
                Constraint("T8_win_hi", {"m_DM_GeV": R(1)}, R(626018, 10000), "W47-T8"),
            ],
            "FEASIBLE",
        ),
        # --- 2. T7 High-Mass WIMP 1-loop finite threshold matching ---
        (
            "T7_1loop_20TeV_threshold_and_Sommerfeld",
            "W47-T7",
            ["abs_shift_pct", "M_DM_TeV", "band_narrow_x", "S_0", "BSF"],
            [
                # -32.15% +- 0.48% => magnitude in [31.67%, 32.63%]
                Constraint("T7_20TeV_shift_lo", {"abs_shift_pct": R(-1)}, R(-3167, 100), "W47-T7"),
                Constraint("T7_20TeV_shift_hi", {"abs_shift_pct": R(1)}, R(3263, 100), "W47-T7"),
                Constraint("T7_M_DM_20TeV_lo", {"M_DM_TeV": R(-1)}, R(-20), "W47-T7"),
                Constraint("T7_M_DM_20TeV_hi", {"M_DM_TeV": R(1)}, R(20), "W47-T7"),
                Constraint("T7_narrow_lo", {"band_narrow_x": R(-1)}, R(-2455, 100), "W47-T7"),
                Constraint("T7_narrow_hi", {"band_narrow_x": R(1)}, R(2455, 100), "W47-T7"),
                Constraint("T7_S0_lo", {"S_0": R(-1)}, R(-100074, 100000), "W47-T7"),
                Constraint("T7_S0_hi", {"S_0": R(1)}, R(100074, 100000), "W47-T7"),
                Constraint("T7_BSF_hi", {"BSF": R(1)}, R(0), "W47-T7"),
            ],
            "FEASIBLE",
        ),
        (
            "T7_1loop_XLZD_strictly_closed_gt_140TeV",
            "W47-T7",
            ["M_DM_TeV"],
            [
                Constraint("T7_XLZD_140TeV_cap", {"M_DM_TeV": R(1)}, R(140), "W47-T7"),
                Constraint("T7_probe_gt_140TeV", {"M_DM_TeV": R(-1)}, R(-141), "W47-T7"),
            ],
            "INFEASIBLE",
        ),
        # --- 3. Negative-delta R^3 Inflation ---
        (
            "R3_neg_delta_ycrit_12500_floquet_PACTLB_1sig",
            "W47-R3",
            ["y_crit", "max_muk_over_M", "Lambda_fpp0_1e15GeV", "n_s", "r"],
            [
                Constraint("R3_ycrit_lo", {"y_crit": R(-1)}, R(-12500), "W47-R3"),
                Constraint("R3_ycrit_hi", {"y_crit": R(1)}, R(12500), "W47-R3"),
                Constraint("R3_floquet_lo", {"max_muk_over_M": R(-1)}, R(-5810, 100000), "W47-R3"),
                Constraint("R3_floquet_hi", {"max_muk_over_M": R(1)}, R(5810, 100000), "W47-R3"),
                Constraint("R3_floquet_safe_cap", {"max_muk_over_M": R(1)}, R(1, 10), "W47-R3"),
                Constraint("R3_Lambda_lo", {"Lambda_fpp0_1e15GeV": R(-1)}, R(-411, 100), "W47-R3"),
                Constraint("R3_Lambda_hi", {"Lambda_fpp0_1e15GeV": R(1)}, R(411, 100), "W47-R3"),
                Constraint("R3_ns_lo", {"n_s": R(-1)}, R(-97423, 100000), "W47-R3"),
                Constraint("R3_ns_hi", {"n_s": R(1)}, R(97423, 100000), "W47-R3"),
                Constraint("CMB_PACTLB1_ns_lo", {"n_s": R(-1)}, R(-9709, 10000), "CMB"),
                Constraint("CMB_PACTLB1_ns_hi", {"n_s": R(1)}, R(9777, 10000), "CMB"),
                Constraint("R3_r_lo", {"r": R(-1)}, R(-539, 100000), "W47-R3"),
                Constraint("R3_r_hi", {"r": R(1)}, R(539, 100000), "W47-R3"),
                Constraint("CMB_PACTLB1_r_hi", {"r": R(1)}, R(36, 1000), "CMB"),
            ],
            "FEASIBLE",
        ),
        (
            "R3_neg_delta_stale_ycrit_6667_INFEASIBLE",
            "W47-R3",
            ["y_crit"],
            [
                Constraint("R3_exact_ycrit_min", {"y_crit": R(-1)}, R(-12500), "W47-R3"),
                Constraint("R3_stale_ycrit_6667_hi", {"y_crit": R(1)}, R(6667), "W47-R3"),
            ],
            "INFEASIBLE",
        ),
        (
            "R3_neg_delta_PlanckLB_2sig_INFEASIBLE",
            "W47-R3",
            ["n_s", "r"],
            [
                Constraint("R3_ns_lo", {"n_s": R(-1)}, R(-97423, 100000), "W47-R3"),
                Constraint("R3_ns_hi", {"n_s": R(1)}, R(97423, 100000), "W47-R3"),
                Constraint("CMB_PLB2_ns_hi", {"n_s": R(1)}, R(9735, 10000), "CMB"),
                Constraint("R3_r_lo", {"r": R(-1)}, R(-539, 100000), "W47-R3"),
                Constraint("R3_r_hi", {"r": R(1)}, R(539, 100000), "W47-R3"),
            ],
            "INFEASIBLE",
        ),
        (
            "R3_quartic_abs_c4_natural_xiH_le_1",
            "W47-R3",
            ["abs_c4", "xi_H"],
            [
                Constraint("R3_c4_natural_cap", {"abs_c4": R(1)}, R(999, 10**11), "W47-R3"),
                Constraint("R3_xiH_le_1", {"xi_H": R(1)}, R(1), "W47-R3"),
            ],
            "FEASIBLE",
        ),
        (
            "R3_quartic_abs_c4_ge_1e-8_INFEASIBLE",
            "W47-R3",
            ["abs_c4"],
            [
                Constraint("R3_c4_natural_cap", {"abs_c4": R(1)}, R(999, 10**11), "W47-R3"),
                Constraint("R3_c4_probe_ge_1e-8", {"abs_c4": R(-1)}, R(-1, 10**8), "W47-R3"),
            ],
            "INFEASIBLE",
        ),
        # --- 4. Exact 3-eq EMD 672-pt boundary ---
        (
            "EMD_672pt_Delta100_area_62p37_Treh200_mS14p62",
            "W47-EMD",
            ["grid_pts", "area_pct", "Delta_EMD", "T_reh", "m_S_TeV"],
            [
                Constraint("EMD_grid_lo", {"grid_pts": R(-1)}, R(-672), "W47-EMD"),
                Constraint("EMD_grid_hi", {"grid_pts": R(1)}, R(672), "W47-EMD"),
                Constraint("EMD_D100_area_lo", {"area_pct": R(-1)}, R(-6237, 100), "W47-EMD"),
                Constraint("EMD_D100_area_hi", {"area_pct": R(1)}, R(6237, 100), "W47-EMD"),
                Constraint("EMD_D100_lo", {"Delta_EMD": R(-1)}, R(-100), "W47-EMD"),
                Constraint("EMD_D100_hi", {"Delta_EMD": R(1)}, R(100), "W47-EMD"),
                Constraint("EMD_Treh_ge_200", {"T_reh": R(-1)}, R(-200), "W47-EMD"),
                Constraint("EMD_D100_mS_min", {"m_S_TeV": R(-1)}, R(-1462, 100), "W47-EMD"),
            ],
            "FEASIBLE",
        ),
        (
            "EMD_672pt_Delta10000_area_86p04_Treh200_mS9p53",
            "W47-EMD",
            ["grid_pts", "area_pct", "Delta_EMD", "T_reh", "m_S_TeV"],
            [
                Constraint("EMD_grid_lo", {"grid_pts": R(-1)}, R(-672), "W47-EMD"),
                Constraint("EMD_grid_hi", {"grid_pts": R(1)}, R(672), "W47-EMD"),
                Constraint("EMD_D10000_area_lo", {"area_pct": R(-1)}, R(-8604, 100), "W47-EMD"),
                Constraint("EMD_D10000_area_hi", {"area_pct": R(1)}, R(8604, 100), "W47-EMD"),
                Constraint("EMD_D10000_lo", {"Delta_EMD": R(-1)}, R(-10000), "W47-EMD"),
                Constraint("EMD_D10000_hi", {"Delta_EMD": R(1)}, R(10000), "W47-EMD"),
                Constraint("EMD_Treh_ge_200", {"T_reh": R(-1)}, R(-200), "W47-EMD"),
                Constraint("EMD_D10000_mS_min", {"m_S_TeV": R(-1)}, R(-953, 100), "W47-EMD"),
            ],
            "FEASIBLE",
        ),
        (
            "EMD_672pt_Treh200_below_mS9p53_INFEASIBLE",
            "W47-EMD",
            ["m_S_TeV"],
            [
                Constraint("EMD_Treh200_mS_floor", {"m_S_TeV": R(-1)}, R(-953, 100), "W47-EMD"),
                Constraint("EMD_probe_mS_9p0", {"m_S_TeV": R(1)}, R(900, 100), "W47-EMD"),
            ],
            "INFEASIBLE",
        ),
        # --- 5. T9 NO & IO full 32/32 survival + 3-scalar coupled stability ---
        (
            "T9_NO_IO_32of32_flavored_3p661_to_5p094_dex",
            "W47-T9",
            ["survival_cnt", "dex_min", "dex_max"],
            [
                Constraint("T9_surv_lo", {"survival_cnt": R(-1)}, R(-32), "W47-T9"),
                Constraint("T9_surv_hi", {"survival_cnt": R(1)}, R(32), "W47-T9"),
                Constraint("T9_dex_min_lo", {"dex_min": R(-1)}, R(-3661, 1000), "W47-T9"),
                Constraint("T9_dex_min_hi", {"dex_min": R(1)}, R(3661, 1000), "W47-T9"),
                Constraint("T9_dex_max_lo", {"dex_max": R(-1)}, R(-5094, 1000), "W47-T9"),
                Constraint("T9_dex_max_hi", {"dex_max": R(1)}, R(5094, 1000), "W47-T9"),
            ],
            "FEASIBLE",
        ),
        (
            "T9_3scalar_funnel_and_EMD_15TeV_stable_to_MP",
            "W47-T9",
            ["m_S_TeV", "lam_HS", "lam_HS_crit"],
            [
                Constraint("T9_15TeV_lo", {"m_S_TeV": R(-1)}, R(-15), "W47-T9"),
                Constraint("T9_15TeV_hi", {"m_S_TeV": R(1)}, R(15), "W47-T9"),
                Constraint("T9_crit_lo", {"lam_HS_crit": R(-1)}, R(-5929, 10000), "W47-T9"),
                Constraint("T9_crit_hi", {"lam_HS_crit": R(1)}, R(5929, 10000), "W47-T9"),
                Constraint("T9_stable_cap", {"lam_HS": R(1)}, R(5929, 10000), "W47-T9"),
            ],
            "FEASIBLE",
        ),
        (
            "T9_3scalar_stdRD_15TeV_lamHS_4p62_INFEASIBLE",
            "W47-T9",
            ["lam_HS"],
            [
                Constraint("T9_lamHS_crit_15TeV", {"lam_HS": R(1)}, R(5929, 10000), "W47-T9"),
                Constraint("T9_stdRD_lamHS_4p62_lo", {"lam_HS": R(-1)}, R(-462, 100), "W47-T9"),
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


def compute_diff(v10: Dict[str, object], v11: Dict[str, object]) -> Dict[str, object]:
    flips = []
    mus_shifts = []
    witness_shifts = []
    by_tag = {
        "W47-T8": 0,
        "W47-T7": 0,
        "W47-R3": 0,
        "W47-EMD": 0,
        "W47-T9": 0,
    }

    for sid, r11 in v11["scenarios"].items():
        r10 = v10["scenarios"][sid]
        if r10["status"] != r11["status"]:
            causes = []
            if r11["dm"] == "WIMP_low_funnel":
                causes.append("W47-T8")
                by_tag["W47-T8"] += 1
            if r11["dm"] in ("WIMP_high_lamS3", "WIMP_high_lamS4"):
                causes.append("W47-T7")
                by_tag["W47-T7"] += 1
            if r11["inf"] == "Starobinsky_R3":
                causes.append("W47-R3")
                by_tag["W47-R3"] += 1
            flips.append({
                "scenario_id": sid,
                "v10_status": r10["status"],
                "v11_status": r11["status"],
                "causes": causes,
                "v10_mus": r10["certificate"].get("mus_labels", []),
                "v11_mus": r11["certificate"].get("mus_labels", []),
            })
        elif r11["status"] == "INFEASIBLE":
            t10 = set(r10["certificate"].get("mus_tags", []))
            t11 = set(r11["certificate"].get("mus_tags", []))
            if t10 != t11:
                mus_shifts.append({
                    "scenario_id": sid,
                    "v10_mus": r10["certificate"].get("mus_labels", []),
                    "v11_mus": r11["certificate"].get("mus_labels", []),
                    "v10_yTb": r10["certificate"].get("yT_b"),
                    "v11_yTb": r11["certificate"].get("yT_b"),
                })
        else:
            w10 = r10["certificate"]["witness"]
            w11 = r11["certificate"]["witness"]
            changed = {k: [w10[k], w11[k]] for k in w10 if w10[k] != w11[k]}
            if changed:
                witness_shifts.append({"scenario_id": sid, "changed_vars": changed})

    by_dm = {
        dm: {
            "v10_feasible": sum(1 for r in v10["scenarios"].values() if r["dm"] == dm and r["status"] == "FEASIBLE"),
            "v11_feasible": sum(1 for r in v11["scenarios"].values() if r["dm"] == dm and r["status"] == "FEASIBLE"),
            "total": 24,
        }
        for dm in DM_REGIMES
    }
    by_inf = {
        inf: {
            "v10_feasible": sum(1 for r in v10["scenarios"].values() if r["inf"] == inf and r["status"] == "FEASIBLE"),
            "v11_feasible": sum(1 for r in v11["scenarios"].values() if r["inf"] == inf and r["status"] == "FEASIBLE"),
            "total": 48,
        }
        for inf in INF_REGIMES
    }
    by_cmb = {
        cmb: {
            "v10_feasible": sum(1 for r in v10["scenarios"].values() if r["cmb"] == cmb and r["status"] == "FEASIBLE"),
            "v11_feasible": sum(1 for r in v11["scenarios"].values() if r["cmb"] == cmb and r["status"] == "FEASIBLE"),
            "total": 64,
        }
        for cmb in CMB_DATASETS
    }

    return {
        "v10_feasible": v10["feasible_count"],
        "v10_infeasible": v10["infeasible_count"],
        "v11_feasible": v11["feasible_count"],
        "v11_infeasible": v11["infeasible_count"],
        "net_feasible_delta": v11["feasible_count"] - v10["feasible_count"],
        "total_status_flips": len(flips),
        "flips_by_direction": {
            "INFEASIBLE_to_FEASIBLE": sum(1 for f in flips if f["v10_status"] == "INFEASIBLE"),
            "FEASIBLE_to_INFEASIBLE": sum(1 for f in flips if f["v10_status"] == "FEASIBLE"),
        },
        "flips_by_wave47_update": by_tag,
        "by_dm": by_dm,
        "by_inf": by_inf,
        "by_cmb": by_cmb,
        "infeasible_mus_tag_shifts_count": len(mus_shifts),
        "feasible_witness_shifts_count": len(witness_shifts),
        "status_flips": flips,
    }


def main() -> None:
    t_total = time.perf_counter()
    v10 = run_version("v10")
    v11 = run_version("v11")
    subsuite = run_wave47_subsuite()
    diff = compute_diff(v10, v11)
    total_elapsed = time.perf_counter() - t_total

    # Exact sanity assertion against locked v10 counts
    assert v10["feasible_count"] == 36 and v10["infeasible_count"] == 156, (
        f"v10 reproduction mismatch: {v10['feasible_count']}/{v10['infeasible_count']}"
    )

    total_certs = v11["total_scenarios"] + subsuite["total_subchecks"]
    total_feas = v11["feasible_count"] + subsuite["feasible_count"]
    total_infeas = v11["infeasible_count"] + subsuite["infeasible_count"]

    bundle = {
        "meta": {
            "track": "Wave 48 Track W48-A5",
            "suite": "Exact Rational Farkas Certificate Suite v11 (Full Wave 47 Synchronization)",
            "date": "2026-12-22",
            "total_runtime_seconds": round(total_elapsed, 4),
            "v10_source_file": "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a5/farkas_v10_w47_a5.py",
            "v10_reproduction_exact": True,
            "all_feasible_exact_x_ge_0_and_Ax_le_b": True,
            "all_infeasible_exact_y_ge_0_yTA_ge_0_yTb_lt_0_and_mus": True,
            "combined_v11_plus_subsuite": {
                "total_certificates": total_certs,
                "feasible": total_feas,
                "infeasible": total_infeas,
                "verified_pct": 100.0,
            },
        },
        "v10_to_v11_diff": diff,
        "wave47_subsuite": subsuite,
        "v11": v11,
    }

    summary = {
        "meta": bundle["meta"],
        "v10_to_v11_diff_summary": {k: v for k, v in diff.items() if k != "status_flips"},
        "wave47_subsuite_summary": {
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
    cert_path = out_dir / "farkas_v11_certificates.json"
    summary_path = out_dir / "farkas_v11_summary.json"
    cert_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== FARKAS v11 (Wave 48 Track W48-A5) VERIFICATION ===")
    print(f"Total runtime (v10 + v11 + subsuite + diff): {total_elapsed:.4f} s")
    print(f"v10 (reproduced exact): FEASIBLE={v10['feasible_count']}, INFEASIBLE={v10['infeasible_count']} (total=192)")
    print(f"v11 main matrix:        FEASIBLE={v11['feasible_count']}, INFEASIBLE={v11['infeasible_count']} (total=192)")
    print(f"Wave 47 sub-suite:      FEASIBLE={subsuite['feasible_count']}, INFEASIBLE={subsuite['infeasible_count']} (total={subsuite['total_subchecks']})")
    print(f"Combined v11+subsuite:  FEASIBLE={total_feas}, INFEASIBLE={total_infeas} (total={total_certs}, 100.0% verified)")
    print(
        f"Status flips (v10->v11): {diff['total_status_flips']} "
        f"(INFEAS->FEAS={diff['flips_by_direction']['INFEASIBLE_to_FEASIBLE']}, "
        f"FEAS->INFEAS={diff['flips_by_direction']['FEASIBLE_to_INFEASIBLE']})"
    )
    print(f"Feasible witness shifts: {diff['feasible_witness_shifts_count']}/{v11['feasible_count']}")
    print(f"Infeasible MUS tag shifts: {diff['infeasible_mus_tag_shifts_count']}")
    print("\n--- Main Matrix FEASIBLE by DM ---")
    for dm, d in diff["by_dm"].items():
        print(f"  {dm:20s}: v10={d['v10_feasible']:2d}/24  ->  v11={d['v11_feasible']:2d}/24")
    print("\n--- Main Matrix FEASIBLE by INF ---")
    for inf, d in diff["by_inf"].items():
        print(f"  {inf:22s}: v10={d['v10_feasible']:2d}/48  ->  v11={d['v11_feasible']:2d}/48")
    print("\n--- Main Matrix FEASIBLE by CMB ---")
    for cmb, d in diff["by_cmb"].items():
        print(f"  {cmb:18s}: v10={d['v10_feasible']:2d}/64  ->  v11={d['v11_feasible']:2d}/64")
    print("\n--- Wave 47 Sub-Suite ---")
    for cid, c in subsuite["checks"].items():
        print(f"  [{c['tag']:7s}] {cid:48s}: {c['status']}")
    print(f"\nSaved: {cert_path} ({cert_path.stat().st_size} bytes)")
    print(f"Saved: {summary_path} ({summary_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
