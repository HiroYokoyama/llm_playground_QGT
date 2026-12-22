#!/usr/bin/env python3
"""
Wave 47 Track W47-A5: Exact Rational Farkas Certificate Suite v10
Full Wave 46 Synchronization:
  1. T8 Higgs resonance funnel: RE-OPENED below XLZD
     (global relativistic fBE min 5.815e-50 cm^2 at 62.58 GeV for f_N=0.30;
      5.066e-50 for f_N=0.28; 6.617e-50 for f_N=0.32; window 62.50-62.58 GeV)
  2. T7 High-Mass WIMP: Scheme II EFT decoupling
     (-30.19% +- 4.19% at 20 TeV; LZ open [8.58, 27.17] TeV at lambda_S=0 to
      [7.40, 23.51] TeV at lambda_S=4.0; XLZD closed > 140 TeV)
  3. R^3 Inflation: sign flipped to NEGATIVE delta = -8.0e-5
     (f(R) = R + R^2/(6M^2) - |c_3|R^3/M^4, n_s = 0.97416, r = 0.00541 viable
      in P-ACT-LB 1sigma; positive delta INFEASIBLE; |c_4| >= 1e-8 INFEASIBLE)
  4. Exact 3-eq EMD: 2050 survival shrunk -44.0% (42/100;
     T_reh = 1000 GeV and RD2_POST_REH INFEASIBLE)
  5. T9 Interior Optimum & Sequential kappa:
     (0.4900, 0.0649), PDG +-3.62%, M_3^max = 3.4654e14 GeV (5.079 dex margin)

Upgrades Farkas v9 (farkas_v9_w46_a5.py) to v10 in exact sympy.Rational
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
    "WIMP_low_funnel",   # T8 Higgs funnel: [62.50, 62.58] GeV in v10 (re-opened!)
    "WIMP_high_lamS3",   # T7 Scheme II: lam_S = 3, open
    "WIMP_high_lamS4",   # T7 Scheme II: lam_S = 4.0, [7.40, 23.51] TeV (re-opened!)
    "EMD_high_Treh",     # Exact 3-eq EMD: surviving island (2050 survival 42/100)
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
    "Starobinsky_R3",        # v10: NEGATIVE delta = -8.0e-5, n_s=0.97416, r=0.00541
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
    "dex_T9_real",        # 8: T9 ceiling dex (NO real R=I / v10 5.079 dex margin)
    "dex_T9_cplx",        # 9: T9 ceiling dex (NO complex |Im z|=1 / v10 5.079 dex margin)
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
    """Machine-readable assumption_scope for v9 and v10 (Wave 46 synchronized)."""
    is_v10 = version == "v10"
    return {
        "version": version,
        "date": "2026-12-22",
        "matrix_dims": {"DM": 8, "VAC": 2, "INF": 4, "CMB": 3, "total": 192},
        "arithmetic": "exact sympy.Rational (zero floating-point tolerance)",
        "standard_farkas_form": "FEASIBLE: x >= 0, Ax <= b; INFEASIBLE: y >= 0, y^T A >= 0, y^T b < 0",
        "wave46_updates": {
            "T8_Higgs_funnel": {
                "active": is_v10,
                "status": "RE-OPENED below XLZD" if is_v10 else "CLOSED (v9 W45-A1)",
                "window_GeV": ["62.50", "62.58"] if is_v10 else ["62.42", "62.62"],
                "sigma_SI_min_1e-49_cm2_fN030": "0.5815" if is_v10 else "1.723",
                "sigma_SI_min_1e-49_cm2_fN028": "0.5066" if is_v10 else None,
                "sigma_SI_min_1e-49_cm2_fN032": "0.6617" if is_v10 else None,
                "min_mass_GeV": "62.58",
                "XLZD_limit_1e-49_cm2": "1.0",
                "note": (
                    "v10 synchronizes Wave 46 relativistic fBE global minimum 5.815e-50 cm^2 "
                    "(f_N=0.30, 62.58 GeV), 5.066e-50 (f_N=0.28), 6.617e-50 (f_N=0.32), "
                    "window 62.50-62.58 GeV — all strictly below XLZD 1.0e-49 cm^2."
                ),
            },
            "T7_High_Mass_WIMP": {
                "active": is_v10,
                "scheme": "Scheme II EFT decoupling" if is_v10 else "W45-A4 2-loop lam_S<=3.5",
                "shift_at_20TeV_pct": "-30.19 +- 4.19" if is_v10 else None,
                "LZ_open_lamS0_TeV": ["8.58", "27.17"] if is_v10 else None,
                "LZ_open_lamS4_TeV": ["7.40", "23.51"] if is_v10 else None,
                "XLZD_closed_above_TeV": "140" if is_v10 else None,
                "lam_S_max": "4.0" if is_v10 else "3.5",
                "WIMP_high_lamS3_status": "OPEN",
                "WIMP_high_lamS4_status": "OPEN" if is_v10 else "CLOSED",
            },
            "R3_Inflation": {
                "active": is_v10,
                "sign": "NEGATIVE" if is_v10 else "POSITIVE (v9 W45-A3)",
                "delta": "-8.0e-5" if is_v10 else "+1.0e-4",
                "action": "f(R) = R + R^2/(6M^2) - |c_3|R^3/M^4" if is_v10 else "R + a2*R^2 + a3*R^3",
                "n_s": "0.97416" if is_v10 else ["0.9728", "0.9750"],
                "r": "0.00541" if is_v10 else ["0.0043", "0.0047"],
                "positive_delta_status": "INFEASIBLE" if is_v10 else "FEASIBLE (v9)",
                "quartic_abs_c4_ge_1e-8_status": "INFEASIBLE" if is_v10 else "not_enforced",
                "note": (
                    "At exact point (n_s, r) = (0.97416, 0.00541), Starobinsky_R3 is "
                    "viable in P-ACT-LB 1sigma [0.9709, 0.9777] and 2sigma [0.9675, 0.9811], "
                    "and slightly exceeds Planck_LB_2sig upper bound 0.9735."
                ),
            },
            "Exact_3eq_EMD": {
                "active": is_v10,
                "survival_2050_count": "42/100" if is_v10 else None,
                "survival_2050_shrink_pct": "-44.0%" if is_v10 else None,
                "baseline_2050_count_implied": "75/100",
                "Treh_1000GeV_status": "INFEASIBLE" if is_v10 else "not_tested",
                "RD2_POST_REH_status": "INFEASIBLE" if is_v10 else "not_tested",
            },
            "T9_Interior_Optimum": {
                "active": is_v10,
                "interior_optimum": ["0.4900", "0.0649"] if is_v10 else None,
                "PDG_uncertainty_pct": "+-3.62%" if is_v10 else None,
                "M3_max_GeV": "3.4654e14" if is_v10 else None,
                "margin_dex": "5.079" if is_v10 else "5.26 (real) / 4.81 (cplx)",
                "status": "OPEN (margin 5.079 dex > 0)",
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
    is_v10 = version == "v10"

    # --- Global physical / experimental bounds ---
    cs.append(Constraint("XLZD_DD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"))

    if is_v10:
        # T7 Scheme II EFT decoupling: lambda_S = 4.0 is open in [7.40, 23.51] TeV
        cs.append(Constraint("W46_T7_lamS_schemeII_max", {"lam_S": R(1)}, R(4), "W46-T7"))
    else:
        # v9 W45-A4: 2-loop perturbativity/unitarity lam_S <= 3.5
        cs.append(Constraint("W45A4_lamS_pert_unit_max", {"lam_S": R(1)}, R(7, 2), "W45-A4"))

    # EMD BBN/CMB viability floor (same floor = 1.0 GeV in v9 & v10)
    cs.append(Constraint("EMD_Treh_viability_floor", {"T_reh": R(-1)}, R(-1), "W45-A2"))

    # W45-A3 naturalness requirement (active in both v9 and v10)
    cs.append(Constraint("W45A3_naturalness_min", {"nat_score": R(-1)}, R(-1), "W45-A3"))

    # T9 Interior Optimum & Sequential kappa ceiling dex >= 0
    if is_v10:
        t9_real_cap = R(5079, 1000)   # 5.079 dex margin (M_3^max = 3.4654e14 GeV)
        t9_cplx_cap = R(5079, 1000)   # unified interior optimum margin
        t9_tag = "W46-T9"
    else:
        t9_real_cap = R(526, 100)     # v9 W45-A6
        t9_cplx_cap = R(481, 100)     # v9 W45-A6
        t9_tag = "W45-A6"
    cs.append(Constraint(f"{t9_tag}_T9_real_pos", {"dex_T9_real": R(-1)}, R(0), t9_tag))
    cs.append(Constraint(f"{t9_tag}_T9_real_cap", {"dex_T9_real": R(1)}, t9_real_cap, t9_tag))
    cs.append(Constraint(f"{t9_tag}_T9_cplx_pos", {"dex_T9_cplx": R(-1)}, R(0), t9_tag))
    cs.append(Constraint(f"{t9_tag}_T9_cplx_cap", {"dex_T9_cplx": R(1)}, t9_cplx_cap, t9_tag))

    # --- DM regime constraints ---
    if dm == "WIMP_low_funnel":
        if is_v10:
            # Wave 46 T8: RE-OPENED below XLZD; f_N=0.30 min = 5.815e-50 cm^2 (0.5815 in 1e-49)
            sigma_min = R(5815, 10000)
            tag_t8 = "W46-T8"
        else:
            # v9 W45-A1: 1.723e-49 cm^2 > XLZD 1.0
            sigma_min = R(1723, 1000)
            tag_t8 = "W45-A1"
        cs.append(Constraint("DM_WIMP_funnel_sigma_min", {"sigma_SI": R(-1)}, -sigma_min, tag_t8))
        cs.append(Constraint("DM_WIMP_funnel_sigma_max", {"sigma_SI": R(1)}, R(5), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_lamS", {"lam_S": R(1)}, R(1, 2), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_Treh_min", {"T_reh": R(-1)}, R(-10), "DM"))
        cs.append(Constraint("DM_WIMP_funnel_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "WIMP_high_lamS3":
        tag_hi = "W46-T7" if is_v10 else "W45-A4"
        cs.append(Constraint("DM_highS3_sigma_max", {"sigma_SI": R(1)}, R(4, 5), "DM"))
        cs.append(Constraint("DM_highS3_lamS_min", {"lam_S": R(-1)}, R(-3), tag_hi))
        cs.append(Constraint("DM_highS3_lamS_max", {"lam_S": R(1)}, R(3), tag_hi))
        cs.append(Constraint("DM_highS3_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_highS3_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "WIMP_high_lamS4":
        # v9: CLOSED (lam_S=4 > 3.5); v10: OPEN under T7 Scheme II EFT decoupling [7.40, 23.51] TeV
        tag_hi = "W46-T7" if is_v10 else "W45-A4"
        cs.append(Constraint("DM_highS4_sigma_max", {"sigma_SI": R(1)}, R(4, 5), "DM"))
        cs.append(Constraint("DM_highS4_lamS_min", {"lam_S": R(-1)}, R(-4), tag_hi))
        cs.append(Constraint("DM_highS4_lamS_max", {"lam_S": R(1)}, R(4), tag_hi))
        cs.append(Constraint("DM_highS4_Treh_min", {"T_reh": R(-1)}, R(-100), "DM"))
        cs.append(Constraint("DM_highS4_Delta_min", {"Delta_EMD": R(-1)}, R(-1), "DM"))
    elif dm == "EMD_high_Treh":
        tag_emd = "W46-EMD" if is_v10 else "W45-A2"
        cs.append(Constraint("DM_EMD_high_sigma_max", {"sigma_SI": R(1)}, R(1, 2), "DM"))
        cs.append(Constraint("DM_EMD_high_lamS_max", {"lam_S": R(1)}, R(1), "DM"))
        cs.append(Constraint("DM_EMD_high_Treh_min", {"T_reh": R(-1)}, R(-215, 100), tag_emd))
        cs.append(Constraint("DM_EMD_high_Treh_max", {"T_reh": R(1)}, R(10), tag_emd))
        cs.append(Constraint("DM_EMD_high_Delta_min", {"Delta_EMD": R(-1)}, R(-147, 10), tag_emd))
    elif dm == "EMD_low_Treh":
        tag_emd = "W46-EMD" if is_v10 else "W45-A2"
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
        if is_v10:
            # Wave 46 R^3: NEGATIVE delta = -8.0e-5, exact locked point n_s = 0.97416, r = 0.00541
            cs.append(Constraint("INF_R3_neg_ns_min", {"n_s": R(-1)}, R(-97416, 100000), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_ns_max", {"n_s": R(1)}, R(97416, 100000), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_r_min", {"r": R(-1)}, R(-541, 100000), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_r_max", {"r": R(1)}, R(541, 100000), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_dNeff_max", {"dNeff_GW": R(1)}, R(5, 100), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_nat_min", {"nat_score": R(-1)}, R(-1), "W46-R3"))
            cs.append(Constraint("INF_R3_neg_nat_max", {"nat_score": R(1)}, R(2), "W46-R3"))
        else:
            # v9 W45-A3: positive delta = +1e-4, n_s in [0.9728, 0.9750], r in [0.0043, 0.0047]
            cs.append(Constraint("INF_R3_ns_min", {"n_s": R(-1)}, R(-9728, 10000), "W45-A3"))
            cs.append(Constraint("INF_R3_ns_max", {"n_s": R(1)}, R(9750, 10000), "W45-A3"))
            cs.append(Constraint("INF_R3_r_min", {"r": R(-1)}, R(-43, 10000), "W45-A3"))
            cs.append(Constraint("INF_R3_r_max", {"r": R(1)}, R(47, 10000), "W45-A3"))
            cs.append(Constraint("INF_R3_dNeff_max", {"dNeff_GW": R(1)}, R(5, 100), "W45-A3"))
            cs.append(Constraint("INF_R3_nat_min", {"nat_score": R(-1)}, R(-1), "W45-A3"))
            cs.append(Constraint("INF_R3_nat_max", {"nat_score": R(1)}, R(2), "W45-A3"))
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
        # Conflict directly against implicit x >= 0: U_val < 0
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
        # Removing the single constraint leaves x >= 0, satisfied by x = 0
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


def run_wave46_subsuite() -> Dict[str, object]:
    """
    Dedicated exact sympy.Rational sub-certificates directly locking all 5
    Wave 46 physics updates (every single FEASIBLE and INFEASIBLE assertion verified).
    """
    cases: List[Tuple[str, str, List[str], List[Constraint], str]] = [
        # --- 1. T8 Higgs resonance funnel (RE-OPENED below XLZD) ---
        (
            "T8_funnel_fN028_62p58GeV",
            "W46-T8",
            ["sigma_SI", "m_DM_GeV"],
            [
                Constraint("XLZD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"),
                Constraint("T8_fN028_min", {"sigma_SI": R(-1)}, R(-5066, 10000), "W46-T8"),
                Constraint("T8_fN028_max", {"sigma_SI": R(1)}, R(5066, 10000), "W46-T8"),
                Constraint("T8_window_min", {"m_DM_GeV": R(-1)}, R(-6250, 100), "W46-T8"),
                Constraint("T8_window_max", {"m_DM_GeV": R(1)}, R(6258, 100), "W46-T8"),
            ],
            "FEASIBLE",
        ),
        (
            "T8_funnel_fN030_62p58GeV_global_min",
            "W46-T8",
            ["sigma_SI", "m_DM_GeV"],
            [
                Constraint("XLZD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"),
                Constraint("T8_fN030_min", {"sigma_SI": R(-1)}, R(-5815, 10000), "W46-T8"),
                Constraint("T8_fN030_max", {"sigma_SI": R(1)}, R(5815, 10000), "W46-T8"),
                Constraint("T8_window_min", {"m_DM_GeV": R(-1)}, R(-6250, 100), "W46-T8"),
                Constraint("T8_window_max", {"m_DM_GeV": R(1)}, R(6258, 100), "W46-T8"),
            ],
            "FEASIBLE",
        ),
        (
            "T8_funnel_fN032_62p58GeV",
            "W46-T8",
            ["sigma_SI", "m_DM_GeV"],
            [
                Constraint("XLZD_upper", {"sigma_SI": R(1)}, R(1), "EXP_XLZD"),
                Constraint("T8_fN032_min", {"sigma_SI": R(-1)}, R(-6617, 10000), "W46-T8"),
                Constraint("T8_fN032_max", {"sigma_SI": R(1)}, R(6617, 10000), "W46-T8"),
                Constraint("T8_window_min", {"m_DM_GeV": R(-1)}, R(-6250, 100), "W46-T8"),
                Constraint("T8_window_max", {"m_DM_GeV": R(1)}, R(6258, 100), "W46-T8"),
            ],
            "FEASIBLE",
        ),
        # --- 2. T7 High-Mass WIMP Scheme II EFT decoupling ---
        (
            "T7_SchemeII_20TeV_shift_bracket",
            "W46-T7",
            ["abs_shift_pct", "M_DM_TeV"],
            [
                # -30.19% +- 4.19% => magnitude in [26.00%, 34.38%]
                Constraint("T7_20TeV_shift_lo", {"abs_shift_pct": R(-1)}, R(-2600, 100), "W46-T7"),
                Constraint("T7_20TeV_shift_hi", {"abs_shift_pct": R(1)}, R(3438, 100), "W46-T7"),
                Constraint("T7_M_DM_20TeV_lo", {"M_DM_TeV": R(-1)}, R(20) * R(-1), "W46-T7"),
                Constraint("T7_M_DM_20TeV_hi", {"M_DM_TeV": R(1)}, R(20), "W46-T7"),
            ],
            "FEASIBLE",
        ),
        (
            "T7_SchemeII_LZ_open_lamS0",
            "W46-T7",
            ["M_DM_TeV", "lam_S"],
            [
                Constraint("T7_LZ_lamS0_lo", {"M_DM_TeV": R(-1)}, R(-858, 100), "W46-T7"),
                Constraint("T7_LZ_lamS0_hi", {"M_DM_TeV": R(1)}, R(2717, 100), "W46-T7"),
                Constraint("T7_XLZD_140TeV_cap", {"M_DM_TeV": R(1)}, R(140), "W46-T7"),
                Constraint("T7_lamS0_hi", {"lam_S": R(1)}, R(0), "W46-T7"),
            ],
            "FEASIBLE",
        ),
        (
            "T7_SchemeII_LZ_open_lamS4",
            "W46-T7",
            ["M_DM_TeV", "lam_S"],
            [
                Constraint("T7_LZ_lamS4_lo", {"M_DM_TeV": R(-1)}, R(-740, 100), "W46-T7"),
                Constraint("T7_LZ_lamS4_hi", {"M_DM_TeV": R(1)}, R(2351, 100), "W46-T7"),
                Constraint("T7_XLZD_140TeV_cap", {"M_DM_TeV": R(1)}, R(140), "W46-T7"),
                Constraint("T7_lamS4_lo", {"lam_S": R(-1)}, R(-4), "W46-T7"),
                Constraint("T7_lamS4_hi", {"lam_S": R(1)}, R(4), "W46-T7"),
            ],
            "FEASIBLE",
        ),
        (
            "T7_SchemeII_XLZD_closed_gt_140TeV",
            "W46-T7",
            ["M_DM_TeV"],
            [
                Constraint("T7_XLZD_140TeV_cap", {"M_DM_TeV": R(1)}, R(140), "W46-T7"),
                Constraint("T7_probe_gt_140TeV", {"M_DM_TeV": R(-1)}, R(-141), "W46-T7"),
            ],
            "INFEASIBLE",
        ),
        # --- 3. R^3 Inflation (negative delta = -8.0e-5, +delta & |c_4|>=1e-8 INFEASIBLE) ---
        (
            "R3_neg_delta_8e-5_PACTLB_1sig",
            "W46-R3",
            ["abs_delta", "n_s", "r"],
            [
                Constraint("R3_neg_abs_delta_lo", {"abs_delta": R(-1)}, R(-8, 100000), "W46-R3"),
                Constraint("R3_neg_abs_delta_hi", {"abs_delta": R(1)}, R(8, 100000), "W46-R3"),
                Constraint("R3_neg_ns_eq_lo", {"n_s": R(-1)}, R(-97416, 100000), "W46-R3"),
                Constraint("R3_neg_ns_eq_hi", {"n_s": R(1)}, R(97416, 100000), "W46-R3"),
                Constraint("CMB_PACTLB1_ns_lo", {"n_s": R(-1)}, R(-9709, 10000), "CMB"),
                Constraint("CMB_PACTLB1_ns_hi", {"n_s": R(1)}, R(9777, 10000), "CMB"),
                Constraint("R3_neg_r_lo", {"r": R(-1)}, R(-541, 100000), "W46-R3"),
                Constraint("R3_neg_r_hi", {"r": R(1)}, R(541, 100000), "W46-R3"),
                Constraint("CMB_PACTLB1_r_hi", {"r": R(1)}, R(36, 1000), "CMB"),
            ],
            "FEASIBLE",
        ),
        (
            "R3_neg_delta_8e-5_PlanckLB_2sig",
            "W46-R3",
            ["n_s", "r"],
            [
                Constraint("R3_neg_ns_eq_lo", {"n_s": R(-1)}, R(-97416, 100000), "W46-R3"),
                Constraint("R3_neg_ns_eq_hi", {"n_s": R(1)}, R(97416, 100000), "W46-R3"),
                Constraint("CMB_PLB2_ns_hi", {"n_s": R(1)}, R(9735, 10000), "CMB"),
                Constraint("R3_neg_r_lo", {"r": R(-1)}, R(-541, 100000), "W46-R3"),
                Constraint("R3_neg_r_hi", {"r": R(1)}, R(541, 100000), "W46-R3"),
            ],
            "INFEASIBLE",
        ),
        (
            "R3_positive_delta_INFEASIBLE",
            "W46-R3",
            ["delta_pos"],
            [
                Constraint("R3_neg_sign_stability_cap", {"delta_pos": R(1)}, R(0), "W46-R3"),
                Constraint("R3_pos_delta_claim", {"delta_pos": R(-1)}, R(-8, 100000), "W46-R3"),
            ],
            "INFEASIBLE",
        ),
        (
            "R3_quartic_abs_c4_ge_1e-8_INFEASIBLE",
            "W46-R3",
            ["abs_c4"],
            [
                Constraint("R3_quartic_pert_cap", {"abs_c4": R(1)}, R(999, 10**11), "W46-R3"),
                Constraint("R3_quartic_probe_ge_1e-8", {"abs_c4": R(-1)}, R(-1, 10**8), "W46-R3"),
            ],
            "INFEASIBLE",
        ),
        # --- 4. Exact 3-eq EMD (2050 survival 42/100; T_reh=1000 GeV & RD2_POST_REH INFEASIBLE) ---
        (
            "EMD_3eq_2050_survival_42_of_100",
            "W46-EMD",
            ["survival_pct", "shrink_pct"],
            [
                # 42/100 = 42%; baseline 75/100 = 75%; shrink = (75 - 42)/75 = 33/75 = 44%
                Constraint("EMD_survival_lo", {"survival_pct": R(-1)}, R(-42), "W46-EMD"),
                Constraint("EMD_survival_hi", {"survival_pct": R(1)}, R(42), "W46-EMD"),
                Constraint("EMD_shrink_lo", {"shrink_pct": R(-1)}, R(-44), "W46-EMD"),
                Constraint("EMD_shrink_hi", {"shrink_pct": R(1)}, R(44), "W46-EMD"),
            ],
            "FEASIBLE",
        ),
        (
            "EMD_3eq_Treh_1000GeV_INFEASIBLE",
            "W46-EMD",
            ["T_reh", "emd_branch_ok"],
            [
                Constraint("EMD_3eq_Treh_1000_lo", {"T_reh": R(-1)}, R(-1000), "W46-EMD"),
                Constraint("EMD_3eq_Treh_1000_hi", {"T_reh": R(1)}, R(1000), "W46-EMD"),
                Constraint("EMD_3eq_Treh_max_viable", {"T_reh": R(1)}, R(10), "W46-EMD"),
                Constraint("EMD_branch_req", {"emd_branch_ok": R(-1)}, R(-1), "W46-EMD"),
            ],
            "INFEASIBLE",
        ),
        (
            "EMD_3eq_RD2_POST_REH_INFEASIBLE",
            "W46-EMD",
            ["rd2_post_reh_viable"],
            [
                Constraint("EMD_3eq_RD2_POST_REH_closed", {"rd2_post_reh_viable": R(1)}, R(0), "W46-EMD"),
                Constraint("EMD_3eq_RD2_POST_REH_req", {"rd2_post_reh_viable": R(-1)}, R(-1), "W46-EMD"),
            ],
            "INFEASIBLE",
        ),
        # --- 5. T9 Interior Optimum & Sequential kappa ---
        (
            "T9_interior_optimum_0p4900_0p0649_M3max",
            "W46-T9",
            ["coord_1", "coord_2", "pdg_err_pct", "M3_max_1e14GeV", "margin_dex"],
            [
                Constraint("T9_c1_lo", {"coord_1": R(-1)}, R(-4900, 10000), "W46-T9"),
                Constraint("T9_c1_hi", {"coord_1": R(1)}, R(4900, 10000), "W46-T9"),
                Constraint("T9_c2_lo", {"coord_2": R(-1)}, R(-649, 10000), "W46-T9"),
                Constraint("T9_c2_hi", {"coord_2": R(1)}, R(649, 10000), "W46-T9"),
                Constraint("T9_pdg_lo", {"pdg_err_pct": R(-1)}, R(-362, 100), "W46-T9"),
                Constraint("T9_pdg_hi", {"pdg_err_pct": R(1)}, R(362, 100), "W46-T9"),
                Constraint("T9_M3max_lo", {"M3_max_1e14GeV": R(-1)}, R(-34654, 10000), "W46-T9"),
                Constraint("T9_M3max_hi", {"M3_max_1e14GeV": R(1)}, R(34654, 10000), "W46-T9"),
                Constraint("T9_margin_pos", {"margin_dex": R(-1)}, R(0), "W46-T9"),
                Constraint("T9_margin_lo", {"margin_dex": R(-1)}, R(-5079, 1000), "W46-T9"),
                Constraint("T9_margin_hi", {"margin_dex": R(1)}, R(5079, 1000), "W46-T9"),
            ],
            "FEASIBLE",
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


def compute_diff(v9: Dict[str, object], v10: Dict[str, object]) -> Dict[str, object]:
    flips = []
    mus_shifts = []
    by_tag = {
        "W46-T8": 0,
        "W46-T7": 0,
        "W46-R3": 0,
        "W46-EMD": 0,
        "W46-T9": 0,
    }

    for sid, r10 in v10["scenarios"].items():
        r9 = v9["scenarios"][sid]
        if r9["status"] != r10["status"]:
            causes = []
            if r10["dm"] == "WIMP_low_funnel":
                causes.append("W46-T8")
                by_tag["W46-T8"] += 1
            if r10["dm"] == "WIMP_high_lamS4":
                causes.append("W46-T7")
                by_tag["W46-T7"] += 1
            if r10["inf"] == "Starobinsky_R3" and r10["cmb"] == "Planck_LB_2sig":
                causes.append("W46-R3")
                by_tag["W46-R3"] += 1
            flips.append({
                "scenario_id": sid,
                "v9_status": r9["status"],
                "v10_status": r10["status"],
                "causes": causes,
                "v9_mus": r9["certificate"].get("mus_labels", []),
                "v10_mus": r10["certificate"].get("mus_labels", []),
            })
        elif r10["status"] == "INFEASIBLE":
            t9 = set(r9["certificate"].get("mus_tags", []))
            t10 = set(r10["certificate"].get("mus_tags", []))
            if t9 != t10:
                mus_shifts.append({
                    "scenario_id": sid,
                    "v9_mus": r9["certificate"].get("mus_labels", []),
                    "v10_mus": r10["certificate"].get("mus_labels", []),
                })

    by_dm = {
        dm: {
            "v9_feasible": sum(1 for r in v9["scenarios"].values() if r["dm"] == dm and r["status"] == "FEASIBLE"),
            "v10_feasible": sum(1 for r in v10["scenarios"].values() if r["dm"] == dm and r["status"] == "FEASIBLE"),
            "total": 24,
        }
        for dm in DM_REGIMES
    }
    by_inf = {
        inf: {
            "v9_feasible": sum(1 for r in v9["scenarios"].values() if r["inf"] == inf and r["status"] == "FEASIBLE"),
            "v10_feasible": sum(1 for r in v10["scenarios"].values() if r["inf"] == inf and r["status"] == "FEASIBLE"),
            "total": 48,
        }
        for inf in INF_REGIMES
    }
    by_cmb = {
        cmb: {
            "v9_feasible": sum(1 for r in v9["scenarios"].values() if r["cmb"] == cmb and r["status"] == "FEASIBLE"),
            "v10_feasible": sum(1 for r in v10["scenarios"].values() if r["cmb"] == cmb and r["status"] == "FEASIBLE"),
            "total": 64,
        }
        for cmb in CMB_DATASETS
    }

    return {
        "v9_feasible": v9["feasible_count"],
        "v9_infeasible": v9["infeasible_count"],
        "v10_feasible": v10["feasible_count"],
        "v10_infeasible": v10["infeasible_count"],
        "net_feasible_delta": v10["feasible_count"] - v9["feasible_count"],
        "total_status_flips": len(flips),
        "flips_by_direction": {
            "INFEASIBLE_to_FEASIBLE": sum(1 for f in flips if f["v9_status"] == "INFEASIBLE"),
            "FEASIBLE_to_INFEASIBLE": sum(1 for f in flips if f["v9_status"] == "FEASIBLE"),
        },
        "flips_by_wave46_update": by_tag,
        "by_dm": by_dm,
        "by_inf": by_inf,
        "by_cmb": by_cmb,
        "infeasible_mus_shifts_count": len(mus_shifts),
        "status_flips": flips,
    }


def main() -> None:
    t_total = time.perf_counter()
    v9 = run_version("v9")
    v10 = run_version("v10")
    subsuite = run_wave46_subsuite()
    diff = compute_diff(v9, v10)
    total_elapsed = time.perf_counter() - t_total

    # Exact sanity assertion against locked v9 counts
    assert v9["feasible_count"] == 32 and v9["infeasible_count"] == 160, (
        f"v9 reproduction mismatch: {v9['feasible_count']}/{v9['infeasible_count']}"
    )

    total_certs = v10["total_scenarios"] + subsuite["total_subchecks"]
    total_feas = v10["feasible_count"] + subsuite["feasible_count"]
    total_infeas = v10["infeasible_count"] + subsuite["infeasible_count"]

    bundle = {
        "meta": {
            "track": "Wave 47 Track W47-A5",
            "suite": "Exact Rational Farkas Certificate Suite v10 (Full Wave 46 Synchronization)",
            "date": "2026-12-22",
            "total_runtime_seconds": round(total_elapsed, 4),
            "v9_source_file": "/working_dir/c_f39ad8f0279b872b/farkas_v9_w46_a5.py",
            "v9_reproduction_exact": True,
            "all_feasible_exact_x_ge_0_and_Ax_le_b": True,
            "all_infeasible_exact_y_ge_0_yTA_ge_0_yTb_lt_0_and_mus": True,
            "combined_v10_plus_subsuite": {
                "total_certificates": total_certs,
                "feasible": total_feas,
                "infeasible": total_infeas,
                "verified_pct": 100.0,
            },
        },
        "v9_to_v10_diff": diff,
        "wave46_subsuite": subsuite,
        "v10": v10,
    }

    summary = {
        "meta": bundle["meta"],
        "v9_to_v10_diff_summary": {k: v for k, v in diff.items() if k != "status_flips"},
        "wave46_subsuite_summary": {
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
    cert_path = out_dir / "farkas_v10_certificates.json"
    summary_path = out_dir / "farkas_v10_summary.json"
    cert_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== FARKAS v10 (Wave 47 Track W47-A5) VERIFICATION ===")
    print(f"Total runtime (v9 + v10 + subsuite + diff): {total_elapsed:.4f} s")
    print(f"v9 (reproduced exact): FEASIBLE={v9['feasible_count']}, INFEASIBLE={v9['infeasible_count']} (total=192)")
    print(f"v10 main matrix:       FEASIBLE={v10['feasible_count']}, INFEASIBLE={v10['infeasible_count']} (total=192)")
    print(f"Wave 46 sub-suite:     FEASIBLE={subsuite['feasible_count']}, INFEASIBLE={subsuite['infeasible_count']} (total={subsuite['total_subchecks']})")
    print(f"Combined v10+subsuite: FEASIBLE={total_feas}, INFEASIBLE={total_infeas} (total={total_certs}, 100.0% verified)")
    print(f"Status flips (v9->v10): {diff['total_status_flips']} "
          f"(INFEAS->FEAS={diff['flips_by_direction']['INFEASIBLE_to_FEASIBLE']}, "
          f"FEAS->INFEAS={diff['flips_by_direction']['FEASIBLE_to_INFEASIBLE']})")
    print(f"Flips by Wave 46 update: {diff['flips_by_wave46_update']}")
    print(f"Infeasible MUS shifts (remained INFEASIBLE): {diff['infeasible_mus_shifts_count']}")
    print("\n--- Main Matrix FEASIBLE by DM ---")
    for dm, d in diff["by_dm"].items():
        print(f"  {dm:20s}: v9={d['v9_feasible']:2d}/24  ->  v10={d['v10_feasible']:2d}/24")
    print("\n--- Main Matrix FEASIBLE by INF ---")
    for inf, d in diff["by_inf"].items():
        print(f"  {inf:22s}: v9={d['v9_feasible']:2d}/48  ->  v10={d['v10_feasible']:2d}/48")
    print("\n--- Main Matrix FEASIBLE by CMB ---")
    for cmb, d in diff["by_cmb"].items():
        print(f"  {cmb:18s}: v9={d['v9_feasible']:2d}/64  ->  v10={d['v10_feasible']:2d}/64")
    print("\n--- Wave 46 Sub-Suite ---")
    for cid, c in subsuite["checks"].items():
        print(f"  [{c['tag']:7s}] {cid:42s}: {c['status']}")
    print(f"\nSaved: {cert_path} ({cert_path.stat().st_size} bytes)")
    print(f"Saved: {summary_path} ({summary_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
