#!/usr/bin/env python3
"""
Wave 39 Track A6: Non-Factorizable Coupled Rational Farkas Proof v2
Variables x in Q^8:
    x[0] = n_s         (scalar spectral index)
    x[1] = r           (tensor-to-scalar ratio)
    x[2] = log10_M_R   (log10 of heavy right-handed neutrino mass M_R / GeV)
    x[3] = log10_Treh  (log10 of reheating temperature T_reh / GeV)
    x[4] = lam_HS      (Higgs-portal quartic coupling lambda_{HS})
    x[5] = lam_H_min   (minimum of running Higgs quartic lambda_H(mu) up to M_Pl)
    x[6] = dNeff       (extra relativistic degrees of freedom Delta N_eff)
    x[7] = k_eff       (effective BSM parameter / complexity count)

Explicit Cross-Sector Linear Inequalities (all exact fractions.Fraction):
  1. Leptogenesis-Reheating-CMB:
       log10_Treh >= log10_M_R                         (thermal leptogenesis)
       n_s <= n_s0 + c_reh * (log10_Treh - 9)          (reheating slope)
  2. Seesaw-EW-Stability (exact linearization of -a_nu * max(0, log10_M_R - 13)):
       lam_H_min <= lam_H0 + a_portal * lam_HS
       lam_H_min <= lam_H0 - a_nu * (log10_M_R - 13) + a_portal * lam_HS
  3. Portal-DM-Direct-Detection (disjunctive branches A & B):
       Branch A (thermal WIMP):    lam_HS <= b_LZ   AND  lam_HS >= lam_HS_min_wimp
       Branch B (non-thermal ext): k_eff >= k_base + 2
  4. Dark Radiation / Reheating coupling (when applicable):
       dNeff >= dNeff_base + c_N * (log10_Treh - 9)

All 16 model classes x 5 k_max in {4,5,6,7,8} x 3 regimes {R1,R2,R3} = 240 instances.
Every INFEASIBLE branch gets a complete exact rational Farkas certificate.
"""

import json
import os
from fractions import Fraction
from typing import Dict, List, Tuple

from farkas_solver import solve_farkas_exact, _frac_to_str

F = Fraction

VARS = [
    "n_s",
    "r",
    "log10_M_R",
    "log10_Treh",
    "lam_HS",
    "lam_H_min",
    "dNeff",
    "k_eff",
]

K_MAX_VALUES = [4, 5, 6, 7, 8]

# 3 Assumption Regimes (exact rationals)
REGIMES: Dict[str, Dict] = {
    "R1_PACTLB_1sig": {
        "label": "R1 Baseline P-ACT-LB 1sigma",
        "n_s_min": F(9709, 10000),   # 0.9709
        "n_s_max": F(9777, 10000),   # 0.9777
        "r_max": F(32, 1000),        # 0.032
        "dNeff_max": F(25, 100),     # 0.25
        "lam_H_floor": F(0),         # absolute EW vacuum stability
        "b_LZ": F(4, 100),           # LZ direct-detection portal cap 0.04
        "log10_M_R_lep": F(9),       # Davidson-Ibarra thermal leptogenesis floor
        "log10_Treh_max": F(15),     # perturbative reheating ceiling
    },
    "R2_PACTLB_2sig": {
        "label": "R2 P-ACT-LB 2sigma",
        "n_s_min": F(9675, 10000),   # 0.9675
        "n_s_max": F(9811, 10000),   # 0.9811
        "r_max": F(38, 1000),        # 0.038
        "dNeff_max": F(35, 100),     # 0.35
        "lam_H_floor": F(-5, 1000),  # mild metastability tolerance -0.005
        "b_LZ": F(6, 100),           # slightly relaxed portal cap 0.06
        "log10_M_R_lep": F(17, 2),   # 8.5 (flavored leptogenesis relaxation)
        "log10_Treh_max": F(16),     # high reheating ceiling
    },
    "R3_Planck18_1sig": {
        "label": "R3 Planck18 1sigma",
        "n_s_min": F(9607, 10000),   # 0.9607
        "n_s_max": F(9691, 10000),   # 0.9691
        "r_max": F(36, 1000),        # 0.036
        "dNeff_max": F(30, 100),     # 0.30
        "lam_H_floor": F(0),         # absolute EW vacuum stability
        "b_LZ": F(4, 100),           # LZ direct-detection portal cap 0.04
        "log10_M_R_lep": F(9),       # Davidson-Ibarra thermal leptogenesis floor
        "log10_Treh_max": F(15),     # perturbative reheating ceiling
    },
}

# Cross-sector physical coupling constants (exact rationals)
A_NU = F(2, 100)       # 0.02 drop in lam_H_min per decade above log10(M_R) = 13
A_PORTAL = F(1, 2)     # 0.50 stabilization of lam_H_min per unit lam_HS
LAM_H0_SM = F(-15, 1000)  # -0.015 SM top-pole minimum Higgs quartic baseline

# 16 Model Classes (12 baseline + 4 new S1-S4 neutrino/stealth/axion classes)
MODELS: List[Dict] = [
    {
        "id": "M01_SM_Minimal",
        "group": "baseline",
        "k_base": 0,
        "n_s0": F(9600, 10000), "c_reh": F(5, 10000), "r_min": F(1, 1000),
        "uses_thermal_lep": True, "has_portal_dm": False, "lam_HS_max": F(0),
        "lam_H0": LAM_H0_SM, "dNeff_base": F(45, 1000), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(1),
        "seesaw_fixed_floor": None,
        "notes": "Minimal SM baseline (no portal stabilizer, no inflaton).",
    },
    {
        "id": "M02_Starobinsky_Pure",
        "group": "baseline",
        "k_base": 1,
        "n_s0": F(9655, 10000), "c_reh": F(10, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": True, "has_portal_dm": False, "lam_HS_max": F(0),
        "lam_H0": LAM_H0_SM, "dNeff_base": F(45, 1000), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(8),
        "seesaw_fixed_floor": None,
        "notes": "Pure R^2 Starobinsky inflation without BSM stabilizer or DM.",
    },
    {
        "id": "M03_Higgs_Inflation",
        "group": "baseline",
        "k_base": 1,
        "n_s0": F(9665, 10000), "c_reh": F(10, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": True, "has_portal_dm": False, "lam_HS_max": F(0),
        "lam_H0": LAM_H0_SM, "dNeff_base": F(45, 1000), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(12),
        "seesaw_fixed_floor": None,
        "notes": "Metric Higgs inflation (requires EW stability up to M_Pl/sqrt(xi)).",
    },
    {
        "id": "M04_AlphaAttractor_T",
        "group": "baseline",
        "k_base": 2,
        "n_s0": F(9680, 10000), "c_reh": F(12, 10000), "r_min": F(1, 1000),
        "uses_thermal_lep": True, "has_portal_dm": False, "lam_HS_max": F(0),
        "lam_H0": LAM_H0_SM, "dNeff_base": F(45, 1000), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(8),
        "seesaw_fixed_floor": None,
        "notes": "alpha-attractor T-model (no EW portal stabilizer).",
    },
    {
        "id": "M05_Natural_Inflation",
        "group": "baseline",
        "k_base": 2,
        "n_s0": F(9580, 10000), "c_reh": F(4, 10000), "r_min": F(50, 1000),
        "uses_thermal_lep": True, "has_portal_dm": False, "lam_HS_max": F(0),
        "lam_H0": LAM_H0_SM, "dNeff_base": F(45, 1000), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(6),
        "seesaw_fixed_floor": None,
        "notes": "Natural inflation (high tensor-to-scalar ratio r >= 0.050).",
    },
    {
        "id": "M06_Starobinsky_WIMP",
        "group": "baseline",
        "k_base": 3,
        "n_s0": F(9660, 10000), "c_reh": F(10, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": True, "has_portal_dm": True, "lam_HS_min_wimp": F(3, 100),
        "lam_H0": LAM_H0_SM, "dNeff_base": F(5, 100), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(9),
        "seesaw_fixed_floor": None,
        "notes": "Starobinsky + real singlet scalar Higgs-portal WIMP.",
    },
    {
        "id": "M07_Starobinsky_PQ",
        "group": "baseline",
        "k_base": 3,
        "n_s0": F(9660, 10000), "c_reh": F(10, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": True, "has_portal_dm": False, "lam_HS_max": F(0),
        "lam_H0": LAM_H0_SM, "dNeff_base": F(18, 100), "c_N": F(2, 100),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(9),
        "seesaw_fixed_floor": None,
        "notes": "Starobinsky + post-inflationary PQ axion (thermal axion dNeff slope).",
    },
    {
        "id": "M08_Higgs_Seesaw",
        "group": "baseline",
        "k_base": 4,
        "n_s0": F(9670, 10000), "c_reh": F(8, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": True, "uses_narrow_lep_window": True,
        "has_portal_dm": False, "lam_HS_max": F(0),
        "lam_H0": F(5, 1000), "dNeff_base": F(45, 1000), "c_N": F(0),
        "log10_M_R_min": F(10), "log10_M_R_max": F(15), "log10_Treh_min": F(12),
        "seesaw_fixed_floor": None,
        "notes": "Metric Higgs inflation + high-scale Type-I Seesaw (coupled CMB-Reh-MR-EW chain).",
    },
    {
        "id": "M09_Starobinsky_Seesaw_Only",
        "group": "baseline",
        "k_base": 3,
        "n_s0": F(9660, 10000), "c_reh": F(8, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": True, "uses_narrow_lep_window": True,
        "has_portal_dm": False, "lam_HS_max": F(0),
        "lam_H0": F(5, 1000), "dNeff_base": F(45, 1000), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(9),
        "seesaw_fixed_floor": None,
        "notes": "Starobinsky + Type-I Seesaw (coupled CMB-Reh-MR-EW chain).",
    },
    {
        "id": "M10_R2Higgs_Scalaron_WIMP",
        "group": "baseline",
        "k_base": 4,
        "n_s0": F(9670, 10000), "c_reh": F(12, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": True, "uses_narrow_lep_window": False,
        "has_portal_dm": True, "lam_HS_min_wimp": F(3, 100),
        "lam_H0": F(-5, 1000), "dNeff_base": F(5, 100), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(9),
        "seesaw_fixed_floor": None,
        "notes": "R^2-Higgs mixed inflation + singlet WIMP (partial scalaron stabilization).",
    },
    {
        "id": "M11_NuMSM_Pure",
        "group": "baseline",
        "k_base": 4,
        "n_s0": F(9640, 10000), "c_reh": F(5, 10000), "r_min": F(2, 1000),
        "uses_thermal_lep": False, "uses_narrow_lep_window": False,
        "has_portal_dm": False, "lam_HS_max": F(0),
        "lam_H0": LAM_H0_SM, "dNeff_base": F(5, 100), "c_N": F(0),
        "log10_M_R_min": F(0), "log10_M_R_max": F(2), "log10_Treh_min": F(3),
        "seesaw_fixed_floor": None,
        "notes": "Minimal nuMSM (GeV-scale resonant leptogenesis, no EW stabilizer).",
    },
    {
        "id": "M12_AlphaAttractor_PQ_Seesaw",
        "group": "baseline",
        "k_base": 6,
        "n_s0": F(9685, 10000), "c_reh": F(12, 10000), "r_min": F(1, 1000),
        "uses_thermal_lep": True, "uses_narrow_lep_window": True,
        "has_portal_dm": True, "lam_HS_min_wimp": F(2, 100),
        "lam_H0": F(-10, 1000), "dNeff_base": F(15, 100), "c_N": F(2, 100),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(9),
        "seesaw_fixed_floor": None,
        "notes": "alpha-attractor + PQ axion + Type-I Seesaw (high complexity k_base=6).",
    },
    # --- 4 NEW NEUTRINO / STEALTH / AXION CLASSES (S1-S4) ---
    {
        "id": "S1_Starobinsky_Singlet_Seesaw",
        "group": "new_S",
        "k_base": 5,
        "n_s0": F(9665, 10000), "c_reh": F(8, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": True, "uses_narrow_lep_window": True,
        "has_portal_dm": True, "lam_HS_min_wimp": F(3, 100),
        "lam_H0": LAM_H0_SM, "dNeff_base": F(5, 100), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(9),
        "seesaw_fixed_floor": None,
        "notes": "S1: Starobinsky + Singlet Scalar + Type-I Seesaw (genuine 3-link cross-sector coupling).",
    },
    {
        "id": "S2_Starobinsky_NuMSM_XiH",
        "group": "new_S",
        "k_base": 6,
        "n_s0": F(9675, 10000), "c_reh": F(12, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": False, "uses_narrow_lep_window": False,
        "has_portal_dm": True, "lam_HS_min_wimp": F(3, 100),
        "lam_H0": F(-5, 1000), "dNeff_base": F(10, 100), "c_N": F(1, 100),
        "log10_M_R_min": F(0), "log10_M_R_max": F(2), "log10_Treh_min": F(9),
        "seesaw_fixed_floor": None,
        "notes": "S2: Starobinsky + nuMSM + xi_H (low-scale M_R evades Seesaw-EW penalty).",
    },
    {
        "id": "S3_AlphaAttractor_XiH_FIMP_Stealth",
        "group": "new_S",
        "k_base": 6,
        "n_s0": F(9685, 10000), "c_reh": F(14, 10000), "r_min": F(1, 1000),
        "uses_thermal_lep": True, "uses_narrow_lep_window": False,
        "has_portal_dm": True, "lam_HS_min_wimp": F(1, 100),
        "lam_H0": F(0), "dNeff_base": F(5, 100), "c_N": F(0),
        "log10_M_R_min": F(9), "log10_M_R_max": F(14), "log10_Treh_min": F(9),
        "seesaw_fixed_floor": None,
        "notes": "S3: alpha-attractor + xi_H + FIMP Stealth (minimal portal, stealth DM).",
    },
    {
        "id": "S4_PostInf_PQ_Axion_R2_Stabilizer",
        "group": "new_S",
        "k_base": 5,
        "n_s0": F(9665, 10000), "c_reh": F(8, 10000), "r_min": F(3, 1000),
        "uses_thermal_lep": True, "uses_narrow_lep_window": True,
        "has_portal_dm": True, "lam_HS_min_wimp": F(3, 100),
        "lam_H0": F(-5, 1000), "dNeff_base": F(16, 100), "c_N": F(2, 100),
        "log10_M_R_min": F(9), "log10_M_R_max": F(15), "log10_Treh_min": F(9),
        "seesaw_fixed_floor": None,
        "notes": "S4: Post-inf PQ Axion + R^2 + Stabilizer (thermal axion dNeff + CMB reheating + Seesaw coupling).",
    },
]


def _row(coeffs: Dict[int, Fraction], rhs: Fraction, name: str) -> Tuple[List[Fraction], Fraction, str]:
    vec = [F(0)] * 8
    for idx, val in coeffs.items():
        vec[idx] = val
    return vec, rhs, name


def build_lp_branch(
    model: Dict,
    k_max: int,
    regime: Dict,
    branch: str,
) -> Tuple[List[List[Fraction]], List[Fraction], List[str], List[bool]]:
    """
    Build exact A x <= b for a given (model, k_max, regime, branch).
    branch in {"A_WIMP_thermal", "B_NonThermal_ext", "single"}.

    Returns (A, b, row_names, is_cross_sector).
    """
    rows = []

    def add(coeffs: Dict[int, Fraction], rhs: Fraction, name: str, cross: bool = False):
        vec, r, nm = _row(coeffs, rhs, name)
        rows.append((vec, r, nm, cross))

    # --- 1. Observational CMB & Cosmological bounds ---
    add({0: F(-1)}, -regime["n_s_min"], "obs_ns_min", False)          # n_s >= n_s_min
    add({0: F(1)}, regime["n_s_max"], "obs_ns_max", False)            # n_s <= n_s_max
    add({1: F(1)}, regime["r_max"], "obs_r_max", False)               # r <= r_max
    add({1: F(-1)}, -model["r_min"], "model_r_min", False)            # r >= r_min
    add({6: F(1)}, regime["dNeff_max"], "obs_dNeff_max", False)       # dNeff <= dNeff_max
    add({5: F(-1)}, -regime["lam_H_floor"], "ew_lamH_floor", False)   # lam_H_min >= floor

    # --- 2. Parameter complexity bounds ---
    add({7: F(1)}, F(k_max), "complexity_k_max", False)               # k_eff <= k_max
    add({7: F(-1)}, F(-model["k_base"]), "complexity_k_base", False)  # k_eff >= k_base

    # --- 3. Reheating & Neutrino scale box bounds ---
    add({3: F(-1)}, -model["log10_Treh_min"], "model_Treh_min", False)
    add({3: F(1)}, regime["log10_Treh_max"], "obs_Treh_max", False)
    m_r_floor = model["log10_M_R_min"]
    if model["uses_thermal_lep"]:
        m_r_floor = max(m_r_floor, regime["log10_M_R_lep"])
    if model.get("seesaw_fixed_floor") is not None:
        m_r_floor = max(m_r_floor, model["seesaw_fixed_floor"])
    add({2: F(-1)}, -m_r_floor, "model_MR_min", False)
    add({2: F(1)}, model["log10_M_R_max"], "model_MR_max", False)

    # --- 4. CROSS-SECTOR: Leptogenesis-Reheating-CMB ---
    if model["uses_thermal_lep"]:
        # log10_M_R - log10_Treh <= 0  <==>  T_reh >= M_R
        add({2: F(1), 3: F(-1)}, F(0), "CS_lep_reh_thermal", True)
    if model.get("uses_narrow_lep_window", False):
        # log10_Treh - log10_M_R <= 1  <==>  T_reh <= 10 * M_R (resonant/washout-safe window)
        add({3: F(1), 2: F(-1)}, F(1), "CS_reh_MR_window", True)
    # n_s - c_reh * log10_Treh <= n_s0 - 9 * c_reh
    c_reh = model["c_reh"]
    add({0: F(1), 3: -c_reh}, model["n_s0"] - 9 * c_reh, "CS_cmb_reh_slope", True)

    # --- 5. CROSS-SECTOR: Seesaw-EW-Stability (exact piecewise-linear conjunction) ---
    # lam_H_min <= lam_H0 - a_nu * max(0, log10_M_R - 13) + a_portal * lam_HS
    # Part 1: lam_H_min - a_portal * lam_HS <= lam_H0
    add({5: F(1), 4: -A_PORTAL}, model["lam_H0"], "CS_ew_portal_base", True)
    # Part 2: lam_H_min + a_nu * log10_M_R - a_portal * lam_HS <= lam_H0 + 13 * a_nu
    add(
        {5: F(1), 2: A_NU, 4: -A_PORTAL},
        model["lam_H0"] + 13 * A_NU,
        "CS_ew_seesaw_portal",
        True,
    )

    # --- 6. CROSS-SECTOR: Dark radiation / thermal axion reheating slope ---
    c_N = model["c_N"]
    if c_N > 0:
        # dNeff - c_N * log10_Treh >= dNeff_base - 9 * c_N
        # => -dNeff + c_N * log10_Treh <= -dNeff_base + 9 * c_N
        add({6: F(-1), 3: c_N}, -model["dNeff_base"] + 9 * c_N, "CS_dNeff_reh_slope", True)
    else:
        add({6: F(-1)}, -model["dNeff_base"], "model_dNeff_base", False)

    # --- 7. Portal-DM-Direct-Detection Coupling ---
    add({4: F(-1)}, F(0), "lam_HS_nonneg", False)  # lam_HS >= 0
    if model["has_portal_dm"]:
        if branch == "A_WIMP_thermal":
            add({4: F(1)}, regime["b_LZ"], "CS_portal_LZ_cap", True)
            add({4: F(-1)}, -model["lam_HS_min_wimp"], "model_WIMP_relic_floor", False)
        elif branch == "B_NonThermal_ext":
            # Non-thermal 2nd scalar / sterile neutrino: relaxes LZ cap, requires k_eff >= k_base + 2
            add({4: F(1)}, F(1, 10), "lam_HS_perturb_cap", False)  # mild perturbativity cap 0.1
            add({7: F(-1)}, F(-(model["k_base"] + 2)), "CS_nonthermal_k_penalty", True)
        else:
            raise ValueError(f"Unknown branch: {branch}")
    else:
        add({4: F(1)}, model["lam_HS_max"], "model_lam_HS_max", False)

    A = [r[0] for r in rows]
    b = [r[1] for r in rows]
    names = [r[2] for r in rows]
    is_cross = [r[3] for r in rows]
    return A, b, names, is_cross


def serialize_cert(
    res: Dict,
    A: List[List[Fraction]],
    b: List[Fraction],
    row_names: List[str],
    is_cross: List[bool],
) -> Dict:
    if res["status"] == "FEASIBLE":
        return {
            "status": "FEASIBLE",
            "iterations": res["iterations"],
            "x_witness": [_frac_to_str(v) for v in res["x"]],
        }
    y = res["y"]
    cross_active = [
        {"index": i, "name": row_names[i], "weight": _frac_to_str(y[i])}
        for i in range(len(y))
        if y[i] > 0 and is_cross[i]
    ]
    all_active = [
        {"index": i, "name": row_names[i], "weight": _frac_to_str(y[i]), "cross_sector": is_cross[i]}
        for i in range(len(y))
        if y[i] > 0
    ]
    return {
        "status": "INFEASIBLE",
        "iterations": res["iterations"],
        "delta": _frac_to_str(res["delta"]),
        "sum_y": _frac_to_str(res["sum_y"]),
        "support_size": len(all_active),
        "cross_sector_support_size": len(cross_active),
        "non_factorizable_core": len(cross_active) >= 3,
        "y": [_frac_to_str(v) for v in y],
        "A": [[_frac_to_str(c) for c in row] for row in A],
        "b": [_frac_to_str(v) for v in b],
        "row_names": row_names,
        "is_cross_sector": is_cross,
        "active_constraints": all_active,
    }


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    records = []

    total_instances = 0
    feasible_instances = 0
    infeasible_instances = 0
    total_branches = 0
    infeasible_branches = 0
    feasible_branches = 0
    non_fact_branches = 0
    non_fact_instances = 0

    for model in MODELS:
        for regime_id, regime in REGIMES.items():
            for k_max in K_MAX_VALUES:
                total_instances += 1
                branches = ["A_WIMP_thermal", "B_NonThermal_ext"] if model["has_portal_dm"] else ["single"]
                branch_results = {}
                any_feasible = False
                any_non_fact = False

                for br in branches:
                    total_branches += 1
                    A, b, names, is_cross = build_lp_branch(model, k_max, regime, br)
                    res = solve_farkas_exact(A, b, row_names=names)
                    cert = serialize_cert(res, A, b, names, is_cross)
                    branch_results[br] = cert
                    if cert["status"] == "FEASIBLE":
                        any_feasible = True
                        feasible_branches += 1
                    else:
                        infeasible_branches += 1
                        if cert["non_factorizable_core"]:
                            non_fact_branches += 1
                            any_non_fact = True

                inst_status = "FEASIBLE" if any_feasible else "INFEASIBLE"
                if any_feasible:
                    feasible_instances += 1
                else:
                    infeasible_instances += 1
                    if any_non_fact:
                        non_fact_instances += 1

                records.append({
                    "model_id": model["id"],
                    "group": model["group"],
                    "k_base": model["k_base"],
                    "regime_id": regime_id,
                    "k_max": k_max,
                    "instance_status": inst_status,
                    "has_non_factorizable_core": any_non_fact,
                    "branches": branch_results,
                })

    summary = {
        "track": "Wave 39 Track A6",
        "date": "2026-12-22",
        "variables": VARS,
        "dimension": len(VARS),
        "n_models": len(MODELS),
        "n_regimes": len(REGIMES),
        "k_max_values": K_MAX_VALUES,
        "total_instances": total_instances,
        "feasible_instances": feasible_instances,
        "infeasible_instances": infeasible_instances,
        "infeasible_instances_with_non_fact_core": non_fact_instances,
        "total_branches": total_branches,
        "feasible_branches": feasible_branches,
        "infeasible_branches": infeasible_branches,
        "infeasible_branches_with_non_fact_core": non_fact_branches,
        "coupling_constants": {
            "A_NU": _frac_to_str(A_NU),
            "A_PORTAL": _frac_to_str(A_PORTAL),
            "LAM_H0_SM": _frac_to_str(LAM_H0_SM),
        },
        "regimes": {
            rid: {k: (_frac_to_str(v) if isinstance(v, Fraction) else v) for k, v in r.items()}
            for rid, r in REGIMES.items()
        },
    }

    payload = {"summary": summary, "records": records}
    out_path = os.path.join(out_dir, "wave39_a6_certificates.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== Wave 39 Track A6 Summary ===")
    for k, v in summary.items():
        if k not in ("regimes", "coupling_constants"):
            print(f"  {k}: {v}")
    print(f"Saved JSON certificates to: {out_path}")

    # Print sample non-factorizable cores (especially S1-S4)
    print("\n=== Non-Factorizable Conflict Core Examples (cross_sector_support_size >= 3) ===")
    shown = 0
    for rec in records:
        if rec["group"] == "new_S" and rec["k_max"] == 8 and rec["instance_status"] == "INFEASIBLE":
            for br, cert in rec["branches"].items():
                if cert["status"] == "INFEASIBLE" and cert["non_factorizable_core"]:
                    print(f"\n[{rec['model_id']} | {rec['regime_id']} | k_max={rec['k_max']} | {br}]")
                    print(f"  Delta = {cert['delta']}, support_size = {cert['support_size']}, cross_sector = {cert['cross_sector_support_size']}")
                    for ac in cert["active_constraints"]:
                        tag = "CROSS" if ac["cross_sector"] else "BOUND"
                        print(f"    [{tag}] {ac['name']}: y = {ac['weight']}")
                    shown += 1
                    if shown >= 8:
                        break
        if shown >= 8:
            break


if __name__ == "__main__":
    main()
