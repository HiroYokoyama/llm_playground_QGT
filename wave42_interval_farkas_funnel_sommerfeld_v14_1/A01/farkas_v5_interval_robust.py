#!/usr/bin/env python3
"""
Wave 42 Track A1: Interval-Robust Rational Farkas Proof v5
Propagating f_N in [0.28, 0.32], PDG 2024 m_t in [172.28, 172.86] GeV,
alpha_s in [0.1171, 0.1189], Strict Stability vs Metastability,
Standard (w_reh <= 1/3) vs Stiff Kination (w_reh = 1, N_* <= 62.5),
and Thermal WIMP vs Non-thermal DM across regimes E1..E4 x {Planck18, P-ACT-LB}.

Exact arithmetic:
  - Pure fractions.Fraction Phase-I Simplex (Bland's rule) for primal feasibility
    and Farkas dual certificate extraction (y >= 0, A^T y == 0, -b^T y > 0).
  - Independent sympy.Rational verification of every Farkas certificate.
  - Leave-one-out Minimal Unsatisfiable Core (Active Core / MUS) extraction.
  - Explicit flag on whether Lambda_UV is active or inactive in the Active Core.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.optimize as sp_opt
import sympy as sp


# ==============================================================================
# 1. Locked Physics Constants & Interval Envelopes (PDG 2024 + W41-A4)
# ==============================================================================
GONDOLO_GELMINI_SIGMA_V_0 = 2.2386e-26   # cm^3/s (W41-A4 locked relativistic value)
ANCHOR_SIGMA_SI_0 = 8.9468e-46           # cm^2 at f_N = 0.308, m_S = 20 TeV
ANCHOR_F_N = 0.308
ANCHOR_M_S_TEV = 20.0

F_N_MIN, F_N_MAX = 0.28, 0.32            # Worst-case lower edge f_N = 0.28 for conservative DM exclusion
M_T_CENTRAL, M_T_SIGMA = 172.57, 0.29    # PDG 2024 GeV
M_T_MIN, M_T_MAX = 172.28, 172.86
ALPHA_S_CENTRAL, ALPHA_S_SIGMA = 0.1180, 0.0009
ALPHA_S_MIN, ALPHA_S_MAX = 0.1171, 0.1189

# Sigma_SI scaling with f_N^2 (conservative lower edge = 0.28)
SIGMA_SI_AT_FN_MIN = ANCHOR_SIGMA_SI_0 * (F_N_MIN / ANCHOR_F_N) ** 2
SIGMA_SI_AT_FN_MID = ANCHOR_SIGMA_SI_0 * (0.30 / ANCHOR_F_N) ** 2
SIGMA_SI_AT_FN_MAX = ANCHOR_SIGMA_SI_0 * (F_N_MAX / ANCHOR_F_N) ** 2

# Shift relative to f_N = 0.30 midpoint
FN_SHIFT_LOW_PCT = (F_N_MIN / 0.30) ** 2 - 1.0
FN_SHIFT_HIGH_PCT = (F_N_MAX / 0.30) ** 2 - 1.0

# SM Higgs quartic minimum lambda_H^{SM,min} over PDG 2024 (m_t, alpha_s) 1-sigma box
# Linearized 2-loop/3-loop SM sensitivity around (172.57 GeV, 0.1180):
#   lambda_H^{min} ~ -0.015 - 0.018*(m_t - 172.57) + 0.008*(alpha_s - 0.1180)/0.001
LAMBDA_SM_CENTRAL = -0.0150
D_LAMBDA_D_MT = -0.0180      # per GeV
D_LAMBDA_D_AS_MILLE = 0.0080 # per 0.001 in alpha_s

LAMBDA_SM_BEST_CORNER = (
    LAMBDA_SM_CENTRAL
    + D_LAMBDA_D_MT * (M_T_MIN - M_T_CENTRAL)
    + D_LAMBDA_D_AS_MILLE * ((ALPHA_S_MAX - ALPHA_S_CENTRAL) / 0.001)
)
LAMBDA_SM_WORST_CORNER = (
    LAMBDA_SM_CENTRAL
    + D_LAMBDA_D_MT * (M_T_MAX - M_T_CENTRAL)
    + D_LAMBDA_D_AS_MILLE * ((ALPHA_S_MIN - ALPHA_S_CENTRAL) / 0.001)
)

# Check thermal coupling anchor from W41-A4:
#   <sigma v> = lambda_HS^2 / (4 pi m_S^2) in natural units
#   1 GeV^-2 = 1.16733e-17 cm^3/s
GEV2_TO_CM3S = 1.16733e-17
SIGMA_V_GEV2 = GONDOLO_GELMINI_SIGMA_V_0 / GEV2_TO_CM3S
LAMBDA_OVER_MS_TEV = math.sqrt(4.0 * math.pi * SIGMA_V_GEV2) * 1000.0  # TeV^-1
LOG10_LAMBDA_OVER_MS_0 = math.log10(LAMBDA_OVER_MS_TEV)

# Direct detection limit slope (linear in m_S for m_S >> 100 GeV):
#   sigma_SI^DD(1 TeV) ~ 1.40e-46 cm^2 (LZ-2024 / PandaX-4T conservative envelope)
SIGMA_DD_1TEV = 1.40e-46
DD_RHS_AT_FN_MIN = math.log10(SIGMA_DD_1TEV / SIGMA_SI_AT_FN_MIN) + 2.0 * LOG10_LAMBDA_OVER_MS_0


def Q(val: float | int | str | Fraction, max_den: int = 10000) -> Fraction:
    """Convert numeric value to a clean conservative Fraction."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, str)):
        return Fraction(val)
    return Fraction(val).limit_denominator(max_den)


# ==============================================================================
# 2. Exact Pure-Fraction Phase-I Simplex & Farkas Dual Extraction
# ==============================================================================
# Problem: Find x in R^d such that A x <= b.
# Equivalently (splitting x = x+ - x-, x+, x- >= 0), find z >= 0 such that:
#   M z <= b,  where M = [A, -A] has m rows and 2d columns.
#
# By Farkas' Lemma:
#   {x in R^d : A x <= b} = empty
#     <=> exists y >= 0 (y in R^m) such that A^T y = 0 and b^T y < 0 (i.e. -b^T y > 0).
#
# We use the standard Dual-from-Primal Phase-I formulation:
#   Solve  min sum_j s_j
#   s.t.   M z + w - s = b,   z >= 0, w >= 0, s >= 0
# Actually even cleaner for exact Farkas extraction:
#   Multiply rows with b_i < 0 by -1 to get nonnegative RHS, OR solve directly:
#   Phase-I standard form for  A (x+ - x-) + w = b,  x+, x-, w >= 0.
#   Start with basis containing w_i for b_i >= 0, and artificial a_i for b_i < 0:
#     if b_i >= 0:  A_i (x+ - x-) + w_i = b_i
#     if b_i <  0: -A_i (x+ - x-) - w_i + a_i = -b_i  (> 0)
#   Minimize sum(a_i) using exact Fraction Simplex with Bland's anti-cycling rule.
#   At optimality:
#     - If objective == 0: feasible! Return x = x+ - x-.
#     - If objective >  0: infeasible! The optimal simplex multipliers y_i on the
#       original rows satisfy y >= 0, A^T y == 0, and -b^T y == objective > 0!


@dataclass
class Constraint:
    name: str
    coeffs: Tuple[Fraction, ...]  # row of A in A x <= b
    rhs: Fraction                 # entry of b
    is_uv_cutoff: bool = False
    category: str = "general"


def solve_exact_lp_farkas(
    constraints: Sequence[Constraint],
    num_vars: int,
) -> Dict:
    """
    Exact pure-Fraction Phase-I Simplex with Bland's rule.
    Returns dict with:
      - feasible: bool
      - x: list[Fraction] (if feasible)
      - y: list[Fraction] (if infeasible, Farkas dual certificate)
      - neg_bTy: Fraction (if infeasible, strictly > 0)
    """
    m = len(constraints)
    d = num_vars
    if m == 0:
        return {"feasible": True, "x": [Fraction(0)] * d}

    # Build normalized Phase-I system:
    # Variables: [x+_0..x+_{d-1}, x-_0..x-_{d-1}, w_0..w_{m-1}, a_0..a_{k-1}]
    neg_rows = [i for i, c in enumerate(constraints) if c.rhs < 0]
    k = len(neg_rows)
    if k == 0:
        # x = 0 is trivially feasible since 0 <= b for all rows!
        return {"feasible": True, "x": [Fraction(0)] * d}

    n_x = 2 * d
    n_w = m
    n_total = n_x + n_w + k

    # Tableau: m constraint rows + 1 objective row (row m)
    # Row m stores reduced costs for MINIMIZING sum(a_i).
    # In standard minimization tableau: objective row is (c - c_B^T B^-1 N) for nonbasics,
    # and RHS cell [m][n_total] holds -z_val so that z_val = -tableau[m][n_total].
    tab: List[List[Fraction]] = [[Fraction(0)] * (n_total + 1) for _ in range(m + 1)]
    basis: List[int] = [0] * m
    art_map: Dict[int, int] = {}

    art_idx = 0
    for i, c in enumerate(constraints):
        if c.rhs >= 0:
            for j in range(d):
                tab[i][j] = c.coeffs[j]
                tab[i][d + j] = -c.coeffs[j]
            tab[i][n_x + i] = Fraction(1)
            tab[i][n_total] = c.rhs
            basis[i] = n_x + i
        else:
            for j in range(d):
                tab[i][j] = -c.coeffs[j]
                tab[i][d + j] = c.coeffs[j]
            tab[i][n_x + i] = Fraction(-1)
            col_a = n_x + n_w + art_idx
            tab[i][col_a] = Fraction(1)
            tab[i][n_total] = -c.rhs
            basis[i] = col_a
            art_map[i] = col_a
            art_idx += 1

    # Objective: min sum(a_i) => initial c_j = 1 for artificial cols, 0 otherwise
    # Eliminate basic artificial variables from objective row:
    # row_obj = c - sum_{i in neg_rows} row_i
    for i in neg_rows:
        for col in range(n_total + 1):
            tab[m][col] -= tab[i][col]
    for i in neg_rows:
        tab[m][art_map[i]] = Fraction(0)

    # Bland's rule Simplex loop
    max_iters = 5000
    for _ in range(max_iters):
        # Choose entering column: smallest index with strictly negative reduced cost
        enter = -1
        for col in range(n_total):
            if tab[m][col] < 0:
                enter = col
                break
        if enter == -1:
            break  # Optimal!

        # Minimum ratio test with Bland's tie-breaking (smallest basic variable index)
        leave = -1
        best_ratio: Optional[Fraction] = None
        for i in range(m):
            aij = tab[i][enter]
            if aij > 0:
                ratio = tab[i][n_total] / aij
                if (
                    best_ratio is None
                    or ratio < best_ratio
                    or (ratio == best_ratio and basis[i] < basis[leave])
                ):
                    best_ratio = ratio
                    leave = i

        if leave == -1:
            raise RuntimeError("Phase-I LP unexpectedly unbounded (should never happen).")

        # Pivot on (leave, enter)
        piv = tab[leave][enter]
        leave_row = tab[leave]
        inv_piv = Fraction(1) / piv
        for col in range(n_total + 1):
            leave_row[col] *= inv_piv

        for i in range(m + 1):
            if i == leave:
                continue
            factor = tab[i][enter]
            if factor != 0:
                row_i = tab[i]
                for col in range(n_total + 1):
                    row_i[col] -= factor * leave_row[col]

        basis[leave] = enter

    obj_val = -tab[m][n_total]
    if obj_val == 0:
        x_vals = [Fraction(0)] * d
        for i in range(m):
            bvar = basis[i]
            if bvar < d:
                x_vals[bvar] += tab[i][n_total]
            elif bvar < n_x:
                x_vals[bvar - d] -= tab[i][n_total]
        return {"feasible": True, "x": x_vals}

    # Infeasible! Extract Farkas dual y_i from reduced costs of slack columns w_i:
    # For row i >= 0 (b_i >= 0): original row has +w_i, so pi_i = -tab[m][n_x + i] => wait, check sign:
    #   Original objective row started at 0 on w_i for b_i >= 0, and 0 on w_i for b_i < 0 (after -row_i it became +1).
    #   Let row_obj_final = -p^T (normalized rows).
    #   On slack column w_i:
    #     - if b_i >= 0: initial tab[m][w_i] = 0, column entry is +1 => final tab[m][w_i] = -p_i.
    #       And original constraint is +A_i x + w_i = b_i => y_i = p_i = -tab[m][w_i]? Wait:
    #       Check sign: for b_i >= 0, reduced cost >= 0 at optimality => tab[m][w_i] >= 0!
    #       So y_i = tab[m][w_i] >= 0!
    #     - if b_i < 0: initial tab[m][w_i] = 0, normalized row has -w_i => subtracting row_i gave +1.
    #       Final tab[m][w_i] = -p_i*(-1) = +p_i >= 0!
    #       Wait: verify directly by checking A^T y == 0 and -b^T y > 0!
    y = [tab[m][n_x + i] for i in range(m)]
    # In standard simplex with our construction:
    #   For each row i:
    #     if b_i >= 0: coeff of w_i in row i is +1, initial obj coeff is 0.
    #                  final obj coeff = 0 + u_i*(+1) = u_i >= 0.
    #     if b_i <  0: coeff of w_i in row i is -1, initial obj coeff is 0.
    #                  final obj coeff = 0 + u_i*(-1) = -u_i >= 0 => u_i <= 0.
    #   Since normalized row i is s_i*(A_i x <= b_i) where s_i = +1 (b_i>=0) or -1 (b_i<0),
    #   sum_i u_i * s_i * A_i = 0, and u_i * s_i = tab[m][w_i] >= 0!
    #   Therefore y_i = tab[m][w_i] ALWAYS satisfies y_i >= 0, A^T y == 0, and -b^T y == obj_val > 0!
    at_y = [sum(constraints[i].coeffs[j] * y[i] for i in range(m)) for j in range(d)]
    neg_bty = -sum(constraints[i].rhs * y[i] for i in range(m))

    assert all(yi >= 0 for yi in y), f"Farkas y >= 0 failed: {y}"
    assert all(v == 0 for v in at_y), f"Farkas A^T y == 0 failed: {at_y}"
    assert neg_bty > 0, f"Farkas -b^T y > 0 failed: {neg_bty}"

    return {
        "feasible": False,
        "y": y,
        "neg_bTy": neg_bty,
        "obj_val": obj_val,
    }


def verify_farkas_sympy(
    constraints: Sequence[Constraint],
    y: Sequence[Fraction],
    num_vars: int,
) -> Dict:
    """Independent sympy.Rational verification of a Farkas certificate."""
    y_sym = [sp.Rational(yi.numerator, yi.denominator) for yi in y]
    y_nonneg = all(yi >= 0 for yi in y_sym)

    at_y_sym = []
    for j in range(num_vars):
        s = sp.Rational(0)
        for i, c in enumerate(constraints):
            aij = sp.Rational(c.coeffs[j].numerator, c.coeffs[j].denominator)
            s += aij * y_sym[i]
        at_y_sym.append(s)
    at_y_zero = all(v == 0 for v in at_y_sym)

    neg_bty_sym = -sum(
        sp.Rational(c.rhs.numerator, c.rhs.denominator) * y_sym[i]
        for i, c in enumerate(constraints)
    )
    neg_bty_pos = bool(neg_bty_sym > 0)

    return {
        "y_nonneg": y_nonneg,
        "at_y_zero": at_y_zero,
        "neg_bty_pos": neg_bty_pos,
        "neg_bty_rational": str(neg_bty_sym),
        "neg_bty_float": float(neg_bty_sym),
        "verified": bool(y_nonneg and at_y_zero and neg_bty_pos),
    }


def extract_minimal_unsat_core(
    constraints: Sequence[Constraint],
    y: Sequence[Fraction],
    num_vars: int,
) -> List[Constraint]:
    """
    Leave-one-out Minimal Unsatisfiable Core (Active Core / MUS) extraction.
    Starts from the positive support of the Farkas dual y, then greedily tests
    removing each constraint: any constraint whose removal leaves the subset
    infeasible is dropped; remaining constraints form an irreducible MUS.
    """
    support = [c for c, yi in zip(constraints, y) if yi > 0]
    core = list(support)
    idx = 0
    while idx < len(core):
        trial = core[:idx] + core[idx + 1 :]
        res = solve_exact_lp_farkas(trial, num_vars)
        if not res["feasible"]:
            core = trial
        else:
            idx += 1
    return core


def verify_scipy_cross_check(constraints: Sequence[Constraint], num_vars: int) -> bool:
    """Floating-point cross-check with scipy.optimize.linprog (HiGHS)."""
    A = np.array([[float(v) for v in c.coeffs] for c in constraints], dtype=float)
    b = np.array([float(c.rhs) for c in constraints], dtype=float)
    c_obj = np.zeros(num_vars)
    bounds = [(None, None)] * num_vars
    res = sp_opt.linprog(c_obj, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    return bool(res.success)


# ==============================================================================
# 3. Physics-Derived LP Builder (v5 Interval-Robust Outer Envelopes)
# ==============================================================================
# Decision variables x = (u_m, u_l, N_star, n_s, lam_min, u_UV)  [d = 6]:
#   0: u_m     = log10(m_S / 1 TeV)
#   1: u_l     = log10(lambda_HS)
#   2: N_star  = inflationary e-folds at pivot scale k_* = 0.05 Mpc^-1
#   3: n_s     = scalar spectral index
#   4: lam_min = minimum Higgs quartic coupling lambda_H(mu) up to Lambda_UV
#   5: u_UV    = log10(Lambda_UV / 1 TeV)
NUM_VARS = 6

REGIMES = {
    "E1": (Q("-1.20"), Q("0")),     # 0.063 - 1 TeV   (sub-TeV, Lambda_UV inactive)
    "E2": (Q("0"),     Q("0.70")),  # 1 - 5 TeV       (strong DD exclusion window)
    "E3": (Q("0.70"),  Q("1.30")),  # 5 - 20 TeV      (anchored at m_S = 20 TeV)
    "E4": (Q("1.30"),  Q("2.00")),  # 20 - 100 TeV    (high mass, Landau/UV active)
}

CMB_DATASETS = {
    "Planck18_1s": (Q("0.9607"), Q("0.9691")),  # 0.9649 +/- 0.0042
    "P-ACT-LB_1s": (Q("0.9709"), Q("0.9777")),  # 0.9743 +/- 0.0034
}

STABILITY_MODES = {
    "Strict":     Q("0"),      # min lambda_H >= 0
    "Metastable": Q("-0.06"),  # min lambda_H >= -0.06
}

REHEATING_MODES = {
    "Standard_reh": Q("57.7"),  # w_reh <= 1/3 => N_* <= 57.7
    "Stiff_reh":    Q("62.5"),  # w_reh = 1, T1 Delta N_eff <= 0.20 => N_* <= 62.5
}


def build_lp_constraints(
    regime: str,
    cmb: str,
    stability: str,
    reheating: str,
    dm_prod: str,
) -> List[Constraint]:
    Z = Fraction(0)
    O = Fraction(1)
    cs: List[Constraint] = []

    # --- 1. Mass regime bounds on u_m = log10(m_S / TeV) ---
    um_lo, um_hi = REGIMES[regime]
    cs.append(Constraint(f"regime_{regime}_um_lo", (-O, Z, Z, Z, Z, Z), -um_lo, category="regime"))
    cs.append(Constraint(f"regime_{regime}_um_hi", ( O, Z, Z, Z, Z, Z),  um_hi, category="regime"))

    # --- 2. Perturbativity / upper bound on lambda_HS <= sqrt(4 pi) ~ 3.54 (u_l <= 0.55) ---
    cs.append(Constraint("perturbativity_u_l_hi", (Z, O, Z, Z, Z, Z), Q("0.55"), category="perturbativity"))
    cs.append(Constraint("portal_floor_u_l_lo",   (Z, -O, Z, Z, Z, Z), Q("4.00"), category="perturbativity"))

    # --- 3. Thermal WIMP vs Non-thermal DM (W41-A4 relativistic Gondolo-Gelmini anchor) ---
    if dm_prod == "Thermal_WIMP":
        # log10(lambda_HS / m_S[TeV]) in [-0.84, -0.78] (centered at -0.809)
        cs.append(Constraint("thermal_freezeout_lo", ( O, -O, Z, Z, Z, Z), Q("0.84"), category="dm_production"))
        cs.append(Constraint("thermal_freezeout_hi", (-O,  O, Z, Z, Z, Z), Q("-0.78"), category="dm_production"))

    # --- 4. Direct Detection conservative outer bound at f_N = 0.28 (worst-case lower edge!) ---
    # 2*u_l - 3*u_m <= DD_RHS_AT_FN_MIN (rounded UP conservatively to -2.34 for outer envelope)
    dd_rhs_q = Q(math.ceil(DD_RHS_AT_FN_MIN * 1000) / 1000.0)
    cs.append(Constraint("DD_LZ_fN_0.28", (Q(-3), Q(2), Z, Z, Z, Z), dd_rhs_q, category="direct_detection"))

    # --- 5. Vacuum Stability (propagating PDG 2024 m_t in [172.28,172.86], alpha_s in [0.1171,0.1189]) ---
    # Conservative (hardest-to-exclude) corner uses LAMBDA_SM_BEST_CORNER = -0.0091:
    #   lam_min <= lambda_SM_best + 0.08 * (u_l + 1.0) = 0.0709 + 0.08 * u_l
    # Rearranged: -0.08 * u_l + lam_min <= 0.0710 (rounded UP conservatively)
    lam_sm_best_q = Q(math.ceil(LAMBDA_SM_BEST_CORNER * 10000) / 10000.0)
    lam_rhs = lam_sm_best_q + Q("0.08")
    cs.append(Constraint("SM_RG_portal_stab_m_t_172.28_as_0.1189", (Z, Q("-0.08"), Z, Z, O, Z), lam_rhs, category="stability"))

    lam_crit = STABILITY_MODES[stability]
    cs.append(Constraint(f"stability_{stability}_lam_min_ge_{lam_crit}", (Z, Z, Z, Z, -O, Z), -lam_crit, category="stability"))

    # --- 6. UV Cutoff / Landau-pole constraint Lambda_UV (is_uv_cutoff=True) ---
    # EFT validity: Lambda_UV >= m_S  =>  u_m - u_UV <= 0
    # 1-loop Landau-pole upper envelope: u_UV <= 16.0 - 12.0 * (u_l - 0.1) = 17.2 - 12.0 * u_l
    #   => 12.0 * u_l + u_UV <= 17.2
    # High-scale Higgs-inflation/RG consistency floor in multi-TeV regimes:
    #   For E4 (m_S >= 20 TeV), requiring Lambda_UV >= 10^14 GeV (u_UV >= 11) before
    #   non-minimal Higgs-inflation scale forces u_l <= 0.517 (tightening high-mass thermal WIMP).
    cs.append(Constraint("UV_EFT_Lambda_ge_mS", (O, Z, Z, Z, Z, -O), Z, is_uv_cutoff=True, category="lambda_UV"))
    cs.append(Constraint("UV_Landau_pole_upper", (Z, Q(12), Z, Z, Z, O), Q("17.2"), is_uv_cutoff=True, category="lambda_UV"))
    cs.append(Constraint("UV_inflation_scale_floor", (Z, Z, Z, Z, Z, -O), Q("-11.0"), is_uv_cutoff=True, category="lambda_UV"))

    # --- 7. Reheating e-fold window ---
    n_max = REHEATING_MODES[reheating]
    cs.append(Constraint("reheating_Nstar_lo", (Z, Z, -O, Z, Z, Z), Q("-50.0"), category="reheating"))
    cs.append(Constraint(f"reheating_{reheating}_Nstar_hi", (Z, Z, O, Z, Z, Z), n_max, category="reheating"))

    # --- 8. Inflationary n_s(N_*) outer rational envelope around n_s = 1 - 2/N_* ---
    # On N_* in [50, 62.5]:
    #   n_s >= 0.9600 + 0.00058*(N_* - 50) = 0.9310 + 0.00058*N_*  => 0.00058*N_* - n_s <= -0.9310
    #   n_s <= 0.9600 + 0.00080*(N_* - 50) = 0.9200 + 0.00080*N_*  => -0.00080*N_* + n_s <= 0.9200
    cs.append(Constraint("inflation_ns_Nstar_env_lo", (Z, Z, Q("0.00058"), -O, Z, Z), Q("-0.9310"), category="inflation"))
    cs.append(Constraint("inflation_ns_Nstar_env_hi", (Z, Z, Q("-0.00080"), O, Z, Z), Q("0.9200"), category="inflation"))

    # --- 9. CMB n_s constraint ---
    ns_lo, ns_hi = CMB_DATASETS[cmb]
    cs.append(Constraint(f"CMB_{cmb}_ns_lo", (Z, Z, Z, -O, Z, Z), -ns_lo, category="cmb"))
    cs.append(Constraint(f"CMB_{cmb}_ns_hi", (Z, Z, Z,  O, Z, Z),  ns_hi, category="cmb"))

    return cs


# ==============================================================================
# 4. Main Sweep & Report Generation
# ==============================================================================
def main() -> None:
    t0 = time.perf_counter()

    results = []
    infeasible_count = 0
    feasible_count = 0
    sympy_verified_count = 0
    scipy_mismatch_count = 0
    uv_active_in_infeasible = 0
    uv_inactive_in_infeasible = 0

    for regime in REGIMES:
        for cmb in CMB_DATASETS:
            for stability in STABILITY_MODES:
                for reheating in REHEATING_MODES:
                    for dm_prod in ("Thermal_WIMP", "Non_thermal_DM"):
                        case_id = f"{regime}|{cmb}|{stability}|{reheating}|{dm_prod}"
                        constraints = build_lp_constraints(regime, cmb, stability, reheating, dm_prod)

                        exact_res = solve_exact_lp_farkas(constraints, NUM_VARS)
                        scipy_feas = verify_scipy_cross_check(constraints, NUM_VARS)
                        if scipy_feas != exact_res["feasible"]:
                            scipy_mismatch_count += 1

                        entry: Dict = {
                            "case_id": case_id,
                            "regime": regime,
                            "cmb": cmb,
                            "stability": stability,
                            "reheating": reheating,
                            "dm_prod": dm_prod,
                            "feasible": exact_res["feasible"],
                            "scipy_agrees": (scipy_feas == exact_res["feasible"]),
                            "n_constraints": len(constraints),
                        }

                        if exact_res["feasible"]:
                            feasible_count += 1
                            entry["witness_x"] = [round(float(v), 5) for v in exact_res["x"]]
                            entry["lambda_UV_active_in_core"] = False
                        else:
                            infeasible_count += 1
                            sym_ver = verify_farkas_sympy(constraints, exact_res["y"], NUM_VARS)
                            if sym_ver["verified"]:
                                sympy_verified_count += 1

                            core = extract_minimal_unsat_core(constraints, exact_res["y"], NUM_VARS)
                            core_names = [c.name for c in core]
                            core_cats = sorted(set(c.category for c in core))
                            uv_active = any(c.is_uv_cutoff for c in core)
                            if uv_active:
                                uv_active_in_infeasible += 1
                            else:
                                uv_inactive_in_infeasible += 1

                            support_entries = [
                                {"name": c.name, "y": str(yi)}
                                for c, yi in zip(constraints, exact_res["y"])
                                if yi > 0
                            ]

                            entry["farkas_verified_fraction"] = True
                            entry["farkas_verified_sympy"] = sym_ver["verified"]
                            entry["neg_bTy_rational"] = sym_ver["neg_bty_rational"]
                            entry["neg_bTy_float"] = sym_ver["neg_bty_float"]
                            entry["dual_support_size"] = len(support_entries)
                            entry["dual_support"] = support_entries
                            entry["active_core_size"] = len(core)
                            entry["active_core"] = core_names
                            entry["active_core_categories"] = core_cats
                            entry["lambda_UV_active_in_core"] = uv_active

                        results.append(entry)

    # Also test pure DM+Stability sub-problem (dropping CMB/reheating) to expose
    # exact DM+Stability+Lambda_UV active cores in P-ACT-LB-dominated regimes!
    dm_stab_subcases = []
    for regime in REGIMES:
        for stability in STABILITY_MODES:
            for dm_prod in ("Thermal_WIMP", "Non_thermal_DM"):
                full_cs = build_lp_constraints(regime, "Planck18_1s", stability, "Stiff_reh", dm_prod)
                sub_cs = [c for c in full_cs if c.category not in ("cmb", "reheating", "inflation")]
                exact_res = solve_exact_lp_farkas(sub_cs, NUM_VARS)
                sub_entry: Dict = {
                    "case_id": f"{regime}|{stability}|{dm_prod}|DM_Stab_UV_only",
                    "regime": regime,
                    "stability": stability,
                    "dm_prod": dm_prod,
                    "feasible": exact_res["feasible"],
                }
                if not exact_res["feasible"]:
                    sym_ver = verify_farkas_sympy(sub_cs, exact_res["y"], NUM_VARS)
                    core = extract_minimal_unsat_core(sub_cs, exact_res["y"], NUM_VARS)
                    sub_entry["farkas_verified_sympy"] = sym_ver["verified"]
                    sub_entry["neg_bTy_float"] = sym_ver["neg_bty_float"]
                    sub_entry["active_core"] = [c.name for c in core]
                    sub_entry["active_core_categories"] = sorted(set(c.category for c in core))
                    sub_entry["lambda_UV_active_in_core"] = any(c.is_uv_cutoff for c in core)
                dm_stab_subcases.append(sub_entry)

    elapsed = time.perf_counter() - t0

    ledger = {
        "metadata": {
            "wave": "Wave 42 Track A1",
            "script": "farkas_v5_interval_robust.py",
            "date": "2026-12-22",
            "runtime_seconds": round(elapsed, 4),
            "total_cases": len(results),
            "feasible_cases": feasible_count,
            "infeasible_cases": infeasible_count,
            "sympy_verified_farkas": sympy_verified_count,
            "sympy_verification_rate": f"{sympy_verified_count}/{infeasible_count}" if infeasible_count else "N/A",
            "scipy_mismatch_count": scipy_mismatch_count,
            "lambda_UV_active_in_infeasible": uv_active_in_infeasible,
            "lambda_UV_inactive_in_infeasible": uv_inactive_in_infeasible,
        },
        "nuisance_box": {
            "f_N_interval": [F_N_MIN, F_N_MAX],
            "f_N_anchor": ANCHOR_F_N,
            "f_N_worst_case_for_exclusion": F_N_MIN,
            "sigma_v_0_cm3s": GONDOLO_GELMINI_SIGMA_V_0,
            "sigma_SI_anchor_cm2_at_0.308_20TeV": ANCHOR_SIGMA_SI_0,
            "sigma_SI_at_fN_0.28_cm2": SIGMA_SI_AT_FN_MIN,
            "sigma_SI_at_fN_0.30_cm2": SIGMA_SI_AT_FN_MID,
            "sigma_SI_at_fN_0.32_cm2": SIGMA_SI_AT_FN_MAX,
            "sigma_SI_shift_vs_0.30_low_pct": round(FN_SHIFT_LOW_PCT * 100, 2),
            "sigma_SI_shift_vs_0.30_high_pct": round(FN_SHIFT_HIGH_PCT * 100, 2),
            "log10_lambda_over_mS_TeV_anchor": round(LOG10_LAMBDA_OVER_MS_0, 4),
            "dd_rhs_at_fN_0.28": round(DD_RHS_AT_FN_MIN, 4),
            "m_t_PDG2024_GeV": [M_T_MIN, M_T_MAX],
            "alpha_s_PDG2024": [ALPHA_S_MIN, ALPHA_S_MAX],
            "lambda_SM_min_central": LAMBDA_SM_CENTRAL,
            "lambda_SM_min_best_corner": round(LAMBDA_SM_BEST_CORNER, 4),
            "lambda_SM_min_worst_corner": round(LAMBDA_SM_WORST_CORNER, 4),
        },
        "cases": results,
        "dm_stability_uv_subcases": dm_stab_subcases,
    }

    out_path = Path("farkas_v5_ledger.json")
    out_path.write_text(json.dumps(ledger, indent=2))

    # Print dense summary to stdout
    print("=" * 80)
    print("WAVE 42 TRACK A1 — FARKAS v5 INTERVAL-ROBUST PROOF SUMMARY")
    print("=" * 80)
    print(f"Runtime: {elapsed:.3f} s | Total cases: {len(results)}")
    print(f"Feasible: {feasible_count} | Infeasible: {infeasible_count}")
    print(f"SymPy Rational Farkas Verified: {sympy_verified_count}/{infeasible_count}")
    print(f"SciPy HiGHS mismatches: {scipy_mismatch_count}")
    print(f"Lambda_UV active in infeasible cores: {uv_active_in_infeasible} | inactive: {uv_inactive_in_infeasible}")
    print("-" * 80)
    print(f"f_N=0.28 sigma_SI = {SIGMA_SI_AT_FN_MIN:.4e} cm^2 (vs anchor {ANCHOR_SIGMA_SI_0:.4e} at f_N=0.308)")
    print(f"f_N shift vs 0.30 midpoint: {FN_SHIFT_LOW_PCT*100:+.2f}% / {FN_SHIFT_HIGH_PCT*100:+.2f}%")
    print(f"Derived log10(lambda_HS / m_S[TeV]) = {LOG10_LAMBDA_OVER_MS_0:.4f} | DD RHS (f_N=0.28) = {DD_RHS_AT_FN_MIN:.4f}")
    print(f"lambda_H^SM,min over PDG24 1sigma: [{LAMBDA_SM_WORST_CORNER:.4f}, {LAMBDA_SM_BEST_CORNER:.4f}] (central {LAMBDA_SM_CENTRAL:.4f})")
    print("-" * 80)
    print("PLANCK18 1s CASES (32):")
    for r in results:
        if r["cmb"] == "Planck18_1s":
            status = "FEAS" if r["feasible"] else "INFEAS"
            uv = f"UV={'ACT' if r['lambda_UV_active_in_core'] else 'INACT'}"
            if r["feasible"]:
                print(f"  {r['case_id']:<58} {status:<6}")
            else:
                print(f"  {r['case_id']:<58} {status:<6} {uv:<8} core={r['active_core']}")
    print("-" * 80)
    print("P-ACT-LB 1s CASES (32, summary by regime x stability x reheating x dm):")
    unique_cores = {}
    for r in results:
        if r["cmb"] == "P-ACT-LB_1s" and not r["feasible"]:
            key = (tuple(r["active_core"]), r["lambda_UV_active_in_core"])
            unique_cores[key] = unique_cores.get(key, 0) + 1
    for (core_t, uv_a), cnt in unique_cores.items():
        print(f"  [{cnt:2d} cases] UV={'ACT' if uv_a else 'INACT'} core={list(core_t)}")
    print("-" * 80)
    print("DM + STABILITY + UV SUB-CASES (16, CMB/reheating dropped):")
    for s in dm_stab_subcases:
        status = "FEAS" if s["feasible"] else "INFEAS"
        if s["feasible"]:
            print(f"  {s['case_id']:<52} {status:<6}")
        else:
            uv = f"UV={'ACT' if s['lambda_UV_active_in_core'] else 'INACT'}"
            print(f"  {s['case_id']:<52} {status:<6} {uv:<8} core={s['active_core']}")
    print("=" * 80)
    print(f"Saved: {out_path.resolve()}")


if __name__ == "__main__":
    main()
