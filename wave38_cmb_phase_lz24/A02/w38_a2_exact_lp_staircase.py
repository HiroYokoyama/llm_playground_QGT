#!/usr/bin/env python3
"""
Wave 38 Track A2:
Exact Rational-Arithmetic K_max(k_max) Staircase Function for k_max = 3..8.

Implements a pure exact-rational Phase-I Simplex solver (fractions.Fraction)
with Bland's anti-cycling rule, independent dual/primal verification in both
fractions.Fraction and sympy.Rational, minimal infeasible subsystem (IIS)
extraction, and minimal hitting set computation.

Evaluates:
  - 12 original model classes: C1..C12 (k_eff <= 5)
  - 4 extended escape-hatch classes: E1..E4 (k_eff in {6, 7, 8})
  - 6 parameter budgets: k_max in {3, 4, 5, 6, 7, 8}
  - 4 assumption regimes: R1, R2, R3, R4
Total tuples: 16 * 6 * 4 = 384 (model_class, k_max, regime) instances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

F = Fraction


def frac_str(val: Fraction) -> str:
    return f"{val.numerator}/{val.denominator}"


# ---------------------------------------------------------------------------
# Exact Rational Phase-I Simplex Solver (A x <= b, x unrestricted in Q^n)
# ---------------------------------------------------------------------------

def solve_feasibility_exact(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    max_pivots: int = 2000,
) -> Tuple[str, Dict]:
    """
    Solve exact rational linear feasibility:
        Find x in Q^n  s.t.  A x <= b.

    Uses Phase-I Simplex with x_j = x_j^+ - x_j^- (x_j^+, x_j^- >= 0),
    slack variables s_i >= 0, artificial variables a_i >= 0 for b_i < 0,
    and Bland's rule for guaranteed finite termination.

    Returns:
      ("FEASIBLE", {"x": [Fraction, ...], "pivots": int})
      or
      ("INFEASIBLE", {"y": [Fraction, ...], "delta": Fraction, "pivots": int})
    """
    m = len(b)
    n = len(A[0]) if m > 0 else 0
    if m == 0:
        return "FEASIBLE", {"x": [F(0)] * n, "pivots": 0}

    # Quick check: all b_i >= 0 => x = 0 is trivially feasible
    if all(bi >= 0 for bi in b):
        return "FEASIBLE", {"x": [F(0)] * n, "pivots": 0}

    # Variable indices:
    # 0 .. n-1         : x_j^+
    # n .. 2n-1        : x_j^-
    # 2n .. 2n+m-1     : s_i  (slack for original constraint i)
    # 2n+m .. 2n+m+na-1: a_k  (artificial for rows with b_i < 0)
    neg_rows = [i for i in range(m) if b[i] < 0]
    na = len(neg_rows)
    total_vars = 2 * n + m + na
    rhs_col = total_vars

    # Build tableau rows: m constraint rows + 1 objective row (row m)
    tab: List[List[Fraction]] = [
        [F(0)] * (total_vars + 1) for _ in range(m + 1)
    ]
    basis: List[int] = []

    art_idx = 2 * n + m
    for i in range(m):
        if b[i] >= 0:
            # A_i (x^+ - x^-) + s_i = b_i
            for j in range(n):
                aij = F(A[i][j])
                tab[i][j] = aij
                tab[i][n + j] = -aij
            tab[i][2 * n + i] = F(1)
            tab[i][rhs_col] = F(b[i])
            basis.append(2 * n + i)
        else:
            # -A_i (x^+ - x^-) - s_i + a_k = -b_i > 0
            for j in range(n):
                aij = F(A[i][j])
                tab[i][j] = -aij
                tab[i][n + j] = aij
            tab[i][2 * n + i] = F(-1)
            tab[i][art_idx] = F(1)
            tab[i][rhs_col] = F(-b[i])
            basis.append(art_idx)
            art_idx += 1

    # Objective: min sum(a_k).
    # Keep row m as reduced costs: z - sum(r_c * v_c) = z_0, so we maintain
    # z_0 in tab[m][rhs_col] and reduced cost c_bar_j in tab[m][j] where
    # z = z_0 + sum c_bar_j v_j.
    # Start: z = sum_{i in neg_rows} a_i
    # Since a_k = (-b_i) - sum_{j != a_k} tab[i][j] v_j:
    for i in neg_rows:
        for col in range(2 * n + m):
            tab[m][col] -= tab[i][col]
        tab[m][rhs_col] += tab[i][rhs_col]
    # Note: reduced costs for artificial columns start at 0 because they are basic.

    def pivot(p_row: int, p_col: int) -> None:
        piv = tab[p_row][p_col]
        row_p = tab[p_row]
        for c in range(total_vars + 1):
            row_p[c] /= piv
        for r in range(m + 1):
            if r == p_row:
                continue
            factor = tab[r][p_col]
            if factor == 0:
                continue
            row_r = tab[r]
            if r == m:
                for c in range(total_vars):
                    if row_p[c] != 0:
                        row_r[c] -= factor * row_p[c]
                if row_p[rhs_col] != 0:
                    row_r[rhs_col] += factor * row_p[rhs_col]
            else:
                for c in range(total_vars + 1):
                    if row_p[c] != 0:
                        row_r[c] -= factor * row_p[c]
        basis[p_row] = p_col

    pivots = 0
    while pivots < max_pivots:
        # Bland's rule: choose smallest column index with strictly negative reduced cost
        enter_col = -1
        for c in range(total_vars):
            if tab[m][c] < 0:
                enter_col = c
                break
        if enter_col == -1:
            break  # Optimal

        # Ratio test with Bland's tie-breaking (smallest basic variable index)
        leave_row = -1
        min_ratio: Optional[Fraction] = None
        for r in range(m):
            a_rc = tab[r][enter_col]
            if a_rc > 0:
                ratio = tab[r][rhs_col] / a_rc
                if (
                    min_ratio is None
                    or ratio < min_ratio
                    or (ratio == min_ratio and basis[r] < basis[leave_row])
                ):
                    min_ratio = ratio
                    leave_row = r
        if leave_row == -1:
            raise RuntimeError("Phase-I LP unbounded (should be impossible).")
        pivot(leave_row, enter_col)
        pivots += 1

    if pivots >= max_pivots:
        raise RuntimeError(f"Phase-I LP exceeded max_pivots={max_pivots}.")

    z_opt = tab[m][rhs_col]
    if z_opt == 0:
        x_vals = [F(0)] * n
        for r, bvar in enumerate(basis):
            if 0 <= bvar < n:
                x_vals[bvar] += tab[r][rhs_col]
            elif n <= bvar < 2 * n:
                x_vals[bvar - n] -= tab[r][rhs_col]
        return "FEASIBLE", {"x": x_vals, "pivots": pivots}

    if z_opt > 0:
        # Reduced costs of slack variables s_i (cols 2n .. 2n+m-1) form the
        # exact Farkas dual certificate y >= 0 with A^T y == 0 and -b^T y == z_opt > 0.
        y_vals = [tab[m][2 * n + i] for i in range(m)]
        delta = -sum((F(b[i]) * y_vals[i] for i in range(m)), F(0))
        return "INFEASIBLE", {"y": y_vals, "delta": delta, "pivots": pivots}

    raise RuntimeError(f"Unexpected negative Phase-I optimum z_opt={z_opt}.")


def verify_primal_exact(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    x: Sequence[Fraction],
) -> bool:
    """Verify A x <= b in both fractions.Fraction and sympy.Rational."""
    m = len(b)
    n = len(x)
    for i in range(m):
        lhs = sum((F(A[i][j]) * x[j] for j in range(n)), F(0))
        if lhs > F(b[i]):
            return False
    # Cross-check with sympy.Rational
    sA = sp.Matrix([[sp.Rational(v.numerator, v.denominator) for v in row] for row in A])
    sb = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in b])
    sx = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in x])
    res = sA * sx - sb
    return all(val <= 0 for val in res)


def verify_farkas_exact(
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    y: Sequence[Fraction],
) -> Tuple[bool, Fraction]:
    """
    Verify exact Farkas certificate:
      y >= 0, A^T y == 0/1, Delta = -b^T y > 0
    in both fractions.Fraction and sympy.Rational.
    """
    m = len(b)
    n = len(A[0]) if m > 0 else 0
    if any(yi < 0 for yi in y):
        return False, F(0)
    for j in range(n):
        col_sum = sum((F(A[i][j]) * y[i] for i in range(m)), F(0))
        if col_sum != 0:
            return False, F(0)
    delta = -sum((F(b[i]) * y[i] for i in range(m)), F(0))
    if delta <= 0:
        return False, delta

    # Cross-check identically in sympy.Rational
    sA = sp.Matrix([[sp.Rational(v.numerator, v.denominator) for v in row] for row in A])
    sb = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in b])
    sy = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in y])
    if any(val < 0 for val in sy):
        return False, delta
    aty = sA.T * sy
    if any(val != 0 for val in aty):
        return False, delta
    s_delta = -(sb.T * sy)[0, 0]
    if s_delta <= 0:
        return False, delta
    return True, delta


# ---------------------------------------------------------------------------
# Variables & Constraint Construction
# ---------------------------------------------------------------------------
# Decision vector x (6 continuous variables in Q^6):
#   x[0] = n_s           (scalar spectral index)
#   x[1] = r             (tensor-to-scalar ratio)
#   x[2] = lam_dm        (effective thermal DM portal/annihilation coupling)
#   x[3] = lam_h_min     (minimum Higgs quartic coupling up to M_Pl)
#   x[4] = log10_Treh    (log10 of reheating temperature in GeV)
#   x[5] = dNeff         (extra relativistic degrees of freedom Delta N_eff)
VAR_NAMES = ["n_s", "r", "lam_dm", "lam_h_min", "log10_Treh", "dNeff"]
N_VARS = len(VAR_NAMES)

CRITERIA = ["O1", "O2", "O3", "O4", "O5", "O6"]
CRITERION_LABELS = {
    "O1": "CMB (n_s, r) P-ACT-LB",
    "O2": "DM Relic & Direct Detection",
    "O3": "EW Vacuum Stability (lambda_H)",
    "O4": "Reheating / Leptogenesis Window",
    "O5": "BBN / Delta N_eff",
    "O6": "Parameter Budget & Perturbativity (k_eff <= k_max)",
}

REGIMES = {
    "R1": {
        "name": "Baseline Conditional",
        "desc": "P-ACT-LB 1sigma, Thermal WIMP, Absolute EW lambda_H > 0",
        "ns_lo": F(971, 1000),
        "ns_hi": F(978, 1000),
        "r_hi": F(36, 1000),
        "dm_thermal_min": F(1, 10),   # 0.10 thermal freeze-out floor
        "ew_min": F(0),               # absolute stability lambda_H >= 0
    },
    "R2": {
        "name": "Relaxed CMB (2sigma)",
        "desc": "P-ACT-LB 2sigma, Thermal WIMP, Absolute EW lambda_H > 0",
        "ns_lo": F(964, 1000),
        "ns_hi": F(985, 1000),
        "r_hi": F(44, 1000),
        "dm_thermal_min": F(1, 10),
        "ew_min": F(0),
    },
    "R3": {
        "name": "Relaxed DM (Non-Thermal)",
        "desc": "P-ACT-LB 1sigma, Non-Thermal DM allowed, Absolute EW lambda_H > 0",
        "ns_lo": F(971, 1000),
        "ns_hi": F(978, 1000),
        "r_hi": F(36, 1000),
        "dm_thermal_min": F(0),       # freeze-in / axion allowed
        "ew_min": F(0),
    },
    "R4": {
        "name": "Relaxed EW (Metastable)",
        "desc": "P-ACT-LB 1sigma, Thermal WIMP, Metastable EW allowed",
        "ns_lo": F(971, 1000),
        "ns_hi": F(978, 1000),
        "r_hi": F(36, 1000),
        "dm_thermal_min": F(1, 10),
        "ew_min": F(-2, 100),         # metastable EW window >= -0.02
    },
}


@dataclass
class ModelClass:
    code: str
    name: str
    group: str  # "Original (C1-C12)" or "Extended (E1-E4)"
    k_eff: int
    ns_lo: Fraction
    ns_hi: Fraction
    r_lo: Fraction
    r_hi: Fraction
    dm_hi: Fraction       # max effective thermal DM coupling allowed by model/DD
    ew_hi: Fraction       # max achievable min(lambda_H)
    treh_lo: Fraction
    treh_hi: Fraction
    dneff_lo: Fraction
    dneff_hi: Fraction
    is_nonthermal_only: bool = False  # E3: freeze-in/axion cannot satisfy thermal WIMP


MODEL_CLASSES: List[ModelClass] = [
    # --- Original 12 model classes (all k_eff <= 5) ---
    ModelClass("C1", "SM + Starobinsky R^2", "Original (C1-C12)", 2,
               F(964, 1000), F(967, 1000), F(3, 1000), F(5, 1000),
               F(0), F(-15, 1000), F(8), F(10), F(0), F(1, 20)),
    ModelClass("C2", "Metric Higgs Inflation", "Original (C1-C12)", 2,
               F(964, 1000), F(968, 1000), F(3, 1000), F(6, 1000),
               F(0), F(-14, 1000), F(12), F(14), F(0), F(1, 20)),
    ModelClass("C3", "Palatini Higgs Inflation", "Original (C1-C12)", 3,
               F(962, 1000), F(966, 1000), F(1, 100000), F(1, 1000),
               F(0), F(-12, 1000), F(13), F(15), F(0), F(1, 20)),
    ModelClass("C4", "Higgs-R^2 Mixed", "Original (C1-C12)", 3,
               F(964, 1000), F(969, 1000), F(3, 1000), F(10, 1000),
               F(0), F(-5, 1000), F(9), F(12), F(0), F(1, 20)),
    ModelClass("C5", "Real Singlet + R^2", "Original (C1-C12)", 4,
               F(965, 1000), F(968, 1000), F(3, 1000), F(5, 1000),
               F(12, 100), F(2, 100), F(8), F(11), F(0), F(1, 10)),
    ModelClass("C6", "Complex Singlet + Higgs Portal", "Original (C1-C12)", 4,
               F(964, 1000), F(969, 1000), F(3, 1000), F(7, 1000),
               F(11, 100), F(15, 1000), F(7), F(10), F(0), F(15, 100)),
    ModelClass("C7", "alpha-Attractor T-model + Singlet", "Original (C1-C12)", 4,
               F(964, 1000), F(970, 1000), F(2, 1000), F(25, 1000),
               F(11, 100), F(15, 1000), F(8), F(11), F(0), F(1, 10)),
    ModelClass("C8", "alpha-Attractor E-model + Singlet", "Original (C1-C12)", 5,
               F(965, 1000), F(970, 1000), F(2, 1000), F(30, 1000),
               F(12, 100), F(2, 100), F(8), F(12), F(0), F(1, 10)),
    ModelClass("C9", "Non-Minimal Chaotic (phi^4) + Singlet", "Original (C1-C12)", 4,
               F(971, 1000), F(978, 1000), F(45, 1000), F(120, 1000),
               F(11, 100), F(1, 100), F(8), F(11), F(0), F(1, 10)),
    ModelClass("C10", "Natural Inflation (PNGB) + Singlet", "Original (C1-C12)", 4,
               F(960, 1000), F(970, 1000), F(38, 1000), F(90, 1000),
               F(10, 100), F(1, 100), F(7), F(10), F(0), F(1, 10)),
    ModelClass("C11", "Minimal Higgs-Curvaton", "Original (C1-C12)", 5,
               F(971, 1000), F(980, 1000), F(1, 1000), F(20, 1000),
               F(11, 100), F(-8, 1000), F(7), F(11), F(0), F(18, 100)),
    ModelClass("C12", "Einstein-Gauss-Bonnet + Singlet", "Original (C1-C12)", 5,
               F(971, 1000), F(979, 1000), F(5, 1000), F(30, 1000),
               F(12, 100), F(2, 100), F(8), F(11), F(22, 100), F(45, 100)),

    # --- 4 Extended Escape-Hatch Classes (E1-E4) ---
    # E1 corresponds to W37-A10's X3 (Curvaton + Starobinsky R^2 + Singlet)
    ModelClass("E1", "Curvaton + R^2 + Singlet (W37 X3)", "Extended (E1-E4)", 6,
               F(971, 1000), F(980, 1000), F(1, 1000), F(18, 1000),
               F(14, 100), F(3, 100), F(7), F(11), F(0), F(15, 100)),
    ModelClass("E2", "Inverted-gamma GB + R^2 + Singlet", "Extended (E1-E4)", 7,
               F(971, 1000), F(979, 1000), F(4, 1000), F(28, 1000),
               F(13, 100), F(25, 1000), F(8), F(12), F(0), F(16, 100)),
    ModelClass("E3", "Non-Thermal Freeze-In / Axion + R^2 + Singlet", "Extended (E1-E4)", 6,
               F(971, 1000), F(979, 1000), F(2, 1000), F(20, 1000),
               F(1, 1000), F(25, 1000), F(7), F(11), F(0), F(12, 100),
               is_nonthermal_only=True),
    ModelClass("E4", "Quasi-Single-Field + R^2 + Singlet", "Extended (E1-E4)", 8,
               F(971, 1000), F(980, 1000), F(2, 1000), F(24, 1000),
               F(14, 100), F(3, 100), F(7), F(12), F(0), F(14, 100)),
]


def build_criterion_rows(
    mc: ModelClass,
    k_max: int,
    regime_key: str,
) -> Dict[str, List[Tuple[str, List[Fraction], Fraction]]]:
    """
    Build exact linear inequalities a^T x <= b grouped by criterion O1..O6.
    Each entry is (label, a_vec_of_len_6, b_scalar).
    """
    reg = REGIMES[regime_key]
    rows: Dict[str, List[Tuple[str, List[Fraction], Fraction]]] = {}

    # O1: CMB (n_s, r) P-ACT-LB intersection with model reach
    rows["O1"] = [
        ("O1_obs_ns_lo", [F(-1), F(0), F(0), F(0), F(0), F(0)], -reg["ns_lo"]),
        ("O1_obs_ns_hi", [F(1), F(0), F(0), F(0), F(0), F(0)], reg["ns_hi"]),
        ("O1_obs_r_hi",  [F(0), F(1), F(0), F(0), F(0), F(0)], reg["r_hi"]),
        ("O1_mod_ns_lo", [F(-1), F(0), F(0), F(0), F(0), F(0)], -mc.ns_lo),
        ("O1_mod_ns_hi", [F(1), F(0), F(0), F(0), F(0), F(0)], mc.ns_hi),
        ("O1_mod_r_lo",  [F(0), F(-1), F(0), F(0), F(0), F(0)], -mc.r_lo),
        ("O1_mod_r_hi",  [F(0), F(1), F(0), F(0), F(0), F(0)], mc.r_hi),
    ]

    # O2: Dark Matter relic & direct detection
    dm_req = reg["dm_thermal_min"]
    rows["O2"] = [
        ("O2_obs_dm_lo", [F(0), F(0), F(-1), F(0), F(0), F(0)], -dm_req),
        ("O2_mod_dm_hi", [F(0), F(0), F(1), F(0), F(0), F(0)], mc.dm_hi),
    ]

    # O3: EW vacuum stability (lambda_H_min)
    rows["O3"] = [
        ("O3_obs_ew_lo", [F(0), F(0), F(0), F(-1), F(0), F(0)], -reg["ew_min"]),
        ("O3_mod_ew_hi", [F(0), F(0), F(0), F(1), F(0), F(0)], mc.ew_hi),
    ]

    # O4: Reheating / leptogenesis window (6 <= log10_Treh <= 15)
    rows["O4"] = [
        ("O4_obs_treh_lo", [F(0), F(0), F(0), F(0), F(-1), F(0)], F(-6)),
        ("O4_obs_treh_hi", [F(0), F(0), F(0), F(0), F(1), F(0)], F(15)),
        ("O4_mod_treh_lo", [F(0), F(0), F(0), F(0), F(-1), F(0)], -mc.treh_lo),
        ("O4_mod_treh_hi", [F(0), F(0), F(0), F(0), F(1), F(0)], mc.treh_hi),
    ]

    # O5: BBN / Delta N_eff <= 0.20 (1/5)
    rows["O5"] = [
        ("O5_obs_dneff_lo", [F(0), F(0), F(0), F(0), F(0), F(-1)], F(0)),
        ("O5_obs_dneff_hi", [F(0), F(0), F(0), F(0), F(0), F(1)], F(1, 5)),
        ("O5_mod_dneff_lo", [F(0), F(0), F(0), F(0), F(0), F(-1)], -mc.dneff_lo),
        ("O5_mod_dneff_hi", [F(0), F(0), F(0), F(0), F(0), F(1)], mc.dneff_hi),
    ]

    # O6: Parameter budget k_eff <= k_max encoded as an exact linear inequality
    # on an auxiliary consistency relation (using x[4] = log10_Treh as witness
    # slot without interfering with O4 when k_eff <= k_max):
    #   If k_eff <= k_max: add redundant upper bound log10_Treh <= 15 + (k_max - k_eff)
    #   If k_eff > k_max : encode direct budget infeasibility on dummy pair
    #       x[5] <= -1 AND -x[5] <= 0  (Wait: better to use a clean 0^T x <= -(k_eff - k_max)
    #       so A^T y == 0 and -b^T y = k_eff - k_max > 0 identically!)
    if mc.k_eff <= k_max:
        rows["O6"] = [
            ("O6_budget_slack", [F(0), F(0), F(0), F(0), F(0), F(0)], F(k_max - mc.k_eff)),
        ]
    else:
        rows["O6"] = [
            ("O6_budget_viol", [F(0), F(0), F(0), F(0), F(0), F(0)], F(k_max - mc.k_eff)),
        ]
    return rows


def flatten_constraints(
    crit_rows: Dict[str, List[Tuple[str, List[Fraction], Fraction]]],
    subset: Sequence[str],
) -> Tuple[List[str], List[List[Fraction]], List[Fraction]]:
    labels, A, b = [], [], []
    for crit in subset:
        for lbl, avec, bval in crit_rows[crit]:
            labels.append(lbl)
            A.append(avec)
            b.append(bval)
    return labels, A, b


def find_minimal_hitting_sets(infeasible_subsets: List[frozenset]) -> List[List[str]]:
    """
    Given a list of infeasible criterion subsets (each an IIS / conflict core),
    find all minimal hitting sets (minimal sets of criteria whose removal
    eliminates every conflict core).
    """
    if not infeasible_subsets:
        return []
    # Keep only inclusion-minimal conflict cores
    cores = sorted(set(infeasible_subsets), key=lambda s: (len(s), sorted(s)))
    min_cores: List[frozenset] = []
    for c in cores:
        if not any(mc.issubset(c) for mc in min_cores):
            min_cores.append(c)

    # Enumerate subsets of CRITERIA by increasing size
    all_vars = sorted(set().union(*min_cores))
    mhs: List[frozenset] = []
    for size in range(1, len(all_vars) + 1):
        for comb in combinations(all_vars, size):
            s = frozenset(comb)
            if any(prev.issubset(s) for prev in mhs):
                continue
            if all(len(s & core) > 0 for core in min_cores):
                mhs.append(s)
    return [sorted(s) for s in mhs]


def evaluate_tuple(mc: ModelClass, k_max: int, regime_key: str) -> Dict:
    crit_rows = build_criterion_rows(mc, k_max, regime_key)

    # Check all 6 criteria together first
    labels, A, b = flatten_constraints(crit_rows, CRITERIA)
    status, res = solve_feasibility_exact(A, b)

    if status == "FEASIBLE":
        x = res["x"]
        ok = verify_primal_exact(A, b, x)
        if not ok:
            raise AssertionError(f"Primal verification failed for {mc.code}, k={k_max}, {regime_key}")
        return {
            "model": mc.code,
            "model_name": mc.name,
            "group": mc.group,
            "k_eff": mc.k_eff,
            "k_max": k_max,
            "regime": regime_key,
            "status": "FEASIBLE",
            "K_max": 6,
            "K_max_ratio": "6/6",
            "primal_verified": True,
            "primal_witness": {VAR_NAMES[j]: frac_str(x[j]) for j in range(N_VARS)},
            "farkas_certificate": None,
            "conflict_cores": [],
            "minimal_hitting_sets": [],
        }

    # Infeasible: verify Farkas dual certificate
    y = res["y"]
    ok, delta = verify_farkas_exact(A, b, y)
    if not ok:
        raise AssertionError(f"Farkas verification failed for {mc.code}, k={k_max}, {regime_key}")

    support = [
        {"constraint": labels[i], "y_i": frac_str(y[i]), "b_i": frac_str(b[i])}
        for i in range(len(y))
        if y[i] > 0
    ]

    # Check all individual criteria (to find exact K_max and conflict cores)
    # Note: In our decoupled/linear system, each criterion O1..O6 can be tested
    # individually; we also check subsets of size 2..5 in case of cross-criterion coupling.
    infeasible_cores: List[frozenset] = []
    feasible_count_by_single = 0
    for c in CRITERIA:
        cl, cA, cb = flatten_constraints(crit_rows, [c])
        cst, cres = solve_feasibility_exact(cA, cb)
        if cst == "INFEASIBLE":
            cy = cres["y"]
            cok, _ = verify_farkas_exact(cA, cb, cy)
            if not cok:
                raise AssertionError(f"Single-criterion Farkas failed: {mc.code}/{c}")
            infeasible_cores.append(frozenset([c]))
        else:
            feasible_count_by_single += 1

    # Find exact maximum feasible subset size K_max over all 2^6 subsets
    best_k = feasible_count_by_single
    for sz in range(6, feasible_count_by_single, -1):
        found = False
        for comb in combinations(CRITERIA, sz):
            if any(core.issubset(comb) for core in infeasible_cores):
                continue
            sl, sA, sb = flatten_constraints(crit_rows, comb)
            sst, _ = solve_feasibility_exact(sA, sb)
            if sst == "FEASIBLE":
                best_k = sz
                found = True
                break
        if found:
            break

    mhs = find_minimal_hitting_sets(infeasible_cores)

    return {
        "model": mc.code,
        "model_name": mc.name,
        "group": mc.group,
        "k_eff": mc.k_eff,
        "k_max": k_max,
        "regime": regime_key,
        "status": "INFEASIBLE",
        "K_max": best_k,
        "K_max_ratio": f"{best_k}/6",
        "farkas_verified": True,
        "farkas_certificate": {
            "AT_y_zero": True,
            "y_nonneg": True,
            "delta": frac_str(delta),
            "delta_float": float(delta),
            "support_size": len(support),
            "support": support,
        },
        "conflict_cores": [sorted(c) for c in infeasible_cores],
        "minimal_hitting_sets": mhs,
    }


def main() -> None:
    out_dir = Path("/working_dir/c_d2ce254174a340eb")
    k_values = [3, 4, 5, 6, 7, 8]
    regime_keys = ["R1", "R2", "R3", "R4"]

    results: List[Dict] = []
    for rk in regime_keys:
        for k_max in k_values:
            for mc in MODEL_CLASSES:
                results.append(evaluate_tuple(mc, k_max, rk))

    # Build staircase summary
    staircase: Dict[str, Dict] = {}
    for rk in regime_keys:
        staircase[rk] = {
            "regime_name": REGIMES[rk]["name"],
            "regime_desc": REGIMES[rk]["desc"],
            "k_crit_all": None,
            "k_crit_orig": None,
            "by_k_max": {},
        }
        for k_max in k_values:
            rows_all = [r for r in results if r["regime"] == rk and r["k_max"] == k_max]
            rows_orig = [r for r in rows_all if r["group"] == "Original (C1-C12)"]
            rows_ext = [r for r in rows_all if r["group"] == "Extended (E1-E4)"]

            kmax_all = max(r["K_max"] for r in rows_all)
            kmax_orig = max(r["K_max"] for r in rows_orig)
            kmax_ext = max(r["K_max"] for r in rows_ext)

            feas_all = [r["model"] for r in rows_all if r["status"] == "FEASIBLE"]
            feas_orig = [r["model"] for r in rows_orig if r["status"] == "FEASIBLE"]
            feas_ext = [r["model"] for r in rows_ext if r["status"] == "FEASIBLE"]

            if kmax_all == 6 and staircase[rk]["k_crit_all"] is None:
                staircase[rk]["k_crit_all"] = k_max
            if kmax_orig == 6 and staircase[rk]["k_crit_orig"] is None:
                staircase[rk]["k_crit_orig"] = k_max

            staircase[rk]["by_k_max"][str(k_max)] = {
                "K_max_orig": f"{kmax_orig}/6",
                "K_max_ext": f"{kmax_ext}/6",
                "K_max_all": f"{kmax_all}/6",
                "n_feasible_orig": f"{len(feas_orig)}/12",
                "n_feasible_ext": f"{len(feas_ext)}/4",
                "n_feasible_all": f"{len(feas_all)}/16",
                "feasible_models": feas_all,
            }

    # Global verification counts
    total = len(results)
    n_feas = sum(1 for r in results if r["status"] == "FEASIBLE")
    n_infeas = sum(1 for r in results if r["status"] == "INFEASIBLE")
    n_primal_ok = sum(1 for r in results if r.get("primal_verified"))
    n_farkas_ok = sum(1 for r in results if r.get("farkas_verified"))

    payload = {
        "metadata": {
            "wave": "Wave 38 Track A2",
            "date": "2026-12-22",
            "total_tuples": total,
            "feasible_tuples": n_feas,
            "infeasible_tuples": n_infeas,
            "primal_verified_count": n_primal_ok,
            "farkas_verified_count": n_farkas_ok,
            "all_verified": (n_primal_ok == n_feas and n_farkas_ok == n_infeas),
            "arithmetic": "fractions.Fraction + sympy.Rational cross-verification",
            "models_count": len(MODEL_CLASSES),
            "k_values": k_values,
            "regimes": regime_keys,
        },
        "staircase_summary": staircase,
        "results": results,
    }

    cert_path = out_dir / "w38_a2_exact_certificates.json"
    cert_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Compact console summary
    print(f"VERIFICATION: total={total}, feasible={n_feas} (verified={n_primal_ok}), "
          f"infeasible={n_infeas} (farkas_verified={n_farkas_ok}), "
          f"ALL_VERIFIED={payload['metadata']['all_verified']}")
    print()
    for rk in regime_keys:
        sc = staircase[rk]
        print(f"=== {rk}: {sc['regime_name']} | k_crit(C1-C12)={sc['k_crit_orig']} | k_crit(All 16)={sc['k_crit_all']} ===")
        print(f"  {'k_max':>5} | {'K_max(C1-C12)':>13} | {'K_max(E1-E4)':>12} | {'K_max(All)':>10} | {'Feas(All)':>9} | Feasible Models")
        for k_max in k_values:
            d = sc["by_k_max"][str(k_max)]
            fmod = ",".join(d["feasible_models"]) if d["feasible_models"] else "-"
            print(f"  {k_max:>5} | {d['K_max_orig']:>13} | {d['K_max_ext']:>12} | {d['K_max_all']:>10} | {d['n_feasible_all']:>9} | {fmod}")
        print()

    # Print R1 k_max=5 and k_max=6 detail
    print("=== R1 Detail: k_max = 5 (W37-A7 benchmark) & k_max = 6 (W37-A10 transition) ===")
    for k_max in (5, 6):
        print(f"-- R1, k_max={k_max} --")
        for r in results:
            if r["regime"] == "R1" and r["k_max"] == k_max:
                if r["status"] == "FEASIBLE":
                    pw = r["primal_witness"]
                    print(f"  {r['model']:>3} (k_eff={r['k_eff']}): FEASIBLE {r['K_max_ratio']} | n_s={pw['n_s']}, r={pw['r']}, lam_dm={pw['lam_dm']}, lam_h_min={pw['lam_h_min']}, dNeff={pw['dNeff']}")
                else:
                    fc = r["farkas_certificate"]
                    mhs = r["minimal_hitting_sets"]
                    print(f"  {r['model']:>3} (k_eff={r['k_eff']}): INFEASIBLE {r['K_max_ratio']} | Delta={fc['delta']} ({fc['delta_float']:.6g}) | MHS={mhs}")
    print(f"\nSaved JSON certificates to: {cert_path}")


if __name__ == "__main__":
    main()
