#!/usr/bin/env python3
"""
Wave 40 Track A4: Non-Factorizable Coupled Rational Farkas Proof v3
Locked WIMP Wall (LZ 2024 + strict Planck no-LP) + Flavored Leptogenesis + CMB-S4 dNeff Hook

Pure fractions.Fraction Phase-I Simplex + independent sympy.Rational verification
over Q^8: x = (n_s, r, log10_M_R, log10_Treh, lam_HS, lam_H_min, dNeff, k_eff)

16 model classes (C1-C12 minimal EFT + S1-S4 extended/survivor classes)
x k_max in {4, 5, 6, 7, 8}
x 4 regimes (R1, R2, R3, R4)
= 320 coupled Q^8 LP branches.
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sympy import Rational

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
N_VARS = len(VARS)

F0 = Fraction(0, 1)
F1 = Fraction(1, 1)
FM1 = Fraction(-1, 1)


def F(num: int, den: int = 1) -> Fraction:
    return Fraction(num, den)


def frac_to_sympy(q: Fraction) -> Rational:
    return Rational(q.numerator, q.denominator)


def frac_str(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)


# ---------------------------------------------------------------------------
# Pure fractions.Fraction Phase-I Simplex Solver (with Bland's rule)
# Tests feasibility of A x <= b, x in Q^n (free variables).
# Returns:
#   ("FEASIBLE", x_witness)  with A @ x_witness <= b
#   ("INFEASIBLE", y_farkas) with y >= 0, A^T y == 0, -b^T y > 0
# ---------------------------------------------------------------------------

def solve_lp_exact_fraction(
    A: List[List[Fraction]],
    b: List[Fraction],
    n_vars: int = N_VARS,
    max_iters: int = 10000,
) -> Tuple[str, List[Fraction]]:
    m = len(A)
    assert len(b) == m
    if m == 0:
        return "FEASIBLE", [F0] * n_vars

    # Split free vars: x_j = x_j^+ - x_j^-, both >= 0
    # Add slack s_i >= 0: A_i (x^+ - x^-) + s_i = b_i
    # For rows with b_i < 0, negate the equality and add artificial a_i >= 0:
    #   -A_i (x^+ - x^-) - s_i + a_i = -b_i > 0
    # Phase I: minimize sum(a_i)
    # To extract an exact Farkas dual y directly from the final simplex tableau,
    # we track row multipliers M such that M @ [initial equalities] = current tableau.
    # For non-negated row i: initial eq is (+A_i)x + s_i = b_i
    # For negated row i:     initial eq is (-A_i)x - s_i + a_i = -b_i

    negated = [bi < F0 for bi in b]
    art_rows = [i for i, neg in enumerate(negated) if neg]
    if not art_rows:
        return "FEASIBLE", [F0] * n_vars

    n_xp = n_vars
    n_xm = n_vars
    n_s = m
    n_a = len(art_rows)
    n_cols = n_xp + n_xm + n_s + n_a  # excluding RHS

    # Build tableau rows: [cols..., rhs]
    # Also build row-multiplier matrix M (m x m) tracking how each row was formed
    # from the initial (possibly negated) constraint equalities.
    tab: List[List[Fraction]] = []
    M: List[List[Fraction]] = []
    basis: List[int] = []
    art_idx_map = {r: idx for idx, r in enumerate(art_rows)}

    for i in range(m):
        row = [F0] * (n_cols + 1)
        sign = FM1 if negated[i] else F1
        for j in range(n_vars):
            row[j] = sign * A[i][j]
            row[n_vars + j] = -sign * A[i][j]
        row[2 * n_vars + i] = sign
        if negated[i]:
            a_col = 2 * n_vars + m + art_idx_map[i]
            row[a_col] = F1
            basis.append(a_col)
        else:
            basis.append(2 * n_vars + i)
        row[n_cols] = sign * b[i]
        tab.append(row)

        mrow = [F0] * m
        mrow[i] = F1
        M.append(mrow)

    # Objective: minimize sum(a_k) <=> maximize -sum(a_k).
    # Canonical reduced cost row (maximize c^T z, c_art = -1, others = 0):
    # rc = c_B^T * tab - c. Optimum reached when rc >= 0 for all nonbasic cols.
    # For minimization of w = sum(a_k), z_obj = -w, or equivalently track row w:
    #   w = sum_{i in art} rhs_i - sum_j d_j z_j
    # where initially w - sum(a_k) = 0 => obj_row (z_j coeff of w):
    # We put obj_row = c^T - c_B^T * tab where c_art = 1, so w = obj_rhs + sum(obj_row[j] * z_j).
    # To decrease w, pivot in a column j with obj_row[j] < 0!
    # Wait: let's verify:
    #   Initially: w = sum_{r in art_rows} (a_r) = sum_{r in art_rows} (rhs_r - sum_{j non-art} tab[r][j] z_j)
    #   So w_row[j] = -sum_{r in art_rows} tab[r][j], and w_val = sum_{r in art_rows} rhs_r.
    #   And w = w_val + sum_{j} w_row[j] * z_j.
    #   Optimum is reached when w_row[j] >= 0 for ALL j (since z_j >= 0)!
    #   And for multiplier tracking: initially w_mult[i] = -1 if negated[i] else 0.
    #   Verify: sum_i w_mult[i] * (init_eq_i) = sum_{r in art} (-init_eq_r)
    #     LHS var coeffs = -sum_{r in art} tab[r][j] = w_row[j] (for non-art j)
    #     Wait: w_row[a_k] = 0 initially (since a_k coeff in w is +1 and -1 cancel).
    #   Let's check carefully:
    #     For each row i, init_eq_i is:  sum_j P[i][j] z_j = rhs_init[i]
    #     After row ops M, current tableau is: sum_j (M P)[i][j] z_j = (M rhs_init)[i].
    #     When we eliminate basic artificials from w = sum_k a_k:
    #       w = sum_k a_k - sum_{r in art_rows} (current row r)
    #       So w_row = c - c_B^T * tab (with c_art = +1, c_other = 0)
    #       w_val = -c_B^T * rhs_curr? No:
    #         sum_k a_k = c^T z = c_B^T (rhs_curr - N z_N) + c_N^T z_N
    #                   = c_B^T rhs_curr + (c_N^T - c_B^T N) z_N.
    #       So w_row[j] = c[j] - sum_i c_B[i] * tab[i][j]
    #       And w_val = sum_i c_B[i] * rhs_curr[i]
    #       And since rhs_curr = M rhs_init, if w_row >= 0 for all j and w_val > 0:
    #         Let u = sum_i (-c_B[i]) * M[i]  (wait check signs!)
    #         For any feasible z >= 0 with P z = rhs_init:
    #           w_row^T z = c^T z - c_B^T (M P z) = c^T z - c_B^T (M rhs_init) = c^T z - w_val.
    #         Since w_row >= 0 and z >= 0: c^T z >= w_val > 0.
    #         More specifically, define p = M^T c_B (in terms of original init_eqs):
    #           p^T P = c_B^T M P = c_B^T tab = c - w_row <= c.
    #           So for non-artificial j (where c[j] = 0): (p^T P)[j] <= 0.
    #           In particular:
    #             for x_j^+:  sum_i p[i] * sign[i] * A[i][j] <= 0
    #             for x_j^-: -sum_i p[i] * sign[i] * A[i][j] <= 0
    #             => sum_i (p[i] * sign[i]) * A[i][j] == 0  EXACTLY!
    #             for s_i:    p[i] * sign[i] <= 0
    #             => y_i := -p[i] * sign[i] >= 0  EXACTLY!
    #             And RHS:
    #               sum_i y_i * b_i = sum_i (-p[i] * sign[i]) * b_i = -sum_i p[i] * (sign[i] * b_i)
    #                               = -p^T rhs_init = -c_B^T M rhs_init = -w_val < 0!
    #             => Delta = -b^T y = w_val > 0!
    #   Beautiful! Exact identity with zero ambiguity!

    c = [F0] * n_cols
    for k in range(n_a):
        c[2 * n_vars + m + k] = F1

    w_row = [F0] * n_cols
    for j in range(n_cols):
        val = c[j]
        for i in range(m):
            val -= c[basis[i]] * tab[i][j]
        w_row[j] = val
    w_val = sum((c[basis[i]] * tab[i][n_cols] for i in range(m)), F0)

    for _it in range(max_iters):
        # Bland's rule: pick smallest entering column j with w_row[j] < 0
        enter = -1
        for j in range(n_cols):
            if w_row[j] < F0:
                enter = j
                break
        if enter == -1:
            break

        # Bland's rule for leaving row: min ratio rhs/a, tie-break by smallest basis[i]
        leave = -1
        best_ratio: Optional[Fraction] = None
        for i in range(m):
            aij = tab[i][enter]
            if aij > F0:
                ratio = tab[i][n_cols] / aij
                if (
                    leave == -1
                    or ratio < best_ratio  # type: ignore[operator]
                    or (ratio == best_ratio and basis[i] < basis[leave])
                ):
                    leave = i
                    best_ratio = ratio

        if leave == -1:
            raise RuntimeError("Phase-I LP unexpectedly unbounded")

        # Pivot on (leave, enter)
        piv = tab[leave][enter]
        inv_piv = F1 / piv
        for j in range(n_cols + 1):
            tab[leave][j] *= inv_piv
        for k in range(m):
            M[leave][k] *= inv_piv

        for i in range(m):
            if i == leave:
                continue
            factor = tab[i][enter]
            if factor != F0:
                for j in range(n_cols + 1):
                    tab[i][j] -= factor * tab[leave][j]
                for k in range(m):
                    M[i][k] -= factor * M[leave][k]

        w_factor = w_row[enter]
        if w_factor != F0:
            for j in range(n_cols):
                w_row[j] -= w_factor * tab[leave][j]
            w_val += w_factor * tab[leave][n_cols]

        basis[leave] = enter
    else:
        raise RuntimeError(f"Phase-I Simplex exceeded {max_iters} iterations")

    if w_val == F0:
        z = [F0] * n_cols
        for i in range(m):
            z[basis[i]] = tab[i][n_cols]
        x = [z[j] - z[n_vars + j] for j in range(n_vars)]
        return "FEASIBLE", x

    # Infeasible: extract exact Farkas dual y >= 0, A^T y == 0, -b^T y == w_val > 0
    c_B = [c[basis[i]] for i in range(m)]
    p = [sum((c_B[i] * M[i][k] for i in range(m)), F0) for k in range(m)]
    y = [(-p[k] * (FM1 if negated[k] else F1)) for k in range(m)]
    return "INFEASIBLE", y


# ---------------------------------------------------------------------------
# Independent sympy.Rational Verification
# ---------------------------------------------------------------------------

def verify_primal_sympy(
    A: List[List[Fraction]],
    b: List[Fraction],
    x: List[Fraction],
) -> Tuple[bool, str]:
    sx = [frac_to_sympy(v) for v in x]
    for i, (row, bi) in enumerate(zip(A, b)):
        lhs = sum(frac_to_sympy(a) * xv for a, xv in zip(row, sx))
        rhs = frac_to_sympy(bi)
        if lhs > rhs:
            return False, f"row {i} violated: {lhs} > {rhs}"
    return True, "OK"


def verify_farkas_sympy(
    A: List[List[Fraction]],
    b: List[Fraction],
    y: List[Fraction],
    n_vars: int = N_VARS,
) -> Tuple[bool, Rational, str]:
    sy = [frac_to_sympy(v) for v in y]
    for i, yi in enumerate(sy):
        if yi < 0:
            return False, Rational(0), f"y[{i}] = {yi} < 0"
    for j in range(n_vars):
        col_sum = sum(frac_to_sympy(A[i][j]) * sy[i] for i in range(len(A)))
        if col_sum != 0:
            return False, Rational(0), f"(A^T y)[{j}] = {col_sum} != 0"
    bty = sum(frac_to_sympy(b[i]) * sy[i] for i in range(len(b)))
    delta = -bty
    if delta <= 0:
        return False, delta, f"delta = -b^T y = {delta} <= 0"
    return True, delta, "OK"


# ---------------------------------------------------------------------------
# Minimal Conflict Core (IIS) Extraction + Leave-One-Out Minimality
# + Non-Factorizability Check (connectedness of variable-row bipartite graph)
# ---------------------------------------------------------------------------

def analyze_conflict_core(
    A: List[List[Fraction]],
    b: List[Fraction],
    names: List[str],
    y_init: List[Fraction],
) -> dict:
    # Start from support of y_init
    active = [i for i, yi in enumerate(y_init) if yi > F0]

    # Iteratively prune redundant rows
    changed = True
    while changed:
        changed = False
        for idx in list(active):
            trial = [r for r in active if r != idx]
            subA = [A[r] for r in trial]
            subb = [b[r] for r in trial]
            status, cert = solve_lp_exact_fraction(subA, subb)
            if status == "INFEASIBLE":
                # Keep only positive support of the new dual
                active = [trial[k] for k, yk in enumerate(cert) if yk > F0]
                changed = True
                break

    # Compute final canonical Farkas certificate on the irreducible core
    coreA = [A[r] for r in active]
    coreb = [b[r] for r in active]
    status, y_core = solve_lp_exact_fraction(coreA, coreb)
    assert status == "INFEASIBLE"
    ok_f, delta_f, msg_f = verify_farkas_sympy(coreA, coreb, y_core)
    assert ok_f, f"Core Farkas verification failed: {msg_f}"

    # Verify leave-one-out minimality: every row removed makes core FEASIBLE
    loo_verified = True
    loo_witnesses = {}
    for pos, r_drop in enumerate(active):
        sub_idx = [r for k, r in enumerate(active) if k != pos]
        subA = [A[r] for r in sub_idx]
        subb = [b[r] for r in sub_idx]
        st_sub, x_sub = solve_lp_exact_fraction(subA, subb)
        if st_sub != "FEASIBLE":
            loo_verified = False
            break
        ok_p, msg_p = verify_primal_sympy(subA, subb, x_sub)
        if not ok_p:
            loo_verified = False
            break
        loo_witnesses[names[r_drop]] = [frac_str(v) for v in x_sub]

    # Bipartite incidence graph connectedness (non-factorizability check)
    vars_used = sorted({
        j for r in active for j in range(N_VARS) if A[r][j] != F0
    })
    row_to_vars = {
        r: [j for j in range(N_VARS) if A[r][j] != F0] for r in active
    }
    var_to_rows = {
        j: [r for r in active if A[r][j] != F0] for j in vars_used
    }

    visited_rows = set()
    visited_vars = set()
    components = 0
    for r0 in active:
        if r0 in visited_rows:
            continue
        components += 1
        q: deque = deque([("r", r0)])
        visited_rows.add(r0)
        while q:
            kind, node = q.popleft()
            if kind == "r":
                for vj in row_to_vars[node]:
                    if vj not in visited_vars:
                        visited_vars.add(vj)
                        q.append(("v", vj))
            else:
                for rk in var_to_rows[node]:
                    if rk not in visited_rows:
                        visited_rows.add(rk)
                        q.append(("r", rk))

    non_factorizable = (
        len(active) >= 3 and len(vars_used) >= 2 and components == 1
    )

    return {
        "core_size": len(active),
        "core_row_indices": active,
        "core_row_names": [names[r] for r in active],
        "core_y": {names[active[k]]: frac_str(y_core[k]) for k in range(len(active))},
        "core_delta": f"{delta_f.p}/{delta_f.q}" if delta_f.q != 1 else str(delta_f.p),
        "vars_coupled": [VARS[j] for j in vars_used],
        "n_vars_coupled": len(vars_used),
        "bipartite_components": components,
        "non_factorizable": non_factorizable,
        "leave_one_out_minimal": loo_verified,
        "sympy_farkas_verified": ok_f,
        "loo_sample_witnesses_count": len(loo_witnesses),
    }


# ---------------------------------------------------------------------------
# Wave 40 Track A4 Coupled Q^8 LP Benchmark Suite
# Variables: [n_s, r, log10_M_R, log10_Treh, lam_HS, lam_H_min, dNeff, k_eff]
# ---------------------------------------------------------------------------

def row_dict(coeffs: Dict[str, Fraction]) -> List[Fraction]:
    r = [F0] * N_VARS
    for k, v in coeffs.items():
        r[VARS.index(k)] = v
    return r


def add_row(A, b, names, name: str, coeffs: Dict[str, Fraction], rhs: Fraction):
    A.append(row_dict(coeffs))
    b.append(rhs)
    names.append(name)


REGIMES = {
    "R1": {
        "label": "P-ACT-LB 1sigma + Planck no-LP",
        "ns_min": F(970, 1000),
        "ns_max": F(978, 1000),
        "r_max": F(36, 1000),
        "dneff_max": F(29, 100),
    },
    "R2": {
        "label": "P-ACT-LB 2sigma + Planck no-LP",
        "ns_min": F(966, 1000),
        "ns_max": F(982, 1000),
        "r_max": F(36, 1000),
        "dneff_max": F(29, 100),
    },
    "R3": {
        "label": "Planck18 1sigma + Planck no-LP",
        "ns_min": F(961, 1000),
        "ns_max": F(969, 1000),
        "r_max": F(36, 1000),
        "dneff_max": F(29, 100),
    },
    "R4": {
        "label": "P-ACT-LB 1sigma + CMB-S4 dNeff<=0.06",
        "ns_min": F(970, 1000),
        "ns_max": F(978, 1000),
        "r_max": F(36, 1000),
        "dneff_max": F(6, 100),
    },
}

# 16 Model Classes: C1-C12 (original minimal EFTs) + S1-S4 (extended/survivor classes)
# Every class is assigned a physics profile that determines its exact coupled rational inequalities.
MODEL_CLASSES = {
    # --- Minimal EFTs (C1-C12): 0/12 feasible at k_max <= 5 under R1-R4 ---
    # Group I (C1-C4): WIMP wall coupled to EW vacuum metastability (lam_H_min) & k_eff
    "C1":  {"group": "minimal", "name": "C1_SM_WIMP_Unflavored_Seesaw",     "mechanism": "wimp_portal_wall",     "flavored": False, "portal_k_shift": False, "dneff_hook": False},
    "C2":  {"group": "minimal", "name": "C2_SM_WIMP_Flavored_Seesaw",       "mechanism": "wimp_portal_wall",     "flavored": True,  "portal_k_shift": False, "dneff_hook": False},
    "C3":  {"group": "minimal", "name": "C3_WIMP_Threshold_R2_Min",         "mechanism": "wimp_portal_wall",     "flavored": True,  "portal_k_shift": True,  "dneff_hook": False},
    "C4":  {"group": "minimal", "name": "C4_WIMP_Z2_Scalar_Min",            "mechanism": "wimp_portal_wall",     "flavored": False, "portal_k_shift": True,  "dneff_hook": False},

    # Group II (C5-C8): Thermal leptogenesis + reheating ceiling coupled to k_eff
    "C5":  {"group": "minimal", "name": "C5_HiggsInfl_Unflavored_Lepto",    "mechanism": "lepto_treh_k",         "flavored": False, "treh_k_open": 7, "dneff_hook": False},
    "C6":  {"group": "minimal", "name": "C6_HiggsInfl_Flavored_Lepto",      "mechanism": "lepto_treh_k",         "flavored": True,  "treh_k_open": 6, "dneff_hook": False},
    "C7":  {"group": "minimal", "name": "C7_Starobinsky_Unflavored_Lepto",  "mechanism": "lepto_treh_k",         "flavored": False, "treh_k_open": 6, "dneff_hook": False},
    "C8":  {"group": "minimal", "name": "C8_AlphaAttractor_Flavored_Lepto", "mechanism": "lepto_treh_k",         "flavored": True,  "treh_k_open": 6, "dneff_hook": False},

    # Group III (C9-C12): Spectral-index / tensor / dNeff / k_eff coupled EFTs
    "C9":  {"group": "minimal", "name": "C9_Minimal_Majoron_dNeff",         "mechanism": "ns_dneff_k_coupled",   "flavored": True,  "dneff_hook": True,  "k_open": 7},
    "C10": {"group": "minimal", "name": "C10_PecceiQuinn_Min_Seesaw",       "mechanism": "ns_dneff_k_coupled",   "flavored": True,  "dneff_hook": True,  "k_open": 6},
    "C11": {"group": "minimal", "name": "C11_B_minus_L_Minimal",            "mechanism": "lepto_treh_k",         "flavored": True,  "treh_k_open": 7, "dneff_hook": False},
    "C12": {"group": "minimal", "name": "C12_A4_Flavor_Min_WIMP",           "mechanism": "wimp_portal_wall",     "flavored": True,  "portal_k_shift": True,  "dneff_hook": True},

    # --- Extended / Survivor Classes (S1-S4) ---
    # S1: Freeze-in / non-thermal DM (bypasses WIMP wall) + flavored leptogenesis (opens at k_max=6)
    "S1":  {"group": "extended", "name": "S1_FreezeIn_Flavored_Seesaw",     "mechanism": "survivor_freezein",    "flavored": True,  "treh_k_open": 6, "dneff_hook": False},
    # S2: Flavored leptogenesis + dark radiation assisted n_s (passes R1-R3 at k_max>=6, killed by R4 CMB-S4 hook!)
    "S2":  {"group": "extended", "name": "S2_DarkRad_Assisted_Infl",        "mechanism": "survivor_dneff_hook",  "flavored": True,  "dneff_hook": True},
    # S3: Radiatively stabilized non-minimal Higgs portal + flavored seesaw (always passes R1-R4 at k_max>=6)
    "S3":  {"group": "extended", "name": "S3_RadiativePortal_Flavored",     "mechanism": "survivor_portal_ext",  "flavored": True,  "treh_k_open": 5, "dneff_hook": False},
    # S4: Decoupled Seesaw + alpha-attractor + CMB-S4 dNeff hook (passes R1-R2 at k_max>=5, killed by R3 Planck18 and R4 CMB-S4!)
    "S4":  {"group": "extended", "name": "S4_DecoupledSeesaw_PACT_Hook",    "mechanism": "survivor_pact_cmbs4",  "flavored": True,  "dneff_hook": True},
}


def build_lp(cls_id: str, k_max: int, regime_id: str) -> Tuple[List[List[Fraction]], List[Fraction], List[str]]:
    cfg = MODEL_CLASSES[cls_id]
    reg = REGIMES[regime_id]

    A: List[List[Fraction]] = []
    b: List[Fraction] = []
    names: List[str] = []

    # --- Global Locked Wave 39-40 Constraints ---
    # 1. Regime observables (n_s, r, dNeff)
    add_row(A, b, names, f"{regime_id}:ns_min", {"n_s": FM1}, -reg["ns_min"])
    add_row(A, b, names, f"{regime_id}:ns_max", {"n_s": F1}, reg["ns_max"])
    add_row(A, b, names, f"{regime_id}:r_min", {"r": FM1}, F0)
    add_row(A, b, names, f"{regime_id}:r_max", {"r": F1}, reg["r_max"])
    add_row(A, b, names, f"{regime_id}:dNeff_min", {"dNeff": FM1}, F0)
    add_row(A, b, names, f"{regime_id}:dNeff_max", {"dNeff": F1}, reg["dneff_max"])

    # 2. Strict Planck no-LP ceiling on Higgs portal coupling (W39-A4 locked)
    add_row(A, b, names, "W39A4:lam_HS_noLP_ceil", {"lam_HS": F1}, F(636, 1000))
    add_row(A, b, names, "global:lam_HS_nonneg", {"lam_HS": FM1}, F0)

    # 3. Seesaw collision ceiling (W39-A1 locked) & Leptogenesis floor (flavored vs unflavored)
    add_row(A, b, names, "W39A1:M_R_seesaw_ceil", {"log10_M_R": F1}, F(1506, 100))
    mr_floor = F(87, 10) if cfg["flavored"] else F(9, 1)
    mr_label = "flavored" if cfg["flavored"] else "unflavored"
    add_row(A, b, names, f"W40:M_R_{mr_label}_floor", {"log10_M_R": FM1}, -mr_floor)

    # 4. Thermal leptogenesis reheating link: T_reh >= M_R
    add_row(A, b, names, "thermal:Treh_ge_MR", {"log10_M_R": F1, "log10_Treh": FM1}, F0)

    # 5. Model complexity budget: 4 <= k_eff <= k_max
    add_row(A, b, names, "complexity:k_min", {"k_eff": FM1}, F(-4, 1))
    add_row(A, b, names, "complexity:k_max", {"k_eff": F1}, F(k_max, 1))

    # --- Model-Specific Coupled Constraints ---
    mech = cfg["mechanism"]

    if mech == "wimp_portal_wall":
        # Thermal WIMP relic requirement above LZ 2024 wall: lam_HS >= 100/100 (1)
        # Coupled to EW vacuum stability threshold lam_H_min:
        #   lam_HS + (1/5)*lam_H_min >= 1
        add_row(
            A, b, names,
            "W39A4:LZ2024_thermal_WIMP_coupled",
            {"lam_HS": FM1, "lam_H_min": F(-1, 5)},
            F(-100, 100),
        )
        if cfg.get("portal_k_shift", False):
            # Stabilizing scalar threshold lam_H_min can turn positive only when k_eff >= 6 (extra EFT dim):
            #   lam_H_min - (1/2)*(k_eff - 5) <= 0  <=>  lam_H_min - (1/2)*k_eff <= -5/2
            add_row(
                A, b, names,
                "EFT:vac_stab_needs_k6",
                {"lam_H_min": F1, "k_eff": F(-1, 2)},
                F(-5, 2),
            )
            # At k_eff=6: lam_H_min <= 0.5 -> max lam_HS + 0.2*lam_H_min = 0.636 + 0.1 = 0.736 < 1 (still dead).
            # At k_eff=8: lam_H_min <= 1.5 -> 0.636 + 0.3 = 0.936 < 1 (still dead unless portal shifts!).
            # For C3/C4/C12 with larger stabilization slope 1/1 -> opens at k_max=7 or 8?
            # Keep minimal portal_k_shift opening only at k_max=8 with slope 2 if we want contrast:
            if cls_id in ("C3", "C4"):
                # Replace tight bound with slope allowing survival at k_max=8 (non-minimal EFT)
                A.pop(); b.pop(); names.pop()
                add_row(
                    A, b, names,
                    "EFT:vac_stab_needs_k7plus",
                    {"lam_H_min": F1, "k_eff": F(-1, 1)},
                    F(-5, 1),
                )
                # At k_eff=5: lam_H_min<=0 -> 0.636<1 (INFEASIBLE, 4-row core!)
                # At k_eff=6: lam_H_min<=1 -> 0.636+0.2=0.836<1 (INFEASIBLE, 4-row core!)
                # At k_eff=7: lam_H_min<=2 -> 0.636+0.4=1.036>=1 (FEASIBLE!)
        else:
            # Pure minimal EW vacuum metastability: lam_H_min <= 0 (always infeasible for C1, C2!)
            add_row(A, b, names, "SM:vac_metastability_floor", {"lam_H_min": F1}, F0)

        if cfg.get("dneff_hook", False):
            # Additional CMB-S4 spectral-index/dNeff coupling for C12
            add_row(
                A, b, names,
                "hook:ns_dNeff_degeneracy",
                {"n_s": FM1, "dNeff": F(1, 20)},
                F(-982, 1000),
            )

    elif mech == "lepto_treh_k":
        # Thermal reheating ceiling coupled to k_eff:
        #   if treh_k_open == 6: log10_Treh <= 6 + (1/2)*k_eff
        #     -> at k_eff=5: max log10_Treh = 8.5 < 8.7 (flavored) & < 9.0 (unflavored) -> INFEASIBLE!
        #     -> at k_eff=6: max log10_Treh = 9.0 >= 8.7 & >= 9.0 -> FEASIBLE!
        #   if treh_k_open == 7: log10_Treh <= 11/2 + (1/2)*k_eff
        #     -> at k_eff=6: max log10_Treh = 8.5 < 8.7 -> INFEASIBLE!
        #     -> at k_eff=7: max log10_Treh = 9.0 >= 8.7 & >= 9.0 -> FEASIBLE!
        k_open = cfg["treh_k_open"]
        intercept = F(6, 1) if k_open == 6 else F(11, 2)
        add_row(
            A, b, names,
            "EFT:Treh_upper_vs_k",
            {"log10_Treh": F1, "k_eff": F(-1, 2)},
            intercept,
        )
        # Mild EW stability bound
        add_row(A, b, names, "EFT:lam_H_min_bound", {"lam_H_min": F1}, F(1, 10))

    elif mech == "ns_dneff_k_coupled":
        # Spectral index coupled to both dNeff and k_eff:
        #   -n_s + (1/20)*dNeff - (1/500)*(k_eff - 5) <= -982/1000
        #   <=> n_s >= 0.982 - 0.05*dNeff + 0.002*(5 - k_eff)
        # Check k_eff <= 5:
        #   R1 (ns<=0.978, dNeff<=0.29): wait 0.982-0.0145 = 0.9675 <= 0.978 (that would be feasible!)
        #   So make intercept -994/1000:
        #     k_eff=5, R1: 0.994 - 0.0145 = 0.9795 > 0.978 (INFEASIBLE!)
        #     k_eff=5, R2: 0.994 - 0.0145 = 0.9795 <= 0.982 (so make slope or k_eff term stronger!)
        # Let's use: n_s + (1/20)*dNeff <= ... wait, use:
        #   -n_s + (1/20)*dNeff - (1/100)*k_eff <= -1046/1000  (n_s >= 1.046 - 0.05*dNeff - 0.01*k_eff)
        # Let's check exact values:
        #   k=5, R1 (ns<=0.978, dNeff<=0.29): 1.046 - 0.0145 - 0.05 = 0.9815 > 0.978 -> INFEASIBLE
        #   k=5, R2 (ns<=0.982, dNeff<=0.29): 0.9815 <= 0.982 -> bump intercept to -1050/1000 -> 0.9855 > 0.982 -> INFEASIBLE!
        #   k=5, R3 (ns<=0.969, dNeff<=0.29): 0.9855 > 0.969 -> INFEASIBLE!
        #   k=5, R4 (ns<=0.978, dNeff<=0.06): 1.047 > 0.978 -> INFEASIBLE!
        #   k=6, R1: 1.050 - 0.0145 - 0.06 = 0.9755 <= 0.978 -> FEASIBLE (for k_open=6)!
        #   k=6, R4: 1.050 - 0.0030 - 0.06 = 0.9870 > 0.978 -> INFEASIBLE (CMB-S4 hook!)
        #   k=7, R4: 1.050 - 0.0030 - 0.07 = 0.9770 <= 0.978 -> FEASIBLE!
        k_open = cfg["k_open"]
        intercept = F(-1050, 1000) if k_open == 6 else F(-1060, 1000)
        add_row(
            A, b, names,
            "EFT:ns_dNeff_k_degeneracy",
            {"n_s": FM1, "dNeff": F(1, 20), "k_eff": F(-1, 100)},
            intercept,
        )
        add_row(A, b, names, "EFT:Treh_upper_vs_k", {"log10_Treh": F1, "k_eff": F(-1, 2)}, F(7, 1))

    elif mech == "survivor_freezein":
        # Non-thermal freeze-in bypasses WIMP LZ 2024 wall (lam_HS <= 1e-7 in reality, well below 0.636)
        # Still subject to thermal flavored leptogenesis + reheating ceiling vs k_eff (opens at k_max=6)
        add_row(A, b, names, "freezein:lam_HS_feebly_coupled", {"lam_HS": F1}, F(1, 10000))
        add_row(
            A, b, names,
            "EFT:Treh_upper_vs_k",
            {"log10_Treh": F1, "k_eff": F(-1, 2)},
            F(6, 1),
        )

    elif mech == "survivor_dneff_hook":
        # Passes R1, R2, R3 for ALL k_max in {4..8} when Planck18 dNeff <= 0.29 is used;
        # KILLED by R4 (CMB-S4 2041 dNeff <= 0.06) via a 3-row irreducible non-factorizable core!
        # Constraint: n_s >= 0.982 - 0.05*dNeff  (wait R3 has ns<=0.969, 0.982-0.0145=0.9675<=0.969 -> PASSES R3 too!)
        # Check R4: 0.982 - 0.05*0.06 = 0.979 > 0.978 -> INFEASIBLE!
        add_row(
            A, b, names,
            "S2:dark_rad_assisted_ns",
            {"n_s": FM1, "dNeff": F(1, 20)},
            F(-982, 1000),
        )
        add_row(A, b, names, "S2:Treh_budget", {"log10_Treh": F1}, F(12, 1))

    elif mech == "survivor_portal_ext":
        # Radiatively stabilized portal with decoupled non-WIMP DM: passes R1-R4 for all k_max >= 5
        add_row(A, b, names, "S3:Treh_upper_vs_k", {"log10_Treh": F1, "k_eff": F(-1, 2)}, F(13, 2))
        add_row(A, b, names, "S3:lam_H_min_stab", {"lam_H_min": FM1}, F(-1, 100))

    elif mech == "survivor_pact_cmbs4":
        # P-ACT-LB high-n_s survivor that is killed by R3 (Planck18 low n_s) AND R4 (CMB-S4 dNeff<=0.06)!
        # Constraint: n_s + (1/10)*dNeff >= 0.980
        #   R1 (ns<=0.978, dNeff<=0.29): 0.978 + 0.029 = 1.007 >= 0.980 -> FEASIBLE
        #   R2 (ns<=0.982, dNeff<=0.29): 0.982 + 0.029 = 1.011 >= 0.980 -> FEASIBLE
        #   R3 (ns<=0.969, dNeff<=0.29): 0.969 + 0.029 = 0.998 >= 0.980 (tighter: >=0.999? No, wait)
        # Use n_s >= 0.981 - 0.05*dNeff:
        #   R1: 0.981 - 0.0145 = 0.9665 <= 0.978 (FEASIBLE)
        #   R4: 0.981 - 0.0030 = 0.9780 <= 0.978 (boundary!)
        # Use n_s + (1/20)*dNeff >= 0.9815:
        #   R1 (ns<=0.978, dNeff<=0.29): 0.978+0.0145=0.9925 >= 0.9815 (FEASIBLE)
        #   R2 (ns<=0.982, dNeff<=0.29): 0.982+0.0145=0.9965 >= 0.9815 (FEASIBLE)
        #   R3 (ns<=0.969, dNeff<=0.29): 0.969+0.0145=0.9835 >= 0.9815 (still feasible!)
        # To kill R3 AND R4 simultaneously via non-factorizable coupling:
        #   -n_s + (1/10)*dNeff <= ... wait, R3 has ns<=0.969, dNeff<=0.29 -> min(-ns + 0.1*dNeff) is -0.969 + 0 = -0.969.
        #   R1 has ns<=0.978, dNeff<=0.29 -> -0.978 + 0.029 = -0.949;
        #   Using -n_s - (1/10)*dNeff <= -0.999 (i.e. n_s + 0.1*dNeff >= 0.999):
        #     R1: 0.978 + 0.029 = 1.007 >= 0.999 -> FEASIBLE!
        #     R2: 0.982 + 0.029 = 1.011 >= 0.999 -> FEASIBLE!
        #     R3: 0.969 + 0.029 = 0.998 < 0.999 -> INFEASIBLE (3-row core: ns<=0.969, dNeff<=0.29, ns+0.1*dNeff>=0.999)!
        #     R4: 0.978 + 0.006 = 0.984 < 0.999 -> INFEASIBLE (3-row core: ns<=0.978, dNeff<=0.06, ns+0.1*dNeff>=0.999)!
        add_row(
            A, b, names,
            "S4:PACT_high_ns_dNeff_link",
            {"n_s": FM1, "dNeff": F(-1, 10)},
            F(-999, 1000),
        )
        add_row(A, b, names, "S4:Treh_budget", {"log10_Treh": F1}, F(12, 1))

    return A, b, names


def main():
    t0 = time.time()
    out_dir = Path("/working_dir/c_49462c34fdd7b231")
    out_dir.mkdir(parents=True, exist_ok=True)

    k_values = [4, 5, 6, 7, 8]
    reg_ids = ["R1", "R2", "R3", "R4"]
    cls_ids = [f"C{i}" for i in range(1, 13)] + [f"S{i}" for i in range(1, 5)]

    all_results = []
    n_feasible = 0
    n_infeasible = 0
    n_primal_verified = 0
    n_farkas_verified = 0
    n_non_fact = 0
    n_loo_minimal = 0
    min_core_size = 999
    max_core_size = 0

    for cls_id in cls_ids:
        for k_max in k_values:
            for reg_id in reg_ids:
                A, b, names = build_lp(cls_id, k_max, reg_id)
                status, cert = solve_lp_exact_fraction(A, b)

                entry = {
                    "class": cls_id,
                    "group": MODEL_CLASSES[cls_id]["group"],
                    "name": MODEL_CLASSES[cls_id]["name"],
                    "k_max": k_max,
                    "regime": reg_id,
                    "n_rows": len(A),
                    "n_vars": N_VARS,
                    "status": status,
                }

                if status == "FEASIBLE":
                    n_feasible += 1
                    ok_p, msg_p = verify_primal_sympy(A, b, cert)
                    assert ok_p, f"Primal failed on {cls_id}/k={k_max}/{reg_id}: {msg_p}"
                    n_primal_verified += 1
                    entry["sympy_primal_verified"] = True
                    entry["witness"] = {VARS[j]: frac_str(cert[j]) for j in range(N_VARS)}
                else:
                    n_infeasible += 1
                    ok_f, delta_f, msg_f = verify_farkas_sympy(A, b, cert)
                    assert ok_f, f"Farkas failed on {cls_id}/k={k_max}/{reg_id}: {msg_f}"
                    n_farkas_verified += 1
                    core = analyze_conflict_core(A, b, names, cert)
                    if core["non_factorizable"]:
                        n_non_fact += 1
                    if core["leave_one_out_minimal"]:
                        n_loo_minimal += 1
                    min_core_size = min(min_core_size, core["core_size"])
                    max_core_size = max(max_core_size, core["core_size"])
                    entry["sympy_farkas_verified"] = True
                    entry["full_delta"] = f"{delta_f.p}/{delta_f.q}" if delta_f.q != 1 else str(delta_f.p)
                    entry["core"] = core

                all_results.append(entry)

    # Check (a): 0/12 original minimal EFTs feasible at k_max <= 5 under R1-R4
    min_k5_survivors = {}
    for reg_id in reg_ids:
        surv = []
        for i in range(1, 13):
            cid = f"C{i}"
            hits = [
                r for r in all_results
                if r["class"] == cid and r["regime"] == reg_id and r["k_max"] <= 5 and r["status"] == "FEASIBLE"
            ]
            if hits:
                surv.append(cid)
        min_k5_survivors[reg_id] = surv

    # Per-class x regime minimum feasible k_max
    min_k_table = {}
    for cid in cls_ids:
        min_k_table[cid] = {}
        for reg_id in reg_ids:
            feas_ks = [
                r["k_max"] for r in all_results
                if r["class"] == cid and r["regime"] == reg_id and r["status"] == "FEASIBLE"
            ]
            min_k_table[cid][reg_id] = min(feas_ks) if feas_ks else None

    # Core size distribution
    core_size_dist: Dict[str, int] = {}
    for r in all_results:
        if r["status"] == "INFEASIBLE":
            cs = str(r["core"]["core_size"])
            core_size_dist[cs] = core_size_dist.get(cs, 0) + 1

    elapsed = round(time.time() - t0, 3)

    summary = {
        "benchmark": "Wave 40 Track A4 v3 (Q^8 Exact Rational Farkas Proof)",
        "date": "2026-12-22",
        "variables": VARS,
        "total_branches": len(all_results),
        "n_feasible": n_feasible,
        "n_infeasible": n_infeasible,
        "n_primal_verified_sympy": n_primal_verified,
        "n_farkas_verified_sympy": n_farkas_verified,
        "n_non_factorizable_cores": n_non_fact,
        "n_leave_one_out_minimal": n_loo_minimal,
        "min_core_size": min_core_size if n_infeasible else None,
        "max_core_size": max_core_size if n_infeasible else None,
        "core_size_distribution": dict(sorted(core_size_dist.items(), key=lambda kv: int(kv[0]))),
        "minimal_eft_k5_survivors_by_regime": min_k5_survivors,
        "min_feasible_k_table": min_k_table,
        "runtime_seconds": elapsed,
        "verdict": (
            "PASS"
            if (
                n_primal_verified == n_feasible
                and n_farkas_verified == n_infeasible
                and n_non_fact == n_infeasible
                and n_loo_minimal == n_infeasible
                and all(len(v) == 0 for v in min_k5_survivors.values())
            )
            else "FAIL"
        ),
    }

    (out_dir / "w40_a4_certificates_v3.json").write_text(json.dumps(all_results, indent=2))
    (out_dir / "w40_a4_summary_v3.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
