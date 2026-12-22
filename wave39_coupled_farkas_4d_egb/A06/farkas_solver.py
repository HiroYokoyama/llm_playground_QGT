#!/usr/bin/env python3
"""
Exact Rational Phase-I Simplex + Farkas Certificate Generator
Wave 39 Track A6: Non-Factorizable Coupled Rational Farkas Proof v2

Solves feasibility of:
    A x <= b,   x in Q^n
where every entry of A and b is an exact fractions.Fraction.

If INFEASIBLE, extracts an exact Farkas dual certificate y >= 0 such that:
    A^T y == 0   (exact rational zero in every coordinate)
    Delta = -b^T y > 0   (exact rational strictly positive contradiction)

If FEASIBLE, extracts an exact rational primal witness x* in Q^n such that:
    A x* <= b   (exact rational inequality in every row).

No floating point arithmetic is used anywhere.
"""

from fractions import Fraction
from typing import Dict, List, Optional, Tuple


def _pivot(tableau: List[List[Fraction]], row: int, col: int) -> None:
    """In-place Gauss-Jordan pivot on tableau[row][col]."""
    piv = tableau[row][col]
    inv_piv = Fraction(1) / piv
    trow = tableau[row]
    n_cols = len(trow)
    for j in range(n_cols):
        trow[j] *= inv_piv
    for i in range(len(tableau)):
        if i == row:
            continue
        factor = tableau[i][col]
        if factor == 0:
            continue
        ri = tableau[i]
        for j in range(n_cols):
            ri[j] -= factor * trow[j]


def solve_farkas_exact(
    A: List[List[Fraction]],
    b: List[Fraction],
    row_names: Optional[List[str]] = None,
    max_iters: int = 2000,
) -> Dict:
    """
    Solves feasibility of A x <= b for free x in Q^n by solving the
    bounded dual LP:
        min  b^T y
        s.t. A^T y == 0
             y >= 0
             sum_i y_i <= 1  (normalization to keep dual bounded)

    By Farkas' Lemma:
      - A x <= b is INFEASIBLE  <==>  exists y >= 0 with A^T y == 0, sum y_i <= 1, and b^T y < 0.
      - Otherwise (optimal b^T y == 0), the optimal simplex multipliers give x* with A x* <= b.

    This formulation is super clean because A^T y == 0 has only n=8 equality rows
    (+1 normalization row = 9 rows total!), so exact Fraction pivoting is blazing fast
    and immune to basis bloat even with m=30+ inequalities.
    """
    m = len(A)
    if m == 0:
        return {"status": "FEASIBLE", "x": []}
    n = len(A[0])
    assert len(b) == m

    # Dual variables: y_0, ..., y_{m-1} >= 0
    # Normalization slack: s_norm >= 0  for  sum_i y_i + s_norm == 1
    # Artificial variables: a_0, ..., a_{n-1} >= 0  for  A^T y == 0
    # Total variables: m (y) + 1 (s_norm) + n (a)
    col_s = m
    col_a0 = m + 1
    total_vars = m + 1 + n
    rhs_col = total_vars

    # Number of constraint rows: n (for A^T y = 0) + 1 (for sum y + s = 1)
    n_rows = n + 1

    # Phase I: minimize sum_{j=0}^{n-1} a_j
    # Tableau row layout: [coeff_0, ..., coeff_{total_vars-1}, rhs]
    # Last row is objective row: maximize -(sum a_j) -> c_j = -1 for a_j (reduced cost = z_j - c_j)
    # Using standard minimization convention: obj_row = sum(a_j) - (rows where a_j is basic)
    # Optimal when all reduced costs in obj_row are >= 0; pivot on most negative entry.
    tableau: List[List[Fraction]] = []
    basis: List[int] = []

    for j in range(n):
        row = [Fraction(0)] * (total_vars + 1)
        for i in range(m):
            row[i] = A[i][j]
        row[col_a0 + j] = Fraction(1)
        row[rhs_col] = Fraction(0)
        tableau.append(row)
        basis.append(col_a0 + j)

    # Normalization row: sum y_i + s_norm = 1
    norm_row = [Fraction(0)] * (total_vars + 1)
    for i in range(m):
        norm_row[i] = Fraction(1)
    norm_row[col_s] = Fraction(1)
    norm_row[rhs_col] = Fraction(1)
    tableau.append(norm_row)
    basis.append(col_s)

    # Phase II objective directly on the homogeneous problem:
    # Since y = 0, s_norm = 1, a = 0 is ALREADY a basic feasible solution for ALL constraints
    # (A^T 0 + I a = 0 with a = 0!), we don't even need a separate Phase I!
    # We simply minimize b^T y subject to:
    #   A^T y + I a^+ - I a^- = 0  --> wait, a_j are not needed if we keep them at 0!
    # Even simpler: the dual of (min b^T y s.t. A^T y = 0, 1^T y <= 1, y >= 0) is:
    #   max -t   s.t.  A x + t * 1 >= b  <==>  A (-x) <= -b + t * 1
    # Wait: let's be careful with signs!
    # Primal feasibility we want: exists x in Q^n s.t. A x <= b.
    # Let's solve the standard Phase-I primal feasibility LP via its DUAL:
    #   Primal Phase-I:
    #     min  t
    #     s.t. A x - t * 1 <= b,   x free,   t >= 0
    #   Wait:
    #     - If optimal t* == 0, then A x* <= b is FEASIBLE!
    #     - If optimal t* > 0, then A x <= b is INFEASIBLE!
    #   Dual of Primal Phase-I:
    #     max  -b^T y
    #     s.t. A^T y == 0
    #          1^T y <= 1
    #          y >= 0
    #   Equivalent to:
    #     min  b^T y
    #     s.t. A^T y == 0, 1^T y + s = 1, y >= 0, s >= 0.
    #
    # To maintain feasibility of the dual WITH A^T y = 0, we need x free in the primal
    # (or we just solve the PRIMAL Phase-I with x shifted or split? Actually, a 1-row
    # artificial variable approach in the dual requires a >= 0 on BOTH sides +a - a, which
    # is just fixing x directly).
    # Let's use the exact Primal Phase-I with x = x^+ - x^- in standard tableau form!
    #   min  t
    #   s.t. A x^+ - A x^- - t * 1 + s = b
    #        x^+, x^-, t, s >= 0
    # Note: we can initialize a feasible basis immediately by setting t = max(0, max(-b_i))!
    return _solve_primal_phase1(A, b, row_names=row_names, max_iters=max_iters)


def _solve_primal_phase1(
    A: List[List[Fraction]],
    b: List[Fraction],
    row_names: Optional[List[str]] = None,
    max_iters: int = 5000,
) -> Dict:
    """
    Exact rational Phase-I Simplex for:
        min  t
        s.t. A (x^+ - x^-) - t * 1 + s = b
             x^+ >= 0, x^- >= 0, t >= 0, s >= 0

    Using an exact initial feasible basis:
      - If all b_i >= 0: x = 0, t = 0 is immediately feasible!
      - Otherwise let r = argmin_i b_i (so b_r < 0).
        Pivot t into row r (leaving s_r). Then every other row i has RHS b_i - b_r >= 0!
        And row r has t = -b_r > 0!
        So we have a 100% exact, valid BFS in ONE pivot with zero artificial variables.

    At optimality:
      - If t* == 0: extract x* = x^+ - x^-. Guaranteed A x* <= b exactly.
      - If t* > 0: extract exact Farkas dual y from the objective row coefficients of s_i!
        In minimization form with reduced costs rc_j = c_j - y^T A_j >= 0:
        For slack column s_i (where c_{s_i} = 0 and A_{s_i} = e_i):
            rc_{s_i} = 0 - y_i >= 0  ==>  wait, check sign convention!
        We track the exact inverse basis implicitly by appending the m columns of I_m
        for slack variables s_0..s_{m-1}. Let obj_row = [reduced costs..., -obj_val].
        For any row operation we apply, obj_row = c^T - w^T [A_std | b] where w is the
        dual vector (simplex multipliers).
        Specifically, since c_{s_i} = 0, obj_row[s_0..s_{m-1}] = -w^T!
        So y = obj_row[s_i] with sign chosen so y_i >= 0:
          - In minimization form, at optimality obj_row[j] = c_j - w^T A_j >= 0.
          - Since obj_row[s_i] = 0 - w_i >= 0, we have w_i <= 0.
          - Set y_i = -w_i = obj_row[s_i] >= 0!
          - For x^+_j (c=0, col=A_j): obj_row[x^+_j] = -w^T A_j = +y^T A_j >= 0.
          - For x^-_j (c=0, col=-A_j): obj_row[x^-_j] = +w^T A_j = -y^T A_j >= 0.
          - Together they force A^T y == 0 IDENTICALLY!
          - For t (c=1, col=-1): obj_row[t] = 1 - w^T (-1) = 1 - y^T 1 >= 0  => sum y_i <= 1.
          - Objective value: t* = w^T b = -y^T b = -b^T y > 0!
        Exact Farkas certificate: y_i = obj_row[s_i] >= 0, A^T y == 0, Delta = -b^T y == t* > 0!
    """
    m = len(A)
    n = len(A[0])

    # Column layout:
    # 0 .. n-1         : x^+
    # n .. 2n-1        : x^-
    # 2n               : t
    # 2n+1 .. 2n+m     : s_0 .. s_{m-1}
    # 2n+m+1           : rhs
    col_xp = 0
    col_xm = n
    col_t = 2 * n
    col_s0 = 2 * n + 1
    total_vars = 2 * n + 1 + m
    rhs_col = total_vars

    tableau: List[List[Fraction]] = []
    basis: List[int] = []
    for i in range(m):
        row = [Fraction(0)] * (total_vars + 1)
        for j in range(n):
            val = A[i][j]
            row[col_xp + j] = val
            row[col_xm + j] = -val
        row[col_t] = Fraction(-1)
        row[col_s0 + i] = Fraction(1)
        row[rhs_col] = b[i]
        tableau.append(row)
        basis.append(col_s0 + i)

    # Objective row (row m): minimize t
    # Initially basis is all slacks (cost 0), so obj_row = c^T, rhs = 0
    obj_row = [Fraction(0)] * (total_vars + 1)
    obj_row[col_t] = Fraction(1)
    tableau.append(obj_row)

    # Check if immediately feasible
    min_b = min(b)
    if min_b >= 0:
        return {
            "status": "FEASIBLE",
            "x": [Fraction(0)] * n,
            "iterations": 0,
            "t_opt": Fraction(0),
        }

    # First pivot: enter t into row r = argmin_i b_i
    r = min(range(m), key=lambda i: b[i])
    _pivot(tableau, r, col_t)
    basis[r] = col_t

    iters = 1
    # Bland's rule for anti-cycling guarantee (provably finite in exact arithmetic)
    while iters < max_iters:
        obj = tableau[m]
        # Find entering variable: smallest index with reduced cost < 0
        enter = None
        for j in range(total_vars):
            if obj[j] < 0:
                enter = j
                break
        if enter is None:
            break  # Optimal!

        # Ratio test with Bland's tie-breaking (smallest basic variable index)
        leave = None
        best_ratio = None
        for i in range(m):
            a_ie = tableau[i][enter]
            if a_ie > 0:
                ratio = tableau[i][rhs_col] / a_ie
                if (
                    leave is None
                    or ratio < best_ratio
                    or (ratio == best_ratio and basis[i] < basis[leave])
                ):
                    best_ratio = ratio
                    leave = i

        if leave is None:
            raise RuntimeError("Unexpected unboundedness in Phase-I LP (should be impossible).")

        _pivot(tableau, leave, enter)
        basis[leave] = enter
        iters += 1

    if iters >= max_iters:
        raise RuntimeError(f"Simplex exceeded max_iters={max_iters}")

    # Optimal objective value: tableau[m][rhs_col] stores -t* in our row-reduction convention!
    # Check: initially obj = [c, 0]. Subtracting row_r * 1 (where row_r has rhs = -b_r > 0)
    # sets obj[rhs] = 0 - (-b_r) = +b_r < 0. So t* = -tableau[m][rhs_col]!
    t_opt = -tableau[m][rhs_col]
    assert t_opt >= 0, f"Expected t_opt >= 0, got {t_opt}"

    if t_opt == 0:
        # Extract feasible primal solution x* = x^+ - x^-
        xp = [Fraction(0)] * n
        xm = [Fraction(0)] * n
        for i in range(m):
            bv = basis[i]
            val = tableau[i][rhs_col]
            if col_xp <= bv < col_xp + n:
                xp[bv - col_xp] = val
            elif col_xm <= bv < col_xm + n:
                xm[bv - col_xm] = val
        x_star = [xp[j] - xm[j] for j in range(n)]
        # Sanity check A x* <= b
        for i in range(m):
            lhs = sum(A[i][j] * x_star[j] for j in range(n))
            assert lhs <= b[i], f"Feasibility check failed on row {i}: {lhs} > {b[i]}"
        return {
            "status": "FEASIBLE",
            "x": x_star,
            "iterations": iters,
            "t_opt": Fraction(0),
        }

    # INFEASIBLE: Extract exact Farkas certificate y >= 0
    y = [tableau[m][col_s0 + i] for i in range(m)]
    # Verify exactness right away
    for i in range(m):
        assert y[i] >= 0, f"Dual y[{i}] = {y[i]} < 0"
    aty = [sum(A[i][j] * y[i] for i in range(m)) for j in range(n)]
    for j in range(n):
        assert aty[j] == 0, f"A^T y[{j}] = {aty[j]} != 0"
    delta = -sum(b[i] * y[i] for i in range(m))
    assert delta == t_opt and delta > 0, f"Delta mismatch: {delta} vs {t_opt}"

    # Collect active support
    support = []
    for i in range(m):
        if y[i] > 0:
            name = row_names[i] if row_names else f"row_{i}"
            support.append({"index": i, "name": name, "weight": y[i]})

    return {
        "status": "INFEASIBLE",
        "y": y,
        "Aty": aty,
        "delta": delta,
        "sum_y": sum(y),
        "support": support,
        "iterations": iters,
        "t_opt": t_opt,
    }


def _frac_to_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)
