#!/usr/bin/env python3
"""
Independent sympy.Rational verifier for Wave 39 Track A6 certificates.
Reads wave39_a6_certificates.json and verifies every single INFEASIBLE Farkas
certificate and every FEASIBLE primal witness using sympy.Rational ONLY.
"""

import json
import os
from sympy import Rational
from fractions import Fraction

# For feasible witness reconstruction only (no Fraction solver used)
from run_wave39_a6 import MODELS, REGIMES, build_lp_branch


def to_rat(s: str) -> Rational:
    if "/" in s:
        num, den = s.split("/")
        return Rational(int(num), int(den))
    return Rational(int(s), 1)


def frac_to_rat(f: Fraction) -> Rational:
    return Rational(f.numerator, f.denominator)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cert_path = os.path.join(base_dir, "wave39_a6_certificates.json")
    with open(cert_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data["records"]
    model_map = {m["id"]: m for m in MODELS}

    n_infeas_checked = 0
    n_infeas_passed = 0
    n_feas_checked = 0
    n_feas_passed = 0
    n_struct_nonfact_ge3 = 0  # rows with >=2 nonzero vars AND y_i > 0, count >= 3
    n_struct_nonfact_ge2 = 0
    max_struct_coupled_support = 0
    failures = []

    matrix_rows = []
    # Also collect top 6 diverse multi-variable conflict cores
    exemplars = []

    for rec in records:
        mid = rec["model_id"]
        rid = rec["regime_id"]
        k_max = rec["k_max"]
        model = model_map[mid]
        regime = REGIMES[rid]

        for br, cert in rec["branches"].items():
            if cert["status"] == "INFEASIBLE":
                n_infeas_checked += 1
                A = [[to_rat(c) for c in row] for row in cert["A"]]
                b = [to_rat(v) for v in cert["b"]]
                y = [to_rat(v) for v in cert["y"]]
                stored_delta = to_rat(cert["delta"])
                stored_sum_y = to_rat(cert["sum_y"])
                m = len(A)
                n = len(A[0])

                ok = True
                # 1. y >= 0
                if any(yi < 0 for yi in y):
                    ok = False
                    failures.append(f"{mid}|{rid}|k={k_max}|{br}: negative y")
                # 2. A^T y == 0 identically
                for j in range(n):
                    s = sum((A[i][j] * y[i] for i in range(m)), Rational(0))
                    if s != 0:
                        ok = False
                        failures.append(f"{mid}|{rid}|k={k_max}|{br}: A^T y[{j}] = {s} != 0")
                # 3. Delta = -b^T y > 0 identically
                delta = -sum((b[i] * y[i] for i in range(m)), Rational(0))
                if delta <= 0 or delta != stored_delta:
                    ok = False
                    failures.append(f"{mid}|{rid}|k={k_max}|{br}: delta={delta} vs stored={stored_delta}")
                # 4. sum(y) <= 1 and matches stored
                sum_y = sum(y, Rational(0))
                if sum_y > 1 or sum_y != stored_sum_y:
                    ok = False
                    failures.append(f"{mid}|{rid}|k={k_max}|{br}: sum_y={sum_y} vs stored={stored_sum_y}")

                if ok:
                    n_infeas_passed += 1

                # Structural non-factorizability check: count active rows with >= 2 nonzero coefficients in A
                struct_coupled = []
                for i in range(m):
                    if y[i] > 0:
                        nnz = sum(1 for j in range(n) if A[i][j] != 0)
                        if nnz >= 2:
                            struct_coupled.append((cert["row_names"][i], str(y[i]), nnz))
                sc_count = len(struct_coupled)
                if sc_count > max_struct_coupled_support:
                    max_struct_coupled_support = sc_count
                if sc_count >= 3:
                    n_struct_nonfact_ge3 += 1
                    if len(exemplars) < 12:
                        exemplars.append({
                            "model_id": mid,
                            "group": rec["group"],
                            "regime_id": rid,
                            "k_max": k_max,
                            "branch": br,
                            "delta": str(delta),
                            "delta_float": float(delta),
                            "sum_y": str(sum_y),
                            "struct_coupled_count": sc_count,
                            "struct_coupled_rows": struct_coupled,
                            "all_active_rows": [
                                (cert["row_names"][i], str(y[i]))
                                for i in range(m) if y[i] > 0
                            ],
                        })
                if sc_count >= 2:
                    n_struct_nonfact_ge2 += 1

            elif cert["status"] == "FEASIBLE":
                n_feas_checked += 1
                A_f, b_f, names, _ = build_lp_branch(model, k_max, regime, br)
                x = [to_rat(v) for v in cert["x_witness"]]
                ok = True
                for i in range(len(A_f)):
                    lhs = sum((frac_to_rat(A_f[i][j]) * x[j] for j in range(len(x))), Rational(0))
                    rhs = frac_to_rat(b_f[i])
                    if lhs > rhs:
                        ok = False
                        failures.append(f"{mid}|{rid}|k={k_max}|{br}: witness violates {names[i]} ({lhs} > {rhs})")
                if ok:
                    n_feas_passed += 1

    # Save verification summary
    ver_summary = {
        "verifier": "sympy.Rational (independent)",
        "infeasible_certificates_checked": n_infeas_checked,
        "infeasible_certificates_passed": n_infeas_passed,
        "feasible_witnesses_checked": n_feas_checked,
        "feasible_witnesses_passed": n_feas_passed,
        "structurally_coupled_support_ge2": n_struct_nonfact_ge2,
        "structurally_coupled_support_ge3": n_struct_nonfact_ge3,
        "max_structurally_coupled_support": max_struct_coupled_support,
        "failures": failures,
        "overall_pass": (len(failures) == 0 and n_infeas_passed == n_infeas_checked and n_feas_passed == n_feas_checked),
        "exemplar_cores_ge3": exemplars,
    }
    out_path = os.path.join(base_dir, "wave39_a6_verification.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ver_summary, f, indent=2)

    print("=== Independent sympy.Rational Verification ===")
    print(f"  INFEASIBLE certs verified : {n_infeas_passed}/{n_infeas_checked}")
    print(f"  FEASIBLE witnesses verified: {n_feas_passed}/{n_feas_checked}")
    print(f"  Struct. coupled (nnz>=2) >=2 active: {n_struct_nonfact_ge2}/{n_infeas_checked}")
    print(f"  Struct. coupled (nnz>=2) >=3 active: {n_struct_nonfact_ge3}/{n_infeas_checked}")
    print(f"  Max struct. coupled active rows    : {max_struct_coupled_support}")
    print(f"  Failures                           : {len(failures)}")
    print(f"  OVERALL VERDICT                    : {'PASS' if ver_summary['overall_pass'] else 'FAIL'}")

    # Compact matrix: for each model, status across regimes for k_max=4,5,6,7,8
    print("\n=== Instance Feasibility Matrix (F=FEASIBLE, I=INFEASIBLE, I*=INFEASIBLE w/ >=3 coupled active rows) ===")
    lookup = {(r["model_id"], r["regime_id"], r["k_max"]): r for r in records}
    header = f"{'Model':35s} | {'R1 (4,5,6,7,8)':16s} | {'R2 (4,5,6,7,8)':16s} | {'R3 (4,5,6,7,8)':16s}"
    print(header)
    print("-" * len(header))
    for m in MODELS:
        mid = m["id"]
        cols = []
        for rid in ["R1_PACTLB_1sig", "R2_PACTLB_2sig", "R3_Planck18_1sig"]:
            sym = []
            for k in [4, 5, 6, 7, 8]:
                r = lookup[(mid, rid, k)]
                if r["instance_status"] == "FEASIBLE":
                    sym.append("F")
                else:
                    # Check if any branch has >=3 structurally coupled active rows
                    has3 = False
                    for br, cert in r["branches"].items():
                        if cert["status"] == "INFEASIBLE":
                            A_c = cert["A"]
                            y_c = [to_rat(v) for v in cert["y"]]
                            cnt = sum(
                                1 for i in range(len(y_c))
                                if y_c[i] > 0 and sum(1 for val in A_c[i] if to_rat(val) != 0) >= 2
                            )
                            if cnt >= 3:
                                has3 = True
                    sym.append("I*" if has3 else "I")
            cols.append(",".join(sym))
        print(f"{mid:35s} | {cols[0]:16s} | {cols[1]:16s} | {cols[2]:16s}")


if __name__ == "__main__":
    main()
