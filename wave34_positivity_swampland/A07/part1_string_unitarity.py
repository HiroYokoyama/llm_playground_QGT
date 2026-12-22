import json
import math
import time
from fractions import Fraction
import sympy as sp
from mpmath import mp

mp.dps = 50


def poly_mul(a, b):
    """Exact multiplication of polynomials represented as lists of Fraction [c0, c1, ...]."""
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] += ai * bj
    return out


def poly_sub_scaled(rem, basis, scale):
    for i, bi in enumerate(basis):
        if bi:
            rem[i] -= scale * bi


def residue_open_poly_frac(n):
    """Exact R_n^open(x) = (1/n!) prod_{k=1}^{n-1} (t + k), t = -n(1-x)/2 = (n/2)x - n/2."""
    p = [Fraction(1, math.factorial(n))]
    half_n = Fraction(n, 2)
    for k in range(1, n):
        # t + k = (k - n/2) + (n/2)*x
        p = poly_mul(p, [Fraction(k) - half_n, half_n])
    return p


def residue_closed_poly_frac(n):
    """Exact R_n^closed(x) = [R_n^open(x)]^2."""
    ro = residue_open_poly_frac(n)
    return poly_mul(ro, ro)


def gegenbauer_table_frac(max_deg, alpha_frac):
    """Exact list of Gegenbauer polynomials C_J^{(alpha)}(x) as lists of Fraction."""
    if max_deg < 0:
        return []
    C = [[Fraction(1)]]
    if max_deg >= 1:
        C.append([Fraction(0), Fraction(2) * alpha_frac])
    for J in range(2, max_deg + 1):
        # J * C_J = 2*(J + alpha - 1)*x*C_{J-1} - (J + 2*alpha - 2)*C_{J-2}
        c1 = Fraction(2) * (J + alpha_frac - 1) / J
        c2 = (J + 2 * alpha_frac - 2) / J
        poly = [Fraction(0)] * (J + 1)
        prev1 = C[J - 1]
        prev2 = C[J - 2]
        for i, v in enumerate(prev1):
            poly[i + 1] += c1 * v
        for i, v in enumerate(prev2):
            poly[i] -= c2 * v
        C.append(poly)
    return C


def gegenbauer_coeffs_frac(poly_frac, D):
    """Exact decomposition poly_frac = sum_J a_J * C_J^{(alpha)}(x), alpha = (D-3)/2."""
    deg = len(poly_frac) - 1
    while deg >= 0 and poly_frac[deg] == 0:
        deg -= 1
    if deg < 0:
        return {}
    alpha_frac = Fraction(D - 3, 2)
    C = gegenbauer_table_frac(deg, alpha_frac)
    rem = list(poly_frac)
    coeffs = {}
    for J in range(deg, -1, -1):
        if rem[J] == 0:
            coeffs[J] = Fraction(0)
        else:
            aJ = rem[J] / C[J][J]
            coeffs[J] = aJ
            poly_sub_scaled(rem, C[J], aJ)
    assert all(r == 0 for r in rem), f"Non-zero remainder for D={D}: {rem}"
    return coeffs


def run_decomposition(amp_name, poly_fn, n_max=12, j_max_store=12, dims=(4, 10, 26)):
    results = {
        "amplitude": amp_name,
        "dims": list(dims),
        "n_range": [1, n_max],
        "summary_by_D": {},
        "sample_residues_D4": {},
        "csv_rows": []
    }
    for D in dims:
        min_coeff = None
        min_loc = None
        num_total = 0
        num_neg = 0
        num_zero = 0
        first_neg = None
        neg_list = []
        d_table = {}
        for n in range(1, n_max + 1):
            poly = poly_fn(n)
            coeffs = gegenbauer_coeffs_frac(poly, D)
            n_entries = {}
            for J in sorted(coeffs.keys()):
                val = coeffs[J]
                val_f = float(val)
                num_total += 1
                if val < 0:
                    num_neg += 1
                    if first_neg is None:
                        first_neg = {"n": n, "J": J, "value_exact": str(val), "value_float": val_f}
                    if len(neg_list) < 12:
                        neg_list.append({"n": n, "J": J, "value_exact": str(val), "value_float": val_f})
                elif val == 0:
                    num_zero += 1
                if min_coeff is None or val < min_coeff:
                    min_coeff = val
                    min_loc = (n, J)
                if J <= j_max_store:
                    n_entries[str(J)] = {
                        "exact": str(val) if len(str(val)) < 40 else f"{val_f:.12e}",
                        "float": val_f
                    }
                    results["csv_rows"].append({
                        "amplitude": amp_name,
                        "D": D,
                        "n": n,
                        "J": J,
                        "a_nJ_float": val_f,
                        "sign": "neg" if val < 0 else ("zero" if val == 0 else "pos")
                    })
            d_table[str(n)] = n_entries
        results["summary_by_D"][str(D)] = {
            "total_modes_checked": num_total,
            "negative_count": num_neg,
            "zero_count": num_zero,
            "all_nonnegative": (num_neg == 0),
            "min_coefficient": {
                "n": min_loc[0],
                "J": min_loc[1],
                "exact": str(min_coeff) if len(str(min_coeff)) < 50 else f"{float(min_coeff):.12e}",
                "float": float(min_coeff)
            },
            "first_negative": first_neg,
            "sample_negatives": neg_list
        }
        if D == 4:
            results["sample_residues_D4"] = d_table
    return results


def find_first_neg_D_scan(amp_name, poly_fn, n_max=12):
    """Exact scan over integer D = 4..26."""
    for D in range(4, 27):
        negs = []
        for n in range(1, n_max + 1):
            poly = poly_fn(n)
            coeffs = gegenbauer_coeffs_frac(poly, D)
            for J in sorted(coeffs.keys()):
                if coeffs[J] < 0:
                    negs.append((n, J, coeffs[J]))
        if negs:
            # Find exact rational zero crossing between D-1 and D for the lowest-n mode
            n0, J0, v_neg = negs[0]
            return {
                "amplitude": amp_name,
                "first_negative_integer_D": D,
                "total_negative_modes_at_first_D": len(negs),
                "first_negative_modes": [
                    {"n": n, "J": J, "exact": str(v) if len(str(v)) < 45 else f"{float(v):.12e}", "float": float(v)}
                    for (n, J, v) in negs[:10]
                ],
                "checked_up_to_n": n_max,
                "D10_summary_neg_modes": None
            }
    return {
        "amplitude": amp_name,
        "first_negative_integer_D": None,
        "checked_up_to_n": n_max
    }


def symbolic_D_crit_low_n(amp_name, poly_fn, n_max_sym=5):
    """Exact symbolic a_{n,J}(D) rational functions and exact roots D_crit for low n."""
    x = sp.Symbol('x')
    D_sym = sp.Symbol('D', positive=True)
    alpha_sym = (D_sym - 3) / 2
    entries = []
    for n in range(1, n_max_sym + 1):
        poly_f = poly_fn(n)
        deg = len(poly_f) - 1
        # Build symbolic poly
        rem = [sp.Rational(c.numerator, c.denominator) for c in poly_f]
        # Build Gegenbauer polynomials symbolically only up to deg
        C_sym = [[sp.Integer(1)]]
        if deg >= 1:
            C_sym.append([sp.Integer(0), sp.Integer(2) * alpha_sym])
        for J in range(2, deg + 1):
            c1 = 2 * (J + alpha_sym - 1) / J
            c2 = (J + 2 * alpha_sym - 2) / J
            pJ = [sp.Integer(0)] * (J + 1)
            for i, v in enumerate(C_sym[J - 1]):
                pJ[i + 1] += c1 * v
            for i, v in enumerate(C_sym[J - 2]):
                pJ[i] -= c2 * v
            C_sym.append([sp.together(e) for e in pJ])
        for J in range(deg, -1, -1):
            if rem[J] == 0:
                continue
            aJ = sp.factor(sp.together(rem[J] / C_sym[J][J]))
            for i, v in enumerate(C_sym[J]):
                if v != 0:
                    rem[i] = sp.together(rem[i] - aJ * v)
            v4 = float(aJ.subs(D_sym, 4))
            v10 = float(aJ.subs(D_sym, 10))
            v11 = float(aJ.subs(D_sym, 11))
            v26 = float(aJ.subs(D_sym, 26))
            roots_in_range = []
            if v4 > 0 and v26 < 0:
                num, _ = sp.fraction(aJ)
                try:
                    nroots = sp.nroots(sp.Poly(num, D_sym))
                    roots_in_range = sorted([
                        round(float(sp.re(r)), 8)
                        for r in nroots
                        if abs(float(sp.im(r))) < 1e-8 and 4.0 <= float(sp.re(r)) <= 26.0
                    ])
                except Exception:
                    roots_in_range = []
            entries.append({
                "n": n, "J": J,
                "formula_D": str(aJ),
                "D4": v4, "D10": v10, "D11": v11, "D26": v26,
                "D_crit_roots": roots_in_range
            })
    return entries


def regge_verification():
    """Verify exact Regge behavior A(s, t) ~ s^{alpha(t)} at fixed t < 0 using mpmath."""
    results = {"open": [], "closed": []}
    for t_val in [-0.2, -0.5, -0.8, -1.3]:
        t = mp.mpf(t_val)
        s1 = mp.mpc(50, 0.5)
        s2 = mp.mpc(100, 0.5)
        a_open_1 = -mp.gamma(-s1) * mp.gamma(-t) / mp.gamma(1 - s1 - t)
        a_open_2 = -mp.gamma(-s2) * mp.gamma(-t) / mp.gamma(1 - s2 - t)
        eff_alpha_open = mp.re(mp.log(abs(a_open_2) / abs(a_open_1)) / mp.log(abs(s2) / abs(s1)))
        results["open"].append({
            "t": t_val,
            "expected_Regge_slope": float(t_val),
            "measured_eff_exponent_s50_to_s100": float(eff_alpha_open),
            "abs_err": float(abs(eff_alpha_open - t_val))
        })

        def A_closed(s_c, t_c):
            u_c = -s_c - t_c
            return -mp.gamma(-s_c) * mp.gamma(-t_c) * mp.gamma(-u_c) / (mp.gamma(1 + s_c) * mp.gamma(1 + t_c) * mp.gamma(1 + u_c))

        ac1 = A_closed(s1, t)
        ac2 = A_closed(s2, t)
        eff_alpha_closed = mp.re(mp.log(abs(ac2) / abs(ac1)) / mp.log(abs(s2) / abs(s1)))
        results["closed"].append({
            "t": t_val,
            "expected_Regge_slope_2t_minus_2": float(2 * t_val - 2),
            "measured_eff_exponent_s50_to_s100": float(eff_alpha_closed),
            "abs_err": float(abs(eff_alpha_closed - (2 * t_val - 2)))
        })
    return results


if __name__ == "__main__":
    t0 = time.time()
    print("=== Part 1: Veneziano & Virasoro-Shapiro Exact Partial Waves ===")

    open_res = run_decomposition("Veneziano_open_superstring", residue_open_poly_frac, n_max=12, j_max_store=12, dims=(4, 10, 26))
    print(f"OPEN done in {time.time()-t0:.2f}s:")
    for D, info in open_res["summary_by_D"].items():
        print(f"  D={D}: all_nonneg={info['all_nonnegative']}, neg_count={info['negative_count']}, total={info['total_modes_checked']}, min={info['min_coefficient']}")

    t1 = time.time()
    closed_res = run_decomposition("Virasoro_Shapiro_closed_superstring", residue_closed_poly_frac, n_max=12, j_max_store=12, dims=(4, 10, 26))
    print(f"CLOSED done in {time.time()-t1:.2f}s:")
    for D, info in closed_res["summary_by_D"].items():
        print(f"  D={D}: all_nonneg={info['all_nonnegative']}, neg_count={info['negative_count']}, total={info['total_modes_checked']}, min={info['min_coefficient']}")

    scan_open = find_first_neg_D_scan("Veneziano_open_superstring", residue_open_poly_frac, n_max=12)
    scan_closed = find_first_neg_D_scan("Virasoro_Shapiro_closed_superstring", residue_closed_poly_frac, n_max=12)
    print("OPEN first negative integer D:", scan_open["first_negative_integer_D"], scan_open.get("first_negative_modes", [])[:3])
    print("CLOSED first negative integer D:", scan_closed["first_negative_integer_D"], scan_closed.get("first_negative_modes", [])[:3])

    sym_open = symbolic_D_crit_low_n("Veneziano_open_superstring", residue_open_poly_frac, n_max_sym=5)
    sym_closed = symbolic_D_crit_low_n("Virasoro_Shapiro_closed_superstring", residue_closed_poly_frac, n_max_sym=4)
    print("OPEN symbolic D_crit modes (with sign flip):")
    for e in sym_open:
        if e["D_crit_roots"]:
            print(f"  (n={e['n']}, J={e['J']}): D_crit={e['D_crit_roots']}, formula={e['formula_D']}")
    print("CLOSED symbolic D_crit modes (with sign flip):")
    for e in sym_closed:
        if e["D_crit_roots"]:
            print(f"  (n={e['n']}, J={e['J']}): D_crit={e['D_crit_roots']}, formula={e['formula_D']}")

    regge = regge_verification()
    print("Regge open:", regge["open"])
    print("Regge closed:", regge["closed"])

    # Write CSV summary
    csv_rows = open_res.pop("csv_rows") + closed_res.pop("csv_rows")
    with open("part1_partial_waves.csv", "w") as f:
        f.write("amplitude,D,n,J,a_nJ_float,sign\n")
        for r in csv_rows:
            f.write(f"{r['amplitude']},{r['D']},{r['n']},{r['J']},{r['a_nJ_float']:.15e},{r['sign']}\n")

    out = {
        "open": open_res,
        "closed": closed_res,
        "scan_D_open": scan_open,
        "scan_D_closed": scan_closed,
        "symbolic_D_crit_open_n1_5": sym_open,
        "symbolic_D_crit_closed_n1_4": sym_closed,
        "regge_scaling": regge
    }
    with open("part1_string_unitarity.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Total elapsed: {time.time()-t0:.2f}s. Saved JSON + CSV.")
