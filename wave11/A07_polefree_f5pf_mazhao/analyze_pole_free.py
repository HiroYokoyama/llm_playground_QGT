"""
Wave 11 Agent 7: Pole-Free n>=6 Inner-Extremal Regular BH & Work-Term First Law Analysis.
Tests:
1. General rational metrics f_n(r) = 1 - 2*M*r^(n-1) / (r^n + sum_{k=0}^{n-3} a_k r^k)
   with inner-extremal condition f_n(l) = f_n'(l) = 0, a_0 > 0, D(r) > 0 for all r >= 0,
   and outer horizon r_+ > l.
   Checks n = 5, 6, 7, 8 algebraically and numerically via well-scaled LP.
2. Tests non-rational/exponential inner-extremal metrics and running r_-(M) metrics.
3. Exact symbolic and numerical verification of Ma-Zhao (2014) work-term modified first law:
   W(M) = 1 + 4*pi * int_{r_+}^{inf} r^2 (d T^0_0 / dM) dr,
   showing W(M) dM = T_H dS_BH identically and IR-finite S_1st at M_crit.
"""

import numpy as np
import sympy as sp
from scipy import optimize, integrate

print("=" * 80)
print("PART 1: POLE-FREE RATIONAL METRICS f_n(r) WITH INNER EXTREMALITY")
print("=" * 80)

print("\n--- 1A. Analytical bound for ALL non-negative coefficients a_k >= 0 ---")
for n in [4, 5, 6, 7, 8, 10, 20]:
    mu_min = n / (2 * (n - 1))
    mu_max = 3 / 4
    print(f"n={n:2d}: if all a_k >= 0, inner-extremal requires {mu_min:.6f} <= M/l <= {mu_max:.6f}")

print("\n--- 1B. Well-scaled LP feasibility (allowing negative intermediate a_k, requiring D(x)/(1+x^n) >= t > 0) ---")

def solve_lp_dpos(n, mu_val, grid_size=400, x_max=50.0, require_npp_le_zero=False):
    m = n - 2  # k = 0, ..., n-3
    x_grid = np.unique(np.concatenate([
        np.linspace(0, 1.5, grid_size // 2),
        np.linspace(1.5, 5.0, grid_size // 4),
        np.geomspace(5.0, x_max, grid_size // 4)
    ]))
    # Normalize each row by w(x) = 1 + x^n so all coefficients are in [0, 1]
    w = 1.0 + x_grid**n
    V = np.vstack([(x_grid**k) / w for k in range(m)]).T  # (G, m)
    A_ub_list = [np.hstack([-V, np.ones((len(x_grid), 1))])]
    b_ub_list = [(x_grid**n) / w]

    if require_npp_le_zero:
        # N''(1) <= 0  <=>  sum_{k=2}^{n-3} k(k-1) a_k <= 2*mu*(n-1)*(n-2) - n*(n-1)
        npp_row = np.zeros(m + 1)
        for k in range(2, m):
            npp_row[k] = k * (k - 1)
        A_ub_list.append(npp_row[None, :])
        b_ub_list.append(np.array([2.0 * mu_val * (n - 1) * (n - 2) - n * (n - 1)]))

    A_ub = np.vstack(A_ub_list)
    b_ub = np.concatenate(b_ub_list)

    # Equality constraints:
    # sum a_k = 2*mu - 1
    # sum (n-1-k) a_k = 1
    A_eq = np.zeros((2, m + 1))
    A_eq[0, :m] = 1.0
    A_eq[1, :m] = np.array([n - 1 - k for k in range(m)], dtype=float)
    b_eq = np.array([2.0 * mu_val - 1.0, 1.0])

    c = np.zeros(m + 1)
    c[-1] = -1.0  # maximize t

    res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                           bounds=[(None, None)] * m + [(-1e3, 1e3)], method='highs')
    if not res.success:
        return None
    a = res.x[:m]
    t = res.x[-1]

    # Exact polynomial checks
    d_coeffs = np.zeros(n + 1)
    d_coeffs[n] = 1.0
    d_coeffs[:m] = a
    dp_coeffs = np.array([k * d_coeffs[k] for k in range(1, n + 1)])
    crit_roots = np.roots(dp_coeffs[::-1])
    real_pos = [r.real for r in crit_roots if abs(r.imag) < 1e-8 and r.real > 0]
    D_min_exact = min([np.polyval(d_coeffs[::-1], r) for r in [0.0] + real_pos])

    n_coeffs = np.zeros(n + 1)
    n_coeffs[n] = 1.0
    n_coeffs[n - 1] = -2.0 * mu_val
    n_coeffs[:m] = a
    N_pp_1 = n * (n - 1) - 2 * mu_val * (n - 1) * (n - 2) + sum(k * (k - 1) * a[k] for k in range(2, m))
    n_roots = np.roots(n_coeffs[::-1])
    pos_n_roots = sorted([r.real for r in n_roots if abs(r.imag) < 1e-5 and r.real > 0])
    outer_roots = [r for r in pos_n_roots if r > 1.001]
    return {
        'a': a, 't': t, 'D_min': D_min_exact, 'a_0': a[0],
        'N_pp_1': N_pp_1, 'outer_roots': outer_roots
    }

for n in [5, 6, 7, 8]:
    print(f"\n=== n = {n} (k = 0..{n-3}) ===")
    for mu in [0.65, 0.70, 0.75, 0.80, 0.90, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]:
        out = solve_lp_dpos(n, mu, require_npp_le_zero=False)
        if out is None:
            print(f"  mu={mu:4.2f}: LP failed")
            continue
        has_outer = len(out['outer_roots']) > 0
        print(f"  mu={mu:4.2f}: min_D={out['D_min']:+.5f}, a_0={out['a_0']:+.4f}, "
              f"N''(1)={out['N_pp_1']:+.4f}, r+={([round(r,3) for r in out['outer_roots']])}, "
              f"a={[round(x, 3) for x in out['a']]}")

print("\n--- 1C. Upper bound on M/l for D(x)>0 on [0,inf) (unconstrained AND with outer horizon N''(1)<=0) ---")
for n in [5, 6, 7, 8, 9, 10]:
    lo, hi = 0.55, 50.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        out = solve_lp_dpos(n, mid, require_npp_le_zero=False)
        if out is not None and out['D_min'] > 1e-6:
            lo = mid
        else:
            hi = mid
    mu_max_un = lo
    out_un = solve_lp_dpos(n, mu_max_un, require_npp_le_zero=False)

    # Also find valid interval with N''(1) <= 0 (outer horizon exists!)
    mus_test = np.linspace(0.51, max(3.0, mu_max_un + 0.5), 120)
    valid_with_outer = []
    for mu in mus_test:
        out = solve_lp_dpos(n, mu, require_npp_le_zero=True)
        if out is not None and out['D_min'] > 1e-5:
            valid_with_outer.append((mu, out['D_min'], out['a_0'], out['outer_roots']))
    print(f"n={n:2d}: D(x)>0 possible up to M/l = {mu_max_un:.5f} (a_0={out_un['a_0']:+.4f})")
    if valid_with_outer:
        print(f"      WITH r_+>1 (N''(1)<=0): VALID M/l in [{valid_with_outer[0][0]:.4f}, {valid_with_outer[-1][0]:.4f}] "
              f"(at max mu: min_D={valid_with_outer[-1][1]:.4f}, r+={[round(r,3) for r in valid_with_outer[-1][3]]})")
    else:
        print(f"      WITH r_+>1 (N''(1)<=0): NONE FOUND!")
