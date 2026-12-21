import sympy as sp
import numpy as np
from scipy import optimize, integrate

x, mu, lam = sp.symbols('x mu lam', positive=True)
a0, a1, a2, a3, a4 = sp.symbols('a0 a1 a2 a3 a4', real=True)

print("=" * 80)
print("SYMBOLIC ANALYSIS: POLE-FREE INNER-EXTREMAL n=5 (with a1) AND n=6 (F_6)")
print("=" * 80)

# --- 1. Full n = 5 ansatz: D_5(x) = x^5 + a2*x^2 + a1*x + a0 ---
print("\n--- 1. Full n=5: D_5(x) = x^5 + a2*x^2 + a1*x + a0 ---")
D5 = x**5 + a2*x**2 + a1*x + a0
N5 = D5 - 2*mu*x**4
sol5 = sp.solve([N5.subs(x, 1), sp.diff(N5, x).subs(x, 1)], [a0, a1])
print("Inner-extremal solution (a0, a1 in terms of mu, a2):", sol5)
N5_sub = sp.expand(N5.subs(sol5))
N5_pp_1 = sp.simplify(sp.diff(N5_sub, x, 2).subs(x, 1))
print("N5''(1) =", N5_pp_1)

# Substitute a2 = 12*mu - 10 - lam  (so N5''(1) = -2*lam < 0 when lam > 0)
sol5_lam = {k: sp.simplify(v.subs(a2, 12*mu - 10 - lam)) for k, v in sol5.items()}
sol5_lam[a2] = 12*mu - 10 - lam
print("With a2 = 12*mu - 10 - lam (so N5''(1) = -2*lam):")
for k, v in sol5_lam.items():
    print(f"  {k} = {v}")

D5_lam = sp.collect(sp.expand(D5.subs(sol5_lam)), [mu, lam])
print("D5(x) =", D5_lam)
# Check the quadratic factor Q(x) = 6*x^2 - 8*x + 3
print("Coefficient of 2*mu: 6*x^2 - 8*x + 3, min at x=2/3 is",
      sp.simplify((6*x**2 - 8*x + 3).subs(x, sp.Rational(2, 3))))
print("Wait: D5(x) = x^5 - 10x^2 + 15x - 6 + 2*mu*(6x^2 - 8x + 3) - lam*(x-1)^2")
base5 = x**5 - 10*x**2 + 15*x - 6
print("Check identity:", sp.simplify(D5_lam - (base5 + 2*mu*(6*x**2 - 8*x + 3) - lam*(x-1)**2)))

# Check the minimum of D5(x) for x >= 0 when lam = 0 as a function of mu!
print("\nFor lam = 0 (triple root at x=1, N''(1)=0), check min_{x>=0} D5(x) vs mu:")
for mv in [1.0, 1.1, 1.2, 1.25, 1.3, 1.5, 1.75, 2.0, 3.0, 5.0]:
    coeffs = [1, 0, 0, 12*mv - 10, 15 - 16*mv, 6*mv - 6]
    # Find min on x >= 0
    dp = np.polyder(coeffs)
    roots = [r.real for r in np.roots(dp) if abs(r.imag) < 1e-9 and r.real >= 0]
    vals = [np.polyval(coeffs, r) for r in [0.0] + roots]
    dmin = min(vals)
    # Check outer roots of N5(x)
    ncoeffs = [1, -2*mv, 0, 12*mv - 10, 15 - 16*mv, 6*mv - 6]
    nroots = sorted([r.real for r in np.roots(ncoeffs) if abs(r.imag) < 1e-6 and r.real > 0])
    print(f"  mu={mv:4.2f}: a0={6*mv-6:+.3f}, min_D5={dmin:+.5f}, roots_N5={[round(r,4) for r in nroots]}")

# Check if we take a FIXED lam > 0 (e.g. lam = 2*(mu - mu_crit) or lam = const*mu)
# Wait: for a PHYSICAL BH family, the metric parameters (a0, a1, a2) depend on M, and we want:
#   - r_- = l fixed, f(l) = f'(l) = 0 for ALL M >= M_crit
#   - At M = M_crit: r_+ = r_- = l (triple root, f''(l) = 0)
#   - For M > M_crit: r_+ > l (simple outer horizon), f(r) < 0 for l < r < r_+, f(r) > 0 for r > r_+ and 0 <= r < l!
#   - D(r) > 0 for ALL r >= 0 and ALL M >= M_crit!
# OH! Let's check N5(x) for x in [0, 1) when lam = 2*(mu - mu_crit):
print("\n--- Testing n=5 LINEAR family with lam = 2*s*(mu - mu_crit) ---")
# Notice: if a_k = alpha_k * mu + beta_k, then D5(x) = x^5 + mu*P(x) + Q(x)
# For N5(x) = D5(x) - 2*mu*x^4 = (x^5 + Q(x)) + mu*(P(x) - 2*x^4)
# We want at x=1: (x-1)^2 divides N5(x) identically in mu!
# Even simpler: N5(x) = (x - 1)^2 * (x^3 + b2*x^2 + b1*x + b0)
# where b2, b1, b0 depend linearly on mu!
# Compare coeff of x^4: b2 - 2 = -2*mu  =>  b2 = 2 - 2*mu
# Compare coeff of x^3: b1 - 2*b2 + 1 = 0  =>  b1 = 2*b2 - 1 = 3 - 4*mu
# Wait: that uniquely determines b2, b1 in terms of mu, leaving ONLY b0 free!
b0, b1, b2 = sp.symbols('b0 b1 b2', real=True)
N5_fact = sp.expand((x - 1)**2 * (x**3 + b2*x**2 + b1*x + b0))
print("Exact factorization N5(x) = (x-1)^2 (x^3 + b2 x^2 + b1 x + b0):")
print("  b2 = 2 - 2*mu")
print("  b1 = 3 - 4*mu")
print("  b0 = a0 (completely free!)")
# Let's verify this!
N5_f = sp.expand((x - 1)**2 * (x**3 + (2 - 2*mu)*x**2 + (3 - 4*mu)*x + a0))
print("Check coeffs of x^5, x^4, x^3:",
      [N5_f.coeff(x, k) for k in [5, 4, 3]])
# So the triple root at x=1 happens when q(1) = 1 + b2 + b1 + b0 = 0
# i.e. 1 + (2 - 2*mu) + (3 - 4*mu) + a0 = 0  =>  a0 = 6*mu - 6!
# And if we write a0(mu) = c*(mu - mu_0) or CONSTANT a0 = A0:
# WAIT A SECOND!
# CHECK IF a0 CAN BE A **CONSTANT** (independent of M)!!
# If a0 = A0 (constant > 0):
#   q(x) = x^3 + (2 - 2*mu) x^2 + (3 - 4*mu) x + A0
#   q(1) = 6 - 6*mu + A0 = 0  =>  mu_crit = 1 + A0/6 > 1!
#   For mu > mu_crit: q(1) < 0, and q(x) -> +inf as x -> inf, so there is a unique r_+ > 1!
#   AND WHAT ABOUT D5(x) = N5(x) + 2*mu*x^4?
#   Check D5(x) for fixed A0 > 0 and mu >= mu_crit!
print("\n--- BREAKTHROUGH CHECK: Can a0 = A0 > 0 be CONSTANT for n=5?! ---")
for A0 in [0.5, 1.0, 2.0, 4.0, 6.0, 10.0]:
    mu_c = 1.0 + A0 / 6.0
    print(f"\nA0 = {A0}, mu_crit = {mu_c:.4f}:")
    for mv in [mu_c, mu_c * 1.1, mu_c * 1.5, mu_c * 2.0, mu_c * 5.0]:
        N_poly = sp.Poly(N5_f.subs(a0, A0).subs(mu, mv), x)
        D_poly = N_poly + sp.Poly(2*mv*x**4, x)
        d_c = [float(c) for c in D_poly.all_coeffs()]
        n_c = [float(c) for c in N_poly.all_coeffs()]
        dp = np.polyder(d_c)
        r_crit = [r.real for r in np.roots(dp) if abs(r.imag) < 1e-9 and r.real >= 0]
        d_min = min([np.polyval(d_c, r) for r in [0.0] + r_crit])
        d_argmin = ([0.0] + r_crit)[int(np.argmin([np.polyval(d_c, r) for r in [0.0] + r_crit]))]
        n_roots = sorted([r.real for r in np.roots(n_c) if abs(r.imag) < 1e-5 and r.real > 0])
        print(f"  mu={mv:6.3f}: min_D={d_min:+.5f} at x={d_argmin:.3f}, r_roots={[round(r,4) for r in n_roots]}")
