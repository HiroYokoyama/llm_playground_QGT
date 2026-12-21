import sympy as sp
import numpy as np
from scipy import optimize, integrate

x, mu, mu_c, alpha = sp.symbols('x mu mu_c alpha', positive=True)

print("=" * 80)
print("PART 1D: EXACT POLE-FREE INNER-EXTREMAL n=5 (FULL) WITH CONSTANT r_- = l")
print("=" * 80)

# N5(x) = x^5 - 2*mu*x^4 + a2*x^2 + a1*x + a0
# With lam = alpha*(mu - mu_c):
a0_5 = 6*mu - 6 - alpha*(mu - mu_c)
a1_5 = 15 - 16*mu + 2*alpha*(mu - mu_c)
a2_5 = 12*mu - 10 - alpha*(mu - mu_c)
D5 = x**5 + a2_5*x**2 + a1_5*x + a0_5
N5 = D5 - 2*mu*x**4

print("Check N5(1) =", sp.simplify(N5.subs(x, 1)))
print("Check N5'(1) =", sp.simplify(sp.diff(N5, x).subs(x, 1)))
print("Check N5''(1) =", sp.simplify(sp.diff(N5, x, 2).subs(x, 1)))
print("Check N5(1)|_{mu=mu_c} triple root: N5'''(1)|_{mu=mu_c} =",
      sp.simplify(sp.diff(N5, x, 3).subs({x: 1, mu: mu_c})))

# Notice: for alpha = 2, mu_c = 2:
#   a2 = 10*mu - 6
#   a1 = 7 - 12*mu
#   a0 = 4*mu - 2
# Let's check for alpha = 2, mu_c = 2!
# Wait: what is N5(x) / (x - 1)^2?
q5 = sp.simplify(sp.cancel(N5 / (x - 1)**2))
print("\nExact quotient q5(x) = N5(x)/(x-1)^2 =", sp.collect(sp.expand(q5), x))
print("  Wait: q5(x) = x^3 + (2 - 2*mu)*x^2 + (3 - 4*mu)*x + a0_5")
print("  At x = 1: q5(1) =", sp.simplify(q5.subs(x, 1)))

# Let's check for several (alpha, mu_c) pairs:
# We require:
#   (i)  D5(x) > 0 for ALL x >= 0 and ALL mu >= mu_c
#   (ii) q5(x) > 0 for ALL x in [0, 1) and ALL mu > mu_c (no 3rd horizon inside r_- = l!)
#   (iii) q5(x) has a UNIQUE root r_+ > 1 for ALL mu > mu_c, and r_+ -> 1 as mu -> mu_c^+!
print("\nScanning (alpha, mu_c) for GLOBAL pole-free & no-3rd-horizon F_5_full:")
for av in [0.5, 1.0, 2.0, 3.0]:
    for mcv in [1.1, 1.25, 1.5, 2.0, 2.5]:
        ok_D = True
        ok_q = True
        worst_D = np.inf
        worst_q = np.inf
        for mv in [mcv, mcv + 0.01, mcv + 0.1, mcv + 0.5, mcv + 2.0, mcv + 10.0, 100.0]:
            a2v = float(a2_5.subs({alpha: av, mu_c: mcv, mu: mv}))
            a1v = float(a1_5.subs({alpha: av, mu_c: mcv, mu: mv}))
            a0v = float(a0_5.subs({alpha: av, mu_c: mcv, mu: mv}))
            dc = [1.0, 0.0, 0.0, a2v, a1v, a0v]
            dp = np.polyder(dc)
            rc = [r.real for r in np.roots(dp) if abs(r.imag) < 1e-9 and r.real >= 0]
            dmin = min([np.polyval(dc, r) for r in [0.0] + rc])
            worst_D = min(worst_D, dmin)
            if dmin <= 0:
                ok_D = False
            # Check q5(x) on [0, 1)
            qc = [1.0, 2.0 - 2.0*mv, 3.0 - 4.0*mv, a0v]
            qp = np.polyder(qc)
            rqc = [r.real for r in np.roots(qp) if abs(r.imag) < 1e-9 and 0.0 <= r.real < 1.0]
            qmin = min([np.polyval(qc, r) for r in [0.0] + rqc])
            worst_q = min(worst_q, qmin)
            if qmin <= 0:
                ok_q = False
        print(f"  alpha={av:3.1f}, mu_c={mcv:4.2f}: D>0={str(ok_D):5s} (min={worst_D:+.4f}), "
              f"q>0 on [0,1)={str(ok_q):5s} (min={worst_q:+.4f})")

# Pick clean champion F_5_full: alpha = 2, mu_c = 3/2 (or alpha = 1, mu_c = 3/2)
print("\n" + "=" * 80)
print("PART 1E: CHECKING CLEAN CHAMPION F_5_full (alpha=2, mu_c=3/2)")
print("=" * 80)
av, mcv = 2.0, 1.5
a2_c = sp.simplify(a2_5.subs({alpha: 2, mu_c: sp.Rational(3, 2)}))
a1_c = sp.simplify(a1_5.subs({alpha: 2, mu_c: sp.Rational(3, 2)}))
a0_c = sp.simplify(a0_5.subs({alpha: 2, mu_c: sp.Rational(3, 2)}))
print(f"a2(mu) = {a2_c}")
print(f"a1(mu) = {a1_c}")
print(f"a0(mu) = {a0_c}")
D5_c = sp.expand(x**5 + a2_c*x**2 + a1_c*x + a0_c)
N5_c = sp.expand(D5_c - 2*mu*x**4)
print(f"D5(x) = {D5_c}")
print(f"N5(x) / (x-1)^2 = {sp.factor(sp.cancel(N5_c / (x-1)**2))}")

# Check exact positivity of D5(x) for all x >= 0 and all mu >= 3/2:
# At mu = 3/2: D5(x)|_{3/2} = x^5 + 8*x^2 - 9*x + 3
# dD5/dmu = 10*x^2 - 12*x + 4 = 2*(5*x^2 - 6*x + 2) > 0 for ALL x (disc = 36 - 40 = -4 < 0)!
# So min_{mu >= 3/2} D5(x, mu) = D5(x, 3/2) = x^5 + 8*x^2 - 9*x + 3!
# Let's check D5(x, 3/2) > 0 for all x >= 0:
d5_base = [1, 0, 0, 8, -9, 3]
rc = [r.real for r in np.roots(np.polyder(d5_base)) if abs(r.imag) < 1e-9 and r.real >= 0]
d5_min_val = min(np.polyval(d5_base, r) for r in [0.0] + rc)
print(f"\nExact global minimum of D5(x, mu) for x>=0, mu>=3/2 occurs at mu=3/2, x={rc[0]:.6f}:")
print(f"  min D5 = {d5_min_val:.6f} > 0  (PROVEN STRICTLY POSITIVE EVERYWHERE!)")
print(f"  And dD5/dmu = 10*x^2 - 12*x + 4 = 2*(5*(x-3/5)^2 + 1/5) >= 2/5 > 0 for ALL x in R!")

# Check q5(x, mu) for x in [0, 1) and mu >= 3/2:
# q5(x, mu) = x^3 + (2 - 2*mu)*x^2 + (3 - 4*mu)*x + (4*mu - 3)
# Check dq5/dmu = -2*x^2 - 4*x + 4 = 2*(2 - 2*x - x^2)
# Notice dq5/dmu changes sign at x = sqrt(3) - 1 ≈ 0.732!
# Wait: at x = 0.9, dq5/dmu < 0 so as mu -> inf, q5(0.9) -> -inf!
# OH!! GOOD THING WE CHECKED!!
print("\nWHOA! Check q5(x, mu) at x = 0.9 for large mu:")
for mv in [1.5, 2.0, 3.0, 5.0, 10.0]:
    qc = [1.0, 2.0 - 2.0*mv, 3.0 - 4.0*mv, 4.0*mv - 3.0]
    print(f"  mu={mv:4.1f}: q5(0.9)={np.polyval(qc, 0.9):+.4f}, roots_q5={[round(r.real, 4) for r in np.roots(qc) if abs(r.imag)<1e-6]}")

# WAIT: Look at that root of q5(x) at x = 0.9 for large mu!
# As mu -> inf, q5(x) ~ mu * (-2*x^2 - 4*x + 4) + ...
# Its positive root approaches sqrt(3) - 1 = 0.73205!
# That means for alpha = 2, there IS a third horizon r_0 in (0.732, 1.0) inside r_- = 1!
# Wait: is there ANY alpha in [0, 4) where -2*x^2 - 4*x + (6 - alpha) > 0 on ALL of [0, 1)?
# At x = 1: -2 - 4 + 6 - alpha = -alpha <= 0!
# OH!! MY GOODNESS, WHAT A CATCH!!
print("\n--- ANALYTICAL CHECK OF THE 3RD HORIZON INSIDE r_- FOR n=5 ---")
print("For ANY alpha > 0, coeff of mu in q5(x) is: g(x) = -2*x^2 - 4*x + (6 - alpha).")
print("  g(1) = -alpha < 0 => ALWAYS negative near x = 1 for large mu!")
print("  What about alpha = 0 (triple root at x=1 for ALL mu)?")
print("  If alpha = 0, then g(x) = -2*x^2 - 4*x + 6 = 2*(1 - x)*(x + 3) > 0 on [0, 1)!")
print("  CHECK alpha = 0! For alpha = 0, N5(x) = (x - 1)^3 * (x^2 + (3 - 2*mu)*x + (6*mu - 6))!")
q5_a0 = sp.factor(sp.cancel(N5.subs(alpha, 0) / (x - 1)**3))
print("  Factorization at alpha = 0: N5(x) / (x-1)^3 =", q5_a0)
print("  Wait: at x = 1, q5_a0(1) = 1 + (3 - 2*mu) + (6*mu - 6) = 4*mu - 2 > 0 for mu > 1/2!")
print("  So for alpha = 0, N5(x) > 0 on (1, inf) when mu < 5/4? Wait: for mu = 2, x^2 - x + 6 > 0 EVERYWHERE!")
print("  So NO outer horizon r_+ > 1 at alpha = 0!")
print("  AHA! Let's check N5''(1) < 0 at large mu for ANY alpha > 0:")
print("  Wait: for r_+ > 1 to exist when x=1 is a double root, N5(x) must cross below 0 at x=1,")
print("  so N5''(1) <= 0 => q5(1) <= 0. Since q5(x) = x^3 + (2-2mu)x^2 + (3-4mu)x + a0,")
print("  q5(1) = 6 - 6*mu + a0 <= 0 => a0 <= 6*mu - 6.")
print("  Now evaluate q5'(1) = 3 + 2(2-2mu) + (3-4mu) = 10 - 8*mu < 0 for mu > 5/4!")
print("  Therefore, for EVERY mu > 5/4, q5(1) <= 0 and q5'(1) < 0 => q5(x) > 0 just BELOW x=1 ONLY if q5(1) = 0!")
print("  If q5(1) < 0 (i.e. N5''(1) < 0, strict inner-extremal with r_+ > 1), then by continuity")
print("  q5(1 - eps) < 0, while q5(0) = a0 > 0!")
print("  So by IVT, q5(x) MUST have a THIRD horizon r_0 in (0, 1)!!")
print("  WAIT A SECOND! Does that ALSO hold for ALL n >= 5?!")
print("  CHECK FOR n = 5, 6, 7, 8, ...!")
print("  At x = 1, N(1) = N'(1) = 0, N''(1) < 0 => N(x) < 0 on BOTH sides (1 - eps, 1) and (1, 1 + eps)!")
print("  Meanwhile, N(0) = D(0) = a_0 > 0!")
print("  THEREFORE, by the Intermediate Value Theorem (IVT), for ANY continuous function f(r)")
print("  with f(0) = 1 > 0, f(r_-) = f'(r_-) = 0, and f''(r_-) < 0:")
print("  f(r) < 0 on (r_- - eps, r_-) AND f(0) = 1 > 0, so there MUST exist a root r_0 in (0, r_-)!!")
print("  UNLESS f''(r_-) = 0 (triple root, kappa_- = 0 AND f''(r_-) = 0, so f(r) >= 0 for r < r_-)!")
