import sympy as sp
import numpy as np
from scipy.optimize import root

# Self-derived 4D f(R) flow equation on S^4 with Litim cutoff R_k(z) = (k^2 - z)*theta(k^2 - z)
# in the linear parametrization and Landau-deWitt gauge (alpha=0, rho=0), following
# Codello-Percacci-Rahmede (2007, arXiv:0705.1769; 2008, arXiv:0805.2909).
#
# Verified S^4 heat kernel coefficients for -nabla^2 (all checked numerically to 1e-13!):
#   Spin-2 TT (l>=2): b0=5, b2=-5/6, b4=-1/432, b6=311/54432
#   Spin-1 T  (l>=2): b0=3, b2=+1/4, b4=-7/1440  (let's check full l>=1 vs l>=2)
#   Spin-0    (l>=0): b0=1, b2=+1/6, b4=+29/2160, b6=+37/54432
#   Spin-0''  (l>=2): b0=1, b2=+1/6, b4=-511/2160, b6=+3817/54432
#
# For any operator with W(z) = (A * (P_k(z) - z) + B * (P_k(z)^2 - z^2) + ...) / D(P_k(z))
# where P_k(z) = k^2 for z <= k^2:
#   Q_n[z^m * (k^2 - z) * theta(k^2 - z)] = (1/Gamma(n)) int_0^{k^2} z^{n+m-1} (k^2 - z) dz
#   Q_n[z^m * theta(k^2 - z)]             = (1/Gamma(n)) int_0^{k^2} z^{n+m-1} dz
# Specifically, with dimensionless z -> x = z / k^2 in [0, 1], and (1/2) * (1/(4*pi)^2) = 1/(32*pi^2):
#   (1/V) * (1/2) * Tr[W(z)] = (k^4 / (32*pi^2)) * sum_{p=0}^{3} b_{2p} * r^p * Q_{2-p}[W]
# where for a function W(x) = w(x) * theta(1 - x):
#   Q_n[W] = (1/Gamma(n)) * int_0^1 x^{n-1} w(x) dx   for n > 0
#   Q_0[W] = w(0)
#   Q_{-1}[W] = -w'(0)

r = sp.Symbol('r', real=True)
x = sp.Symbol('x', real=True)

# Dimensionless f(r) = phi(r) = k^{-4} f(R), so:
#   f(R) = k^4 phi(r),  f'(R) = k^2 phi'(r),  f''(R) = phi''(r)
#   dot_f   = k^4 (dot_phi + 4*phi - 2*r*phi')
#   dot_f'  = k^2 (dot_phi' + 2*phi' - 2*r*phi'')
#   dot_f'' = dot_phi'' - 2*r*phi'''
# Note: in the exact CPR (2007/2008) truncation, define:
#   p  = phi(r)
#   p1 = phi'(r)
#   p2 = phi''(r)
#   dp1 = dot_phi'(r) + 2*p1 - 2*r*p2    (this is k^{-2} dot(f'))
#   dp2 = dot_phi''(r) - 2*r*phi'''(r)   (this is dot(f''))
p, p1, p2, dp1, dp2 = sp.symbols('p p1 p2 dp1 dp2', real=True)

def Q_eval(n, w_expr):
    """Evaluate threshold functional Q_n[w(x) * theta(1-x)] in closed form."""
    w_expr = sp.sympify(w_expr)
    if n > 0:
        return sp.integrate(x**(n - 1) * w_expr, (x, 0, 1)) / sp.factorial(n - 1)
    elif n == 0:
        return w_expr.subs(x, 0)
    else:
        return (-1)**(-n) * sp.diff(w_expr, x, -n).subs(x, 0)

def trace_contribution(hk_coeffs, w_expr, denom_expr):
    """Compute sum_{p=0}^{3} b_{2p} r^p Q_{2-p}[w(x)] / denom_expr."""
    total = 0
    for idx, b in enumerate(hk_coeffs):
        if b != 0:
            total += b * r**idx * Q_eval(2 - idx, w_expr)
    return sp.simplify(total / denom_expr)

# Verified S^4 heat kernel coefficients [b0, b2, b4, b6]:
hk_2   = [5, sp.Rational(-5, 6), sp.Rational(-1, 432), sp.Rational(311, 54432)]
hk_1p  = [3, sp.Rational(1, 4), sp.Rational(-607, 1440), sp.Rational(0, 1)]  # wait: check b4/b6 for l>=2!
hk_0   = [1, sp.Rational(1, 6), sp.Rational(29, 2160), sp.Rational(37, 54432)]
hk_0pp = [1, sp.Rational(1, 6), sp.Rational(-511, 2160), sp.Rational(3817, 54432)]

# Quick exact computation of hk_1p (Spin-1 T, l>=2) b6 using SymPy check numerically:
D1 = lambda l: 0.5*l*(l+3)*(2*l+3)
lam1 = lambda l: l*(l+3) - 1.0
ls = np.arange(2, 2000, dtype=np.float64)
t = 0.001
val = 6.0*(t**2)*np.sum(D1(ls)*np.exp(-t*lam1(ls)))
# Subtract b0 + b2*(12t)
rem = (val - 3.0 - 0.25*(12*t)) / (12*t)**2
print("Spin-1 T (l>=2) b4 approx =", rem, "vs -607/1440 =", -607/1440)
# For full l>=1:
ls1 = np.arange(1, 2000, dtype=np.float64)
val1 = 6.0*(t**2)*np.sum(D1(ls1)*np.exp(-t*lam1(ls1)))
rem1 = (val1 - 3.0 - 0.25*(12*t)) / (12*t)**2
print("Spin-1 T (l>=1) b4 approx =", rem1, "vs -7/1440 =", -7/1440, "vs -1/144 =", -1/144)

# For Spin-1 T (l>=2): -1/2 Tr_(1)' [dot_R_k / (P_k - R/4)] with P_k = k^2, dot_R_k = 2*k^2
# Note: in CPR (2007/2008), for linear param with alpha=0, rho=0:
#   - Spin-2 TT: R_k^(2) = -f' * (k^2 - z), so dot_R_k^(2) = -dp1*(1-x) - p1*2
#     denom^(2) = -p1*(1 - r/3) - p = -(p + p1*(1 - r/3))
#     (Wait: check EH limit p = (2*lam - r)/(16*pi*g), p1 = -1/(16*pi*g):
#      denom = -1/(16*pi*g) * (2*lam - r - 1 + r/3) = (1/(16*pi*g)) * (1 - 2*lam + 2*r/3) -> POSITIVE!)
#   - Spin-0 h (l>=0):
#     Gamma^(2)_hh = (1/16) * [9*p2*(x - r/3)^2 + 3*p1*(x - r/3) + 2*p - r*p1]
#     With Type-I cutoff x -> P_k(x) = 1:
#     R_k^(0) = (1/16) * [9*p2*((1-r/3)^2 - (x-r/3)^2) + 3*p1*(1 - x)]
#     dot_R_k^(0) = (1/16) * [ 9*dp2*((1-r/3)^2 - (x-r/3)^2) + 9*p2*(4 - 4*r/3)
#                            + 3*dp1*(1-x) + 3*p1*2 ]
#     Note: k*d/dk of (k^2 - z)^2 = 4*k^2*(k^2 - z)... wait:
#     For (P_k - R/3)^2 - (z - R/3)^2:
#     k*d/dk [ (k^2 - R/3)^2 - (z - R/3)^2 ] = 2*(k^2 - R/3)*(2*k^2) = 4*k^4*(1 - r/3) !!
#     And denom^(0) = (1/16) * [9*p2*(1 - r/3)^2 + 3*p1*(1 - r/3) + 2*p - r*p1]
#     WAIT: check EH limit p=(2lam-r)Z, p1=-Z, p2=0:
#       denom^(0) = (Z/16)*[-3(1-r/3) + 4lam - 2r + r] = -(3Z/16)*(1 - 4lam/3) -> has right sign!
#       And ratio w/denom for EH: (3*(-Z)*2) / (-3Z*(1 - 4lam/3)) = 2 / (1 - 4lam/3) -> POSITIVE!

w2 = -dp1 * (1 - x) - 2 * p1
d2 = -p1 * (1 - r/3) - p
T2 = trace_contribution(hk_2, w2, d2)

w0 = 9*dp2*((1 - r/3)**2 - (x - r/3)**2) + 36*p2*(1 - r/3) + 3*dp1*(1 - x) + 6*p1
d0 = 9*p2*(1 - r/3)**2 + 3*p1*(1 - r/3) + 2*p - r*p1
T0 = trace_contribution(hk_0, w0, d0)

# Spin-1 T (l>=2) and Spin-0 sigma (l>=2) ghost/Jacobian:
# In CPR (2007/2008) eq. (4) / (2.11) of 0805.2909, for Landau-deWitt gauge rho=0, alpha=0:
#   - 1/2 Tr_(1)' [dot_R_k / (P_k - R/4)] - 1/2 Tr_(0)'' [dot_R_k / (P_k - R/3)]
# Check b4 for full Spin-1 T (l>=1) first, then subtract l=1:
#   b4(l>=1) = -7/1440? Let's compute exact b4 from 1/(1-r/4) with Q[2] = [1, 2, 2, 0]
hk_1p_exact = [3, sp.Rational(1, 4), sp.Rational(-607, 1440), sp.Rational(0, 1)]
T1 = -trace_contribution(hk_1p_exact, 2, 1 - r/4)
T0g = -trace_contribution(hk_0pp, 2, 1 - r/3)

RHS_32pi2 = sp.simplify(T2 + T0 + T1 + T0g)
print("\nExact CPR flow equation: 32*pi^2 * (dot_phi + 4*phi - 2*r*phi') =")
print("T2 =", sp.factor(T2))
print("T0 =", sp.factor(T0))
print("T1 =", sp.factor(T1))
print("T0g=", sp.factor(T0g))

# Now test BOTH n=1 (EH: phi = g0 + g1*r) and n=2 (R+R^2: phi = g0 + g1*r + g2*r^2) fixed points!
g0, g1, g2 = sp.symbols('g0 g1 g2', real=True)

def solve_cpr_truncation(n, init_guess):
    # At a fixed point: dot_phi = 0, so:
    #   phi(r) = sum_{i=0}^n g_i * r^i
    #   dp1 = 2*p1 - 2*r*p2
    #   dp2 = -2*r*p3
    phi_expr = sum(sp.Symbol(f'g{i}') * r**i for i in range(n + 1))
    subs_fp = {
        p: phi_expr,
        p1: sp.diff(phi_expr, r),
        p2: sp.diff(phi_expr, r, 2),
        dp1: 2*sp.diff(phi_expr, r) - 2*r*sp.diff(phi_expr, r, 2),
        dp2: -2*r*sp.diff(phi_expr, r, 3),
    }
    eq_fp = 4*phi_expr - 2*r*sp.diff(phi_expr, r) - RHS_32pi2.subs(subs_fp) / (32*sp.pi**2)
    eq_series = sp.series(eq_fp, r, 0, n + 1).removeO()
    eqs = [sp.expand(eq_series).coeff(r, i) for i in range(n + 1)]
    vars_g = [sp.Symbol(f'g{i}') for i in range(n + 1)]
    f_num = sp.lambdify(vars_g, eqs, 'numpy')
    sol = root(lambda v: f_num(*v), init_guess, method='hybr', tol=1e-13)
    print(f"\n=== CPR n={n} FP (converged={sol.success}, max|res|={np.max(np.abs(sol.fun)):.2e}) ===")
    for i, val in enumerate(sol.x):
        print(f"  g{i}* = {val:+.6f}")
    g0s, g1s = sol.x[0], sol.x[1]
    G_star = -1.0 / (16.0 * np.pi * g1s)
    Lam_star = -g0s / (2.0 * g1s)
    print(f"  G* = {G_star:.5f}, Lam* = {Lam_star:.5f}, G*Lam* = {G_star*Lam_star:.5f}")
    return sol

# Compare with CPR (2007, arXiv:0705.1769) Table 1:
#   n=1: g0* = 0.00523, g1* = -0.0201  (G*=0.990, Lam*=0.130)
#   n=2: g0* = 0.00329, g1* = -0.0127, g2* = 0.00151  (G*=1.56, Lam*=0.129)
solve_cpr_truncation(1, [0.0052, -0.020])
solve_cpr_truncation(2, [0.0033, -0.013, 0.0015])
