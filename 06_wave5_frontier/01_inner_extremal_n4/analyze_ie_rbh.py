import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar

# ==============================================================================
# 1. SYMBOLIC VERIFICATION OF CURVATURE & ENERGY CONDITIONS
# ==============================================================================
r, M, ell, alpha, rm, rp, rmin = sp.symbols('r M ell alpha r_m r_p r_min', positive=True, real=True)
F_sym = sp.Function('F')(r)

# For ds^2 = -F(r) dt^2 + F(r)^(-1) dr^2 + r^2 (dtheta^2 + sin^2(theta) dphi^2)
# Standard exact expressions (verified against Einstein/Riemann tensor):
K_sym = sp.diff(F_sym, r, 2)**2 + 4 * sp.diff(F_sym, r)**2 / r**2 + 4 * (1 - F_sym)**2 / r**4
rho_sym = (1 - F_sym - r * sp.diff(F_sym, r)) / (8 * sp.pi * r**2)
pr_sym = -rho_sym
pt_sym = (r * sp.diff(F_sym, r, 2) + 2 * sp.diff(F_sym, r)) / (16 * sp.pi * r)
nec_t_sym = sp.simplify(rho_sym + pt_sym)
print("=== General Symbolic Formulas ===")
print("K(r)      =", K_sym)
print("8pi rho   =", sp.simplify(8 * sp.pi * rho_sym))
print("8pi (rho+pr) =", sp.simplify(8 * sp.pi * (rho_sym + pr_sym)))
print("8pi (rho+pt) =", sp.simplify(8 * sp.pi * nec_t_sym))

# Verify ansatz (a2): n=3 cubic rational F_3(r) = 1 - 2 M r^2 / (r^3 + a2 r^2 + a1 r + a0)
a0, a1, a2 = sp.symbols('a0 a1 a2', real=True)
F3 = 1 - 2 * M * r**2 / (r**3 + a2 * r**2 + a1 * r + a0)
num3 = sp.simplify(sp.numer(sp.together(F3)))
print("\n=== Ansatz (a2): n=3 Cubic Rational Numerator ===")
print("Numerator of F3(r):", num3)
sol_a = sp.solve([
    num3.subs(r, rm),
    sp.diff(num3, r).subs(r, rm),
    sp.diff(num3, r, 2).subs(r, rm)
], [a0, a1, a2])
print("Triple root at r=r_m forces:", sol_a)
print("-> Resulting F3(r) =", sp.simplify(F3.subs(sol_a)), " (NO outer horizon r_+ != r_-!)")

# Verify Ansatz (a): Carballo-Rubio et al. (2022) n=4 inner-extremal rational metric
# P3(r) = 2 M r^3 + c2 r^2, with c2 = r_m^3 r_p / ell^2 for de Sitter core F(r) = 1 - r^2/ell^2 + O(r^3)
c2 = rm**3 * rp / ell**2
P3_cr = 2 * M * r**3 + c2 * r**2
Q4_cr = (r - rm)**3 * (r - rp) + P3_cr
F_cr_sym = sp.simplify((r - rm)**3 * (r - rp) / Q4_cr)
print("\n=== Ansatz (a): Carballo-Rubio n=4 Inner-Extremal Metric ===")
print("Series at r=0:", sp.series(F_cr_sym, r, 0, 4))
print("Series at r=inf:", sp.series(F_cr_sym, r, sp.oo, 3))
print("F_cr(r_m) =", sp.simplify(F_cr_sym.subs(r, rm)))
print("F_cr'(r_m) =", sp.simplify(sp.diff(F_cr_sym, r).subs(r, rm)))
print("F_cr''(r_m) =", sp.simplify(sp.diff(F_cr_sym, r, 2).subs(r, rm)))
print("F_cr'''(r_m) =", sp.simplify(sp.diff(F_cr_sym, r, 3).subs(r, rm)))

# Verify Ansatz (b): Bouncing Inner-Extremal Hybrid Metric
# P3(r) = 2 M r^2 (r - r_min)
P3_b = 2 * M * r**2 * (r - rmin)
Q4_b = (r - rm)**3 * (r - rp) + P3_b
F_b_sym = sp.simplify((r - rm)**3 * (r - rp) / Q4_b)
print("\n=== Ansatz (b): Bouncing Inner-Extremal Hybrid Metric ===")
print("Series at r=0:", sp.series(F_b_sym, r, 0, 4))
print("Series at r=inf:", sp.series(F_b_sym, r, sp.oo, 3))
print("F_b(r_min) =", sp.simplify(F_b_sym.subs(r, rmin)))
print("F_b(r_m) =", sp.simplify(F_b_sym.subs(r, rm)))
print("F_b'(r_m) =", sp.simplify(sp.diff(F_b_sym, r).subs(r, rm)))
print("F_b''(r_m) =", sp.simplify(sp.diff(F_b_sym, r, 2).subs(r, rm)))
print("F_b'''(r_m) =", sp.simplify(sp.diff(F_b_sym, r, 3).subs(r, rm)))

# Check K(0) symbolically for both
print("\nK_cr(0) =", sp.simplify(sp.limit(
    sp.diff(F_cr_sym, r, 2)**2 + 4 * sp.diff(F_cr_sym, r)**2 / r**2 + 4 * (1 - F_cr_sym)**2 / r**4,
    r, 0)))
print("K_b(0)  =", sp.simplify(sp.limit(
    sp.diff(F_b_sym, r, 2)**2 + 4 * sp.diff(F_b_sym, r)**2 / r**2 + 4 * (1 - F_b_sym)**2 / r**4,
    r, 0)))
