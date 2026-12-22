import mpmath as mp
from fractions import Fraction
import numpy as np

# Verify the exact integration-by-parts identities for K_4(xi) = exp(-xi) * (1 - 9 xi + 8 xi^2 - 4/3 xi^3)
def K4(xi):
    return mp.exp(-xi) * (1 - 9*xi + 8*xi**2 - mp.mpf(4)/3 * xi**3)

mp.mp.dps = 30
J0 = mp.quad(lambda x: x * K4(x), [0, mp.inf])
J1 = mp.quad(lambda x: x**2 * mp.diff(K4, x), [0, mp.inf])
J2 = mp.quad(lambda x: x**3 * mp.diff(K4, x, 2), [0, mp.inf])
print("=== Exact xi_0-integrals for O(tau^4) BD4 action ===")
print(f"J0 = int xi K4(xi) dxi       = {mp.nstr(J0, 15)} (exact -1)")
print(f"J1 = int xi^2 K4'(xi) dxi    = {mp.nstr(J1, 15)} (exact +2 = -2 J0)")
print(f"J2 = int xi^3 K4''(xi) dxi   = {mp.nstr(J2, 15)} (exact -6 = +6 J0)")

# Also check O(tau^2) integral (n = 1/2):
M_half = mp.quad(lambda x: mp.sqrt(x) * K4(x), [0, mp.inf])
J1_half = mp.quad(lambda x: x**(mp.mpf(3)/2) * mp.diff(K4, x), [0, mp.inf])
print(f"\n=== Exact xi_0-integrals for O(tau^2) BD4 action ===")
print(f"M_{{1/2}} = int xi^(1/2) K4(xi) dxi = {mp.nstr(M_half, 15)} (exact 0!)")
print(f"J1_{{1/2}} = int xi^(3/2) K4'(xi) dxi = {mp.nstr(J1_half, 15)} (exact 0!)")

# Compute the exact combination C_BD4 = g2 - 2 g1 d1 - 2 d2 + 3 d1^2
# in the basis [R^2, R00^2, R*R00, Ric^2, R0a*R^a0, E^2, B^2]
# where:
#   d1 = (-1/180) R + (1/30) R00
#   g1 = (-1/6) R00   (from sqrt(-g(y)) = 1 - (1/6) R_{ab} y^a y^b)
#   g2 = (1/72) R00^2 - (1/180) R_{0m0n} R^m_0^n_0
# Note: in RNC, R_{0m0n} R^m_0^n_0 is related to E^2, Ric^2, R^2, R00^2, R*R00, R0a*R^a0!
# Specifically, for a general tensor R_{abcd}:
#   R_{0i0j} = C_{0i0j} + 0.5*(eta_{00} R_{ij} + eta_{ij} R_{00}) - (R/6) eta_{00} eta_{ij}
#             = E_{ij} + 0.5*(-R_{ij} + delta_{ij} R_{00}) + (R/6) delta_{ij}
# Let's compute R_{0m0n} R^m_0^n_0 in our 7-invariant basis cleanly using Python!

eta = np.diag([-1.0, 1.0, 1.0, 1.0])
import sys
sys.path.insert(0, '/working_dir/c_763879e45df5cf45')
from solve_gs_O4_full import invariants, build_riemann_dS4, build_riemann_ESU, build_riemann_product, build_riemann_dS3_x_R
from derive_weyl_volume import build_riemann_electric_weyl, build_riemann_magnetic_weyl

def boost_riemann(R, v=0.5):
    g = 1.0 / np.sqrt(1.0 - v*v)
    L = np.eye(4)
    L[0,0] = g; L[0,1] = -g*v; L[1,0] = -g*v; L[1,1] = g
    return np.einsum('ai,bj,ck,dl,ijkl->abcd', L, L, L, L, R)

geoms = [
    ("dS4",       build_riemann_dS4(1.0)),
    ("ESU",       build_riemann_ESU(1.0)),
    ("dS2xR2",    build_riemann_product(1.0, 0.0)),
    ("R11xS2",    build_riemann_product(0.0, 1.0)),
    ("dS2xS2",    build_riemann_product(1.0, 1.0)),
    ("dS2xH2",    build_riemann_product(1.0, -1.0)),
    ("dS3xR",     build_riemann_dS3_x_R(1.0)),
    ("E(1,-1,0)", build_riemann_electric_weyl([1., -1., 0.])),
    ("B(1,-1,0)", build_riemann_magnetic_weyl(np.diag([1., -1., 0.]))),
    ("ESU_boost", boost_riemann(build_riemann_ESU(1.0), 0.5)),
]

A_mat = np.array([invariants(R) for _, R in geoms])
# Target: R_{0m0n} R^m_0^n_0 = sum_{i,j} (R_{0i0j})^2
b_R0 = np.array([np.sum(R[0, 1:4, 0, 1:4]**2) for _, R in geoms])
c_R0, _, _, _ = np.linalg.lstsq(A_mat, b_R0, rcond=None)
print("\n=== Exact decomposition of R_{0m0n} R^m_0^n_0 (check residual =", np.max(np.abs(A_mat @ c_R0 - b_R0)), ") ===")
names = ["R^2", "R00^2", "R*R00", "Ric^2", "R0a*R^a0", "E^2", "B^2"]
c_R0_frac = [Fraction(v).limit_denominator(1000) for v in c_R0]
for nm, f in zip(names, c_R0_frac):
    if f != 0:
        print(f"  {nm:10s}: {f}")

# Now assemble EXACT rational coefficients for:
#   d1 = (-1/180) R + (1/30) R00
#   g1 = (-1/6) R00
#   d2 = exact GS O(tau^4)
#   g2 = (1/72) R00^2 - (1/180) (R_{0m0n} R^m_0^n_0)
d2_frac = {
    "R^2":      Fraction(97, 604800),
    "R00^2":    Fraction(1, 630),
    "R*R00":    Fraction(17, 25200),
    "Ric^2":    Fraction(-29, 67200),
    "R0a*R^a0": Fraction(-71, 25200),
    "E^2":      Fraction(17, 10080),
    "B^2":      Fraction(1, 3360),
}
d1_sq_frac = {
    "R^2":      Fraction(-1, 180)**2,
    "R00^2":    Fraction(1, 30)**2,
    "R*R00":    2 * Fraction(-1, 180) * Fraction(1, 30),
    "Ric^2":    Fraction(0),
    "R0a*R^a0": Fraction(0),
    "E^2":      Fraction(0),
    "B^2":      Fraction(0),
}
g1_d1_frac = {
    "R^2":      Fraction(0),
    "R00^2":    Fraction(-1, 6) * Fraction(1, 30),
    "R*R00":    Fraction(-1, 6) * Fraction(-1, 180),
    "Ric^2":    Fraction(0),
    "R0a*R^a0": Fraction(0),
    "E^2":      Fraction(0),
    "B^2":      Fraction(0),
}
g2_frac = {}
for nm, f in zip(names, c_R0_frac):
    g2_frac[nm] = Fraction(-1, 180) * f
g2_frac["R00^2"] += Fraction(1, 72)

print("\n=== Exact BD4 O(tau^4) Integrand Coefficient C_BD4 = g2 - 2(g1 d1 + d2) + 3 d1^2 ===")
print("  (Note: the xi_0-integral multiplies C_BD4 by J0 = -1, giving -C_BD4)")
C_bd4 = {}
for nm in names:
    C_bd4[nm] = g2_frac[nm] - 2*(g1_d1_frac[nm] + d2_frac[nm]) + 3*d1_sq_frac[nm]
    print(f"  {nm:10s}: {str(C_bd4[nm]):>12s}  ({float(C_bd4[nm]):+.10f})")

# Express Weyl part of -C_bd4 in terms of Bel-Robinson T^{BR}_{0000} = E^2 + B^2 and C^2 = 8(E^2 - B^2):
cE = -C_bd4["E^2"]
cB = -C_bd4["B^2"]
cBR = (cE + cB) / 2
cC2 = (cE - cB) / 16
print(f"\n=== Pure Weyl Sector of -C_BD4 (after xi_0-integral J0 = -1) ===")
print(f"  coeff(E^2)       = {cE} ({float(cE):+.10f})")
print(f"  coeff(B^2)       = {cB} ({float(cB):+.10f})")
print(f"  coeff(T^BR_0000) = {cBR} ({float(cBR):+.10f})")
print(f"  coeff(C^2)       = {cC2} ({float(cC2):+.10f})")
print(f"  NOTE: Both E^2 and B^2 coefficients are NON-ZERO!")
print(f"        And C_BD4(E^2) = {C_bd4['E^2']} != -C_BD4(B^2) = {-C_bd4['B^2']},")
print(f"        so the Weyl^2 term in the O(tau^4) BD4 integrand is strictly NON-ZERO!")
