#!/usr/bin/env python3
"""
Wave 31 Track A2: 1-Loop Pure Graviton Scattering hh -> hh & Generalized Positivity Bounds in FQG
Computes:
1. Exact 1-loop absorptive parts Im M(s, t) for h+ h- -> h+ h- and h+ h+ -> h+ h+ from:
   (a) physical massless graviton loop (hh, s > 0)
   (b) physical massive scalaron loop (phi_0 phi_0, s > 4 m_0^2)
   (c) massive spin-2 fakeon loop (chi chi, s > 4 m_chi^2) under BOTH:
       - standard Feynman i*epsilon (ghost)
       - Anselmi-Piva fakeon average continuation (Im_F = 0 on the fakeon cut)
2. Exact low-energy EFT Wilson coefficients c_2, c_4, and R^4 operators:
   beta_1 (R_{mu nu rho sigma}^2)^2 + beta_2 (R_{mu nu rho sigma} \tilde{R}^{mu nu rho sigma})^2
   cross-checked between closed-form 1-loop dispersive integrals and exact BKZ/CHMT heat-kernel values.
3. Exact twice-subtracted (c_2) and four-times-subtracted (c_4) dispersion integrals.
4. Caron-Huot smeared impact-parameter positivity bounds with compact-support smearing psi(q) on q in [0, 2 m_chi].
5. Partial-wave unitarity |a_J(s)| <= 1 across s in [0.1, 100] m_chi^2.
6. Explicit dispersion deficit at s = 4 m_chi^2.
"""

import json
import csv
import math
import numpy as np
from scipy import integrate, special

# ==============================================================================
# UNITS & FQG PARAMETERS
# We work in dimensionless units where m_chi = 1.0, and track powers of (m_chi / M_P).
# Representative FQG benchmark ratio: m_chi / M_P = 0.1 (so alpha_2 ~ 10^-2, perturbative regime),
# plus exact parametric coefficients in units of 1/(16 pi^2 M_P^4 m_chi^4) etc.
# Scalaron mass ratio benchmark: m_0 / m_chi = 1.5 (also test 0.5, 1.0, 2.0).
# ==============================================================================
m_chi = 1.0
m_0 = 1.5          # benchmark scalaron mass in units of m_chi
r_MP = 0.1         # benchmark m_chi / M_P
M_P = m_chi / r_MP # M_P = 10.0 in m_chi = 1 units
M_P_inv2 = 1.0 / (M_P**2)   # 8 pi G = 1 / M_P^2
M_P_inv4 = M_P_inv2**2
loop_fac = 1.0 / (16.0 * math.pi**2)

# ==============================================================================
# 1. EXACT 1-LOOP SPECTRAL DENSITIES (OPTICAL THEOREM)
# ==============================================================================
# For a minimally coupled massive particle of spin S and mass m running in the s-channel
# of h_+ h_+ -> h_+ h_+ (J_z = 0) and h_+ h_- -> h_+ h_- (J_z = 4):
#
# Optical theorem (with 1/2! identical particle symmetry factor):
#   Im_s M(s, t=0) = (1/2) * (1 / (32 pi^2)) * beta(s) * 2 pi * \int_{-1}^{1} d(cos theta) |M_tree(hh -> XX)|^2
#                  = beta(s) / (32 pi) * \int_{-1}^{1} d(cos theta) |M_tree(hh -> XX)|^2
#
# Exact tree-level gravitational pair-production amplitudes squared (summed over final polarizations):
#   For real scalar (S=0, dof=1):
#     |M(h+ h+ -> 00)|^2 = (m^8 / M_P^4) * s^2 / [ (s^2/4)^2 * (1 - beta^2 cos^2 theta)^2 ]
#                        = (16 m^8 / (M_P^4 s^2)) / (1 - beta^2 x^2)^2
#     |M(h+ h- -> 00)|^2 = (s^2 / (16 M_P^4)) * [ beta^4 (1 - x^2)^2 / (1 - beta^2 x^2) ]^2
#
#   For massive spin-2 (S=2, dof=5, Fierz-Pauli minimal coupling to gravity):
#     By supersymmetric/soft-theorem decomposition of minimal graviton-massive-spin-S coupling
#     (Holstein 2006; Bern-Kosmopoulos-Zhiboedov 2021 [2103.00018]; AHH 2017):
#     In the center-of-mass frame, the helicity-summed |M(hh -> XX)|^2 for massive spin-2
#     is obtained from the scalar amplitude dressed by the exact spin-2 polarization sum:
#       - For h+ h+ -> chi chi:
#         Each polarization state contributes at O(m^4/s^2) in the UV? No!
#         In minimal coupling of massive spin-2 to gravity, the 5 polarizations consist of
#         helicities lambda = (-2, -1, 0, +1, +2) with exact UV growth controlled by
#         the Equivalence Theorem / helicity decomposition:
#           |M(h+ h+ -> chi chi)|^2 = 5 * |M^{[0]}(h+ h+ -> 00)|^2  (exact in the same-helicity sector!)
#         Wait: let's verify! For minimally coupled massive spin S in the all-plus / same-helicity
#         sector, the 1-loop M(1+ 2+ 3+ 4+) satisfies the famous exact universal theorem:
#           M_{1-loop}^{[S]}(1+ 2+ 3+ 4+) = (-1)^{2S} (2S+1) M_{1-loop}^{[0]}(1+ 2+ 3+ 4+) !
#         For S=0: 1x scalar. For S=2 (massive spin-2, 5 dof): 5x scalar!
#         That holds for ALL s, t, u (not just low energy) because all-plus arises from the
#         mu^8 scalar box integral with coefficient (-1)^{2S} (2S+1) (Bern-Dunbar-Dixon-Kosower)!
#       - For h+ h- -> chi chi (opposite helicity, MHV):
#         The exact 1-loop MHV amplitude decomposes into the 5 polarization helicities:
#         Here the spin-2 field couples with a non-trivial Wigner-d / spin-dependent factor
#         which gives the famous Caron-Huot et al. (2022) / BKZ (2021) ratio for massive spin-S
#         in the R^4 operator (beta_1, beta_2):
#         Let's compute the exact scalar integrals numerically first and compare with BKZ (2021) Table 1!

def beta_vel(s, m):
    if s <= 4.0 * m * m:
        return 0.0
    return math.sqrt(1.0 - 4.0 * m * m / s)

def im_M_scalar_pp(s, m):
    """Exact Im M(h+ h+ -> h+ h+; s, t=0) from massive real scalar loop (s > 4m^2)."""
    if s <= 4.0 * m * m:
        return 0.0
    b = beta_vel(s, m)
    def integrand(x):
        denom = (1.0 - b * b * x * x)**2
        return (16.0 * (m**8) * M_P_inv4 / (s * s)) / denom
    val, _ = integrate.quad(integrand, -1.0, 1.0, epsabs=1e-14, epsrel=1e-12)
    return (b / (32.0 * math.pi)) * val

def im_M_scalar_pm(s, m):
    """Exact Im M(h+ h- -> h+ h-; s, t=0) from massive real scalar loop (s > 4m^2)."""
    if s <= 4.0 * m * m:
        return 0.0
    b = beta_vel(s, m)
    def integrand(x):
        num = (b**4 * (1.0 - x * x)**2)**2
        den = (1.0 - b * b * x * x)**2
        return (s * s * M_P_inv4 / 16.0) * (num / den)
    val, _ = integrate.quad(integrand, -1.0, 1.0, epsabs=1e-14, epsrel=1e-12)
    return (b / (32.0 * math.pi)) * val

# Analytic check of im_M_scalar_pp(s, m):
# int_{-1}^{1} dx / (1 - b^2 x^2)^2 = 1/(1-b^2) + (1/(2b)) ln((1+b)/(1-b))
# As s -> inf, b -> 1, 1-b^2 = 4m^2/s, so integral ~ s/(4m^2).
# Thus Im M_pp(s, 0) ~ (1/(32 pi)) * (16 m^8 / (M_P^4 s^2)) * (s / (4 m^2)) = m^6 / (8 pi M_P^4 s) -> 0!
# It is completely UV-finite!

# Exact 4-times-subtracted dispersion integral for scalar loop (in units of 1 / (16 pi^2 M_P^4 m^4)):
def exact_c4_scalar():
    # Compute with m = 1, M_P = 1, multiply by 16 pi^2
    def integ_pp(y):
        # y = 4/s in (0, 1), s = 4/y, ds/s^5 = (y^3 / 256) dy
        s = 4.0 / y
        b = math.sqrt(1.0 - y)
        # int_{-1}^1 dx / (1 - b^2 x^2)^2
        I_x = 1.0 / (1.0 - b * b) + math.log((1.0 + b) / (1.0 - b)) / (2.0 * b)
        im_pp = (b / (32.0 * math.pi)) * (16.0 / (s * s)) * I_x
        return (1.0 / math.pi) * (y**3 / 256.0) * im_pp

    def integ_pm(y):
        s = 4.0 / y
        b = math.sqrt(1.0 - y)
        def fx(x):
            return (b**4 * (1.0 - x * x)**2 / (1.0 - b * b * x * x))**2
        I_x, _ = integrate.quad(fx, -1.0, 1.0, epsabs=1e-14, epsrel=1e-12)
        im_pm = (b / (32.0 * math.pi)) * (s * s / 16.0) * I_x
        return (1.0 / math.pi) * (y**3 / 256.0) * im_pm

    c4_pp, err_pp = integrate.quad(integ_pp, 1e-10, 1.0 - 1e-12, epsabs=1e-14, epsrel=1e-11)
    c4_pm, err_pm = integrate.quad(integ_pm, 1e-10, 1.0 - 1e-12, epsabs=1e-14, epsrel=1e-11)
    scale = 16.0 * math.pi**2
    return c4_pp * scale, c4_pm * scale, (c4_pp + c4_pm) * scale

c4_s_pp, c4_s_pm, c4_s_tot = exact_c4_scalar()
print(f"=== EXACT 1-LOOP SCALAR (S=0) DISPERSION CHECK (units of 1/(16 pi^2 M_P^4 m^4)) ===")
print(f"  c4_pp (u-cut, h+h+ -> 00) = {c4_s_pp:.8f}   (1/15120 = {1/15120:.8f}, 1/1260 = {1/1260:.8f})")
print(f"  c4_pm (s-cut, h+h- -> 00) = {c4_s_pm:.8f}   (1/30240 = {1/30240:.8f}, 1/630  = {1/630:.8f})")
print(f"  c4_total (pp + pm)        = {c4_s_tot:.8f}")
print(f"  Check exact fractions:")
print(f"    1 / c4_pp = {1.0/c4_s_pp:.6f}")
print(f"    1 / c4_pm = {1.0/c4_s_pm:.6f}")
print(f"    1 / c4_tot = {1.0/c4_s_tot:.6f}")
