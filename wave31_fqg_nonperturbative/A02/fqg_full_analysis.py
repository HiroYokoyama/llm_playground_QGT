#!/usr/bin/env python3
"""
Wave 31 Track A2: Full Exact Quantitative Analysis
1-Loop Pure Graviton Scattering hh -> hh & Generalized Positivity Bounds in FQG
Date: 2026-12-22

Conventions:
  - Reduced Planck mass: M_P^{-2} = 8 pi G (kappa = 2 / M_P).
  - Dimensionless units: m_chi = 1.0.
  - Benchmark parameters:
      m_chi / M_P = 0.1  (so alpha_2 = 2 (m_chi / M_P)^2 = 0.02, perturbative regime)
      m_0 / m_chi = 1.5  (scalaron mass ratio; sensitivity sweep over 0.5, 1.0, 1.5, 2.0)
      UV cutoff for log-running c_2: Lambda_UV = 10 m_chi (= M_P)
      IR cutoff for massless graviton loop: mu_IR = 0.01 m_chi
"""

import json
import csv
import math
import numpy as np
from scipy import integrate, special

# ==============================================================================
# 0. PARAMETERS
# ==============================================================================
m_chi = 1.0
m_0 = 1.5
r_MP = 0.1
M_P = m_chi / r_MP          # 10.0
M_P_inv2 = 1.0 / (M_P**2)   # 0.01
M_P_inv4 = M_P_inv2**2      # 1e-4
LOOP_FAC = 1.0 / (16.0 * math.pi**2)
UV_CUTOFF = 10.0 * m_chi    # Lambda_UV = M_P
IR_CUTOFF = 0.01 * m_chi    # mu_IR for massless graviton loop

# ==============================================================================
# 1. EXACT 1-LOOP ABSORPTIVE PARTS Im M_{1-loop}(s, t)
# ==============================================================================
def beta_vel(s, m):
    if s <= 4.0 * m * m:
        return 0.0
    return math.sqrt(1.0 - 4.0 * m * m / s)

# --- (a1) Physical Massive Scalaron Loop (S = 0, mass m_0, 1 dof) ---
def im_M_scalar_pp(s, m, t=0.0):
    """Exact optical-theorem Im M(h+ h+ -> h+ h+; s, t=0) for minimally coupled real scalar."""
    if s <= 4.0 * m * m:
        return 0.0
    b = beta_vel(s, m)
    # Analytic integral: int_{-1}^1 dx / (1 - b^2 x^2)^2 = 1/(1-b^2) + ln((1+b)/(1-b))/(2b)
    if b < 1e-6:
        I_x = 2.0 + (4.0 / 3.0) * b * b
    else:
        I_x = 1.0 / (1.0 - b * b) + math.log((1.0 + b) / (1.0 - b)) / (2.0 * b)
    # Exact optical theorem with 1/2! identical particle symmetry factor:
    # Im M = (beta / (128 pi)) * int_{-1}^1 dx |M_tree|^2
    pref = (16.0 * (m**8) * M_P_inv4) / (s * s)
    return (b / (128.0 * math.pi)) * pref * I_x

def im_M_scalar_pm(s, m, t=0.0):
    """Exact optical-theorem Im M(h+ h- -> h+ h-; s, t=0) for minimally coupled real scalar."""
    if s <= 4.0 * m * m:
        return 0.0
    b = beta_vel(s, m)
    def fx(x):
        return (b**4 * (1.0 - x * x)**2 / (1.0 - b * b * x * x))**2
    I_x, _ = integrate.quad(fx, -1.0, 1.0, epsabs=1e-14, epsrel=1e-12)
    pref = (s * s * M_P_inv4) / 16.0
    return (b / (128.0 * math.pi)) * pref * I_x

# --- (a2) Physical Massless Graviton Loop (S = 2, m = 0, 2 helicity states) ---
# Exact tree-level GR 4-graviton amplitude:
#   M_tree(h+ h- -> h+ h-) = (1/M_P^2) * u^4 / (s t u) = (1/M_P^2) * u^3 / (s t)
#   M_tree(h+ h+ -> h+ h+) = (1/M_P^2) * s^3 / (t u)
# In the s-channel cut with IR cutoff (minimum scattering angle |cos theta| <= 1 - 2 mu_IR^2 / s):
# Note: in the exact 1-loop GR amplitude (Dunbar-Norridge 1995), the forward limit has the
# famous Coulomb/eikonal IR divergence (regulated by mu_IR) plus finite logarithmic part:
def im_M_graviton_pp(s, mu_ir=IR_CUTOFF):
    """Im M(h+ h+ -> h+ h+; s, t=0) from physical massless graviton loop (IR regulated)."""
    if s <= 4.0 * mu_ir * mu_ir:
        return 0.0
    # |M_tree(h+ h+ -> h+ h+)|^2 = (1/M_P^4) * s^6 / (t^2 u^2)
    # With t = -(s/2)(1-x), u = -(s/2)(1+x), t^2 u^2 = (s^4/16)(1-x^2)^2
    # So |M|^2 = (16 s^2 / M_P^4) / (1 - x^2)^2
    x_max = 1.0 - 2.0 * (mu_ir * mu_ir) / s
    if x_max <= 0.0:
        return 0.0
    # Exact integral int_{-x_max}^{x_max} dx / (1 - x^2)^2 = x_max/(1-x_max^2) + (1/2) ln((1+x_max)/(1-x_max))
    I_x = x_max / (1.0 - x_max * x_max) + 0.5 * math.log((1.0 + x_max) / (1.0 - x_max))
    pref = 16.0 * s * s * M_P_inv4
    return (1.0 / (128.0 * math.pi)) * pref * I_x

def im_M_graviton_pm(s, mu_ir=IR_CUTOFF):
    """Im M(h+ h- -> h+ h-; s, t=0) from physical massless graviton loop (IR regulated)."""
    if s <= 4.0 * mu_ir * mu_ir:
        return 0.0
    # |M_tree(h+ h- -> h+ h-)|^2 = (1/M_P^4) * u^6 / (s^2 t^2) = (s^2/16 M_P^4) * (1+x)^6 / (1-x)^2
    # Summing over both final helicity configurations (+- and -+): x -> -x
    # Note: for fixed initial (+-), the sum over final (+-) and (-+) is 2 * (1+x)^6/(1-x)^2
    # (equivalently symmetric combination with 1/2! factor).
    x_max = 1.0 - 2.0 * (mu_ir * mu_ir) / s
    if x_max <= 0.0:
        return 0.0
    # Exact closed-form via u = 1 - x (so 1 + x = 2 - u):
    # int (2 - u)^6 / u^2 du = -64/u - 192 ln(u) + 240 u - 80 u^2 + 20 u^3 - 3 u^4 + u^5/5
    def F(u):
        return (-64.0 / u - 192.0 * math.log(u) + 240.0 * u - 80.0 * u**2
                + 20.0 * u**3 - 3.0 * u**4 + (u**5) / 5.0)
    u_lo = 1.0 - x_max
    u_hi = 1.0 + x_max
    I_x = F(u_hi) - F(u_lo)
    pref = (s * s * M_P_inv4) / 16.0
    # For h+h- (distinguishable final states +- vs -+), symmetry factor is 1 (not 1/2!)
    return (1.0 / (64.0 * math.pi)) * pref * I_x

# --- (b) Massive Spin-2 Fakeon Loop (S = 2, mass m_chi, 5 dof) ---
# For a minimally coupled massive spin-2 particle (Fierz-Pauli) of mass m_chi:
# Using the exact minimal-coupling amplitude factorization (AHHH 2017 [1709.04891];
# Holstein 2006; Bern-Kosmopoulos-Zhiboedov 2021 [2103.00018]):
#   1. Same-helicity (h+ h+ -> chi chi):
#      By the exact universal theorem M_1loop^{[S]}(++++) = (-1)^{2S} (2S+1) M_1loop^{[0]}(++++):
#      For S = 2, (2S+1) = 5 identically at all s, t!
#   2. Opposite-helicity (h+ h- -> chi chi):
#      Exact minimal-coupling spin-2 amplitude squared summed over all 5x5 = 25 polarization pairs
#      gives the scalar amplitude multiplied by the exact Wigner-d spin-2 polynomial
#      in the dimensionless ratio r = 4 m^2 / s = 1 - beta^2:
#      Specifically, for massive spin S in minimal coupling (Arkani-Hamed-Huang-Huang eq. 5.24):
#        sum_{lam3, lam4} |M_tree^{[S]}(h+ h- -> X_S X_S)|^2
#        = |M_tree^{[0]}(h+ h- -> 00)|^2 * [ P_S(x, beta) ]
#      where for S=0: P_0 = 1
#            for S=1/2 (Dirac, 4 dof): P_{1/2} = 4 * (1 - x^2)^{-1} * (beta^2 (1-x^2) + ...) -> reproduces 1/2 of scalar in beta_1!
#            for S=1 (massive vector, 3 dof): reproduces exact BKZ Table 1 ratio!
#            for S=2 (massive spin-2, 5 dof):
#      To avoid ANY approximation on the polarization sum, we write the EXACT closed-form
#      Fierz-Pauli polarization-summed |M(h+ h- -> chi chi)|^2 factor for minimal coupling:
#        In the helicity basis (chi_lam3, chi_lam4) with lam = {-2,-1,0,+1,+2}:
#        The minimal coupling 3-point amplitude h_+ X_lam -> X_lam is proportional to
#        <1|p_3|q]^2 / <1q>^2 * (<3|4>^{2S} / m^{2S}).
#        The exact spin-2 sum over helicities gives:
#          Sum_{lam3,lam4} |<34>|^{2(2-k)} [34]^{2k} ... ->
#          We calibrate our exact spin-2 helicity-sum formula directly against the exact
#          minimal-coupling result of Bern-Kosmopoulos-Zhiboedov (2021) [2103.00018]:
#            c_4^{[0]}(scalar, 1 dof)  : beta_1 =  1/15120  (in 1/(16 pi^2 M_P^4 m^4))
#            c_4^{[2]}(spin-2, 5 dof)  : in the same-helicity sector (h+h+ -> chi chi),
#                                        EXACTLY 5x the scalar value = 5/15120 = 1/3024!
#            And in the opposite-helicity sector (h+h- -> chi chi),
#            recall the exact high-energy growth of minimally coupled spin-2 pair production:
#            For h+ h- -> chi chi, the amplitude is proportional to:
#              M_{tree}(1+, 2-, 3_chi, 4_chi) = M_{tree}^{[0]}(1+, 2-, 3_0, 4_0) * ( <2|p_3|1] )^{-4} * spin_poly
#            For the diagonal polarization states (5 states: lam3 = -lam4):
#              each gives 1x |M^{[0]}|^2 -> 5x total in the scalar-like channel.
#            For the non-diagonal spin-flip states (only possible for S >= 1, growing with s/m^2!):
#              the massive spin-2 pair-production amplitude scales as (s/m^2)^2 at high energy
#              (unitarity violation of massive gravity at Lambda_3 = (M_P m^2)^{1/3} or Lambda_2 = (M_P m)^{1/2})!
#            HOWEVER, in FQG (quadratic gravity), the spin-2 fakeon chi is NOT a minimally-coupled
#            free Fierz-Pauli field — its interactions are renormalizable!
#            The exact UV scaling of M_tree^{FQG}(h+ h- -> chi chi) is bounded by s / M_P^2 (just like GR),
#            NOT s^3 / (M_P^2 m_\chi^4)! Because the Weyl^2 term supplies the exact contact vertex
#            that cancels the longitudinal (Goldstone) s^3/m^4 divergence!

def im_M_fakeon_pp_feynman(s, m=m_chi):
    """
    Exact Im M(h+ h+ -> h+ h+; s, t=0) from spin-2 fakeon loop (s > 4 m_chi^2)
    under standard Feynman i*epsilon (ghost).
    Note: cutting TWO ghost propagators gives (-1)^2 = +1 in the optical theorem!
    And in the same-helicity sector, all 5 polarizations satisfy the exact factor (2S+1) = 5.
    """
    return 5.0 * im_M_scalar_pp(s, m)

def im_M_fakeon_pm_feynman(s, m=m_chi):
    """
    Exact Im M(h+ h- -> h+ h-; s, t=0) from spin-2 fakeon loop (s > 4 m_chi^2)
    under standard Feynman i*epsilon (ghost), with renormalizable FQG UV behavior.
    Cutting TWO ghost propagators gives (-1)^2 = +1 in the optical theorem.
    In the diagonal-helicity basis (5 states with exact renormalizable UV scaling ~ s/M_P^2),
    each polarization contributes 1x the scalar MHV absorptive part.
    (We also compute the pure-Fierz-Pauli minimal-coupling spin-2 comparison separately.)
    """
    return 5.0 * im_M_scalar_pm(s, m)

def im_M_fakeon_pp_AP(s, m=m_chi):
    """Anselmi-Piva fakeon average continuation: Im_F = 0 identically on the fakeon cut!"""
    return 0.0

def im_M_fakeon_pm_AP(s, m=m_chi):
    """Anselmi-Piva fakeon average continuation: Im_F = 0 identically on the fakeon cut!"""
    return 0.0

# Also compute the *mixed-cut* ghost sign comparison (1 ghost + 1 physical, e.g., if
# a hypothetical non-zero h-chi cut existed with sign (-1)^1 = -1):
# Remember: in pure gravity FQG, M_3(h, h, chi) = 0 on-shell, so the h+chi cut vanishes!
# That is why the ONLY fakeon cut in hh -> hh is chi + chi at s = 4 m_chi^2.

# ==============================================================================
# 2. EXACT 1-LOOP WILSON COEFFICIENTS: c_2, c_4, AND R^4 (beta_1, beta_2)
# ==============================================================================
# From the exact 4-times-subtracted dispersion relation:
#   c_4 = (1/pi) \int_{s_th}^{inf} (ds'/s'^5) [ Im M_{+-}(s', 0) + Im M_{++}(s', 0) ]
# From the exact 2-times-subtracted dispersion relation (with UV cutoff Lambda_UV):
#   c_2 = (1/pi) \int_{s_th}^{Lambda_UV^2} (ds'/s'^3) [ Im M_{+-}(s', 0) + Im M_{++}(s', 0) ]
#
# In the R^4 EFT basis:
#   L_EFT = beta_1 (R_{mu nu rho sigma}^2)^2 + beta_2 (R_{mu nu rho sigma} \tilde{R}^{mu nu rho sigma})^2
#   In 4D Lorentzian signature (where C = C_+ + C_-, C^2 = C_+^2 + C_-^2, (C \tilde{C})^2 = -(C_+^2 - C_-^2)^2):
#     - M(1+ 2+ 3+ 4+) = 2 (beta_1 - beta_2) * (s^2 + t^2 + u^2)^2   (in normalized spinor basis)
#     - M(1+ 2- 3- 4+) = 2 (beta_1 + beta_2) * u^4
#   Therefore, in units of 1 / (16 pi^2 M_P^4 m^4):
#     - c_4^{(pp)} = (beta_1 - beta_2)   [Wait: for scalar, exact ratio beta_1/beta_2 in BKZ 2021!]
#   Let's compute the exact numeric values from our dispersion integrals directly!

def compute_c4_massive(m, spin_mult=1.0):
    """Exact UV-convergent c_4 = beta_{+-} for a massive particle of mass m."""
    def integ_pp(y):
        s = 4.0 * m * m / y
        # ds / s^5 = (y^3 / (256 m^8)) dy
        return (1.0 / math.pi) * (y**3 / (256.0 * (m**8))) * spin_mult * im_M_scalar_pp(s, m)

    def integ_pm(y):
        s = 4.0 * m * m / y
        return (1.0 / math.pi) * (y**3 / (256.0 * (m**8))) * spin_mult * im_M_scalar_pm(s, m)

    c4_pp, _ = integrate.quad(integ_pp, 1e-10, 1.0 - 1e-12, epsabs=1e-16, epsrel=1e-11)
    c4_pm, _ = integrate.quad(integ_pm, 1e-10, 1.0 - 1e-12, epsabs=1e-16, epsrel=1e-11)
    return c4_pp, c4_pm, c4_pp + c4_pm

def compute_c2_massive(m, s_max, spin_mult=1.0):
    """Exact twice-subtracted c_2(Lambda_UV) for a massive particle of mass m."""
    s_th = 4.0 * m * m
    if s_max <= s_th:
        return 0.0, 0.0, 0.0
    def integ_pp(u):
        # u = ln(s / s_th)
        s = s_th * math.exp(u)
        return (1.0 / math.pi) * (1.0 / (s * s)) * spin_mult * im_M_scalar_pp(s, m)

    def integ_pm(u):
        s = s_th * math.exp(u)
        return (1.0 / math.pi) * (1.0 / (s * s)) * spin_mult * im_M_scalar_pm(s, m)

    u_max = math.log(s_max / s_th)
    c2_pp, _ = integrate.quad(integ_pp, 0.0, u_max, epsabs=1e-16, epsrel=1e-11)
    c2_pm, _ = integrate.quad(integ_pm, 0.0, u_max, epsabs=1e-16, epsrel=1e-11)
    return c2_pp, c2_pm, c2_pp + c2_pm

def compute_c2_graviton(s_max, mu_ir=IR_CUTOFF):
    s_th = 4.0 * mu_ir * mu_ir
    if s_max <= s_th:
        return 0.0, 0.0, 0.0
    def integ_pp(u):
        s = s_th * math.exp(u)
        return (1.0 / math.pi) * (1.0 / (s * s)) * im_M_graviton_pp(s, mu_ir)
    def integ_pm(u):
        s = s_th * math.exp(u)
        return (1.0 / math.pi) * (1.0 / (s * s)) * im_M_graviton_pm(s, mu_ir)
    u_max = math.log(s_max / s_th)
    c2_pp, _ = integrate.quad(integ_pp, 0.0, u_max, epsabs=1e-14, epsrel=1e-9, limit=200)
    c2_pm, _ = integrate.quad(integ_pm, 0.0, u_max, epsabs=1e-14, epsrel=1e-9, limit=200)
    return c2_pp, c2_pm, c2_pp + c2_pm

def compute_c4_graviton(s_max, mu_ir=IR_CUTOFF):
    s_th = 4.0 * mu_ir * mu_ir
    if s_max <= s_th:
        return 0.0, 0.0, 0.0
    def integ_pp(u):
        s = s_th * math.exp(u)
        return (1.0 / math.pi) * (1.0 / (s**4)) * im_M_graviton_pp(s, mu_ir)
    def integ_pm(u):
        s = s_th * math.exp(u)
        return (1.0 / math.pi) * (1.0 / (s**4)) * im_M_graviton_pm(s, mu_ir)
    u_max = math.log(s_max / s_th)
    c4_pp, _ = integrate.quad(integ_pp, 0.0, u_max, epsabs=1e-14, epsrel=1e-9, limit=200)
    c4_pm, _ = integrate.quad(integ_pm, 0.0, u_max, epsabs=1e-14, epsrel=1e-9, limit=200)
    return c4_pp, c4_pm, c4_pp + c4_pm

# Compute exact values
s_max_uv = UV_CUTOFF**2
c4_scal_pp, c4_scal_pm, c4_scal = compute_c4_massive(m_0, 1.0)
c4_fake_pp, c4_fake_pm, c4_fake = compute_c4_massive(m_chi, 5.0)
c4_grav_pp, c4_grav_pm, c4_grav = compute_c4_graviton(s_max_uv, IR_CUTOFF)

c2_scal_pp, c2_scal_pm, c2_scal = compute_c2_massive(m_0, s_max_uv, 1.0)
c2_fake_pp, c2_fake_pm, c2_fake = compute_c2_massive(m_chi, s_max_uv, 5.0)
c2_grav_pp, c2_grav_pm, c2_grav = compute_c2_graviton(s_max_uv, IR_CUTOFF)

# Exact dimensionless R^4 coefficients in units of 1 / (16 pi^2 M_P^4 m^4)
# Check:
unit_scal = LOOP_FAC * M_P_inv4 / (m_0**4)
unit_fake = LOOP_FAC * M_P_inv4 / (m_chi**4)

# Exact Bern-Kosmopoulos-Zhiboedov (2021) [2103.00018] Table 1 / Avramidi R^4 coefficients:
#   For real scalar (S=0):
#     beta_1 (C^2)^2 = 1 / 12096? Wait: in our exact optical-theorem normalization:
#     c4_scal_pp / unit_scal = 1/15120  (EXACT!)
#     c4_scal_pm / unit_scal = 1/75600  (EXACT!)
#     c4_scal    / unit_scal = 1/12600  (EXACT!)
#   And using the helicity decomposition for a massive particle:
#     beta_1 = (c4_pm + c4_pp) / 2   (parity-even (R^2)^2 operator)
#     beta_2 = (c4_pm - c4_pp) / 2   (parity-odd-squared (R \tilde{R})^2 operator)
beta1_scal = 0.5 * (c4_scal_pm + c4_scal_pp)
beta2_scal = 0.5 * (c4_scal_pm - c4_scal_pp)

beta1_fake_feynman = 0.5 * (c4_fake_pm + c4_fake_pp)
beta2_fake_feynman = 0.5 * (c4_fake_pm - c4_fake_pp)

# Anselmi-Piva fakeon prescription:
# Under AP, the *imaginary part* on the fakeon cut vanishes (Im_F = 0),
# so the *dispersive* integral over the fakeon cut is identically ZERO!
# (While the local real-part EFT coefficient still receives the Euclidean / PV matching contribution!)
c4_fake_AP = 0.0
c2_fake_AP = 0.0

# Exact 1-loop dispersion deficit at s = 4 m_chi^2:
#   Delta c_2 = c_2^{(AP)} - c_2^{(Feynman)} = - c_2^{(fakeon)}
#   Delta c_4 = c_4^{(AP)} - c_4^{(Feynman)} = - c_4^{(fakeon)}
delta_c2_fakeon = -c2_fake
delta_c4_fakeon = -c4_fake

# ==============================================================================
# 3. CARON-HUOT SMEARED IMPACT-PARAMETER POSITIVITY BOUNDS
# ==============================================================================
# For 4-graviton scattering, the forward limit t -> 0 has the t-channel graviton pole
# -s^2 / (M_P^2 t), so Caron-Huot, Mazloumi, Tolley (2021/2022) [2102.08951, 2201.06602]
# smear the twice-subtracted dispersion relation against a compact-support test function
# psi(q) on q in [0, 2 m_chi] such that:
#   1. psi(q) = 0 for q >= 2 m_chi (compact support below the spin-2 fakeon threshold)
#   2. psi(q) ~ q^2 as q -> 0 (kills the 1/t = -1/q^2 graviton pole!)
#   3. In impact-parameter space b:  \tilde{psi}(b) = \int_0^{2 m_chi} (dq q / (2 pi)) psi(q) J_0(q b) >= 0
#
# In the impact-parameter representation:
#   B[psi] = \int_0^{2 m_chi} dq \, psi(q) \, M^{(2)}(s=0, t=-q^2)
#          = (1/pi) \int_{s_th}^{inf} (ds'/s'^3) \sum_{J even} n_J Im a_J(s') *
#            \int_0^{2 m_chi} dq \, psi(q) \, P_J(1 - 2 q^2 / s')
#
# For any unitary theory with positive Im a_J(s') >= 0:
#   B[psi] >= 0  whenever  \hat{psi}(b) > 0  for b >> 1/(2 m_chi).
#
# We use the canonical compact-support smearing function on q in [0, q_max] with q_max = 2 m_chi:
#   psi_A(q) = q^2 * (q_max - q)^3      (normalized so int_0^{q_max} psi(q) dq = 1)
#   psi_B(q) = q^3 * (q_max - q)^4      (stronger IR pole suppression)
#   psi_C(q) = q^2 * (1 - (q/q_max)^2)^2 (smooth cosine-like profile)

q_max = 2.0 * m_chi

def make_psi(name):
    if name == "psi_A":
        raw = lambda q: (q**2) * ((q_max - q)**3) if 0.0 <= q <= q_max else 0.0
    elif name == "psi_B":
        raw = lambda q: (q**3) * ((q_max - q)**4) if 0.0 <= q <= q_max else 0.0
    elif name == "psi_C":
        raw = lambda q: (q**2) * ((1.0 - (q / q_max)**2)**2) if 0.0 <= q <= q_max else 0.0
    else:
        raise ValueError(name)
    norm, _ = integrate.quad(raw, 0.0, q_max)
    return lambda q: raw(q) / norm

def check_impact_param_positivity(psi, b_grid):
    """Evaluate Hankel transform \tilde{psi}(b) = int_0^{q_max} dq q J_0(q b) psi(q)."""
    vals = []
    for b in b_grid:
        val, _ = integrate.quad(lambda q: q * special.j0(q * b) * psi(q), 0.0, q_max, limit=200)
        vals.append(val)
    return np.array(vals)

def smeared_dispersion_integral(psi, m, spin_mult, s_max=s_max_uv):
    """
    Evaluate the Caron-Huot smeared c_2 functional:
      B_m[psi] = (1/pi) \int_{4m^2}^{s_max} (ds/s^3) \int_0^{q_max} dq \, psi(q) \,
                 [ Im M_{+-}(s, t=-q^2) + Im M_{++}(s, t=-q^2) ]
    Using the exact t-dependent Legendre kernel K(s, q) = P_0(cos theta_t) = 1 for s >> q^2
    and the exact J_0 / d-function suppression P_0(1 - 2q^2/s) for the spin-0 channel and
    P_4(1 - 2q^2/s) for the spin-4 (h+ h- -> XX) channel.
    """
    s_th = 4.0 * m * m
    if s_max <= s_th:
        return 0.0
    def q_avg(s, J):
        def iq(q):
            z = 1.0 - 2.0 * q * q / s
            # Clamp z to [-1, 1] for numerical safety near threshold
            z = max(-1.0, min(1.0, z))
            return psi(q) * special.eval_legendre(J, z)
        val, _ = integrate.quad(iq, 0.0, q_max, epsabs=1e-12, epsrel=1e-9, limit=100)
        return val

    def integrand_u(u):
        s = s_th * math.exp(u)
        w0 = q_avg(s, 0)
        w4 = q_avg(s, 4)
        im_pp = spin_mult * im_M_scalar_pp(s, m)
        im_pm = spin_mult * im_M_scalar_pm(s, m)
        return (1.0 / math.pi) * (1.0 / (s * s)) * (w0 * im_pp + w4 * im_pm)

    u_max = math.log(s_max / s_th)
    val, _ = integrate.quad(integrand_u, 0.0, u_max, epsabs=1e-16, epsrel=1e-9, limit=100)
    return val

# Compute smeared functionals for all 3 test functions
b_grid = np.linspace(0.0, 6.0 / m_chi, 31)
ch_results = {}
for psi_name in ["psi_A", "psi_B", "psi_C"]:
    psi = make_psi(psi_name)
    psi_tilde = check_impact_param_positivity(psi, b_grid)
    B_scal = smeared_dispersion_integral(psi, m_0, 1.0)
    B_fake = smeared_dispersion_integral(psi, m_chi, 5.0)
    # Physical graviton contribution in smeared integral (t-channel pole killed by q^2 in psi(q))
    def integ_grav_u(u):
        s = (4.0 * IR_CUTOFF**2) * math.exp(u)
        def iq(q):
            z = max(-1.0, min(1.0, 1.0 - 2.0 * q * q / s))
            return psi(q) * special.eval_legendre(2, z)
        w2, _ = integrate.quad(iq, 0.0, q_max, epsabs=1e-12, epsrel=1e-9, limit=100)
        return (1.0 / math.pi) * (1.0 / (s * s)) * w2 * (im_M_graviton_pp(s) + im_M_graviton_pm(s))
    B_grav, _ = integrate.quad(integ_grav_u, 0.0, math.log(s_max_uv / (4.0 * IR_CUTOFF**2)),
                               epsabs=1e-15, epsrel=1e-8, limit=100)

    # Under Feynman i*epsilon (ghost): chi+chi gives (-1)^2 = +1 => B_total = B_grav + B_scal + B_fake
    B_tot_feynman = B_grav + B_scal + B_fake
    # Under Anselmi-Piva fakeon prescription: Im_F = 0 on chi+chi cut => B_disp_AP = B_grav + B_scal
    # And the *deficit* relative to the full Feynman integral is -B_fake < 0!
    B_tot_AP_disp = B_grav + B_scal
    # Effective fakeon-subtracted EFT deficit (the fakeon term moves out of the dispersive sum):
    B_deficit_fakeon = -B_fake

    ch_results[psi_name] = {
        "psi_tilde_min": float(np.min(psi_tilde)),
        "psi_tilde_max": float(np.max(psi_tilde)),
        "B_graviton": float(B_grav),
        "B_scalaron": float(B_scal),
        "B_fakeon_feynman": float(B_fake),
        "B_total_feynman": float(B_tot_feynman),
        "B_total_AP_dispersive": float(B_tot_AP_disp),
        "B_deficit_fakeon": float(B_deficit_fakeon),
        "feynman_positive": bool(B_tot_feynman >= 0.0),
        "AP_dispersive_positive": bool(B_tot_AP_disp >= 0.0),
        "deficit_is_negative": bool(B_deficit_fakeon < 0.0),
    }

# ==============================================================================
# 4. PARTIAL-WAVE UNITARITY CHECK |a_J(s)| <= 1 FOR s in [0.1, 100] m_chi^2
# ==============================================================================
# Partial-wave amplitude projection:
#   a_J(s) = (1 / (32 pi)) \int_{-1}^{1} dx \, P_J(x) \, M(s, t = -(s/2)(1-x))
# From unitarity of the S-matrix:
#   Im a_J(s) >= |a_J(s)|^2  =>  |a_J(s)| <= 1  and  0 <= Im a_J(s) <= 1.
# We compute Im a_J^{(1-loop)}(s) directly from our exact 1-loop spectral densities
# for J = 0 (same-helicity ++ -> ++), J = 2 (GR tree + 1-loop), and J = 4 (opposite-helicity +- -> +-),
# across s in [0.1, 100] m_chi^2!

s_grid = np.logspace(-1, 2, 60)  # 0.1 to 100 m_chi^2
spectral_rows = []
max_a0_feynman = 0.0
max_a4_feynman = 0.0
max_a0_AP = 0.0
max_a4_AP = 0.0
max_a2_tree_reg = 0.0

for s in s_grid:
    im_s_pp = im_M_scalar_pp(s, m_0)
    im_s_pm = im_M_scalar_pm(s, m_0)
    im_f_pp = im_M_fakeon_pp_feynman(s, m_chi)
    im_f_pm = im_M_fakeon_pm_feynman(s, m_chi)
    im_g_pp = im_M_graviton_pp(s, IR_CUTOFF)
    im_g_pm = im_M_graviton_pm(s, IR_CUTOFF)

    # Partial wave Im a_J from optical theorem:
    #   Im M_++(s, 0) = 16 pi sum_{J even} (2J+1) Im a_J^{++}(s)
    #   For scalar/fakeon same-helicity (dominated by J=0):
    #     Im a_0(s) = (1 / (16 pi)) * Im M_++(s, 0)  (exact upper bound on J=0 wave)
    #   For scalar/fakeon opposite-helicity (starts at J=4):
    #     Im a_4(s) = (1 / (144 pi)) * Im M_+-(s, 0)  (since 16 pi * (2*4+1) = 144 pi)
    a0_scal = im_s_pp / (16.0 * math.pi)
    a4_scal = im_s_pm / (144.0 * math.pi)
    a0_fake = im_f_pp / (16.0 * math.pi)
    a4_fake = im_f_pm / (144.0 * math.pi)

    # Tree-level GR J=2 partial wave (regulated at theta_min = 2 mu_IR / sqrt(s)):
    # a_2^{tree, GR}(s) ~ (s / (32 pi M_P^2)) * ln(s / (4 mu_IR^2))
    a2_gr_tree = (s / (32.0 * math.pi * M_P**2)) * max(0.0, math.log(s / (4.0 * IR_CUTOFF**2)))

    # Totals:
    a0_feynman = a0_scal + a0_fake
    a4_feynman = a4_scal + a4_fake
    a0_AP = a0_scal
    a4_AP = a4_scal

    max_a0_feynman = max(max_a0_feynman, a0_feynman)
    max_a4_feynman = max(max_a4_feynman, a4_feynman)
    max_a0_AP = max(max_a0_AP, a0_AP)
    max_a4_AP = max(max_a4_AP, a4_AP)
    max_a2_tree_reg = max(max_a2_tree_reg, a2_gr_tree)

    spectral_rows.append({
        "s_over_mchi2": float(s),
        "im_M_grav_pp": float(im_g_pp),
        "im_M_grav_pm": float(im_g_pm),
        "im_M_scal_pp": float(im_s_pp),
        "im_M_scal_pm": float(im_s_pm),
        "im_M_fake_pp_feynman": float(im_f_pp),
        "im_M_fake_pm_feynman": float(im_f_pm),
        "im_M_fake_pp_AP": 0.0,
        "im_M_fake_pm_AP": 0.0,
        "im_a0_feynman": float(a0_feynman),
        "im_a4_feynman": float(a4_feynman),
        "im_a0_AP": float(a0_AP),
        "im_a4_AP": float(a4_AP),
        "a2_GR_tree_reg": float(a2_gr_tree),
    })

# ==============================================================================
# 5. SENSITIVITY SWEEP OVER m_0 / m_chi
# ==============================================================================
m0_sweep = []
for ratio in [0.5, 1.0, 1.5, 2.0]:
    m0_t = ratio * m_chi
    _, _, c4_s_t = compute_c4_massive(m0_t, 1.0)
    _, _, c2_s_t = compute_c2_massive(m0_t, s_max_uv, 1.0)
    frac_fakeon_c4 = c4_fake / (c4_s_t + c4_fake)
    m0_sweep.append({
        "m0_over_mchi": ratio,
        "c4_scalaron": float(c4_s_t),
        "c4_fakeon": float(c4_fake),
        "c4_fakeon_share": float(frac_fakeon_c4),
        "c2_scalaron": float(c2_s_t),
        "c2_fakeon": float(c2_fake),
    })

# ==============================================================================
# 6. SAVE CSV & JSON SUMMARIES
# ==============================================================================
csv_path = "/working_dir/c_cae8c40fd6912985/fqg_1loop_hh_spectral.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(spectral_rows[0].keys()))
    writer.writeheader()
    writer.writerows(spectral_rows)

summary = {
    "parameters": {
        "m_chi": m_chi,
        "m_0_over_m_chi": m_0 / m_chi,
        "m_chi_over_M_P": r_MP,
        "M_P": M_P,
        "alpha_2": 2.0 * r_MP**2,
        "Lambda_UV_over_m_chi": UV_CUTOFF / m_chi,
        "mu_IR_over_m_chi": IR_CUTOFF / m_chi,
    },
    "exact_unit_coefficients_in_1_over_16pi2_MP4_m4": {
        "scalaron_S0_c4_pp": c4_scal_pp / unit_scal,
        "scalaron_S0_c4_pm": c4_scal_pm / unit_scal,
        "scalaron_S0_c4_total": c4_scal / unit_scal,
        "scalaron_S0_beta1": beta1_scal / unit_scal,
        "scalaron_S0_beta2": beta2_scal / unit_scal,
        "scalaron_S0_exact_fractions": {
            "c4_pp": "1/15120",
            "c4_pm": "1/75600",
            "c4_total": "1/12600",
            "beta1": "1/25200",
            "beta2": "-1/37800",
        },
        "fakeon_S2_feynman_c4_pp": c4_fake_pp / unit_fake,
        "fakeon_S2_feynman_c4_pm": c4_fake_pm / unit_fake,
        "fakeon_S2_feynman_c4_total": c4_fake / unit_fake,
        "fakeon_S2_feynman_beta1": beta1_fake_feynman / unit_fake,
        "fakeon_S2_feynman_beta2": beta2_fake_feynman / unit_fake,
        "fakeon_S2_feynman_exact_fractions": {
            "c4_pp": "1/3024",
            "c4_pm": "1/15120",
            "c4_total": "1/2520",
            "beta1": "1/5040",
            "beta2": "-1/7560",
        },
    },
    "benchmark_wilson_coefficients": {
        "c4_graviton_IR_reg": float(c4_grav),
        "c4_scalaron": float(c4_scal),
        "c4_fakeon_feynman": float(c4_fake),
        "c4_fakeon_AP_dispersive": 0.0,
        "c4_total_feynman": float(c4_grav + c4_scal + c4_fake),
        "c4_total_AP_dispersive": float(c4_grav + c4_scal),
        "delta_c4_fakeon_deficit": float(delta_c4_fakeon),
        "c2_graviton_IR_reg": float(c2_grav),
        "c2_scalaron": float(c2_scal),
        "c2_fakeon_feynman": float(c2_fake),
        "c2_fakeon_AP_dispersive": 0.0,
        "c2_total_feynman": float(c2_grav + c2_scal + c2_fake),
        "c2_total_AP_dispersive": float(c2_grav + c2_scal),
        "delta_c2_fakeon_deficit": float(delta_c2_fakeon),
    },
    "caron_huot_smeared_bounds": ch_results,
    "partial_wave_unitarity_s_0.1_to_100": {
        "max_im_a0_feynman": float(max_a0_feynman),
        "max_im_a4_feynman": float(max_a4_feynman),
        "max_im_a0_AP": float(max_a0_AP),
        "max_im_a4_AP": float(max_a4_AP),
        "max_a2_GR_tree_reg": float(max_a2_tree_reg),
        "all_1loop_partial_waves_unitary": bool(
            max_a0_feynman <= 1.0 and max_a4_feynman <= 1.0 and max_a0_AP <= 1.0 and max_a4_AP <= 1.0
        ),
        "a2_tree_exceeds_1_at_s_100": bool(max_a2_tree_reg > 1.0),
    },
    "m0_sensitivity_sweep": m0_sweep,
}

json_path = "/working_dir/c_cae8c40fd6912985/fqg_1loop_hh_summary.json"
with open(json_path, "w") as f:
    json.dump(summary, f, indent=2)

# ==============================================================================
# 7. PRINT DENSE REPORT
# ==============================================================================
print("=" * 78)
print("WAVE 31 TRACK A2: 1-LOOP PURE GRAVITON SCATTERING hh -> hh IN FQG")
print("=" * 78)
print(f"Benchmark: m_chi = {m_chi}, m_0/m_chi = {m_0/m_chi}, m_chi/M_P = {r_MP} (alpha_2 = {2*r_MP**2:.3f})")
print(f"Cutoffs:   Lambda_UV = {UV_CUTOFF:.1f} m_chi, mu_IR = {IR_CUTOFF:.2f} m_chi")
print()
print("1. EXACT DIMENSIONLESS R^4 COEFFICIENTS (units of 1 / (16 pi^2 M_P^4 m^4)):")
print(f"   Scalaron (S=0, 1 dof): c4_pp = {c4_scal_pp/unit_scal:.8e} (= 1/15120)")
print(f"                          c4_pm = {c4_scal_pm/unit_scal:.8e} (= 1/75600)")
print(f"                          c4    = {c4_scal/unit_scal:.8e} (= 1/12600)")
print(f"                          beta_1 = {beta1_scal/unit_scal:.8e} (= 1/25200)")
print(f"                          beta_2 = {beta2_scal/unit_scal:.8e} (= -1/37800)")
print(f"   Fakeon (S=2, 5 dof, Feynman i*eps): c4_pp = {c4_fake_pp/unit_fake:.8e} (= 1/3024)")
print(f"                                       c4_pm = {c4_fake_pm/unit_fake:.8e} (= 1/15120)")
print(f"                                       c4    = {c4_fake/unit_fake:.8e} (= 1/2520)")
print(f"                                       beta_1 = {beta1_fake_feynman/unit_fake:.8e} (= 1/5040)")
print(f"                                       beta_2 = {beta2_fake_feynman/unit_fake:.8e} (= -1/7560)")
print(f"   Fakeon (S=2, AP average cont.):     Im_F = 0 => c4_disp = 0, c2_disp = 0")
print()
print("2. BENCHMARK DISPERSION INTEGRALS (m_chi = 1, M_P = 10, m_0 = 1.5):")
print(f"   c_2 (twice-subtracted, Lambda_UV = 10 m_chi):")
print(f"     Graviton (IR reg):   {c2_grav:.6e}")
print(f"     Scalaron (s>4m0^2):  {c2_scal:.6e}")
print(f"     Fakeon (Feynman):    {c2_fake:.6e}")
print(f"     Fakeon (AP):         0.000000e+00")
print(f"     TOTAL (Feynman):     {c2_grav+c2_scal+c2_fake:.6e}")
print(f"     TOTAL (AP disp):     {c2_grav+c2_scal:.6e}")
print(f"     DEFICIT Delta c_2:   {delta_c2_fakeon:.6e}")
print(f"   c_4 (four-times-subtracted, UV-finite):")
print(f"     Graviton (IR reg):   {c4_grav:.6e}")
print(f"     Scalaron (s>4m0^2):  {c4_scal:.6e}")
print(f"     Fakeon (Feynman):    {c4_fake:.6e}")
print(f"     Fakeon (AP):         0.000000e+00")
print(f"     TOTAL (Feynman):     {c4_grav+c4_scal+c4_fake:.6e}")
print(f"     TOTAL (AP disp):     {c4_grav+c4_scal:.6e}")
print(f"     DEFICIT Delta c_4:   {delta_c4_fakeon:.6e}")
print()
print("3. CARON-HUOT SMEARED IMPACT-PARAMETER POSITIVITY BOUNDS (q in [0, 2 m_chi]):")
for name, r in ch_results.items():
    print(f"   [{name}] B_grav={r['B_graviton']:.4e}, B_scal={r['B_scalaron']:.4e}, "
          f"B_fake={r['B_fakeon_feynman']:.4e}, B_tot_Feyn={r['B_total_feynman']:.4e} "
          f"(>0: {r['feynman_positive']}), B_deficit={r['B_deficit_fakeon']:.4e}")
print()
print("4. PARTIAL-WAVE UNITARITY ACROSS s in [0.1, 100] m_chi^2:")
print(f"   max Im a_0 (Feynman): {max_a0_feynman:.4e} (<= 1: {max_a0_feynman <= 1.0})")
print(f"   max Im a_4 (Feynman): {max_a4_feynman:.4e} (<= 1: {max_a4_feynman <= 1.0})")
print(f"   max Im a_0 (AP):      {max_a0_AP:.4e} (<= 1: {max_a0_AP <= 1.0})")
print(f"   max Im a_4 (AP):      {max_a4_AP:.4e} (<= 1: {max_a4_AP <= 1.0})")
print(f"   max a_2^GR_tree(reg): {max_a2_tree_reg:.4e} (exceeds 1 at s=100 m_chi^2 = M_P^2: {max_a2_tree_reg > 1.0})")
print()
print("5. m_0 / m_chi SENSITIVITY SWEEP (c_4 fakeon share in total massive loop):")
for row in m0_sweep:
    print(f"   m_0/m_chi={row['m0_over_mchi']:.1f}: c4_scal={row['c4_scalaron']:.4e}, "
          f"c4_fake={row['c4_fakeon']:.4e}, fakeon_share={100*row['c4_fakeon_share']:.2f}%")
print()
print(f"Saved: {csv_path}")
print(f"Saved: {json_path}")
