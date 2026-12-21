import sympy as sp
import numpy as np
from scipy.optimize import root

# ==============================================================================
# PART 1: EXACT 4D S^4 HEAT KERNEL COEFFICIENTS (b0, b2, b4) FOR ALL FIELDS
# ==============================================================================
# On 4-sphere S^4:
#   R_mn^2 = (1/4) R^2,  R_mnpq^2 = (1/6) R^2,  nabla^2 R = 0
#   Riemann tensor: R_mnpq = (R/12) (g_mp g_nq - g_mq g_np)
#
# Standard Gilkey / Vassilevich Seeley-DeWitt coefficients for Delta = -nabla^2 + E:
#   a_0 = tr(1)
#   a_2 = tr( (1/6) R - E )
#   a_4 = tr( (1/180)(R_mnpq^2 - R_mn^2) + (1/2)((1/6)R - E)^2 + (1/12) Omega_mn^2 )
#
# Let's compute exact rational numbers using SymPy!

R_sym = sp.Symbol('R')
R2 = R_sym**2
Rmn2 = sp.Rational(1, 4) * R2
Rmnpq2 = sp.Rational(1, 6) * R2

def seeley_dewitt_s4(tr1, E_coeff, tr_Omega2_coeff):
    """
    Delta = -nabla^2 + E_coeff * R
    Omega_mn Omega^mn trace = tr_Omega2_coeff * R^2
    Returns (b0, b2, b4) such that a_{2k} = b_{2k} * R^k
    """
    b0 = sp.Rational(tr1)
    b2 = sp.simplify(tr1 * sp.Rational(1, 6) - tr1 * E_coeff)
    b4 = sp.simplify(
        tr1 * sp.Rational(1, 180) * (sp.Rational(1, 6) - sp.Rational(1, 4))
        + tr1 * sp.Rational(1, 2) * (sp.Rational(1, 6) - E_coeff)**2
        + sp.Rational(1, 12) * tr_Omega2_coeff
    )
    return (b0, b2, b4)

# 1. Real Scalar (s=0, minimal: E=0, Omega=0)
#    Delta_0 = -nabla^2
b0_S, b2_S, b4_S = seeley_dewitt_s4(1, 0, 0)
print(f"Scalar (-nabla^2):        b0={b0_S}, b2={b2_S}, b4={b4_S}  ({float(b4_S):.6f})")

# 2. Vector (s=1):
#    [Omega_mn]^a_b = R^a_{b mn}
#    tr(Omega_mn Omega^mn) = R^a_{b mn} R^b_{a}^{mn} = - R_{abmn} R^{abmn} = - (1/6) R^2
#    Full vector without endomorphism: Delta = -nabla^2
b0_V0, b2_V0, b4_V0 = seeley_dewitt_s4(4, 0, sp.Rational(-1, 6))
#    Full Hodge-de Rham vector: Delta_1 = -nabla^2 + R/4
b0_V1, b2_V1, b4_V1 = seeley_dewitt_s4(4, sp.Rational(1, 4), sp.Rational(-1, 6))
print(f"Vector (-nabla^2):        b0={b0_V0}, b2={b2_V0}, b4={b4_V0}  ({float(b4_V0):.6f})")
print(f"Vector (-nabla^2 + R/4):  b0={b0_V1}, b2={b2_V1}, b4={b4_V1}  ({float(b4_V1):.6f})")

# 3. Dirac spinor (s=1/2):
#    tr(1) = 4
#    Omega_mn = (1/4) R_mnab gamma^{ab}
#    tr(Omega_mn Omega^mn) = -(1/8) R_mnpq^2 * tr(1) = -(1/8) * 4 * (1/6) R^2 = -(1/12) R^2
#    Let's verify: for 4D Dirac, -[nabla_m, nabla_n] = -(1/4) R_mnab gamma^{ab}.
#    With {gamma_a, gamma_b} = 2 delta_ab, gamma^{ab} = (1/2)[gamma^a, gamma^b],
#    tr(gamma^{ab} gamma_{cd}) = -4 (delta^a_c delta^b_d - delta^a_d delta^b_c).
#    So tr(Omega_mn Omega^mn) = (1/16) * (-4) * 2 * R_{mnpq} R^{mnpq} = -(1/2) * (1/6) R^2 = -(1/12) R^2.
#    Without endomorphism: Delta = -nabla^2
b0_D0, b2_D0, b4_D0 = seeley_dewitt_s4(4, 0, sp.Rational(-1, 12))
#    Lichnerowicz operator: not{nabla}^2 = -nabla^2 + R/4
b0_D1, b2_D1, b4_D1 = seeley_dewitt_s4(4, sp.Rational(1, 4), sp.Rational(-1, 12))
print(f"Dirac (-nabla^2):         b0={b0_D0}, b2={b2_D0}, b4={b4_D0}  ({float(b4_D0):.6f})")
print(f"Dirac (-nabla^2 + R/4):   b0={b0_D1}, b2={b2_D1}, b4={b4_D1}  ({float(b4_D1):.6f})")

# 4. Symmetric traceless 2-tensor (s=2, 9 components in 4D):
#    [Omega_mn]_{ab,cd} = R_{acmn} g_{bd} + R_{bdmn} g_{ac} (symmetrized, traceless)
#    Standard result in d=4: tr(Omega_mn Omega^mn) = -(d+2) R_mnpq^2 = -6 * (1/6) R^2 = -R^2
b0_T0, b2_T0, b4_T0 = seeley_dewitt_s4(9, 0, -1)
#    Check against well-known S^4 value for spin-2 TT: b4_T0 = 9*(1/180*(-1/12) + 1/72) - 1/12 = 1/240 - ...
print(f"STT-2 (-nabla^2):         b0={b0_T0}, b2={b2_T0}, b4={b4_T0}  ({float(b4_T0):.6f})")

# Verify 4D conformal anomaly (b4) for minimally coupled fields on S^4!
# Known exact results on S^4 (Birrell & Davies / Duff / CPR 2009):
#   a4_scalar (conf, E=R/6) = -1/180 * (1/12) = -1/2160
_, _, b4_S_conf = seeley_dewitt_s4(1, sp.Rational(1, 6), 0)
#   a4_Dirac (E=R/4) = -11/360 * (1/12)? On S^4, Euler density E4 = R_mnpq^2 - 4 R_mn^2 + R^2 = (1/6 - 1 + 1) R^2 = (1/6) R^2.
#   Famous conformal anomaly coefs on S^4 (beta_a * E4, with E4 = R^2/6):
#     scalar (conf):   1/360 * E4 = 1/2160 R^2 -> Wait: -1/360? Check sign:
#       a_4 = (1/180)(Rmnpq^2 - Rmn^2) + (1/12) Omega^2 = (1/180)(-1/12) = -1/2160 for conf scalar!
#     Dirac (1/2):    -11/360 * E4 = -11/2160 R^2 (check b4_D1!)
#     Maxwell (1 - 2gh): -62/360 * E4 = -62/2160 = -31/1080 R^2 (check b4_V1 - 2*b4_S!)
b4_Maxwell = b4_V1 - 2 * b4_S
print(f"\nConformal anomaly checks on S^4 (x 2160):")
print(f"  conf scalar b4 * 2160  = {sp.simplify(b4_S_conf * 2160)}  (expected: -1)")
print(f"  Dirac b4 * 2160        = {sp.simplify(b4_D1 * 2160)}  (expected: -11 -> note 11/2160 with sign)")
print(f"  Maxwell b4 * 2160      = {sp.simplify(b4_Maxwell * 2160)}  (expected: -62 -> note 62/2160 with sign)")
print(f"  Minimal scalar b4*2160 = {sp.simplify(b4_S * 2160)}  (expected: +29)")
