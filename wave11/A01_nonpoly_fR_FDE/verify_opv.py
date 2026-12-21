import numpy as np
import sympy as sp

r = sp.Symbol('r', real=True)
alpha, beta, gamma = sp.symbols('alpha beta gamma', real=True)

# OPV (2015) arXiv:1507.00968v2 Eq. (5) coefficients
c1 = 5 + 5*(3*alpha - sp.Rational(1,2))*r + (15*alpha**2 - 5*alpha - sp.Rational(1,72))*r**2 + (5*alpha**3 - sp.Rational(5,2)*alpha**2 - alpha/72 + sp.Rational(311,9072))*r**3
c2 = 40 + 15*(6*alpha - 1)*r + (60*alpha**2 - 20*alpha - sp.Rational(1,18))*r**2 + (10*alpha**3 - 5*alpha**2 - alpha/36 + sp.Rational(311,4536))*r**3
c3 = sp.Rational(1,2)*(1 + (3*beta + sp.Rational(1,2))*r + (3*beta**2 + beta - sp.Rational(511,360))*r**2 + (beta**3 + sp.Rational(1,2)*beta**2 - sp.Rational(511,360)*beta + sp.Rational(3817,9072))*r**3)
c4 = 3 + (6*beta + 1)*r + (3*beta**2 + beta - sp.Rational(511,360))*r**2
c5 = 12 + 2*(12*gamma + 1)*r + (12*gamma**2 + 2*gamma - sp.Rational(607,180))*r**2

# Note: In OPV, for a scalar with operator Delta = -nabla^2, the heat kernel trace (without excluding lowest 2 modes)
# for 1/2 Tr[Rdot / Pk] = (1/(32 pi^2)) * [2 Q_2 b_0 + 2 Q_1 b_2 + 2 Q_0 b_4]
# Wait: Q_n[Rdot/Pk] = 2/(n!) so Q_2 = 1, Q_1 = 2, Q_0 = 2.
# For scalar on S^4:
#   b_0 = 1
#   b_2 = R/6
#   b_4 = 29/2160 R^2  (standard S^4: (1/180)(R_abcd^2 - R_ab^2) + (1/72)R^2 = (1/180)(1/6 - 1/4) + 1/72 = -1/2160 + 30/2160 = 29/2160)
#   With endomorphism E = -beta R:
#   b_2(E) = (1/6 + beta) R
#   b_4(E) = (29/2160 + beta/6 + beta^2/2) R^2
# Wait: check c4 at beta=0 (with 3/4 factor? No, in OPV: scalar denominator has 3 + (3beta-1)r, so multiplied by 3!):
#   3 * [ Q_2 b_0 + Q_1 b_2 + Q_0 b_4 ] = 3 * [ 1 + 2*(1/6 + beta)r + 2*(29/2160 + beta/6 + beta^2/2)r^2 ]
#   = 3 + (1 + 6 beta) r + (29/360 + beta + 3 beta^2) r^2!
b0_s = 1
b2_s = sp.Rational(1,6) + beta
b4_s = sp.Rational(29,2160) + beta/6 + sp.Rational(1,2)*beta**2
c4_full = sp.expand(3 * (b0_s + 2*b2_s*r + 2*b4_s*r**2))
print("c4 (OPV, n>=2):", sp.expand(c4))
print("c4 (full, n>=0):", c4_full)
print("Diff (c4 - c4_full) =", sp.expand(c4 - c4_full))

# Vector ghost on S^4 (transverse vector, 3 components, minus 2 zero modes):
# On S^4, for a vector (d=4), tr(1) = 4, tr(Omega_mn^2) = -R^2/3, so:
# b_0 = 4, b_2 = 4/6 = 2/3, b_4 = 4*(29/2160) + (1/12)*(-1/3) = 29/540 - 1/36 = 14/540 = 7/270
# Transverse vector = vector - longitudinal scalar (with E = -R/4? Actually -nabla^2 on d_mu phi has [nabla^2, nabla_mu]phi = R_mu^nu nabla_nu phi = (R/4) nabla_mu phi, so E_long = -R/4)
# For transverse vector with endomorphism E = -gamma R:
# Let's check c5_full = 4 * (tr(b0) + 2*tr(b2)*r + 2*tr(b4)*r^2)
b0_tv = 4 - 1
b2_tv = (sp.Rational(4,6) - (sp.Rational(1,6) + sp.Rational(1,4))) + 3*gamma
b4_tv = (sp.Rational(7,270) - (sp.Rational(29,2160) + sp.Rational(1,24) + sp.Rational(1,32))) + gamma*(sp.Rational(4,6) - (sp.Rational(1,6) + sp.Rational(1,4))) + sp.Rational(3,2)*gamma**2
c5_full = sp.expand(4 * (b0_tv + 2*b2_tv*r + 2*b4_tv*r**2))
print("\nc5 (OPV, n>=2):", sp.expand(c5))
print("c5 (full, n>=0):", c5_full)
print("Diff (c5 - c5_full) =", sp.expand(c5 - c5_full))

# Check c4 difference: -511/360 - 29/360 = -540/360 = -3/2!
# Why -3/2? Because on S^4, V = 384 pi^2 / R^2 = 384 pi^2 / (k^4 r^2).
# Removing a single mode (like the constant mode n=0 or n=1) subtracts:
#   D_n * (1/V) * (32 pi^2) = D_n * (32 pi^2) * r^2 / (384 pi^2) = D_n * r^2 / 12!
# For scalar n=0 (D_0=1) and n=1 (D_1=5): total D = 1 + 5 = 6 modes!
#   6 * r^2 / 12 = (1/2) r^2. Times the factor of 3 in c4 numerator -> 3 * (1/2) r^2 = (3/2) r^2!
# EXACT MATCH: -511/360 - 29/360 = -540/360 = -3/2!!
print("\nExact check for excluded scalar modes (D0+D1 = 1+5 = 6):")
print("3 * (6/12) =", 3*sp.Rational(6,12))
print("Expected diff in r^2 coeff of c4 =", sp.Rational(29,360) - sp.Rational(-511,360))

# Check vector ghost excluded modes (n=1, D_1^(1) = 10 Killing vectors on S^4):
#   10 * r^2 / 12 = 5/6 r^2. Times factor of 4 in c5 numerator -> 4 * (5/6) = 10/3 r^2!
print("\nExact check for excluded vector ghost modes (D1 = 10 Killing vectors):")
print("4 * (10/12) =", 4*sp.Rational(10,12))
print("c5_full r^2 coeff (gamma=0):", c5_full.subs(gamma, 0).coeff(r, 2))
print("c5_OPV r^2 coeff (gamma=0):", c5.subs(gamma, 0).coeff(r, 2))
print("Diff =", c5_full.subs(gamma, 0).coeff(r, 2) - c5.subs(gamma, 0).coeff(r, 2))
print("Note: (4*(10/12) = 10/3 = 3.333...); let's check vector b_4 formula!")
