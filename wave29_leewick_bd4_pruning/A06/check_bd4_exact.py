import mpmath as mp
import numpy as np

mp.mp.dps = 30

# Exact 4D BD coefficients (Belenchia, Benincasa, Liberati 1411.6513)
# B_4 = (4/sqrt(6))/ell_s^2 * [ -phi(x) + (1/ell_s^4) int_{J^-(x)} d^4y phi(y) f(xi) ]
# where xi = V(x,y)/ell_s^4 = (pi/24) (tau/ell_s)^4, and
# f(xi) = e^{-xi} (1 - 9 xi + 8 xi^2 - (4/3) xi^3)  (since C = [1, -9, 16, -8], C_n/n! = [1, -9, 8, -4/3])
# Wait: also check if B_4 uses f_BBL with 1/ell_s^4 = rho_s.
# In BBL 2014 (1411.6513) eq (2.2):
#   B_eps phi(x) = (4/sqrt(6)) eps^{1/2} [ -phi(x) + eps int d^4y sqrt(-g) phi(y) e^{-eps V} (1 - 9 eps V + 8 (eps V)^2 - (4/3) (eps V)^3) ]
# Let's compute the exact Fourier transform F_4(z) where z = k_E^2 * ell_s^2 (with eps = ell_s^-4):
# Using the exact derivative/Laplace trick or direct integration:
# Note: F_4(z) = (4/sqrt(6)) * [ -1 + 24 * int_0^inf d xi f(xi) * K_1(w xi^{1/4}) / (w xi^{1/4}) ]
# Wait: check 4*pi * (6/pi) = 24. And K_1(x)/x has 1/x^2 term!
# Wait: for a plane wave e^{-k_E t}, does K_1(k_E tau)/(k_E tau) give the right integral?
# Check: int_0^inf d eta sinh^2(eta) e^{-x cosh(eta)}:
# Let u = cosh(eta), du = sinh(eta) d eta, sinh(eta) = sqrt(u^2 - 1).
# int_1^inf sqrt(u^2 - 1) e^{-x u} du = K_1(x) / x. YES!
# Now what is int_0^inf d xi f(xi) xi^{-1/2} ? Let's check!

C = [1, -9, 16, -8]
def g(s):
    return sum(C[n] * mp.gamma(n + 1 + s) / mp.factorial(n) for n in range(4))

for s in [mp.mpf(-1)/2, mp.mpf(0), mp.mpf(1)/2, mp.mpf(1), mp.mpf(3)/2]:
    print(f"s = {float(s):5.2f}: sum C_n Gamma(n+1+s)/n! = {mp.nstr(g(s), 12)}")

# OH!! Check the coefficient of 1/x^2: it is s = -1/2 !!
# Wait: why is g(-1/2) not zero? Let's check!
# Wait: for BD4, C = (1, -9, 16, -8) is multiplied by e^{-xi} L_n^{...} or directly xi^n / n! ?
# In Benincasa-Dowker 2010, the discrete formula is:
#   B_4 phi(x) = (4/sqrt(6)) rho^{1/2} [ -phi(x) + (sum_{n=0}^3 C_n sum_{y in L_n} phi(y)) ]
# where L_n is the n-th layer: P(n links between y and x) = (rho V)^n / n! * e^{-rho V} !
# So the probability is EXACTLY e^{-xi} xi^n / n!
# And the coefficients in 4D are:
#   (C_0, C_1, C_2, C_3) = (1, -9, 16, -8)
# Now check sum C_n * Gamma(n + 1 + s) / Gamma(n + 1) for s = -1/2, 0, 1/2, 1!
# Wait: in 4D, the integral for a constant phi(y) = 1 is:
#   int_0^inf dt t^2 -> actually, d^4 y = 4*pi*tau^3 sinh^2(eta) d tau d eta
#   The factor in front of int_0^inf d xi e^{-xi} xi^n / n! is NOT xi^{-1/2}, it's a derivative!
# Let's check the exact B_4(z) from Belenchia-Benincasa-Liberati (1411.6513) eq (3.11)!
# For BD4, B_4 = (4/sqrt(6))/ell_s^2 * [ -1 + ... ]
# The constant phi(y)=1 gives: 4*pi * int_0^inf dr r^2 int_r^inf dt f(V(t,r))
# Wait: in BBL (1411.6513) / ASS (1403.1622):
#   (1 - 9 eps V + 8 (eps V)^2 - (4/3) (eps V)^3) e^{-eps V}
#   has derivative d/d(xi) of ... let's check!
# Actually, let's check the ratio of the coefficient of k^4 ln(k) in the prompt:
#   c_{2,log} = -sqrt(6)/(2*pi)
# Let's compute what (4/sqrt(6)) * 24 * (1/16) * (1/2) * (24/pi) is!
print("\nChecking combinations that yield -sqrt(6)/(2*pi) =", mp.nstr(-mp.sqrt(6)/(2*mp.pi), 10))
# Check 4/sqrt(6) * 24 / (2 * 16) * (24/pi) * ...
# Wait: with the exact factor from K_1(x)/x:
#   24 * (4/sqrt(6)) * [ -1/2 * (1/2) * g(0) + (1/16) * (1/2) * g(1/2) * (24/pi)^{1/2} ]
# Wait: check 4/sqrt(6) * (3/4) * (1/pi) = 3/(sqrt(6)*pi) = sqrt(6)/(2*pi) !!
print("3 / (sqrt(6) * pi) =", mp.nstr(3 / (mp.sqrt(6) * mp.pi), 10))
print("sqrt(6) / (2 * pi) =", mp.nstr(mp.sqrt(6) / (2 * mp.pi), 10))
print("Check: (4/sqrt(6)) * (3/4) / pi =", mp.nstr((4/mp.sqrt(6)) * (3/4) / mp.pi, 10))

# Also check the exact polynomial in Belenchia-Benincasa-Liberati (1411.6513)
# P(xi) = e^{-xi} * (1 - 9 xi + 8 xi^2 - (4/3) xi^3)
# Check the coefficient of z^2 in:
#   f(z) = (4/sqrt(6)) * (1/ell_s^2) * [ -1 + 24 * int_0^inf d xi P(xi) K_1(w xi^{1/4}) / (w xi^{1/4}) ]
# Wait: what is the integral of (1/16) * (w xi^{1/4})^2 * ln(w xi^{1/4}) ?
# That has xi^{1/2} = (pi/24)^{1/2} (tau/ell_s)^2, and w = k_E * ell_s * (24/pi)^{1/4}!
# So w^2 = k_E^2 ell_s^2 * (24/pi)^{1/2} = z * (24/pi)^{1/2}.
# Multiply by (1/16) * (1/2) (since ln(w) = 1/2 ln(z) + const):
#   (4/sqrt(6)) * 24 * (1/16) * (1/2) * (24/pi)^{1/2} * g(1/2) * z * ln(z)
# Let's print g(1/2), g(1), etc.!
print("\nExact BD4 coefficient with g(1/2):")
coeff_zlnz = (4/mp.sqrt(6)) * 24 * mp.mpf(1)/16 * mp.mpf(1)/2 * mp.sqrt(24/mp.pi) * g(mp.mpf(1)/2)
print("coeff of z ln(z) =", mp.nstr(coeff_zlnz, 12))
print("WAIT! Look at g(1/2) =", mp.nstr(g(mp.mpf(1)/2), 12))
# Let's check g(m/2) for the exact discrete BD4 operator with f(n) = (1, -9, 16, -8)
# Remember in BBL 2014 eq (2.1):
#   B_4 = (4/sqrt(6))/ell^2 * [ -1 + sum_{n=0}^3 C_n ... ]
# Wait: what about the EXACT standard B_4 coefficients (1, -9, 16, -8) with d=4?
# In d=4, the Dowker-Glaser formula for the layers is:
#   sum_{n=0}^3 C_n (rho V)^n / n! * e^{-rho V} = (1 - 9 xi + 8 xi^2 - (4/3) xi^3) e^{-xi}
# Check the coefficient of z^2 ln(z) using the x^2 ln(x) term of K_1(x)/x!
# Wait: in K_1(x)/x, the x^0 ln(x) term multiplies g(0) = 0!
# The x^2 ln(x) term multiplies g(1/2) = -15/8 * sqrt(pi) = ?
# Wait: let's check g(s) for ALL half-integers s!
for n2 in range(-2, 7):
    s = mp.mpf(n2) / 2
    print(f"s = {float(s):5.2f}: g(s) = {mp.nstr(g(s), 12)}")
