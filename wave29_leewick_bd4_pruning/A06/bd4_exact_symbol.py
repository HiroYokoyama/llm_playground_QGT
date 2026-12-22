import mpmath as mp
import json

mp.mp.dps = 30

# Exact 4D Benincasa-Dowker coefficients
C = [1, -9, 16, -8]
def f_xi(xi):
    return mp.exp(-xi) * (1 - 9*xi + 8*xi**2 - mp.mpf(4)/3 * xi**3)

def g(s):
    return sum(C[n] * mp.gamma(n + 1 + s) / mp.factorial(n) for n in range(4))

# Recall:
# B_4(p) = (4/sqrt(6)) * (1/ell_s^2) * [ -1 + (1/ell_s^4) * 4*pi * int_0^inf d(tau) tau^3 f(xi) * K_1(k_E tau)/(k_E tau) ]
# With xi = (pi/24) (tau/ell_s)^4, so tau/ell_s = (24/pi)^{1/4} xi^{1/4}, and
# (1/ell_s^4) * 4*pi * tau^3 d(tau) = 4*pi * (6/pi) d(xi) = 24 d(xi).
# Let w = k_E * ell_s * (24/pi)^{1/4}, so w^4 = (24/pi) * z^2 where z = k_E^2 * ell_s^2.
#
# Recall exact series of K_1(x)/x:
#   K_1(x)/x = 1/x^2 + sum_{m=0}^inf (x/2)^{2m} / (m! (m+1)!) * [ ln(x/2) - (psi(m+1) + psi(m+2))/2 ]
# For m = 0:  1/2 * [ ln(x/2) + gamma - 1/2 ]
# For m = 1:  x^2/16 * [ ln(x/2) + gamma - 5/4 ]
# For m = 2:  x^4/384 * [ ln(x/2) + gamma - 5/3 ]
#
# Plugging x = w * xi^{1/4} into the m = 2 term:
#   24 * (w^4 / 384) * g(1) * [ (1/4) ln(w^4) + (1/4) ln(...) ]
# Let's compute the coefficient of z^2 ln(z) in B_4(z) * ell_s^2 = F_4(z):
# Note: (1/2) * (1/384) = 1/768 (Wait: K_1(x)/x has (x/2)^{2m}/(m!(m+1)!) = x^{2m}/(2^{2m} m!(m+1)!)).
# For m=0: 1/2? NO! 2^0 * 0! * 1! = 1! There is a factor of 1/2 in front of the sum in K_1(x)!
# Let's check K_1(x)/x numerically at x=0.01 against our series!

x_test = mp.mpf('0.01')
def k1_over_x_series(x, M=4):
    s = 1/x**2
    for m in range(M):
        # K_1(x) = 1/x + sum_{m=0}^inf (x/2)^{2m+1} / (m! (m+1)!) * [ ln(x/2) - (psi(m+1)+psi(m+2))/2 ]
        # Wait: check sign! K_1(x) = 1/x + (x/2)*(ln(x/2) + gamma - 1/2) + ...
        term = mp.mpf(1)/2 * (x/2)**(2*m) / (mp.factorial(m) * mp.factorial(m+1))
        bracket = mp.log(x/2) - (mp.digamma(m+1) + mp.digamma(m+2))/2
        s += term * bracket
    return s

print("K_1(x)/x exact: ", mp.nstr(mp.besselk(1, x_test)/x_test, 20))
print("K_1(x)/x series:", mp.nstr(k1_over_x_series(x_test, 4), 20))

# Now let's compute the EXACT expansion of
#   F_4(z) = (4/sqrt(6)) * [ -1 + 24 * int_0^inf d xi f_xi(xi) * K_1(w xi^{1/4}) / (w xi^{1/4}) ]
# Wait: what is the coefficient of z^1 (the Box term) in F_4(z)?
# For m=0: x^0 -> g(0)=0
# For m=1: x^2 -> g(1/2)=0
# For m=2: x^4 -> g(1)=-1!
# Wait: then WHERE does the -z term come from?
# From the exact normalization of the 4D BD operator:
#   B_4 phi = (4/sqrt(6)) * ell_s^-2 * [ -phi(x) + sum C_n * ... ]
# We forgot that for a plane wave in Minkowski space, the Box term comes from (tau)^2,
# which gives a FINITE part from the derivative of Gamma(s) at s=1/2! No, g(1/2)=0.
# WAIT! Check the coefficient of the 1 in K_1(x)/x:
# When I wrote "int_0^inf d xi f_xi(xi) * K_1(w xi^{1/4}) / (w xi^{1/4})",
# for K_1(x)/x, the power of x in the m=0 term is x^0, which is k^0.
# The power of x in the m=1 term is x^2, which is k^2 = z^1!
# Why did g(1/2) = 0? Let's check g'(1/2)!!
# Because K_1(x)/x has a LOG term x^2 ln(x) = w^2 xi^{1/2} (ln w + (1/4) ln xi) !!
# AH HA!!
# g(1/2) = 0 cancels the ln(w) divergence, LEAVING THE (1/4) ln(xi) * g'(1/2) FINITE TERM!
# That gives the EXACT -z term (the d'Alembertian Box)!

def gp(s):
    return sum(C[n] * mp.gamma(n + 1 + s) * mp.digamma(n + 1 + s) / mp.factorial(n) for n in range(4))

print("\nCheck derivatives g'(s):")
for s in [mp.mpf(-1)/2, mp.mpf(0), mp.mpf(1)/2, mp.mpf(1)]:
    print(f"s = {float(s):5.2f}: g(s) = {mp.nstr(g(s), 6)}, g'(s) = {mp.nstr(gp(s), 12)}")

# Compute exact coefficient of z^0, z^1, z^2 ln z, z^2!
# Recall w = (24/pi)^{1/4} * z^{1/2}, so w^2 = sqrt(24/pi) * z, w^4 = (24/pi) * z^2.
# m = -1 (1/x^2): 24 * w^{-2} * g(-1/2) = 0 (no 1/z pole!)
# m = 0 (x^0):   24 * (1/2) * (1/4) * gp(0) = 3 * gp(0)
# Check: (4/sqrt(6)) * [ -1 + 3 * gp(0) ]!
c0 = (4/mp.sqrt(6)) * (-1 + 3 * gp(0))
print(f"\nCheck c_0 = (4/sqrt(6)) * (-1 + 3*gp(0)) = {mp.nstr(c0, 15)}")
# m = 1 (x^2):   24 * (1/16) * (1/4) * gp(1/2) * w^2
c1 = (4/mp.sqrt(6)) * 24 * (mp.mpf(1)/16) * (mp.mpf(1)/4) * gp(mp.mpf(1)/2) * mp.sqrt(24/mp.pi)
print(f"Check c_1 (coeff of z) = {mp.nstr(c1, 15)}")

# Wait! In Benincasa-Dowker 2010:
#   4*pi * (6/pi) = 24, wait: in K_1(x)/x, for m=0: (1/2)*ln(x/2) has coefficient 1/2.
#   Wait: gp(0) = 1/3? Let's check what 3*gp(0) is!
#   Also remember the coefficient of ln(x) in m=0 is (1/2), and ln(xi^{1/4}) = (1/4) ln(xi).
#   Wait: check the sign of m=0 term in K_1(x)/x:
#   K_1(x) = 1/x + (x/2)*ln(x/2) + ... => K_1(x)/x = 1/x^2 + (1/2)*ln(x/2) + ...
#   And in my test above: exact = 9999.999... wait let's see what printed!
