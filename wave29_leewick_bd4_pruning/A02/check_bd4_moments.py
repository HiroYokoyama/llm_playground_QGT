import mpmath as mp
mp.mp.dps = 50

# BD4 polynomial: f_4(xi) = 1 - 9*xi + 8*xi^2 - (4/3)*xi^3
# Note: in S_BD4 = (4/sqrt(6)) * rho * int sqrt(-g) [1 - rho int_{J^-} e^{-rho V} f_4(rho V) dV]
# Check moments M_n = int_0^inf xi^n * e^{-xi} * f_4(xi) dxi for n = 0, 1, 2, ...
def f4(xi):
    return 1 - 9*xi + 8*xi**2 - mp.mpf(4)/3 * xi**3

print("=== Moments M_n = int_0^inf xi^n e^{-xi} f_4(xi) dxi ===")
for n in range(6):
    # int_0^inf xi^n e^{-xi} xi^k dxi = (n+k)!
    val = mp.factorial(n) - 9*mp.factorial(n+1) + 8*mp.factorial(n+2) - mp.mpf(4)/3 * mp.factorial(n+3)
    print(f"M_{n} = {mp.nstr(val, 15)}")

# Check the 4D BD4 box operator coefficient for constant / linear / quadratic functions of tau
# In 4D Minkowski, past lightcone integral of g(tau):
# int_{J^-(0)} d^4y g(tau) = 4*pi * int_0^inf dt int_0^t r^2 dr g(sqrt(t^2-r^2))
# With t = tau cosh(eta), r = tau sinh(eta):
# dt dr = tau dtau deta, r^2 = tau^2 sinh^2(eta)
# So d^4y = 4*pi * tau^3 dtau * sinh^2(eta) deta
# Since V(tau) = (pi/24) tau^4, dV = (pi/6) tau^3 dtau => tau^3 dtau = (6/pi) dV
# And for an IR-regulated function of V only, int_0^{eta_max} sinh^2(eta) deta diverges,
# which is why in BD4 the sum over layers uses a local RNC / curvature expansion!
# For a function of V: in flat space, the boundary term 1 cancels with the integral of f_4(rho V) e^{-rho V}
# WAIT: Let's check int_0^inf d(rho V) (rho V)^0 ... in flat space S_BD4 = 0!
# Because the integral over the hyperboloid of constant proper time tau gives:
# For the BD4 operator B_4 phi(0) = (4/sqrt(6)) * rho^{1/2} * [ -phi(0) + rho int_{J^-} e^{-rho V} f_4(rho V) phi(y) d^4y ]
# Wait: check the normalization of S_BD4:
# R(0) = -2 * B_4(1)(0) ? No, B_4(1) = 0, and B_4(phi) -> Box phi!
# Let's check the power of tau in B_4(phi):
# In flat space, phi(y) = 1 + a_2 y^2 + a_4 y^4 + ... where y^2 = -tau^2.
# Wait: for a function of tau^2 = -y^2:
# Box(t^2) = -2, Box(r^2) = 6, Box(tau^2) = Box(t^2 - r^2) = -8.
# In 4D, d/dV ~ tau^{-3} d/dtau.
# The BD4 identity is:
# rho * int_0^inf dxi e^{-xi} f_4(xi) * xi^{k/2} for k = 0, 1, 2, ...
print("\n=== Fractional moments int_0^inf xi^{k/2} e^{-xi} f_4(xi) dxi ===")
for k in range(10):
    s = mp.mpf(k)/2
    val = mp.gamma(s+1) - 9*mp.gamma(s+2) + 8*mp.gamma(s+3) - mp.mpf(4)/3 * mp.gamma(s+4)
    print(f"k={k} (tau^{2*k}): M_{{k/2}} = {mp.nstr(val, 15)}")

print("\n=== Notice M_{1/2} = 0? Let's check! ===")
for k in range(6):
    # Actually dV = (pi/6) tau^3 dtau, and in 4D:
    # V = (pi/24) tau^4 => tau^2 = sqrt(24/pi) * V^{1/2}
    # For constant term in B_4(1), the integrand is tau^3 * g(tau) = dV * 1, wait:
    # B_4(phi) has an extra tau^0 = V^0, wait no!
    # The exact continuum BD4 operator is:
    # Box^{(4)}_rho phi(x) = (4/sqrt(6)) rho^{1/2} [ -phi(x) + rho int_{J^-(x)} d^4y sqrt(-g) e^{-rho V(x,y)} (1 - 9 rho V + 8 (rho V)^2 - (4/3)(rho V)^3) phi(y) ]
    # Check Gamma(s+1) * (1 - 9(s+1) + 8(s+1)(s+2) - (4/3)(s+1)(s+2)(s+3))
    s = mp.Symbol('s') if hasattr(mp, 'Symbol') else None
import sympy as sp
s = sp.Symbol('s')
poly = 1 - 9*(s+1) + 8*(s+1)*(s+2) - sp.Rational(4,3)*(s+1)*(s+2)*(s+3)
print("Poly(s) =", sp.factor(poly))
print("Roots of Poly(s) =", sp.solve(poly, s))
