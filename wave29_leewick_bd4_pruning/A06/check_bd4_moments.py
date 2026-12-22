import numpy as np
from scipy import integrate, special, optimize
import mpmath as mp

# Check numerical constants from prompt
c2_log_prompt = -np.sqrt(6) / (2 * np.pi)
print(f"Prompt c_{{2,log}} = -sqrt(6)/(2*pi) = {c2_log_prompt:.10f}")
print(f"Prompt M_LW * ell_s = 5.05224 => z_LW = {5.05224**2:.6f}")

# Standard 4D BD continuum operator f(p^2) in Lorentzian signature (-,+,+,+)
# Belenchia, Benincasa, Liberati (1411.6513) eq. (2.2) / Aslanbeigi-Saravani-Sorkin (1403.1622)
# In momentum space for p_mu = (p0, 0, 0, 0) (timelike, p^2 = -omega^2) or spacelike p^2 = k^2:
# For timelike p = (k, 0, 0, 0) with k_E = -i k -> Euclidean momentum k_E:
# The integral in 4D is:
# I(k) = (4/sqrt(6)) * (1/ell_s^2) * [ -1 + ell_s^-4 * int_0^inf d(tau) tau^3 * (4*pi) * K_factor ]
# Specifically for a plane wave e^{i p.x}, integrating over the past light cone y in J^-(x):
# Let u = x - y = (t, r, Omega). t >= r >= 0.
# For p = (omega, 0, 0, 0) (timelike, p^2 = -omega^2):
#   int_{J^-} d^4u e^{-i omega t} g(V) = 4*pi int_0^inf d tau tau^3 g(pi tau^4 / 24) int_0^inf d eta sinh^2(eta) e^{-i omega tau cosh(eta)}
# Note the exact Hankel function identity for spacelike p = (0, 0, 0, k) (p^2 = +k^2):
#   int d Omega e^{i k r cos theta} = 4 pi sin(kr)/(kr)
# For Euclidean/spacelike k, using coordinates t = tau cosh(eta), r = tau sinh(eta):
# Let's define alpha = pi/24, so xi = alpha * tau^4 / ell_s^4.
# The BD4 coefficients are C = [1, -9, 16, -8].
# Wait: check the polynomial P(xi) = sum C_n xi^n / n! * exp(-xi)
# With proper normalization of B_4 = (4/sqrt(6))/ell_s^2 * [ -1 + ... ]:
# For f(tau) = sum_{n=0}^3 C_n (xi^n / n!) exp(-xi):
# Let's check moments M_m = int_0^inf d xi xi^m sum C_n (xi^n/n!) e^{-xi} = sum C_n (m+n)!/n!

C = [1, -9, 16, -8]
for m in range(5):
    val = sum(C[n] * mp.factorial(m + n) / mp.factorial(n) for n in range(4))
    print(f"Moment m={m}: {val}")

# Note: d^4u = 4*pi * r^2 dr dt = 4*pi * tau^3 sinh^2(eta) d tau d eta.
# Wait: int_0^inf dt dr r^2 e^{-i k t} => d^4u = d tau tau^3 d(Omega_3).
# In 4D, the d'Alembertian normalization has (4/sqrt(6)) * (1/ell_s^2) * (1/ell_s^4) = 4/(sqrt(6) ell_s^6).
# Wait: the integral of the constant 1 over J^- with weight (1/ell_s^4) * sum C_n (xi^n/n!) e^{-xi} is:
# Notice that int_0^inf d(tau) tau^3 = (24 / (4*pi)) * ell_s^4 int d xi.
# For phi(y) = 1, the angular/hyperbolic integral diverges unless regulated by k -> k - i eps,
# or equivalently using the exact formula with the d'Alembertian acting on x^2:
# For phi(t) = t^2 (so Box phi = -2), the integral gives the coefficient of p^2.

# Using the exact Aslanbeigi-Saravani-Sorkin (ASS 2014) formula for the 4D BD operator in Fourier space:
# F_4(k) = (4/sqrt(6)) * (1/ell_s^2) * [ -1 + ... ]
# Using the exact Hankel identity for J^-:
# int_0^inf d eta sinh^2(eta) e^{-i w tau cosh(eta)} = -(pi/2) * H_1^{(2)}(w tau) / (w tau)  [Wait: check sign and factor]
# Let's verify using the derivative w.r.t. w or using K_1(z) for w = -i z (Euclidean):
# For K_1(x): K_1(x)/x = int_0^inf d eta sinh^2(eta) e^{-x cosh(eta)}.
# As x -> 0: K_1(x) = 1/x + (x/2)*(ln(x/2) + gamma - 1/2) + O(x^3 ln x)
# So K_1(x)/x = 1/x^2 + (1/2)*(ln(x/2) + gamma - 1/2) + O(x^2 ln x) !
# WHOA! Look at that x^2 ln x term in K_1(x)/x!
# Let's compute the exact coefficient of k^4 ln(k) from that!

# Wait: for any function of tau = t * sqrt(1 - v^2):
#   I(x) = int_0^inf d(tau) tau^3 f(tau) * [ K_1(k_E tau) / (k_E tau) ]
# With f(tau) = sum_{n=0}^3 C_n (xi^n/n!) e^{-xi}, where xi = (pi/24) (tau/ell_s)^4:
# d(tau) tau^3 = (1/4) (24/pi) ell_s^4 d xi = (6/pi) ell_s^4 d xi.
# Check the prefactor of 4*pi:
# For phi = 1: int_{J^-} d^4u -> 4*pi * (6/pi) = 24.
# Wait: for C = [1, -9, 16, -8], the 0th moment is:
# M_0 = 1 - 9 + 16 - 8 = 0? Let's check what the script prints first!
