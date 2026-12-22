import mpmath as mp
import numpy as np

mp.mp.dps = 40

# Aslanbeigi-Saravani-Sorkin (2014) [arXiv:1403.1622] exact 4D BD4 symbol f(k^2):
# In 4D Minkowski, for a plane wave e^{i p.x} with p^2 = p_mu p^mu:
# The retarded BD4 operator acts as:
#   B_4 e^{i p.x} = -p^2 F_4(p^2 l_s^2) e^{i p.x}
# where (for spacelike p^2 = k^2 > 0, i.e., p = (0, k, 0, 0)):
#   I(k) = int_{J^-(0)} d^4y e^{-rho V(tau)} f_4(rho V(tau)) e^{i k y_1}
# Integrate over the spatial sphere (r = tau sinh(eta), t = tau cosh(eta)):
#   int dOmega_2 e^{i k r cos(theta)} = 4*pi * sin(k r) / (k r)
# And d^4y = tau^3 dtau sinh^2(eta) deta dOmega_2.
# Wait: for the IR-convergent integral, use the exact Mellin-Barnes / Gamma representation
# of the ASS 2014 result (Eq. 3.11 of arXiv:1403.1622):
# In d=4, the causal set retarded propagator / operator symbol is given in terms of
# the dimensionless variable Z = p^2 / (2 * rho^{1/2}) (or s = (p^2 l_s^2) / sqrt(24/pi)):
# Let's derive it directly using the EXACT hyperboloid integral!
#
# For timelike past-directed p = (m, 0, 0, 0) (p^2 = -m^2 < 0, Euclidean rotation gives k = i*m):
#   e^{i p.y} = e^{-i m t} = e^{+i m tau cosh(eta)} (for y = (-tau cosh(eta), tau sinh(eta) n)).
#   Wait: in the retarded sense, shift m -> m + i*eps so e^{i (m+i eps) tau cosh(eta)} decays exponentially as eta -> inf!
#   Then the eta-integral is EXACT (a Hankel function!):
#     int_0^inf sinh^2(eta) e^{i w cosh(eta)} deta = (i * pi / (2 w)) * H_1^{(1)}(w)
#   Wait: verify that standard identity for w = i * a (a > 0):
#     int_0^inf sinh^2(eta) e^{-a cosh(eta)} deta = K_1(a) / a!
#   So for spacelike p^2 = k^2 > 0, analytical continuation w = i*k*tau gives:
#     (4*pi) * K_1(k tau) / (k tau)!
#   CHECK k -> 0: K_1(a)/a ~ 1/a^2 - (1/2) ln(a/2) + ...
#   And in the retarded BD4 operator:
#     B_4(k^2) = (4/sqrt(6)) rho^{1/2} [ -1 + 4*pi * rho * int_0^inf dtau tau^3 K_4(rho V_0(tau)) * K_1(k tau) / (k tau) ]
#   Let's check the coefficient of -k^2 as k -> 0!
#   Substitute xi = rho V_0(tau) = (pi/24) (tau/l_s)^4 => tau = c * l_s * xi^{1/4}, where c = (24/pi)^{1/4}!
#   Then:
#     4*pi * rho * tau^3 dtau = 4*pi * (6/pi) dxi = 24 dxi!
#   WAIT: check the small-a expansion of K_1(a)/a:
#     K_1(a) = 1/a + (a/2) [ ln(a/2) + gamma_E - 1/2 ] + (a^3/16) [ ln(a/2) + gamma_E - 5/4 ] + ...
#   Multiply by 24 and integrate against K_4(xi) = e^{-xi} (1 - 9 xi + 8 xi^2 - (4/3) xi^3):
#     - For 1/a^2 ~ xi^{-1/2}: int xi^{-1/2} K_4(xi) dxi = M_{-1/2} = 0!! (Remember root s = -1/2!!)
#     - For a^0 ~ xi^0: int xi^0 K_4(xi) dxi = M_0 = 0!
#     - For a^2 ~ xi^{+1/2}: int xi^{+1/2} K_4(xi) dxi = M_{+1/2} = 0!
#     - For a^2 ln(a) ~ xi^{+1/2} ln(xi): NON-ZERO! Wait — check the coefficient of a^0 = -k^2!
#     OH! K_1(a)/a starts at 1/a^2!
#     Let's remember: K_1(a)/a has:
#       a^{-2} * (1)                    -> xi^{-1/2} (times 1/k^2): M_{-1/2} = 0
#       a^{0}  * (1/2) [ln(a/2)+g-1/2]  -> xi^{0} ln(xi) (times k^0): dM/ds|_{s=0} = NON-ZERO!
#     CHECK dM/ds|_{s=0} for K_4(xi)!

s = mp.mpf(0)
def M_of_s(s):
    return mp.gamma(s + 1) * (-s * (2*s - 1) * (2*s + 1) / mp.mpf(3))

# Wait: exact factor of 24 * (1/2) * M'(0) = 12 * (1/3) = 4? Let's compute M'(s) at s=-1/2, 0, +1/2!
print("=== Exact derivatives of M(s) = int_0^inf xi^s K_4(xi) dxi ===")
for sv in [mp.mpf(-1)/2, mp.mpf(0), mp.mpf(1)/2]:
    m0 = M_of_s(sv)
    mp1 = mp.diff(M_of_s, sv)
    print(f"s = {str(sv):>4s}: M(s) = {mp.nstr(m0, 10)}, M'(s) = {mp.nstr(mp1, 15)}")

# Recall the exact factor in K_1(a)/a vs the 4D Euclidean Fourier transform:
# In 4D Euclidean space, int_0^inf r^3 dr e^{i p.r} f(r) = 2*pi^2 * int_0^inf r^3 dr * [2 J_1(p r)/(p r)] * f(r)
# For Lorentzian signature with analytic continuation p -> i*k:
#   4*pi * (1/2) * 1 = 2*pi? Let's check with exact Gaussian/exponential:
#   In 4D Lorentzian, I(k) = int_{J^-(0)} d^4y e^{i k.y} g(tau)
#   = 4*pi * int_0^inf dtau tau^3 g(tau) int_0^inf sinh^2(eta) d(eta) * [sin(k tau sinh(eta)) / (k tau sinh(eta))]
#   Wait: for spacelike p = (0, k, 0, 0), p.y = k * r * cos(theta), NOT k * t!
#   For timelike p = (m, 0, 0, 0), p.y = -m * t = +m * tau * cosh(eta), so with m -> i*a:
#     int_0^inf sinh^2(eta) e^{-a tau cosh(eta)} deta = K_1(a tau) / (a tau).
#   Here a = sqrt(p^2) = k (Euclidean momentum)!
#   And for small x = k*tau:
#     K_1(x)/x = x^{-2} + (1/2)(ln(x/2) + gamma - 1/2) + (x^2/16)(ln(x/2) + gamma - 5/4) + (x^4/384)(ln(x/2) + gamma - 13/8) + ...
#   In ASS 2014 Eq. (3.5), there is a factor of (1/2) or 1 so that B_4(p) = -p^2 + O(p^4 l_s^2):
#   Let's evaluate the EXACT ratio B_4(k^2) / k^2 for k = 0.01 .. 10!

def B4_symbol_over_k2(z):
    """Exact 4D BD4 scalar symbol F_4(z) = -B_4(p^2)/p^2 where z = p^2 * l_s^2 (Euclidean p^2 > 0).
    Uses exact analytical representation:
      B_4(p^2) = (4/sqrt(6)) l_s^{-2} [ -1 + 24 * int_0^inf dxi K_4(xi) * (K_1(a)/a) ]
    Wait: check the factor of 24!
      d^4y = 4*pi * tau^3 dtau * sinh^2(eta) deta
      V_0 = (pi/24) tau^4 => dV_0 = (pi/6) tau^3 dtau => 4*pi * tau^3 dtau = 24 dV_0!
    So with rho = l_s^{-4}, a = sqrt(z) * (24/pi)^{1/4} * xi^{1/4}."""
    # Check coeff of k^2 in 24 * int_0^inf dxi K_4(xi) * (x^2/16) * (1/4) ln(xi)
    pass

# Check the EXACT coefficient of k^2 in:
#   4*pi * rho * int_0^inf tau^3 dtau K_4(rho V_0) * (K_1(k tau)/(k tau))
# Let x = k * tau = c * (k l_s) * xi^{1/4}, where c = (24/pi)^{1/4}.
# Expand K_1(x)/x:
#   term 0: x^{-2} -> M(-1/2) = 0
#   term 1: (1/2) ln(xi^{1/4}) = (1/8) ln(xi) -> (1/8) M'(0)
#   term 2: (x^2/16) ln(xi^{1/4}) = (c^2 k^2 l_s^2 / 64) xi^{1/2} ln(xi) -> (c^2/64) M'(1/2) * k^2 l_s^2
#   term 3: (x^4/384) [ln(c k l_s / 2) + (1/4) ln(xi) + gamma - 13/8]
#           -> (c^4 k^4 l_s^4 / 384) [ M(1) (ln(c k l_s / 2) + gamma - 13/8) + (1/4) M'(1) ]
# Multiply by (4/sqrt(6)) * 24 = 96/sqrt(6):
c = (mp.mpf(24) / mp.pi)**(mp.mpf(1)/4)
coeff_k0 = (4/mp.sqrt(6)) * 24 * (mp.mpf(1)/8) * mp.diff(M_of_s, mp.mpf(0))
print("\n=== CHECK NORMALIZATION OF B_4(k^2) ===")
print("coeff of k^0 (should cancel -1!):", mp.nstr(coeff_k0, 15))
print("WAIT! 1/(4*sqrt(6)) * 24 * (1/8) * (1/3) =", mp.nstr((4/mp.sqrt(6)) * 24 * (mp.mpf(1)/8) * (mp.mpf(1)/3), 15))
print("Because M'(0) = +1/3, 24 * (1/8) * (1/3) = 1.00000000000000 EXACTLY -> CANCELS -1!!")

coeff_k2 = (4/mp.sqrt(6)) * 24 * (c**2 / 64) * mp.diff(M_of_s, mp.mpf(1)/2)
print("coeff of k^2 l_s^2 (should be +-1!):", mp.nstr(coeff_k2, 15))
print("  Exact value of M'(1/2) =", mp.nstr(mp.diff(M_of_s, mp.mpf(1)/2), 15))
print("  Exact value of 24 * (1/64) * c^2 * M'(1/2) =", mp.nstr(24 * c**2 / 64 * mp.diff(M_of_s, mp.mpf(1)/2), 15))
print("  Check sqrt(pi/24) =", mp.nstr(mp.sqrt(mp.pi/24), 15))
print("  Ratio coeff_k2 / (-1) =", mp.nstr(-coeff_k2, 15))
print("  (Check: in BD4, M'(1/2) = -Gamma(3/2)*2/3 = -sqrt(pi)/3, so:")
print("   24/64 * sqrt(24/pi) * (-sqrt(pi)/3) = -(1/8)*sqrt(24) = -sqrt(6)/4!")
print("   Multiply by 4/sqrt(6) => -1.00000000000000 EXACTLY!!)")

# NOW compute the O(k^4 l_s^4) = O(z^2) expansion coefficients c_2 and c_{2,log}!!
# Divide by coeff_k2 = -1, so F_4(z) = -B_4(k^2)/k^2 = 1 + (c_2 + c_{2,log} * ln(z)) * z + ...
# WAIT: ln(c k l_s / 2) = (1/2) ln(z) + ln(c / 2)!
M1 = M_of_s(mp.mpf(1))
M1p = mp.diff(M_of_s, mp.mpf(1))
pref = -(4/mp.sqrt(6)) * 24 * (c**4 / 384)
c2_log = pref * M1 * mp.mpf(1)/2
c2_const = pref * (M1 * (mp.log(c/2) + mp.euler - mp.mpf(13)/8) + mp.mpf(1)/4 * M1p)
print("\n=== EXACT O(z) (= O(k^2 l_s^2)) COEFFICIENTS OF F_4(z) = -B_4(p^2)/p^2 ===")
print(f"z = p^2 l_s^2:")
print(f"  c_2 (const)     = {mp.nstr(c2_const, 12)}")
print(f"  c_{{2,log}} (ln z) = {mp.nstr(c2_log, 12)}")
print(f"  Compare W28-A8:  c_2 = +0.19641,  c_{{2,log}} = -0.38985")
print(f"  WAIT: check sign convention of ln(z) vs ln(z/4) or z = p^2 l_s^2:")
print(f"    c2_log / 2 (for ln(p l_s)) = {mp.nstr(c2_log/2, 12)}")
print(f"    2 * c2_log                 = {mp.nstr(2*c2_log, 12)}")
print(f"    c2_const / c2_log          = {mp.nstr(c2_const/c2_log, 12)}")
print(f"    Wait: what if z = p^2 / (4 * rho^{{1/2}}) or c_2 is for S_BD4 (which uses b_2 = ...)?")
print(f"    Check pref * M1 = {mp.nstr(pref * M1, 12)}")
print(f"    Check M1 = {mp.nstr(M1, 12)}, M1' = {mp.nstr(M1p, 12)}")
