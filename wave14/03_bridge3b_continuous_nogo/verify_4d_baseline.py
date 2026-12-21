import numpy as np
import scipy.special as sp
from scipy import integrate
import mpmath as mp

mp.mp.dps = 30

# Verify BDG 4D L=4 coefficients C = (1, -9, 16, -8)
C_bdg = [1.0, -9.0, 16.0, -8.0]
for s in [0.5, 1.0, 1.5, 2.0, 2.5]:
    val = sum(c * mp.gamma(n + s) / mp.factorial(n) for n, c in enumerate(C_bdg))
    print(f"BDG L=4 M({s}) = {mp.nstr(val, 10)}")

# Sign changes in g_C(u) = 1 - 9u + 8u^2 - (4/3)u^3
roots_bdg = np.roots([-8/6, 16/2, -9, 1])
print("BDG g_C(u) roots:", np.sort(roots_bdg[np.isreal(roots_bdg)].real))

# Compute F(z) for spacelike z = p^2 (where tau = u^(1/4), so absorbing (pi/24)^(-1/4) into l_K)
# I(p) = (1/p) int_0^inf dtau tau^2 K_1(p tau) g(u) e^-u
# With u = tau^4, tau^2 dtau = (1/4) u^(-1/4) du
def F_from_g_spacelike(g_func, z):
    # z = p^2 > 0
    p = np.sqrt(z)
    def integrand_u(u):
        if u <= 0:
            return 0.0
        tau = u**0.25
        return 0.25 * (u**-0.25) * sp.k1(p * tau) * g_func(u) * np.exp(-u) / p
    # Wait: the constant term c0 = -0.5 * int_0^inf u^(0) ln(tau) g(u) e^-u du
    # Actually let's derive c0 carefully using expansion of (1/p) tau^2 K1(p tau):
    # (1/p) tau^2 K1(p tau) = tau/p^2 + (tau^3/2) [ln(p tau/2) + gamma - 1/2] + (p^2 tau^5/16)[ln(p tau/2) + gamma - 5/4] + ...
    # Since M(1/2)=M(1)=M(3/2)=0:
    # c0 = -0.5 * int_0^inf tau^3 ln(tau) g(u) e^-u dtau = -(1/8) * int_0^inf ln(u) * 0.25 g(u) e^-u du
    # norm = (1/16) * int_0^inf tau^5 ln(tau) g(u) e^-u dtau = (1/64) * int_0^inf u^(1/2) ln(u) * 0.25 g(u) e^-u du
    I_raw, _ = integrate.quad(integrand_u, 0, np.inf, limit=200, epsabs=1e-11, epsrel=1e-10)
    return I_raw

def g_bdg(u):
    return 1.0 - 9.0*u + 8.0*u**2 - (4.0/3.0)*u**3

# Exact normalization from M'(s) = d/ds M(s) = int u^(s-1) ln(u) f(u) du
# In terms of tau = u^(1/4), du = 4 tau^3 dtau, tau^3 dtau = (1/4) du, ln(tau) = (1/4) ln(u)
# So:
#   c0 = -(1/2) * (1/4) * (1/4) M'(1) = -(1/32) M'(1)
#   slope = (1/16) * (1/4) * (1/4) M'(3/2) = (1/256) M'(3/2)
def Mprime_bdg(s):
    return sum(c * mp.gamma(n + s) * mp.digamma(n + s) / mp.factorial(n) for n, c in enumerate(C_bdg))

c0 = float(-Mprime_bdg(1) / 32)
slope = float(Mprime_bdg(1.5) / 256)
print(f"BDG L=4: c0 = {c0:.8f}, slope = {slope:.8f}")

# Check F(z)/z -> 1 as z -> 0+
for z in [1e-4, 1e-3, 1e-2, 0.1, 1.0, 5.0]:
    val = (F_from_g_spacelike(g_bdg, z) + c0) / slope
    print(f"  z={z:7.4f}: F(z)={val:12.8f}, F(z)/z={val/z:10.6f}")

# Imaginary part on timelike axis z = -s + i0+ (s > 0):
# For g_C(u) = sum C_n u^n/n!, let's compute Im F(-s + i0+) via numerical Hankel transform
# K1(e^{-i pi/2} x) = -(pi/2)(J1(x) + i Y1(x)) -> Im K1 = -(pi/2) J1(x) (wait: check sign of p = sqrt(z) = -i sqrt(s)!)
# If p = e^{-i pi/2} q (q=sqrt(s)):
# (1/p) K1(p tau) = (i/q) * (-(pi/2))(J1(q tau) + i Y1(q tau)) = (pi/(2q)) (Y1(q tau) - i J1(q tau))
# So Re[(1/p) K1] = (pi/(2q)) Y1(q tau), Im[(1/p) K1] = -(pi/(2q)) J1(q tau)
# Note the sign of slope!
def ImF_from_g(g_func, s, slope):
    q = np.sqrt(s)
    def integrand(u):
        if u <= 0:
            return 0.0
        tau = u**0.25
        return 0.25 * (u**-0.25) * (-0.5 * np.pi / q) * sp.j1(q * tau) * g_func(u) * np.exp(-u)
    val, _ = integrate.quad(integrand, 0, np.inf, limit=400, epsabs=1e-11, epsrel=1e-9)
    return val / slope

print("\nIm F(-s + i0+) for BDG L=4:")
for s in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]:
    imf = ImF_from_g(g_bdg, s, slope)
    print(f"  s={s:6.2f}: Im F = {imf:12.6f}")

# Check exact sign of F(-s+i0+) near s -> 0:
# F(z) = z + c2 z^2 ln(z) + ...
# For z = -s + i0+ = s e^{i pi}, ln(z) = ln(s) + i pi
# So Im F(-s+i0+) ~ pi c2 s^2 as s -> 0!
# Check analytic c2 from expansion of K1(x):
# x^3/16 ln(x/2) => (1/p) tau^2 * (p^3 tau^3 / 16) ln(p tau/2) = p^2 tau^5/16 ln(p tau/2)
# That's the z^1 ln(z) term which was killed by M(3/2)=0.
# The next term is x^5/(16*24) ln(x/2) = x^5/384 ln(x/2) => z^2 tau^7 ln(p)/384
# M(2) = -1, tau^7 dtau = (1/4) u du = (1/4) u^(2-1) du
# ln(p) = (1/2) ln(z)
# So c2 = (1/384) * (1/4) * (1/2) * M(2) / slope = M(2) / (3072 * slope)
c2 = float(-1.0 / (3072.0 * slope))
print(f"\nAnalytic small-s check: c2 = {c2:.6f}, pi*c2 = {np.pi*c2:.6f}")
s_small = 0.01
print(f"  ImF({s_small}) / s^2 = {ImF_from_g(g_bdg, s_small, slope) / s_small**2:.6f} vs pi*c2 = {np.pi*c2:.6f}")
