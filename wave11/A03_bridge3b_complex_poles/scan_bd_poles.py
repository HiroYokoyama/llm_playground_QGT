import numpy as np
from scipy import integrate, special
import mpmath as mp

# Fast scipy version for initial verification and complex plane scan
def P_np(u):
    return 1.0 - 9.0*u + 8.0*u**2 - (4.0/3.0)*u**3

def g_scipy(z):
    w = np.sqrt(z)
    def integrand_re(tau):
        u = (np.pi/24.0) * tau**4
        val = (tau**2) * special.kv(1, w*tau) * P_np(u) * np.exp(-u)
        return np.real(val)
    def integrand_im(tau):
        u = (np.pi/24.0) * tau**4
        val = (tau**2) * special.kv(1, w*tau) * P_np(u) * np.exp(-u)
        return np.imag(val)
    # Note exp(-u) is < 1e-16 for tau > 4.2
    re, _ = integrate.quad(integrand_re, 0.0, 5.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    im, _ = integrate.quad(integrand_im, 0.0, 5.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    I = (4.0 * np.pi / w) * (re + 1j * im)
    return (4.0 / np.sqrt(6.0)) * (1.0 - I)

def gprime_scipy(z):
    w = np.sqrt(z)
    def integrand_re(tau):
        u = (np.pi/24.0) * tau**4
        val = (tau**4) * special.kv(2, w*tau) * P_np(u) * np.exp(-u)
        return np.real(val)
    def integrand_im(tau):
        u = (np.pi/24.0) * tau**4
        val = (tau**4) * special.kv(2, w*tau) * P_np(u) * np.exp(-u)
        return np.imag(val)
    re, _ = integrate.quad(integrand_re, 0.0, 5.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    im, _ = integrate.quad(integrand_im, 0.0, 5.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    return (4.0 / np.sqrt(6.0)) * (2.0 * np.pi / z) * (re + 1j * im)

print("=== IR Verification on positive real z ===")
for z in [1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]:
    val = g_scipy(z)
    print(f"z = {z:8.4g}: g(z) = {val.real:+.12f}, g(z)/z = {(val/z).real:+.12f}")

# Check UV limit as z -> +inf: I(z) -> 0, so g(z) -> 4/sqrt(6)
print(f"\n4/sqrt(6) = {4.0/np.sqrt(6.0):.12f}")

# Scan complex upper half-plane (principal sheet, 0 < arg(z) < pi)
print("\n=== Scanning upper half-plane (Re(z) in [-20, 10], Im(z) in [0.1, 20]) ===")
re_vals = np.linspace(-15, 5, 41)
im_vals = np.linspace(0.2, 15, 31)
grid = np.zeros((len(im_vals), len(re_vals)), dtype=complex)
for i, im in enumerate(im_vals):
    for j, re in enumerate(re_vals):
        grid[i, j] = g_scipy(re + 1j*im)

# Find local minima of |g(z)|
abs_grid = np.abs(grid)
candidates = []
for i in range(1, len(im_vals)-1):
    for j in range(1, len(re_vals)-1):
        v = abs_grid[i, j]
        if v < np.min(abs_grid[i-1:i+2, j-1:j+2]) + 1e-15 and v == np.min(abs_grid[i-1:i+2, j-1:j+2]):
            if v < 0.5:
                candidates.append((v, re_vals[j] + 1j*im_vals[i]))
candidates.sort()
print("Local minima of |g(z)| in UHP:")
for v, zc in candidates[:10]:
    print(f"  z = {zc.real:+.4f} + {zc.imag:.4f}j, |g(z)| = {v:.6e}")

# Also scan wider in Re(z) in [-50, 20], Im(z) in [0.5, 50]
re_vals2 = np.linspace(-50, 20, 36)
im_vals2 = np.linspace(1.0, 50, 26)
abs_grid2 = np.zeros((len(im_vals2), len(re_vals2)))
for i, im in enumerate(im_vals2):
    for j, re in enumerate(re_vals2):
        abs_grid2[i, j] = abs(g_scipy(re + 1j*im))
cands2 = []
for i in range(1, len(im_vals2)-1):
    for j in range(1, len(re_vals2)-1):
        v = abs_grid2[i, j]
        if v == np.min(abs_grid2[i-1:i+2, j-1:j+2]) and v < 0.8:
            cands2.append((v, re_vals2[j] + 1j*im_vals2[i]))
cands2.sort()
print("\nWider scan local minima:")
for v, zc in cands2[:10]:
    print(f"  z = {zc.real:+.4f} + {zc.imag:.4f}j, |g(z)| = {v:.6e}")
