import numpy as np
from scipy import integrate, special

def P_np(u):
    return 1.0 - 9.0*u + 8.0*u**2 - (4.0/3.0)*u**3

def g_scipy(z):
    w = np.sqrt(z)
    def integrand(tau):
        u = (np.pi/24.0) * tau**4
        return (tau**2) * special.kv(1, w*tau) * P_np(u) * np.exp(-u)
    re, _ = integrate.quad(lambda t: integrand(t).real, 0.0, 5.0, epsabs=1e-11, epsrel=1e-11, limit=200)
    im, _ = integrate.quad(lambda t: integrand(t).imag, 0.0, 5.0, epsabs=1e-11, epsrel=1e-11, limit=200)
    I = (4.0 * np.pi / w) * (re + 1j * im)
    return (4.0 / np.sqrt(6.0)) * (1.0 - I)

# Check behavior along the negative real axis z = -x + i*0^+
print("=== Along negative real axis z = -x + i*1e-4 ===")
for x in [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 22.0, 25.0, 26.0, 28.0, 30.0, 35.0, 40.0, 50.0]:
    z = -x + 1e-4j
    val = g_scipy(z)
    print(f"z = {-x:6.1f} + 1e-4j: g(z) = {val.real:+.6f} {val.imag:+.6f}j, |g| = {abs(val):.6f}")

# Check in the complex plane around z in [-40, 0] x [0.1, 30]
print("\n=== Checking |g(z)| at specific grid in Re in [-40, -10], Im in [0.1, 15] ===")
re_vals = np.linspace(-40, -10, 31)
im_vals = np.linspace(0.5, 15, 30)
best = []
for im in im_vals:
    for re in re_vals:
        v = g_scipy(re + 1j*im)
        best.append((abs(v), re + 1j*im, v))
best.sort(key=lambda x: x[0])
for av, z, v in best[:15]:
    print(f"z = {z.real:+.2f} + {z.imag:.2f}j: g = {v.real:+.5f}{v.imag:+.5f}j, |g| = {av:.5f}")

# Also check larger negative Re(z) up to -100, Im up to 40
print("\n=== Checking |g(z)| in Re in [-100, -30], Im in [0.5, 40] ===")
re_vals2 = np.linspace(-100, -30, 15)
im_vals2 = np.linspace(0.5, 40, 16)
best2 = []
for im in im_vals2:
    for re in re_vals2:
        v = g_scipy(re + 1j*im)
        best2.append((abs(v), re + 1j*im, v))
best2.sort(key=lambda x: x[0])
for av, z, v in best2[:10]:
    print(f"z = {z.real:+.2f} + {z.imag:.2f}j: g = {v.real:+.5f}{v.imag:+.5f}j, |g| = {av:.5f}")
