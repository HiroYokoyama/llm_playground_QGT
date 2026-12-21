import mpmath as mp
import numpy as np
from scipy import integrate, special

mp.mp.dps = 35

c = [mp.mpf(1), mp.mpf(-9), mp.mpf(16), mp.mpf(-8)]
alpha = mp.pi / 24
pref = mp.mpf(4) / mp.sqrt(6)
gamma_E = mp.euler

def f_s(s):
    return sum(c[n] / mp.factorial(n) * mp.gamma(n + s) for n in range(4))

def df_s(s):
    return sum(c[n] / mp.factorial(n) * mp.gamma(n + s) * mp.digamma(n + s) for n in range(4))

def H(m):
    if m <= 0:
        return mp.mpf(0)
    return sum(mp.mpf(1)/j for j in range(1, m + 1))

print("=== Exact Analytic Coefficients of l_eps^2 F_BD(z) = z + sum_{N>=2} z^N [ c_log_N * ln(z) + a_N ] ===")
print("  (where z = k^2 l_eps^2; b_N = 2*c_log_N is coeff of ln(k*l_eps) = 0.5*ln(z))\n")

coeffs = {}
for N in range(0, 6):
    m = N + 1
    s = mp.mpf(m + 1) / 2
    denom = mp.power(2, 2*m - 1) * mp.factorial(m - 1) * mp.factorial(m)
    common = -pref * 4 * mp.pi / denom * alpha**(-s)
    fs = f_s(s)
    dfs = df_s(s)
    c_log = common * (mp.mpf(1)/4) * fs * (mp.mpf(1)/2)
    b_k = 2 * c_log
    a_N = common * ((mp.mpf(1)/16) * dfs + (mp.mpf(1)/4) * fs * (-mp.log(alpha)/4 - mp.log(2) + gamma_E - (H(m-1)+H(m))/2))
    if N == 0:
        a_N += pref
    coeffs[N] = (c_log, b_k, a_N)
    print(f"N={N} (z^{N}, m={m}, s={s}):")
    print(f"  f_s(s)                          = {mp.nstr(fs, 18)}")
    print(f"  c_log_{N} [coeff of ln(z)]      = {mp.nstr(c_log, 20)}")
    print(f"  b_{N}     [coeff of ln(k*l)]    = {mp.nstr(b_k, 20)}")
    print(f"  a_{N}     [pure z^{N} coeff]     = {mp.nstr(a_N, 20)}")
    if N >= 2:
        z0 = mp.exp(-a_N / c_log)
        print(f"  z_{N},0 = exp(-a_{N}/c_log_{N}) = {mp.nstr(z0, 12)}  (k_{N},0 * l_eps = {mp.nstr(mp.sqrt(z0), 12)})")
    print()

# Fast exact analytic closed-form check for N=2 (s=2), N=3 (s=5/2), N=4 (s=3)
print("=== Closed-form symbolic checks ===")
# For N=2: s=2, m=3, f_s(2) = -1
# c_log_2 = -(4/sqrt(6)) * 4*pi / (2^5 * 2! * 3!) * (24/pi)^2 * (1/4)*(-1)*(1/2)
#         = (4/sqrt(6)) * (4*pi / 384) * (576 / pi^2) * (1/8)
#         = (4/sqrt(6)) * (6 / pi) * (1/8) = 3 / (pi * sqrt(6)) = sqrt(6) / (2 * pi)
c_log_2_exact = mp.sqrt(6) / (2 * mp.pi)
print(f"c_log_2 exact = sqrt(6)/(2*pi) = {mp.nstr(c_log_2_exact, 20)}  diff = {mp.nstr(coeffs[2][0] - c_log_2_exact, 6)}")
# For N=3: s=5/2, m=4, f_s(5/2) = -4 * Gamma(5/2) = -4 * (3/4)*sqrt(pi) = -3*sqrt(pi)
c_log_3_exact = -pref * 4 * mp.pi / (128 * 6 * 24) * (24/mp.pi)**(mp.mpf(5)/2) * (mp.mpf(1)/8) * (-3*mp.sqrt(mp.pi))
print(f"c_log_3 diff  = {mp.nstr(coeffs[3][0] - c_log_3_exact, 6)}")

# Fast numerical check using scipy float64 (accurate to ~1e-14!)
c_f = np.array([1.0, -9.0, 16.0, -8.0])
alpha_f = np.pi / 24.0
pref_f = 4.0 / np.sqrt(6.0)

def F_BD_scipy(z):
    k = np.sqrt(z)
    def integrand(tau):
        u = alpha_f * tau**4
        poly = 1.0 - 9.0*u + 8.0*u**2 - (4.0/3.0)*u**3
        return tau**2 * special.kv(1, k * tau) * poly * np.exp(-u)
    I, err = integrate.quad(integrand, 0.0, 5.5, epsabs=1e-14, epsrel=1e-14, limit=200)
    return pref_f * (1.0 - 4.0 * np.pi / k * I)

def F_BD_series(z, Nmax=4):
    res = 0.0
    for N in range(1, Nmax + 1):
        c_log, _, a_N = coeffs[N]
        res += (z**N) * (float(c_log) * np.log(z) + float(a_N))
    return res

print("\n=== Numerical Verification: Scipy Quadrature vs Series up to O(z^4) ===")
for z_val in [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0]:
    ex = F_BD_scipy(z_val)
    s4 = F_BD_series(z_val, 4)
    s5 = F_BD_series(z_val, 5)
    print(f"z={z_val:<7g}  exact={ex: .14e}  O(z^4)={s4: .14e}  rel_err4={abs(ex-s4)/abs(ex):.3e}  rel_err5={abs(ex-s5)/abs(ex):.3e}")

print("\n=== Full Profile of F_BD(z) and Effective Form Factor g_BD(z) = (F_BD(z) - z)/z^2 ===")
print(f"{'z':>8s} {'k*l_eps':>8s} {'F_BD(z)':>13s} {'F_BD(z)/z':>11s} {'g_BD(z)':>12s} {'UV_asymp':>12s}")
for z_val in [1e-3, 1e-2, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
    ex = F_BD_scipy(z_val)
    g = (ex - z_val) / (z_val**2)
    uv = pref_f * (1.0 - 8.0*np.pi / z_val**2)
    print(f"{z_val:8.4f} {np.sqrt(z_val):8.4f} {ex:13.8f} {ex/z_val:11.6f} {g:12.6f} {uv:12.6f}")
