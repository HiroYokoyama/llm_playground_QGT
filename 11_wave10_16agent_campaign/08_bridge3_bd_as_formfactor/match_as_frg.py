import numpy as np
from scipy import integrate, special, optimize
import mpmath as mp

# 1. Quick high-precision mpmath verification at z=0.01 and z=0.1 (dps=20)
mp.mp.dps = 22
c_mp = [mp.mpf(1), mp.mpf(-9), mp.mpf(16), mp.mpf(-8)]
alpha_mp = mp.pi / 24
pref_mp = mp.mpf(4) / mp.sqrt(6)
gamma_E = mp.euler

def f_s(s):
    return sum(c_mp[n] / mp.factorial(n) * mp.gamma(n + s) for n in range(4))

def df_s(s):
    return sum(c_mp[n] / mp.factorial(n) * mp.gamma(n + s) * mp.digamma(n + s) for n in range(4))

def H(m):
    return sum(mp.mpf(1)/j for j in range(1, m + 1)) if m > 0 else mp.mpf(0)

coeffs = {}
for N in range(1, 6):
    m = N + 1
    s = mp.mpf(m + 1) / 2
    denom = mp.power(2, 2*m - 1) * mp.factorial(m - 1) * mp.factorial(m)
    common = -pref_mp * 4 * mp.pi / denom * alpha_mp**(-s)
    fs, dfs = f_s(s), df_s(s)
    c_log = common * (mp.mpf(1)/8) * fs
    a_N = common * ((mp.mpf(1)/16) * dfs + (mp.mpf(1)/4) * fs * (-mp.log(alpha_mp)/4 - mp.log(2) + gamma_E - (H(m-1)+H(m))/2))
    coeffs[N] = (c_log, a_N)

def F_BD_mp(z):
    k = mp.sqrt(z)
    def integrand(tau):
        u = alpha_mp * tau**4
        poly = 1 - 9*u + 8*u**2 - (mp.mpf(4)/3)*u**3
        return tau**2 * mp.besselk(1, k * tau) * poly * mp.exp(-u)
    I = mp.quad(integrand, [0, 1.0, 3.0, 5.2])
    return pref_mp * (1 - 4 * mp.pi / k * I)

def F_BD_series_mp(z, Nmax=4):
    return sum(z**N * (coeffs[N][0] * mp.log(z) + coeffs[N][1]) for N in range(1, Nmax + 1))

print("=== High-Precision mpmath Check (dps=22) ===")
for zv in [mp.mpf('0.001'), mp.mpf('0.01')]:
    ex = F_BD_mp(zv)
    s4 = F_BD_series_mp(zv, 4)
    s5 = F_BD_series_mp(zv, 5)
    print(f"z={mp.nstr(zv,5)}: exact={mp.nstr(ex,18)}, O(z^4) rel_err={mp.nstr(abs(ex-s4)/abs(ex),4)}, O(z^5) rel_err={mp.nstr(abs(ex-s5)/abs(ex),4)}")

# 2. Quantitatively match h_BD(z) = (z - F_BD(z)) / z^2 = -g_BD(z) against AS FRG form factors
alpha_f = np.pi / 24.0
pref_f = 4.0 / np.sqrt(6.0)

def F_BD_f(z):
    k = np.sqrt(z)
    def integrand(tau):
        u = alpha_f * tau**4
        poly = 1.0 - 9.0*u + 8.0*u**2 - (4.0/3.0)*u**3
        return tau**2 * special.kv(1, k * tau) * poly * np.exp(-u)
    I, _ = integrate.quad(integrand, 0.0, 5.5, epsabs=1e-13, epsrel=1e-13, limit=200)
    return pref_f * (1.0 - 4.0 * np.pi / k * I)

def h_BD(z):
    # Strictly positive effective form factor: h_BD(z) = (1 - F_BD(z)/z) / z
    return (z - F_BD_f(z)) / (z**2)

# Grid on IR/mesoscopic window: z in [0.01, 10.0] (i.e. k*l_eps in [0.1, 3.16])
z_grid = np.logspace(-2, 1, 80)
h_vals = np.array([h_BD(z) for z in z_grid])

# Also test wider window z in [0.01, 100.0]
z_wide = np.logspace(-2, 2, 100)
h_wide = np.array([h_BD(z) for z in z_wide])

def fit_model(name, func, z_arr, y_arr, p0):
    def residuals(p):
        pred = func(z_arr, *p)
        return (pred - y_arr) / y_arr  # relative error
    res = optimize.least_squares(residuals, p0, bounds=(0, np.inf))
    pred = func(z_arr, *res.x)
    rel = (pred - y_arr) / y_arr
    rms = np.sqrt(np.mean(rel**2))
    mx = np.max(np.abs(rel))
    print(f"{name:28s}: params={np.round(res.x, 6)}  RMS_rel={rms*100:6.2f}%  MAX_rel={mx*100:6.2f}%")
    return res.x, rms, mx

# Models (with c = k_match * l_eps so x = z / c^2 = k^2 / k_match^2):
m_pade = lambda z, A, c: A / (1.0 + z / (c**2))
m_tanh = lambda z, A, c: A * np.tanh(z / (c**2)) / (z / (c**2))
m_log  = lambda z, A, c: A * np.log(1.0 + (c**2) / z)

print("\n=== Quantitative Fit of h_BD(z) = (z - F_BD(z))/z^2 on IR/Mesoscopic Window z in [0.01, 10] (k*l_eps in [0.1, 3.16]) ===")
fit_model("Padé A/(1 + z/c^2)", m_pade, z_grid, h_vals, [1.5, 0.5])
fit_model("KRS tanh(z/c^2)/(z/c^2)", m_tanh, z_grid, h_vals, [1.5, 0.5])
fit_model("Log A*ln(1 + c^2/z)", m_log, z_grid, h_vals, [0.39, 1.3])

print("\n=== Quantitative Fit on Wide Window z in [0.01, 100] (k*l_eps in [0.1, 10]) ===")
fit_model("Padé A/(1 + z/c^2)", m_pade, z_wide, h_wide, [1.5, 0.5])
fit_model("KRS tanh(z/c^2)/(z/c^2)", m_tanh, z_wide, h_wide, [1.5, 0.5])
p_log_w, _, _ = fit_model("Log A*ln(1 + c^2/z)", m_log, z_wide, h_wide, [0.39, 1.3])

# Exact parameter-free asymptotic matching for Log model:
#   IR slope: A_IR = c_log_2 = sqrt(6)/(2*pi) = 0.389848
#   IR offset: c_IR = sqrt(z_{2,0}) = exp(-a_2/(2*c_log_2)) = 1.286473
#   UV asymptote: A_UV * c_UV^2 = 1.0 (since h_BD(z) ~ 1/z as z -> inf!)
A_IR = np.sqrt(6) / (2 * np.pi)
c_IR = np.sqrt(np.exp(-float(coeffs[2][1]) / float(coeffs[2][0])))
print("\n=== Exact Parameter-Free Asymptotic Tension (Log Model) ===")
print(f"IR slope A_IR = sqrt(6)/(2*pi) = {A_IR:.6f},  IR scale c_IR = k_match*l_eps = {c_IR:.6f}")
print(f"UV product A_IR * c_IR^2       = {A_IR * c_IR**2:.6f}  (required by UV h_BD ~ 1/z: 1.000000!)")
print(f"Ratio (A_IR * c_IR^2) / 1.0    = {A_IR * c_IR**2:.6f}  (mismatch = {(A_IR * c_IR**2 - 1)*100:+.2f}%)")
