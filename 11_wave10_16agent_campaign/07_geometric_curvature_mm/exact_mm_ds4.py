"""Quick exact verification of dS_4 closed-form V4 series and Myrheim-Meyer shift."""
import numpy as np
from scipy import optimize, special
import sympy as sp

y = sp.Symbol('y', positive=True)
expr = 2 * sp.log(sp.cosh(y)) - sp.tanh(y)**2
ser = sp.series(expr / (y**4 / 2), y, 0, 8)
print("Exact series of V_4(tau) / ((pi/24) tau^4) in y = H*tau/2:")
print(ser)
x = sp.Symbol('x', positive=True)
ser_x = sp.series(ser.removeO().subs(y, x / 2), x, 0, 8)
print("In x = H*tau:")
print(ser_x)
print("With c4_x =", sp.expand(ser_x.removeO()).coeff(x, 4), "=", float(sp.expand(ser_x.removeO()).coeff(x, 4)))
print("With c6_x =", sp.expand(ser_x.removeO()).coeff(x, 6), "=", float(sp.expand(ser_x.removeO()).coeff(x, 6)))
print("In R*tau^2 = 12*x^2: c2_R =", sp.Rational(-1, 6) / 12, "c4_R =", sp.expand(ser_x.removeO()).coeff(x, 4) / 144)

def V4_ds4(tau, H=1.0):
    y = 0.5 * H * tau
    scalar = np.isscalar(y)
    y = np.asarray(y, dtype=np.float64)
    out = np.empty_like(y)
    small = y < 0.05
    if np.any(small):
        x = 2.0 * y[small]
        out[small] = (np.pi / 24.0) * (x / H)**4 * (1.0 - x**2 / 6.0 + 11.0 * x**4 / 480.0 - 41.0 * x**6 / 15120.0)
    if np.any(~small):
        yl = y[~small]
        out[~small] = (4.0 * np.pi / (3.0 * H**4)) * (2.0 * np.log(np.cosh(yl)) - np.tanh(yl)**2)
    return float(out) if scalar else out

# Verify V4_ds4 against exact quad at tau=0.5, 1.0, 2.0
def f_myrheim_meyer(d):
    """Exact Myrheim-Meyer ordering fraction f_d = 2 R_rel / (n(n-1)) = Gamma(d+1) Gamma(d/2) / (2 Gamma(3d/2))."""
    return special.gamma(d + 1.0) * special.gamma(0.5 * d) / (2.0 * special.gamma(1.5 * d))

def invert_mm(f_val):
    return optimize.brentq(lambda d: f_myrheim_meyer(d) - f_val, 1.0, 20.0, xtol=1e-12)

def f4_ds4_exact(tau, H=1.0, n_eta=64, n_r=48):
    if tau == 0.0:
        return 0.10
    x = H * tau
    eta1 = -np.exp(0.5 * x)
    eta2 = -np.exp(-0.5 * x)
    etam = 0.5 * (eta1 + eta2)
    V_tot = V4_ds4(tau, H)
    u, wu = np.polynomial.legendre.leggauss(n_eta)
    v, wv = np.polynomial.legendre.leggauss(n_r)
    total = 0.0
    for (lo, hi) in [(eta1, etam), (etam, eta2)]:
        etas = 0.5 * (hi - lo) * u + 0.5 * (hi + lo)
        w_eta = 0.5 * (hi - lo) * wu
        rmax = (etas - eta1) if hi == etam else (eta2 - etas)
        rs = 0.5 * rmax[:, None] * (v[None, :] + 1.0)
        w_r = 0.5 * rmax[:, None] * wv[None, :]
        ch = 1.0 + ((eta2 - etas[:, None])**2 - rs**2) / (2.0 * etas[:, None] * eta2)
        ch = np.maximum(ch, 1.0)
        tau_xq = np.arccosh(ch) / H
        V_xq = V4_ds4(tau_xq, H)
        jac = (4.0 * np.pi * rs**2) / (H * etas[:, None])**4
        total += np.sum(w_eta[:, None] * w_r * jac * V_xq)
    return 2.0 * total / (V_tot**2)

print("\n=== EXACT dS_4 ORDERING FRACTION f_4(tau) & MYRHEIM-MEYER SHIFT delta_d_MM(tau) ===")
print(f"f_MM(2) = {f_myrheim_meyer(2.0):.6f} (1/2), f_MM(3) = {f_myrheim_meyer(3.0):.6f} (8/35), f_MM(4) = {f_myrheim_meyer(4.0):.6f} (1/10)")
print(f"{'H*tau':>7s} | {'f_4(tau)':>12s} | {'df_4/f_4':>11s} | {'d_MM(tau)':>10s} | {'delta_d_MM':>11s} | {'dd/(R*tau^2)':>13s} | {'df/(f*R*tau^2)':>14s}")
R_val = 12.0
for tau in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]:
    f4 = f4_ds4_exact(tau, H=1.0)
    if tau == 0.0:
        print(f"{tau:7.2f} | {f4:12.8f} | {0.0:+11.6e} | {4.0:10.6f} | {0.0:+11.6f} | {'---':>13s} | {'---':>14s}")
    else:
        dmm = invert_mm(f4)
        df_rel = (f4 - 0.10) / 0.10
        dd = dmm - 4.0
        print(f"{tau:7.2f} | {f4:12.8f} | {df_rel:+11.6e} | {dmm:10.6f} | {dd:+11.6f} | {dd/(R_val*tau**2):+13.8f} | {df_rel/(R_val*tau**2):+14.8f}")
