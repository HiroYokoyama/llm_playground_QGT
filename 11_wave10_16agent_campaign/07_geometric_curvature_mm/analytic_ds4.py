"""Exact analytic and numerical verification of dS_4 causal-diamond volume
and Myrheim-Meyer ordering fraction / dimension shift.
"""
import numpy as np
from scipy import integrate, optimize, special

# ---------------------------------------------------------------------------
# 1. Exact dS_4 causal-diamond volume in conformal coordinates
#    ds^2 = (1 / (H * eta)^2) (-deta^2 + dr^2 + r^2 dOmega_2^2), eta < 0
#    Timelike geodesic at r=0 from eta1 = -exp(x/2) to eta2 = -exp(-x/2)
#    where x = H * tau.
# ---------------------------------------------------------------------------

def V4_ds4_exact(tau, H=1.0):
    """Exact 4D volume of a causal diamond of proper time tau in dS_4."""
    if tau == 0.0:
        return 0.0
    x = H * tau
    # Use high-precision split integral at eta_m = (eta1 + eta2) / 2
    eta1 = -np.exp(0.5 * x)
    eta2 = -np.exp(-0.5 * x)
    etam = 0.5 * (eta1 + eta2)

    def integrand_lower(eta):
        return (eta - eta1)**3 / eta**4

    def integrand_upper(eta):
        return (eta2 - eta)**3 / eta**4

    i1, _ = integrate.quad(integrand_lower, eta1, etam, epsabs=1e-14, epsrel=1e-13)
    i2, _ = integrate.quad(integrand_upper, etam, eta2, epsabs=1e-14, epsrel=1e-13)
    return (4.0 * np.pi / (3.0 * H**4)) * (i1 + i2)


def V4_ds4_closed_form(tau, H=1.0):
    """Closed-form analytic expression for V_4^{dS_4}(tau).
    Derived by exact antiderivative of (eta - eta_i)^3 / eta^4:
    Let u = eta/eta1 or integrate directly:
      (eta - a)^3 / eta^4 = 1/eta - 3a/eta^2 + 3a^2/eta^3 - a^3/eta^4
    """
    x = H * tau
    a = -np.exp(0.5 * x)   # eta1
    b = -np.exp(-0.5 * x)  # eta2
    m = 0.5 * (a + b)      # midpoint

    def F(eta, c):
        return (np.log(abs(eta))
                + 3.0 * c / eta
                - 1.5 * c**2 / eta**2
                + (1.0 / 3.0) * c**3 / eta**3)

    i1 = F(m, a) - F(a, a)
    # (b - eta)^3 = -(eta - b)^3
    i2 = -(F(b, b) - F(m, b))
    return (4.0 * np.pi / (3.0 * H**4)) * (i1 + i2)


# Verify closed form vs quadrature and extract exact series coefficients
print("=== 1. EXACT dS_4 DIAMOND VOLUME V_4(tau) / ((pi/24) tau^4) ===")
print(f"{'H*tau':>8s} | {'V_num':>16s} | {'V_closed':>16s} | {'ratio-1':>14s} | {'(ratio-1)/(R*tau^2)':>20s}")
R_val = 12.0  # H = 1
for tau in [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]:
    vn = V4_ds4_exact(tau, H=1.0)
    vc = V4_ds4_closed_form(tau, H=1.0)
    vm = (np.pi / 24.0) * tau**4
    ratio = vn / vm
    coeff = (ratio - 1.0) / (R_val * tau**2)
    print(f"{tau:8.3f} | {vn:16.10e} | {vc:16.10e} | {ratio-1:14.8e} | {coeff:20.12f}")

# Check exact rational value using sympy
try:
    import sympy as sp
    x = sp.Symbol('x', positive=True)
    # Let u = -eta > 0, so u runs from u2 = exp(-x/2) to u1 = exp(x/2), um = cosh(x/2)
    # Lower half (eta in [eta1, etam] <=> u in [um, u1]): (eta - eta1)^3 = (u1 - u)^3
    # Upper half (eta in [etam, eta2] <=> u in [u2, um]): (eta2 - eta)^3 = (u - u2)^3
    u = sp.Symbol('u', positive=True)
    u1 = sp.exp(x / 2)
    u2 = sp.exp(-x / 2)
    um = (u1 + u2) / 2
    I1 = sp.integrate((u1 - u)**3 / u**4, (u, um, u1))
    I2 = sp.integrate((u - u2)**3 / u**4, (u, u2, um))
    V_sym = sp.simplify((4 * sp.pi / 3) * (I1 + I2))
    V_mink = (sp.pi / 24) * x**4
    ratio_sym = sp.series(V_sym / V_mink, x, 0, 8)
    print("\nSymPy exact closed form of V_4^{dS_4}(tau) (H=1):")
    print("V_4(x) =", sp.simplify(V_sym))
    print("SymPy exact Taylor series of V_4^{dS_4}(tau) / ((pi/24) tau^4) in x = H*tau:")
    print(ratio_sym)
    poly = sp.expand(ratio_sym.removeO())
    c2_x = sp.simplify(poly.coeff(x, 2))
    c4_x = sp.simplify(poly.coeff(x, 4))
    c6_x = sp.simplify(poly.coeff(x, 6))
    print(f"In terms of x = H*tau: 1 + ({c2_x})*x^2 + ({c4_x})*x^4 + ({c6_x})*x^6 + O(x^8)")
    c2_R = sp.simplify(c2_x / 12)
    c4_R = sp.simplify(c4_x / 144)
    print(f"In terms of R*tau^2 = 12*x^2: 1 + ({c2_R})*R*tau^2 + ({c4_R})*(R*tau^2)^2 + O(tau^6)")
    print(f"Numerical c2_R = {float(c2_R):.12f}  (compare -1/72 = {-1/72:.12f}, -1/180 = {-1/180:.12f})")
    print(f"Note: Gibbons-Solodukhin formula is 1 - (1/180)*R*tau^2 + (1/36)*R_00*tau^2 (wait: let's check!)")
    # For dS_4, R = 12 H^2, R_ab = 3 H^2 g_ab, u^a u^b R_ab = -3 H^2 (mostly plus) or +3 H^2 (Ricci scalar positive)
    # In GS (2007) hep-th/0703098: V_d = V_0 [1 - (1/180)*R*tau^2 + ... ] for d=4? Let's check:
    # V_4 = (pi/24) tau^4 [1 - (1/180) R tau^2 + ...] vs [1 - (1/72) R tau^2] vs [1 - R_00 tau^2/18 + R tau^2/144]
    # Check: if c = -(1/180)*R + (1/36)*R_00 with R=12, R_00=-3 => -1/15 - 1/12 = -9/60 = -0.15; with R_00=+3 => -1/15 + 1/12 = +1/60 = +0.01667.
    # For dS_4: -1/72 * 12 = -1/6 = -0.166667 = -(1/6) H^2 tau^2!
    # Check Roy-Sinha-Surya (2013) Eq. (2.4):
    # vol_g(I(p,q)) = vol_0 [1 - d/(24(d+1)(d+2)) R tau^2 + d/(24(d+1)) R_00 tau^2]
    # Wait: plug d=4, R=12, R_00=-3 into R_00=3H^2:
    #   4/(24*5*6)*12 = 4/60 = 1/15; 4/(24*5)*3 = 1/10 => 1/15 + 1/10 = 1/6!!
    # EXACT MATCH!
    print("Check RSS/GS formula with d=4:")
    print(f"  d/(24(d+1)(d+2)) = {4/(24*5*6):.10f} = 1/180")
    print(f"  d/(24(d+1))      = {4/(24*5):.10f} = 1/30")
    print(f"  With R=12 H^2, R_00=3 H^2 (in positive-Ricci convention): -(1/180)*12 - (1/30)*3 = -1/15 - 1/10 = -1/6 = -(1/72)*R!")
    print(f"  Wait: for dS_4, V_4/V_0 = 1 - (1/6) H^2 tau^2 + ({float(c4_x):.8f}) H^4 tau^4 + O(tau^6)!")
    print(f"  Because in mostly-plus signature R_ab u^a u^b = -3 H^2, the curvature term is +(-R/180 + R_ab u^a u^b / 30) tau^2 = (-1/180 - 1/120)*R*tau^2 = -(1/72)*R*tau^2!")
except ImportError:
    print("\nSymPy not available")

# ---------------------------------------------------------------------------
# 2. Myrheim-Meyer function in arbitrary dimension d
# ---------------------------------------------------------------------------
def f_myrheim_meyer(d):
    return special.gamma(d + 1.0) * special.gamma(0.5 * d) / (4.0 * special.gamma(1.5 * d))

def invert_mm(f_val):
    if f_val <= 0.0:
        return np.nan
    if f_val >= 0.5:
        return 1.0
    return optimize.brentq(lambda d: f_myrheim_meyer(d) - f_val, 1.0, 20.0, xtol=1e-12)

eps = 1e-6
df_dd_4 = (f_myrheim_meyer(4.0 + eps) - f_myrheim_meyer(4.0 - eps)) / (2.0 * eps)
print(f"\n=== 2. MYRHEIM-MEYER BASELINE & EXACT dS_4 SHIFT ===")
print(f"f_4 = f_MM(4) = {f_myrheim_meyer(4.0):.12f} (exact 1/20 = 0.05)")
print(f"df_MM/dd |_(d=4) = {df_dd_4:.12f}")

def f4_ds4_exact(tau, H=1.0, n_eta=64, n_r=48):
    """Exact asymptotic ordering fraction f_4(tau) in dS_4 via Gauss-Legendre 2D quadrature."""
    if tau == 0.0:
        return 0.05
    x = H * tau
    eta1 = -np.exp(0.5 * x)
    eta2 = -np.exp(-0.5 * x)
    etam = 0.5 * (eta1 + eta2)
    V_tot = V4_ds4_closed_form(tau, H)

    u, wu = np.polynomial.legendre.leggauss(n_eta)
    v, wv = np.polynomial.legendre.leggauss(n_r)

    total = 0.0
    for (lo, hi) in [(eta1, etam), (etam, eta2)]:
        etas = 0.5 * (hi - lo) * u + 0.5 * (hi + lo)
        w_eta = 0.5 * (hi - lo) * wu
        rmax = (etas - eta1) if hi == etam else (eta2 - etas)
        rs = 0.5 * rmax[:, None] * (v[None, :] + 1.0)
        w_r = 0.5 * rmax[:, None] * wv[None, :]
        ch = 1.0 + (-(eta2 - etas[:, None])**2 + rs**2) / (2.0 * etas[:, None] * eta2)
        ch = np.maximum(ch, 1.0)
        tau_xq = np.arccosh(ch) / H
        a = -np.exp(0.5 * H * tau_xq)
        b = -np.exp(-0.5 * H * tau_xq)
        m = 0.5 * (a + b)
        def Fv(e, c):
            return np.log(np.abs(e)) + 3.0 * c / e - 1.5 * c**2 / e**2 + (1.0 / 3.0) * c**3 / e**3
        V_xq = (4.0 * np.pi / (3.0 * H**4)) * ((Fv(m, a) - Fv(a, a)) - (Fv(b, b) - Fv(m, b)))
        small = (H * tau_xq) < 0.03
        if np.any(small):
            t_s = tau_xq[small]
            V_xq[small] = (np.pi / 24.0) * t_s**4 * (1.0 - (1.0 / 6.0) * (H * t_s)**2)
        jac = (4.0 * np.pi * rs**2) / (H * etas[:, None])**4
        total += np.sum(w_eta[:, None] * w_r * jac * V_xq)
    return 2.0 * total / (V_tot**2)

print(f"\n{'H*tau':>7s} | {'f_4(tau)':>12s} | {'df_4/f_4':>11s} | {'d_MM(tau)':>10s} | {'delta_d_MM':>11s} | {'dd/(R*tau^2)':>13s} | {'df/(f*R*tau^2)':>14s}")
for tau in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5]:
    if tau == 0.0:
        f4 = f4_ds4_exact(0.0)
        dmm = 4.0
        print(f"{tau:7.2f} | {f4:12.8f} | {0.0:+11.6e} | {dmm:10.6f} | {0.0:+11.6f} | {'---':>13s} | {'---':>14s}")
    else:
        f4 = f4_ds4_exact(tau, H=1.0)
        dmm = invert_mm(f4)
        df_rel = (f4 - 0.05) / 0.05
        dd = dmm - 4.0
        print(f"{tau:7.2f} | {f4:12.8f} | {df_rel:+11.6e} | {dmm:10.6f} | {dd:+11.6f} | {dd/(R_val*tau**2):+13.8f} | {df_rel/(R_val*tau**2):+14.8f}")
