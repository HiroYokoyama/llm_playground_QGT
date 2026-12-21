import numpy as np
import mpmath as mp
from scipy import integrate, special, optimize

# ============================================================
# Part 1: Exact 4D Benincasa-Dowker Dispersion & Kallen-Lehmann
# ============================================================

# 4D Benincasa-Dowker polynomial P_BD(u) = sum c_n/n! u^n
# with c = [1, -9, 16, -8]
C_BD = [1.0, -9.0, 16.0, -8.0]
P_BD_COEFFS = [C_BD[n] / mp.factorial(n) for n in range(len(C_BD))]
PREF_4D = 4.0 / np.sqrt(6.0)
INV_PREF_4D = np.sqrt(6.0) / 4.0

def eval_poly(coeffs, u):
    # Horner's method (works for float, complex, mpmath)
    res = 0
    for c in reversed(coeffs):
        res = res * u + c
    return res

def g_BD_mp(z, coeffs=P_BD_COEFFS, dps=30):
    with mp.workdps(dps):
        z = mp.mpc(z)
        sqz = mp.sqrt(z)
        pref = 4 * mp.pi / sqz
        def integrand(tau):
            u = mp.pi / 24 * tau**4
            return tau**2 * mp.besselk(1, sqz * tau) * eval_poly(coeffs, u) * mp.exp(-u)
        val = mp.quad(integrand, [0, mp.inf])
        return 4 / mp.sqrt(6) * (1 - pref * val)

def dg_BD_mp(z, coeffs=P_BD_COEFFS, dps=30):
    """Exact derivative g'(z).
    d/dz [ K_1(sqrt(z)*tau) / sqrt(z) ] = -tau / (2*z) * K_2(sqrt(z)*tau).
    Check: d/dx [x^{-1} K_1(x)] = -x^{-1} K_2(x). With x = sqrt(z)*tau,
    K_1(x)/sqrt(z) = tau * x^{-1} K_1(x), derivative wrt z is
    tau * (-x^{-1} K_2(x)) * (tau / (2*sqrt(z))) = -tau / (2*z) * K_2(sqrt(z)*tau).
    """
    with mp.workdps(dps):
        z = mp.mpc(z)
        sqz = mp.sqrt(z)
        def integrand(tau):
            u = mp.pi / 24 * tau**4
            return tau**3 * mp.besselk(2, sqz * tau) * eval_poly(coeffs, u) * mp.exp(-u)
        val = mp.quad(integrand, [0, mp.inf])
        # minus sign in g cancels minus sign in derivative -> + 2*pi/z * val
        return 4 / mp.sqrt(6) * (2 * mp.pi / z * val)

def g_BD_cut_mp(sigma, coeffs=P_BD_COEFFS, dps=30):
    """Evaluate g_BD(-sigma + i*0^+) for sigma > 0 using exact J_1, Y_1 representation."""
    with mp.workdps(dps):
        s = mp.mpf(sigma)
        sqs = mp.sqrt(s)
        # Re part uses Y_1, Im part uses J_1
        def int_re(tau):
            u = mp.pi / 24 * tau**4
            return tau**2 * mp.bessely(1, sqs * tau) * eval_poly(coeffs, u) * mp.exp(-u)
        def int_im(tau):
            u = mp.pi / 24 * tau**4
            return tau**2 * mp.besselj(1, sqs * tau) * eval_poly(coeffs, u) * mp.exp(-u)
        # For large sigma, subdivide to resolve oscillations
        # Upper limit where exp(-pi/24 * tau^4) < 1e-35: tau ~ 5.5
        tau_max = mp.mpf('6.0')
        # Number of oscillations roughly sqs * tau_max / (2*pi)
        n_osc = int(float(sqs * tau_max / (2 * mp.pi)))
        if n_osc < 1:
            pts = [0, mp.mpf('0.5'), mp.mpf('1.5'), mp.mpf('3.0'), tau_max]
        else:
            n_seg = min(max(n_osc * 2, 8), 80)
            pts = [tau_max * k / n_seg for k in range(n_seg + 1)]
        val_re = mp.quad(int_re, pts)
        val_im = mp.quad(int_im, pts)
        c = 4 / mp.sqrt(6)
        fac = 2 * mp.pi**2 / sqs
        return c * (1 - fac * val_re), c * (-fac * val_im)

def g_BD_cut_fast(sigma, coeffs_float):
    """Fast double-precision evaluation of g_BD(-sigma + i*0^+) using scipy."""
    sqs = np.sqrt(sigma)
    tau_max = 5.5
    def f_re(tau):
        u = (np.pi / 24.0) * tau**4
        p = 0.0
        for c in reversed(coeffs_float):
            p = p * u + c
        return tau**2 * special.y1(sqs * tau) * p * np.exp(-u)
    def f_im(tau):
        u = (np.pi / 24.0) * tau**4
        p = 0.0
        for c in reversed(coeffs_float):
            p = p * u + c
        return tau**2 * special.j1(sqs * tau) * p * np.exp(-u)
    # Adaptive quad with limit proportional to oscillations
    n_osc = int(sqs * tau_max / (2 * np.pi))
    limit = max(200, n_osc * 15)
    # Split interval at moderate points for stability when sigma is large
    if sigma > 100:
        # Substitute x = sqs * tau, use small-x and bulk
        # Actually splitting tau into segments of width ~ 2*pi/sqs works great
        step = np.pi / sqs
        edges = np.arange(0, tau_max + step, step)
        edges[-1] = tau_max
        val_re = 0.0
        val_im = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            r, _ = integrate.quad(f_re, a, b, epsabs=1e-13, epsrel=1e-12, limit=100)
            i, _ = integrate.quad(f_im, a, b, epsabs=1e-13, epsrel=1e-12, limit=100)
            val_re += r
            val_im += i
    else:
        val_re, _ = integrate.quad(f_re, 0.0, tau_max, epsabs=1e-13, epsrel=1e-12, limit=limit)
        val_im, _ = integrate.quad(f_im, 0.0, tau_max, epsabs=1e-13, epsrel=1e-12, limit=limit)
    fac = 2.0 * np.pi**2 / sqs
    return PREF_4D * (1.0 - fac * val_re), PREF_4D * (-fac * val_im)

def rho_BD_fast(sigma, coeffs_float):
    gr, gi = g_BD_cut_fast(sigma, coeffs_float)
    # 1 / (gr + i*gi) = (gr - i*gi)/(gr^2 + gi^2)
    # rho = -(1/pi) Im[1/g] = (1/pi) * gi / (gr^2 + gi^2)
    return (1.0 / np.pi) * gi / (gr**2 + gi**2)

if __name__ == "__main__":
    print("=== 1. VERIFY 4D BD ZERO & RESIDUE (30 digits) ===")
    mp.mp.dps = 30
    z_init = mp.mpc('-25.384041310113', '3.795224816944')
    zeta4 = mp.findroot(lambda z: g_BD_mp(z, P_BD_COEFFS, 30), z_init, tol=1e-25)
    dg_val = dg_BD_mp(zeta4, P_BD_COEFFS, 30)
    R_BD = 1 / dg_val
    print(f"zeta_4       = {mp.nstr(zeta4, 18)}")
    print(f"|g(zeta_4)|  = {mp.nstr(abs(g_BD_mp(zeta4, P_BD_COEFFS, 30)), 6)}")
    print(f"g'(zeta_4)   = {mp.nstr(dg_val, 15)}")
    print(f"R_BD = 1/g'  = {mp.nstr(R_BD, 15)}")
    print(f"|R_BD|       = {mp.nstr(abs(R_BD), 12)}")
    print(f"arg(R_BD)    = {mp.nstr(mp.arg(R_BD) * 180 / mp.pi, 10)} deg")
    print(f"1 + 2*Re(R)  = {mp.nstr(1 + 2*mp.re(R_BD), 12)}")

    # Compare with Wave 11 quantities
    k_LW = mp.sqrt(abs(zeta4))
    M = mp.re(mp.sqrt(-zeta4))
    Gamma_over_M = -2 * mp.im(mp.sqrt(-zeta4)) / M  # Wait check sign of sqrt(-zeta4)
    sq_neg_z = mp.sqrt(-zeta4)
    # m_pole = M - i Gamma/2 => Gamma/M = 2 |Im| / Re
    Gamma_over_M = 2 * abs(mp.im(sq_neg_z)) / abs(mp.re(sq_neg_z))
    theta = mp.arg(-zeta4) # in (0, pi)
    alpha_BD = 2 * (1 - theta / mp.pi) # Wait check: alpha in (0,2), near 2 when theta -> 0
    print(f"k_LW*l_eps   = {mp.nstr(k_LW, 12)}")
    print(f"M*l_eps      = {mp.nstr(abs(mp.re(sq_neg_z)), 12)}")
    print(f"Gamma/M      = {mp.nstr(Gamma_over_M, 12)}")
    print(f"theta=arg(-z)= {mp.nstr(theta, 12)} rad = {mp.nstr(theta*180/mp.pi, 10)} deg")
    print(f"alpha_BD     = {mp.nstr(2*(1 - theta/mp.pi), 12)}  (note: pi/2 - theta or 2*(1-theta/pi)?)")
    # Also check alpha from Form A: g(z) ~ z / (1 + ...) or z*(1 + (-z)^alpha)
    print(f"Check 2 - 2*theta/pi = {mp.nstr(2 - 2*theta/mp.pi, 12)}")
    print(f"Check 2 - theta/pi   = {mp.nstr(2 - theta/mp.pi, 12)}")

    print("\n=== 2. CHECK CUT VALUES: mpmath vs scipy ===")
    coeffs_f = [float(c) for c in P_BD_COEFFS]
    for s in [0.01, 0.1, 1.0, 5.0, 20.0, 25.0, 50.0, 100.0]:
        gr_m, gi_m = g_BD_cut_mp(s, P_BD_COEFFS, 25)
        gr_f, gi_f = g_BD_cut_fast(s, coeffs_f)
        rho_m = float((1 / mp.pi) * gi_m / (gr_m**2 + gi_m**2))
        rho_f = rho_BD_fast(s, coeffs_f)
        print(f"sigma={s:6.2f}  rho_mp={rho_m:+.12e}  rho_sp={rho_f:+.12e}  diff={abs(rho_m-rho_f):.2e}")

    print("\n=== 3. CHECK SMALL-sigma AND LARGE-sigma ASYMPTOTICS ===")
    for s in [1e-4, 1e-3, 1e-2, 1e-1]:
        gr, gi = g_BD_cut_fast(s, coeffs_f)
        rho = rho_BD_fast(s, coeffs_f)
        print(f"sigma={s:.0e}  gr={gr:+.6e}  gi={gi:+.6e}  rho={rho:+.6e}  rho*s={rho*s:+.6e}")
    for s in [500, 1000, 2000, 5000]:
        gr, gi = g_BD_cut_fast(s, coeffs_f)
        rho = rho_BD_fast(s, coeffs_f)
        print(f"sigma={s:5d}   gr={gr:+.6e}  gi={gi:+.6e}  rho={rho:+.6e}  rho*s^3={rho*s**3:+.6e}")
