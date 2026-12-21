#!/usr/bin/env python3
"""
Wave 16 Agent 8 — Script 3 (refined): Rotating F_5^PF QNM Frequency Shifts
Computes:
  1. Exact equatorial prograde photon sphere (r_ph, b_c, Omega_ph, lambda_L)
     and eikonal QNM omega_220^eik = 2*Omega_ph - i*0.5*lambda_L.
  2. Verified Iyer-Will (1987) 3rd-order WKB for the exact separable s=0, l=m=2
     radial potential (benchmarked against Schwarzschild 0.4836 - 0.0968i).
  3. Shift scaling delta_omega_220 / omega_Kerr vs (ell/M)^2 at fixed a/M
     and along a -> a_max(ell/M) (evaluated at a = 0.995 * a_max for clean r_ph > r_+).
"""
import numpy as np
from scipy import optimize
from wave16_f5pf_geometry import (
    Delta, dDelta, find_extremal_a, horizons_and_ergo
)
from wave16_superradiance_s0 import spheroidal_A_lm, V_eff_s0

def R_null(r, b, a, ell):
    D = Delta(r, a, ell)
    return (r*r + a*a - a*b)**2 - D * (b - a)**2

def photon_sphere_prograde(a, ell):
    _, rp, _, _, _, _ = horizons_and_ergo(a, ell)
    r_start = rp + 1e-5 if not np.isnan(rp) else 0.2

    def b_of_r(r):
        D = Delta(r, a, ell)
        sD = np.sqrt(max(D, 0.0))
        return (r*r + a*a + a*sD) / (a + sD)

    def eq_rph(r):
        D = Delta(r, a, ell)
        if D <= 0.0:
            return 1.0
        sD = np.sqrt(D)
        dD = dDelta(r, a, ell)
        b = (r*r + a*a + a*sD) / (a + sD)
        return 4.0 * r * (r*r + a*a - a*b) - dD * (b - a)**2

    rs = np.linspace(r_start, 3.8, 5000)
    vals = np.array([eq_rph(r) for r in rs])
    r_ph = None
    for i in range(len(rs) - 1):
        if vals[i] * vals[i+1] < 0.0:
            r_cand = optimize.brentq(eq_rph, rs[i], rs[i+1], xtol=1e-13)
            b_cand = b_of_r(r_cand)
            h = 1e-5
            Rpp = (R_null(r_cand + h, b_cand, a, ell)
                   - 2.0 * R_null(r_cand, b_cand, a, ell)
                   + R_null(r_cand - h, b_cand, a, ell)) / (h * h)
            if Rpp > 0:
                r_ph = r_cand
    if r_ph is None:
        return np.nan, np.nan, np.nan, np.nan

    b_c = b_of_r(r_ph)
    Om_ph = 1.0 / b_c
    h = 1e-5
    Rpp = (R_null(r_ph + h, b_c, a, ell)
           - 2.0 * R_null(r_ph, b_c, a, ell)
           + R_null(r_ph - h, b_c, a, ell)) / (h * h)
    D_ph = Delta(r_ph, a, ell)
    h2 = r_ph * r_ph + a * a
    F_ph = (h2 * (h2 - a * b_c)) / D_ph + a * (b_c - a)
    lam_L = np.sqrt(Rpp / 2.0) / F_ph
    return r_ph, b_c, Om_ph, lam_L

def dr_drstar(r, a, ell):
    return Delta(r, a, ell) / (r*r + a*a)

def derivs_rstar(func, r, a, ell, max_order=6, h_step=0.05):
    n_half = 4
    r_grid = np.zeros(2 * n_half + 1)
    r_grid[n_half] = r

    def rk4_step(r0, ds):
        def f(rv): return dr_drstar(rv, a, ell)
        k1 = f(r0)
        k2 = f(r0 + 0.5 * ds * k1)
        k3 = f(r0 + 0.5 * ds * k2)
        k4 = f(r0 + ds * k3)
        return r0 + (ds / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

    for k in range(1, n_half + 1):
        r_grid[n_half + k] = rk4_step(r_grid[n_half + k - 1], h_step)
        r_grid[n_half - k] = rk4_step(r_grid[n_half - k + 1], -h_step)

    y = np.array([func(rv) for rv in r_grid], dtype=complex)
    t = np.arange(-n_half, n_half + 1, dtype=float)
    coeffs = np.polyfit(t, y, deg=2*n_half)
    deg = 2 * n_half
    derivs = []
    fact = 1.0
    for k in range(max_order + 1):
        if k > 0:
            fact *= k
        derivs.append(fact * coeffs[deg - k] / (h_step**k))
    return derivs

def wkb3_condition(Q_derivs, n=0):
    """
    Iyer & Will (1987) Eq. (2.4)-(2.5) for d^2 u / dr*^2 + Q u = 0
    where Q = omega^2 - V_eff has a minimum at r0 (so Q2 > 0).
    Returns residual of: i Q0 / sqrt(2 Q2) - Lambda_2 - Lambda_3 - (n + 1/2) = 0
    """
    Q0, _, Q2, Q3, Q4, Q5, Q6 = Q_derivs
    alpha = n + 0.5
    a2 = alpha * alpha
    s2Q2 = np.sqrt(2.0 * Q2)
    if s2Q2.real < 0:
        s2Q2 = -s2Q2

    # Note: In Iyer-Will, Lambda_2 = (1/sqrt(2 Q2)) * [ (1/8)(Q4/Q2)(1/4 + alpha^2) - (1/288)(Q3/Q2)^2 (7 + 60 alpha^2) ]
    L2 = (1.0 / s2Q2) * (
        0.125 * (Q4 / Q2) * (0.25 + a2)
        - (1.0 / 288.0) * (Q3 / Q2)**2 * (7.0 + 60.0 * a2)
    )
    L3 = (alpha / (2.0 * Q2)) * (
        (5.0 / 6912.0) * (Q3 / Q2)**4 * (77.0 + 188.0 * a2)
        - (1.0 / 384.0) * (Q3**2 * Q4 / Q2**3) * (51.0 + 100.0 * a2)
        + (1.0 / 2304.0) * (Q4 / Q2)**2 * (67.0 + 68.0 * a2)
        + (1.0 / 288.0) * (Q3 * Q5 / Q2**2) * (19.0 + 28.0 * a2)
        - (1.0 / 288.0) * (Q6 / Q2) * (5.0 + 4.0 * a2)
    )
    return 1j * Q0 / s2Q2 - L2 - L3 - alpha

def solve_wkb3_s0(a, ell, l=2, m=2, n=0, omega_init=None):
    """Find stationary point of Q(r) = V_eff_s0(r; w) and solve Iyer-Will WKB-3."""
    r_ph, b_c, Om_ph, lam_L = photon_sphere_prograde(a, ell)
    if np.isnan(r_ph):
        return np.nan + 1j*np.nan, False
    if omega_init is None:
        omega_init = (l + 0.5) * Om_ph - 1j * (n + 0.5) * lam_L

    _, rp, _, _, _, _ = horizons_and_ergo(a, ell)
    r_lo = max(rp + 0.05, r_ph - 0.6) if not np.isnan(rp) else 0.5
    r_hi = max(r_ph + 1.5, 3.8)

    def eval_res(w):
        A_lm = spheroidal_A_lm(l, m, a * w)
        lam = A_lm + (a * w)**2 - 2.0 * a * m * w
        # Find local minimum of Re V_eff near r_ph (interior minimum, avoid boundaries)
        rs = np.linspace(r_lo, r_hi, 120)
        vs = np.array([V_eff_s0(r, w, a, ell, l, m, lam).real for r in rs])
        idx = np.argmin(vs)
        lo = rs[max(0, idx - 2)]
        hi = rs[min(len(rs) - 1, idx + 2)]
        r_peak_res = optimize.minimize_scalar(
            lambda r: V_eff_s0(r, w, a, ell, l, m, lam).real,
            bounds=(lo, hi), method='bounded', options={'xatol': 1e-10}
        )
        r0 = r_peak_res.x
        h_s = min(0.06, 0.2 * (r0 - rp) / max(dr_drstar(r0, a, ell), 0.1)) if not np.isnan(rp) else 0.05
        h_s = max(h_s, 0.02)
        Qd = derivs_rstar(lambda r: V_eff_s0(r, w, a, ell, l, m, lam), r0, a, ell, max_order=6, h_step=h_s)
        return wkb3_condition(Qd, n=n)

    def res_vec(vec):
        r = eval_res(vec[0] + 1j * vec[1])
        return [r.real, r.imag]

    sol = optimize.root(res_vec, [omega_init.real, omega_init.imag], method='hybr', tol=1e-10)
    return sol.x[0] + 1j * sol.x[1], sol.success

def main():
    print("=" * 84)
    print("WAVE 16: ROTATING F_5^PF QNM FREQUENCY SHIFTS (EIKONAL & VERIFIED s=0 WKB-3)")
    print("=" * 84)

    # 1. Benchmark Kerr (Schwarzschild s=0, l=2, n=0 exact: 0.48364 - 0.09676i)
    print("\n--- 1. Kerr Benchmark (ell/M = 0) ---")
    print("    [Check Schwarzschild exact s=0, l=2, n=0: 0.48364 - 0.09676i]")
    print(f"{'a/M':>5} | {'r_ph/M':>8} {'Om_ph*M':>9} {'lam_L*M':>9} | {'w_eik (l=m=2)':>18} | {'w_WKB3 (s=0, 220)':>22}")
    print("-" * 88)
    kerr_eik = {}
    kerr_wkb = {}
    for a in [0.0, 0.50, 0.70, 0.90]:
        rph, bc, om, ll = photon_sphere_prograde(a, 0.0)
        we = 2.0 * om - 0.5j * ll
        ww, ok = solve_wkb3_s0(a, 0.0, l=2, m=2, n=0)
        kerr_eik[a] = we
        kerr_wkb[a] = ww
        print(f"{a:5.2f} | {rph:8.5f} {om:9.6f} {ll:9.6f} | "
              f"{we.real:.5f}{we.imag:+.5f}i | {ww.real:.5f}{ww.imag:+.5f}i ({'OK' if ok else 'NC'})")
    for a in [0.95, 0.99]:
        rph, bc, om, ll = photon_sphere_prograde(a, 0.0)
        we = 2.0 * om - 0.5j * ll
        kerr_eik[a] = we
        print(f"{a:5.2f} | {rph:8.5f} {om:9.6f} {ll:9.6f} | "
              f"{we.real:.5f}{we.imag:+.5f}i | (near-ext, eikonal)")

    # 2. Fixed spin shift scaling vs (ell/M)^2
    print("\n" + "=" * 84)
    print("2. EXACT EIKONAL & s=0 WKB-3 SHIFTS vs (ell/M)^2 AT FIXED a/M")
    print("=" * 84)
    for a in [0.0, 0.70, 0.90, 0.99]:
        ell_max = optimize.brentq(lambda e: find_extremal_a(e)[0] - a, 0.0, 0.80, xtol=1e-12) if a > 0 else 0.80
        weK = kerr_eik[a]
        use_wkb = a in kerr_wkb
        wwK = kerr_wkb[a] if use_wkb else None
        print(f"\n  a/M = {a:.2f} (ell_max/M = {ell_max:.6f}):")
        if use_wkb:
            print(f"  {'ell/M':>9} {'(ell/M)^2':>10} | {'dRe/Re(eik)':>12} {'dIm/Im(eik)':>12} | {'dRe/Re(WKB)':>12} {'dIm/Im(WKB)':>12} | {'c_R(eik)':>10}")
        else:
            print(f"  {'ell/M':>9} {'(ell/M)^2':>10} | {'dRe/Re(eik)':>12} {'dIm/Im(eik)':>12} | {'c_R(eik)':>10} {'c_I(eik)':>10}")
        print("  " + "-" * 90)
        for f in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98]:
            ell = f * ell_max
            e2 = ell * ell
            _, _, om, ll = photon_sphere_prograde(a, ell)
            we = 2.0 * om - 0.5j * ll
            dRe_e = (we.real - weK.real) / weK.real
            dIm_e = (we.imag - weK.imag) / weK.imag
            if use_wkb:
                ww, _ = solve_wkb3_s0(a, ell, l=2, m=2, n=0, omega_init=wwK)
                dRe_w = (ww.real - wwK.real) / wwK.real
                dIm_w = (ww.imag - wwK.imag) / wwK.imag
                print(f"  {ell:9.5f} {e2:10.6f} | {dRe_e*100:+11.4f}% {dIm_e*100:+11.4f}% | "
                      f"{dRe_w*100:+11.4f}% {dIm_w*100:+11.4f}% | {dRe_e/e2:+10.3f}")
            else:
                print(f"  {ell:9.5f} {e2:10.6f} | {dRe_e*100:+11.4f}% {dIm_e*100:+11.4f}% | "
                      f"{dRe_e/e2:+10.3f} {dIm_e/e2:+10.2f}")

    # 3. Along near-extremal curve a = 0.995 * a_max(ell/M)
    print("\n" + "=" * 84)
    print("3. ALONG NEAR-EXTREMAL CURVE a = 0.995 * a_max(ell/M) vs KERR AT SAME a")
    print("=" * 84)
    print(f"{'ell/M':>8} {'(ell/M)^2':>10} {'a/M':>8} | {'w_eik^K':>16} {'w_eik^PF':>16} | {'dRe/Re':>9} {'dIm/Im':>9}")
    print("-" * 88)
    for ell in [0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.24]:
        am, _ = find_extremal_a(ell)
        a = 0.995 * am
        _, _, omK, llK = photon_sphere_prograde(a, 0.0)
        weK = 2.0 * omK - 0.5j * llK
        _, _, omP, llP = photon_sphere_prograde(a, ell)
        weP = 2.0 * omP - 0.5j * llP
        dRe = (weP.real - weK.real) / weK.real
        dIm = (weP.imag - weK.imag) / weK.imag
        print(f"{ell:8.4f} {ell*ell:10.6f} {a:8.5f} | "
              f"{weK.real:.4f}{weK.imag:+.4f}i {weP.real:.4f}{weP.imag:+.4f}i | "
              f"{dRe*100:+8.3f}% {dIm*100:+8.3f}%")

if __name__ == "__main__":
    main()
