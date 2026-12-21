#!/usr/bin/env python3
"""
Wave 12 Agent 2 Follow-up:
1. High-precision analytic check of mu-independence & UV cancellation
2. Lee-Wick complex pole shift Delta s_+ / Im(s_+) under 1-loop self-energy Pi_TT(s_+)
3. Exact critical tidal coupling lambda_2,crit for CEMZ time advance at x = b*k_UV ~ 2.2
"""

import numpy as np
from scipy import integrate, special
import warnings
warnings.filterwarnings('ignore')

from wave12_agent2_audit import lw_poles_and_residues, D_inv, eikonal_profile

def B0_exact_quad(u, m1_sq, m2_sq, mu_sq=1.0, eps=1e-12):
    """High-precision scalar bubble with explicit handling of real/complex Delta(x)."""
    if abs(m1_sq) == 0.0 and abs(m2_sq) == 0.0:
        if u > 0:
            return (2.0 - np.log(u / mu_sq)) + 1j * np.pi
        elif u < 0:
            return (2.0 - np.log(-u / mu_sq)) + 0j
        return 0j

    # Split integral if u is real and positive to avoid sharp phase steps
    def re_int(x):
        d = x * m1_sq + (1.0 - x) * m2_sq - x * (1.0 - x) * u - 1j * eps
        return -np.log(d / mu_sq).real

    def im_int(x):
        d = x * m1_sq + (1.0 - x) * m2_sq - x * (1.0 - x) * u - 1j * eps
        return -np.log(d / mu_sq).imag

    # When m1=0 or m2=0, subtract the integrable log(x) singularity analytically
    re_v, _ = integrate.quad(re_int, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=500)
    im_v, _ = integrate.quad(im_int, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=500)
    return re_v + 1j * im_v

def compute_mu_dep_check():
    print("[CHECK 1] Exact Renormalization-Scale (mu) Independence Check (c_TT=1, k/M_Pl=0.1, u=1.5):")
    for alpha in [0.5, 1.0, 1.5, 1.8, 1.978014]:
        u_p, u_m, R_p, R_m, _ = lw_poles_and_residues(alpha)
        # Note: The constant term inside B_0 is -ln(1/mu^2) = +ln(mu^2).
        # The sum of coefficients multiplying +ln(mu^2) is (1 + R_p + R_m)^2.
        coeff_mu = (1.0 + R_p + R_m)**2
        # Verify numerically using 1.0 and 100.0
        def sum_b(mu_sq):
            b00 = B0_exact_quad(1.5, 0.0, 0.0, mu_sq)
            b0p = B0_exact_quad(1.5, 0.0, u_p, mu_sq)
            b0m = B0_exact_quad(1.5, 0.0, u_m, mu_sq)
            bpp = B0_exact_quad(1.5, u_p, u_p, mu_sq)
            bmm = B0_exact_quad(1.5, u_m, u_m, mu_sq)
            bpm = 0.5 * (B0_exact_quad(1.5, u_p, u_m, mu_sq, +1e-10) +
                         B0_exact_quad(1.5, u_p, u_m, mu_sq, -1e-10))
            return b00 + 2.0*(R_p*b0p + R_m*b0m) + (R_p**2)*bpp + (R_m**2)*bmm + 2*abs(R_p)**2*bpm
        diff = abs(sum_b(1.0) - sum_b(100.0))
        print(f"  alpha={alpha:.6f}: |(sum R_i)^2| = {abs(coeff_mu):.2e}, |Sum(mu=1)-Sum(mu=10)| = {diff:.2e}")

def compute_pole_shift():
    print("\n[CHECK 2] Lee-Wick Complex Pole Shift |Delta u_+ / Im(u_+)| under AP 1-loop Pi_TT(u_+):")
    print("  Condition for pole-perturbation validity: |Delta u_+ / Im(u_+)| < 1 (prevents pinching/tachyon migration).")
    print(f"{'alpha':>10} | {'Im(u_+)':>9} | {'|D_inv_p(u_+)|':>14} | {'k/M=0.01':>10} | {'k/M=0.1':>10} | {'k/M=0.5':>10} | {'k/M=1.0':>10} | {'(k/M)_crit':>10}")
    print("-" * 102)
    for alpha in [0.5, 1.0, 1.5, 1.8, 1.978014]:
        u_p, u_m, R_p, R_m, _ = lw_poles_and_residues(alpha)
        im_up = u_p.imag
        d_dinv = 1.0 - 2.0 * alpha * u_p + 3.0 * u_p**2
        # Evaluate finite sum at complex u = u_p (unit k_UV/M_Pl)
        # Note: for B(u_p; u_p, 0), standard finite integral has log(x^2) integrable singularity at x=0
        b00 = 2.0 - np.log(-u_p)
        b0p = B0_exact_quad(u_p, 0.0, u_p, 1.0, eps=0.0)
        b0m = B0_exact_quad(u_p, 0.0, u_m, 1.0, eps=0.0)
        bpp = B0_exact_quad(u_p, u_p, u_p, 1.0, eps=0.0)
        bmm = B0_exact_quad(u_p, u_m, u_m, 1.0, eps=0.0)
        bpm = B0_exact_quad(u_p, u_p, u_m, 1.0, eps=0.0)
        tot_sum = b00 + 2.0*(R_p*b0p + R_m*b0m) + (R_p**2)*bpp + (R_m**2)*bmm + 2*abs(R_p)**2*bpm
        # Delta u_+ (at k_UV/M_Pl = 1)
        pref_unit = (1.0 / (16.0 * np.pi**2)) * (u_p**2)
        du_unit = pref_unit * tot_sum / d_dinv
        ratio_unit = abs(du_unit) / im_up
        k_crit = 1.0 / np.sqrt(ratio_unit)
        vals = [ratio_unit * (r**2) for r in [0.01, 0.1, 0.5, 1.0]]
        print(f"{alpha:10.6f} | {im_up:9.4f} | {abs(d_dinv):14.4f} | {vals[0]:10.2e} | {vals[1]:10.2e} | {vals[2]:10.2e} | {vals[3]:10.2e} | {k_crit:10.3f}")

def compute_critical_lambda2():
    print("\n[CHECK 3] Critical CEMZ Tidal Coupling lambda_2,crit for dt-(x) < 0 at b ~ k_UV^-1 (x in [0.05, 5.0]):")
    x_fine = np.logspace(np.log10(0.05), np.log10(5.0), 1000)
    print(f"{'alpha':>10} | {'lam2_crit (IR=10)':>18} | {'lam2_crit (IR=100)':>18} | {'lam2_crit (IR=1e4)':>18} | {'at x = b*k_UV':>14}")
    print("-" * 88)
    for alpha in [0.5, 1.0, 1.5, 1.978014]:
        fs10, _, Ts = np.array([eikonal_profile(x, alpha, x_IR=10.0) for x in x_fine]).T
        fs100 = fs10 + np.log(10.0)
        fs1e4 = fs10 + np.log(1000.0)
        r10 = fs10 / Ts
        r100 = fs100 / Ts
        r1e4 = fs1e4 / Ts
        idx = np.argmin(r100)
        print(f"{alpha:10.6f} | {np.min(r10):18.2f} | {np.min(r100):18.2f} | {np.min(r1e4):18.2f} | {x_fine[idx]:14.3f}")

if __name__ == "__main__":
    compute_mu_dep_check()
    compute_pole_shift()
    compute_critical_lambda2()
