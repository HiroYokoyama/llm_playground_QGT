import numpy as np
import mpmath as mp
from scipy import integrate, special

C_BD = [1.0, -9.0, 16.0, -8.0]
P_BD_COEFFS = [C_BD[n] / float(mp.factorial(n)) for n in range(len(C_BD))]
PREF_4D = 4.0 / np.sqrt(6.0)

def g_cut_fast(sigma, coeffs=P_BD_COEFFS):
    sqs = np.sqrt(sigma)
    tau_max = 5.5
    def f_re(tau):
        u = (np.pi / 24.0) * tau**4
        p = 0.0
        for c in reversed(coeffs):
            p = p * u + c
        return tau**2 * special.y1(sqs * tau) * p * np.exp(-u)
    def f_im(tau):
        u = (np.pi / 24.0) * tau**4
        p = 0.0
        for c in reversed(coeffs):
            p = p * u + c
        return tau**2 * special.j1(sqs * tau) * p * np.exp(-u)
    if sigma > 80:
        step = np.pi / sqs
        edges = np.arange(0.0, tau_max + step, step)
        edges[-1] = tau_max
        val_re = 0.0
        val_im = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            r, _ = integrate.quad(f_re, a, b, epsabs=1e-14, epsrel=1e-12, limit=100)
            i, _ = integrate.quad(f_im, a, b, epsabs=1e-14, epsrel=1e-12, limit=100)
            val_re += r
            val_im += i
    else:
        val_re, _ = integrate.quad(f_re, 0.0, tau_max, epsabs=1e-14, epsrel=1e-12, limit=250)
        val_im, _ = integrate.quad(f_im, 0.0, tau_max, epsabs=1e-14, epsrel=1e-12, limit=250)
    fac = 2.0 * np.pi**2 / sqs
    return PREF_4D * (1.0 - fac * val_re), PREF_4D * (-fac * val_im)

def rho_fast(sigma, coeffs=P_BD_COEFFS):
    gr, gi = g_cut_fast(sigma, coeffs)
    return (1.0 / np.pi) * gi / (gr**2 + gi**2)

# Exact 12+ digit values from Wave 12 run above:
zeta4 = complex(-25.3840413101126997, 3.79522481694363589)
R_BD = complex(-0.895361861348089, 3.28052258650314)
pole_sum = 1.0 + 2.0 * R_BD.real

print("=== CHECK ALPHA_BD FORMULA ===")
# Wait: what is 2*(1 - ...) or Form A alpha from R_BD / zeta4?
# Notice for Form A n=2 Lee-Wick: f(z) = z*(1 + (z/Lambda^2)^alpha) or similar
# Actually check alpha = 2 * pi / (2*pi - theta) or check ratio of Im/Re etc.
print("pole_sum = 1 + 2*Re(R_BD) =", f"{pole_sum:.12f}")
print("2*Re(zeta4*R_BD) =", f"{2*(zeta4*R_BD).real:.12f}")
print("UV first moment target 2*sqrt(6)*pi =", f"{2*np.sqrt(6)*np.pi:.12f}")

# Break [0, 600] into subintervals to integrate accurately and inspect contributions
intervals = [
    (0.0, 0.5),
    (0.5, 2.0),
    (2.0, 5.0),
    (5.0, 10.0),
    (10.0, 15.0),
    (15.0, 20.0),
    (20.0, 23.0),
    (23.0, 25.0),
    (25.0, 27.0),
    (27.0, 30.0),
    (30.0, 40.0),
    (40.0, 60.0),
    (60.0, 100.0),
    (100.0, 150.0),
    (150.0, 250.0),
    (250.0, 400.0),
    (400.0, 600.0),
]

print("\n=== SUBINTERVAL CONTRIBUTIONS TO I_cut AND I_1 ===")
I_cut_total = 0.0
I_1_total = 0.0
for a, b in intervals:
    val0, err0 = integrate.quad(rho_fast, a, b, epsabs=1e-11, epsrel=1e-10, limit=150)
    val1, err1 = integrate.quad(lambda s: s * rho_fast(s), a, b, epsabs=1e-10, epsrel=1e-9, limit=150)
    I_cut_total += val0
    I_1_total += val1
    print(f"[{a:5.1f}, {b:5.1f}]  I_cut={val0:+.12f} (err={err0:.1e})  I_1={val1:+.10f}")

print("\n=== KALLEN-LEHMANN SUM RULE CHECK ===")
print(f"1 + 2*Re(R_BD)               = {pole_sum:+.12f}")
print(f"I_cut = int_0^inf rho ds     = {I_cut_total:+.12f}")
print(f"SUM = 1 + 2*Re(R_BD) + I_cut = {pole_sum + I_cut_total:+.12e}")
print(f"(Exact target: 0)")
print()
print(f"2*Re(zeta4 * R_BD)           = {2*(zeta4*R_BD).real:+.12f}")
print(f"I_1 = int_0^inf s*rho ds     = {I_1_total:+.12f}")
print(f"2*Re(zeta4*R_BD) - I_1       = {2*(zeta4*R_BD).real - I_1_total:+.12f}")
print(f"Target 2*sqrt(6)*pi          = {2*np.sqrt(6)*np.pi:+.12f}")
print(f"DIFFERENCE                   = {(2*(zeta4*R_BD).real - I_1_total) - 2*np.sqrt(6)*np.pi:+.12e}")

# Find sign changes of rho_BD(sigma) on (0, 200)
print("\n=== SIGN CHANGES (ZEROS) OF rho_BD(sigma) ===")
grid = np.concatenate([
    np.linspace(0.01, 10, 50),
    np.linspace(10, 60, 200),
    np.linspace(60, 200, 140),
    np.linspace(200, 400, 50),
])
vals = np.array([rho_fast(s) for s in grid])
from scipy.optimize import brentq
zeros = []
for k in range(len(grid) - 1):
    if vals[k] * vals[k+1] < 0:
        z = brentq(rho_fast, grid[k], grid[k+1], xtol=1e-10)
        zeros.append(z)
        print(f"Zero #{len(zeros):2d}: sigma = {z:.10f}  (sign {'+' if vals[k]>0 else '-'} -> {'+' if vals[k+1]>0 else '-'})")

print(f"\nMin(rho_BD) on grid: {vals.min():+.10f} at sigma ~ {grid[np.argmin(vals)]:.3f}")
print(f"Max(rho_BD) on grid: {vals.max():+.10f} at sigma ~ {grid[np.argmax(vals)]:.3f}")

# Check subtracted dispersion relation at z = 1.0, z = 10.0, z = 100.0
print("\n=== SUBTRACTED DISPERSION RELATION SPOT CHECKS ===")
for z_test in [1.0, 10.0, 100.0]:
    # Compute 1/g_BD(z_test) directly via mpmath
    with mp.workdps(25):
        def ig(tau):
            u = mp.pi/24 * tau**4
            p = 1 - 9*u + 8*u**2 - mp.mpf(4)/3 * u**3
            return tau**2 * mp.besselk(1, mp.sqrt(z_test)*tau) * p * mp.exp(-u)
        gz = float(4/mp.sqrt(6) * (1 - 4*mp.pi/mp.sqrt(z_test) * mp.quad(ig, [0, mp.inf])))
    lhs = 1.0 / gz - np.sqrt(6.0)/4.0
    pole_part = 1.0 / z_test + 2.0 * (R_BD / (z_test - zeta4)).real
    cut_part, _ = integrate.quad(lambda s: rho_fast(s) / (z_test + s), 0.0, 400.0, epsabs=1e-12, epsrel=1e-11, limit=250)
    rhs = pole_part + cut_part
    print(f"z={z_test:5.1f}: LHS={lhs:+.12f}  RHS={rhs:+.12f}  diff={lhs-rhs:+.3e}")
