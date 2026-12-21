"""
Wave 16 Agent 7 — Part 1 & 2:
Exact high-precision analysis of the continuous 4D causal-set kernel
`Gauss-tau K=5 c4=+0.2`:
  f(u) = exp(-u^{1/2}) * sum_{k=0}^4 c_k u^{k/2} = exp(-tau^2) * sum_{k=0}^4 c_k tau^{2k}
with u = tau^4, c_0 = 1, c_4 = +0.2, and M(1/2) = M(1) = M(3/2) = 0.
"""

import mpmath as mp
import numpy as np

mp.mp.dps = 35

# 1. Exact 50-digit moment solution
# M(s) = int_0^inf u^{s-1} f(u) du = 2 * sum_{k=0}^4 c_k * Gamma(2s + k)
def solve_coeffs():
    s_list = [mp.mpf('0.5'), mp.mpf('1.0'), mp.mpf('1.5')]
    c0 = mp.mpf('1')
    c4 = mp.mpf('0.2')
    A = mp.matrix(3, 3)
    b = mp.matrix(3, 1)
    for i, s in enumerate(s_list):
        b[i] = -(c0 * mp.gamma(2*s) + c4 * mp.gamma(2*s + 4))
        for j, k in enumerate([1, 2, 3]):
            A[i, j] = mp.gamma(2*s + k)
    c123 = mp.lu_solve(A, b)
    return [c0, c123[0], c123[1], c123[2], c4]

coeffs = solve_coeffs()
print("=== EXACT COEFFICIENTS (Gauss-tau K=5 c4=+0.2) ===")
for k, c in enumerate(coeffs):
    print(f"  c_{k} = {mp.nstr(c, 20)}")

# Verify moments
def M_exact(s, coeffs):
    return 2 * sum(c * mp.gamma(2*s + k) for k, c in enumerate(coeffs))

def Mprime_exact(s, coeffs):
    return 4 * sum(c * mp.gamma(2*s + k) * mp.digamma(2*s + k) for k, c in enumerate(coeffs))

print("\nMoment verification:")
for s in [mp.mpf('0.5'), mp.mpf('1.0'), mp.mpf('1.5'), mp.mpf('2.0'), mp.mpf('2.5')]:
    print(f"  M({mp.nstr(s,4)}) = {mp.nstr(M_exact(s, coeffs), 15)}")

c0_const = -Mprime_exact(mp.mpf('1.0'), coeffs) / 32
slope = Mprime_exact(mp.mpf('1.5'), coeffs) / 256
print(f"\n  c0    = -M'(1)/32   = {mp.nstr(c0_const, 20)}")
print(f"  slope = M'(3/2)/256 = {mp.nstr(slope, 20)}")

# 2. Closed-form evaluation via exact Meijer-G / confluent hypergeometric U / expint!
# Let's derive the exact closed form for:
#   J_k(z) = (1/p) * int_0^inf tau^{2k+2} K_1(p*tau) exp(-tau^2) dtau,  p = sqrt(z), w = z/4.
# Use the Schwinger representation of K_1(x):
#   K_1(x) = (x/4) * int_0^inf t^{-2} exp(-t - x^2/(4t)) dt
# So (1/p) K_1(p tau) = (tau/4) * int_0^inf t^{-2} exp(-t - z tau^2/(4t)) dt
# Plug into J_k(z):
#   J_k(z) = (1/4) int_0^inf t^{-2} e^{-t} [int_0^inf tau^{2k+3} exp(-(1 + z/(4t)) tau^2) dtau] dt
# Let y = tau^2, dy = 2 tau dtau:
#   int_0^inf tau^{2k+3} exp(-A tau^2) dtau = (1/2) Gamma(k+2) A^{-(k+2)}
# Therefore:
#   J_k(z) = (Gamma(k+2)/8) * int_0^inf t^k (t + w)^{-(k+2)} e^{-t} dt,   where w = z/4!
# Substitute t = w * s (or use Tricomi U(a, b, w)):
#   Recall U(a, b, w) = (1/Gamma(a)) int_0^inf e^{-w s} s^{a-1} (1+s)^{b-a-1} ds.
#   Wait: in our integral:
#     I_k(w) = int_0^inf e^{-t} t^k (t + w)^{-(k+2)} dt
#            = w^{-1} int_0^inf e^{-w s} s^k (1+s)^{-(k+2)} ds
#            = w^{-1} * Gamma(k+1) * U(k+1, 0, w) !!
# Check the parameters: a - 1 = k => a = k + 1. b - a - 1 = -(k+2) => b = 0!
# OH!! HOW GORGEOUS IS THAT?!
#   J_k(z) = (Gamma(k+2) * Gamma(k+1) / (8 w)) * U(k+1, 0, w),   w = z / 4.
#   Since z = 4 w:
#   J_k(z) = ((k+1)! * k! / (2 z)) * U(k+1, 0, z/4) !!
#   AND F_GT(z) = (1/slope) * [ c0 + (1/(2 z)) * sum_{k=0}^4 c_k (k+1)! k! * U(k+1, 0, z/4) ]!
# Wait: U(k+1, 0, w) is analytic on the ENTIRE cut plane C \ (-inf, 0] and mpmath evaluates
# mp.hyperu(k+1, 0, w) to 50 digits instantaneously!!

def I_GT_closed(z, coeffs):
    w = mp.mpc(z) / 4
    s = mp.mpc(0)
    for k, c in enumerate(coeffs):
        s += c * mp.factorial(k + 1) * mp.factorial(k) * mp.hyperu(k + 1, 0, w)
    return s / (2 * mp.mpc(z))

def F_GT_closed(z, coeffs=coeffs, c0=c0_const, slope=slope):
    z = mp.mpc(z)
    if abs(z) == 0:
        return mp.mpc(0)
    return (I_GT_closed(z, coeffs) + c0) / slope

def I_GT_quad(z, coeffs=coeffs):
    p = mp.sqrt(mp.mpc(z))
    def integrand(tau):
        poly = sum(c * tau**(2*k) for k, c in enumerate(coeffs))
        return (tau**2 / p) * mp.besselk(1, p * tau) * mp.exp(-tau**2) * poly
    return mp.quad(integrand, [0, 1, 3, 6, mp.inf])

print("\n=== CROSS-CHECK: EXACT CLOSED FORM hyperu vs DIRECT mp.quad(K_1) ===", flush=True)
test_zs = [
    mp.mpf('1.0'),
    mp.mpc('-3.0', '1.5'),
]
with mp.workdps(18):
    for z in test_zs:
        fc = F_GT_closed(z)
        fq = (I_GT_quad(z) + c0_const) / slope
        rel = abs(fc - fq) / max(abs(fc), mp.mpf('1e-30'))
        print(f"  z={str(z):<16}: F_closed={mp.nstr(fc, 12):<34} | rel_err={mp.nstr(rel, 4)}", flush=True)

# Check F(z)/z -> 1 as z -> 0+
print("\n=== SMALL-z NORMALIZATION CHECK: F_GT(z)/z -> 1 ===", flush=True)
for z in [mp.mpf('1e-6'), mp.mpf('1e-4'), mp.mpf('1e-2'), mp.mpf('0.1'), mp.mpf('0.5'), mp.mpf('1.0')]:
    f = F_GT_closed(z).real
    print(f"  z={mp.nstr(z,3):<8}: F(z)={mp.nstr(f, 14):<20}, F(z)/z={mp.nstr(f/z, 12)}", flush=True)

# Check LARGE-z asymptotic behavior
F_inf = c0_const / slope
print(f"\n=== LARGE-z ASYMPTOTIC LIMIT ===", flush=True)
print(f"  Theoretical lim_|z|->inf F_GT(z) = c0/slope = {mp.nstr(F_inf, 20)}", flush=True)
for r in [50, 200, 1000, 10000]:
    f = F_GT_closed(r).real
    print(f"  z={r:6d}: F(z)={mp.nstr(f, 14)}, F(z) - c0/slope = {mp.nstr(f - F_inf, 8)}", flush=True)
print(f"  => Asymptotic propagator 1/F_GT(z) -> slope/c0 = {mp.nstr(slope/c0_const, 15)}", flush=True)

print("\n=== TIMELIKE BRANCH CUT SIGN CHECK z = -s + i0+ ===", flush=True)
with mp.workdps(18):
    for s in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]:
        z_tl = mp.mpc(-s, mp.mpf('1e-25'))
        fz = F_GT_closed(z_tl)
        print(f"  s={s:5.2f}: ReF={mp.nstr(fz.real, 10):>14}, ImF(hyperu)={mp.nstr(fz.imag, 10):>14}", flush=True)
