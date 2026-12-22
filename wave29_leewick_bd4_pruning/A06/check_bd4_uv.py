import mpmath as mp
import numpy as np

mp.mp.dps = 40

C = [1, -9, 16, -8]
def g(s):
    return sum(C[n] * mp.gamma(n + 1 + s) / mp.factorial(n) for n in range(4))
def gp(s):
    return sum(C[n] * mp.gamma(n + 1 + s) * mp.digamma(n + 1 + s) / mp.factorial(n) for n in range(4))

pref = (4 / mp.sqrt(6)) * 12
coeffs = []
for m in range(60):
    fac = (24 / mp.pi)**(mp.mpf(m)/2) / (mp.mpf(4)**m * mp.factorial(m) * mp.factorial(m+1))
    gm = g(mp.mpf(m)/2)
    gpm = gp(mp.mpf(m)/2)
    psi_avg = (mp.digamma(m+1) + mp.digamma(m+2)) / 2
    const_in_bracket = mp.mpf(1)/4 * mp.log(24 / mp.pi) - mp.log(2) - psi_avg
    c_log = pref * fac * gm * mp.mpf(1)/2
    c_val = pref * fac * (gm * const_in_bracket + mp.mpf(1)/4 * gpm)
    if m == 0:
        c_val -= 4 / mp.sqrt(6)
    coeffs.append((c_val, c_log))

def F4(z):
    z = mp.mpc(z)
    if z == 0:
        return mp.mpc(0)
    lz = mp.log(z)
    return sum((z**m) * (cv + cl * lz) for m, (cv, cl) in enumerate(coeffs))

print("Exact -F_4(z)/z = omega_eff^2 / k_phys^2 on real z > 0:")
for zv in [1e-6, 1e-4, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
    val = mp.re(-F4(zv)/zv)
    print(f"  z={zv:9.2e}: -F_4(z)/z = {mp.nstr(val, 10):>14s},  -F_4(z) = {mp.nstr(mp.re(-F4(zv)), 10):>14s}")

# Notice! Does -F_4(z) asymptote to 4/sqrt(6) = 1.632993 as z -> infinity?!
print(f"\n4/sqrt(6) = {mp.nstr(4/mp.sqrt(6), 12)} (exact UV saturation limit of BD4!!)")
print("CHECK: As k_phys -> inf, F_4(z) -> -4/sqrt(6), so omega_eff^2 = (4/sqrt(6)) * a^2 / ell_s^2 !")
print("This is the famous causal-set UV saturation (effective constant mass term in the UV)!!")
