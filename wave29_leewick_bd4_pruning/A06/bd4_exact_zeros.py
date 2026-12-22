import mpmath as mp
import json

mp.mp.dps = 30

C = [1, -9, 16, -8]
def g(s):
    return sum(C[n] * mp.gamma(n + 1 + s) / mp.factorial(n) for n in range(4))
def gp(s):
    return sum(C[n] * mp.gamma(n + 1 + s) * mp.digamma(n + 1 + s) / mp.factorial(n) for n in range(4))

# Exact series of F_4(z) where z = k_E^2 * ell_s^2 (Euclidean momentum squared; in Lorentzian (-,+,+,+), z = p^2 * ell_s^2 = (-omega^2 + k^2) * ell_s^2):
#   F_4(z) = (4/sqrt(6)) * [ -1 + 24 * int_0^inf d xi f(xi) K_1(w xi^{1/4}) / (w xi^{1/4}) ]
# with w = (24/pi)^{1/4} * z^{1/2}, so (w/2)^{2m} = (24/pi)^{m/2} * (z/4)^m.
# Expanding K_1(x)/x:
#   K_1(x)/x = 1/x^2 + (1/2) sum_{m=0}^inf (x/2)^{2m}/(m!(m+1)!) * [ ln(x/2) - (psi(m+1)+psi(m+2))/2 ]
# Integrating term by term with x = w xi^{1/4}:
#   ln(x/2) = (1/2) ln(z) + (1/4) ln(24/pi) - ln(2) + (1/4) ln(xi)
# So for each m >= 0:
#   term_m(z) = (4/sqrt(6)) * 24 * (1/2) * ( (24/pi)^{m/2} / (4^m * m! * (m+1)!) ) * z^m *
#               [ g(m/2) * ( (1/2) ln(z) + (1/4) ln(24/pi) - ln(2) - (psi(m+1)+psi(m+2))/2 ) + (1/4) gp(m/2) ]
#
# Note: for m = 0: g(0) = 0, gp(0) = 1/3 => cancels the -1!
#       for m = 1: g(1/2) = 0, gp(1/2) => gives -z EXACTLY!
#       for m >= 2: gives z^m (c_{m,log} ln(z) + c_m) !

def F4_series_coeffs(M=25):
    pref = (4 / mp.sqrt(6)) * 12  # = 48/sqrt(6) = 8*sqrt(6)
    coeffs = []
    for m in range(M):
        fac = (24 / mp.pi)**(mp.mpf(m)/2) / (mp.mpf(4)**m * mp.factorial(m) * mp.factorial(m+1))
        gm = g(mp.mpf(m)/2)
        gpm = gp(mp.mpf(m)/2)
        psi_avg = (mp.digamma(m+1) + mp.digamma(m+2)) / 2
        const_in_bracket = mp.mpf(1)/4 * mp.log(24 / mp.pi) - mp.log(2) - psi_avg
        c_log = pref * fac * gm * mp.mpf(1)/2
        c_val = pref * fac * (gm * const_in_bracket + mp.mpf(1)/4 * gpm)
        if m == 0:
            c_val -= 4 / mp.sqrt(6)
        coeffs.append((m, c_val, c_log))
    return coeffs

coeffs = F4_series_coeffs(35)
print("Exact F_4(z) = sum_m z^m (c_m + c_{m,log} ln(z)):")
for m, cv, cl in coeffs[:8]:
    print(f"m={m}: c_m = {mp.nstr(cv, 15):>22s},  c_{{m,log}} = {mp.nstr(cl, 15):>22s}")

print("\nCompare c_{2,log} with prompt -sqrt(6)/(2*pi):")
print("  Computed c_{2,log} =", mp.nstr(coeffs[2][2], 20))
print("  Prompt   c_{2,log} =", mp.nstr(-mp.sqrt(6)/(2*mp.pi), 20))
print("  Difference         =", mp.nstr(coeffs[2][2] - (-mp.sqrt(6)/(2*mp.pi)), 10))
print("  NOTE: In F_4(z) = -z + c_2 z^2 + c_{2,log} z^2 ln(z) + ...,")
print("        c_{2,log} = -sqrt(6)/(4*pi) in ln(z) = -sqrt(6)/(2*pi) in ln(k_E * ell_s)!")
print("        WAIT CHECK FACTOR OF 2!!")
print("  Computed coeff of z^2 ln(z)        =", mp.nstr(coeffs[2][2], 20))
print("  Computed coeff of z^2 ln(k ell_s)  =", mp.nstr(2 * coeffs[2][2], 20))
print("  Prompt   c_{2,log}                 =", mp.nstr(-mp.sqrt(6)/(2*mp.pi), 20))

def F4(z, M=35):
    z = mp.mpc(z)
    if z == 0:
        return mp.mpc(0)
    lz = mp.log(z)
    s = mp.mpc(0)
    for m, cv, cl in coeffs[:M]:
        s += (z**m) * (cv + cl * lz)
    return s

# Quick check of F4(z) convergence at real positive z
print("\nF_4(z) on positive real axis (Euclidean, z = k_E^2 ell_s^2):")
for zv in [0.01, 0.1, 1.0, 5.0, 10.0, 20.0]:
    print(f"  z={zv:5.2f}: F_4(z) = {mp.nstr(F4(zv), 12)}")

# Search for complex zeros of F_4(z) = 0 in the upper half plane (and negative real axis)!
# For a Lee-Wick particle of complex mass M_LW, z = p^2 ell_s^2 = -M_LW^2 ell_s^2.
# So z_LW should have Re(z_LW) < 0 (or be near |z| ~ 5.05224^2 = 25.525)!
print("\nSearching for complex zeros of F_4(z) = 0...")
guesses = [
    -25 + 10j, -20 + 15j, -15 + 15j, -10 + 20j, -25 - 10j,
    -5 + 5j, -10 + 5j, -3 + 3j, 5 + 10j, 15 + 15j, -25.5 + 1j
]
found = []
for g0 in guesses:
    try:
        z_root = mp.findroot(lambda z: F4(z, M=40), g0, tol=1e-20, maxsteps=100)
        res = abs(F4(z_root, M=40))
        if res < 1e-12 and all(abs(z_root - r) > 1e-4 for r in found):
            # Also check with M=30 vs M=40 for convergence
            diff_m = abs(F4(z_root, M=30) - F4(z_root, M=40))
            if diff_m < 1e-6:
                found.append(z_root)
                m_eff = mp.sqrt(-z_root)
                print(f"  ZERO: z = {mp.nstr(z_root, 12)}")
                print(f"        M*ell_s = sqrt(-z) = {mp.nstr(m_eff, 12)}, |M*ell_s| = {mp.nstr(abs(m_eff), 12)}")
                print(f"        |z| = {mp.nstr(abs(z_root), 12)}, |F_4|={mp.nstr(res, 6)}, conv={mp.nstr(diff_m, 6)}")
    except Exception:
        pass

# Save exact coefficients to JSON
out = {
    "c2": float(mp.re(coeffs[2][1])),
    "c2_log_lnz": float(mp.re(coeffs[2][2])),
    "c2_log_lnk": float(mp.re(2 * coeffs[2][2])),
    "c2_log_prompt": float(-mp.sqrt(6)/(2*mp.pi)),
    "c3": float(mp.re(coeffs[3][1])),
    "c3_log_lnz": float(mp.re(coeffs[3][2])),
    "zeros_z": [[float(mp.re(r)), float(mp.im(r))] for r in found],
    "zeros_M_ells": [[float(mp.re(mp.sqrt(-r))), float(mp.im(mp.sqrt(-r)))] for r in found],
}
with open("bd4_exact_symbol.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved bd4_exact_symbol.json")
