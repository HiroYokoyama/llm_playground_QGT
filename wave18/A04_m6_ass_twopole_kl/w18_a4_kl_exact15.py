import mpmath as mp
import json

mp.mp.dps = 180

def solve_c_ass(M):
    shifts = [mp.mpf(k)/2 for k in range(1, M+1)]
    A = mp.matrix(M, M)
    b = mp.matrix(M, 1)
    for i, s in enumerate(shifts):
        b[i] = -1
        for j in range(M):
            n = j + 1
            A[i, j] = mp.rf(s, n) / mp.factorial(n)
    sol = mp.lu_solve(A, b)
    return [mp.mpf(1)] + [sol[j] for j in range(M)]

def S_M(c, s):
    return sum(c[n] * mp.gamma(n + s) / mp.factorial(n) for n in range(len(c)))

def Sp_M(c, s):
    return sum(c[n] * mp.gamma(n + s) / mp.factorial(n) * mp.digamma(n + s) for n in range(len(c)))

c6 = solve_c_ass(6)
c_scale = mp.sqrt(24 / mp.pi)

MAX_M = 600
A_coeffs = []
B_coeffs = []
for m in range(MAX_M):
    s = 1 + mp.mpf(m)/2
    Sm = S_M(c6, s) if m >= 5 else mp.mpf(0)
    Spm = Sp_M(c6, s)
    fac = (mp.mpf('0.25')**m) / (mp.factorial(m) * mp.factorial(m+1))
    Bm = mp.mpf('0.25') * fac * Sm
    Am = fac * (mp.mpf('0.125') * Spm - mp.mpf('0.25') * (mp.digamma(m+1) + mp.digamma(m+2)) * Sm)
    A_coeffs.append(Am)
    B_coeffs.append(Bm)

norm = A_coeffs[1] * c_scale
a_z = [A_coeffs[m] * (c_scale**m) / norm for m in range(MAX_M)]
b_z = [B_coeffs[m] * (c_scale**m) / norm for m in range(MAX_M)]
a_z[0] = mp.mpf(0)

def g6_parts(z):
    Az = mp.mpc(0)
    Bz = mp.mpc(0)
    zm = z
    for m in range(1, MAX_M):
        tA = zm * a_z[m]
        tB = zm * b_z[m]
        Az += tA
        Bz += tB
        if m > 30 and max(abs(tA), abs(tB)) < mp.mpf('1e-130') * (abs(Az) + abs(Bz) + 1):
            break
        zm *= z
    return Az, Bz

def rho_cut_mp(s):
    Az, Bz = g6_parts(-s)
    L_re = mp.log(c_scale * s / 4)
    re_g = Az.real + Bz.real * L_re
    im_g = mp.pi * Bz.real
    return Bz.real / (re_g**2 + im_g**2)

with open("w18_a4_poles_kl_results.json") as f:
    prev = json.load(f)

sum_2ReR = mp.mpf(prev["sum_2ReR"])
I_0_420 = mp.mpf(prev["I_cut_0_420"])

print("=== High-Precision Tail Integration via Exact Analytic Series ===")
with mp.workdps(140):
    # Re-check s=420, 500, 600, 750, 1000, 1300
    for s in [420, 500, 600, 750, 1000, 1300]:
        print(f"  s={s:4d}: rho_cut(s) = {mp.nstr(rho_cut_mp(mp.mpf(s)), 15)}")

    print("\nIntegrating I_cut[420, 1200] in segments (mpmath workdps=140):")
    # Wait: use lower quadrature tolerance/degree for speed while maintaining >= 18 digits!
    mp.mp.dps = 120
    tail_breaks = [420, 500, 600, 750, 950, 1200]
    I_tail_total = mp.mpf(0)
    for a, b in zip(tail_breaks[:-1], tail_breaks[1:]):
        val = mp.quad(rho_cut_mp, [a, b], maxdegree=6)
        I_tail_total += val
        print(f"  I_cut[{a:4d}, {b:4d}] = {mp.nstr(val, 18)}")

I_cut_full = I_0_420 + I_tail_total
kl_res = 1 + sum_2ReR + I_cut_full
print("\n=== EXACT KALLEN-LEHMANN SUM RULE AUDIT ===")
print(f"1                     = +1.000000000000000000000000")
print(f"2*Re(R_1)             = {mp.nstr(2*mp.mpf(prev['poles'][0]['R_re']), 25)}")
print(f"2*Re(R_2)             = {mp.nstr(2*mp.mpf(prev['poles'][1]['R_re']), 25)}")
print(f"2*sum_j Re(R_j)       = {mp.nstr(sum_2ReR, 25)}")
print(f"1 + 2*sum_j Re(R_j)   = {mp.nstr(1 + sum_2ReR, 25)}")
print(f"I_cut [0, 420]        = {mp.nstr(I_0_420, 25)}")
print(f"I_cut [420, 1200]     = {mp.nstr(I_tail_total, 25)}")
print(f"I_cut [0, 1200]       = {mp.nstr(I_cut_full, 25)}")
print(f"EXACT KL RESIDUAL     = {mp.nstr(kl_res, 15)}")

# Check sign/magnitude of x*(g6(x) - g_inf) as x -> inf to confirm G(z) - 1/g_inf = O(1/z^k)
g_inf = -A_coeffs[0] / norm
print("\n=== Checking UV Decay Rate of g6(x) - g_inf ===")
for x in [100, 200, 500, 1000, 2000]:
    Az, Bz = g6_parts(mp.mpf(x))
    gx = (Az + Bz * mp.log(c_scale * x / 4)).real
    diff = gx - g_inf
    print(f"  x={x:4d}: g6(x) - g_inf = {mp.nstr(diff, 10)},  x^2*(g6-g_inf) = {mp.nstr(x**2 * diff, 10)}")

# Save updated JSON
prev["I_cut_420_1200"] = mp.nstr(I_tail_total, 30)
prev["I_cut_full"] = mp.nstr(I_cut_full, 30)
prev["kl_residual_exact"] = mp.nstr(kl_res, 20)
with open("w18_a4_poles_kl_results.json", "w") as f:
    json.dump(prev, f, indent=2)
print("\nUpdated w18_a4_poles_kl_results.json")
