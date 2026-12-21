import mpmath as mp
import json
import os

mp.mp.dps = 120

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

# Precompute series coefficients up to MAX_M so |z| <= 500 converges to < 1e-100
MAX_M = 450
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

# Save normalization & coefficients metadata for downstream scripts
def g6_parts(z):
    """Return (A(z), B(z), Ap(z), Bp(z)) where g6(z) = A(z) + B(z)*ln(c_scale*z/4)."""
    Az = mp.mpc(0)
    Bz = mp.mpc(0)
    Ap = mp.mpc(0)
    Bp = mp.mpc(0)
    zm_1 = mp.mpc(1)
    for m in range(1, MAX_M):
        zm = zm_1 * z
        tA = zm * a_z[m]
        tB = zm * b_z[m]
        Az += tA
        Bz += tB
        Ap += m * zm_1 * a_z[m]
        Bp += m * zm_1 * b_z[m]
        if m > 20 and max(abs(tA), abs(tB)) < mp.mpf('1e-100') * (abs(Az) + abs(Bz) + 1):
            break
        zm_1 = zm
    return Az, Bz, Ap, Bp

def g6(z):
    Az, Bz, _, _ = g6_parts(z)
    L = mp.log(c_scale * z / 4)
    return Az + Bz * L

def g6p(z):
    _, Bz, Ap, Bp = g6_parts(z)
    L = mp.log(c_scale * z / 4)
    return Ap + Bp * L + Bz / z

print("=== M=6 ASS Exact Coefficients ===")
print("c6 =", [int(mp.nint(x)) for x in c6])
print("c_scale = sqrt(24/pi) =", mp.nstr(c_scale, 30))
print("norm (A_1 * c_scale)  =", mp.nstr(norm, 30))

# Check UV behavior along positive real axis
print("\n=== Positive Real Axis g6(x) Check ===")
for x in [1, 10, 50, 100, 200, 500]:
    vx = g6(mp.mpf(x))
    print(f"  x={x:4d}: g6(x) = {mp.nstr(vx.real, 18)} (imag={mp.nstr(vx.imag, 5)})")

# Note: use the fast exact integral representation at moderate dps ONLY if series overflows,
# Check series max term at |z| = 500
Az500, Bz500, _, _ = g6_parts(mp.mpf(500))
print("At x=500, g6(500) =", mp.nstr(Az500 + Bz500 * mp.log(c_scale * 500 / 4), 20))
# Cross check x=500 with direct Bessel K1 integral!
def g6_bessel(z):
    w = mp.sqrt(c_scale * z)
    def integrand(t):
        if t == 0:
            return mp.mpc(0)
        t4 = t**4
        P = mp.mpf(0)
        term = mp.mpf(1)
        for n, cn in enumerate(c6):
            if n > 0:
                term = term * t4 / n
            P += cn * term
        u = w * t
        return 4 * t**3 * mp.exp(-t4) * P * mp.besselk(1, u) / u
    # Compare against A_0
    val = mp.quad(integrand, [0, 0.5, 1.0, 2.0, 3.5])
    return (val - A_coeffs[0]) / norm

# Temporarily lower dps for quick integral sanity check
with mp.workdps(30):
    g_b_500 = g6_bessel(mp.mpf(500))
    print("Bessel cross-check g6(500) =", mp.nstr(g_b_500, 18))

# Switch to dps = 60 for pole finding and winding scan? Wait: at |z|=500, check max term size!
max_term = max(abs(a_z[m] * (500**m)) for m in range(1, MAX_M))
print(f"Max series term at |z|=500: {mp.nstr(max_term, 6)} -> need dps >= {int(mp.log10(max_term)) + 20}")

# 1. Scan for ALL complex zeros of g6(z) in upper half-disk |z| <= 500, Im(z) > 0
# First do a fast numpy grid scan of |g6(z)| and phase on |z| <= 500 to find every candidate minimum
import numpy as np

# Find zeta_1 and zeta_2 first using mpmath
z1_candidates = [mp.mpc('-2.0', '2.0'), mp.mpc('-5.0', '5.0'), mp.mpc('-10.0', '5.0'),
                 mp.mpc('-15.0', '10.0'), mp.mpc('-20.0', '10.0')]
found_poles = []

def add_pole(z):
    if z.imag <= mp.mpf('1e-8'):
        return
    if abs(z) > 550:
        return
    for p in found_poles:
        if abs(z - p) < mp.mpf('1e-5'):
            return
    found_poles.append(z)

# Known zeta_2
z2 = mp.findroot(g6, mp.mpc('-91.784345', '12.563455'), tol=mp.mpf('1e-50'))
add_pole(z2)

# Search for zeta_1 and any other poles using grid of initial guesses in upper half-plane |z| <= 500
# Using fast numpy float64 evaluation via the exact Bessel integral for |z| <= 500!
from scipy.special import kv as scipy_kv
t_nodes, w_nodes = np.polynomial.legendre.leggauss(300)
a_lim, b_lim = 0.0, 4.0
t_arr = 0.5 * (b_lim - a_lim) * t_nodes + 0.5 * (b_lim + a_lim)
wt_arr = 0.5 * (b_lim - a_lim) * w_nodes
c6_f = np.array([float(x) for x in c6])
t4_arr = t_arr**4
P_arr = sum(c6_f[n] * (t4_arr**n) / float(mp.factorial(n)) for n in range(len(c6_f)))
env6 = 4.0 * (t_arr**3) * np.exp(-t4_arr) * P_arr * wt_arr
cs_f = float(c_scale)
A0_f = float(A_coeffs[0])
norm_f = float(norm)

def g6_np(z):
    w = np.sqrt(cs_f * (z + 0j))
    u = w * t_arr
    val = np.sum(env6 * scipy_kv(1, u) / u)
    return (val - A0_f) / norm_f

# Coarse polar + Cartesian scan in Im(z) > 0, |z| <= 500
print("\n=== Scanning |z| <= 500 (Im(z) > 0) for ALL poles via g6_np ===")
re_grid = np.linspace(-500, 500, 121)
im_grid = np.concatenate(([0.5, 1.5, 3.0, 6.0], np.linspace(10, 500, 61)))
vals = np.zeros((len(im_grid), len(re_grid)), dtype=complex)
for i, yi in enumerate(im_grid):
    for j, xj in enumerate(re_grid):
        if xj*xj + yi*yi <= 520*520:
            vals[i, j] = g6_np(xj + 1j*yi)
        else:
            vals[i, j] = np.nan

# Find local minima of |g6|
mags = np.abs(vals)
min_pts = []
for i in range(1, len(im_grid)-1):
    for j in range(1, len(re_grid)-1):
        v = mags[i, j]
        if np.isnan(v):
            continue
        nb = mags[i-1:i+2, j-1:j+2]
        if np.all(np.isnan(nb)):
            continue
        if v <= np.nanmin(nb) and v < 10.0:
            min_pts.append((v, re_grid[j], im_grid[i]))
min_pts.sort()
print(f"Found {len(min_pts)} local minima candidates with |g6| < 10:")
for v, x, y in min_pts[:15]:
    print(f"  ({x:8.2f} + {y:7.2f}j): |g6| = {v:.6f}")

# Polish all candidates AND check standard radial rays near negative real axis!
# Near the negative real axis, zeros can have small imaginary part or very large |z|
print("\n=== Fine scan along negative real axis (x in [-500, 0], y in [0.01, 50]) ===")
re_neg = np.linspace(-500, -1, 500)
im_neg = np.geomspace(0.01, 50.0, 40)
neg_mags = np.zeros((len(im_neg), len(re_neg)))
for i, yi in enumerate(im_neg):
    for j, xj in enumerate(re_neg):
        neg_mags[i, j] = abs(g6_np(xj + 1j*yi))
for i in range(1, len(im_neg)-1):
    for j in range(1, len(re_neg)-1):
        v = neg_mags[i, j]
        if v <= np.min(neg_mags[i-1:i+2, j-1:j+2]) and v < 5.0:
            min_pts.append((v, re_neg[j], im_neg[i]))

# Also check near z=0 (|z| <= 20)
re_sm = np.linspace(-20, 20, 81)
im_sm = np.linspace(0.1, 20, 80)
sm_mags = np.zeros((len(im_sm), len(re_sm)))
for i, yi in enumerate(im_sm):
    for j, xj in enumerate(re_sm):
        sm_mags[i, j] = abs(g6_np(xj + 1j*yi))
for i in range(1, len(im_sm)-1):
    for j in range(1, len(im_sm)-1):
        v = sm_mags[i, j]
        if v <= np.min(sm_mags[i-1:i+2, j-1:j+2]) and v < 5.0:
            min_pts.append((v, re_sm[j], im_sm[i]))

# Polish every candidate in mpmath
for v, x, y in min_pts:
    try:
        z_cand = mp.findroot(g6, mp.mpc(float(x), float(y)), tol=mp.mpf('1e-50'), maxsteps=50)
        if abs(g6(z_cand)) < mp.mpf('1e-30') and z_cand.imag > mp.mpf('1e-8') and abs(z_cand) <= 550:
            add_pole(z_cand)
    except Exception:
        pass

# Sort poles by |z|
found_poles.sort(key=lambda z: abs(z))

print(f"\n=== ALL DISTINCT POLES FOUND IN Im(z) > 0, |z| <= 500: {len(found_poles)} ===")
pole_data = []
for idx, zp in enumerate(found_poles, 1):
    Rp = 1 / g6p(zp)
    alpha = mp.arg(zp) / mp.pi
    print(f"\nPole {idx}:")
    print(f"  zeta_{idx}   = {mp.nstr(zp, 30)}")
    print(f"  |zeta_{idx}| = {mp.nstr(abs(zp), 25)}")
    print(f"  arg/pi     = {mp.nstr(alpha, 15)}")
    print(f"  R_{idx}      = {mp.nstr(Rp, 30)}")
    print(f"  2*Re(R_{idx})= {mp.nstr(2*Rp.real, 30)}")
    print(f"  |g6(zeta)| = {mp.nstr(abs(g6(zp)), 8)}")
    pole_data.append({
        "index": idx,
        "zeta_re": mp.nstr(zp.real, 35),
        "zeta_im": mp.nstr(zp.imag, 35),
        "abs_zeta": mp.nstr(abs(zp), 30),
        "arg_over_pi": mp.nstr(alpha, 20),
        "R_re": mp.nstr(Rp.real, 35),
        "R_im": mp.nstr(Rp.imag, 35),
    })

# 2. Verify with the EXACT Argument Principle winding number on the upper half-disk |z| <= 500!
# Contour C: positive real axis from eps to R, semicircle R*e^{i theta} for theta in [0, pi-delta],
# negative real axis above the cut from -R + i*eps_cut to -eps + i*eps_cut,
# small quarter-circle around 0.
# Even cleaner: use g6_np on a dense adaptive contour (since N is an integer, 1e-4 accuracy proves N EXACTLY!).
def winding_number_uhp(R_max=500.0, r_min=0.1, eps=1e-4):
    pts = []
    # Positive real axis: r_min -> R_max
    pts.extend(np.geomspace(r_min, R_max, 800))
    # Upper semicircle: 0 -> pi (stop just above negative real axis)
    thetas = np.linspace(0, np.pi - eps/R_max, 3000)
    pts.extend(R_max * np.exp(1j * thetas))
    # Above negative real axis: -R_max -> -r_min
    xs = -np.geomspace(R_max, r_min, 1500)
    pts.extend(xs + 1j * eps)
    # Small upper semicircle around origin: pi -> 0
    th_sm = np.linspace(np.pi - eps/r_min, 0, 200)
    pts.extend(r_min * np.exp(1j * th_sm))
    pts = np.array(pts, dtype=complex)
    fvals = np.array([g6_np(z) for z in pts])
    dphi = np.angle(fvals[1:] / fvals[:-1])
    # close loop
    dphi_close = np.angle(fvals[0] / fvals[-1])
    total_winding = (np.sum(dphi) + dphi_close) / (2 * np.pi)
    return total_winding

for R_test in [100.0, 250.0, 500.0]:
    wn = winding_number_uhp(R_max=R_test)
    print(f"\nArgument Principle Winding Number in UHP (|z| <= {R_test:5.1f}): N = {wn:.6f} (nearest int: {round(wn)})")

# Also check if there are ANY zeros on the positive real axis x in (0, 500]
x_pos = np.geomspace(1e-3, 500.0, 1000)
g_pos = np.array([g6_np(x).real for x in x_pos])
print(f"\nPositive real axis min(g6(x)/x) = {np.min(g_pos/x_pos):.6f}, min(g6(x)) = {np.min(g_pos):.6f}, max(g6(x)) = {np.max(g_pos):.6f}")

# 3. Check exact Kallen-Lehmann sum rule: 1 + 2*sum_j Re(R_j) + I_cut = 0
# On the branch cut z = -s + i*0^+ (s > 0):
#   g6(-s + i0^+) = A(-s) + B(-s) * (ln(c_scale*s/4) + i*pi)
#   G(-s + i0^+) = 1 / g6(-s + i0^+)
#   Im G(-s + i0^+) = -pi * B(-s) / (Re_g^2 + (pi*B(-s))^2)
#   rho_cut(s) = -(1/pi) * Im G(-s + i0^+) = B(-s) / (Re_g^2 + (pi*B(-s))^2)
# Wait: check sign! In G(z) = 1/z + sum_j (R_j/(z-zeta_j) + R_j*/(z-zeta_j*)) + int_0^inf ds rho_cut(s)/(z+s)
# At z = -s + i0^+, 1/(z+s) = P(1/(z+s)) - i*pi*delta(0) -> Im G(-s+i0^+) = -pi * rho_cut(s)!
# So rho_cut(s) = -(1/pi) * Im G(-s + i0^+) = +B(-s) / (Re_g^2 + (pi*B(-s))^2).
# And as z -> +inf (real), if G(z) = o(1/z):
#   z * G(z) -> 0  =>  1 + 2*sum_j Re(R_j) + int_0^inf rho_cut(s) ds = 0!
# Wait: let's check what z * G(z) approaches as z -> +inf!
print("\n=== UV Asymptotics z * G(z) = z / g6(z) ===")
for x in [10, 50, 100, 200, 500, 1000, 5000]:
    vx = g6_np(x).real
    print(f"  x={x:5d}: g6(x) = {vx:12.6f},  x/g6(x) = {x/vx:.8f}")

# Compute I_cut to high precision using mpmath!
# First check rho_cut(s) across decades of s
print("\n=== Spectral Density rho_cut(s) = -(1/pi)*Im G(-s + i0^+) ===")
def rho_cut_np(s):
    # Use Bessel integral at z = -s + i*1e-12*s
    val = g6_np(-s + 1j * 1e-10 * s)
    return -(1.0 / np.pi) * (1.0 / val).imag

def rho_cut_mp(s):
    Az, Bz, _, _ = g6_parts(-s)
    L_re = mp.log(c_scale * s / 4)
    re_g = Az.real + Bz.real * L_re
    im_g = mp.pi * Bz.real
    return Bz.real / (re_g**2 + im_g**2)

for s in [0.1, 1.0, 5.0, 10.0, 30.0, 60.0, 90.0, 120.0, 200.0, 500.0, 1000.0, 5000.0, 50000.0]:
    print(f"  s={s:8.1f}: rho_cut(s) = {rho_cut_np(s):+.12e}")

# High-precision integration of I_cut using mpmath on s in [0, 300] (series)
# and check tail [300, inf) via u = 1/s substitution using Bessel / asymptotic!
print("\n=== High-Precision KL Sum Rule Computation ===")
with mp.workdps(40):
    # Breakpoint integration for sharp peak near zeta_2 (Re ~ -91.78, Im ~ 12.56) and zeta_1
    pts_break = [0, 1, 5, 10, 20, 40, 70, 92, 120, 160, 220, 300, 420]
    I_parts = []
    for a, b in zip(pts_break[:-1], pts_break[1:]):
        I_ab = mp.quad(rho_cut_mp, [a, b])
        I_parts.append(I_ab)
        print(f"  I_cut[{a:3d}, {b:3d}] = {mp.nstr(I_ab, 20)}")
    I_0_420 = sum(I_parts)

# Tail [420, inf) using fast accurate Gauss-Legendre in t = ln(s) from ln(420) to ln(1e12)!
# Notice rho_cut(s) is super smooth for s > 420!
t_lo, t_hi = np.log(420.0), np.log(1e14)
# Subdivide into panels
panels = np.linspace(t_lo, t_hi, 30)
gl_x, gl_w = np.polynomial.legendre.leggauss(64)
I_tail = 0.0
for a, b in zip(panels[:-1], panels[1:]):
    ts = 0.5*(b-a)*gl_x + 0.5*(b+a)
    ws = 0.5*(b-a)*gl_w
    ss = np.exp(ts)
    I_tail += np.sum(ws * ss * np.array([rho_cut_np(s) for s in ss]))

# Also check the analytic asymptotic tail of g6(-s + i0^+) as s -> inf!
# As x -> inf, F_6(w) = 4 int dt t^3 e^{-t^4} P_6(t^4) K_1(wt)/(wt) -> -A_0/norm = const!
# Wait: as Z = w^2 -> inf, K_1(wt)/(wt) -> 0!
# So g6(z) -> -A_0 / norm = -F_6(0) / (A_1 * c_scale) = CONSTANT!!
# WAIT A SECOND! CHECK THAT!
g_inf = -A_coeffs[0] / norm
print(f"\nExact UV limit g6(inf) = -A_0/norm = {mp.nstr(g_inf, 25)}")
print("Check: at large z, g6(z) -> const, so G(z) = 1/g6(z) -> 1/g_inf (NONZERO CONSTANT!!)")
# Wait: let's check what 1 + 2*sum Re(R_j) + I_cut gives!
sum_2ReR = sum(2 * mp.mpc(p["R_re"], p["R_im"]).real for p in pole_data)
print(f"\n1.0                  = +1.000000000000000000")
print(f"2*sum_j Re(R_j)      = {mp.nstr(sum_2ReR, 22)}")
print(f"1 + 2*sum_j Re(R_j)  = {mp.nstr(1 + sum_2ReR, 22)}")
print(f"I_cut [0, 420]       = {mp.nstr(I_0_420, 22)}")
print(f"I_cut [420, 1e14]    = {I_tail:+.18f}")
print(f"I_cut total          = {mp.nstr(I_0_420 + I_tail, 22)}")
residual = 1 + sum_2ReR + I_0_420 + I_tail
print(f"KL RESIDUAL (1 + 2*sum Re(R) + I_cut) = {mp.nstr(residual, 12)}")

# Save results
out = {
    "c6": [int(mp.nint(x)) for x in c6],
    "c_scale": mp.nstr(c_scale, 35),
    "norm": mp.nstr(norm, 35),
    "g_inf": mp.nstr(g_inf, 35),
    "poles": pole_data,
    "sum_2ReR": mp.nstr(sum_2ReR, 30),
    "I_cut_0_420": mp.nstr(I_0_420, 30),
    "I_cut_tail_est": float(I_tail),
    "kl_residual_est": mp.nstr(residual, 15),
}
with open("w18_a4_poles_kl_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved w18_a4_poles_kl_results.json")
