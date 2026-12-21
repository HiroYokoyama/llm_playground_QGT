import numpy as np
import sympy as sp

def sigma_ksw(N, q):
    """Exact Witten (2021) KSW sum of absolute arguments in (-pi, pi]."""
    lam0 = - (N**2) / q
    lam_s = q
    a0 = abs(np.angle(lam0))
    as_ = abs(np.angle(lam_s))
    return a0 + 3.0 * as_, a0, as_

def pform_re_signs(N, q):
    """Check Re(sqrt(g) * prod_{a in S} lam_a^{-1}) for p = 0,1,2,3,4."""
    lam0 = -(N**2) / q
    lam1 = q
    # Principal square root with branch cut on negative real axis:
    # sqrt(g) = exp(0.5 * (log(lam0) + 3*log(lam1)))
    def clog(z):
        return np.log(abs(z)) + 1j * np.angle(z)
    half_log_g = 0.5 * (clog(lam0) + 3.0 * clog(lam1))
    results = {}
    # For each p = 0..4, there are two types of subsets S of size p:
    # (a) without index 0 (purely spatial p-form), possible if p <= 3
    # (b) with index 0 (time-space p-form), possible if p >= 1
    for p in range(5):
        vals = []
        if p <= 3:
            v = np.exp(half_log_g - p * clog(lam1))
            vals.append(("spatial", v.real))
        if p >= 1:
            v = np.exp(half_log_g - clog(lam0) - (p - 1) * clog(lam1))
            vals.append(("time+spatial", v.real))
        results[p] = vals
    return results

print("=== 1. EXACT KSW CHECK ALONG STRAIGHT-LINE t in (0, 1] ===")
ts = np.linspace(1e-6, 1.0, 20001)
saddles = [
    ("HH saddle N2 = +3 - i (p0=-3i)", 3.0 - 1.0j, -3.0j),
    ("Anti-HH saddle N3 = +3 + i (p0=+3i)", 3.0 + 1.0j, +3.0j),
    ("HH mirror N1 = -3 - i (p0=-3i)", -3.0 - 1.0j, -3.0j),
    ("Anti-HH mirror N4 = -3 + i (p0=+3i)", -3.0 + 1.0j, +3.0j),
]

for name, N, p0 in saddles:
    # q(t) = q0 + (-2/3 * N * p0) t + N^2 t^2, with q0 = 10 - (-2/3*N*p0) - N^2
    c1 = -(2.0/3.0) * N * p0
    q0 = 10.0 - c1 - N**2
    qs = q0 + c1 * ts + N**2 * ts**2
    sigs = np.array([sigma_ksw(N, q)[0] for q in qs])
    a0s = np.array([sigma_ksw(N, q)[1] for q in qs])
    ass = np.array([sigma_ksw(N, q)[2] for q in qs])
    imax = np.argmax(sigs)
    imin = np.argmin(sigs)
    print(f"\n{name}:")
    print(f"  q(0) = {q0:.6e}, c1 = {c1}, N^2 = {N**2}")
    print(f"  At t=0+:  Sigma = {sigs[0]:.6f} (Sigma/pi = {sigs[0]/np.pi:.6f}) | |arg(lam0)|={a0s[0]:.6f}, |arg(q)|={ass[0]:.6f}")
    print(f"  At t=1:   Sigma = {sigs[-1]:.6f} (Sigma/pi = {sigs[-1]/np.pi:.6f}) | |arg(lam0)|={a0s[-1]:.6f}, |arg(q)|={ass[-1]:.6f}")
    print(f"  MAX:      Sigma = {sigs[imax]:.6f} (Sigma/pi = {sigs[imax]/np.pi:.6f}) at t = {ts[imax]:.6f} | q = {qs[imax]:.4f}")
    print(f"  MIN:      Sigma = {sigs[imin]:.6f} (Sigma/pi = {sigs[imin]/np.pi:.6f}) at t = {ts[imin]:.6f}")
    print(f"  Allowable (Sigma < pi for all t in (0,1])? {np.all(sigs < np.pi)}")
    # Check p-form Re > 0 at t = 0+, 0.1, 0.5, 1.0
    for tt in [1e-4, 0.1, 0.5, 1.0]:
        qt = q0 + c1 * tt + N**2 * tt**2
        pf = pform_re_signs(N, qt)
        all_pos = all(r > 0 for vals in pf.values() for _, r in vals)
        min_re = min(r for vals in pf.values() for _, r in vals)
        print(f"  p-form check at t={tt:6.4f}: all Re > 0? {str(all_pos):5s} (min Re = {min_re:+.6e})")

print("\n=== 2. ANALYTIC LIMIT AS t -> 0+ FOR HH (N2 = 3 - i) ===")
N2 = 3.0 - 1.0j
c1_2 = 2.0j * N2
lam0_0 = -N2**2 / c1_2
print(f"N2 = {N2}")
print(f"q(t) ~ c1*t = ({c1_2})*t  => arg(q(0+)) = {np.angle(c1_2):.6f} rad ({np.degrees(np.angle(c1_2)):.4f} deg)")
print(f"-N2^2/q(t) ~ (-N2^2/c1)/t = ({lam0_0})/t = (i*N2/2)/t => arg(lam0(0+)) = {np.angle(lam0_0):.6f} rad ({np.degrees(np.angle(lam0_0)):.4f} deg)")
sig0 = abs(np.angle(lam0_0)) + 3*abs(np.angle(c1_2))
print(f"Sigma_KSW(0+) = {sig0:.6f} rad = {sig0/np.pi:.6f} * pi")
print(f"Notice: for ANY N = 3 - i (first/fourth quadrant), arg(i*N) = pi/2 + arg(N)!")
print(f"  If N = |N| e^(i phi) with phi in (-pi/2, 0): arg(q(0+)) = pi/2 + phi in (0, pi/2),")
print(f"  and arg(lam0(0+)) = pi/2 + phi in (0, pi/2)!")
print(f"  So Sigma_KSW(0+) = 4 * (pi/2 + phi) = 2*pi + 4*phi.")
print(f"  Here phi = -atan(1/3) = {np.arctan(-1/3):.6f} rad ({np.degrees(np.arctan(-1/3)):.4f} deg).")
print(f"  So Sigma_KSW(0+) = 2*pi - 4*atan(1/3) = {2*np.pi - 4*np.arctan(1/3):.6f} rad = {(2 - 4*np.arctan(1/3)/np.pi):.6f} * pi > pi!!")
print("  Check if straight-line t in [0,1] violates KSW at t=0+, even though a DEFORMED contour in complex t-plane IS allowable!")

print("\n=== 3. DEFORMED CONTOUR CHECK: EUCLIDEAN CAP + LORENTZIAN EXPANSION (S4 -> dS4) ===")
# Standard no-boundary geometry: q(tau) = sin^2(tau) for tau in [0, pi/2] (Euclidean S4 cap),
# followed by tau = pi/2 + i*u for u in [0, u_max] where cosh^2(u_max) = 10.
# Along a smooth path avoiding the corner, ds^2 = dtau^2 + sin^2(tau) dOmega_3^2 (in Euclidean convention!)
u_max = np.arccosh(np.sqrt(10.0))
print(f"u_max = arccosh(sqrt(10)) = {u_max:.6f}")
# Along Euclidean cap: tau real in (0, pi/2): dtau^2 > 0, sin^2(tau) > 0 => Sigma = 0
# Along Lorentzian phase: tau = pi/2 + i*u: dtau^2 = -du^2 < 0, sin^2(tau) = cosh^2(u) > 0 => Sigma = pi (boundary)
# With infinitesimal smoothing tau(s) = pi/2 - delta + i*u (delta > 0 small), or shifting Im(N) < 0 slightly:
# Check q(0) != 0 small perturbation (modeling backreaction epsilon):
print("\n=== 4. SENSITIVITY TO SMALL COMPLEX q(0) (BACKREACTION PROXY) ===")
# Test both: fixed N = 3-i with small q0 = eps * exp(i*theta), AND exact complex-conjugate symmetry
print(f"{'q0':>24} | {'Max Sigma(t)':>14} | {'Sigma/pi':>10} | {'t_max':>10} | {'Allowable?':>10}")
print("-" * 80)
for q0_test in [
    0.0 + 0.0j,
    1e-3 + 0.0j,
    1e-2 + 0.0j,
    0.1 + 0.0j,
    0.0 - 0.1j,
    0.0 + 0.1j,
    0.05 - 0.05j,
    0.05 + 0.05j,
]:
    N = 3.0 - 1.0j
    qs = q0_test + (10.0 - q0_test - N**2) * ts + N**2 * ts**2
    sigs = np.array([sigma_ksw(N, q)[0] for q in qs])
    imax = np.argmax(sigs)
    print(f"{q0_test.real:+10.4f}{q0_test.imag:+10.4f}i | {sigs[imax]:14.6f} | {sigs[imax]/np.pi:10.6f} | {ts[imax]:10.6f} | {str(np.all(sigs < np.pi)):>10}")

print("\n=== 5. TEST 2 SUPPLEMENT: REAL SHIFTED GAUSSIAN WITH FIXED qbar0, pbar0=0 ===")
# Psi_0(q0) = exp(-(q0 - qbar0)^2 / (2*sigma^2)) with qbar0 = 1.0 (purely real, pbar0 = 0)
from scipy import optimize
lam_val = 3.0
q1_val = 10.0
qbar0_val = 1.0
print(f"Real Gaussian Psi_0(q0) = exp(-(q0 - {qbar0_val})^2 / (2*sigma^2)), pbar0 = 0:")
print(f"{'sigma':>8} | {'alpha_eff':>10} | {'N_s':>22} | {'q(0)':>22} | {'p(0)':>22}")
print("-" * 98)
for sig in [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]:
    a_eff = qbar0_val / (sig**2)
    def g_eff(Nc):
        a = -1.0 / (2.0 * sig**2) - 3j * np.pi**2 / (2.0 * Nc)
        b = a_eff + 3j * np.pi**2 * q1_val / Nc - 1j * np.pi**2 * lam_val * Nc
        c = 2j * np.pi**2 * (-3 * q1_val**2 / (4 * Nc) + 3 * Nc - lam_val * Nc * q1_val / 2 + lam_val**2 * Nc**3 / 36)
        q0c = -b / (2.0 * a)
        return c - b**2 / (4.0 * a), q0c
    def res(x):
        Nc = x[0] + 1j * x[1]
        eps = 1e-7
        d = (g_eff(Nc + eps)[0] - g_eff(Nc - eps)[0]) / (2 * eps)
        return [d.real, d.imag]
    sol = optimize.root(res, [3.0, -1.0], tol=1e-11)
    Ns = sol.x[0] + 1j * sol.x[1]
    _, q0s = g_eff(Ns)
    p0s = -3.0 * (q1_val - q0s - Ns**2) / (2.0 * Ns)
    print(f"{sig:8.2f} | {a_eff:10.4f} | {Ns.real:+10.6f}{Ns.imag:+10.6f}i | {q0s.real:+10.6f}{q0s.imag:+10.6f}i | {p0s.real:+10.6f}{p0s.imag:+10.6f}i")
