import json
import csv
import math
import mpmath as mp

mp.mp.dps = 80

# 4D Benincasa-Dowker-Glaser parameters
ALPHA_4 = mp.mpf(4) / mp.sqrt(6)
C_DG = [mp.mpf(1), mp.mpf(-9), mp.mpf(16), mp.mpf(-8)]
C_4 = mp.pi / 24  # Volume of 4D causal diamond V = (pi/24) tau^4

def moment_V(a):
    """Exact integral int_0^inf e^{-V} sum_n C_n (V^n/n!) V^a dV."""
    s = mp.mpf(0)
    for n, cn in enumerate(C_DG):
        s += cn / mp.factorial(n) * mp.gamma(n + a + 1)
    return s

def dmoment_V(a):
    """Exact derivative d/da moment_V(a) = int_0^inf K(V) V^a log(V) dV."""
    s = mp.mpf(0)
    for n, cn in enumerate(C_DG):
        s += cn / mp.factorial(n) * mp.gamma(n + a + 1) * mp.digamma(n + a + 1)
    return s

# Precompute exact super-exponentially convergent series coefficients:
# F_4(z) = sum_{k=1}^{KMAX} (c_k + c_{k,log} * log(z)) * z^k
KMAX = 140
c_const = [mp.mpf(0)] * (KMAX + 1)
c_log = [mp.mpf(0)] * (KMAX + 1)

log_2 = mp.log(2)
log_c4 = mp.log(C_4)

for k in range(KMAX + 1):
    a = mp.mpf(k) / 2
    mv = moment_V(a)
    dmv = dmoment_V(a)
    pref = (
        mp.pi
        / (C_4 ** ((k + 2) / mp.mpf(2)))
        * (mp.mpf(1) / 2) ** (2 * k + 2)
        / (mp.factorial(k) * mp.factorial(k + 1))
    )
    cl = ALPHA_4 * pref * mv
    cc = ALPHA_4 * pref * (
        mv * (-2 * log_2 - mp.mpf(1) / 2 * log_c4 - mp.digamma(k + 1) - mp.digamma(k + 2))
        + mp.mpf(1) / 2 * dmv
    )
    if k == 0:
        cc -= ALPHA_4  # subtract local term -alpha_4
    c_log[k] = cl
    c_const[k] = cc

def F4(z):
    """Exact 4D smeared BD4 momentum-space form factor F_4(z) on principal sheet arg(z) in (-pi, pi)."""
    z = mp.mpc(z)
    if z == 0:
        return mp.mpc(0)
    lz = mp.log(z)
    total = mp.mpc(0)
    zp = mp.mpc(1)
    for k in range(KMAX + 1):
        if k > 0:
            zp *= z
        term = (c_const[k] + c_log[k] * lz) * zp
        total += term
        if k > 10 and abs(term) < mp.mpf('1e-60') * max(abs(total), mp.mpf(1)):
            break
    return total

def dF4(z):
    """Exact derivative F_4'(z) on principal sheet."""
    z = mp.mpc(z)
    if z == 0:
        return mp.mpc(-1)
    lz = mp.log(z)
    total = mp.mpc(0)
    zp = mp.mpc(1)  # z^{k-1}
    for k in range(1, KMAX + 1):
        if k > 1:
            zp *= z
        term = (k * c_const[k] + c_log[k] + k * c_log[k] * lz) * zp
        total += term
        if k > 10 and abs(term) < mp.mpf('1e-60') * max(abs(total), mp.mpf(1)):
            break
    return total

def F4_quad(z):
    """Direct 1D numerical quadrature of Lorentzian Bessel integral for cross-validation."""
    z = mp.mpc(z)
    sz = mp.sqrt(z)
    def integrand(tau):
        V = C_4 * tau**4
        P = C_DG[0] + C_DG[1]*V + C_DG[2]*V**2/2 + C_DG[3]*V**3/6
        return tau**2 * mp.exp(-V) * P * mp.besselk(1, sz * tau)
    val = mp.quad(integrand, [0, 1, 2, 5, 10])
    return ALPHA_4 * (-1 + 4 * mp.pi / sz * val)

def F4_UV_asymptotic(z):
    """As z -> inf with Re(sqrt(z)) > 0, integral -> 0, so F_4(z) -> -alpha_4 = -4/sqrt(6)."""
    return -ALPHA_4

print("=== 1. EXACT IR EXPANSION VERIFICATION ===")
print(f"alpha_4 = 4/sqrt(6) = {mp.nstr(ALPHA_4, 25)}")
print(f"c_0     = {mp.nstr(c_const[0], 25)} (log: {mp.nstr(c_log[0], 15)})")
print(f"c_1     = {mp.nstr(c_const[1], 25)} (log: {mp.nstr(c_log[1], 15)})")
print(f"c_2     = {mp.nstr(c_const[2], 25)} (log: {mp.nstr(c_log[2], 25)})")
print(f"c_3     = {mp.nstr(c_const[3], 25)} (log: {mp.nstr(c_log[3], 25)})")
print(f"c_4     = {mp.nstr(c_const[4], 25)} (log: {mp.nstr(c_log[4], 25)})")

print("\n=== 2. CROSS-CHECK SERIES VS DIRECT BESSEL QUADRATURE ===")
mp.mp.dps = 50
test_points = [
    ("spacelike z=0.5", mp.mpc(0.5, 0)),
    ("spacelike z=2.0", mp.mpc(2.0, 0)),
    ("spacelike z=10.0", mp.mpc(10.0, 0)),
    ("spacelike z=40.0", mp.mpc(40.0, 0)),
    ("timelike z=-2.0-1e-12i", mp.mpc(-2.0, -1e-12)),
    ("complex z=-5+5i", mp.mpc(-5.0, 5.0)),
    ("complex z=10+20i", mp.mpc(10.0, 20.0)),
]
xcheck_results = []
for label, zp in test_points:
    vs = F4(zp)
    vq = F4_quad(zp)
    rel_err = abs(vs - vq) / max(abs(vs), mp.mpf(1e-30))
    print(f"{label:26s} | series={mp.nstr(vs, 14):>36s} | rel_err={mp.nstr(rel_err, 5)}")
    xcheck_results.append({
        "label": label,
        "z_re": float(zp.real), "z_im": float(zp.imag),
        "series_re": float(vs.real), "series_im": float(vs.imag),
        "quad_re": float(vq.real), "quad_im": float(vq.imag),
        "rel_err": float(rel_err),
    })

print("\n=== 3. UV ASYMPTOTICS (z -> +inf) ===")
for zv in [10, 25, 50, 100, 500]:
    val = F4(zv)
    print(f"z = {zv:4d}: F_4(z) = {mp.nstr(val, 15)}, -alpha_4 = {mp.nstr(-ALPHA_4, 15)}")

print("\n=== 4. REAL AXIS SCAN (SPACELIKE z>0 AND TIMELIKE z<0-i0+) ===")
real_rows = []
for zv in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0]:
    val = F4(zv)
    real_rows.append({"region": "spacelike", "z": zv, "F4_re": float(val.real), "F4_im": float(val.imag), "abs_F4": float(abs(val))})
for zv in [-0.01, -0.1, -0.5, -1.0, -2.0, -5.0, -10.0, -20.0, -30.0, -50.0]:
    val = F4(mp.mpc(zv, -1e-18))
    real_rows.append({"region": "timelike_retarded", "z": zv, "F4_re": float(val.real), "F4_im": float(val.imag), "abs_F4": float(abs(val))})

print("Spacelike F_4(z) sign check (all < 0 for z > 0?):")
sp_vals = [r["F4_re"] for r in real_rows if r["region"] == "spacelike"]
print(f"  min={min(sp_vals):.6f}, max={max(sp_vals):.6f}")
print("Timelike retarded F_4(-|z| - i0+) sample:")
for r in real_rows:
    if r["region"] == "timelike_retarded" and r["z"] in [-1.0, -5.0, -10.0, -20.0, -50.0]:
        print(f"  z={r['z']:6.1f}: F_4 = {r['F4_re']:+.8f} {r['F4_im']:+.8f}i")

print("\n=== 5. ARGUMENT-PRINCIPLE CONTOUR INTEGRALS IN |z| <= 50 ===")
# Keyhole contour around branch cut (-inf, 0] with outer radius R and inner radius r_in,
# split into upper half-plane (UHP: arg from eps_cut to pi-eps_cut) and lower half-plane (LHP)
# Actually, by Schwarz reflection F4(z*) = F4(z)*, zeros come in complex-conjugate pairs!
# So we only need to count zeros strictly inside the Upper Half-Plane (UHP) domain:
#   r_in <= |z| <= R,  delta <= arg(z) <= pi - delta.
mp.mp.dps = 40

def arg_principle_uhp(R_in, R_out, delta=mp.mpf('1e-5'), n_rad=160, n_arc=240):
    """Compute (1/(2*pi*i)) oint F4'(z)/F4(z) dz counterclockwise over UHP annulus sector.
    Uses composite midpoint/Simpson rule on smooth contour edges — fast and accurate."""
    def integrand(z):
        return dF4(z) / F4(z)

    def simpson_edge(z_fn, a, b, n):
        if n % 2 == 1:
            n += 1
        h = (b - a) / n
        total = integrand(z_fn(a)) + integrand(z_fn(b))
        # multiply by derivative dz/dt
        eps_fd = h * mp.mpf('1e-6')
        def f(t):
            zt = z_fn(t)
            # exact tangent handled by caller
            return zt
        return None

    e1 = mp.exp(1j * delta)
    e3 = mp.exp(1j * (mp.pi - delta))

    def integrate_line(p0, p1, n):
        if n % 2 == 1:
            n += 1
        dp = (p1 - p0) / n
        s = integrand(p0) + integrand(p1)
        for j in range(1, n):
            w = 4 if j % 2 == 1 else 2
            s += w * integrand(p0 + j * dp)
        return s * (dp / 3)

    def integrate_arc(R, th0, th1, n):
        if n % 2 == 1:
            n += 1
        dth = (th1 - th0) / n
        def g(th):
            z = R * mp.exp(1j * th)
            return integrand(z) * (1j * z)
        s = g(th0) + g(th1)
        for j in range(1, n):
            w = 4 if j % 2 == 1 else 2
            s += w * g(th0 + j * dth)
        return s * (dth / 3)

    I1 = integrate_line(R_in * e1, R_out * e1, n_rad)
    I2 = integrate_arc(R_out, delta, mp.pi - delta, n_arc)
    I3 = integrate_line(R_out * e3, R_in * e3, n_rad)
    I4 = integrate_arc(R_in, mp.pi - delta, delta, n_arc)
    return (I1 + I2 + I3 + I4) / (2 * mp.pi * 1j)

# Use dps=35 for contour speed (still 35 digits!)
mp.mp.dps = 35
annuli = [(0.1, 5), (5, 12), (12, 20), (20, 35), (35, 50)]
annulus_counts = []
total_uhp_zeros = 0
for r1, r2 in annuli:
    N = arg_principle_uhp(r1, r2, n_rad=80, n_arc=120)
    n_int = int(round(float(N.real)))
    total_uhp_zeros += n_int
    print(f"UHP annulus [{r1:4.1f}, {r2:4.1f}]: N = {mp.nstr(N.real, 8)} {mp.nstr(N.imag, 5)}i -> {n_int} zero(s)", flush=True)
    annulus_counts.append({
        "R_in": r1, "R_out": r2,
        "N_re": float(N.real), "N_im": float(N.imag),
        "count_uhp": n_int
    })

print(f"TOTAL zeros strictly inside UHP for 0.1 <= |z| <= 50: {total_uhp_zeros}", flush=True)

N_tiny = arg_principle_uhp(0.001, 0.1, n_rad=60, n_arc=80)
print(f"UHP annulus [0.001, 0.1]: N = {mp.nstr(N_tiny.real, 8)} {mp.nstr(N_tiny.imag, 5)}i -> {int(round(float(N_tiny.real)))} zero(s)", flush=True)

print("\n=== 6. LOCATING ALL ZEROS IN |z| <= 50 (GRID + NEWTON-RAPHSON) ===", flush=True)
def newton_root(z0, max_iter=50, tol=mp.mpf('1e-30')):
    z = mp.mpc(z0)
    for _ in range(max_iter):
        fv = F4(z)
        dfv = dF4(z)
        if abs(dfv) == 0:
            break
        dz = fv / dfv
        z -= dz
        if abs(dz) < tol:
            break
        if abs(z) > 200:
            return None
    if abs(F4(z)) < mp.mpf('1e-20') and z.imag > 0 and abs(z) <= 155:
        return z
    return None

# Scan polar grid in UHP for starting guesses
found_uhp = []
import numpy as np
rs = np.linspace(0.2, 52.0, 20)
ths = np.linspace(0.05, math.pi - 0.05, 14)
for r in rs:
    for th in ths:
        z0 = mp.mpc(r * math.cos(th), r * math.sin(th))
        root = newton_root(z0, max_iter=25, tol=mp.mpf('1e-20'))
        if root is not None:
            if all(abs(root - existing) > mp.mpf('1e-6') for existing in found_uhp):
                found_uhp.append(root)

# Refine each root to 50 digits
mp.mp.dps = 60
refined_poles = []
for z0 in sorted(found_uhp, key=lambda x: abs(x)):
    z = newton_root(z0, max_iter=60, tol=mp.mpf('1e-50'))
    if z is None:
        continue
    fv = F4(z)
    dfv = dF4(z)
    # Propagator is G(z) = -1 / F4(z), so near z = 0: F4(z) ~ -z => G(z) ~ 1/z (residue R_0 = +1)
    # At simple pole z_n: residue R_n = -1 / F4'(z_n)
    R_n = -1 / dfv
    m2_over_ms2 = -z  # since z = k^2 ell_s^2 = -m^2 ell_s^2 in (-,+,+,+) signature
    pole_entry = {
        "z_re": float(z.real),
        "z_im": float(z.imag),
        "abs_z": float(abs(z)),
        "arg_z_deg": float(mp.arg(z) * 180 / mp.pi),
        "m2_re": float(m2_over_ms2.real),
        "m2_im": float(m2_over_ms2.imag),
        "sqrt_m2_re": float(mp.sqrt(m2_over_ms2).real),
        "sqrt_m2_im": float(mp.sqrt(m2_over_ms2).imag),
        "F4_prime_re": float(dfv.real),
        "F4_prime_im": float(dfv.imag),
        "res_G_re": float(R_n.real),
        "res_G_im": float(R_n.imag),
        "abs_res_G": float(abs(R_n)),
        "residual_abs_F4": float(abs(fv)),
        "z_re_str": mp.nstr(z.real, 30),
        "z_im_str": mp.nstr(z.imag, 30),
        "res_re_str": mp.nstr(R_n.real, 20),
        "res_im_str": mp.nstr(R_n.imag, 20),
    }
    refined_poles.append(pole_entry)
    print(f"POLE z = {mp.nstr(z.real, 18)} + {mp.nstr(z.imag, 18)}i  (|z|={float(abs(z)):.6f})", flush=True)
    print(f"  m^2 * ell_s^2 = -z = {mp.nstr(m2_over_ms2.real, 15)} + {mp.nstr(m2_over_ms2.imag, 15)}i", flush=True)
    print(f"  M_pole * ell_s = sqrt(-z) = {mp.nstr(mp.sqrt(m2_over_ms2).real, 12)} + {mp.nstr(mp.sqrt(m2_over_ms2).imag, 12)}i", flush=True)
    print(f"  F4'(z) = {mp.nstr(dfv.real, 12)} + {mp.nstr(dfv.imag, 12)}i", flush=True)
    print(f"  Propagator residue R_n = -1/F4'(z) = {mp.nstr(R_n.real, 12)} + {mp.nstr(R_n.imag, 12)}i", flush=True)
    print(f"  |F4(z)| residual = {mp.nstr(abs(fv), 5)}", flush=True)

# Also check larger radius R = 50..150 just to check if there are any more zeros at all!
print("\n=== 7. EXTENDED SEARCH FOR |z| in [50, 150] ===", flush=True)
mp.mp.dps = 35
N_ext = arg_principle_uhp(50, 150, n_rad=80, n_arc=120)
print(f"UHP annulus [50, 150]: N = {mp.nstr(N_ext.real, 8)} {mp.nstr(N_ext.imag, 5)}i -> {int(round(float(N_ext.real)))} zero(s)", flush=True)

# Check UV asymptotic limit of F_4(z) along rays in the complex plane
print("\n=== 8. PHASE OF F_4(z) AT |z| = 50 (CHECK CONVERGENCE TO -alpha_4) ===", flush=True)
for deg in [0, 30, 60, 90, 120, 150, 175]:
    th = mp.pi * deg / 180
    zp = 50 * mp.exp(1j * th)
    val = F4(zp)
    print(f"  arg={deg:3d} deg: F_4 = {mp.nstr(val.real, 10):>14s} {mp.nstr(val.imag, 10):>14s}i  (|F4 + alpha_4| = {mp.nstr(abs(val + ALPHA_4), 6)})", flush=True)

# Compute induced physical ghost scale for W27-A2 parameterizations
print("\n=== 9. PHYSICAL GHOST / LEE-WICK SCALE VS M_P ===")
M_P_GeV = 1.22089e19  # Planck mass in GeV (reduced M_Pl ~ 2.435e18 GeV)
if refined_poles:
    z1_abs = refined_poles[0]["abs_z"]
    sqrt_z1_abs = math.sqrt(z1_abs)
    sqrt_m2_re = refined_poles[0]["sqrt_m2_re"]
    sqrt_m2_im = refined_poles[0]["sqrt_m2_im"]
    for label, ell_s_over_ell_P in [("W27-A2 n=4 (ell_s/ell_P = 233)", 233.0), ("W27-A2 n=2 (ell_s/ell_P = 5.4e4)", 5.4e4)]:
        E_mod_over_MP = sqrt_z1_abs / ell_s_over_ell_P
        E_re_over_MP = sqrt_m2_re / ell_s_over_ell_P
        print(f"{label}:")
        print(f"  |M_LW| / M_P = sqrt(|z_1|) / (ell_s/ell_P) = {E_mod_over_MP:.6e}  ({E_mod_over_MP * M_P_GeV:.4e} GeV)")
        print(f"  Re(M_LW) / M_P = {E_re_over_MP:.6e}  ({E_re_over_MP * M_P_GeV:.4e} GeV)")
        print(f"  |Gamma_LW| / Re(M_LW) = {2 * abs(sqrt_m2_im) / sqrt_m2_re:.4f}")

# Save JSON summary
summary = {
    "alpha_4": float(ALPHA_4),
    "C_DG": [float(x) for x in C_DG],
    "c_4": float(C_4),
    "IR_expansion": {
        "c_0": float(c_const[0]), "c_0_log": float(c_log[0]),
        "c_1": float(c_const[1]), "c_1_log": float(c_log[1]),
        "c_2": float(c_const[2]), "c_2_log": float(c_log[2]),
        "c_3": float(c_const[3]), "c_3_log": float(c_log[3]),
        "c_4": float(c_const[4]), "c_4_log": float(c_log[4]),
    },
    "cross_check_quadrature": xcheck_results,
    "arg_principle_annuli_uhp": annulus_counts,
    "arg_principle_tiny_uhp": {"R_in": 0.001, "R_out": 0.1, "N_re": float(N_tiny.real), "N_im": float(N_tiny.imag)},
    "arg_principle_ext_uhp": {"R_in": 50, "R_out": 150, "N_re": float(N_ext.real), "N_im": float(N_ext.imag)},
    "total_uhp_zeros_in_50": total_uhp_zeros,
    "poles_uhp": refined_poles,
}
with open("/working_dir/c_5b7e8861fa9eba4e/bd4_audit_results.json", "w") as f:
    json.dump(summary, f, indent=2)

# Save real-axis CSV
with open("/working_dir/c_5b7e8861fa9eba4e/bd4_real_axis.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["region", "z", "F4_re", "F4_im", "abs_F4"])
    w.writeheader()
    w.writerows(real_rows)

print("\nSaved bd4_audit_results.json and bd4_real_axis.csv")
