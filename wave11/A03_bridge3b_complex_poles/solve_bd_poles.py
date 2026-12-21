import time
import numpy as np
from scipy import integrate, special
import mpmath as mp

t0 = time.time()

# === PART 1: Fast scipy verification, winding number, and 14-digit root ===
def P_np(u):
    return 1.0 - 9.0*u + 8.0*u**2 - (4.0/3.0)*u**3

def g_np(z):
    w = np.sqrt(z)
    def integrand(tau):
        u = (np.pi/24.0) * tau**4
        return (tau**2) * special.kv(1, w*tau) * P_np(u) * np.exp(-u)
    re, _ = integrate.quad(lambda t: integrand(t).real, 0.0, 5.0, epsabs=1e-14, epsrel=1e-14, limit=200)
    im, _ = integrate.quad(lambda t: integrand(t).imag, 0.0, 5.0, epsabs=1e-14, epsrel=1e-14, limit=200)
    return (4.0/np.sqrt(6.0)) * (1.0 - (4.0*np.pi/w)*(re + 1j*im))

def gp_np(z):
    w = np.sqrt(z)
    def integrand(tau):
        u = (np.pi/24.0) * tau**4
        return (tau**3) * special.kv(2, w*tau) * P_np(u) * np.exp(-u)
    re, _ = integrate.quad(lambda t: integrand(t).real, 0.0, 5.0, epsabs=1e-14, epsrel=1e-14, limit=200)
    im, _ = integrate.quad(lambda t: integrand(t).imag, 0.0, 5.0, epsabs=1e-14, epsrel=1e-14, limit=200)
    return (4.0/np.sqrt(6.0)) * (2.0*np.pi/z)*(re + 1j*im)

# 1a. Argument-principle winding number on rectangle [-27, -23] x [2, 6]
# AND larger rectangle [-50, -0.5] x [0.2, 30] to verify uniqueness in UHP!
def winding_np(xmin, xmax, ymin, ymax, npts=40):
    def contour_pts():
        t1 = np.linspace(xmin, xmax, npts, endpoint=False) + 1j*ymin
        t2 = xmax + 1j*np.linspace(ymin, ymax, npts, endpoint=False)
        t3 = np.linspace(xmax, xmin, npts, endpoint=False) + 1j*ymax
        t4 = xmin + 1j*np.linspace(ymax, ymin, npts, endpoint=False)
        return np.concatenate([t1, t2, t3, t4])
    zs = contour_pts()
    gs = np.array([g_np(z) for z in zs])
    # Exact unwrapped phase winding number
    angles = np.angle(gs)
    dtheta = np.angle(gs[np.arange(1, len(gs)+1) % len(gs)] / gs)
    W_unwrap = np.sum(dtheta) / (2.0 * np.pi)
    # Also compute trapezoidal contour integral of g'/g dz / (2*pi*i)
    gps = np.array([gp_np(z) for z in zs])
    dz = np.roll(zs, -1) - zs
    # Use midpoint/trapezoidal
    fg = gps / gs
    fg_next = np.roll(fg, -1)
    W_int = np.sum(0.5 * (fg + fg_next) * dz) / (2j * np.pi)
    return W_unwrap, W_int

W1_u, W1_i = winding_np(-27, -23, 2, 6, npts=25)
print(f"=== Argument-Principle Winding Number (scipy) ===")
print(f"  Small rect [-27,-23]x[2,6]:   unwrapped = {W1_u:.12f}, integral = {W1_i.real:.8f}{W1_i.imag:+.8f}j")

# Larger rect avoiding branch point z=0 and negative real axis
W2_u, W2_i = winding_np(-60, 20, 0.3, 40, npts=40)
print(f"  Large rect [-60,20]x[0.3,40]: unwrapped = {W2_u:.12f}, integral = {W2_i.real:.6f}{W2_i.imag:+.6f}j")

# 1b. Muller + Newton in scipy to get 14 digits quickly
z = -25.3 + 3.8j
for k in range(8):
    fv = g_np(z)
    fpv = gp_np(z)
    z = z - fv / fpv
    if abs(fv) < 1e-14:
        break
z_scipy = z
print(f"\n=== Scipy Newton root ===")
print(f"  zeta_4 (scipy) = {z_scipy.real:.15f} + {z_scipy.imag:.15f}j, |g| = {abs(g_np(z_scipy)):.3e}")
print(f"  (Part 1 elapsed: {time.time()-t0:.2f}s)\n", flush=True)

# === PART 2: High-precision mpmath refinement (25 digits) ===
t1 = time.time()
mp.mp.dps = 30
PI = mp.pi
PREFAC = mp.mpf(4) / mp.sqrt(6)
FOUR_PI = mp.mpf(4) * PI
TWO_PI = mp.mpf(2) * PI
PI_24 = PI / mp.mpf(24)
FOUR_THIRDS = mp.mpf(4) / mp.mpf(3)

def P_mp(u):
    return mp.mpf(1) - mp.mpf(9)*u + mp.mpf(8)*u**2 - FOUR_THIRDS*u**3

def gl_nodes(a, b, n):
    xs_np, _ = np.polynomial.legendre.leggauss(n)
    half = (b - a) / 2
    mid = (a + b) / 2
    nodes, weights = [], []
    for x0 in xs_np:
        x = mp.mpf(float(x0))
        for _ in range(4):
            p0, p1 = mp.mpf(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2*k - 1)*x*p1 - (k - 1)*p0) / k
            dp = n * (x*p1 - p0) / (x*x - 1)
            x -= p1 / dp
        p0, p1 = mp.mpf(1), x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2*k - 1)*x*p1 - (k - 1)*p0) / k
        dp = n * (x*p1 - p0) / (x*x - 1)
        w = mp.mpf(2) / ((1 - x*x) * dp * dp)
        nodes.append(mid + half * x)
        weights.append(half * w)
    return nodes, weights

def make_rule(breaks, n_per):
    ts, wfs = [], []
    for i in range(len(breaks)-1):
        ns, ws = gl_nodes(mp.mpf(breaks[i]), mp.mpf(breaks[i+1]), n_per)
        for t, w in zip(ns, ws):
            u = PI_24 * t**4
            ts.append(t)
            wfs.append(P_mp(u) * mp.exp(-u) * w)
    return ts, wfs

# Note: exp(-pi/24 * 4.7^4) ~ exp(-63.9) ~ 1.8e-28
# Use 24+24 = 48 nodes total => ~4s per g(z) call!
TS, WFS = make_rule([0.0, 2.0, 4.7], 24)

def g_mp(z, ts=TS, wfs=WFS):
    z = mp.mpc(z)
    w = mp.sqrt(z)
    s = mp.mpc(0)
    for t, wf in zip(ts, wfs):
        s += wf * (t**2) * mp.besselk(1, w * t)
    return PREFAC * (mp.mpf(1) - (FOUR_PI / w) * s)

def gp_mp(z, ts=TS, wfs=WFS):
    z = mp.mpc(z)
    w = mp.sqrt(z)
    s = mp.mpc(0)
    for t, wf in zip(ts, wfs):
        s += wf * (t**3) * mp.besselk(2, w * t)
    return PREFAC * (TWO_PI / z) * s

# Start from scipy's root -> up to 4 Newton steps give ~25+ digits!
zm = mp.mpc(float(z_scipy.real), float(z_scipy.imag))
print("=== mpmath Newton refinement (from scipy seed) ===", flush=True)
for k in range(4):
    fv = g_mp(zm)
    fpv = gp_mp(zm)
    step = fv / fpv
    print(f"  iter {k}: z = ({mp.nstr(zm.real, 18)}, {mp.nstr(zm.imag, 18)}), |g(z)| = {mp.nstr(abs(fv), 6)}, |step| = {mp.nstr(abs(step), 6)}", flush=True)
    zm = zm - step
    if abs(step) < mp.mpf('1e-22'):
        break

zeta4 = zm
gp_zeta4 = gp_mp(zeta4)
fv_final = g_mp(zeta4)
print(f"\nConverged zeta_4 (mpmath, dps=30, 48 GL nodes, tmax=4.7):")
print(f"  Re(zeta_4)  = {mp.nstr(zeta4.real, 24)}")
print(f"  Im(zeta_4)  = {mp.nstr(zeta4.imag, 24)}")
print(f"  |g(zeta_4)| = {mp.nstr(abs(fv_final), 6)}", flush=True)

# Cross-check convergence with finer GL rule (64 nodes, tmax=5.2)
TS2, WFS2 = make_rule([0.0, 2.0, 5.2], 32)
fv_check = g_mp(zeta4, TS2, WFS2)
print(f"  Cross-check (64 GL nodes, tmax=5.2): |g(zeta_4)| = {mp.nstr(abs(fv_check), 6)}", flush=True)

# Exact residue and derived quantities
res_z = mp.mpf(1) / gp_zeta4
res_s = -res_z
mod_z = abs(zeta4)
arg_z = mp.arg(zeta4)
s4 = -zeta4
sqrt_s4 = mp.sqrt(s4)
M_eff = sqrt_s4.real
Gamma_eff = 2 * abs(sqrt_s4.imag)
gamma_over_M = Gamma_eff / M_eff

# Verify residue via scipy Cauchy circle integral around zeta_4
r_c = 0.4
th_c = np.linspace(0, 2*np.pi, 64, endpoint=False)
zc = (float(zeta4.real) + 1j*float(zeta4.imag)) + r_c * np.exp(1j*th_c)
res_cauchy = np.mean([ (1.0/g_np(z_pt)) * r_c * np.exp(1j*th) for z_pt, th in zip(zc, th_c) ])

print(f"\n=== Exact Derivative & Residue ===")
print(f"  g'(zeta_4)           = {mp.nstr(gp_zeta4.real, 20)} {mp.nstr(gp_zeta4.imag, 20)}j")
print(f"  |g'(zeta_4)|         = {mp.nstr(abs(gp_zeta4), 20)}")
print(f"  Res(1/g_BD, zeta_4)  = {mp.nstr(res_z.real, 20)} {mp.nstr(res_z.imag, 20)}j")
print(f"  |Res(1/g_BD,zeta_4)| = {mp.nstr(abs(res_z), 20)}")
print(f"  arg(Res(1/g,zeta4))  = {mp.nstr(mp.arg(res_z), 18)} rad = {mp.nstr(mp.degrees(mp.arg(res_z)), 18)} deg")
print(f"  Res(1/g(-s), s_4)    = {mp.nstr(res_s.real, 20)} {mp.nstr(res_s.imag, 20)}j")
print(f"  arg(Res(1/g(-s),s4)) = {mp.nstr(mp.arg(res_s), 18)} rad = {mp.nstr(mp.degrees(mp.arg(res_s)), 18)} deg")
print(f"  Cauchy circle check  = {res_cauchy.real:.14f} {res_cauchy.imag:+.14f}j (|diff|={abs(res_cauchy - complex(res_z)):.3e})")

print(f"\n=== Pole Geometry & Effective Mass/Width ===")
print(f"  |zeta_4|             = {mp.nstr(mod_z, 22)}")
print(f"  sqrt(|zeta_4|)       = {mp.nstr(mp.sqrt(mod_z), 22)}  (= k_LW * l_eps)")
print(f"  arg(zeta_4)          = {mp.nstr(arg_z, 20)} rad = {mp.nstr(mp.degrees(arg_z), 20)} deg")
print(f"  s_4*l_eps^2=-zeta_4  = {mp.nstr(s4.real, 22)} {mp.nstr(s4.imag, 22)}j")
print(f"  arg(-zeta_4)         = {mp.nstr(mp.arg(s4), 20)} rad = {mp.nstr(mp.degrees(mp.arg(s4)), 20)} deg")
print(f"  sqrt(-zeta_4)        = {mp.nstr(sqrt_s4.real, 22)} {mp.nstr(sqrt_s4.imag, 22)}j")
print(f"  M * l_eps            = {mp.nstr(M_eff, 22)}")
print(f"  Gamma * l_eps        = {mp.nstr(Gamma_eff, 22)}")
print(f"  Gamma / M            = {mp.nstr(gamma_over_M, 22)}")

# === PART 3: Map onto Form A n=2 Lee-Wick pole equation w^2 - alpha*w + 1 = 0 ===
print(f"\n=== Mapping onto Form A n=2 Lee-Wick: w^2 - alpha*w + 1 = 0 ===")
w_minus = s4 / mod_z
w_plus = mp.conj(w_minus)
alpha_BD = 2 * w_plus.real
theta_LW = mp.arg(w_plus)
print(f"  1) Scale-invariant unit-modulus mapping w = -z / |zeta_4| (k_LW*l_eps = {mp.nstr(mp.sqrt(mod_z), 12)}):")
print(f"     w_+      = {mp.nstr(w_plus.real, 20)} + {mp.nstr(w_plus.imag, 20)}j")
print(f"     w_-      = {mp.nstr(w_minus.real, 20)} {mp.nstr(w_minus.imag, 20)}j")
print(f"     alpha_BD = 2*Re(w_+) = -2*cos(arg(zeta_4)) = {mp.nstr(alpha_BD, 22)}")
print(f"     2 - alpha_BD         = {mp.nstr(2 - alpha_BD, 16)}")
print(f"     sqrt(1 - alpha^2/4)  = {mp.nstr(mp.sqrt(1 - alpha_BD**2/4), 20)}")
print(f"     0 < alpha_BD < 2?    {bool(0 < alpha_BD < 2)}")
print(f"     theta_LW = arg(w_+)  = {mp.nstr(theta_LW, 18)} rad = {mp.nstr(mp.degrees(theta_LW), 18)} deg")

print(f"\n  2) Direct scaling w = -z / (k_match*l_eps)^2 for k_match*l_eps in [1.286, 1.70]:")
for km in [mp.mpf('1.286'), mp.mpf('1.64'), mp.mpf('1.70')]:
    w_sc = s4 / (km**2)
    a_dir = w_sc + 1/w_sc
    print(f"     k_match*l_eps = {mp.nstr(km, 5)}: |w| = {mp.nstr(abs(w_sc), 10)}, k_LW/k_match = {mp.nstr(mp.sqrt(mod_z)/km, 10)}, |zeta_4|/k_match^2 = {mp.nstr(mod_z/km**2, 10)}")
    print(f"       Re(w + 1/w) = {mp.nstr(a_dir.real, 10)}, Im(w + 1/w) = {mp.nstr(a_dir.imag, 10)}")

# === PART 4: Residue Sign / Phase Comparison with Form A n=2 LW graviton pair ===
# g_LW(z) = z * (1 + alpha*(z/M^2) + (z/M^2)^2)  [matches g_BD(z) ~ +z as z->0]
# Its poles in z are at z_pm = -M^2 w_mp; at z_4 = -M^2 w_minus:
# g_LW'(z_4) = w_minus * (w_minus - w_plus)
res_LW_z = 1 / (w_minus * (w_minus - w_plus))
res_LW_s = -res_LW_z
# Also check pure quadratic 1/(w^2 - alpha*w + 1) at w_minus:
res_LW_quad_s = 1 / (w_minus - w_plus)
res_LW_quad_z = -res_LW_quad_s

print(f"\n=== Residue Sign / Phase Comparison (BD vs Form A n=2 LW) ===")
print(f"  BD:      Res(1/g_BD, zeta_4)     = {mp.nstr(res_z.real, 14)} {mp.nstr(res_z.imag, 14)}j  |R|={mp.nstr(abs(res_z),10)}  arg={mp.nstr(mp.degrees(mp.arg(res_z)),10)} deg")
print(f"  LW_grav: Res(1/g_LW, z_4)        = {mp.nstr(res_LW_z.real, 14)} {mp.nstr(res_LW_z.imag, 14)}j  |R|={mp.nstr(abs(res_LW_z),10)}  arg={mp.nstr(mp.degrees(mp.arg(res_LW_z)),10)} deg")
print(f"  Phase diff (BD - LW_grav) in z   = {mp.nstr(mp.degrees(mp.arg(res_z) - mp.arg(res_LW_z)), 10)} deg")
print(f"  Modulus ratio |R_BD|/|R_LW_grav| = {mp.nstr(abs(res_z)/abs(res_LW_z), 10)}")
print(f"  BD:      Res(1/g_BD(-s), s_4)    = {mp.nstr(res_s.real, 14)} {mp.nstr(res_s.imag, 14)}j  arg={mp.nstr(mp.degrees(mp.arg(res_s)),10)} deg")
print(f"  LW_grav: Res(1/[s(1-as+s^2)],s4) = {mp.nstr(res_LW_s.real, 14)} {mp.nstr(res_LW_s.imag, 14)}j  arg={mp.nstr(mp.degrees(mp.arg(res_LW_s)),10)} deg")
print(f"  LW_quad: Res(1/(1-as+s^2), s_4)  = {mp.nstr(res_LW_quad_s.real, 14)} {mp.nstr(res_LW_quad_s.imag, 14)}j  arg={mp.nstr(mp.degrees(mp.arg(res_LW_quad_s)),10)} deg")
print(f"\n  Also check conjugated pole zeta_4^* (Re < 0, Im < 0):")
print(f"    Res(1/g_BD, zeta_4^*) = {mp.nstr(mp.conj(res_z).real, 14)} {mp.nstr(mp.conj(res_z).imag, 14)}j  arg={mp.nstr(mp.degrees(mp.arg(mp.conj(res_z))), 10)} deg")
print(f"\n  Check real-part sum of residues (BD vs LW):")
print(f"    2*Re(Res_BD(1/g, zeta_4))      = {mp.nstr(2*res_z.real, 12)}")
print(f"    2*Re(Res_LW_grav(1/g_LW, z_4)) = {mp.nstr(2*res_LW_z.real, 12)} (note: = -1 EXACTLY, cancels massless +1 graviton pole!)")
print(f"    Massless IR residue (z=0): +1.0")
print(f"    Sum 1 + 2*Re(Res_BD)           = {mp.nstr(1 + 2*res_z.real, 12)}")
print(f"\nTotal Part 2 elapsed: {time.time()-t1:.2f}s", flush=True)
