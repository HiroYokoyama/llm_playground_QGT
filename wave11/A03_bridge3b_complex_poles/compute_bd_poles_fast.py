import mpmath as mp
import time

t0 = time.time()
mp.mp.dps = 35

PI = mp.pi
PREFAC = mp.mpf(4) / mp.sqrt(6)
FOUR_PI = mp.mpf(4) * PI
TWO_PI = mp.mpf(2) * PI
PI_24 = PI / mp.mpf(24)
FOUR_THIRDS = mp.mpf(4) / mp.mpf(3)

def P_mp(u):
    return mp.mpf(1) - mp.mpf(9)*u + mp.mpf(8)*u**2 - FOUR_THIRDS*u**3

# Precompute Gauss-Legendre nodes/weights on [a, b] using mpmath once!
def gauss_legendre_panel(a, b, n):
    # Find roots of Legendre polynomial P_n on [-1, 1] using numpy as initial guess, refine with mpmath Newton
    import numpy as np
    xs_np, ws_np = np.polynomial.legendre.leggauss(n)
    half = (b - a) / 2
    mid = (a + b) / 2
    nodes = []
    weights = []
    for x0 in xs_np:
        x = mp.mpf(float(x0))
        # 4 Newton iterations give >50 digits for P_n(x) = 0
        for _ in range(5):
            # Recurrence for P_n(x) and P_n'(x)
            p0, p1 = mp.mpf(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2*k - 1)*x*p1 - (k - 1)*p0) / k
            dp = n * (x*p1 - p0) / (x*x - 1)
            x = x - p1 / dp
        # weight
        p0, p1 = mp.mpf(1), x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2*k - 1)*x*p1 - (k - 1)*p0) / k
        dp = n * (x*p1 - p0) / (x*x - 1)
        w = mp.mpf(2) / ((1 - x*x) * dp * dp)
        nodes.append(mid + half * x)
        weights.append(half * w)
    return nodes, weights

# Use 2 panels: [0, 2.0] and [2.0, 5.5] with 40 nodes each (note exp(-pi/24 * 5.5^4) ~ exp(-120) ~ 1e-52)
# Also create a higher-order rule for cross-checking!
def make_quad_rule(breaks, n_per_panel):
    all_t = []
    all_w = []
    for i in range(len(breaks) - 1):
        ns, ws = gauss_legendre_panel(mp.mpf(breaks[i]), mp.mpf(breaks[i+1]), n_per_panel)
        for t, w in zip(ns, ws):
            u = PI_24 * t**4
            fac = P_mp(u) * mp.exp(-u) * w
            all_t.append(t)
            all_w.append(fac)
    return all_t, all_w

# Note tau^2 * K_1(w*tau) -> tau/w as tau->0, which is smooth!
# tau^4 * K_2(w*tau) -> 2*tau^2/w^2 as tau->0, also smooth!
T_NODES, W_FAC = make_quad_rule([0.0, 1.5, 3.0, 5.5], 40)
print(f"Prepared 120 Gauss-Legendre nodes in {time.time()-t0:.2f}s", flush=True)

def g_mp(z, nodes=T_NODES, wfac=W_FAC):
    z = mp.mpc(z)
    w = mp.sqrt(z)
    s = mp.mpc(0)
    for t, wf in zip(nodes, wfac):
        s += wf * (t**2) * mp.besselk(1, w * t)
    return PREFAC * (mp.mpf(1) - (FOUR_PI / w) * s)

def gprime_mp(z, nodes=T_NODES, wfac=W_FAC):
    z = mp.mpc(z)
    w = mp.sqrt(z)
    s = mp.mpc(0)
    for t, wf in zip(nodes, wfac):
        s += wf * (t**4) * mp.besselk(2, w * t)
    return PREFAC * (TWO_PI / z) * s

# 1. Derivative sanity check
z0 = mp.mpc('-25.4', '3.7')
g0 = g_mp(z0)
gp0 = gprime_mp(z0)
eps = mp.mpf('1e-14')
gp_fd = (g_mp(z0 + eps) - g_mp(z0 - eps)) / (2 * eps)
print("=== Derivative sanity check ===", flush=True)
print(f"  g'(z0) analytic = {mp.nstr(gp0, 20)}")
print(f"  g'(z0) fin diff = {mp.nstr(gp_fd, 20)}")
print(f"  |diff|          = {mp.nstr(abs(gp0 - gp_fd), 6)}", flush=True)

# 2. Newton iteration with exact analytic derivative
print("\n=== Newton iteration for zeta_4 ===", flush=True)
z = mp.mpc('-25.3', '3.8')
for k in range(10):
    fv = g_mp(z)
    fpv = gprime_mp(z)
    step = fv / fpv
    print(f"  iter {k:2d}: z = ({mp.nstr(z.real, 16)}, {mp.nstr(z.imag, 16)}), |g(z)| = {mp.nstr(abs(fv), 6)}", flush=True)
    z = z - step
    if abs(step) < mp.mpf('1e-28'):
        break

zeta4 = z
print(f"\nConverged zeta_4 (120 GL nodes, tmax=5.5, dps=35):", flush=True)
print(f"  Re(zeta_4)  = {mp.nstr(zeta4.real, 26)}")
print(f"  Im(zeta_4)  = {mp.nstr(zeta4.imag, 26)}")
print(f"  |g(zeta_4)| = {mp.nstr(abs(g_mp(zeta4)), 8)}", flush=True)

# 3. Cross-check quadrature accuracy with higher-order rule (tmax=7.0, 56 nodes/panel)
T_NODES2, W_FAC2 = make_quad_rule([0.0, 1.5, 3.0, 5.0, 7.0], 45)
g_check = g_mp(zeta4, T_NODES2, W_FAC2)
print(f"\n=== Quadrature cross-check (180 GL nodes, tmax=7.0) ===")
print(f"  |g(zeta_4; tmax=7.0)| = {mp.nstr(abs(g_check), 8)}", flush=True)

# 4. Cross-check root with Muller's method (3 initial guesses)
def muller_step(f, z0, z1, z2):
    f0, f1, f2 = f(z0), f(z1), f(z2)
    h1, h2 = z1 - z0, z2 - z1
    d1, d2 = (f1 - f0) / h1, (f2 - f1) / h2
    a = (d2 - d1) / (h2 + h1)
    b = a * h2 + d2
    c = f2
    rad = mp.sqrt(b*b - 4*a*c)
    denom = b + rad if abs(b + rad) > abs(b - rad) else b - rad
    return z2 - 2*c / denom

zm0, zm1, zm2 = mp.mpc('-25.0','3.5'), mp.mpc('-25.5','3.9'), mp.mpc('-25.2','4.1')
for _ in range(12):
    zm3 = muller_step(g_mp, zm0, zm1, zm2)
    zm0, zm1, zm2 = zm1, zm2, zm3
    if abs(zm2 - zm1) < mp.mpf('1e-26'):
        break
print(f"\n=== Muller cross-check ===")
print(f"  |z_muller - zeta_4| = {mp.nstr(abs(zm2 - zeta4), 8)}", flush=True)

# 5. Exact derivative and residues
gp_zeta4 = gprime_mp(zeta4)
res_z = mp.mpf(1) / gp_zeta4
res_s = -res_z
print(f"\n=== Derivative and Residue ===")
print(f"  g'(zeta_4)          = {mp.nstr(gp_zeta4.real, 22)} + {mp.nstr(gp_zeta4.imag, 22)}j")
print(f"  |g'(zeta_4)|        = {mp.nstr(abs(gp_zeta4), 22)}")
print(f"  Res(1/g, zeta_4)    = {mp.nstr(res_z.real, 22)} + {mp.nstr(res_z.imag, 22)}j")
print(f"  |Res(1/g, zeta_4)|  = {mp.nstr(abs(res_z), 22)}")
print(f"  arg(Res(1/g,zeta4)) = {mp.nstr(mp.arg(res_z), 18)} rad = {mp.nstr(mp.degrees(mp.arg(res_z)), 18)} deg")
print(f"  Res(1/g(-s), s_4)   = {mp.nstr(res_s.real, 22)} + {mp.nstr(res_s.imag, 22)}j")
print(f"  arg(Res(1/g(-s),s4))= {mp.nstr(mp.arg(res_s), 18)} rad = {mp.nstr(mp.degrees(mp.arg(res_s)), 18)} deg", flush=True)

# 6. Argument-principle winding number on rectangle [-27, -23] x [2, 6]
# Compute exact change in unwrapped arg(g(z)) / (2*pi) around the contour + GL integral check
def winding_gl(xmin, xmax, ymin, ymax, n=20):
    def f(z):
        return gprime_mp(z) / g_mp(z)
    total = mp.mpc(0)
    # 4 edges with Gauss-Legendre
    edges = [
        (lambda u: mp.mpc(u, ymin), xmin, xmax, mp.mpf(1)),
        (lambda u: mp.mpc(xmax, u), ymin, ymax, mp.mpc(0, 1)),
        (lambda u: mp.mpc(u, ymax), xmax, xmin, mp.mpf(1)),
        (lambda u: mp.mpc(xmin, u), ymax, ymin, mp.mpc(0, 1)),
    ]
    for zfn, a, b, dzdu in edges:
        ns, ws = gauss_legendre_panel(mp.mpf(a), mp.mpf(b), n)
        for u, w in zip(ns, ws):
            total += w * dzdu * f(zfn(u))
    return total / (2j * PI)

W = winding_gl(-27, -23, 2, 6, n=20)
print(f"\n=== Argument-principle winding number ===")
print(f"  W([-27, -23] x [2, 6]) = {mp.nstr(W.real, 14)} + {mp.nstr(W.imag, 14)}j", flush=True)

# 7. Cauchy circle check for residue
N_c = 40
r = mp.mpf('0.4')
rc = mp.mpc(0)
for k in range(N_c):
    th = TWO_PI * k / N_c
    zc = zeta4 + r * mp.exp(1j * th)
    rc += (1 / g_mp(zc)) * r * mp.exp(1j * th)
rc /= N_c
print(f"  Res via Cauchy circle  = {mp.nstr(rc.real, 18)} + {mp.nstr(rc.imag, 18)}j")
print(f"  |Res_Cauchy - Res_1/g'|= {mp.nstr(abs(rc - res_z), 8)}", flush=True)

# 8. Pole geometry & effective mass/width ratio
mod_z = abs(zeta4)
arg_z = mp.arg(zeta4)
s4 = -zeta4
sqrt_s4 = mp.sqrt(s4)
M_eff = sqrt_s4.real
Gamma_eff = 2 * abs(sqrt_s4.imag)
gamma_over_M = Gamma_eff / M_eff

print(f"\n=== Pole Geometry & Effective Mass/Width ===")
print(f"  |zeta_4|            = {mp.nstr(mod_z, 22)}")
print(f"  sqrt(|zeta_4|)      = {mp.nstr(mp.sqrt(mod_z), 22)}  (k_LW * l_eps)")
print(f"  arg(zeta_4)         = {mp.nstr(arg_z, 20)} rad = {mp.nstr(mp.degrees(arg_z), 20)} deg")
print(f"  s_4*l_eps^2=-zeta_4 = {mp.nstr(s4.real, 22)} + {mp.nstr(s4.imag, 22)}j")
print(f"  arg(-zeta_4)        = {mp.nstr(mp.arg(s4), 20)} rad = {mp.nstr(mp.degrees(mp.arg(s4)), 20)} deg")
print(f"  sqrt(-zeta_4)       = {mp.nstr(sqrt_s4.real, 22)} + {mp.nstr(sqrt_s4.imag, 22)}j")
print(f"  M * l_eps           = {mp.nstr(M_eff, 22)}")
print(f"  Gamma * l_eps       = {mp.nstr(Gamma_eff, 22)}")
print(f"  Gamma / M           = {mp.nstr(gamma_over_M, 22)}", flush=True)

# 9. Check Form A n=2 Lee-Wick mapping: w^2 - alpha*w + 1 = 0
print(f"\n=== Mapping onto Form A n=2 Lee-Wick: w^2 - alpha*w + 1 = 0 ===")
w_minus = s4 / mod_z
w_plus = mp.conj(w_minus)
alpha_BD = 2 * w_plus.real
theta_LW = mp.arg(w_plus)
print(f"  Scale-invariant (|w|=1, k_LW*l_eps = sqrt(|zeta_4|) = {mp.nstr(mp.sqrt(mod_z), 12)}):")
print(f"    w_+      = {mp.nstr(w_plus.real, 22)} + {mp.nstr(w_plus.imag, 22)}j")
print(f"    w_-      = {mp.nstr(w_minus.real, 22)} + {mp.nstr(w_minus.imag, 22)}j")
print(f"    alpha_BD = 2*Re(w_+) = -2*cos(arg(zeta_4)) = {mp.nstr(alpha_BD, 22)}")
print(f"    2 - alpha_BD         = {mp.nstr(2 - alpha_BD, 16)}")
print(f"    sqrt(1 - alpha^2/4)  = {mp.nstr(mp.sqrt(1 - alpha_BD**2/4), 20)}")
print(f"    0 < alpha_BD < 2?    {bool(0 < alpha_BD < 2)}")
print(f"    theta_LW = arg(w_+)  = {mp.nstr(theta_LW, 18)} rad = {mp.nstr(mp.degrees(theta_LW), 18)} deg")

print(f"\n  Direct scaling w = -zeta_4 / (k_match*l_eps)^2 for k_match*l_eps in [1.286, 1.70]:")
for km in [mp.mpf('1.286'), mp.mpf('1.64'), mp.mpf('1.70')]:
    w_sc = s4 / (km**2)
    a_dir = w_sc + 1/w_sc
    print(f"    k_match*l_eps = {mp.nstr(km, 5)}: |w| = {mp.nstr(abs(w_sc), 8)}, k_LW/k_match = {mp.nstr(mp.sqrt(mod_z)/km, 8)}, w+1/w = {mp.nstr(a_dir.real, 8)} {mp.nstr(a_dir.imag, 8)}j")

# 10. Residue sign / phase comparison vs Form A n=2 Lee-Wick graviton propagator
res_LW_z = 1 / (w_minus * (w_minus - w_plus))
res_LW_s = -res_LW_z
# Also compare to pure LW pair 1/(w^2 - alpha*w + 1) (without massless 1/w graviton pole)
res_LW_pair_s = 1 / (w_minus - w_plus)
res_LW_pair_z = -res_LW_pair_s

print(f"\n=== Residue Sign / Phase Comparison ===")
print(f"  BD: Res(1/g_BD, zeta_4)      = {mp.nstr(res_z.real, 14)} {mp.nstr(res_z.imag, 14)}j (|R|={mp.nstr(abs(res_z),10)}, arg={mp.nstr(mp.degrees(mp.arg(res_z)),10)} deg)")
print(f"  LW (grav, 1/[z(1+a z+z^2)]): = {mp.nstr(res_LW_z.real, 14)} {mp.nstr(res_LW_z.imag, 14)}j (|R|={mp.nstr(abs(res_LW_z),10)}, arg={mp.nstr(mp.degrees(mp.arg(res_LW_z)),10)} deg)")
print(f"  Phase diff (BD - LW_grav)    = {mp.nstr(mp.degrees(mp.arg(res_z) - mp.arg(res_LW_z)), 10)} deg")
print(f"  Modulus ratio |R_BD|/|R_LW|  = {mp.nstr(abs(res_z)/abs(res_LW_z), 10)}")
print(f"  BD: Res(1/g_BD(-s), s_4)     = {mp.nstr(res_s.real, 14)} {mp.nstr(res_s.imag, 14)}j (arg={mp.nstr(mp.degrees(mp.arg(res_s)),10)} deg)")
print(f"  LW (grav, 1/[s(1-a s+s^2)]): = {mp.nstr(res_LW_s.real, 14)} {mp.nstr(res_LW_s.imag, 14)}j (arg={mp.nstr(mp.degrees(mp.arg(res_LW_s)),10)} deg)")
print(f"  LW (pair, 1/(1-a s+s^2)):    = {mp.nstr(res_LW_pair_s.real, 14)} {mp.nstr(res_LW_pair_s.imag, 14)}j (arg={mp.nstr(mp.degrees(mp.arg(res_LW_pair_s)),10)} deg)")
print(f"\nTotal runtime: {time.time()-t0:.2f}s", flush=True)
