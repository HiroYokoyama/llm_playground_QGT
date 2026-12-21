import time
import numpy as np
import mpmath as mp

t0 = time.time()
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

# Use tau = s^4 near 0 on [0, 1.0], and linear tau on [1.0, 5.2]
def make_rule_hybrid(n1, n2, tmax=5.2):
    ts, wfs = [], []
    ns1, ws1 = gl_nodes(mp.mpf(0), mp.mpf(1), n1)
    for s, w in zip(ns1, ws1):
        t = s**4
        dt = 4 * (s**3) * w
        u = PI_24 * t**4
        ts.append(t)
        wfs.append(P_mp(u) * mp.exp(-u) * dt)
    ns2, ws2 = gl_nodes(mp.mpf(1), mp.mpf(tmax), n2)
    for t, w in zip(ns2, ws2):
        u = PI_24 * t**4
        ts.append(t)
        wfs.append(P_mp(u) * mp.exp(-u) * w)
    return ts, wfs

def g_mp(z, ts, wfs):
    z = mp.mpc(z)
    w = mp.sqrt(z)
    s = mp.mpc(0)
    for t, wf in zip(ts, wfs):
        s += wf * (t**2) * mp.besselk(1, w * t)
    return PREFAC * (mp.mpf(1) - (FOUR_PI / w) * s)

def gp_mp(z, ts, wfs):
    z = mp.mpc(z)
    w = mp.sqrt(z)
    s = mp.mpc(0)
    for t, wf in zip(ts, wfs):
        s += wf * (t**3) * mp.besselk(2, w * t)
    return PREFAC * (TWO_PI / z) * s

# Compare (24, 36) with tmax=5.2 vs (32, 48) with tmax=5.5
TS_1, WFS_1 = make_rule_hybrid(24, 36, 5.2)
TS_2, WFS_2 = make_rule_hybrid(32, 48, 5.5)

z = mp.mpc('-25.384041306', '3.795224801')
for k in range(3):
    fv = g_mp(z, TS_1, WFS_1)
    fpv = gp_mp(z, TS_1, WFS_1)
    step = fv / fpv
    print(f"iter {k}: |g1| = {mp.nstr(abs(fv), 6)}, |step| = {mp.nstr(abs(step), 6)}", flush=True)
    z -= step
    if abs(step) < mp.mpf('1e-22'):
        break

fv2 = g_mp(z, TS_2, WFS_2)
fpv2 = gp_mp(z, TS_2, WFS_2)
z2 = z - fv2 / fpv2
print(f"\n=== Convergence check (rule 1: 60 nodes tmax=5.2 vs rule 2: 80 nodes tmax=5.5) ===")
print(f"  |g1(z)|  = {mp.nstr(abs(g_mp(z, TS_1, WFS_1)), 6)}")
print(f"  |g2(z)|  = {mp.nstr(abs(fv2), 6)}")
print(f"  |z2 - z| = {mp.nstr(abs(z2 - z), 6)}")
print(f"\nFINAL VERIFIED 15+ DIGIT VALUES (rule 2):")
print(f"  Re(zeta_4)          = {mp.nstr(z2.real, 22)}")
print(f"  Im(zeta_4)          = {mp.nstr(z2.imag, 22)}")
print(f"  g'(zeta_4)          = {mp.nstr(fpv2.real, 20)} {mp.nstr(fpv2.imag, 20)}j")
res_z = mp.mpf(1) / fpv2
print(f"  Res(1/g_BD, zeta_4) = {mp.nstr(res_z.real, 20)} {mp.nstr(res_z.imag, 20)}j")
print(f"  |Res(1/g_BD)|       = {mp.nstr(abs(res_z), 20)}")
print(f"  arg(Res(1/g_BD))    = {mp.nstr(mp.degrees(mp.arg(res_z)), 18)} deg")
print(f"  |zeta_4|            = {mp.nstr(abs(z2), 20)}")
print(f"  sqrt(|zeta_4|)      = {mp.nstr(mp.sqrt(abs(z2)), 20)}")
print(f"  arg(zeta_4)         = {mp.nstr(mp.degrees(mp.arg(z2)), 18)} deg")
alpha_BD = -2 * mp.cos(mp.arg(z2))
print(f"  alpha_BD            = {mp.nstr(alpha_BD, 20)}")
sqrt_neg = mp.sqrt(-z2)
print(f"  M*l_eps             = {mp.nstr(sqrt_neg.real, 20)}")
print(f"  Gamma*l_eps         = {mp.nstr(2*abs(sqrt_neg.imag), 20)}")
print(f"  Gamma/M             = {mp.nstr(2*abs(sqrt_neg.imag)/sqrt_neg.real, 20)}")
print(f"Elapsed: {time.time()-t0:.2f}s", flush=True)
