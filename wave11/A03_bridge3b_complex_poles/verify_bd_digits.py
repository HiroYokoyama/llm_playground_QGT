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

def make_rule(breaks, n_per):
    ts, wfs = [], []
    for i in range(len(breaks)-1):
        ns, ws = gl_nodes(mp.mpf(breaks[i]), mp.mpf(breaks[i+1]), n_per)
        for t, w in zip(ns, ws):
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

# Use 3 panels [0, 0.5, 2.5, 5.2] with 32 nodes on [0,0.5]? Better: log/sqrt mapping near 0!
# Near tau=0, tau^2 K_1(w*tau) = tau/w + (w/2)*tau^3*ln(tau) + ...
# The tau^3 ln(tau) singularity limits GL accuracy near 0 to ~1e-9 unless we substitute tau = s^2!
# With tau = s^2 (d tau = 2 s ds), tau^3 ln(tau) d tau = 4 s^7 ln(s) ds -> MUCH smoother!
# Better yet, put a panel break at 0.2 or use s^2 substitution!
def make_rule_s2(s_breaks, n_per):
    ts, wfs = [], []
    for i in range(len(s_breaks)-1):
        ns, ws = gl_nodes(mp.mpf(s_breaks[i]), mp.mpf(s_breaks[i+1]), n_per)
        for s, w in zip(ns, ws):
            t = s * s
            dt = 2 * s * w
            u = PI_24 * t**4
            ts.append(t)
            wfs.append(P_mp(u) * mp.exp(-u) * dt)
    return ts, wfs

# With s = sqrt(tau), s_max = sqrt(5.2) ~ 2.28
TS_A, WFS_A = make_rule_s2([0.0, 1.0, 2.28], 32)   # 64 nodes
TS_B, WFS_B = make_rule_s2([0.0, 1.0, 2.40], 40)   # 80 nodes

zm = mp.mpc('-25.384041309108713', '3.795224813182118')
for k in range(3):
    fv = g_mp(zm, TS_A, WFS_A)
    fpv = gp_mp(zm, TS_A, WFS_A)
    step = fv / fpv
    print(f"iter {k}: |g| = {mp.nstr(abs(fv), 6)}, |step| = {mp.nstr(abs(step), 6)}", flush=True)
    zm -= step
    if abs(step) < mp.mpf('1e-22'):
        break

fv_B = g_mp(zm, TS_B, WFS_B)
fpv_B = gp_mp(zm, TS_B, WFS_B)
print(f"\nVerified zeta_4 (s=sqrt(tau), 64 nodes vs 80 nodes):")
print(f"  Re(zeta_4) = {mp.nstr(zm.real, 22)}")
print(f"  Im(zeta_4) = {mp.nstr(zm.imag, 22)}")
print(f"  |g_A(zeta_4)| = {mp.nstr(abs(g_mp(zm, TS_A, WFS_A)), 6)}")
print(f"  |g_B(zeta_4)| = {mp.nstr(abs(fv_B), 6)}")

# One more step with B to verify exact delta
zm_B = zm - fv_B / fpv_B
print(f"  |zeta_4(B) - zeta_4(A)| = {mp.nstr(abs(zm_B - zm), 6)}")
res_z = mp.mpf(1) / fpv_B
print(f"  g'(zeta_4)          = {mp.nstr(fpv_B.real, 18)} {mp.nstr(fpv_B.imag, 18)}j")
print(f"  Res(1/g_BD, zeta_4) = {mp.nstr(res_z.real, 18)} {mp.nstr(res_z.imag, 18)}j")
print(f"  |Res(1/g_BD)|       = {mp.nstr(abs(res_z), 18)}")
print(f"  arg(Res(1/g_BD))    = {mp.nstr(mp.degrees(mp.arg(res_z)), 16)} deg")
print(f"  |zeta_4|            = {mp.nstr(abs(zm_B), 18)}")
print(f"  sqrt(|zeta_4|)      = {mp.nstr(mp.sqrt(abs(zm_B)), 18)}")
print(f"  arg(zeta_4)         = {mp.nstr(mp.degrees(mp.arg(zm_B)), 16)} deg")
alpha_BD = -2 * mp.cos(mp.arg(zm_B))
print(f"  alpha_BD            = {mp.nstr(alpha_BD, 18)}")
sqrt_neg = mp.sqrt(-zm_B)
print(f"  Gamma/M             = {mp.nstr(2*abs(sqrt_neg.imag)/sqrt_neg.real, 18)}")
print(f"Elapsed: {time.time()-t0:.2f}s", flush=True)
