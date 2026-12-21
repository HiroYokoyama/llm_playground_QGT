import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp

# Exact FLNR (2014/2016) arXiv:1410.4815v2 Appendix A equations (96)-(114)
c = 1.0 / (24.0 * np.pi)

PcV   = np.array([-144.0, -24.0, 607.0/15.0, 0.0, 0.0])
PcS   = np.array([-36.0,  -12.0, 511.0/30.0, 0.0, 0.0])
P0T1  = np.array([240.0,  -90.0, -1.0/3.0,   311.0/756.0, 0.0])
P0T2  = np.array([-60.0,   30.0,  1.0/6.0,  -311.0/756.0, 0.0])
P0S1  = np.array([48.0,    18.0,  29.0/15.0, 37.0/756.0,  0.0])
P0S2  = np.array([216.0,  -12.0, -121.0/5.0, -29.0/10.0, -37.0/756.0])
P0S3  = np.array([-54.0,   0.0,   91.0/10.0, 29.0/15.0,  181.0/1680.0])
P1T   = np.array([30.0,   -15.0, -1.0/12.0,  311.0/1512.0, 0.0])
P1S   = np.array([6.0,     3.0,   29.0/60.0, 37.0/1512.0,  0.0])
P2S   = np.array([27.0,    0.0,  -91.0/20.0, -29.0/30.0, -181.0/3360.0])
DcV   = np.array([4.0, -1.0, 0.0, 0.0])
DcS   = np.array([3.0, -1.0, 0.0, 0.0])

def pmul(a, b):
    o = np.zeros(4)
    for i in range(4):
        for j in range(4 - i):
            o[i + j] += a[i] * b[j]
    return o

def pdiv(num, den):
    o = np.zeros(4)
    d0 = den[0]
    for n in range(4):
        s = num[n]
        for k in range(1, n + 1):
            s -= den[k] * o[n - k]
        o[n] = s / d0
    return o

# Precompute ghost/Jacobian contributions (independent of f)
I0_ghost = c * (pdiv(PcV, DcV) + pdiv(PcS, DcS))

def UV(lam):
    l0, l1, l2, l3 = lam
    fp = np.array([l1, 2*l2, 3*l3, 0.0])
    fpp = np.array([2*l2, 6*l3, 0.0, 0.0])
    fppp = np.array([6*l3, 0.0, 0.0, 0.0])
    Rfpp = np.array([0.0, 2*l2, 6*l3, 0.0])
    Rfppp = np.array([0.0, 6*l3, 0.0, 0.0])

    DT = np.array([
        3*l0 + 3*l1,
        2*l1 + 6*l2,
        1*l2 + 9*l3,
        0.0
    ])
    DS = np.array([
        2*l0 + 3*l1 + 18*l2,
        0.0*l1 + 54*l3 - 6*l2,   # wait: double check!
        0.0, 0.0
    ])
    # Exact DS:
    f = lam
    for i in range(4):
        DS[i] = (2*f[i]
                 + 3*fp[i] - 2*(fp[i-1] if i > 0 else 0.0)
                 + 9*fpp[i] - 6*(fpp[i-1] if i > 0 else 0.0) + (fpp[i-2] if i > 1 else 0.0))

    N0T = pmul(P0T1, fp) + pmul(P0T2, Rfpp)
    N0S = pmul(P0S1, fp) + pmul(P0S2, fpp) + pmul(P0S3, Rfppp)

    I0 = I0_ghost + c * (pdiv(N0T, DT) + pdiv(N0S, DS))
    I1 = c * (pdiv(P1T, DT) + pdiv(P1S, DS))
    I2 = c * pdiv(P2S, DS)

    U = np.array([-4*l0 + I0[0], -2*l1 + I0[1], I0[2], 2*l3 + I0[3]])
    V = np.zeros((4, 4))
    for n in range(4):
        for j in range(1, 4):
            i1 = n - (j - 1)
            if 0 <= i1 < 4:
                V[n, j] += j * I1[i1]
            if j >= 2:
                i2 = n - (j - 2)
                if 0 <= i2 < 4:
                    V[n, j] += j * (j - 1) * I2[i2]
    return U, V, DT[0], DS[0]

def beta(t, y):
    U, V, _, _ = UV(y)
    return np.linalg.solve(np.eye(4) - V, U)

x0 = np.array([2*0.13227/1.0152, -1/1.0152, 0.03528, -0.4867])
fp = root(lambda x: UV(x)[0], x0, tol=1e-14).x

eps = 1e-8
_, V0, DT0_fp, DS0_fp = UV(fp)
dU = np.zeros((4, 4))
for j in range(4):
    e = np.zeros(4); e[j] = eps
    dU[:, j] = (UV(fp + e)[0] - UV(fp - e)[0]) / (2*eps)
M = np.linalg.solve(np.eye(4) - V0, dU)
evals, evecs = np.linalg.eig(M)
idx = np.argsort(np.real(evals))
evals, evecs = evals[idx], evecs[:, idx]
v1 = np.real(evecs[:, 0]); v1 /= np.linalg.norm(v1)
v2 = np.imag(evecs[:, 0]); v2 /= np.linalg.norm(v2)
v3 = np.real(evecs[:, 2]); v3 /= np.linalg.norm(v3)

print(f"At NGFP: DT0 = {DT0_fp:.6f}, DS0 = {DS0_fp:.6f}, det(I-V) = {np.linalg.det(np.eye(4)-V0):.4f}", flush=True)

print("\n=== Classical / Large-f Asymptotic Behavior ===", flush=True)
for l2_test in [-1e9, -1e6, -1e3, -10.0, 10.0, 1e3, 1e6, 1e9]:
    l1_test = -1e10
    l0_test = 0.0
    l3_test = -1e-2
    y_test = np.array([l0_test, l1_test, l2_test, l3_test])
    b = beta(0.0, y_test)
    U, V, DT0, DS0 = UV(y_test)
    print(f"lam2={l2_test:+.1e} | beta-canon = [{b[0]+4*l0_test:+.3e}, {b[1]+2*l1_test:+.3e}, {b[2]:+.3e}, {b[3]-2*l3_test:+.3e}] | DS0={DS0:+.2e}", flush=True)

print("\n=== Scanning (c2, c3) with c1=+1 (decreasing g) to find smooth GR trajectories ===", flush=True)
found = []
for c3 in np.linspace(-0.8, 0.8, 9):
    for c2 in np.linspace(-0.8, 0.8, 9):
        vec = 1.0 * v1 + c2 * v2 + c3 * v3
        vec /= np.linalg.norm(vec)
        y0 = fp + 1e-2 * vec
        count = [0]
        def beta_fast(t, y):
            count[0] += 1
            if count[0] > 4000:
                raise RuntimeError("step limit")
            U, V, dT, dS = UV(y)
            if abs(dT) < 1e-3 or abs(dS) < 1e-3 or np.max(np.abs(y)) > 1e14:
                raise RuntimeError("pole")
            M_iv = np.eye(4) - V
            if abs(np.linalg.det(M_iv)) < 1e-3:
                raise RuntimeError("det pole")
            return np.linalg.solve(M_iv, U)
        try:
            sol = solve_ivp(beta_fast, (0.0, -6.0), y0, method='Radau', rtol=1e-6, atol=1e-8)
        except Exception:
            continue
        if sol.success and sol.t[-1] <= -5.9:
            yf = sol.y[:, -1]
            g_f = -1.0/yf[1] if yf[1] < 0 else np.nan
            l_f = -yf[0]/(2*yf[1]) if yf[1] < 0 else np.nan
            if yf[1] < -2.0:
                found.append((c2, c3, yf, g_f, l_f))
                print(f"  SMOOTH: c2={c2:+.2f}, c3={c3:+.2f} | y(-6)=[{yf[0]:+.2e}, {yf[1]:+.2e}, {yf[2]:+.2e}, {yf[3]:+.2e}] | g={g_f:.3e}, lam={l_f:+.3e}", flush=True)
print(f"Total smooth trajectories reaching lambda_1 < -2 at t=-6: {len(found)} / 81", flush=True)
