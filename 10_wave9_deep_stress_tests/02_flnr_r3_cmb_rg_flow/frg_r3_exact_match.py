import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp

# Exact FLNR (2014/2016) arXiv:1410.4815v2 Appendix A equations (96)-(114)
c = 1.0 / (24.0 * np.pi)

PcV   = np.array([-144.0, -24.0, 607.0/15.0, 0.0])
PcS   = np.array([-36.0,  -12.0, 511.0/30.0, 0.0])
P0T1  = np.array([240.0,  -90.0, -1.0/3.0,   311.0/756.0])
P0T2  = np.array([-60.0,   30.0,  1.0/6.0,  -311.0/756.0])
P0S1  = np.array([48.0,    18.0,  29.0/15.0, 37.0/756.0])
P0S2  = np.array([216.0,  -12.0, -121.0/5.0, -29.0/10.0])
P0S3  = np.array([-54.0,   0.0,   91.0/10.0, 29.0/15.0])
P1T   = np.array([30.0,   -15.0, -1.0/12.0,  311.0/1512.0])
P1S   = np.array([6.0,     3.0,   29.0/60.0, 37.0/1512.0])
P2S   = np.array([27.0,    0.0,  -91.0/20.0, -29.0/30.0])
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
    DS = np.zeros(4)
    for i in range(4):
        DS[i] = (2*lam[i]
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
    U, V, dT, dS = UV(y)
    return np.linalg.solve(np.eye(4) - V, U)

# Exact NGFP
x0 = np.array([2*0.13227/1.0152, -1/1.0152, 0.03528, -0.4867])
fp = root(lambda x: UV(x)[0], x0, tol=1e-14).x
_, V0, _, _ = UV(fp)
eps = 1e-8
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

# =========================================================================
# PART 1: Integrate UPWARD (IR -> UV) from the Starobinsky inflation scale!
# In the IR at k_inf = alpha * H_inf (with H_inf = 6.1e-6 M_Pl, M_St = 1.24e-5 M_Pl):
#   Unreduced convention: G = M_Pl^-2
#     lambda_1(k_inf) = -1 / (k_inf / M_Pl)^2
#     lambda_0(k_inf) = 0  (Lambda_IR ~ 0)
#     lambda_2(k_inf) = -u2_bar * M_Pl^2 = -1/(6*(M_St/M_Pl)^2) = -1.084e9
#   Test the EXACT quantum running upward to k = M_Pl (where g ~ 1)!
# =========================================================================
H_inf = 6.1e-6 # in M_Pl units
M_St = 1.24e-5 # in M_Pl units
u2_bar = 1.0 / (6.0 * M_St**2) # 1.0839e9 M_Pl^-2

print("=== PART 1: UPWARD RG Flow (IR k_inf -> UV Planck scale) ===")
print(f"Target: M_St = {M_St:.3e} M_Pl, H_inf = {H_inf:.3e} M_Pl, u2_bar = {u2_bar:.4e} M_Pl^-2")

# Because g_k = (k/M_Pl)^2, k_inf -> M_Pl means dt = ln(M_Pl/k_inf) ~ 12.0
t_span_up = (0.0, np.log(1.0 / H_inf))
l1_inf = -1.0 / H_inf**2
l2_inf = -u2_bar # ~ -1.084e9
l0_inf = 0.0

for l3_test in [-1e10, -1e6, -1e3, -10.0, -1.0, -0.5, 0.0, 0.233, 0.5, 1.0, 10.0, 1e6]:
    y_inf = np.array([l0_inf, l1_inf, l2_inf, l3_test])
    def ev_uv(t, y):
        return y[1] + 1.0  # stop when g = 1 (lambda_1 = -1)
    ev_uv.terminal = True
    def ev_pole(t, y):
        _, V, dT, dS = UV(y)
        return min(abs(dT), abs(dS)) - 1e-4
    ev_pole.terminal = True

    sol = solve_ivp(beta, (0.0, 15.0), y_inf, method='Radau', rtol=1e-9, atol=1e-11, events=[ev_uv, ev_pole])
    t_f = sol.t[-1]
    yf = sol.y[:, -1]
    gam3_inf = l1_inf * l3_test / (36.0 * l2_inf**2)
    print(f"  l3(k_inf)={l3_test:+.3e} | gam3(k_inf)={gam3_inf:+.3e} | "
          f"t_stop={t_f:.2f} | y(stop)=[{yf[0]:+.2e}, {yf[1]:+.2e}, {yf[2]:+.2e}, {yf[3]:+.2e}]", flush=True)

# =========================================================================
# PART 2: Integrate DOWNWARD (UV -> IR) with exact scaling in the Starobinsky regime
# Check the EXACT beta_2 and beta_3 trajectory when g flows from g_*=1.015 to g(k_inf)
# =========================================================================
print("\n=== PART 2: Scanning the UV-critical surface (c1, c2, c3) for Lambda_IR ~ 0 ===")
# Notice we can find trajectories that reach |lambda_1| = 10^10 by starting closer to the NGFP
# Actually, let's check a single trajectory from the NGFP along c1=1, c2=0, c3=c3_val
# and print where it stops!
for c3 in [-0.9, -0.5, -0.2, 0.0, 0.2, 0.5, 0.9]:
    vec = v1 + c3 * v3
    vec /= np.linalg.norm(vec)
    y0 = fp + 1e-3 * vec
    def ev_pole(t, y):
        _, V, dT, dS = UV(y)
        if np.max(np.abs(y)) > 1e14:
            return -1.0
        return min(abs(dT), abs(dS)) - 1e-3
    ev_pole.terminal = True
    sol = solve_ivp(beta, (0.0, -5.0), y0, method='RK23', rtol=1e-5, atol=1e-7, events=[ev_pole])
    yf = sol.y[:, -1]
    _, _, dT, dS = UV(yf)
    print(f"  c3={c3:+.2f}: t_end={sol.t[-1]:.3f}, status={sol.status}, "
          f"y=[{yf[0]:+.2e}, {yf[1]:+.2e}, {yf[2]:+.2e}, {yf[3]:+.2e}], dT={dT:+.2e}, dS={dS:+.2e}", flush=True)
