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

DcV = np.array([4.0, -1.0, 0.0, 0.0])
DcS = np.array([3.0, -1.0, 0.0, 0.0])

def poly_mul_trunc(a, b, order):
    out = np.zeros(order + 1, dtype=float)
    na = min(len(a), order + 1)
    nb = min(len(b), order + 1)
    for i in range(na):
        ai = a[i]
        if ai == 0.0:
            continue
        for j in range(min(nb, order + 1 - i)):
            out[i + j] += ai * b[j]
    return out

def poly_div_trunc(num, den, order):
    out = np.zeros(order + 1, dtype=float)
    d0 = den[0]
    for n in range(order + 1):
        s = num[n] if n < len(num) else 0.0
        for k in range(1, min(n + 1, len(den))):
            s -= den[k] * out[n - k]
        out[n] = s / d0
    return out

def poly_deriv(p, order):
    out = np.zeros(order + 1, dtype=float)
    for n in range(min(len(p) - 1, order + 1)):
        out[n] = (n + 1) * p[n + 1]
    return out

def compute_U_and_V(lam):
    N = 4
    order = 3
    f = np.zeros(7, dtype=float)
    f[:4] = lam
    fp = poly_deriv(f, 5)
    fpp = poly_deriv(fp, 4)
    fppp = poly_deriv(fpp, 3)

    DT = np.zeros(4, dtype=float)
    DS = np.zeros(4, dtype=float)
    for i in range(4):
        DT[i] = 3.0 * f[i] + 3.0 * fp[i] - (fp[i - 1] if i > 0 else 0.0)
        DS[i] = (2.0 * f[i]
                 + 3.0 * fp[i] - 2.0 * (fp[i - 1] if i > 0 else 0.0)
                 + 9.0 * fpp[i] - 6.0 * (fpp[i - 1] if i > 0 else 0.0) + (fpp[i - 2] if i > 1 else 0.0))

    R_fpp = np.zeros(4, dtype=float); R_fpp[1:] = fpp[:3]
    R_fppp = np.zeros(4, dtype=float); R_fppp[1:] = fppp[:3]

    N0T = poly_mul_trunc(P0T1, fp, 3) + poly_mul_trunc(P0T2, R_fpp, 3)
    N0S = (poly_mul_trunc(P0S1, fp, 3)
           + poly_mul_trunc(P0S2, fpp, 3)
           + poly_mul_trunc(P0S3, R_fppp, 3))

    I0 = c * (poly_div_trunc(PcV, DcV, 3)
              + poly_div_trunc(PcS, DcS, 3)
              + poly_div_trunc(N0T, DT, 3)
              + poly_div_trunc(N0S, DS, 3))
    I1 = c * (poly_div_trunc(P1T, DT, 3) + poly_div_trunc(P1S, DS, 3))
    I2 = c * poly_div_trunc(P2S, DS, 3)

    U = np.array([(2 * n - 4) * lam[n] + I0[n] for n in range(4)], dtype=float)
    V = np.zeros((4, 4), dtype=float)
    for n in range(4):
        for j in range(1, 4):
            idx1 = n - (j - 1)
            if 0 <= idx1 < 4:
                V[n, j] += j * I1[idx1]
            if j >= 2:
                idx2 = n - (j - 2)
                if 0 <= idx2 < 4:
                    V[n, j] += j * (j - 1) * I2[idx2]
    return U, V, DT[0], DS[0]

def rhs(t, y):
    U, V, DT0, DS0 = compute_U_and_V(y)
    return np.linalg.solve(np.eye(4) - V, U)

# Find exact fixed point
x0 = np.array([2*0.13227/1.0152, -1/1.0152, 0.03528, -0.4867])
fp = root(lambda x: compute_U_and_V(x)[0], x0, tol=1e-14).x

# Stability matrix & eigenvectors
eps = 1e-8
U0, V0, DT0, DS0 = compute_U_and_V(fp)
dU = np.zeros((4, 4))
for j in range(4):
    e = np.zeros(4); e[j] = eps
    Up, _, _, _ = compute_U_and_V(fp + e)
    Um, _, _, _ = compute_U_and_V(fp - e)
    dU[:, j] = (Up - Um) / (2.0 * eps)
M = np.linalg.solve(np.eye(4) - V0, dU)
evals, evecs = np.linalg.eig(M)
# Sort by ascending Re(evals) = descending Re(theta)
idx = np.argsort(np.real(evals))
evals = evals[idx]
evecs = evecs[:, idx]

print("=== Stability Matrix Eigenvalues (vartheta) and Relevant Basis ===")
for i in range(4):
    print(f"i={i}: vartheta={evals[i]:+.6f}, theta={-evals[i]:+.6f}")
    print(f"     evec = {evecs[:, i]}")

# Build real orthonormal-ish basis for the 3D UV-critical surface
v1 = np.real(evecs[:, 0]); v1 /= np.linalg.norm(v1)
v2 = np.imag(evecs[:, 0]); v2 /= np.linalg.norm(v2)
v3 = np.real(evecs[:, 2]); v3 /= np.linalg.norm(v3)
v4 = np.real(evecs[:, 3]); v4 /= np.linalg.norm(v4) # irrelevant

import time

def event_blowup(t, y):
    return 1e14 - np.max(np.abs(y))
event_blowup.terminal = True

def event_DT(t, y):
    _, _, DT0, _ = compute_U_and_V(y)
    return abs(DT0) - 1e-4
event_DT.terminal = True

def event_DS(t, y):
    _, _, _, DS0 = compute_U_and_V(y)
    return abs(DS0) - 1e-4
event_DS.terminal = True

def event_det(t, y):
    _, V, _, _ = compute_U_and_V(y)
    return abs(np.linalg.det(np.eye(4) - V)) - 1e-4
event_det.terminal = True

def test_traj(c1, c2, c3, t_end=-12.0, eps_uv=1e-2):
    y0 = fp + eps_uv * (c1 * v1 + c2 * v2 + c3 * v3)
    t_start_wall = time.time()
    def rhs_guarded(t, y):
        if time.time() - t_start_wall > 1.5:
            raise TimeoutError("ODE step timeout")
        return rhs(t, y)
    try:
        sol = solve_ivp(
            rhs_guarded, (0.0, t_end), y0, method='Radau',
            rtol=1e-7, atol=1e-9,
            events=[event_blowup, event_DT, event_DS, event_det]
        )
        return sol
    except Exception:
        return None

print("\n=== Exploring 3D UV-Critical Surface Trajectories ===")
for name, v in [("v1", v1), ("v2", v2), ("v3", v3)]:
    print(f"{name}: lam0={v[0]:+.4f}, lam1={v[1]:+.4f}, lam2={v[2]:+.4f}, lam3={v[3]:+.4f}")

rng = np.random.default_rng(42)
good = []
n_trials = 60
n_timeout = 0
n_pole = 0
for trial in range(n_trials):
    vec = rng.normal(size=3)
    vec /= np.linalg.norm(vec)
    sol = test_traj(vec[0], vec[1], vec[2], t_end=-12.0, eps_uv=1e-2)
    if sol is None:
        n_timeout += 1
        continue
    if sol.success and sol.t[-1] <= -11.9:
        yf = sol.y[:, -1]
        if yf[1] < -1e2: # g < 0.01, classical GR regime
            g_f = -1.0 / yf[1]
            lam_f = -yf[0] / (2.0 * yf[1])
            gam3_f = yf[1] * yf[3] / (36.0 * yf[2]**2) if abs(yf[2]) > 1e-30 else np.nan
            good.append((vec, yf, g_f, lam_f, gam3_f))
    else:
        n_pole += 1

print(f"\nFound {len(good)} / {n_trials} smooth trajectories reaching classical GR (lambda_1 < -100) at t=-12 (pole/stop={n_pole}, timeout={n_timeout}):")
for i, (vec, yf, g_f, lam_f, gam3_f) in enumerate(good[:20]):
    print(f"  [{i:2d}] c=({vec[0]:+.2f},{vec[1]:+.2f},{vec[2]:+.2f}) | "
          f"lam1={yf[1]:+.2e}, lam2={yf[2]:+.3e}, lam3={yf[3]:+.3e} | "
          f"g={g_f:.2e}, lam={lam_f:+.2e}, gam3={gam3_f:+.3e}")
