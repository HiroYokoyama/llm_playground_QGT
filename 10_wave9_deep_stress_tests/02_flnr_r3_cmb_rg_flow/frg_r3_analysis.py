import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp

# =====================================================================
# Exact FLNR (2014/2016) arXiv:1410.4815v2 Appendix A eqs. (96)-(114)
# for N=4 polynomial f(R) = lambda_0 + lambda_1 R + lambda_2 R^2 + lambda_3 R^3
# =====================================================================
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

    DT = np.array([3*l0 + 3*l1, 2*l1 + 6*l2, l2 + 9*l3, 0.0])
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

def rk4_integrate(y0, t0, t1, n_steps=4000, stop_fn=None):
    dt = (t1 - t0) / n_steps
    y = np.array(y0, dtype=float)
    ts = [t0]
    ys = [y.copy()]
    t = t0
    for s in range(n_steps):
        if stop_fn is not None and stop_fn(t, y):
            break
        try:
            k1 = beta(t, y)
            k2 = beta(t + 0.5*dt, y + 0.5*dt*k1)
            k3 = beta(t + 0.5*dt, y + 0.5*dt*k2)
            k4 = beta(t + dt, y + dt*k3)
        except np.linalg.LinAlgError:
            break
        y_new = y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        if not np.all(np.isfinite(y_new)):
            break
        y = y_new
        t += dt
        ts.append(t)
        ys.append(y.copy())
    return np.array(ts), np.array(ys)

if __name__ == "__main__":
    # 1. Fixed point and critical exponents
    x0 = np.array([2*0.13227/1.0152, -1/1.0152, 0.03528, -0.4867])
    fp = root(lambda x: UV(x)[0], x0, tol=1e-14).x
    _, V0, dT_fp, dS_fp = UV(fp)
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
    v4 = np.real(evecs[:, 3]); v4 /= np.linalg.norm(v4)

    print("=== 1. VERIFIED N=4 NGFP (FLNR 2014/2016) ===")
    print(f"lam* = [{fp[0]:.6f}, {fp[1]:.6f}, {fp[2]:.6f}, {fp[3]:.6f}]")
    print(f"g* = {-1/fp[1]:.6f}, lambda* = {-fp[0]/(2*fp[1]):.6f}")
    print(f"theta = {[f'{-ev.real:+.4f}{-ev.imag:+.4f}i' for ev in evals]}")

    # 2. Integrate UPWARD from Starobinsky inflationary scale k_inf = H_inf = 6.1e-6 M_Pl
    #    using BOTH conventions:
    #    Convention A (unreduced): G = M_Pl^-2
    #      l1(k_inf) = -(M_Pl/k_inf)^2 = -2.687e10
    #      l2(k_inf) = -u2_bar * M_Pl^2 = -1/(6 M_St^2) = -1.084e9
    #    Convention B (reduced):   8 pi G = M_Pl^-2  => G = 1/(8 pi M_Pl^2)
    #      l1(k_inf) = -8 pi (M_Pl/k_inf)^2 = -6.754e11
    #      l2(k_inf) = -8 pi u2_bar * M_Pl^2 = -2.724e10
    H_inf = 6.1e-6
    M_St = 1.24e-5
    u2_bar = 1.0 / (6.0 * M_St**2) # 1.0839e9 M_Pl^-2
    planck_2sig_gamma3 = 3.075e-6

    print("\n=== 2. EXACT RG TRAJECTORY: IR (k_inf = H_inf) -> UV (g ~ 1) ===")
    print("Note: In classical IR regime, f(R) ~ 1e10 so I[f]/f ~ 1e-10 -> pure classical scaling")
    print("      for l0, l1, l2; and beta_3 = 2*l3 + q3(l0,l1,l2,l3) where q3 ~ O(0.1-1).")

    def test_upward_table(label, l1_inf, l2_inf, l3_inf):
        y_inf = np.array([0.0, l1_inf, l2_inf, l3_inf])
        def stop_uv(t, y):
            return (y[1] > -1.0) or (abs(y[0]) + abs(y[1]) > 1e14) or (abs(UV(y)[2]) < 1e-3) or (abs(UV(y)[3]) < 1e-3)
        ts, ys = rk4_integrate(y_inf, 0.0, 14.0, n_steps=7000, stop_fn=stop_uv)
        # Print table
        print(f"\n--- Trajectory ({label}), l3(k_inf) = {l3_inf:+.3e} ---")
        gam3_inf = l1_inf * l3_inf / (36.0 * l2_inf**2)
        print(f"    gam3(k_inf) = l1*l3/(36*l2^2) = {gam3_inf:+.6e}")
        print(f"{'t=ln(k/k_inf)':>13} | {'k/M_Pl':>9} | {'g(k)':>9} | {'lam_0':>10} | {'lam_1':>10} | {'lam_2':>10} | {'lam_3':>10} | {'gam3(k)':>11}")
        indices = np.linspace(0, len(ts)-1, min(11, len(ts)), dtype=int)
        for i in indices:
            y = ys[i]
            g = -1.0/y[1] if y[1] != 0 else np.nan
            k_mpl = np.sqrt(g) if g > 0 else np.nan
            gam3 = y[1]*y[3]/(36.0*y[2]**2) if y[2] != 0 else np.nan
            print(f"{ts[i]:13.3f} | {k_mpl:9.3e} | {g:9.3e} | {y[0]:+10.3e} | {y[1]:+10.3e} | {y[2]:+10.3e} | {y[3]:+10.3e} | {gam3:+11.4e}")

    # Test unreduced (G = M_Pl^-2) with l3(k_inf) matching UV lam_3(M_Pl) ~ -0.487
    # Since l3(k) = l3_IR + (l3_UV - l3_IR)*(k/M_Pl)^2, to get l3(M_Pl) ~ -0.487
    # we need l3(k_inf) ~ -q3/2 ~ +0.233 + O(1)*(k_inf/M_Pl)^2!
    l1_A = -1.0 / H_inf**2
    l2_A = -u2_bar
    test_upward_table("Unreduced G=M_Pl^-2, UV-matched l3(k_inf)=+0.233", l1_A, l2_A, +0.233)
    test_upward_table("Unreduced G=M_Pl^-2, Planck-scale l3(M_Pl)=-0.487", l1_A, l2_A, -0.487 * H_inf**2)
    test_upward_table("Unreduced G=M_Pl^-2, large l3(k_inf)=-100", l1_A, l2_A, -100.0)

    # 3. Direct check of UV -> IR from the 3D UV-critical surface at k ~ M_Pl
    #    Scan l3(k_inf) at which the UPWARD trajectory passes closest to the NGFP!
    print("\n=== 3. EXACT SHOOTING: Finding l3(k_inf) that hits NGFP in the UV ===")
    for name, l1_inf, l2_inf in [
        ("Unreduced G=M_Pl^-2 (l2=-1.084e9)", -1.0/H_inf**2, -u2_bar),
        ("Reduced 8pi*G=M_Pl^-2 (l2=-2.724e10)", -8*np.pi/H_inf**2, -8*np.pi*u2_bar),
    ]:
        print(f"\n  [{name}]")
        # In the IR (before k reaches M_Pl), beta_3 = 2*l3 + q3(l0,l1,l2,l3).
        # Let's check the value of q3 at k_inf and at k = 0.1 M_Pl!
        for l3_t in [-1e10, -1e8, -1e4, -10.0, -1.0, -0.487, 0.0, 0.233, 0.5, 1.0, 1e4]:
            y_t = np.array([0.0, l1_inf, l2_inf, l3_t])
            b_t = beta(0.0, y_t)
            q3 = b_t[3] - 2.0 * l3_t
            gam3_t = l1_inf * l3_t / (36.0 * l2_inf**2)
            print(f"    l3={l3_t:+.3e} | q3={q3:+.4f} | beta_3={b_t[3]:+.3e} | gam3(k_inf)={gam3_t:+.3e} | |gam3|/bound={abs(gam3_t)/planck_2sig_gamma3:.2e}")

    # 4. Also check sensitivity to k_inf / H_inf in [0.1, 10]
    print("\n=== 4. SENSITIVITY TO k_inf / H_inf in [0.1, 10] ===")
    print(f"{'k_inf/H_inf':>11} | {'k_inf/M_Pl':>10} | {'l1(k_inf)':>11} | {'q3(k_inf)':>9} | {'l3_attr=-q3/2':>13} | {'gam3_attr':>12} | {'|gam3|/bound':>12} | {'l3_MPl=-0.487*g':>15} | {'gam3_MPl':>12}")
    for alpha in [0.1, 0.3, 1.0, 3.0, 10.0]:
        k_inf = alpha * H_inf
        l1_k = -1.0 / k_inf**2
        l2_k = -u2_bar
        b_k = beta(0.0, np.array([0.0, l1_k, l2_k, 0.0]))
        q3_k = b_k[3]
        l3_attr = -0.5 * q3_k
        gam3_attr = l1_k * l3_attr / (36.0 * l2_k**2)
        l3_mpl = -0.4867 * (k_inf**2)
        gam3_mpl = l1_k * l3_mpl / (36.0 * l2_k**2)
        print(f"{alpha:11.2f} | {k_inf:10.3e} | {l1_k:+11.3e} | {q3_k:+9.4f} | {l3_attr:+13.4f} | {gam3_attr:+12.4e} | {abs(gam3_attr)/planck_2sig_gamma3:12.2e} | {l3_mpl:+15.3e} | {gam3_mpl:+12.4e}")
