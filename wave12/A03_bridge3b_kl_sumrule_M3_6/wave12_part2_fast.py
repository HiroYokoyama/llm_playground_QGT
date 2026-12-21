import numpy as np
import mpmath as mp
from scipy import integrate, special, optimize

mp.mp.dps = 35

def solve_PM_half_int(M):
    """Unique P_M(u) = sum_{n=0}^M a_n u^n satisfying:
      int_0^inf u^s P_M(u) e^{-u} du = 0  for s = -1/2, 0, +1/2, 1, ..., (M-2)/2
      3 * int_0^inf ln(u) P_M(u) e^{-u} du = 1
    Returns (a_list_mp, C_M_mp).
    """
    s_list = [mp.mpf(k) / 2 for k in range(-1, M - 1)]
    A = mp.matrix(M + 1, M + 1)
    b = mp.matrix(M + 1, 1)
    for row, s in enumerate(s_list):
        for n in range(M + 1):
            A[row, n] = mp.gamma(n + s + 1)
        b[row] = 0
    for n in range(M + 1):
        A[M, n] = 3 * mp.gamma(n + 1) * mp.digamma(n + 1)
    b[M] = 1
    a = mp.lu_solve(A, b)
    a_list = [a[n] for n in range(M + 1)]
    ell_half = sum(a_list[n] * mp.gamma(n + mp.mpf('1.5')) * mp.digamma(n + mp.mpf('1.5')) for n in range(M + 1))
    C_M = -4 * mp.sqrt(mp.pi) / (3 * mp.sqrt(6) * ell_half)
    return a_list, C_M

def g_M_fast(z, a_float, C_float):
    """Fast double-precision evaluation of g_M(z) using fixed Gauss-Legendre or quad on [0, 5.5]."""
    sqz = np.sqrt(z)
    tau = TAUS
    u = US
    p = np.zeros_like(tau)
    for c in reversed(a_float):
        p = p * u + c
    k1 = special.kv(1, sqz * tau)
    integrand = tau**2 * k1 * p * EXP_NEG_U
    val = np.dot(WTS, integrand)
    return C_float * (1.0 - (4.0 * np.pi / sqz) * val)

# Precompute high-order Gauss-Legendre nodes on [0, 5.5] (split for accuracy near tau=0)
def make_quad_nodes(n_per_seg=80):
    edges = [0.0, 0.2, 0.6, 1.5, 3.0, 5.5]
    ts, ws = [], []
    xg, wg = np.polynomial.legendre.leggauss(n_per_seg)
    for a, b in zip(edges[:-1], edges[1:]):
        t = 0.5 * (b - a) * xg + 0.5 * (b + a)
        w = 0.5 * (b - a) * wg
        ts.append(t)
        ws.append(w)
    return np.concatenate(ts), np.concatenate(ws)

TAUS, WTS = make_quad_nodes(80)
US = (np.pi / 24.0) * TAUS**4
EXP_NEG_U = np.exp(-US)

def dg_M_fast(z, a_float, C_float):
    sqz = np.sqrt(z)
    p = np.zeros_like(TAUS)
    for c in reversed(a_float):
        p = p * US + c
    k2 = special.kv(2, sqz * TAUS)
    val = np.dot(WTS, TAUS**3 * k2 * p * EXP_NEG_U)
    return C_float * (2.0 * np.pi / z * val)

def find_zeros_fast(a_float, C_float, guesses):
    roots = []
    for z0 in guesses:
        try:
            sol = optimize.root(
                lambda xy: [g_M_fast(complex(xy[0], xy[1]), a_float, C_float).real,
                            g_M_fast(complex(xy[0], xy[1]), a_float, C_float).imag],
                [z0.real, z0.imag],
                method='hybr', tol=1e-12
            )
            r = complex(sol.x[0], sol.x[1])
            if sol.success and abs(g_M_fast(r, a_float, C_float)) < 1e-9 and r.imag > 1e-4:
                if all(abs(r - prev) > 1e-2 for prev in roots):
                    roots.append(r)
        except Exception:
            pass
    roots.sort(key=lambda r: abs(r))
    return roots

def g_M_mp_fast(z, a_mp, C_mp, dps=25):
    with mp.workdps(dps):
        z = mp.mpc(z)
        sqz = mp.sqrt(z)
        def ig(tau):
            u = mp.pi / 24 * tau**4
            p = 0
            for c in reversed(a_mp):
                p = p * u + c
            return tau**2 * mp.besselk(1, sqz * tau) * p * mp.exp(-u)
        val = mp.quad(ig, [0, mp.mpf('0.5'), mp.mpf('2.0'), mp.mpf('5.5')])
        return C_mp * (1 - (4 * mp.pi / sqz) * val)

def dg_M_mp_fast(z, a_mp, C_mp, dps=25):
    with mp.workdps(dps):
        z = mp.mpc(z)
        sqz = mp.sqrt(z)
        def ig(tau):
            u = mp.pi / 24 * tau**4
            p = 0
            for c in reversed(a_mp):
                p = p * u + c
            return tau**3 * mp.besselk(2, sqz * tau) * p * mp.exp(-u)
        val = mp.quad(ig, [0, mp.mpf('0.5'), mp.mpf('2.0'), mp.mpf('5.5')])
        return C_mp * (2 * mp.pi / z * val)

# Verify accuracy of vectorized quadrature on M=3 BD
a3, C3 = solve_PM_half_int(3)
a3_f, C3_f = [float(x) for x in a3], float(C3)
z_bd = complex(-25.3840413101127, 3.79522481694364)
print(f"Vectorized quadrature check: |g_3(z_bd)| = {abs(g_M_fast(z_bd, a3_f, C3_f)):.3e}", flush=True)
print(f"Vectorized IR check: g_3(0.01) = {g_M_fast(0.01, a3_f, C3_f):.12f}", flush=True)

print("\n=== FAMILY A: GENERALIZED 4D CAUSAL-SET d'ALEMBERTIANS (ASS arXiv:1403.1622) ===", flush=True)
print("Moment conditions: int_0^inf u^s P_M(u) e^{-u} du = 0 for s = -1/2, 0, 1/2, ..., (M-2)/2", flush=True)
print("Normalization: 3 * int_0^inf ln(u) P_M(u) e^{-u} du = 1, g_M'(0) = 1\n", flush=True)

# Dense grid of starting points in Im(z) > 0
re_grid = np.linspace(-80, 10, 10)
im_grid = np.linspace(1, 35, 6)
guesses = [complex(r, i) for r in re_grid for i in im_grid]

summary = []
for M in [3, 4, 5, 6]:
    a_mp, C_mp = solve_PM_half_int(M)
    c_mp = [a_mp[n] * mp.factorial(n) for n in range(M + 1)]
    a_f, C_f = [float(x) for x in a_mp], float(C_mp)
    print(f"--- M = {M} (N_layers = {M+1}) ---", flush=True)
    print(f"  C_M  = {mp.nstr(C_mp, 14)}", flush=True)
    print(f"  a_n  = [" + ", ".join(mp.nstr(x, 8) for x in a_mp) + "]", flush=True)
    print(f"  c_n  = [" + ", ".join(mp.nstr(x, 8) for x in c_mp) + "]", flush=True)
    g_ir = g_M_fast(0.01, a_f, C_f).real
    g_ir2 = g_M_fast(0.1, a_f, C_f).real
    print(f"  IR: g(0.01)/0.01 = {g_ir/0.01:.10f},  g(0.1)/0.1 = {g_ir2/0.1:.10f}", flush=True)
    roots = find_zeros_fast(a_f, C_f, guesses)
    if not roots:
        print("  NO COMPLEX ZERO FOUND in [-80,10] x [1,35]i!", flush=True)
    for idx, z0_f in enumerate(roots):
        # Refine with mpmath to 20 digits
        z0 = mp.mpc(z0_f)
        try:
            z0 = mp.findroot(lambda z: g_M_mp_fast(z, a_mp, C_mp, 25), z0, tol=1e-18)
        except Exception:
            pass
        dg = dg_M_mp_fast(z0, a_mp, C_mp, 25)
        R = 1 / dg
        k_LW = float(mp.sqrt(abs(z0)))
        sq_neg = mp.sqrt(-z0)
        M_lw = float(abs(mp.re(sq_neg)))
        G_over_M = float(2 * abs(mp.im(sq_neg)) / M_lw)
        theta_rad = float(abs(mp.arg(-z0)))
        theta_deg = theta_rad * 180.0 / np.pi
        pole_sum = float(1 + 2 * mp.re(R))
        print(f"  Zero #{idx+1}:", flush=True)
        print(f"    zeta_4^(M)   = {mp.nstr(z0, 15)}", flush=True)
        print(f"    |g(zeta_4)|  = {mp.nstr(abs(g_M_mp_fast(z0, a_mp, C_mp, 25)), 4)}", flush=True)
        print(f"    R^(M)        = {mp.nstr(R, 12)}  (|R|={float(abs(R)):.10f}, arg={float(mp.arg(R)*180/mp.pi):.6f} deg)", flush=True)
        print(f"    1+2Re(R^(M)) = {pole_sum:+.10f}  (= -I_cut^(M))", flush=True)
        print(f"    k_LW*l_eps   = {k_LW:.10f}", flush=True)
        print(f"    M_LW*l_eps   = {M_lw:.10f}", flush=True)
        print(f"    Gamma/M      = {G_over_M:.10f}", flush=True)
        print(f"    |arg(-zeta)| = {theta_deg:.6f} deg  (rad={theta_rad:.8f})", flush=True)
        if idx == 0:
            summary.append((M, float(C_mp), z0, float(abs(R)), pole_sum, k_LW, M_lw, G_over_M, theta_deg))
    print(flush=True)

print("=== SUMMARY TABLE (PRIMARY ZERO, FAMILY A) ===", flush=True)
print(f"{'M':>2} {'C_M':>10} {'Re(zeta)':>13} {'Im(zeta)':>12} {'k_LW*l_eps':>11} {'Gamma/M':>10} {'|arg(-z)|':>10} {'|R|':>9} {'1+2Re(R)':>11}", flush=True)
for M, CM, z0, Rabs, psum, kLW, Mlw, GoM, thdeg in summary:
    print(f"{M:2d} {CM:10.6f} {float(z0.real):13.6f} {float(z0.imag):12.6f} {kLW:11.6f} {GoM:10.6f} {thdeg:10.4f} {Rabs:9.5f} {psum:+11.6f}", flush=True)
