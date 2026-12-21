import numpy as np
import mpmath as mp
from scipy import special, optimize

mp.mp.dps = 40

def solve_PM_half_int(M):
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

def g_M_fast(z, a_float, C_float):
    sqz = np.sqrt(z)
    p = np.zeros_like(TAUS)
    for c in reversed(a_float):
        p = p * US + c
    k1 = special.kv(1, sqz * TAUS)
    val = np.dot(WTS, TAUS**2 * k1 * p * EXP_NEG_U)
    return C_float * (1.0 - (4.0 * np.pi / sqz) * val)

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
                method='hybr', tol=1e-13
            )
            r = complex(sol.x[0], sol.x[1])
            if sol.success and abs(g_M_fast(r, a_float, C_float)) < 1e-10 and r.imag > 1e-4:
                if all(abs(r - prev) > 1e-2 for prev in roots):
                    roots.append(r)
        except Exception:
            pass
    roots.sort(key=lambda r: abs(r))
    return roots

# Verify accuracy on M=3 BD
a3, C3 = solve_PM_half_int(3)
a3_f, C3_f = [float(x) for x in a3], float(C3)
z_bd = complex(-25.3840413101127, 3.79522481694364)
print(f"Check M=3 BD: |g_3(z_bd)| = {abs(g_M_fast(z_bd, a3_f, C3_f)):.3e}", flush=True)
print(f"Check M=3 BD: R_3 = {1.0/dg_M_fast(z_bd, a3_f, C3_f)}", flush=True)
print(f"Check M=3 IR: g_3(0.01) = {g_M_fast(0.01, a3_f, C3_f).real:.12f}\n", flush=True)

re_grid = np.linspace(-80, 10, 10)
im_grid = np.linspace(1, 35, 6)
guesses = [complex(r, i) for r in re_grid for i in im_grid]

print("=== FAMILY A: GENERALIZED 4D CAUSAL-SET d'ALEMBERTIANS (ASS arXiv:1403.1622) ===")
summary = []
for M in [3, 4, 5, 6]:
    a_mp, C_mp = solve_PM_half_int(M)
    c_mp = [a_mp[n] * mp.factorial(n) for n in range(M + 1)]
    a_f, C_f = [float(x) for x in a_mp], float(C_mp)
    print(f"--- M = {M} (N_layers = {M+1}) ---")
    print(f"  C_M = {float(C_mp):.12f}")
    print(f"  a_n = [" + ", ".join(f"{float(x):.6f}" for x in a_mp) + "]")
    print(f"  c_n = [" + ", ".join(f"{float(x):.4f}" for x in c_mp) + "]")
    g_ir = g_M_fast(0.01, a_f, C_f).real
    g_ir2 = g_M_fast(0.1, a_f, C_f).real
    print(f"  IR: g(0.01)/0.01 = {g_ir/0.01:.10f},  g(0.1)/0.1 = {g_ir2/0.1:.10f}")
    roots = find_zeros_fast(a_f, C_f, guesses)
    if not roots:
        print("  NO COMPLEX ZERO FOUND in [-80,10] x [1,35]i!")
    for idx, z0 in enumerate(roots):
        dg = dg_M_fast(z0, a_f, C_f)
        R = 1.0 / dg
        k_LW = np.sqrt(abs(z0))
        sq_neg = np.sqrt(-z0)
        M_lw = abs(sq_neg.real)
        G_over_M = 2.0 * abs(sq_neg.imag) / M_lw
        theta_rad = abs(np.angle(-z0))
        theta_deg = theta_rad * 180.0 / np.pi
        pole_sum = 1.0 + 2.0 * R.real
        print(f"  Zero #{idx+1}: zeta_4^({M}) = {z0.real:+.12f} {z0.imag:+.12f}j  (|g|={abs(g_M_fast(z0,a_f,C_f)):.2e})")
        print(f"    R^({M}) = {R.real:+.10f} {R.imag:+.10f}j  (|R|={abs(R):.8f}, arg={np.angle(R)*180/np.pi:.4f} deg)")
        print(f"    1+2Re(R) = {pole_sum:+.10f},  k_LW*l_eps = {k_LW:.8f},  M_LW*l_eps = {M_lw:.8f},  Gamma/M = {G_over_M:.8f},  |arg(-z)| = {theta_deg:.4f} deg")
        if idx == 0:
            summary.append((M, float(C_mp), z0, abs(R), np.angle(R)*180/np.pi, pole_sum, k_LW, M_lw, G_over_M, theta_deg))
    print(flush=True)

print("=== SUMMARY TABLE (PRIMARY ZERO, FAMILY A: s = -1/2, 0, 1/2, ..., (M-2)/2) ===")
print(f"{'M':>2} {'C_M':>10} {'Re(zeta)':>13} {'Im(zeta)':>12} {'k_LW*l_eps':>11} {'Gamma/M':>10} {'|arg(-z)|':>10} {'|R|':>9} {'arg(R)':>9} {'1+2Re(R)':>11}")
for M, CM, z0, Rabs, Rarg, psum, kLW, Mlw, GoM, thdeg in summary:
    print(f"{M:2d} {CM:10.6f} {z0.real:13.6f} {z0.imag:12.6f} {kLW:11.6f} {GoM:10.6f} {thdeg:10.4f} {Rabs:9.5f} {Rarg:9.3f} {psum:+11.6f}")

# Also compute IR matching scale k_match * l_eps for each M (where |g_M(z)/z - 1| = epsilon or comparing k_LW^(M) / k_LW^(3))
print("\n=== SCALE RATIO & ALPHA CHECK ===")
k3 = summary[0][6]
for M, CM, z0, Rabs, Rarg, psum, kLW, Mlw, GoM, thdeg in summary:
    print(f"M={M}: k_LW/k_LW(3) = {kLW/k3:.6f},  scaled Bridge 3 gap = [{kLW/1.70:.3f}, {kLW/1.286:.3f}]x")
