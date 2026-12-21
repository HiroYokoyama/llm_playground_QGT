import numpy as np
import mpmath as mp

mp.mp.dps = 40

def solve_PM_half_int(M):
    """Unique P_M(u) = sum_{n=0}^M a_n u^n satisfying:
      int_0^inf u^s P_M(u) e^{-u} du = 0  for s = -1/2, 0, +1/2, 1, ..., (M-2)/2
      3 * int_0^inf ln(u) P_M(u) e^{-u} du = 1  (cancels constant 1 in [1 - ...])
    Returns (a_coeffs, C_M) such that g_M(z) = z + O(z^2 ...).
    """
    s_list = [mp.mpf(k) / 2 for k in range(-1, M - 1)]  # M equations!
    assert len(s_list) == M
    A = mp.matrix(M + 1, M + 1)
    b = mp.matrix(M + 1, 1)
    for row, s in enumerate(s_list):
        for n in range(M + 1):
            A[row, n] = mp.gamma(n + s + 1)
        b[row] = 0
    # Normalization: 3 * int_0^inf ln(u) P_M(u) e^{-u} du = 1
    for n in range(M + 1):
        A[M, n] = 3 * mp.gamma(n + 1) * mp.digamma(n + 1)
    b[M] = 1
    a = mp.lu_solve(A, b)
    a_list = [a[n] for n in range(M + 1)]
    # Compute C_M so that g_M'(0) = 1
    # Coefficient of z^1 is -C_M * (3*sqrt(6)/(4*sqrt(pi))) * int u^{1/2} ln(u) P_M(u) e^{-u} du
    ell_half = sum(a_list[n] * mp.gamma(n + mp.mpf('1.5')) * mp.digamma(n + mp.mpf('1.5')) for n in range(M + 1))
    C_M = -4 * mp.sqrt(mp.pi) / (3 * mp.sqrt(6) * ell_half)
    return a_list, C_M

def eval_poly(coeffs, u):
    res = 0
    for c in reversed(coeffs):
        res = res * u + c
    return res

def g_M(z, a_coeffs, C_M, dps=25):
    with mp.workdps(dps):
        z = mp.mpc(z)
        sqz = mp.sqrt(z)
        def integrand(tau):
            u = mp.pi / 24 * tau**4
            return tau**2 * mp.besselk(1, sqz * tau) * eval_poly(a_coeffs, u) * mp.exp(-u)
        val = mp.quad(integrand, [0, mp.inf])
        return C_M * (1 - (4 * mp.pi / sqz) * val)

def dg_M(z, a_coeffs, C_M, dps=25):
    with mp.workdps(dps):
        z = mp.mpc(z)
        sqz = mp.sqrt(z)
        def integrand(tau):
            u = mp.pi / 24 * tau**4
            return tau**3 * mp.besselk(2, sqz * tau) * eval_poly(a_coeffs, u) * mp.exp(-u)
        val = mp.quad(integrand, [0, mp.inf])
        return C_M * (2 * mp.pi / z * val)

def find_primary_zero(M, a_coeffs, C_M, init_guesses):
    """Find complex zero zeta_4^(M) in upper-left quadrant (Re < 0, Im > 0)."""
    roots = []
    for g0 in init_guesses:
        try:
            r = mp.findroot(lambda z: g_M(z, a_coeffs, C_M, 25), g0, tol=1e-18, maxsteps=40)
            res = abs(g_M(r, a_coeffs, C_M, 25))
            if res < 1e-12 and r.imag > 1e-6:
                if all(abs(r - prev) > 1e-3 for prev in roots):
                    roots.append(r)
        except Exception:
            pass
    # Sort by |r|
    roots.sort(key=lambda r: abs(r))
    return roots

print("=== FAMILY A: GENERALIZED 4D CAUSAL-SET d'ALEMBERTIANS (ASS arXiv:1403.1622) ===")
print("Moment conditions: int u^s P_M(u) e^{-u} du = 0 for s = -1/2, 0, 1/2, ..., (M-2)/2")
print("Normalization: 3 * int ln(u) P_M(u) e^{-u} du = 1, g_M'(0) = 1\n")

for M in [3, 4, 5, 6]:
    a_list, C_M = solve_PM_half_int(M)
    c_list = [a_list[n] * mp.factorial(n) for n in range(M + 1)]
    print(f"--- M = {M} (N_layers = {M+1}) ---")
    print(f"  C_M  = {mp.nstr(C_M, 14)}")
    print(f"  a_n  = [" + ", ".join(mp.nstr(x, 8) for x in a_list) + "]")
    print(f"  c_n  = [" + ", ".join(mp.nstr(x, 8) for x in c_list) + "]")
    # Check IR expansion at z = 0.01
    g_ir = g_M(mp.mpf('0.01'), a_list, C_M, 25)
    print(f"  IR check: g_M(0.01) = {mp.nstr(g_ir, 12)}  (g/z = {mp.nstr(g_ir/0.01, 10)})")
    # Find zeros in Re(z) in [-80, 10], Im(z) in [0.5, 40]
    guesses = [
        mp.mpc(-25, 4), mp.mpc(-15, 5), mp.mpc(-10, 8),
        mp.mpc(-35, 6), mp.mpc(-20, 12), mp.mpc(-45, 10),
        mp.mpc(-8, 3), mp.mpc(-5, 10), mp.mpc(-60, 15),
    ]
    roots = find_primary_zero(M, a_list, C_M, guesses)
    if not roots:
        print("  NO COMPLEX ZERO FOUND in initial guess set!")
    for idx, z0 in enumerate(roots):
        # Refine to 25 digits
        z0 = mp.findroot(lambda z: g_M(z, a_list, C_M, 30), z0, tol=1e-22)
        dg = dg_M(z0, a_list, C_M, 30)
        R = 1 / dg
        k_LW = mp.sqrt(abs(z0))
        sq_neg = mp.sqrt(-z0)
        M_lw = abs(mp.re(sq_neg))
        G_over_M = 2 * abs(mp.im(sq_neg)) / M_lw
        theta = abs(mp.arg(-z0))
        pole_sum = 1 + 2 * mp.re(R)
        print(f"  Zero #{idx+1}:")
        print(f"    zeta_4^(M)    = {mp.nstr(z0, 15)}")
        print(f"    |g(zeta_4)|   = {mp.nstr(abs(g_M(z0, a_list, C_M, 30)), 4)}")
        print(f"    R^(M)         = {mp.nstr(R, 12)}  (|R|={mp.nstr(abs(R), 10)}, arg={mp.nstr(mp.arg(R)*180/mp.pi, 7)} deg)")
        print(f"    1+2Re(R^(M))  = {mp.nstr(pole_sum, 10)}  (= -I_cut^(M))")
        print(f"    k_LW*l_eps    = {mp.nstr(k_LW, 10)}")
        print(f"    M_LW*l_eps    = {mp.nstr(M_lw, 10)}")
        print(f"    Gamma/M       = {mp.nstr(G_over_M, 10)}")
        print(f"    |arg(-zeta)|  = {mp.nstr(theta*180/mp.pi, 8)} deg  (rad: {mp.nstr(theta, 8)})")
    print()
