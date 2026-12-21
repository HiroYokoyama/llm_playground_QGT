#!/usr/bin/env python3
"""
4D Higher-Curvature f(R) up to R^3 (and higher) + Goroff-Sagnotti C^3 FRG Analysis.

Implements:
1. Exact 4D polynomial f(R) FRG flow equation on S^4 with Litim optimized cutoff
   and Landau-DeWitt gauge (alpha -> 0) from Falls, Litim, Nikolakopoulos, Rahmede (FLNR),
   arXiv:1410.4815v2 Appendix A (Eqs. 96-114), following Codello-Percacci-Rahmede (0805.2909)
   and Machado-Saueressig (0712.0445).
   Uses truncated power-series ring arithmetic over R[[R]]/(R^N) for fast, exact numerical
   evaluation of U(lam), V(lam), and complex-step / central-difference Jacobian dU/dlam.
2. Exact Goroff-Sagnotti C^3 beta function from Gies, Knorr, Lippoldt, Saueressig (GKLS),
   PRL 116, 211302 (2016), arXiv:1601.01800v1 (Eqs. 9-13).
"""

import numpy as np
import sympy as sp
from scipy.optimize import root

# ==============================================================================
# PART 0: TRUNCATED POWER SERIES ARITHMETIC (exact over C[[R]]/(R^N))
# ==============================================================================

def ps_add(a, b):
    return a + b

def ps_mul(a, b, N):
    # Polynomial product truncated to degree < N
    out = np.zeros(N, dtype=a.dtype if np.iscomplexobj(a) or np.iscomplexobj(b) else np.float64)
    for i in range(N):
        ai = a[i]
        if ai == 0:
            continue
        out[i:] += ai * b[:N - i]
    return out

def ps_div(num, den, N):
    """Compute num(R) / den(R) mod R^N, assuming den[0] != 0."""
    dtype = np.result_type(num, den, np.float64)
    out = np.zeros(N, dtype=dtype)
    d0 = den[0]
    for i in range(N):
        s = num[i]
        for j in range(1, i + 1):
            s -= den[j] * out[i - j]
        out[i] = s / d0
    return out

def ps_deriv(a, N):
    """Differentiate power series a(R) mod R^N."""
    out = np.zeros(N, dtype=a.dtype)
    for i in range(1, N):
        out[i - 1] = i * a[i]
    return out

def ps_pad(coeffs, N):
    out = np.zeros(N, dtype=np.float64)
    m = min(len(coeffs), N)
    out[:m] = coeffs[:m]
    return out

# ==============================================================================
# PART 1: EXACT 4D f(R) FLOW EQUATION (FLNR arXiv:1410.4815v2, Appendix A)
# ==============================================================================

C_PREF = 1.0 / (24.0 * np.pi)

# Exact rational polynomial coefficients in ascending powers of R
P_cV_c = [-144.0, -24.0, 607.0 / 15.0]
P_cS_c = [-36.0, -12.0, 511.0 / 30.0]

P0_T1_c = [240.0, -90.0, -1.0 / 3.0, 311.0 / 756.0]
P0_T2_c = [-60.0, 30.0, 1.0 / 6.0, -311.0 / 756.0]

P0_S1_c = [48.0, 18.0, 29.0 / 15.0, 37.0 / 756.0]
P0_S2_c = [216.0, -12.0, -121.0 / 5.0, -29.0 / 10.0, -37.0 / 756.0]
P0_S3_c = [-54.0, 0.0, 91.0 / 10.0, 29.0 / 15.0, 181.0 / 1680.0]

P1_T_c = [30.0, -15.0, -1.0 / 12.0, 311.0 / 1512.0]
P1_S_c = [6.0, 3.0, 29.0 / 60.0, 37.0 / 1512.0]
P2_S_c = [27.0, 0.0, -91.0 / 20.0, -29.0 / 30.0, -181.0 / 3360.0]

D_cV_c = [4.0, -1.0]
D_cS_c = [3.0, -1.0]

def eval_U_I1_I2(lam, N):
    """
    Evaluate Taylor coefficients of U(R), I1(R), I2(R) up to R^{N-1}
    for f(R) = sum_{n=0}^{N-1} lam[n] R^n.
    """
    dtype = lam.dtype
    f = np.asarray(lam, dtype=dtype)
    f1 = ps_deriv(f, N)
    f2 = ps_deriv(f1, N)
    f3 = ps_deriv(f2, N)

    # Shift operator: R * g(R)
    R_poly = np.zeros(N, dtype=dtype)
    if N > 1:
        R_poly[1] = 1.0
    Rm3 = R_poly.copy(); Rm3[0] -= 3.0
    m3_2R = -2.0 * R_poly; m3_2R[0] += 3.0
    three_m_R = -R_poly; three_m_R[0] += 3.0
    three_m_R2 = ps_mul(three_m_R, three_m_R, N)

    # Denominators (Eqs. 101-104)
    dT = 3.0 * f - ps_mul(Rm3, f1, N)
    dS = 2.0 * f + ps_mul(m3_2R, f1, N) + ps_mul(three_m_R2, f2, N)

    # Pad polynomial numerators
    def pad(c):
        return ps_pad(c, N).astype(dtype)

    I0_ghost = ps_div(pad(P_cV_c), pad(D_cV_c), N) + ps_div(pad(P_cS_c), pad(D_cS_c), N)
    num_T0 = ps_mul(pad(P0_T1_c), f1, N) + ps_mul(pad(P0_T2_c), ps_mul(R_poly, f2, N), N)
    num_S0 = (
        ps_mul(pad(P0_S1_c), f1, N)
        + ps_mul(pad(P0_S2_c), f2, N)
        + ps_mul(pad(P0_S3_c), ps_mul(R_poly, f3, N), N)
    )
    I0 = C_PREF * (I0_ghost + ps_div(num_T0, dT, N) + ps_div(num_S0, dS, N))
    I1 = C_PREF * (ps_div(pad(P1_T_c), dT, N) + ps_div(pad(P1_S_c), dS, N))
    I2 = C_PREF * ps_div(pad(P2_S_c), dS, N)

    U = 2.0 * ps_mul(R_poly, f1, N) - 4.0 * f + I0
    return U, I1, I2

def build_V(I1, I2, N):
    V = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(N):
            val = 0.0
            if j >= 1 and (i - (j - 1)) >= 0:
                val += j * I1[i - (j - 1)]
            if j >= 2 and (i - (j - 2)) >= 0:
                val += j * (j - 1) * I2[i - (j - 2)]
            V[i, j] = val
    return V

def eval_dU_complex_step(lam, N):
    """Exact machine-precision Jacobian dU/dlam via complex-step differentiation."""
    h = 1e-20
    dU = np.zeros((N, N), dtype=np.float64)
    for j in range(N):
        lc = lam.astype(np.complex128)
        lc[j] += 1j * h
        Uc, _, _ = eval_U_I1_I2(lc, N)
        dU[:, j] = Uc.imag / h
    return dU

def verify_eq31():
    """Verify Eq. (31) of FLNR 1410.4815v2 symbolically."""
    R = sp.Symbol('R', real=True)
    lam0, lam1, lam2 = sp.symbols('lam0 lam1 lam2', real=True)
    c_pref = sp.Rational(1, 24) / sp.pi
    f_expr = lam0 + lam1 * R + lam2 * R**2
    f1 = sp.diff(f_expr, R)
    f2 = sp.diff(f_expr, R, 2)
    f3 = sp.diff(f_expr, R, 3)

    dT = 3 * f_expr - (R - 3) * f1
    dS = 2 * f_expr + (3 - 2 * R) * f1 + (3 - R)**2 * f2
    P_cV = sp.Rational(607, 15) * R**2 - 24 * R - 144
    P_cS = sp.Rational(511, 30) * R**2 - 12 * R - 36
    P0_T1 = sp.Rational(311, 756) * R**3 - sp.Rational(1, 3) * R**2 - 90 * R + 240
    P0_T2 = -sp.Rational(311, 756) * R**3 + sp.Rational(1, 6) * R**2 + 30 * R - 60
    P0_S1 = sp.Rational(37, 756) * R**3 + sp.Rational(29, 15) * R**2 + 18 * R + 48
    P0_S2 = -sp.Rational(37, 756) * R**4 - sp.Rational(29, 10) * R**3 - sp.Rational(121, 5) * R**2 - 12 * R + 216
    P0_S3 = sp.Rational(181, 1680) * R**4 + sp.Rational(29, 15) * R**3 + sp.Rational(91, 10) * R**2 - 54

    I0 = c_pref * (
        P_cV / (4 - R) + P_cS / (3 - R)
        + (P0_T1 * f1 + P0_T2 * R * f2) / dT
        + (P0_S1 * f1 + P0_S2 * f2 + P0_S3 * R * f3) / dS
    )
    U0 = (-4 * f_expr + 2 * R * f1 + I0).subs(R, 0)
    sol_lam2 = sp.simplify(sp.solve(U0, lam2)[0])

    eq31 = -sp.Rational(1, 9) * (
        12 * sp.pi * lam0**3 + 6 * (5 * sp.pi * lam1 + 1) * lam0**2
        + 2 * lam1 * (9 * sp.pi * lam1 + 1) * lam0 - 9 * lam1**2
    ) / (
        12 * sp.pi * lam0**2 + 3 * (4 * sp.pi * lam1 + 1) * lam0 - 7 * lam1
    )
    diff = sp.simplify(sol_lam2 - eq31)
    print("=" * 84)
    print("CHECK 1: Symbolic verification of FLNR Eq. (31) lambda_2(lambda_0, lambda_1)")
    print(f"  sol_lam2 - Eq.(31) = {diff}")
    assert diff == 0, f"Mismatch with Eq. (31): {diff}"
    print("  [EXACT MATCH]")
    print("=" * 84)


def solve_truncation(N, x0, label="", verbose=True):
    """Solve for fixed point U(lam) = 0 and compute stability matrix M = (I-V)^-1 dU/dlam."""
    def residual(x):
        U, _, _ = eval_U_I1_I2(np.asarray(x, dtype=np.float64), N)
        return U

    def jac(x):
        return eval_dU_complex_step(np.asarray(x, dtype=np.float64), N)

    sol = root(residual, x0, jac=jac, method='hybr', tol=1e-14)
    if not sol.success or np.max(np.abs(sol.fun)) > 1e-11:
        sol = root(residual, x0, jac=jac, method='lm', tol=1e-14)

    lam_star = sol.x
    U_star, I1_star, I2_star = eval_U_I1_I2(lam_star, N)
    res_norm = np.max(np.abs(U_star))

    V_star = build_V(I1_star, I2_star, N)
    dU_star = eval_dU_complex_step(lam_star, N)
    I_minus_V = np.eye(N) - V_star
    det_ImV = np.linalg.det(I_minus_V)
    M_star = np.linalg.solve(I_minus_V, dU_star)

    # Cross-check against central finite differences of resolved beta = (I - V)^-1 U
    eps = 1e-7
    M_fd = np.zeros((N, N))
    def beta_resolved(x):
        u, i1, i2 = eval_U_I1_I2(x, N)
        v = build_V(i1, i2, N)
        return np.linalg.solve(np.eye(N) - v, u)
    for j in range(N):
        xp = lam_star.copy(); xp[j] += eps
        xm = lam_star.copy(); xm[j] -= eps
        M_fd[:, j] = (beta_resolved(xp) - beta_resolved(xm)) / (2.0 * eps)
    fd_diff = np.max(np.abs(M_star - M_fd))

    eigs_M = np.linalg.eigvals(M_star)
    thetas = -eigs_M
    order = np.argsort(-thetas.real)
    thetas = thetas[order]

    g_star = -1.0 / lam_star[1]
    l_star = -lam_star[0] / (2.0 * lam_star[1])
    n_rel = int(np.sum(thetas.real > 0))

    if verbose:
        DT0 = 3 * lam_star[0] + 3 * lam_star[1]
        DS0 = 2 * lam_star[0] + 3 * lam_star[1] + (18 * lam_star[2] if N >= 3 else 0.0)
        print(f"\n--- {label} (FLNR N={N}, max power R^{N-1}) ---")
        print(f"  converged={sol.success}, max|U(lam*)|={res_norm:.3e}, det(I-V)={det_ImV:.6f}, |M-M_fd|_max={fd_diff:.3e}")
        print(f"  D^T(0) = {DT0:.6f}, D^S(0) = {DS0:.6f}")
        print(f"  g*     = {g_star:.8f},  lambda* = {l_star:.8f},  g*lambda* = {g_star*l_star:.8f}")
        for n in range(N):
            print(f"  lam_{n}* = {lam_star[n]:+.10f}")
        if N >= 3:
            print(f"  10*lam_2* = {10*lam_star[2]:+.8f}")
        if N >= 4:
            print(f"  beta_2* = lam_2*/(16pi) = {lam_star[2]/(16*np.pi):+.10f}")
            print(f"  beta_3* = lam_3*/(16pi) = {lam_star[3]/(16*np.pi):+.10f}")
        print(f"  Relevant directions (Re theta > 0): {n_rel} / {N}")
        for idx, th in enumerate(thetas):
            if abs(th.imag) > 1e-10:
                print(f"  theta_{idx+1} = {th.real:+.8f} {th.imag:+.8f} i")
            else:
                print(f"  theta_{idx+1} = {th.real:+.8f}")
        if N <= 4:
            print("  Stability matrix B_ij = d(beta_i)/d(lam_j)|_* (theta = -eig(B)):")
            for row in M_star:
                print("    [" + ", ".join(f"{val:12.6f}" for val in row) + "]")

    return {
        'N': N, 'M_pow': N - 1, 'lam_star': lam_star,
        'g_star': g_star, 'l_star': l_star, 'thetas': thetas,
        'n_rel': n_rel, 'M_star': M_star, 'res_norm': res_norm,
    }


def solve_transformed_B_r3(res_r3):
    """
    Also compute the 4x4 stability matrix in the physical basis
    u = (g, lam, beta_2, beta_3) where:
      g = -1/lam1, lam = -lam0/(2*lam1), beta_2 = lam2/(16*pi), beta_3 = lam3/(16*pi).
    By similarity transformation B_u = J M_lam J^{-1}, eigenvalues MUST match identically.
    """
    l0, l1, l2, l3 = res_r3['lam_star']
    # J_ij = du_i / d(lam_j)
    J = np.array([
        [0.0,               1.0 / l1**2,         0.0,                0.0],
        [-1.0 / (2.0 * l1), l0 / (2.0 * l1**2),  0.0,                0.0],
        [0.0,               0.0,                 1.0 / (16.0*np.pi), 0.0],
        [0.0,               0.0,                 0.0,                1.0 / (16.0*np.pi)],
    ])
    B_u = J @ res_r3['M_star'] @ np.linalg.inv(J)
    th_u = -np.linalg.eigvals(B_u)
    th_u = th_u[np.argsort(-th_u.real)]
    diff = np.max(np.abs(th_u - res_r3['thetas']))
    print(f"\n  Basis-invariance check (lambda_i) -> (g, lam, beta_2, beta_3): max|Delta theta| = {diff:.3e}")
    print("  Stability matrix in (g, lam, beta_2, beta_3) basis:")
    for row in B_u:
        print("    [" + ", ".join(f"{val:12.6f}" for val in row) + "]")


# ==============================================================================
# PART 2: GOROFF-SAGNOTTI C^3 COUNTERTERM (GKLS PRL 116, 211302, arXiv:1601.01800)
# ==============================================================================

def gkls_eta_N(g, lam):
    w = 1.0 - 2.0 * lam
    B1 = (1.0 / (3.0 * np.pi)) * (5.0 / w - 9.0 / w**2 - 5.0)
    B2 = -(1.0 / (6.0 * np.pi)) * (2.5 / w - 3.0 / w**2)
    return g * B1 / (1.0 - g * B2)

def gkls_coeffs(g, lam, eta_N=None):
    if eta_N is None:
        eta_N = gkls_eta_N(g, lam)
    w = 1.0 - 2.0 * lam
    c0 = (1.0 / (64.0 * np.pi**2 * w)) * (
        (2.0 - eta_N) / (2.0 * w) + (6.0 - eta_N) / w**3 - 5.0 * eta_N / 378.0
    )
    c1 = (3.0 * g / (16.0 * np.pi * w**2)) * (
        5.0 * (6.0 - eta_N) + 23.0 * (8.0 - eta_N) / (8.0 * w) - 7.0 * (10.0 - eta_N) / (10.0 * w**2)
    )
    c2 = (g**2 / (2.0 * w**3)) * (
        233.0 * (12.0 - eta_N) / 10.0 - 9.0 * (14.0 - eta_N) / (7.0 * w)
    )
    c3 = 6.0 * np.pi * g**3 * (18.0 - eta_N) / w**4
    return eta_N, c0, c1, c2, c3

def analyze_gkls(label, g, lam, eta_N_override=None):
    eta_N, c0, c1, c2, c3 = gkls_coeffs(g, lam, eta_N_override)
    roots = np.roots([c3, c2, 2.0 + c1, c0])
    real_roots = sorted([r.real for r in roots if abs(r.imag) < 1e-10])
    print(f"\n--- GKLS C^3 at {label}: g={g:.6f}, lam={lam:.6f}, eta_N={eta_N:.6f} ---")
    print(f"  c0 = {c0:+.8e}")
    print(f"  c1 = {c1:+.8f}   (linearized theta_sigma^(lin) = -(2 + c1) = {-(2+c1):+.6f})")
    print(f"  c2 = {c2:+.8f}")
    print(f"  c3 = {c3:+.8f}")
    print(f"  Shifted GFP (c1=c2=c3=0): sigma* = {-c0/2.0:+.8f}, theta_sigma = -2.000000")
    for k, s in enumerate(real_roots):
        dbeta = (2.0 + c1) + 2.0 * c2 * s + 3.0 * c3 * s**2
        theta_s = -dbeta
        print(f"  Real FP #{k+1}: sigma* = {s:+.8f}, d(beta_sigma)/d(sigma)|* = {dbeta:+.6f}, theta_sigma = {theta_s:+.6f} ({'IRRELEVANT' if theta_s < 0 else 'RELEVANT'})")


def main():
    verify_eq31()

    # Exact FLNR Table 1 benchmarks for initialization and verification
    res_eh = solve_truncation(2, [0.26, -1.02], label="Einstein-Hilbert (EH)")
    res_r2 = solve_truncation(3, [0.165, -0.64, 0.076], label="R + R^2")
    res_r3 = solve_truncation(4, [0.26, -0.985, 0.035, -0.45], label="R + R^2 + R^3")
    solve_transformed_B_r3(res_r3)

    # Bootstrapped higher-order check up to R^7 (FLNR N=8)
    # Using FLNR N=4 solution padded with 0 for next order
    results = [res_eh, res_r2, res_r3]
    x_prev = res_r3['lam_star']
    for N_next in [5, 6, 7, 8]:
        x0 = np.append(x_prev, 0.0)
        r = solve_truncation(N_next, x0, label=f"R^{N_next-1}", verbose=False)
        results.append(r)
        x_prev = r['lam_star']

    # Also test N=10, 12 for convergence toward infinite-N limit
    for N_next in [9, 10, 11, 12]:
        x0 = np.append(x_prev, 0.0)
        r = solve_truncation(N_next, x0, label=f"R^{N_next-1}", verbose=False)
        if N_next in (10, 12):
            results.append(r)
        x_prev = r['lam_star']

    print("\n" + "=" * 108)
    print("TRUNCATION CONVERGENCE TABLE (FLNR free boundary conditions lambda_N = lambda_{N+1} = 0)")
    print("=" * 108)
    print(f"{'Trunc':<10} {'N_FLNR':>6} {'g*':>9} {'lam*':>9} {'g*lam*':>9} {'10*lam2*':>10} {'lam3*':>10} {'#rel':>5} {'theta_1,2':>20} {'theta_3':>9} {'theta_4':>9}")
    for r in results:
        name = {2: "EH", 3: "R+R^2", 4: "R+R^2+R^3"}.get(r['N'], f"R^{r['N']-1}")
        lam2 = f"{10*r['lam_star'][2]:+.5f}" if r['N'] >= 3 else "—"
        lam3 = f"{r['lam_star'][3]:+.5f}" if r['N'] >= 4 else "—"
        th = r['thetas']
        if abs(th[0].imag) > 1e-8:
            t12 = f"{th[0].real:.4f}±{abs(th[0].imag):.4f}i"
        else:
            t12 = f"{th[0].real:.4f},{th[1].real:.4f}"
        t3 = f"{th[2].real:+.4f}" if len(th) >= 3 else "—"
        t4 = f"{th[3].real:+.4f}" if len(th) >= 4 else "—"
        print(f"{name:<10} {r['N']:>6d} {r['g_star']:>9.5f} {r['l_star']:>9.5f} {r['g_star']*r['l_star']:>9.5f} {lam2:>10} {lam3:>10} {r['n_rel']:>5d} {t12:>20} {t3:>9} {t4:>9}")

    print("\nFLNR 1410.4815v2 Table 1 infinite-N cycle-averaged benchmark:")
    print("  <g*> = 0.97327 ± 0.027%, <lam*> = 0.12437 ± 0.041%, <g*lam*> = 0.12105 ± 0.07%")
    print("  <10*lam2*> = 0.1557 ± 0.9%, <lam3*> = -0.4454 ± 0.70%")
    print("  <theta'> = 2.51 ± 1.2%, <theta''> = 2.41 ± 1.1%, <theta_3> = 1.61 ± 1.3%, <theta_4> = -3.97 ± 0.6%")

    print("\n" + "=" * 84)
    print("CHECK 2: GOROFF-SAGNOTTI C^3 COUNTERTERM (GKLS PRL 116, 211302, arXiv:1601.01800)")
    print("=" * 84)

    def eh_gkls(x):
        g, l = x
        eta = gkls_eta_N(g, l)
        bg = (2.0 + eta) * g
        bl = (eta - 2.0) * l + (g / (2.0 * np.pi)) * (5.0 / (1.0 - 2.0 * l) - 4.0 - (5.0 / 6.0) * eta / (1.0 - 2.0 * l))
        return [bg, bl]
    sol_gkls_eh = root(eh_gkls, [0.707, 0.193], tol=1e-13)
    g_gkls, l_gkls = sol_gkls_eh.x
    print(f"GKLS EH NGFP reproduced: g* = {g_gkls:.6f}, lam* = {l_gkls:.6f}, eta_N = {gkls_eta_N(g_gkls, l_gkls):.6f}")

    analyze_gkls("GKLS EH NGFP (benchmark)", g_gkls, l_gkls)
    analyze_gkls("GKLS lam=0 NGFP (benchmark)", 12.0 * np.pi / 23.0, 0.0)
    analyze_gkls("Our R+R^2+R^3 FP [GKLS eta_N(g*,lam*)]", res_r3['g_star'], res_r3['l_star'])
    analyze_gkls("Our R+R^2+R^3 FP [exact FP eta_N = -2]", res_r3['g_star'], res_r3['l_star'], eta_N_override=-2.0)
    analyze_gkls("Our R^11 (N=12) FP [exact FP eta_N = -2]", results[-1]['g_star'], results[-1]['l_star'], eta_N_override=-2.0)

if __name__ == '__main__':
    main()
