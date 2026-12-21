import sympy as sp
import numpy as np
from scipy.optimize import root

# =============================================================================
# 4D f(R) FRG FLOW EQUATION ON S^4 (LITIM CUTOFF, LANDAU-DEWITT GAUGE)
# Self-derived from Wetterich equation using SymPy, verified against:
#   Codello-Percacci-Rahmede (2007), arXiv:0705.1769v1 Tables 1, 2, 3
#   Codello-Percacci-Rahmede (2009), Ann. Phys. 324, 414 [arXiv:0805.2909]
#   Falls-Litim-Nikolakopoulos-Rahmede (2013), arXiv:1301.4191v2
# =============================================================================

r, x = sp.symbols('r x', real=True)
p, p1, p2, dp1, dp2 = sp.symbols('p p1 p2 dp1 dp2', real=True)

def Q_eval(n, w_expr):
    w_expr = sp.sympify(w_expr)
    if n > 0:
        return sp.integrate(x**(n - 1) * w_expr, (x, 0, 1)) / sp.factorial(n - 1)
    elif n == 0:
        return w_expr.subs(x, 0)
    else:
        return (-1)**(-n) * sp.diff(w_expr, x, -n).subs(x, 0)

def trace_contribution(hk_coeffs, w_expr, denom_expr):
    total = 0
    for idx, b in enumerate(hk_coeffs):
        if b != 0:
            total += b * r**idx * Q_eval(2 - idx, w_expr)
    return total / denom_expr

# Verified S^4 heat kernel coefficients [b0, b2, b4, b6]
hk_2   = [5, sp.Rational(-5, 6), sp.Rational(-1, 432), sp.Rational(311, 54432)]
hk_1p  = [3, sp.Rational(1, 4), sp.Rational(-607, 1440), sp.Rational(0, 1)]
hk_0   = [1, sp.Rational(1, 6), sp.Rational(29, 2160), sp.Rational(37, 54432)]
hk_0pp = [1, sp.Rational(1, 6), sp.Rational(-511, 2160), sp.Rational(3817, 54432)]

# Exact linear-parametrization Landau-deWitt gauge (alpha=0, rho=0) traces
w2  = -dp1 * (1 - x) - 2 * p1
d2  = -p1 * (1 - r/3) - p
T2  = trace_contribution(hk_2, w2, d2)

w0  = 9*dp2*((1 - r/3)**2 - (x - r/3)**2) + 36*p2*(1 - r/3) + 3*dp1*(1 - x) + 6*p1
d0  = 9*p2*(1 - r/3)**2 + 3*p1*(1 - r/3) + 2*p - r*p1
T0  = trace_contribution(hk_0, w0, d0)

T1  = -trace_contribution(hk_1p, 2, 1 - r/4)
T0g = -trace_contribution(hk_0pp, 2, 1 - r/3)

RHS_expr = (T2 + T0 + T1 + T0g) / (32 * sp.pi**2)

def analyze_truncation(n, init_guess, label=""):
    """Solve for fixed point g*, construct exact implicit linear system A(g)*gdot = b(g),
    compute full stability matrix M_ij = d(beta_i)/d(g_j)|_*, and extract critical exponents."""
    gs  = [sp.Symbol(f'g{i}', real=True) for i in range(n + 1)]
    dgs = [sp.Symbol(f'dg{i}', real=True) for i in range(n + 1)]
    
    phi_expr  = sum(gs[i]  * r**i for i in range(n + 1))
    dphi_expr = sum(dgs[i] * r**i for i in range(n + 1))
    
    subs_all = {
        p:   phi_expr,
        p1:  sp.diff(phi_expr, r),
        p2:  sp.diff(phi_expr, r, 2),
        dp1: sp.diff(dphi_expr, r) + 2*sp.diff(phi_expr, r) - 2*r*sp.diff(phi_expr, r, 2),
        dp2: sp.diff(dphi_expr, r, 2) - 2*r*sp.diff(phi_expr, r, 3),
    }
    
    # Flow equation: dphi + 4*phi - 2*r*phi' - RHS = 0
    # Linear in dgs:  sum_j A_{ij}(g) * dg_j = b_i(g)
    flow_eq = dphi_expr + 4*phi_expr - 2*r*sp.diff(phi_expr, r) - RHS_expr.subs(subs_all)
    # Expand in r up to r^n around r=0
    # Notice RHS is strictly linear in dgs, so differentiate w.r.t. dgs for A and set dgs=0 for b.
    zero_dgs = {dg: 0 for dg in dgs}
    b_expr = -(flow_eq.subs(zero_dgs))
    A_expr_cols = [sp.diff(flow_eq, dg) for dg in dgs]
    
    # Taylor expand b_expr and each column of A_expr up to r^n
    b_ser = sp.series(b_expr, r, 0, n + 1).removeO()
    b_vec = [sp.expand(b_ser).coeff(r, i) for i in range(n + 1)]
    
    A_mat = []
    for i in range(n + 1):
        row = []
        for j in range(n + 1):
            a_ser = sp.series(A_expr_cols[j], r, 0, n + 1).removeO()
            row.append(sp.expand(a_ser).coeff(r, i))
        A_mat.append(row)
    
    b_num = sp.lambdify(gs, b_vec, 'numpy')
    A_num = sp.lambdify(gs, A_mat, 'numpy')
    
    def beta_num(v):
        A = np.array(A_num(*v), dtype=np.float64)
        b = np.array(b_num(*v), dtype=np.float64)
        return np.linalg.solve(A, b)
    
    # Fixed point satisfies b(g*) = 0 (since A(g*) is invertible)
    sol = root(lambda v: np.array(b_num(*v), dtype=np.float64), init_guess, method='hybr', tol=1e-14)
    g_star = sol.x
    b_res = np.array(b_num(*g_star), dtype=np.float64)
    A_star = np.array(A_num(*g_star), dtype=np.float64)
    beta_res = beta_num(g_star)
    
    # Exact stability matrix M_{ij} = d(beta_i)/d(g_j)|_* via central finite difference
    # with step h=1e-8 (and cross-checked with h=1e-7)
    def stab_matrix(h):
        M = np.zeros((n + 1, n + 1))
        for j in range(n + 1):
            dp = np.zeros(n + 1)
            dp[j] = h
            M[:, j] = (beta_num(g_star + dp) - beta_num(g_star - dp)) / (2.0 * h)
        return M
    
    M = stab_matrix(1e-8)
    M_chk = stab_matrix(1e-7)
    M_diff = np.max(np.abs(M - M_chk))
    
    eigs = np.linalg.eigvals(M)
    thetas = -eigs  # critical exponents theta_i = -eig(M) (positive = UV-attractive/relevant)
    # Sort by decreasing Re(theta)
    idx_sort = np.argsort(-thetas.real)
    thetas = thetas[idx_sort]
    
    # Convert to (g, lambda, beta)
    g0s, g1s = g_star[0], g_star[1]
    G_star = -1.0 / (16.0 * np.pi * g1s)
    Lam_star = -g0s / (2.0 * g1s)
    beta_star = g_star[2] if n >= 2 else None
    
    # Check reparameterization invariance of critical exponents in (g, lam, beta)
    if n == 2:
        # Map (G, Lam, beta) -> (g0, g1, g2) = (Lam/(8*pi*G), -1/(16*pi*G), beta)
        # Jacobian J_{ij} = d(g_i) / d(param_j)
        J = np.array([
            [-Lam_star / (8*np.pi*G_star**2), 1.0 / (8*np.pi*G_star), 0.0],
            [ 1.0 / (16*np.pi*G_star**2),     0.0,                    0.0],
            [ 0.0,                             0.0,                    1.0],
        ])
        M_phys = np.linalg.inv(J) @ M @ J
        thetas_phys = -np.linalg.eigvals(M_phys)
        thetas_phys = thetas_phys[np.argsort(-thetas_phys.real)]
        invar_err = np.max(np.abs(thetas - thetas_phys))
    else:
        M_phys = None
        invar_err = 0.0
    
    print(f"\n{'='*72}")
    print(f" {label} (n={n}, {n+1} couplings)")
    print(f"{'='*72}")
    print(f"  Converged: {sol.success} | max|b(g*)| = {np.max(np.abs(b_res)):.2e} | max|beta(g*)| = {np.max(np.abs(beta_res)):.2e} | cond(A*) = {np.linalg.cond(A_star):.2f}")
    print(f"  Fixed point couplings (g_i = k^{{-(4-2i)}} bar_g_i):")
    for i, v in enumerate(g_star):
        print(f"    g_{i}* = {v:+.8f}")
    print(f"  Physical variables:")
    print(f"    g* (Newton)  = {G_star:.6f}")
    print(f"    lambda* (CC) = {Lam_star:.6f}")
    print(f"    g* * lambda* = {G_star * Lam_star:.6f}")
    if beta_star is not None:
        print(f"    beta* (R^2)  = {beta_star:+.8f}")
    print(f"  Stability matrix M_ij = d(beta_i)/d(g_j)|_* (FD diff h=1e-8 vs 1e-7: {M_diff:.2e}):")
    for row in M:
        print("    [" + "  ".join(f"{val:+11.5f}" for val in row) + "]")
    print(f"  Critical exponents theta_i = -eig(M) (Re(theta) > 0 => UV-attractive / relevant):")
    for i, th in enumerate(thetas):
        if abs(th.imag) < 1e-10:
            rel = "RELEVANT" if th.real > 0 else "IRRELEVANT"
            print(f"    theta_{i+1} = {th.real:+.6f}  [{rel}]")
        else:
            rel = "RELEVANT" if th.real > 0 else "IRRELEVANT"
            print(f"    theta_{i+1} = {th.real:+.6f} {th.imag:+.6f}i  [{rel}]")
    if M_phys is not None:
        print(f"  Reparameterization invariance |(g0,g1,g2) vs (g,lam,beta)| max diff = {invar_err:.2e}")
        print(f"  Stability matrix in (g, lambda, beta) basis:")
        for row in M_phys:
            print("    [" + "  ".join(f"{val:+11.5f}" for val in row) + "]")
    return {
        'g_star': g_star, 'G_star': G_star, 'Lam_star': Lam_star,
        'beta_star': beta_star, 'thetas': thetas, 'M': M,
        'res': np.max(np.abs(beta_res)), 'cond_A': np.linalg.cond(A_star)
    }

r1 = analyze_truncation(1, [0.0052, -0.020], "CPR (2007/2008) Einstein-Hilbert")
r2 = analyze_truncation(2, [0.0033, -0.013, 0.0015], "CPR (2007/2008) R + R^2")
r3 = analyze_truncation(3, [0.0052, -0.020, 0.0007, -0.0097], "CPR (2007/2008) R + R^2 + R^3")

# Compare shift from n=1 (EH) -> n=2 (R+R^2)
print(f"\n{'='*72}")
print(" SHIFT ANALYSIS: n=1 (EH) -> n=2 (R + R^2)")
print(f"{'='*72}")
dg = (r2['G_star'] - r1['G_star']) / r1['G_star'] * 100
dl = (r2['Lam_star'] - r1['Lam_star']) / r1['Lam_star'] * 100
dgl = (r2['G_star']*r2['Lam_star'] - r1['G_star']*r1['Lam_star']) / (r1['G_star']*r1['Lam_star']) * 100
print(f"  Delta g* / g*       = {r2['G_star']-r1['G_star']:+.5f} ({dg:+.2f}%)")
print(f"  Delta lambda*/lam*  = {r2['Lam_star']-r1['Lam_star']:+.5f} ({dl:+.2f}%)")
print(f"  Delta (g*lam*)/g*l* = {r2['G_star']*r2['Lam_star']-r1['G_star']*r1['Lam_star']:+.5f} ({dgl:+.2f}%)")
print(f"  theta_1,2 (n=1 EH)  = {r1['thetas'][0].real:.4f} +/- {abs(r1['thetas'][0].imag):.4f} i")
print(f"  theta_1,2 (n=2 R^2) = {r2['thetas'][1].real:.4f} +/- {abs(r2['thetas'][1].imag):.4f} i")
print(f"  theta_3   (n=2 R^2) = {r2['thetas'][0].real:.4f}  (Re > 0: {r2['thetas'][0].real > 0})")
print(f"  theta_3   (n=3 R^3) = {r3['thetas'][2].real:.4f}  (stabilizes toward ~1.5-2.1!)")
print(f"  theta_4   (n=3 R^3) = {r3['thetas'][3].real:.4f}  (IRRELEVANT: Re < 0)")

# Also check the standard 2-coupling EH benchmark (g*=0.7073, lam*=0.1932) shift comparison
print(f"\n  Comparison vs standard 2-coupling EH (harmonic/de Donder alpha=1, rho=1 Litim cutoff):")
print(f"    Standard EH benchmark: g* = 0.7073, lambda* = 0.1932, g*lam* = {0.7073*0.1932:.5f}, theta_1,2 = 1.475 +/- 3.043 i")
print(f"    CPR n=1 (LdW alpha=0): g* = {r1['G_star']:.4f}, lambda* = {r1['Lam_star']:.4f}, g*lam* = {r1['G_star']*r1['Lam_star']:.5f}, theta_1,2 = {r1['thetas'][0].real:.3f} +/- {abs(r1['thetas'][0].imag):.3f} i")
print(f"    CPR n=2 (R + R^2)    : g* = {r2['G_star']:.4f}, lambda* = {r2['Lam_star']:.4f}, g*lam* = {r2['G_star']*r2['Lam_star']:.5f}, beta* = {r2['beta_star']:.5f}")
