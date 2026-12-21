import numpy as np
import sympy as sp
from scipy.optimize import least_squares
import solve_nonpoly_fr_fde as m

# ------------------------------------------------------------------------------
# 1. Verify OPV Type-II g4 sign & c3/c4/c5 exact formula
# ------------------------------------------------------------------------------
print("=== 1. CHECK OPV TYPE-II (alpha=-1/6, beta=1/3, gamma=1/4) ===")
p_t2 = m.make_fde_params(-1/6, 1/3, 1/4, 0, 0.0, 0, "Type-II")
gs_t2, rn_t2, th_t2 = m.solve_polynomial_fp(p_t2, N=8, g_init=[0.00426, -0.00702, 0.00280])
print("Our N=8 g0..g8:")
for i, v in enumerate(gs_t2):
    print(f"  g{i} = {v:+.6e}")
print("Residual of OPV's printed g4 = -1.31e-5 vs our g4 = +1.31e-5:")
gs_test = gs_t2.copy(); gs_test[4] = -1.311873e-5
r_grid = np.array([1e-3, 1e-2, 0.05, 0.1])
def eval_p(gs, r): return sum(gs[k]*r**k for k in range(len(gs)))
def eval_pd(gs, r, d):
    out = 0.0
    for k in range(d, len(gs)):
        c = gs[k]
        for j in range(d): c *= (k-j)
        out += c * r**(k-d)
    return out
for rg in r_grid:
    res_ours = m.fde_residual(rg, eval_p(gs_t2, rg), eval_pd(gs_t2, rg, 1), eval_pd(gs_t2, rg, 2), eval_pd(gs_t2, rg, 3), p_t2)
    res_neg  = m.fde_residual(rg, eval_p(gs_test, rg), eval_pd(gs_test, rg, 1), eval_pd(gs_test, rg, 2), eval_pd(gs_test, rg, 3), p_t2)
    print(f"  r={rg:5.3f}: |res(g4=+1.31e-5)| = {abs(res_ours):.3e}, |res(g4=-1.31e-5)| = {abs(res_neg):.3e}")

# ------------------------------------------------------------------------------
# 2. Check Cleared-Denominator Chebyshev Collocation on r in [0, 20]
#    (removes artificial 1/0 blow-ups at fixed singularities)
# ------------------------------------------------------------------------------
print("\n=== 2. CLEARED-DENOMINATOR CHEBYSHEV COLLOCATION ON r in [0, 20] ===")
def cleared_residual(r, phi, d1, d2, d3, p):
    c1 = m.eval_poly(p["c1"], r)
    c2 = m.eval_poly(p["c2"], r)
    c3 = m.eval_poly(p["c3"], r)
    c4 = m.eval_poly(p["c4"], r)
    c5 = m.eval_poly(p["c5"], r)
    a, b, g = p["alpha"], p["beta"], p["gamma"]

    D2 = d1 * (6.0 + (6.0*a + 1.0)*r)
    D0 = d2 * (3.0 + (3.0*b - 1.0)*r) + d1
    D1 = 4.0 + (4.0*g - 1.0)*r

    N2 = -2.0*r*c1*d2 + c2*d1
    N0 = -2.0*r*c3*d3 + c4*d2
    M = m.eval_matter(p, r)

    # (-4 phi + 2 r d1 + pref*M) * D2 * D0 * D1 + pref*(N2*D0*D1 + N0*D2*D1 - c5*D2*D0) = 0
    return ((-4.0*phi + 2.0*r*d1 + p["pref"]*M) * D2 * D0 * D1
            + p["pref"] * (N2*D0*D1 + N0*D2*D1 - c5*D2*D0))

def solve_cleared_cheb(p, gs_init, n_pts=35, r_max=20.0):
    r_nodes, D1 = m.cheb_diff_matrix(n_pts, 0.0, r_max)
    D2 = D1 @ D1
    D3 = D2 @ D1
    # Start from quadratic asymptotic ansatz anchored at r=0 Taylor (g0, g1, g2)
    phi_guess = gs_init[0] + gs_init[1]*r_nodes + gs_init[2]*r_nodes**2
    # Scale by (1 + r^2)^(-2) so residual is O(1) across [0, 20]
    wt = 1.0 / (1.0 + (r_nodes/2.0)**4)
    def res_vec(phi):
        d1 = D1 @ phi; d2 = D2 @ phi; d3 = D3 @ phi
        return np.array([cleared_residual(r_nodes[i], phi[i], d1[i], d2[i], d3[i], p) * wt[i]
                         for i in range(n_pts)])
    r0 = res_vec(phi_guess)
    sol = least_squares(res_vec, phi_guess, method='trf', xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
    rf = res_vec(sol.x)
    # Check normalized relative residual at representative points
    d1 = D1 @ sol.x; d2 = D2 @ sol.x; d3 = D3 @ sol.x
    raw_res = []
    for r_t in [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]:
        idx = np.argmin(np.abs(r_nodes - r_t))
        rr = abs(m.fde_residual(r_nodes[idx], sol.x[idx], d1[idx], d2[idx], d3[idx], p))
        scale = max(abs(4.0*sol.x[idx]), 1e-6)
        raw_res.append((r_nodes[idx], rr, rr/scale, sol.x[idx]/(r_nodes[idx]**2 + 1e-30)))
    return r_nodes, sol.x, np.max(np.abs(r0)), np.max(np.abs(rf)), raw_res

# Run for Type-II (no extra pole at r=4!) and Type-I
cases = [
    ("Pure Gravity Type-I",  0.0,  0.0, 0.0, 0,  0.0,  0, "Type-II", [0.00482, -0.00463, 0.00131]),
    ("Pure Gravity Type-II", -1/6, 1/3, 1/4, 0,  0.0,  0, "Type-II", [0.00426, -0.00702, 0.00280]),
    ("SM Matter Type-I",     0.0,  0.0, 0.0, 4, 22.5, 12, "Type-I",  [0.00482, -0.00463, 0.00131]),
    ("SM Matter Type-II",    -1/6, 1/3, 1/4, 4, 22.5, 12, "Type-II", [0.00426, -0.00702, 0.00280]),
]

for name, a, b, g, ns, nd, nv, ms, gseed in cases:
    p = m.make_fde_params(a, b, g, ns, nd, nv, ms)
    gs, _, _ = m.solve_polynomial_fp(p, N=10, g_init=gseed)
    rn, phi_s, r0m, rfm, rpts = solve_cleared_cheb(p, gs, n_pts=35, r_max=20.0)
    print(f"\n[{name}] Cleared-denom Cheb (n=35, r in [0,20]):")
    print(f"  weighted |res|_init = {r0m:.3e} -> |res|_final = {rfm:.3e}")
    print(f"  Pointwise raw FDE residual & A(r)=phi(r)/r^2:")
    for r_val, rr, rel, Ar in rpts:
        print(f"    r={r_val:6.3f}: |raw_res|={rr:.2e}, rel={rel:.2e}, phi/r^2={Ar:+.5e}")

# ------------------------------------------------------------------------------
# 3. Audit #rel Bifurcation Across OPV (2015) Table 1 Special Parameter Points
#    & Continuous Check (Type-I #rel=2 vs #rel=3 vs #rel=4)
# ------------------------------------------------------------------------------
print("\n=== 3. #rel BIFURCATION AUDIT (OPV 2015 TABLE 1 & TYPE-I/II) ===")
opv_table1 = [
    ("Group1-a", -0.593, -0.0735, -0.177,  0.00728, -0.00842, 0.00171),
    ("Group1-f", -0.173, -0.00298, 0.244,  0.00453, -0.00834, 0.00270),
    ("Group2-a", -0.146, -64.973,  0.250,  0.00290, -0.0107,  0.0000006),
    ("Group3-a",  0.109, -3.564,   0.526,  0.00284, -0.00783, 0.000094),
    ("Group3-b",  0.377, -1.305,   0.794,  0.00257, -0.00437, 0.000214),
]
for label, a, b, g, g0, g1, g2 in opv_table1:
    p = m.make_fde_params(a, b, g, 0, 0.0, 0, "Type-II")
    gs, rnorm, thetas = m.solve_polynomial_fp(p, N=8, g_init=[g0, g1, g2])
    n_rel = sum(1 for th in thetas if th.real > 0)
    th_str = ", ".join([f"{t.real:.2f}" if abs(t.imag)<1e-3 else f"{t.real:.2f}{'+' if t.imag>=0 else ''}{t.imag:.2f}j" for t in thetas[:5]])
    print(f"  {label:10s} (a={a:+.3f}, b={b:+.4f}, g={g:+.3f}): |res|={rnorm:.1e}, #rel={n_rel}, top5=[{th_str}]")

# Also check large-r asymptotic equation A*r^2 + a1*r + a0
print("\n=== 4. LARGE-r ASYMPTOTIC QUADRATIC COEFFICIENT ANALYSIS ===")
print("For varphi(r) ~ A_inf * r^2 as r -> inf:")
print("  Canonical term: -4 phi + 2 r phi' = (-4 + 4) A_inf r^2 = 0 (exact cancellation!)")
print("  Quantum RHS at r -> inf is O(r^2) only if T2, T0, T1, M are O(r^2):")
for name, a, b, g, ns, nd, nv, ms, gseed in cases:
    p = m.make_fde_params(a, b, g, ns, nd, nv, ms)
    # Leading r^2 coeff of quantum RHS for phi ~ A r^2 (d1 ~ 2Ar, d2 ~ 2A, d3 ~ 0):
    # T2 ~ (-2r * c1_3 r^3 * 2A + c2_3 r^3 * 2Ar) / (2Ar * (6a+1) r) = (c2_3 - 2 c1_3) / (6a+1) * r^2  [note: c2_3 = 2 c1_3 identically!]
    c1_3, c2_3 = p["c1"][-1], p["c2"][-1]
    c3_3, c4_2 = p["c3"][-1], p["c4"][-1]
    c5_2 = p["c5"][-1]
    print(f"  {name:22s}: c2_3 - 2*c1_3 = {c2_3 - 2*c1_3:.2e} (exact 0 => T2=O(r)), c3_3={c3_3:.5f}, c4_2={c4_2:.5f}, c5_2={c5_2:.5f}")
    if abs(3*b - 1) > 1e-8:
        T0_r2 = c4_2 / (3*b - 1)
    else:
        T0_r2 = np.inf
    if abs(4*g - 1) > 1e-8:
        T1_r2 = -c5_2 / (4*g - 1)
    else:
        T1_r2 = np.inf
    M_r2 = p["m_data"][-1] if p["m_type"] == "poly" else p["m_data"][0][-1]
    print(f"    -> Asymptotic r^2 balance: beta!=1/3 gives T0~{T0_r2:+.4f} r^2, T1~{T1_r2:+.4f} r^2, M~{M_r2:+.4f} r^2")
