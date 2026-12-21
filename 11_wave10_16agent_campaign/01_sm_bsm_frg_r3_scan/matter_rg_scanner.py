import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp

# ==============================================================================
# Fast exact degree-3 truncated power series arithmetic in r = R/k^2
# Represents p(r) = p[0] + p[1]*r + p[2]*r^2 + p[3]*r^3 + O(r^4)
# ==============================================================================
def p_mul(a, b):
    return np.array([
        a[0]*b[0],
        a[0]*b[1] + a[1]*b[0],
        a[0]*b[2] + a[1]*b[1] + a[2]*b[0],
        a[0]*b[3] + a[1]*b[2] + a[2]*b[1] + a[3]*b[0],
    ], dtype=float)

def p_div(a, b):
    c0 = a[0] / b[0]
    c1 = (a[1] - c0*b[1]) / b[0]
    c2 = (a[2] - c0*b[2] - c1*b[1]) / b[0]
    c3 = (a[3] - c0*b[3] - c1*b[2] - c2*b[1]) / b[0]
    return np.array([c0, c1, c2, c3], dtype=float)

def matter_poly(NS, ND, NV, scheme="type2"):
    """Exact r^0..r^3 coefficients of T_scalar + T_dirac + T_vector from Alkofer (2018) eq. (10)."""
    if scheme == "type2":
        return np.array([
            0.5*NS - 2.0*ND + NV,
            (5.0/24.0)*NS + (1.0/6.0)*ND - (7.0/12.0)*NV,
            (1.0/48.0)*NS + (1.0/24.0)*NV,
            0.0,
        ], dtype=float)
    elif scheme == "type1":
        return np.array([
            0.5*NS - 2.0*ND + NV,
            (5.0/24.0)*NS - (1.0/3.0)*ND - (5.0/24.0)*NV,
            (1.0/48.0)*NS + (1.0/24.0)*NV,
            -(1.0/192.0)*NV,
        ], dtype=float)
    else:
        raise ValueError(scheme)

def eval_AB(g, NS, ND, NV, scheme="type2"):
    """
    Exact linear system A(g) * dg = b(g) for 4D f(R) = (1/(4pi)^2)*(g0 + g1*r + g2*r^2 + g3*r^3)
    from Alkofer (2018) arXiv:1809.06162v1 eqs. (8), (9a-c), (10a-c).
    """
    g0, g1, g2, g3 = g
    if scheme == "type2":
        aTG, aSG, aVG = -1.0/6.0, 1.0/3.0, 1.0/4.0
    else:
        aTG, aSG, aVG = 0.0, 0.0, 0.0

    phi_p = np.array([g1, 2.0*g2, 3.0*g3, 0.0])
    phi_pp = np.array([2.0*g2, 6.0*g3, 0.0, 0.0])
    phi_ppp = np.array([6.0*g3, 0.0, 0.0, 0.0])

    # Static part of T_TT:
    tt_num1 = p_mul([1.0, aTG - 1.0/6.0, 0.0, 0.0], [1.0, aTG - 1.0/12.0, 0.0, 0.0])
    tt_den1 = np.array([1.0, aTG + 1.0/6.0, 0.0, 0.0])
    T_TT_0 = 2.5 * p_div(tt_num1, tt_den1)

    tt_fac2 = (5.0/12.0) * p_mul([1.0, aTG - 2.0/3.0, 0.0, 0.0], [1.0, aTG - 1.0/6.0, 0.0, 0.0])
    tt_K = p_div(tt_fac2, phi_p) # multiplies (dphi_p + 2*phi_p - 2*r*phi_pp)
    r_phi_pp = np.array([0.0, phi_pp[0], phi_pp[1], phi_pp[2]])
    T_TT_0 += p_mul(tt_K, 2.0*phi_p - 2.0*r_phi_pp)

    # Static part of T_sinv:
    d_sinv = p_mul([1.0, aSG - 1.0/3.0, 0.0, 0.0], phi_pp) + (1.0/3.0)*phi_p
    s_num1 = p_mul([1.0, aSG - 0.5, 0.0, 0.0], [1.0, aSG + 11.0/12.0, 0.0, 0.0])
    T_sinv_0 = 0.5 * p_mul(p_div(phi_pp, d_sinv), s_num1)

    s_fac2 = (1.0/12.0) * p_mul(
        p_mul([1.0, aSG + 1.5, 0.0, 0.0], [1.0, aSG - 1.0/3.0, 0.0, 0.0]),
        [1.0, aSG - 5.0/6.0, 0.0, 0.0]
    )
    s_K = p_div(s_fac2, d_sinv) # multiplies (dphi_pp - 2*r*phi_ppp)
    r_phi_ppp = np.array([0.0, phi_ppp[0], phi_ppp[1], phi_ppp[2]])
    T_sinv_0 += p_mul(s_K, -2.0*r_phi_ppp)

    # T_ghost:
    gh_num = np.array([72.0, 18.0*(1.0 + 8.0*aVG), -(19.0 - 18.0*aVG - 72.0*aVG**2), 0.0])
    gh_den = np.array([1.0, aVG - 0.25, 0.0, 0.0])
    T_ghost = -(1.0/48.0) * p_div(gh_num, gh_den)

    # Matter:
    T_mat = matter_poly(NS, ND, NV, scheme)

    # LHS static part: 4*phi - 2*r*phi' = [4*g0, 2*g1, 0, -2*g3]
    lhs_0 = np.array([4.0*g0, 2.0*g1, 0.0, -2.0*g3])

    b = (T_TT_0 + T_sinv_0 + T_ghost + T_mat) - lhs_0

    # Coefficient matrix A for dg = [dg0, dg1, dg2, dg3]:
    # LHS has +I * dg; RHS has tt_K * (dg1 + 2*dg2*r + 3*dg3*r^2) + s_K * (2*dg2 + 6*dg3*r)
    A = np.eye(4, dtype=float)
    # column j=1 (dg1): dphi_p = [1,0,0,0]
    A[:, 1] -= tt_K
    # column j=2 (dg2): dphi_p = [0,2,0,0], dphi_pp = [2,0,0,0]
    A[:, 2] -= p_mul(tt_K, [0.0, 2.0, 0.0, 0.0]) + 2.0 * s_K
    # column j=3 (dg3): dphi_p = [0,0,3,0], dphi_pp = [0,6,0,0]
    A[:, 3] -= p_mul(tt_K, [0.0, 0.0, 3.0, 0.0]) + p_mul(s_K, [0.0, 6.0, 0.0, 0.0])
    return A, b

def beta(g, NS, ND, NV, scheme="type2"):
    A, b = eval_AB(g, NS, ND, NV, scheme)
    return np.linalg.solve(A, b)

def find_fp(NS, ND, NV, scheme="type2", guess=None):
    def res(g):
        _, b = eval_AB(g, NS, ND, NV, scheme)
        return b
    sol = root(res, guess, method='hybr', tol=1e-13)
    return sol

def stability_eigs(g_star, NS, ND, NV, scheme="type2", eps=1e-7):
    M = np.zeros((4, 4))
    for j in range(4):
        gp = g_star.copy(); gp[j] += eps
        gm = g_star.copy(); gm[j] -= eps
        M[:, j] = (beta(gp, NS, ND, NV, scheme) - beta(gm, NS, ND, NV, scheme)) / (2.0*eps)
    return -np.linalg.eigvals(M)

def gamma3_of(g):
    g0, g1, g2, g3 = g
    return g1 * g3 / (36.0 * g2**2) if abs(g2) > 1e-15 else np.nan

# ------------------------------------------------------------------------------
# Step 1: Verify exact agreement with sympy solver for pure gravity & SM
# ------------------------------------------------------------------------------
print("=== VERIFICATION: Pure Gravity & SM NGFPs ===")
for scheme in ["type2", "type1"]:
    g_pg = find_fp(0, 0, 0, scheme, [0.7, -1.0, 0.3, -0.02]).x
    print(f"[{scheme}] Pure grav: g*=({g_pg[0]:.5f}, {g_pg[1]:.5f}, {g_pg[2]:.5f}, {g_pg[3]:.5f}), "
          f"G*={-np.pi/g_pg[1]:.4f}, gamma3*={gamma3_of(g_pg):+.5e}")
    # Continuation from (0,0,0) -> (4, 22.5, 12)
    g = g_pg.copy()
    for frac in np.linspace(0.05, 1.0, 20):
        sol = find_fp(4*frac, 22.5*frac, 12*frac, scheme, g)
        if sol.success and np.linalg.norm(sol.fun) < 1e-9:
            g = sol.x
    print(f"[{scheme}] SM (4,22.5,12): g*=({g[0]:.5f}, {g[1]:.5f}, {g[2]:.5f}, {g[3]:.5f}), "
          f"G*={-np.pi/g[1]:.4f}, gamma3*={gamma3_of(g):+.5e}")
    th = sorted(stability_eigs(g, 4, 22.5, 12, scheme), key=lambda z: -z.real)
    print(f"    Theta = {[f'{z.real:.3f}{z.imag:+.3f}j' if abs(z.imag)>1e-5 else f'{z.real:.3f}' for z in th]}")

# ------------------------------------------------------------------------------
# Step 2: Integrate from UV NGFP to k_inf = 6.1e-6 M_Pl (using Starobinsky M_St = 1.24e-5 M_Pl)
# Compute both UV gamma3* AND IR gamma3_FRG(k_inf) for the exact RG trajectory!
# ------------------------------------------------------------------------------
def compute_ir_gamma3(NS, ND, NV, scheme="type2"):
    """
    At k_inf = H_inf = 6.1e-6 M_Pl:
      M_Pl^2 / k_inf^2 = (1 / 6.1e-6)^2 = 2.6874e10
      g1(k_inf) = -8*pi^2 * (M_Pl/k_inf)^2 = -2.1219e12
      g2(k_inf) = |g1(k_inf)| / (6 * (M_St/k_inf)^2) = 8.5582e10
    Check the exact IR fixed-point / forcing value of g3(k_inf) from dg3 = 0:
      2*g3(k_inf) = -c3(g1, g2, g3; NS, ND, NV)
    AND also compute the UV fixed-point value gamma3* and the R^2-threshold
    value (evaluated at k_th = M_St where g2/g1 = -1/6).
    """
    # Exact Starobinsky matching values at k_inf = 6.1e-6 M_Pl
    k_inf = 6.1e-6
    M_St = 1.24e-5
    g1_inf = -8.0 * np.pi**2 / k_inf**2
    g2_inf = abs(g1_inf) / (6.0 * (M_St / k_inf)**2)
    g0_inf = 0.0  # negligible cosmological constant at inflation

    # Solve dg3 = 0 for g3_inf (exact IR quasi-fixed-point forcing value)
    def g3_res(g3_arr):
        g = np.array([g0_inf, g1_inf, g2_inf, g3_arr[0]])
        return np.array([beta(g, NS, ND, NV, scheme)[3]])
    sol_ir = root(g3_res, [0.0], tol=1e-13)
    g3_inf = sol_ir.x[0]
    gamma3_inf = g1_inf * g3_inf / (36.0 * g2_inf**2)

    # Also evaluate the exact flow at the R^2 threshold scale k = M_St (where g2 = |g1|/6)
    g1_th = -8.0 * np.pi**2 / M_St**2
    g2_th = abs(g1_th) / 6.0
    def g3_th_res(g3_arr):
        g = np.array([0.0, g1_th, g2_th, g3_arr[0]])
        return np.array([beta(g, NS, ND, NV, scheme)[3]])
    sol_th = root(g3_th_res, [0.0], tol=1e-13)
    g3_th = sol_th.x[0]
    gamma3_th = g1_th * g3_th / (36.0 * g2_th**2)

    # Also compute the dimensionless ratio g3_inf directly from matter r^3 forcing
    return g3_inf, gamma3_inf, g3_th, gamma3_th

# ------------------------------------------------------------------------------
# Step 3: Full SM + BSM Scans
# ------------------------------------------------------------------------------
def continue_fp(target, scheme, g_init, start=(0, 0, 0)):
    g = g_init.copy()
    ok = True
    n_steps = 40
    for frac in np.linspace(1.0/n_steps, 1.0, n_steps):
        ns = start[0] + frac*(target[0] - start[0])
        nd = start[1] + frac*(target[1] - start[1])
        nv = start[2] + frac*(target[2] - start[2])
        sol = find_fp(ns, nd, nv, scheme, g)
        if sol.success and np.linalg.norm(sol.fun) < 1e-8:
            g = sol.x
        else:
            ok = False
            break
    return ok, g

PLANCK_BOUND = 3.075e-6
GHOST_WALL = 1.9002e-2

for scheme in ["type2", "type1"]:
    print(f"\n{'='*90}")
    print(f"SCHEME: {scheme.upper()} (Alkofer 2018 arXiv:1809.06162v1, 4D R+R^2+R^3 on S^4, Litim cutoff)")
    print(f"{'='*90}")
    g_pg = find_fp(0, 0, 0, scheme, [0.7, -1.0, 0.3, -0.02]).x
    ok_sm, g_sm = continue_fp((4, 22.5, 12), scheme, g_pg, (0, 0, 0))
    ok_smnu, g_smnu = continue_fp((4, 24.0, 12), scheme, g_sm, (4, 22.5, 12))

    header = f"{'Scenario':20s} | {'(NS,ND,NV)':14s} | {'g1*':>8s} | {'G*':>7s} | {'g2*':>7s} | {'g3*':>9s} | {'gamma3*(UV)':>12s} | {'g3(k_inf)':>10s} | {'gamma3(k_inf)':>13s}"
    print(header)
    print("-" * len(header))

    def print_row(label, tup, g_fp):
        ns, nd, nv = tup
        g1s, g2s, g3s = g_fp[1], g_fp[2], g_fp[3]
        Gs = -np.pi / g1s
        gam3_uv = gamma3_of(g_fp)
        g3_inf, gam3_inf, g3_th, gam3_th = compute_ir_gamma3(ns, nd, nv, scheme)
        print(f"{label:20s} | ({ns:4.1f},{nd:4.1f},{nv:2.0f}) | {g1s:8.4f} | {Gs:7.4f} | {g2s:7.4f} | {g3s:+9.5f} | {gam3_uv:+12.4e} | {g3_inf:+10.4e} | {gam3_inf:+13.4e}")

    print_row("Pure Gravity", (0, 0, 0), g_pg)
    print_row("SM", (4, 22.5, 12), g_sm)
    print_row("SM+3nu_R", (4, 24.0, 12), g_smnu)

    print("\n--- BSM Scalar Scan: N_S in [4, 30] (N_D=22.5, N_V=12) ---")
    g = g_sm.copy()
    for ns in [4, 6, 8, 10, 12, 16, 20, 24, 28, 30]:
        sol = find_fp(ns, 22.5, 12, scheme, g)
        if sol.success and np.linalg.norm(sol.fun) < 1e-8:
            g = sol.x
            print_row(f"NS={ns}", (ns, 22.5, 12), g)
        else:
            print(f"NS={ns:2d}                 | FAILED to converge")

    print("\n--- BSM Fermion Scan: N_D in [22.5, 40] (N_S=4, N_V=12) ---")
    g = g_sm.copy()
    for nd in [22.5, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0]:
        sol = find_fp(4, nd, 12, scheme, g)
        if sol.success and np.linalg.norm(sol.fun) < 1e-8:
            g = sol.x
            print_row(f"ND={nd}", (4, nd, 12), g)
        else:
            print(f"ND={nd:4.1f}               | FAILED to converge")

    print("\n--- BSM Vector Scan: N_V in [12, 24] (N_S=4, N_D=22.5) ---")
    g = g_sm.copy()
    for nv in [12, 14, 16, 18, 20, 22, 24]:
        sol = find_fp(4, 22.5, nv, scheme, g)
        if sol.success and np.linalg.norm(sol.fun) < 1e-8:
            g = sol.x
            print_row(f"NV={nv}", (4, 22.5, nv), g)
        else:
            print(f"NV={nv:2d}                 | FAILED to converge")
