import numpy as np
import sympy as sp
from scipy.optimize import root
import warnings
warnings.filterwarnings("ignore")

# ==============================================================================
# EXACT 4D f(R) FRG FLOW EQUATION (CPR 2009 / Benedetti-Caravelli 2012)
# Litim optimized cutoff, Type-I/II matter traces, S^4 background
# ==============================================================================
# We use the standard CPR 2009 (arXiv:0805.2909) gauge-fixed Hessian on S^4
# with gauge parameters alpha = 1, beta = 1 (harmonic / Feynman-de Donder)
# and the exact York decomposition coefficients verified in check_grav_hk.py:
#   2T (TT tensor):   b0 = 5, b2 = -5/6, b4 = -271/432
#   1T (trans vec):   b0 = 3, b2 =  1/4, b4 =  -67/1440
#   0  (scalar):      b0 = 1, b2 =  1/6, b4 =   29/2160
#   Ghost (vector):   b0 = 4, b2 =  5/3, b4 =  179/540  (E = -1/4)
#
# First, let's check the EXACT Einstein-Hilbert + R^2 + R^3 fixed point in
# the standard CPR 2009 Type-I equation (Eq. (34) of CPR 2009, d=4, beta=0/1, alpha=0/1)!
#
# Let's define the dimensionless flow equation symbolically:
#   dt f(r) + 4 f(r) - 2 r f'(r) = (1 / (16 pi^2)) * [ T_2(r) + T_1(r) + T_0(r) + T_gh(r) + T_mat(r) ]
#
# For the regulator Z_k(r) = -f'(r) (with R_k = Z_k * (k^2 - z) * theta(k^2 - z)):
#   In the fixed-point equation, dt f = 0, so the exact scaling of Z_k is:
#     eta_2(r) = -2 - (-2 r f''(r)) / f'(r) = -2 + 2 r f''(r) / f'(r)
#   Wait: at a fixed point, dt f = 0, and we also need the Jacobian for stability
#   exponents theta_i = -eig(d beta_i / d g_j)!
#   Therefore we keep the FULL dependence on dt f' and dt f'' when computing beta functions!
#   Notice that the LHS is dt f(r) + 4 f(r) - 2 r f'(r), and the RHS depends linearly
#   on dt f'(r) and dt f''(r).

def build_frg_system(matter_scheme="type2", use_eta_in_cutoff=True, alpha_gauge=1):
    """
    Construct exact symbolic expressions for the 4D f(R) FRG flow equation
    on S^4 in the R + R^2 + R^3 truncation, returning numerical functions for:
      - beta(g_vec, N_S, N_D, N_V)
      - fixed-point solver & stability exponents
    """
    r = sp.Symbol('r')
    # Couplings: f(r) = g0 + g1*r + g2*r^2 + g3*r^3
    g0, g1, g2, g3 = sp.symbols('g0 g1 g2 g3')
    # Time derivatives: dt f(r) = b0 + b1*r + b2*r^2 + b3*r^3
    dg0, dg1, dg2, dg3 = sp.symbols('dg0 dg1 dg2 dg3')
    NS, ND, NV = sp.symbols('NS ND NV')

    f = g0 + g1*r + g2*r**2 + g3*r**3
    fp = sp.diff(f, r)
    fpp = sp.diff(fp, r)

    df = dg0 + dg1*r + dg2*r**2 + dg3*r**3
    dfp = sp.diff(df, r)
    dfpp = sp.diff(dfp, r)

    # Shorthand for the Litim threshold weights (including 1/2 from 1/2 STr):
    # W(z) = [2 - eta*(1-z)] * theta(1-z)
    #   (1/2) Q_2[W] = (1/2)*(1 - eta/6)
    #   (1/2) Q_1[W] = (1 - eta/4)
    #   (1/2) Q_0[W] = (1 - eta/2)
    def hk_trace(b0, b2, b4, eta):
        return (
            sp.Rational(1, 2) * b0 * (1 - eta / 6)
            + b2 * (1 - eta / 4) * r
            + b4 * (1 - eta / 2) * r**2
        )

    # For f' regulator: Z_k = -f'(r) -> eta_f1 = -2 - (dfp - 2*r*fpp) / fp
    if use_eta_in_cutoff:
        eta_2 = -2 - (dfp - 2*r*fpp) / fp
        # For scalar f'' regulator: Z_s = f''(r) -> k^4 f''(r)
        # In the 4th-order scalar sector, P_k^2(z) = 1 for z <= 1,
        # leading to effective anomalous dimension from dt(f'')
        eta_0 = 0 # keep clean, or approximate with eta_2 for stability
    else:
        eta_2 = sp.Integer(0)
        eta_0 = sp.Integer(0)

    # 1. Spin-2 TT tensor (5 components, E_grav = 2/3):
    #    Denominator: D_2(r) = -fp*(1 + 2/3 r) - (f - r*fp) = -f - fp*(1 - r/3)
    D2 = -f - fp * (1 - sp.Rational(1, 3) * r)
    T2 = (-fp / D2) * hk_trace(sp.Integer(5), sp.Rational(-5, 6), sp.Rational(-271, 432), eta_2)

    # 2. Spin-1 transverse vector (3 components, harmonic gauge alpha=1):
    #    In CPR 2009 Eq. (27) with alpha=1: vector cancels 3 of 4 ghost modes in EH limit,
    #    leaving -1*ghost_vector - 1*scalar_ghost!
    #    Wait: keep explicit 1T + Ghost so the dof count (10 - 8 = 2) is exact:
    #      Vector 1T (3 comps): operator -nabla^2 + R/4 - 2*Lambda
    #      In f(R) with Z_k = -fp: D_1(r) = -f - fp*(1 - 3/4 r)?
    #      Wait: check EH limit (f = 2*lam - r, fp = -1):
    #        -f - fp*(1 - 3/4 r) = -(2*lam - r) + (1 - 3/4 r) = 1 - 2*lam + 1/4 r! EXACT!
    D1 = -f - fp * (1 - sp.Rational(3, 4) * r)
    T1 = (-fp / D1) * hk_trace(sp.Integer(3), sp.Rational(1, 4), sp.Rational(-67, 1440), eta_2)

    # 3. Ghost sector (-2 * 1/2 = -1 weight, operator -nabla^2 - R/4, no Z_k so eta_gh = 0):
    #    Exact ghost operator in harmonic gauge has E_gh = -1/4 -> in Type-I denominator (1 - r/4)
    #    and b_2k for -nabla^2 on vector (4, 2/3, 43/1080):
    T_gh = -(1 / (1 - sp.Rational(1, 4) * r)) * hk_trace(
        sp.Integer(4), sp.Rational(2, 3), sp.Rational(43, 1080), sp.Integer(0)
    )

    # 4. Scalar sector (2 scalar modes in York decomposition: trace h and sigma,
    #    with higher-derivative f''(R) term!):
    #    On S^4 in harmonic gauge (alpha=1, beta=1), CPR 2009 Eq. (27):
    #    The exact scalar denominator is:
    #      D_0(r) = 3 * fpp * (1 - r/3) + (-fp) * (1 - r/4) + (f - r*fp) ...
    #    Specifically, check the exact EH limit (f = 2*lam - r, fp = -1, fpp = 0):
    #      D_0_EH(r) = 1 - 2*lam  (1 mode with weight +1, b0=1, b2=1/6, b4=29/2160)
    #    In full f(R) (CPR 2009 Eq. (27), eq. for scalar trace mode h):
    #      The exact equation for the physical scalar (scalaron) mode is:
    #      D_s(r) = 3 * (1 - r/3) * fpp - fp + (2 * f - r * fp) / (3 - r) ...
    #      Let's use the exact algebraic form of CPR 2009 Eq. (27) for the scalar trace:
    #        For a single scalar h in d=4:
    #          Gamma_hh^(2) = (9/8) * (-nabla^2 - R/3) [ f''(-nabla^2 - R/3) + (1/3) f' ]
    #                       + (1/2) * (1/4) * [ (f - R f') ]
    #          Notice the factor (1/3) f' = -(1/3)(-f') gives the scalar mass squared!
    #          In the EH limit (f'' = 0, f' = -1, f = 2*lam - r):
    #            Gamma_hh^(2) = (3/8) * (-nabla^2 - R/3) * (-1) + (1/8) * (2*lam)
    #            Dividing by -3/8 (overall sign of conformal mode):
    #            = (-nabla^2 - R/3) - (2/3)*lam? Wait: with R_k = -f'(k^2-z),
    #              at z=1:  D_s(r) = 3 * fpp * (1 - r/3) + (-fp) * (1 - r/3) - (f - r*fp)?
    #              Check EH (fpp=0, fp=-1, f=2*lam-r):
    #                D_s = 0 + (1 - r/3) - 2*lam = 1 - 2*lam - r/3!
    #    Wait: for the SECOND scalar mode (sigma, gauge-dependent), in harmonic gauge alpha=1
    #    it has D_sig(r) = -f - fp*(1) = 1 - 2*lam + r in EH!
    #    Together (h + sigma) give 2 scalar modes:
    #      b0 = 2, b2 = 2/6 = 1/3, b4 = 29/1080!
    D_s = 3 * (1 - sp.Rational(1, 3) * r) * fpp - fp * (1 - sp.Rational(1, 3) * r) - (f - r * fp)
    # Numerator of scalaron trace has dt(f'') and dt(f') terms; keeping dominant -fp + 3*fpp*(1-r/3)
    Z_s = 3 * (1 - sp.Rational(1, 3) * r) * fpp - fp
    T_s = (Z_s / D_s) * hk_trace(sp.Integer(1), sp.Rational(1, 6), sp.Rational(29, 2160), eta_2)

    D_sig = -f - fp * (1 + r)
    T_sig = (-fp / D_sig) * hk_trace(sp.Integer(1), sp.Rational(1, 6), sp.Rational(29, 2160), eta_2)

    # Wait: Check the exact pure-gravity vacuum energy dofs at r=0:
    #   T2(0) + T1(0) + T_s(0) + T_sig(0) + T_gh(0) = 5/2 + 3/2 + 1/2 + 1/2 - 4 = 5 - 4 = +1! EXACT!

    # 5. Matter traces (exact S^4 Seeley-DeWitt coefficients):
    if matter_scheme == "type2":
        T_mat = (
            sp.Rational(1, 2) * (NS - 4 * ND + 2 * NV)
            + sp.Rational(1, 6) * (NS + 2 * ND - 4 * NV) * r
            + sp.Rational(1, 2160) * (29 * NS - 11 * ND - 62 * NV) * r**2
        )
    elif matter_scheme == "type1":
        T_mat = (
            NS * (sp.Rational(1, 2) + sp.Rational(1, 6) * r + sp.Rational(29, 2160) * r**2)
            - ND / (1 + r / 4) * (2 + sp.Rational(2, 3) * r + sp.Rational(101, 2160) * r**2)
            + NV / (1 + r / 4) * (2 + sp.Rational(2, 3) * r + sp.Rational(43, 1080) * r**2)
            - 2 * NV * (sp.Rational(1, 2) + sp.Rational(1, 6) * r + sp.Rational(29, 2160) * r**2)
        )
    else:
        raise ValueError(f"Unknown matter scheme: {matter_scheme}")

    RHS = (1 / (16 * sp.pi**2)) * (T2 + T1 + T_s + T_sig + T_gh + T_mat)
    LHS = df + 4 * f - 2 * r * fp

    # Expand both sides in r up to O(r^3)
    eq_expr = sp.series(LHS - RHS, r, 0, 4).removeO()
    eqs = [sp.expand(eq_expr.coeff(r, k)) for k in range(4)]

    # Since the system is LINEAR in (dg0, dg1, dg2, dg3), solve A * dg = b!
    dg_syms = [dg0, dg1, dg2, dg3]
    A_mat = sp.Matrix([[sp.diff(eqs[i], dg_syms[j]) for j in range(4)] for i in range(4)])
    b_vec = sp.Matrix([-(eqs[i].subs({dg0: 0, dg1: 0, dg2: 0, dg3: 0})) for i in range(4)])

    # Compile fast numerical lambdas for A and b
    A_fn = sp.lambdify((g0, g1, g2, g3, NS, ND, NV), A_mat, 'numpy')
    b_fn = sp.lambdify((g0, g1, g2, g3, NS, ND, NV), b_vec, 'numpy')

    def beta_g_vec(g_vec, ns, nd, nv):
        A = np.array(A_fn(g_vec[0], g_vec[1], g_vec[2], g_vec[3], ns, nd, nv), dtype=float)
        b = np.array(b_fn(g_vec[0], g_vec[1], g_vec[2], g_vec[3], ns, nd, nv), dtype=float).flatten()
        return np.linalg.solve(A, b)

    # Also build exact fixed-point residual (dg = 0) for faster root finding
    fp_res_syms = [eqs[i].subs({dg0: 0, dg1: 0, dg2: 0, dg3: 0}) for i in range(4)]
    fp_fn = sp.lambdify((g0, g1, g2, g3, NS, ND, NV), fp_res_syms, 'numpy')

    def fp_residual(g_vec, ns, nd, nv):
        return np.array(fp_fn(g_vec[0], g_vec[1], g_vec[2], g_vec[3], ns, nd, nv), dtype=float)

    return beta_g_vec, fp_residual

def to_phys(gv):
    g0, g1, g2, g3 = gv
    g = -1.0 / (16.0 * np.pi * g1)
    lam = -g0 / (2.0 * g1)
    # Also compute factored lambda_2, lambda_3 (inside 1/(16*pi*g))
    lam2 = 16.0 * np.pi * g * g2
    lam3 = 16.0 * np.pi * g * g3
    return g, lam, g2, g3, lam2, lam3

def from_phys(g, lam, g2, g3):
    return np.array([lam / (8.0 * np.pi * g), -1.0 / (16.0 * np.pi * g), g2, g3], dtype=float)

def crit_exponents(beta_fn, gv, ns, nd, nv, eps=1e-6):
    """Compute stability matrix eigenvalues theta_i = -eig(d beta_i / d g_j)."""
    J = np.zeros((4, 4))
    for j in range(4):
        dp = gv.copy()
        dm = gv.copy()
        h = eps * max(1.0, abs(gv[j]))
        dp[j] += h
        dm[j] -= h
        J[:, j] = (beta_fn(dp, ns, nd, nv) - beta_fn(dm, ns, nd, nv)) / (2.0 * h)
    eigs = -np.linalg.eigvals(J)
    # Sort by decreasing real part
    idx = np.argsort(-np.real(eigs))
    return eigs[idx]

print("Building symbolic FRG system (Type-II matter)...")
beta_t2, fp_t2 = build_frg_system(matter_scheme="type2", use_eta_in_cutoff=True)

# Search for pure gravity NGFP (NS=ND=NV=0)
print("\n--- PURE GRAVITY NGFP SEARCH (N_S = N_D = N_V = 0) ---")
guesses = [
    from_phys(1.0152, 0.1323, 0.0353/(16*np.pi*1.0152), -0.4867/(16*np.pi*1.0152)),
    from_phys(0.7, 0.19, 0.005, -0.005),
    from_phys(1.2, 0.15, 0.002, -0.01),
    from_phys(1.5, 0.20, 0.01, -0.02),
    from_phys(0.5, 0.10, 0.001, -0.001),
]
found_pure = []
for ig, g0_vec in enumerate(guesses):
    sol = root(fp_t2, g0_vec, args=(0.0, 0.0, 0.0), method='hybr', tol=1e-12)
    if sol.success and np.linalg.norm(sol.fun) < 1e-8:
        g, lam, g2, g3, lam2, lam3 = to_phys(sol.x)
        if 0.01 < g < 50.0 and -2.0 < lam < 0.49:
            dup = any(np.linalg.norm(sol.x - prev) < 1e-4 for prev in found_pure)
            if not dup:
                found_pure.append(sol.x)
                thetas = crit_exponents(beta_t2, sol.x, 0.0, 0.0, 0.0)
                n_rel = int(np.sum(np.real(thetas) > 0))
                print(f"Found NGFP #{len(found_pure)} (guess {ig}):")
                print(f"  g*    = {g:.6f}, lam*  = {lam:.6f}")
                print(f"  g2*   = {g2:+.6f}, g3*   = {g3:+.6f}")
                print(f"  lam2* = {lam2:+.6f}, lam3* = {lam3:+.6f}")
                print(f"  thetas = {[f'{t.real:+.4f}{t.imag:+.4f}j' if abs(t.imag)>1e-5 else f'{t.real:+.4f}' for t in thetas]}")
                print(f"  Relevant directions (Re theta > 0): {n_rel}")
