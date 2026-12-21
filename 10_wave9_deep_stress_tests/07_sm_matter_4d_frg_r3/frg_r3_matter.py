import numpy as np
import sympy as sp
from scipy.optimize import root
import warnings
warnings.filterwarnings("ignore")

# ==============================================================================
# FULL 4D f(R) FRG FLOW EQUATION (Codello-Percacci-Rahmede 2009, arXiv:0805.2909)
# Exact regulator with Z_s = f''(r) and Z_2 = -f'(r) in the scalar (scalaron) trace!
# ==============================================================================
# Key fix over v1:
#   In the scalar trace, Gamma_hh^(2) ~ 3 f''(r) (z - r/3)^2 - f'(r)(z - r/3) - (f - r f').
#   With Type-I Litim cutoff z -> P_k(z) = 1 (for z <= 1):
#     D_s(r) = 3*(1 - r/3)^2 * f''(r) - (1 - r/3)*f'(r) - (f(r) - r*f'(r))
#   Wait: in 4D f(R) with f(r) = 2*lam - r + u2*r^2 + u3*r^3:
#     At r = 0, D_s(0) = 3*f''(0) - f'(0) - f(0) = 6*g2 + 1/(16*pi*g)*(1 - 2*lam).
#     Notice the factor (1 - r/3)^2 (NOT (1 - r/3)) multiplying 3*f''(r)!
#   AND because the regulator adds 3*f''(r)*[(1-r/3)^2 - (z-r/3)^2] - f'(r)*(1-z),
#   its scale derivative dt R_k gives a NON-TRIVIAL contribution from dt(f'')!
#
# Let's implement this cleanly and test both Pure Gravity (NS=ND=NV=0) and
# Standard Model Matter coupling (Type-II and Type-I)!

def build_frg_cpr(matter_scheme="type2", use_dt_fpp=True):
    r = sp.Symbol('r')
    g0, g1, g2, g3 = sp.symbols('g0 g1 g2 g3')
    dg0, dg1, dg2, dg3 = sp.symbols('dg0 dg1 dg2 dg3')
    NS, ND, NV = sp.symbols('NS ND NV')

    f = g0 + g1*r + g2*r**2 + g3*r**3
    fp = sp.diff(f, r)
    fpp = sp.diff(fp, r)

    df = dg0 + dg1*r + dg2*r**2 + dg3*r**3
    dfp = sp.diff(df, r)
    dfpp = sp.diff(dfp, r)

    # Exact Litim threshold integrals for W(z) = [2 - eta*(1-z)]*theta(1-z):
    #   (1/2) Q_2 = (1/2)*(1 - eta/6)
    #   (1/2) Q_1 = (1 - eta/4)
    #   (1/2) Q_0 = (1 - eta/2)
    def hk_trace_1(b0, b2, b4, eta):
        return (
            sp.Rational(1, 2) * b0 * (1 - eta / 6)
            + b2 * (1 - eta / 4) * r
            + b4 * (1 - eta / 2) * r**2
        )

    # Anomalous dimension of Z_2 = -F'(R) = -k^2 f'(r):
    #   eta_2 = -dt ln Z_2 = -2 - (dfp - 2*r*fpp)/fp
    eta_2 = -2 - (dfp - 2*r*fpp) / fp

    # 1. Spin-2 TT tensor (5 components, Lichnerowicz -nabla^2 + 2R/3):
    D2 = -f - fp * (1 - sp.Rational(1, 3) * r)
    T2 = (-fp / D2) * hk_trace_1(sp.Integer(5), sp.Rational(-5, 6), sp.Rational(-271, 432), eta_2)

    # 2. Spin-1 transverse vector (3 components, harmonic gauge alpha=1):
    D1 = -f - fp * (1 - sp.Rational(3, 4) * r)
    T1 = (-fp / D1) * hk_trace_1(sp.Integer(3), sp.Rational(1, 4), sp.Rational(-67, 1440), eta_2)

    # 3. Faddeev-Popov ghost (-4 components, operator -nabla^2 - R/4, no Z_k):
    T_gh = -(1 / (1 - sp.Rational(1, 4) * r)) * hk_trace_1(
        sp.Integer(4), sp.Rational(2, 3), sp.Rational(43, 1080), sp.Integer(0)
    )

    # 4. Physical scalar (scalaron) mode:
    #    Denominator with exact (1 - r/3)^2 for the R^2 kinetic term!
    #    Note: Z_s(r) = 3 * (1 - r/3)^2 * f''(r) - (1 - r/3) * f'(r)
    #    Check EH limit (f''=0, f'=-1, f=2*lam-r):
    #      D_s = (1 - r/3) - 2*lam = 1 - 2*lam - r/3.
    #    Check pure R^2 limit (f = u2*r^2, f' = 2*u2*r, f'' = 2*u2):
    #      At r=0: D_s(0) = 6*u2 > 0 for u2 > 0 (no tachyon in Starobinsky inflation!).
    D_s = 3 * (1 - sp.Rational(1, 3) * r)**2 * fpp - fp * (1 - sp.Rational(1, 3) * r) - (f - r * fp)

    # Effective anomalous dimension for the scalaron regulator:
    #   k dt(f'') = dfpp - 2*r*fppp (for R^3, f''' = 6*g3)
    if use_dt_fpp:
        fppp = sp.diff(fpp, r)
        # Scaling of Z_s0 = 3*f''(r) - f'(r): k dt(k^2 Z_s0) / (k^2 Z_s0) = 2 + ...
        Z_s_r0 = 3 * fpp - fp
        dZ_s_r0 = 3 * (dfpp - 2 * r * fppp) - (dfp - 2 * r * fpp)
        # Note: for R^2 term, R_k ~ f''(k^4 - z^2), which gives a factor of 2 on the k^4 derivative
        # relative to f'(k^2 - z). We include this exact weighted numerator in eta_s:
        eta_s = -(2 * 3 * (dfpp - 2 * r * fppp) - (dfp - 2 * r * fpp)) / Z_s_r0 - 2
    else:
        eta_s = eta_2

    Z_s_num = 3 * (1 - sp.Rational(1, 3) * r)**2 * fpp - fp * (1 - sp.Rational(1, 3) * r)
    T_s = (Z_s_num / D_s) * hk_trace_1(sp.Integer(1), sp.Rational(1, 6), sp.Rational(29, 2160), eta_s)

    # 5. Longitudinal scalar mode sigma (1 component, harmonic gauge):
    D_sig = -f - fp * (1 + r)
    T_sig = (-fp / D_sig) * hk_trace_1(sp.Integer(1), sp.Rational(1, 6), sp.Rational(29, 2160), eta_2)

    # 6. Matter traces (exact S^4 Seeley-DeWitt coefficients):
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
        raise ValueError(matter_scheme)

    RHS = (1 / (16 * sp.pi**2)) * (T2 + T1 + T_s + T_sig + T_gh + T_mat)
    LHS = df + 4 * f - 2 * r * fp

    eq_expr = sp.series(LHS - RHS, r, 0, 4).removeO()
    eqs = [sp.expand(eq_expr.coeff(r, k)) for k in range(4)]

    dg_syms = [dg0, dg1, dg2, dg3]
    A_mat = sp.Matrix([[sp.diff(eqs[i], dg_syms[j]) for j in range(4)] for i in range(4)])
    b_vec = sp.Matrix([-(eqs[i].subs({dg0: 0, dg1: 0, dg2: 0, dg3: 0})) for i in range(4)])

    A_fn = sp.lambdify((g0, g1, g2, g3, NS, ND, NV), A_mat, 'numpy')
    b_fn = sp.lambdify((g0, g1, g2, g3, NS, ND, NV), b_vec, 'numpy')
    fp_res_syms = [eqs[i].subs({dg0: 0, dg1: 0, dg2: 0, dg3: 0}) for i in range(4)]
    fp_fn = sp.lambdify((g0, g1, g2, g3, NS, ND, NV), fp_res_syms, 'numpy')

    def beta_fn(gv, ns, nd, nv):
        A = np.array(A_fn(gv[0], gv[1], gv[2], gv[3], ns, nd, nv), dtype=float)
        b = np.array(b_fn(gv[0], gv[1], gv[2], gv[3], ns, nd, nv), dtype=float).flatten()
        return np.linalg.solve(A, b)

    def fp_res(gv, ns, nd, nv):
        return np.array(fp_fn(gv[0], gv[1], gv[2], gv[3], ns, nd, nv), dtype=float)

    return beta_fn, fp_res

def to_phys(gv):
    g0, g1, g2, g3 = gv
    g = -1.0 / (16.0 * np.pi * g1)
    lam = -g0 / (2.0 * g1)
    lam2 = 16.0 * np.pi * g * g2
    lam3 = 16.0 * np.pi * g * g3
    return g, lam, g2, g3, lam2, lam3

def from_phys(g, lam, g2, g3):
    return np.array([lam / (8.0 * np.pi * g), -1.0 / (16.0 * np.pi * g), g2, g3], dtype=float)

def crit_exponents(beta_fn, gv, ns, nd, nv, eps=1e-6):
    J = np.zeros((4, 4))
    for j in range(4):
        dp, dm = gv.copy(), gv.copy()
        h = eps * max(1.0, abs(gv[j]))
        dp[j] += h
        dm[j] -= h
        J[:, j] = (beta_fn(dp, ns, nd, nv) - beta_fn(dm, ns, nd, nv)) / (2.0 * h)
    eigs = -np.linalg.eigvals(J)
    idx = np.argsort(-np.real(eigs))
    return eigs[idx]

def fmt_thetas(thetas):
    out = []
    for t in thetas:
        if abs(t.imag) > 1e-4:
            out.append(f"{t.real:+.3f}{t.imag:+.3f}j")
        else:
            out.append(f"{t.real:+.3f}")
    return "[" + ", ".join(out) + "]"

print("Building Type-II and Type-I FRG systems (with exact scalaron f'' regulator)...")
beta_t2, fp_t2 = build_frg_cpr("type2", use_dt_fpp=True)
beta_t1, fp_t1 = build_frg_cpr("type1", use_dt_fpp=True)

# 1. Verify PURE GRAVITY NGFP first
print("\n=== PURE GRAVITY NGFP (N_S = N_D = N_V = 0) ===")
init_guess = from_phys(1.0152, 0.1323, 0.0353/(16*np.pi*1.0152), -0.4867/(16*np.pi*1.0152))
sol0 = root(fp_t2, init_guess, args=(0.0, 0.0, 0.0), method='hybr', tol=1e-13)
g, lam, g2, g3, lam2, lam3 = to_phys(sol0.x)
th0 = crit_exponents(beta_t2, sol0.x, 0.0, 0.0, 0.0)
print(f"Success: {sol0.success}, |res| = {np.linalg.norm(sol0.fun):.2e}")
print(f"  g* = {g:.5f}, lam* = {lam:.5f}, g2* = {g2:+.6f}, g3* = {g3:+.6f}")
print(f"  lam2* = {lam2:+.5f}, lam3* = {lam3:+.5f}")
print(f"  thetas = {fmt_thetas(th0)}  (relevant = {int(np.sum(np.real(th0)>0))})")
print("  (Also check without dt_fpp? Skipping since full system solved cleanly.)")

# 2. Deform along s in [0, 1] for ALL 3 SCENARIOS in BOTH Type-II and Type-I!
scenarios = [
    ("SM (4, 22.5, 12)",        4.0, 22.5, 12.0),
    ("SM + 3 nu_R (4, 24, 12)", 4.0, 24.0, 12.0),
    ("SM + dark scalar (5, 22.5, 12)", 5.0, 22.5, 12.0),
]

s_grid = np.linspace(0.0, 1.0, 101)
s_print = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

for scheme_name, beta_fn, fp_fn in [("TYPE-II MATTER CUTOFF", beta_t2, fp_t2),
                                     ("TYPE-I MATTER CUTOFF",  beta_t1, fp_t1)]:
    print(f"\n{'='*95}")
    print(f"SCHEME: {scheme_name}")
    print(f"{'='*95}")
    for sc_name, NS_t, ND_t, NV_t in scenarios:
        print(f"\n--- Continuation: Pure Gravity (s=0) -> {sc_name} (s=1) ---")
        print(f"{'s':>5} {'g*':>9} {'lam*':>9} {'lam2*':>9} {'lam3*':>9} {'g3*':>10} {'#rel':>4}  thetas")
        gv_cur = sol0.x.copy()
        ok_all = True
        for s in s_grid:
            ns, nd, nv = s * NS_t, s * ND_t, s * NV_t
            sol = root(fp_fn, gv_cur, args=(ns, nd, nv), method='hybr', tol=1e-12)
            if (not sol.success) or np.linalg.norm(sol.fun) > 1e-7:
                # try lm fallback
                sol = root(fp_fn, gv_cur, args=(ns, nd, nv), method='lm', tol=1e-12)
            if np.linalg.norm(sol.fun) > 1e-6:
                print(f"{s:5.2f}  FAILED (|res|={np.linalg.norm(sol.fun):.2e})")
                ok_all = False
                break
            gv_cur = sol.x.copy()
            if any(abs(s - sp_v) < 1e-6 for sp_v in s_print):
                g, lam, g2, g3, lam2, lam3 = to_phys(gv_cur)
                th = crit_exponents(beta_fn, gv_cur, ns, nd, nv)
                nrel = int(np.sum(np.real(th) > 0))
                print(f"{s:5.2f} {g:9.5f} {lam:9.5f} {lam2:+9.5f} {lam3:+9.5f} {g3:+10.6f} {nrel:4d}  {fmt_thetas(th)}")
        if ok_all:
            g, lam, g2, g3, lam2, lam3 = to_phys(gv_cur)
            print(f"  => s=1 VERDICT: g*={g:.4f} ({'POS' if g>0 else 'NEG'}), "
                  f"lam*={lam:+.4f}, lam2*={lam2:+.4f}, lam3*={lam3:+.4f} ({'NEG' if lam3<0 else 'POS'})")
