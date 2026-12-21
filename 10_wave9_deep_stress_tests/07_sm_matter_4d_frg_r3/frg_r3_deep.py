import numpy as np
import sympy as sp
from scipy.optimize import root
import warnings
warnings.filterwarnings("ignore")

# ==============================================================================
# DEEP VERIFICATION: 4D R + R^2 + R^3 FRG WITH STANDARD MODEL MATTER
# Comparing:
#   (A) Pure 1-loop FRG (eta = 0 in R_k) -> never has a spurious Z_s pole!
#   (B) Standard CPR 2009 RG-improved (eta_2 = -2 - (dfp-2*r*fpp)/fp in ALL grav sectors)
# And testing BOTH Type-II and Type-I matter cutoffs!
# ==============================================================================

def build_system(matter_scheme="type2", grav_mode="cpr_eta2"):
    r = sp.Symbol('r')
    g0, g1, g2, g3 = sp.symbols('g0 g1 g2 g3')
    dg0, dg1, dg2, dg3 = sp.symbols('dg0 dg1 dg2 dg3')
    NS, ND, NV = sp.symbols('NS ND NV')

    f = g0 + g1*r + g2*r**2 + g3*r**3
    fp = sp.diff(f, r)
    fpp = sp.diff(fp, r)

    df = dg0 + dg1*r + dg2*r**2 + dg3*r**3
    dfp = sp.diff(df, r)

    def hk_trace_1(b0, b2, b4, eta):
        return (
            sp.Rational(1, 2) * b0 * (1 - eta / 6)
            + b2 * (1 - eta / 4) * r
            + b4 * (1 - eta / 2) * r**2
        )

    if grav_mode == "one_loop":
        eta_2 = sp.Integer(0)
    elif grav_mode == "cpr_eta2":
        eta_2 = -2 - (dfp - 2*r*fpp) / fp
    else:
        raise ValueError(grav_mode)

    # 1. Spin-2 TT tensor (5 components, Lichnerowicz -nabla^2 + 2R/3)
    D2 = -f - fp * (1 - sp.Rational(1, 3) * r)
    T2 = (-fp / D2) * hk_trace_1(sp.Integer(5), sp.Rational(-5, 6), sp.Rational(-271, 432), eta_2)

    # 2. Spin-1 transverse vector (3 components, harmonic gauge alpha=1)
    D1 = -f - fp * (1 - sp.Rational(3, 4) * r)
    T1 = (-fp / D1) * hk_trace_1(sp.Integer(3), sp.Rational(1, 4), sp.Rational(-67, 1440), eta_2)

    # 3. Faddeev-Popov ghost (-4 components, operator -nabla^2 - R/4)
    T_gh = -(1 / (1 - sp.Rational(1, 4) * r)) * hk_trace_1(
        sp.Integer(4), sp.Rational(2, 3), sp.Rational(43, 1080), sp.Integer(0)
    )

    # 4. Physical scalar (scalaron) mode
    Z_s = 3 * (1 - sp.Rational(1, 3) * r)**2 * fpp - fp * (1 - sp.Rational(1, 3) * r)
    D_s = Z_s - (f - r * fp)
    T_s = (Z_s / D_s) * hk_trace_1(sp.Integer(1), sp.Rational(1, 6), sp.Rational(29, 2160), eta_2)

    # 5. Longitudinal scalar mode sigma (1 component)
    D_sig = -f - fp * (1 + r)
    T_sig = (-fp / D_sig) * hk_trace_1(sp.Integer(1), sp.Rational(1, 6), sp.Rational(29, 2160), eta_2)

    # 6. Matter traces (exact S^4 Seeley-DeWitt coefficients)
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
    return "[" + ", ".join(
        f"{t.real:+.3f}{t.imag:+.3f}j" if abs(t.imag) > 1e-4 else f"{t.real:+.3f}"
        for t in thetas
    ) + "]"

# Run BOTH grav_mode="cpr_eta2" and "one_loop" for Type-II and Type-I!
configs = [
    ("CPR_eta2 + Type-II matter", "type2", "cpr_eta2"),
    ("CPR_eta2 + Type-I matter",  "type1", "cpr_eta2"),
    ("OneLoop + Type-II matter",  "type2", "one_loop"),
]

scenarios = [
    ("SM (4, 22.5, 12)",               4.0, 22.5, 12.0),
    ("SM + 3 nu_R (4, 24, 12)",        4.0, 24.0, 12.0),
    ("SM + dark scalar (5, 22.5, 12)", 5.0, 22.5, 12.0),
]

for label, m_sc, g_md in configs:
    print(f"\n{'='*98}")
    print(f"CONFIG: {label}")
    print(f"{'='*98}")
    beta_fn, fp_fn = build_system(m_sc, g_md)

    # Pure gravity fixed point
    sol0 = root(fp_fn, from_phys(1.0152, 0.1323, 0.001, -0.01), args=(0.0, 0.0, 0.0), method='hybr', tol=1e-13)
    if np.linalg.norm(sol0.fun) > 1e-8:
        sol0 = root(fp_fn, from_phys(0.6, 0.25, 0.008, -0.015), args=(0.0, 0.0, 0.0), method='hybr', tol=1e-13)
    g, lam, g2, g3, lam2, lam3 = to_phys(sol0.x)
    th0 = crit_exponents(beta_fn, sol0.x, 0.0, 0.0, 0.0)
    print(f"Pure gravity (s=0): g*={g:.5f}, lam*={lam:+.5f}, lam2*={lam2:+.5f}, lam3*={lam3:+.5f}, "
          f"#rel={int(np.sum(np.real(th0)>0))}, thetas={fmt_thetas(th0)}")

    # Continuation with adaptive step size from s=0 to s=1
    s_print = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for sc_name, NS_t, ND_t, NV_t in scenarios:
        print(f"\n--- {sc_name} ---")
        print(f"{'s':>5} {'g*':>9} {'lam*':>10} {'lam2*':>10} {'lam3*':>10} {'g3*':>11} {'#rel':>4}  thetas")
        gv = sol0.x.copy()
        s = 0.0
        ds = 0.02
        next_print_idx = 0
        failed = False
        while next_print_idx < len(s_print):
            target_s = s_print[next_print_idx]
            if abs(s - target_s) < 1e-9:
                g, lam, g2, g3, lam2, lam3 = to_phys(gv)
                th = crit_exponents(beta_fn, gv, s*NS_t, s*ND_t, s*NV_t)
                nrel = int(np.sum(np.real(th) > 0))
                print(f"{s:5.2f} {g:9.5f} {lam:+10.5f} {lam2:+10.5f} {lam3:+10.5f} {g3:+11.6f} {nrel:4d}  {fmt_thetas(th)}")
                next_print_idx += 1
                continue
            step = min(ds, target_s - s)
            s_try = s + step
            sol = root(fp_fn, gv, args=(s_try*NS_t, s_try*ND_t, s_try*NV_t), method='hybr', tol=1e-12)
            if np.linalg.norm(sol.fun) < 1e-8 and np.isfinite(sol.x).all():
                gv = sol.x.copy()
                s = s_try
                ds = min(0.05, ds * 1.2)
            else:
                ds *= 0.5
                if ds < 1e-5:
                    print(f"  [STOPPED at s={s:.4f} -> branch vanishes / hits pole]")
                    failed = True
                    break

        # If continuation stopped early, run a multi-start direct search at s=1.0!
        if failed:
            found_s1 = []
            for gg in [0.3, 0.7, 1.2, 2.0, 4.0, 8.0, 15.0]:
                for ll in [-10.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.2]:
                    for gg3 in [-0.01, -0.001, 0.0, 0.001, 0.01]:
                        ig = from_phys(gg, ll, 0.005, gg3)
                        sol = root(fp_fn, ig, args=(NS_t, ND_t, NV_t), method='hybr', tol=1e-12)
                        if np.linalg.norm(sol.fun) < 1e-8 and np.isfinite(sol.x).all():
                            g, lam, g2, g3, lam2, lam3 = to_phys(sol.x)
                            if 0.01 < g < 100.0 and -50.0 < lam < 0.49:
                                if not any(np.linalg.norm(sol.x - p) < 1e-3 for p in found_s1):
                                    found_s1.append(sol.x)
            if found_s1:
                print(f"  [DIRECT s=1.0 SEARCH FOUND {len(found_s1)} NGFP(s)]:")
                for k, fv in enumerate(found_s1[:5]):
                    g, lam, g2, g3, lam2, lam3 = to_phys(fv)
                    th = crit_exponents(beta_fn, fv, NS_t, ND_t, NV_t)
                    nrel = int(np.sum(np.real(th) > 0))
                    print(f"    #{k+1}: g*={g:8.4f}, lam*={lam:+9.4f}, lam2*={lam2:+9.4f}, lam3*={lam3:+9.4f}, #rel={nrel}, thetas={fmt_thetas(th)}")
            else:
                print(f"  [DIRECT s=1.0 SEARCH: NO NGFP FOUND in g in (0.01,100), lam in (-50,0.49)]")
