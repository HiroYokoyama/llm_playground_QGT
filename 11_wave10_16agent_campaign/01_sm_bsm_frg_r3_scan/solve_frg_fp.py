import numpy as np
import sympy as sp
from scipy.optimize import root
from scipy.integrate import solve_ivp

# ==============================================================================
# Build exact symbolic 4D f(R) = (1/(4*pi)^2) * (g0 + g1*r + g2*r^2 + g3*r^3)
# flow equation from Alkofer (2018) arXiv:1809.06162v1, eqs. (8), (9a-c), (10a-c)
# ==============================================================================
r = sp.Symbol('r')
g0, g1, g2, g3 = sp.symbols('g0 g1 g2 g3')
dg0, dg1, dg2, dg3 = sp.symbols('dg0 dg1 dg2 dg3')
aTG, aSG, aVG = sp.symbols('aTG aSG aVG')
aSM, aDM, aV1M, aV2M = sp.symbols('aSM aDM aV1M aV2M')
NS, ND, NV = sp.symbols('NS ND NV')

phi = g0 + g1*r + g2*r**2 + g3*r**3
dphi = dg0 + dg1*r + dg2*r**2 + dg3*r**3

phi_p = sp.diff(phi, r)
phi_pp = sp.diff(phi, r, 2)
phi_ppp = sp.diff(phi, r, 3)
dphi_p = sp.diff(dphi, r)
dphi_pp = sp.diff(dphi, r, 2)

# Eqs. (9a), (9b), (9c) with 1/(4*pi)^2 factored out:
T_TT = (
    sp.Rational(5, 2) * (1 + (aTG - sp.Rational(1, 6))*r) * (1 + (aTG - sp.Rational(1, 12))*r) / (1 + (aTG + sp.Rational(1, 6))*r)
    + sp.Rational(5, 12) * (dphi_p + 2*phi_p - 2*r*phi_pp) / phi_p * (1 + (aTG - sp.Rational(2, 3))*r) * (1 + (aTG - sp.Rational(1, 6))*r)
)

denom_sinv = (1 + (aSG - sp.Rational(1, 3))*r) * phi_pp + sp.Rational(1, 3) * phi_p
T_sinv = (
    sp.Rational(1, 2) * phi_pp / denom_sinv * (1 + (aSG - sp.Rational(1, 2))*r) * (1 + (aSG + sp.Rational(11, 12))*r)
    + sp.Rational(1, 12) * (dphi_pp - 2*r*phi_ppp) / denom_sinv * (1 + (aSG + sp.Rational(3, 2))*r) * (1 + (aSG - sp.Rational(1, 3))*r) * (1 + (aSG - sp.Rational(5, 6))*r)
)

T_ghost = -sp.Rational(1, 48) / (1 + (aVG - sp.Rational(1, 4))*r) * (
    72 + 18*r*(1 + 8*aVG) - r**2*(19 - 18*aVG - 72*aVG**2)
)

# Eqs. (10a), (10b), (10c) with 1/(4*pi)^2 factored out:
T_scalar = (NS / 2) * (1 + (aSM + sp.Rational(1, 4))*r) * (1 + (aSM + sp.Rational(1, 6))*r) / (1 + aSM*r)
T_dirac = -2 * ND * (1 + (aDM + sp.Rational(1, 6))*r)
T_vector = (NV / 2) * (
    3 * (1 + (aV1M + sp.Rational(1, 6))*r) * (1 + (aV1M + sp.Rational(1, 12))*r) / (1 + (aV1M + sp.Rational(1, 4))*r)
    - (1 + (aV2M + sp.Rational(1, 2))*r) * (1 + (aV2M - sp.Rational(1, 12))*r) / (1 + aV2M*r)
)

def build_system(scheme_subs, name):
    rhs_total = (T_TT + T_sinv + T_ghost + T_scalar + T_dirac + T_vector).subs(scheme_subs)
    lhs_total = dphi + 4*phi - 2*r*phi_p
    diff_expr = lhs_total - rhs_total
    s = sp.series(diff_expr, r, 0, 4).removeO()
    eqs = [sp.Poly(s, r).nth(k) for k in range(4)]
    # Each eq is linear in dg = [dg0, dg1, dg2, dg3]: A * dg - b = 0
    A_sym, b_sym = sp.linear_eq_to_matrix(eqs, [dg0, dg1, dg2, dg3])
    # Also fixed point equations (dg = 0):
    fp_sym = [eq.subs({dg0: 0, dg1: 0, dg2: 0, dg3: 0}) for eq in eqs]
    A_func = sp.lambdify((g0, g1, g2, g3, NS, ND, NV), A_sym, 'numpy')
    b_func = sp.lambdify((g0, g1, g2, g3, NS, ND, NV), b_sym, 'numpy')
    fp_func = sp.lambdify((g0, g1, g2, g3, NS, ND, NV), fp_sym, 'numpy')
    print(f"Built {name} system.")
    return A_func, b_func, fp_func

# Type II: aTG=-1/6, aSG=1/3, aVG=1/4, aSM=0, aDM=-1/4, aV1M=-1/4, aV2M=0
type2_subs = {
    aTG: sp.Rational(-1, 6), aSG: sp.Rational(1, 3), aVG: sp.Rational(1, 4),
    aSM: 0, aDM: sp.Rational(-1, 4), aV1M: sp.Rational(-1, 4), aV2M: 0
}
# Type I: all endomorphisms = 0
type1_subs = {
    aTG: 0, aSG: 0, aVG: 0,
    aSM: 0, aDM: 0, aV1M: 0, aV2M: 0
}

A2, b2, fp2 = build_system(type2_subs, "Type II")
A1, b1, fp1 = build_system(type1_subs, "Type I")

def find_fp(fp_func, ns, nd, nv, guess):
    def res(x):
        return np.array(fp_func(x[0], x[1], x[2], x[3], ns, nd, nv), dtype=float).flatten()
    sol = root(res, guess, method='hybr', tol=1e-12)
    return sol

def beta_vec(x, A_func, b_func, ns, nd, nv):
    A = np.array(A_func(x[0], x[1], x[2], x[3], ns, nd, nv), dtype=float)
    b = np.array(b_func(x[0], x[1], x[2], x[3], ns, nd, nv), dtype=float).flatten()
    return np.linalg.solve(A, b)

def stability_eigs(x_star, A_func, b_func, ns, nd, nv, eps=1e-7):
    M = np.zeros((4, 4))
    for j in range(4):
        xp = x_star.copy(); xp[j] += eps
        xm = x_star.copy(); xm[j] -= eps
        M[:, j] = (beta_vec(xp, A_func, b_func, ns, nd, nv) - beta_vec(xm, A_func, b_func, ns, nd, nv)) / (2*eps)
    return -np.linalg.eigvals(M)

print("\n=== Pure Gravity (0, 0, 0) Fixed Points ===")
for label, A_f, b_f, fp_f in [("Type II", A2, b2, fp2), ("Type I", A1, b1, fp1)]:
    sol = find_fp(fp_f, 0, 0, 0, [0.7, -1.2, 0.45, -0.05])
    x = sol.x
    G_std = -np.pi / x[1]
    g_prompt = -(4*np.pi)**2 / x[1]
    gamma3_fp = x[1] * x[3] / (36 * x[2]**2)
    thetas = stability_eigs(x, A_f, b_f, 0, 0, 0)
    thetas_sorted = sorted(thetas, key=lambda z: -z.real)
    print(f"  {label}: success={sol.success}, |res|={np.linalg.norm(sol.fun):.2e}")
    print(f"    g0*={x[0]:.5f}, g1*={x[1]:.5f}, g2*={x[2]:.5f}, g3*={x[3]:.5f}")
    print(f"    G*={G_std:.5f}, g_prompt*={g_prompt:.3f}, gamma3*={gamma3_fp:.5e}")
    print(f"    Theta = {[round(z.real, 3) + round(z.imag, 3)*1j if abs(z.imag)>1e-6 else round(z.real, 3) for z in thetas_sorted]}")

print("\n=== SM (4, 22.5, 12) Fixed Points ===")
for label, A_f, b_f, fp_f in [("Type II", A2, b2, fp2), ("Type I", A1, b1, fp1)]:
    # try multiple guesses
    found = []
    for guess in [[-6.0, -5.0, 1.0, -0.1], [-1.0, -1.0, 0.5, 0.0], [-6.0, 1.0, -0.5, 0.0], [1.0, -1.0, 0.5, 0.0], [-6.7, -8.6, 1.8, 0.0]]:
        sol = find_fp(fp_f, 4, 22.5, 12, guess)
        if sol.success and np.linalg.norm(sol.fun) < 1e-8:
            if not any(np.linalg.norm(sol.x - prev) < 1e-3 for prev in found):
                found.append(sol.x)
                x = sol.x
                G_std = -np.pi / x[1]
                gamma3_fp = x[1] * x[3] / (36 * x[2]**2) if abs(x[2]) > 1e-12 else np.nan
                thetas = stability_eigs(x, A_f, b_f, 4, 22.5, 12)
                thetas_sorted = sorted(thetas, key=lambda z: -z.real)
                print(f"  {label} (g1*={'<0 phys' if x[1]<0 else '>0 UNPHYS'}): g0*={x[0]:.4f}, g1*={x[1]:.4f}, g2*={x[2]:.4f}, g3*={x[3]:.4f}, G*={G_std:.4f}, gamma3*={gamma3_fp:.4e}")
                print(f"    Theta = {[round(z.real, 3) + round(z.imag, 3)*1j if abs(z.imag)>1e-6 else round(z.real, 3) for z in thetas_sorted]}")
    if not found:
        print(f"  {label}: NO fixed point found.")
