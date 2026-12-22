import sympy as sp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ------------------------------------------------------------------
# 1. Derive the exact static l=0 Lichnerowicz ODE (Delta_L - mu^2) chi = 0
#    on Schwarzschild using SymPy!
# ------------------------------------------------------------------
r, rs, mu = sp.symbols('r rs mu', positive=True)
f = 1 - rs / r
t, th, ph = sp.symbols('t theta phi')
coords = [t, r, th, ph]

g = sp.diag(-f, 1/f, r**2, r**2 * sp.sin(th)**2)
ginv = g.inv()

def christoffel(g, ginv, coords):
    n = len(coords)
    Gamma = [[[sp.Integer(0)]*n for _ in range(n)] for _ in range(n)]
    for lam in range(n):
        for mu_i in range(n):
            for nu in range(n):
                s = 0
                for sig in range(n):
                    s += ginv[lam, sig] * (
                        sp.diff(g[sig, nu], coords[mu_i])
                        + sp.diff(g[sig, mu_i], coords[nu])
                        - sp.diff(g[mu_i, nu], coords[sig])
                    )
                Gamma[lam][mu_i][nu] = sp.simplify(s / 2)
    return Gamma

Gamma = christoffel(g, ginv, coords)

# Riemann tensor R^rho_{sigma mu nu}
def riemann(Gamma, coords):
    n = len(coords)
    R = [[[[sp.Integer(0)]*n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for rho in range(n):
        for sig in range(n):
            for m in range(n):
                for nu in range(n):
                    val = sp.diff(Gamma[rho][nu][sig], coords[m]) - sp.diff(Gamma[rho][m][sig], coords[nu])
                    for lam in range(n):
                        val += Gamma[rho][m][lam]*Gamma[lam][nu][sig] - Gamma[rho][nu][lam]*Gamma[lam][m][sig]
                    R[rho][sig][m][nu] = sp.simplify(val)
    return R

print("Computing Riemann tensor...")
R_up = riemann(Gamma, coords)

# Lower first index: R_{alpha sigma mu nu} = g_{alpha rho} R^rho_{sigma mu nu}
R_down = [[[[sp.Integer(0)]*4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
for a in range(4):
    for s in range(4):
        for m in range(4):
            for n in range(4):
                R_down[a][s][m][n] = sp.simplify(g[a, a] * R_up[a][s][m][n])

# Static spherically symmetric perturbation chi_{mu nu}:
# chi_tt = -f * A(r), chi_rr = B(r) / f, chi_thth = r^2 * C(r), chi_phph = r^2 sin^2(th) * C(r)
# Wait: check trace = g^{tt} chi_tt + g^{rr} chi_rr + 2 g^{thth} chi_thth = A + B + 2C = 0
A = sp.Function('A')(r)
B = sp.Function('B')(r)
C = -(A + B) / 2

chi = sp.diag(-f * A, B / f, r**2 * C, r**2 * sp.sin(th)**2 * C)

# Covariant divergence nabla^mu chi_{mu nu} = 0
def cov_div(T):
    div = [sp.Integer(0)]*4
    for nu in range(4):
        s = 0
        for m in range(4):
            for alpha in range(4):
                if ginv[m, alpha] == 0:
                    continue
                dT = sp.diff(T[m, nu], coords[alpha])
                for lam in range(4):
                    dT -= Gamma[lam][alpha][m] * T[lam, nu]
                    dT -= Gamma[lam][alpha][nu] * T[m, lam]
                s += ginv[m, alpha] * dT
        div[nu] = sp.simplify(s)
    return div

div_chi = cov_div(chi)
print("nabla^mu chi_{mu r} = 0 =>", sp.simplify(div_chi[1] * f))

# Solve div_chi[1] = 0 for A in terms of B and B'
A_expr = sp.solve(div_chi[1], A)[0]
print("A(r) in terms of B, B':", sp.simplify(A_expr))

# Now compute (Box chi)_{rr} = g^{ab} nabla_a nabla_b chi_{rr}
# Using standard formula:
# First nabla_b chi_{mn}
nchi = [[[sp.Integer(0)]*4 for _ in range(4)] for _ in range(4)]
for b in range(4):
    for m in range(4):
        for n in range(4):
            val = sp.diff(chi[m, n], coords[b])
            for lam in range(4):
                val -= Gamma[lam][b][m] * chi[lam, n]
                val -= Gamma[lam][b][n] * chi[m, lam]
            nchi[b][m][n] = sp.simplify(val)

# Box chi_{1,1} (rr component)
box_rr = 0
for a in range(4):
    ga = ginv[a, a]
    if ga == 0:
        continue
    val = sp.diff(nchi[a][1][1], coords[a])
    for lam in range(4):
        val -= Gamma[lam][a][a] * nchi[lam][1][1]
        val -= 2 * Gamma[lam][a][1] * nchi[a][lam][1]
    box_rr += ga * val
box_rr = sp.simplify(box_rr)

# Curvature term: 2 R_{1 rho 1 sigma} chi^{rho sigma}
curv_rr = 0
for rho in range(4):
    curv_rr += 2 * R_down[1][rho][1][rho] * ginv[rho, rho]**2 * chi[rho, rho]
curv_rr = sp.simplify(curv_rr)

# Substitute A(r) into (Box + curv - mu^2) chi_{rr} = 0
# Note sign convention: in (-,+,+,+), for flat space Box = d_r^2 + (2/r) d_r, so (Box - mu^2) chi = 0 gives exp(-mu r)/r.
# In curved space, Lichnerowicz is Delta_L chi_{mn} = Box chi_{mn} + 2 R_{m rho n sigma} chi^{rho sigma}
lich_rr = sp.simplify((box_rr + curv_rr - mu**2 * chi[1, 1]).subs(A, A_expr).doit())
# Factor out common terms and get ODE for B(r)
num, den = sp.fraction(sp.together(lich_rr))
# Collect coefficients of B'', B', B
ode_poly = sp.Poly(sp.expand(num), sp.diff(B, r, 2), sp.diff(B, r), B)
c2 = sp.simplify(ode_poly.coeff_monomial(sp.diff(B, r, 2)))
c1 = sp.simplify(ode_poly.coeff_monomial(sp.diff(B, r)))
c0 = sp.simplify(ode_poly.coeff_monomial(B))
print("c2 =", c2)
print("c1/c2 =", sp.simplify(c1 / c2))
print("c0/c2 =", sp.simplify(c0 / c2))
