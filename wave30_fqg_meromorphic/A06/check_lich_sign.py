import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Exact static l=0 Lichnerowicz eigenvalue mu*rs on Schwarzschild (rs = 1)
# Variables:
# From div_r = 0:
#   r*(r - 1)*B' + (r - 1)*(A + 3*B) - 0.5*(A - B) = 0
#   => B' = [0.5*(A - B) - (r - 1)*(A + 3*B)] / (r*(r - 1))
# Wait: what is the ODE for A? From (Delta_L - mu^2) chi = 0,
#   let's check the sign of the Lichnerowicz curvature term first using the 2nd order B ODE
#   with a step across r = 1.5 or better yet, by solving the exact coupled system in (B, C) or (A, B).
# Note: in our SymPy output,
#   B'' + p(r) B' + q(r) B = 0
#   Wait: let's check what happens at r = 1.5 (regular apparent singularity):
#   Actually, let's check with the exact ODE for B(r) by computing A' directly from (Delta_L chi)_tt!

import sympy as sp
r, rs, mu = sp.symbols('r rs mu', positive=True)
f = 1 - rs / r
t, th, ph = sp.symbols('t theta phi')
coords = [t, r, th, ph]
g = sp.diag(-f, 1/f, r**2, r**2 * sp.sin(th)**2)
ginv = g.inv()

Gamma = [[[sp.Integer(0)]*4 for _ in range(4)] for _ in range(4)]
for lam in range(4):
    for m in range(4):
        for n in range(4):
            s = 0
            for sig in range(4):
                s += ginv[lam, sig] * (
                    sp.diff(g[sig, n], coords[m])
                    + sp.diff(g[sig, m], coords[n])
                    - sp.diff(g[m, n], coords[sig])
                )
            Gamma[lam][m][n] = sp.simplify(s / 2)

R_down = [[[[sp.Integer(0)]*4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
for a in range(4):
    for s in range(4):
        for m in range(4):
            for n in range(4):
                val = sp.diff(Gamma[a][n][s], coords[m]) - sp.diff(Gamma[a][m][s], coords[n])
                for lam in range(4):
                    val += Gamma[a][m][lam]*Gamma[lam][n][s] - Gamma[a][n][lam]*Gamma[lam][m][s]
                R_down[a][s][m][n] = sp.simplify(g[a, a] * val)

A = sp.Function('A')(r)
B = sp.Function('B')(r)
C = -(A + B) / 2
chi = sp.diag(-f * A, B / f, r**2 * C, r**2 * sp.sin(th)**2 * C)

# Covariant derivative
nchi = [[[sp.Integer(0)]*4 for _ in range(4)] for _ in range(4)]
for b in range(4):
    for m in range(4):
        for n in range(4):
            val = sp.diff(chi[m, n], coords[b])
            for lam in range(4):
                val -= Gamma[lam][b][m] * chi[lam, n]
                val -= Gamma[lam][b][n] * chi[m, lam]
            nchi[b][m][n] = sp.simplify(val)

def lich_diag(idx, sign=1):
    box = 0
    for a in range(4):
        ga = ginv[a, a]
        if ga == 0:
            continue
        val = sp.diff(nchi[a][idx][idx], coords[a])
        for lam in range(4):
            val -= Gamma[lam][a][a] * nchi[lam][idx][idx]
            val -= 2 * Gamma[lam][a][idx] * nchi[a][lam][idx]
        box += ga * val
    curv = 0
    for rho in range(4):
        curv += 2 * sign * R_down[idx][rho][idx][rho] * ginv[rho, rho]**2 * chi[rho, rho]
    return sp.simplify(box + curv - mu**2 * chi[idx, idx])

# Test sign=+1 vs sign=-1 in Box + 2*sign*R_{m r n s} chi^{r s} - mu^2 chi_{mn} = 0
# Note the standard Lichnerowicz operator on Ricci-flat is:
# (Delta_L h)_{mn} = - Box h_{mn} - 2 R_{m r n s} h^{rs}
# So (Delta_L + mu^2) h = 0  <=>  Box h_{mn} + 2 R_{m r n s} h^{rs} - mu^2 h_{mn} = 0
# Check the exact sign of R_{0 1 0 1}:
print("R_{0101} =", R_down[0][1][0][1])
# In our convention R^rho_{s m n} = d_m Gamma^rho_{n s} - ...
# Let's check Ricci tensor R_{11} = R^0_{101} + R^2_{121} + R^3_{131} = 0
print("R_{11} =", sp.simplify(sum(ginv[a,a]*R_down[a][1][a][1] for a in range(4))))

for sgn in [+1, -1]:
    l0 = sp.simplify(lich_diag(0, sgn) / (-f))
    l1 = sp.simplify(lich_diag(1, sgn) * f)
    l2 = sp.simplify(lich_diag(2, sgn) / r**2)
    print(f"\n--- sign = {sgn} ---")
    print("l0 (tt):", sp.collect(sp.expand(l0), [A, B, sp.diff(A,r), sp.diff(B,r), sp.diff(A,r,2)]))
    print("l1 (rr):", sp.collect(sp.expand(l1), [A, B, sp.diff(A,r), sp.diff(B,r), sp.diff(B,r,2)]))
    print("l2 (th):", sp.collect(sp.expand(l2), [A, B, sp.diff(A,r), sp.diff(B,r), sp.diff(A,r,2), sp.diff(B,r,2)]))
