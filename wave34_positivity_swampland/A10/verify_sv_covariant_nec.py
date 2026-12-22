import json
import math
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
import sympy as sp

# 1. Covariant NEC check for Simpson-Visser: T_{mu nu} k^mu k^nu in ALL regions (f>0 and f<0)
# Using Painleve-Gullstrand-like / Eddington-Finkelstein-safe null vector:
#   For ANY sign of f != 0, k^mu = (1, f, 0, 0) satisfies g_{mu nu} k^mu k^nu = -f(1)^2 + (1/f)(f^2) = 0!
r, t, th, ph = sp.symbols('r t theta phi', real=True)
M, a = sp.symbols('M a', positive=True)
h = sp.sqrt(r**2 + a**2)
f = 1 - 2*M / h

# Direct formula for G^t_t - G^r_r = -2 a^2 f / h^4 (verify covariantly via T_mu_nu k^mu k^nu)
# With g = diag(-f, 1/f, h^2, h^2 sin^2 th), k^mu = (1, f, 0, 0):
# G_{mu nu} k^mu k^nu = G_{tt} + f^2 G_{rr} = (-f) G^t_t + f^2 (1/f) G^r_r = f * (G^r_r - G^t_t)
# Since G^r_r - G^t_t = -2 a^2 / (f?): let's compute directly via SymPy without shortcuts!
coords = [t, r, th, ph]
g = sp.diag(-f, 1/f, h**2, h**2 * sp.sin(th)**2)
g_inv = g.inv()
Gamma = [[[sp.Integer(0)]*4 for _ in range(4)] for _ in range(4)]
for lam in range(4):
    for mu in range(4):
        for nu in range(4):
            Gamma[lam][mu][nu] = sp.simplify(sum(
                sp.Rational(1, 2) * g_inv[lam, sig] * (
                    sp.diff(g[sig, nu], coords[mu]) + sp.diff(g[sig, mu], coords[nu]) - sp.diff(g[mu, nu], coords[sig])
                ) for sig in range(4)
            ))
R_tt = sp.simplify(sum(
    sp.diff(Gamma[lam][0][0], coords[lam]) - sp.diff(Gamma[lam][0][lam], coords[0])
    + sum(Gamma[lam][lam][sig]*Gamma[sig][0][0] - Gamma[lam][0][sig]*Gamma[sig][lam][0] for sig in range(4))
    for lam in range(4)
))
R_rr = sp.simplify(sum(
    sp.diff(Gamma[lam][1][1], coords[lam]) - sp.diff(Gamma[lam][1][lam], coords[1])
    + sum(Gamma[lam][lam][sig]*Gamma[sig][1][1] - Gamma[lam][1][sig]*Gamma[sig][lam][1] for sig in range(4))
    for lam in range(4)
))
# For null vector k, G_{mu nu} k^mu k^nu = R_{mu nu} k^mu k^nu!
Gkk = sp.simplify(R_tt + f**2 * R_rr)
Gkk_simplified = sp.simplify(Gkk)
print("COVARIANT 8pi * T_{mu nu} k^mu k^nu (k=(1,f,0,0), valid for ALL f!=0):")
print("  Exact:", Gkk_simplified)
print("  At r=0:", sp.simplify(Gkk_simplified.subs(r, 0)))

# Numerical verification inside horizon (a=0.5M, r=0), outside horizon (a=0.5M, r=3M), wormhole throat (a=2.5M, r=0), a=4M throat
for a_val, r_val, label in [
    (0.5, 0.0, "Regular BH core (r=0, inside horizon)"),
    (0.5, 3.0, "Regular BH exterior (r=3M)"),
    (1.5, 0.0, "Regular BH core (a=1.5M, r=0)"),
    (2.5, 0.0, "Wormhole throat (a=2.5M, r=0)"),
    (4.0, 0.0, "Wormhole throat (a=4.0M, r=0)"),
]:
    val = float(Gkk_simplified.subs({M: 1.0, a: a_val, r: r_val}))
    print(f"  {label:<40}: 8pi T_kk = {val:+.6e}  (NEC violated: {val < 0})")

# 2. Refine exact negative c_H threshold for IPL Hilltop (search down to 1e-8)
def ipl_slow_roll(phi, mu, q, c_H=0.0):
    v = 1.0 - (mu/phi)**q + 0.5*c_H*phi**2
    dv = q*(mu**q)/(phi**(q+1)) + c_H*phi
    d2v = -q*(q+1)*(mu**q)/(phi**(q+2)) + c_H
    if v <= 0:
        return None
    return v, dv, d2v, 0.5*(dv/v)**2, d2v/v

def solve_ns(mu, q, c_H, N_target=55.0):
    grid = np.geomspace(mu*1.001, 20.0, 400)
    vals = [1e9 if (x := ipl_slow_roll(g, mu, q, c_H)) is None else x[3]-1.0 for g in grid]
    phi_end = None
    for i in range(len(vals)-1):
        if vals[i] > 0 and vals[i+1] < 0:
            phi_end = brentq(lambda p: ipl_slow_roll(p, mu, q, c_H)[3]-1.0, grid[i], grid[i+1])
            break
    if phi_end is None:
        return None
    def efolds(ps):
        val, _ = quad(lambda p: (x := ipl_slow_roll(p, mu, q, c_H))[0]/x[1], phi_end, ps, limit=200)
        return val
    # Find max phi where dv > 0
    phi_max = 100.0
    for p in np.geomspace(phi_end*1.01, 100.0, 500):
        res = ipl_slow_roll(p, mu, q, c_H)
        if res is None or res[1] <= 0:
            phi_max = p * 0.999
            break
    if efolds(phi_max) < N_target:
        return None
    phi_star = brentq(lambda p: efolds(p) - N_target, phi_end*1.01, phi_max)
    v, dv, d2v, eps, eta = ipl_slow_roll(phi_star, mu, q, c_H)
    return 1.0 - 6.0*eps + 2.0*eta

print("\nREFINED NEGATIVE c_H THRESHOLDS (mu=0.5 M_Pl, N=55, n_s < 0.971):")
for q in [1, 2]:
    # Bisection for negative c_H where dV=0 kills N=55 OR n_s < 0.971
    def test_neg(mag):
        ns = solve_ns(0.5, q, -mag)
        return ns is None or ns < 0.971
    lo, hi = 1e-7, 5e-3
    # Find first bracket
    grid = np.geomspace(1e-7, 5e-3, 120)
    crit = None
    for mag in grid:
        if test_neg(mag):
            crit = float(mag)
            break
    print(f"  q={q}: |c_H|_neg_crit = {crit:.3e} (triggers dV=0 / hilltop collapse or n_s < 0.971)")
    # Also check positive c_H where n_s > 0.977
    for mag in np.geomspace(1e-5, 5e-3, 120):
        ns = solve_ns(0.5, q, mag)
        if ns is None or ns > 0.977:
            print(f"  q={q}: |c_H|_pos_crit = {mag:.3e} (pushes n_s > 0.977)")
            break
