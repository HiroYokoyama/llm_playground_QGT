"""
Verify exact analytic formulas for Einstein-scalar-Gauss-Bonnet (EsGB) inflation
using the standard action:
  S = int d^4x sqrt(-g) [ (M_P^2/2) R - (1/2) (dphi)^2 - V(phi) - (1/8) xi(phi) R_GB^2 ]

Using M_P = 1 in intermediate algebra.
We check:
1. Background Friedmann + KG equations consistency (conservation / Bianchi identity).
2. Tensor & scalar stability parameters (Q_T, F_T, c_T^2, Q_S, c_S^2).
3. Slow-roll expansion of n_s, r, n_T, r/(-8 n_T) to first order in (eps1, eps2, delta1, delta2).
"""
import sympy as sp

M_P = sp.Integer(1)
H, dH, phi, dphi, ddphi = sp.symbols('H dH phi dphi ddphi', real=True)
V, Vp = sp.symbols('V Vp', real=True)
dxi, ddxi, dddxi = sp.symbols('dxi ddxi dddxi', real=True)
eps1, eps2, del1, del2, del3 = sp.symbols('eps1 eps2 del1 del2 del3', real=True)

# Exact background equations:
# Eq1: 3 H^2 - (1/2) dphi^2 - V - 3 H^3 dxi = 0
# Eq2: 2 (1 - H dxi) dH + dphi^2 - H^2 (ddxi - H dxi) = 0
# KG:  ddphi + 3 H dphi + Vp + 3 H^2 (dH + H^2) dxi_phi = 0
# Check d(Eq1)/dt using KG:
eq1 = 3*H**2 - sp.Rational(1, 2)*dphi**2 - V - 3*H**3*dxi
xi_p = dxi / dphi
d_eq1_dt = (6*H*dH - dphi*ddphi - Vp*dphi - 9*H**2*dH*dxi - 3*H**3*ddxi)
# Substitute ddphi = -3*H*dphi - Vp - 3*H^2*(dH + H^2)*dxi/dphi
d_eq1_dt_sub = sp.simplify(d_eq1_dt.subs(ddphi, -3*H*dphi - Vp - 3*H**2*(dH + H**2)*dxi/dphi))
eq2 = 2*(1 - H*dxi)*dH + dphi**2 - H**2*(ddxi - H*dxi)
diff_check = sp.simplify(d_eq1_dt_sub - 3*H*eq2)
print("Bianchi identity check d(Eq1)/dt - 3*H*Eq2 =", diff_check)

# Exact Horndeski/De Felice-Tsujikawa parameters for EsGB:
w1 = 1 - H*dxi
w2 = 2*H - 3*H**2*dxi
w3 = -9*H**2 + sp.Rational(3, 2)*dphi**2 + 18*H**3*dxi
w4 = 1 - ddxi

# Note: dw1/dt, dw2/dt
dw1 = -dH*dxi - H*ddxi
dw2 = 2*dH - 6*H*dH*dxi - 3*H**2*ddxi

denom_QS = 4*w1*w3 + 9*w2**2
print("4*w1*w3 + 9*w2^2 =", sp.simplify(denom_QS))

# Tensor quantities
Q_T = w1
F_T = w4
c_T2 = sp.simplify(F_T / Q_T)
print("Q_T =", Q_T)
print("F_T =", F_T)
print("c_T^2 =", c_T2)

# Express in terms of slow-roll parameters:
# dxi = del1 / (4 H)
# dH = -eps1 * H^2
# ddxi = del1 * (del2 + eps1) / 4
subs_sr = {
    dxi: del1 / (4*H),
    dH: -eps1 * H**2,
    ddxi: del1 * (del2 + eps1) / 4,
}
# From Eq2: dphi^2 = -2*(1 - H*dxi)*dH + H^2*(ddxi - H*dxi)
dphi2_expr = sp.simplify((-2*(1 - H*dxi)*dH + H**2*(ddxi - H*dxi)).subs(subs_sr))
print("dphi^2 / H^2 =", sp.simplify(dphi2_expr / H**2))

# c_T^2 in terms of (eps1, del1, del2):
c_T2_sr = sp.simplify(c_T2.subs(subs_sr))
print("c_T^2(eps1, del1, del2) =", c_T2_sr)
print("c_T^2 - 1 =", sp.factor(sp.simplify(c_T2_sr - 1)))

# Scalar Q_S in terms of (eps1, del1, del2):
Q_S_expr = sp.simplify((w1 * denom_QS / (3 * w2**2)).subs(subs_sr).subs(dphi**2, dphi2_expr))
print("Q_S =", sp.simplify(Q_S_expr))

# Scalar c_S^2:
num_cS2 = 3*(2*w1**2*w2*H - w2**2*w4 + 4*w1*w2*dw1 - 2*w1**2*dw2)
c_S2_expr = sp.simplify((num_cS2 / (w1 * denom_QS)).subs(subs_sr).subs(dphi**2, dphi2_expr))
print("c_S^2(eps1, del1, del2) =", sp.simplify(c_S2_expr))
print("c_S^2 at del1=0 =", sp.simplify(c_S2_expr.subs(del1, 0)))

# Series expansion of c_S^2 and c_T^2 for small del1:
c_S2_series = sp.series(c_S2_expr, del1, 0, 2).removeO()
print("c_S^2 to O(del1) =", sp.simplify(c_S2_series))
# Check at eps1 -> 0, del2 -> 0:
print("c_S^2(eps1=0, del2=0) =", sp.simplify(c_S2_expr.subs({eps1: 0, del2: 0})))
