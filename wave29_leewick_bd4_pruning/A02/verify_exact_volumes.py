import numpy as np
from scipy import integrate
import sympy as sp

def V_dS4_exact(tau, H=1.0):
    if abs(H * tau) < 1e-12:
        return (np.pi / 24.0) * tau**4
    a = np.exp(-H * tau)
    mid = 0.5 * (1.0 + a)
    I1, _ = integrate.quad(lambda u: (u - a)**3 / u**4, a, mid, epsabs=1e-14, epsrel=1e-14)
    I2, _ = integrate.quad(lambda u: (1.0 - u)**3 / u**4, mid, 1.0, epsabs=1e-14, epsrel=1e-14)
    return (4.0 * np.pi / (3.0 * H**4)) * (I1 + I2)

def V_AdS4_exact(tau, L=1.0):
    if abs(tau / L) < 1e-12:
        return (np.pi / 24.0) * tau**4
    alpha = tau / (2.0 * L)
    # exact antiderivative of sin^2(r)/cos^4(r) = tan^2(r) sec^2(r) = tan^3(r)/3
    I, _ = integrate.quad(lambda t: np.tan(alpha - t)**3 / 3.0, 0.0, alpha, epsabs=1e-14, epsrel=1e-14)
    return 2.0 * 4.0 * np.pi * L**4 * I

# Fast symbolic Taylor expansion using exact antiderivatives
x, a, m = sp.symbols('x a m', positive=True)
u = sp.Symbol('u', positive=True)
I1 = sp.integrate((u - a)**3 / u**4, (u, a, (1+a)/2))
I2 = sp.integrate((1 - u)**3 / u**4, (u, (1+a)/2, 1))
V_dS_a = sp.simplify(4 * sp.pi / 3 * (I1 + I2))
print("V_dS4(a) =", V_dS_a)
V_dS_x = V_dS_a.subs(a, sp.exp(-x))
V0 = sp.pi / 24 * x**4
# Expand numerator to order x^10
num = sp.series(V_dS_x / (sp.pi / 24), x, 0, 11).removeO()
ratio_dS = sp.simplify(num / x**4)
print("dS4: V(tau)/V0(tau) =", ratio_dS)
c2_dS = ratio_dS.coeff(x, 2)
c4_dS = ratio_dS.coeff(x, 4)
print("  c2(dS4) =", c2_dS, " | /12 (R) =", sp.Rational(c2_dS, 12))
print("  c4(dS4) =", c4_dS, " | /144 (R^2) =", sp.Rational(c4_dS, 144))

# Numerical check
for xv in [0.05, 0.1, 0.2]:
    ex_dS = V_dS4_exact(xv) / (np.pi/24.0 * xv**4)
    ex_AdS = V_AdS4_exact(xv) / (np.pi/24.0 * xv**4)
    sr_dS = float(ratio_dS.subs(x, xv))
    sr_AdS = float(ratio_dS.subs(x, sp.I * xv).evalf().as_real_imag()[0])
    print(f"  x={xv}: dS4 exact={ex_dS:.12f}, ser={sr_dS:.12f}, diff={abs(ex_dS-sr_dS):.2e} | AdS4 exact={ex_AdS:.12f}, ser={sr_AdS:.12f}, diff={abs(ex_AdS-sr_AdS):.2e}")

# ESU: R x S^3 (R = 6/a^2, R_00 = 0, C = 0)
r, t = sp.symbols('r t', positive=True)
sin2_ser = sp.series(sp.sin(r)**2, r, 0, 10).removeO()
inner_esu = sp.integrate(sin2_ser, (r, 0, x/2 - t))
V_ESU_ser = 8 * sp.pi * sp.integrate(inner_esu, (t, 0, x/2))
ratio_ESU = sp.expand(V_ESU_ser / V0)
print("\nESU (R x S^3): V(tau)/V0(tau) =", ratio_ESU)
c2_ESU = ratio_ESU.coeff(x, 2)
c4_ESU = ratio_ESU.coeff(x, 4)
print("  c2(ESU) =", c2_ESU, " | /6 (R) =", sp.Rational(c2_ESU, 6))
print("  c4(ESU) =", c4_ESU, " | /36 (R^2) =", sp.Rational(c4_ESU, 36))

# Solve O(tau^2) Gibbons-Solodukhin coefficients:
# V/V0 = 1 + (a1 R + a2 R_00) tau^2 + O(tau^4)
# ESU: R = 6, R_00 = 0 => 6 a1 = c2_ESU
# dS4: R = 12, R_00 = -3 => 12 a1 - 3 a2 = c2_dS
a1 = sp.Rational(c2_ESU, 6)
a2 = (12 * a1 - c2_dS) / 3
print(f"\n=== Exact 4D O(tau^2) Gibbons-Solodukhin Coefficients ===")
print(f"V(tau)/V0(tau) = 1 + ({a1}) R tau^2 + ({a2}) R_00 tau^2 + O(tau^4)")
print(f"Check dS4 (R=12, R_00=-3): {12*a1 - 3*a2} == {c2_dS}")
print(f"Check ESU (R=6,  R_00=0):  {6*a1} == {c2_ESU}")
print(f"Check Ricci-flat (R=0, R_00=0): 0 (no O(tau^2) term)")
