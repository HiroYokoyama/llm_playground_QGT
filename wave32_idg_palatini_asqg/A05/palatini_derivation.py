import sympy as sp

M_P, xi, alpha, lam, h, K, f_sym, V_sym, Om2, chi = sp.symbols(
    'M_P xi alpha lambda h K f V Om2 chi', positive=True
)
# Note: K = (partial_tilde h)^2 can be negative (timelike derivative) in (-,+,+,+) signature
K = sp.symbols('K', real=True)

# Jordan-frame action with auxiliary field chi:
# S = int sqrt(-g) [ (M_P^2/2)*(1 + xi h^2 / M_P^2) R + alpha R^2 - (1/2)(partial h)^2 - V(h) ]
# Rewrite alpha R^2 -> 2 alpha chi R - alpha chi^2  (EOM: 2 alpha R - 2 alpha chi = 0 => chi = R)
L_aux = sp.Rational(1, 2) * M_P**2 * f_sym * sp.Symbol('R') + 2 * alpha * chi * sp.Symbol('R') - alpha * chi**2
R_sol = sp.solve(sp.diff(L_aux, chi), chi)[0]
assert sp.simplify(L_aux.subs(chi, R_sol) - (sp.Rational(1, 2) * M_P**2 * f_sym * sp.Symbol('R') + alpha * sp.Symbol('R')**2)) == 0
print("Auxiliary field check PASSED: chi = R recovers alpha R^2.")

# Conformal factor Om2 = f + 4 alpha chi / M_P^2
chi_of_Om2 = (Om2 - f_sym) * M_P**2 / (4 * alpha)

# Einstein-frame matter Lagrangian (with g_tilde = Om2 * g, R_tilde invariant in Palatini):
# L_m = -K / (2 Om2) - (V + alpha chi^2) / Om2^2
L_m = -K / (2 * Om2) - (V_sym + alpha * chi_of_Om2**2) / Om2**2

# Solve EOM dL_m / dOm2 = 0
Om2_sol = sp.solve(sp.diff(L_m, Om2), Om2)[0]
print("\nExact Om2(h, K) =", sp.simplify(Om2_sol))

# Substitute Om2_sol back into L_m and expand in powers of K = (partial_tilde h)^2
L_E_exact = sp.simplify(L_m.subs(Om2, Om2_sol))
poly_K = sp.Poly(sp.expand(L_E_exact), K)
c0 = sp.simplify(poly_K.coeff_monomial(1))
c1 = sp.simplify(poly_K.coeff_monomial(K))
c2 = sp.simplify(poly_K.coeff_monomial(K**2))

print("\nExact Einstein-frame matter Lagrangian coefficients L_E = c0 + c1*K + c2*K^2:")
print("  c0 (-U(h))    =", c0)
print("  c1 (coeff K)  =", c1)
print("  c2 (coeff K^2)=", c2)

# Verify against analytic closed forms
denom = f_sym**2 + 16 * alpha * V_sym / M_P**4
assert sp.simplify(c0 - (-V_sym / denom)) == 0
assert sp.simplify(c1 - (-f_sym / (2 * denom))) == 0
assert sp.simplify(c2 - (alpha / (M_P**4 * denom))) == 0
print("\nClosed-form verification PASSED:")
print("  L_E = -(1/2) [f / (f^2 + 16 alpha V / M_P^4)] (d_tilde h)^2")
print("        + [alpha / (M_P^4 (f^2 + 16 alpha V / M_P^4))] (d_tilde h)^4")
print("        - V / (f^2 + 16 alpha V / M_P^4)")

# Check large-field limit with f = 1 + xi h^2 / M_P^2, V = lam h^4 / 4
f_h = 1 + xi * h**2 / M_P**2
V_h = lam * h**4 / 4
denom_h = f_h**2 + 16 * alpha * V_h / M_P**4
U_h = sp.simplify(V_h / denom_h)
U_plateau = sp.limit(U_h, h, sp.oo)
print("\nLarge-field plateau height U_plateau =", sp.simplify(U_plateau))
print("  Ratio U_plateau / U_0 (alpha=0) = 1 / (1 + 4 alpha lam / xi^2)")

# Check slow-roll invariance in terms of G = 1 + 16 alpha V / (M_P^4 f^2)
G = 1 + 16 * alpha * V_h / (M_P**4 * f_h**2)
U_bar = V_h / f_h**2
eps_bar = sp.simplify(M_P**2 / 2 * f_h * (sp.diff(sp.log(U_bar), h))**2)
eps_full = sp.simplify(M_P**2 / 2 * (f_h * G) * (sp.diff(sp.log(U_h), h))**2)
ratio_eps = sp.simplify(eps_full / eps_bar)
print("\nSlow-roll epsilon ratio eps_full / eps_bar =", ratio_eps)
assert sp.simplify(ratio_eps - 1/G) == 0
print("EXACT IDENTITY VERIFIED: eps_U = eps_bar / G for ALL h, xi, alpha!")

# Check A_s invariance: A_s = U / (24 pi^2 M_P^4 eps)
As_ratio = sp.simplify((U_h / eps_full) / (U_bar / eps_bar))
print("Amplitude ratio A_s(alpha) / A_s(0) =", As_ratio)
assert As_ratio == 1
print("EXACT IDENTITY VERIFIED: A_s is strictly independent of alpha at leading slow roll!")

# Check canonical X = -(1/2)(d_tilde phi)^2 = -K / (2 f G) => K = -2 f G X
X = sp.symbols('X', positive=True)
c1_h = c1.subs({f_sym: f_h, V_sym: V_h})
c2_h = c2.subs({f_sym: f_h, V_sym: V_h})
P_X = sp.simplify(c1_h * (-2 * f_h * G * X) + c2_h * (-2 * f_h * G * X)**2 - U_h)
print("\nCanonical P(phi, X) =", P_X)
P_X_simple = X + 4 * alpha * G / M_P**4 * X**2 - U_h
assert sp.simplify(P_X - P_X_simple) == 0
print("VERIFIED: P(phi, X) = X + (4 alpha G / M_P^4) X^2 - U(phi)")

# Sound speed squared c_s^2 = P,X / (P,X + 2 X P,XX)
P_X1 = sp.diff(P_X_simple, X)
P_X2 = sp.diff(P_X1, X)
cs2 = sp.simplify(P_X1 / (P_X1 + 2 * X * P_X2))
print("Sound speed squared c_s^2 =", cs2)
print("Note: for alpha > 0, X > 0 => c_s^2 in (1/3, 1] strictly (NO superluminality, NO gradient instability).")
