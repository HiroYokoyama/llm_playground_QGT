import sympy as sp

# Exact self-derivation of the linear-parametrization f(R) Hessian on S^4
# for: (1) conformal mode h_{mu nu} = (h/4) g_{mu nu}
#      (2) TT mode h^{TT}_{mu nu}
#      (3) ghost / longitudinal cancellation in Landau-deWitt gauge (alpha=0, rho=0)
# Using g_{mu nu} = gbar_{mu nu} + eps * h_{mu nu}, expanding to O(eps^2).

eps, Rbar, z = sp.symbols('eps Rbar z')
f = sp.Function('f')

# 1. Conformal mode: g = (1 + eps * h / 4) * gbar  =>  Omega = sqrt(1 + eps * h / 4)
# In d=4, under g = Omega^2 gbar:
#   sqrt(g) = Omega^4 sqrt(gbar)
#   R = Omega^{-2} ( Rbar - 6 * (nabla^2 Omega) / Omega )
# Let Omega(eps) = sqrt(1 + eps * h / 4) where h has eigenvalue z = -nabla^2 on S^4.
# For linear perturbation in h, keep up to O(eps^2) in int sqrt(g) f(R):
#   nabla^2 Omega = d/d(eps) ... note nabla^2 (eps h/4) = -z * eps * h/4
#   More carefully, Omega = 1 + eps*h/8 - eps^2*h^2/128 + O(eps^3)
#   In the quadratic action int sqrt(gbar) h [...] h, by integration by parts:
#     int h (nabla^2 h) = - int z h^2
#     int (nabla h)^2 = int z h^2
#     int (nabla^2 h)^2 = int z^2 h^2
h = sp.Symbol('h')
# Expand R to O(eps^2) for a single mode with -nabla^2 h = z h:
# Exact formula in d=4: R = Omega^{-2} Rbar - 6 Omega^{-3} nabla^2 Omega
# With Omega = 1 + a1*eps + a2*eps^2:
#   nabla^2 Omega = a1*eps*nabla^2 h_mode + a2*eps^2*nabla^2(h_mode^2)
#   Notice int sqrt(gbar) * f'(Rbar) * nabla^2(h^2) = 0 by total derivative!
#   So inside int sqrt(g) f(R), we can integrate nabla^2(h^2) by parts to zero at O(eps^2)
#   if it multiplies a constant (Rbar = const on S^4)!
# Let's track R = Rbar + eps * R1 + eps^2 * R2 keeping nabla^2(h) = -z h and
# (nabla h)^2 -> z h^2 (after IBP):
R1 = -sp.Rational(1, 4) * Rbar * h + sp.Rational(3, 4) * z * h
# For R2: Omega^{-2} = 1 - eps h/4 + eps^2 h^2/16
#         Omega^{-3} = 1 - 3 eps h/8 + ...
#         nabla^2 Omega = eps/8 nabla^2 h - eps^2/128 nabla^2(h^2)
# So R2_const_coeff = h^2/16 * Rbar
#    R2_grad_term = -6 * (-3 h/8) * (1/8 nabla^2 h) = +9/32 h nabla^2 h -> -9/32 z h^2
#    plus total deriv -6 * (-1/128 nabla^2(h^2)) which integrates to 0 against f'(Rbar).
R2_eff = sp.Rational(1, 16) * Rbar * h**2 - sp.Rational(9, 32) * z * h**2

# sqrt(g)/sqrt(gbar) = (1 + eps h/4)^2 = 1 + eps h/2 + eps^2 h^2/16
sqrtg = 1 + eps * h/2 + eps**2 * h**2/16
R_eps = Rbar + eps * R1 + eps**2 * R2_eff

# Expand sqrt(g) * f(R) to O(eps^2):
expr = sqrtg * (f(Rbar) + (R_eps - Rbar)*sp.diff(f(Rbar), Rbar) + sp.Rational(1, 2)*(R_eps - Rbar)**2 * sp.diff(f(Rbar), Rbar, 2))
coeff_h2 = sp.expand(expr).coeff(eps, 2).coeff(h, 2)
# In Gamma^(2), the second variation is (1/2) * int h * (2 * coeff_h2) * h
G2_hh = sp.simplify(2 * coeff_h2)
print("Conformal mode Gamma^(2)_hh (linear param, d=4, S^4):")
print(" ", sp.collect(sp.expand(G2_hh), [f(Rbar), sp.diff(f(Rbar), Rbar), sp.diff(f(Rbar), Rbar, 2)]))

# Check EH limit: f(R) = Z * (2*Lambda - R)
Z, Lam = sp.symbols('Z Lambda')
G2_hh_EH = sp.simplify(G2_hh.subs({f(Rbar): Z*(2*Lam - Rbar), sp.diff(f(Rbar), Rbar): -Z, sp.diff(f(Rbar), Rbar, 2): 0}))
print("EH limit Gamma^(2)_hh =", G2_hh_EH)
print("Factored (-3Z/8) * (...) =", sp.simplify(G2_hh_EH / (-sp.Rational(3, 8)*Z)))
print()

# Verify against the famous Codello-Percacci-Rahmede (2008, 0805.2909) formula for Gamma^(2)_hh in d=4:
# CPR eq. (A.14) / (A.19):
# For h (with alpha=0, rho=0):
#   (3/32) * [ 3*f''*(z - R/3)^2 + f'*(z - R/3) + (2/3)*(f - R*f'/2) ]  <-- Wait, check sign!
# In our derivation:
#   f'' coeff: (9/16)*(z - R/3)^2  =>  (3/32)*6 = 9/16? Wait!
#   Let's check the factor of 2 in Gamma^(2) = d^2 Gamma / (d h)^2:
#   For f = Z(2L - R), EH gives (-3Z/8)*(z - 4L/3) = (3Z/8)*(-z + 4L/3)
#   With our G2_hh:
print("Coeff of f'' in G2_hh:", sp.factor(G2_hh.coeff(sp.diff(f(Rbar), Rbar, 2))))
print("Coeff of f'  in G2_hh:", sp.factor(G2_hh.coeff(sp.diff(f(Rbar), Rbar))))
print("Coeff of f   in G2_hh:", sp.factor(G2_hh.coeff(f(Rbar))))
