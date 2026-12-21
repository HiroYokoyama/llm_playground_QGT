import sympy as sp

# Verify exact S^4 heat kernel coefficients from the known spectrum of -nabla^2 on S^4
# On S^4 of radius a, R = 12 / a^2, so 1/a^2 = R / 12.
# Eigenvalues and degeneracies of -nabla^2 on S^4 (Rubin & Ordonez 1984 / Codello-Percacci-Rahmede 2008 App B):
# Spin-0 (scalar): lambda_l = l(l+3)/a^2, D_l = (2l+3)(l+2)(l+1)/6, l >= 0 (exclude l=0,1 for sigma)
# Spin-1 (transverse vector): lambda_l = (l(l+3)-1)/a^2, D_l = l(l+3)(2l+3)/2, l >= 1 (exclude l=1 for Killing)
# Spin-2 (TT tensor): lambda_l = (l(l+3)-2)/a^2, D_l = 5(l+4)(l-1)(2l+3)/6, l >= 2

l, a, k, r, alpha, beta, gamma = sp.symbols('l a k r alpha beta gamma', positive=True)
x = sp.Symbol('x')  # cutoff value N = lambda_max * a^2

# Volume of S^4: V = (8/3) * pi^2 * a^4
# So 1/(32 pi^2) * V = (1/12) * a^4  =>  (1/V) * Tr = (1/32 pi^2) * (12 / a^4) * sum
# With r = R / k^2 = 12 / (a^2 k^2), we have (a k)^2 = 12 / r.

def check_spin_coeffs(name, D_l, lam_over_a2, l_min, endom_param, c1_expected, c2_expected=None):
    # Compute sum_{l=l_min}^{L} D_l * (k^2 - lam_l) and sum_{l=l_min}^{L} D_l * 2*k^2
    # using Euler-Maclaurin formula at upper limit L where lam(L) = k^2 - endom*R
    # i.e. (L^2 + 3L + shift) / a^2 = k^2 * (1 - endom * r)
    # => L(L+3) + shift = (12/r) * (1 - endom * r) = 12/r - 12*endom
    # Let u = L + 3/2, so L(L+3) = u^2 - 9/4.
    u = sp.Symbol('u', positive=True)
    # Express D_l and lam in terms of u = l + 3/2
    D_u = sp.expand(D_l.subs(l, u - sp.Rational(3, 2)))
    lam_u = sp.expand(lam_over_a2.subs(l, u - sp.Rational(3, 2)))
    
    # For a smooth sum S(L) = sum_{l=l_min}^L f(l) using Euler-Maclaurin:
    # S(L) = int_{l_min}^L f(l) dl + (f(L) + f(l_min))/2 + sum_{m>=1} B_{2m}/(2m)! (f^{(2m-1)}(L) - f^{(2m-1)}(l_min))
    # Here we want the asymptotic expansion in r -> 0 (which corresponds to u_max -> infinity)!
    # The upper boundary terms give the heat kernel coefficients b_0, b_2, b_4, b_6...
    # Let U^2 be defined by lam(U) = k^2 * (1 - endom * r), i.e., U^2 = 12/r + const
    shift = sp.simplify(lam_u - u**2)  # constant shift in u^2
    U2 = 12/r * (1 - endom_param * r) - shift
    U = sp.sqrt(U2)
    
    # Note: for Q_n[R_k], integrand is D(u) * (1 - (u^2 + shift)/(U^2 + shift)) * ...
    # Actually simpler: R_k(Delta) = k^2 - (lam_u/a^2 + endom*R) = k^2 * (U^2 - u^2) / (12/r)
    # And dot_R_k(Delta) = 2 * k^2
    # Wait: the lower limit l_min in the heat kernel gives a constant (r^4) or finite-mode exclusion.
    # Let's compute the upper-limit Euler-Maclaurin part of sum_{u <= U} D(u) * (U^2 - u^2) and sum D(u) * 2
    
    def em_upper(expr):
        # Indefinite integral evaluated at u = U, plus (1/2) expr(U) + B2/2 expr'(U) + B4/24 expr'''(U) + B6/720 expr'''''(U)
        val = sp.integrate(expr, u).subs(u, U)
        val += sp.Rational(1, 2) * expr.subs(u, U)
        for m in [1, 2, 3]:
            val += sp.bernoulli(2*m) / sp.factorial(2*m) * sp.diff(expr, u, 2*m - 1).subs(u, U)
        return sp.expand(val)
    
    # Note: (1/V) * 32*pi^2 = 12 / a^4 = 12 * (r/12)^2 * k^4 = (r^2 / 12) * k^4
    # For R_k: k^2 * (r/12) * (U^2 - u^2)
    I_Rk = sp.simplify(6 * (r**2 / 12) * (r / 12) * em_upper(D_u * (U**2 - u**2)))
    I_dRk = sp.simplify(6 * (r**2 / 12) * 2 * em_upper(D_u))
    
    print(f"=== {name} ===")
    print("D(u) =", D_u, "| lam(u) = u^2 +", shift)
    # Since I_Rk is polynomial in U^2 = 12/r - 12*endom - shift (all even powers of U!), check!
    I_Rk_poly = sp.expand(I_Rk.subs(sp.sqrt(U2), U))
    print("6 * Q[R_k] (EM upper)   =", sp.collect(sp.expand(I_Rk), r))
    print("Expected c1             =", sp.expand(c1_expected))
    print("Diff c1                 =", sp.simplify(I_Rk - c1_expected))
    if c2_expected is not None:
        print("6 * Q[dR_k] (EM upper)  =", sp.collect(sp.expand(I_dRk), r))
        print("Diff (c2 - 2*c1)        =", sp.simplify(I_dRk - (c2_expected - 2*c1_expected)))
    print()

# Spin-2 TT
D2 = sp.Rational(5, 6) * (l + 4) * (l - 1) * (2*l + 3)
lam2 = l*(l+3) - 2
c1_opv = 5 + 5*(3*alpha - sp.Rational(1, 2))*r + (15*alpha**2 - 5*alpha - sp.Rational(1, 72))*r**2 + (5*alpha**3 - sp.Rational(5, 2)*alpha**2 - alpha/72 + sp.Rational(311, 9072))*r**3
c2_opv = 40 + 15*(6*alpha - 1)*r + (60*alpha**2 - 20*alpha - sp.Rational(1, 18))*r**2 + (10*alpha**3 - 5*alpha**2 - alpha/36 + sp.Rational(311, 4536))*r**3
check_spin_coeffs("Spin-2 TT", D2, lam2, 2, alpha, c1_opv, c2_opv)

# Spin-1 T (notice OPV divides by 4 + (4*gamma-1)*r, so multiply by 4/6 = 2/3 relative to 6*Q)
D1 = sp.Rational(1, 2) * l * (l + 3) * (2*l + 3)
lam1 = l*(l+3) - 1
c5_opv = 12 + 2*(12*gamma + 1)*r + (12*gamma**2 + 2*gamma - sp.Rational(607, 180))*r**2
check_spin_coeffs("Spin-1 T (ghost)", D1, lam1, 2, gamma, 0)
