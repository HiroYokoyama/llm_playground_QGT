import numpy as np
import sympy as sp

N_sym = sp.Symbol('N')
Lam_val = sp.Integer(3)
q1_val = sp.Integer(10)

def get_robin_data(beta_rat):
    Lam, q1, beta = sp.symbols('Lam q1 beta')
    SR = (Lam**2 * N_sym**4 + 6*Lam**2*beta*N_sym**3 - 18*Lam*q1*N_sym**2 - 54*Lam*beta*q1*N_sym
          + 108*N_sym**2 + 162*beta*N_sym - 27*q1**2) / (18 * (2*N_sym + 3*beta))
    SR_b = sp.together(SR.subs({Lam: Lam_val, q1: q1_val, beta: beta_rat}))
    dSR_b = sp.cancel(sp.diff(SR_b, N_sym))
    d2SR_b = sp.cancel(sp.diff(dSR_b, N_sym))
    num, den = sp.fraction(dSR_b)
    poly = sp.Poly(num, N_sym)
    print(f"  deg(num(dS_R/dN)) = {poly.degree()}, den = {den}")
    # Also decompose S_R = poly3(N) + R / (2N + 3*beta)
    p_num, p_den = sp.fraction(SR_b)
    quot, rem = sp.div(sp.Poly(p_num, N_sym), sp.Poly(p_den, N_sym))
    print(f"  S_R/(2pi^2) = {sp.expand(quot.as_expr())} + ({rem.as_expr()}) / ({p_den})")
    coeffs = [complex(c.evalf()) for c in poly.all_coeffs()]
    f = sp.lambdify(N_sym, SR_b, 'numpy')
    df = sp.lambdify(N_sym, dSR_b, 'numpy')
    d2f = sp.lambdify(N_sym, d2SR_b, 'numpy')
    roots = np.roots(coeffs)
    saddles = []
    for r in roots:
        z = complex(r)
        for _ in range(50):
            z = z - df(z) / d2f(z)
        saddles.append(z)
    saddles.sort(key=lambda z: (round(z.real, 5), round(z.imag, 5)))
    return saddles, f, df, d2f, SR_b, dSR_b

# Also check the exact algebraic structure of the 4 saddles!
Lam, q1, beta = sp.symbols('Lam q1 beta')
SR_gen = (Lam**2 * N_sym**4 + 6*Lam**2*beta*N_sym**3 - 18*Lam*q1*N_sym**2 - 54*Lam*beta*q1*N_sym
          + 108*N_sym**2 + 162*beta*N_sym - 27*q1**2) / (18 * (2*N_sym + 3*beta))
dSR_gen = sp.factor(sp.diff(SR_gen, N_sym))
print("Factored dS_R/dN =", dSR_gen)
print("At Lam=3, q1=10:", sp.factor(dSR_gen.subs({Lam: 3, q1: 10})))

for beta_rat in [sp.Rational(1,10), sp.Rational(3,10), sp.Rational(1,2)]:
    beta_val = float(beta_rat)
    print(f"\n================ beta = {beta_val}  (N_pole = {-1.5*beta_val:.3f}) ================")
    saddles, f, df, d2f, _, _ = get_robin_data(beta_rat)
    for idx, s in enumerate(saddles):
        val = f(s)
        h = (1j * val).real
        dd = d2f(s)
        phi = np.angle(1j * dd)
        theta_J = 0.5 * (np.pi - phi)
        theta_K = 0.5 * (-phi)
        print(f"  s{idx}: N = {s.real:+.6f} {s.imag:+.6f}j | |dS_R|={abs(df(s)):.2e} | "
              f"h/(2pi^2) = {h:+.6f} | Re(S)/(2pi^2) = {val.real:+.6f} | "
              f"theta_J = {np.degrees(theta_J):+6.1f} deg | theta_K = {np.degrees(theta_K):+6.1f} deg")
