import sympy as sp
import numpy as np

r, M, l, alpha = sp.symbols('r M l alpha', positive=True, real=True)
D = r**3 + 2*l**2*M

def kretschmann(F, r_var):
    Fp = sp.diff(F, r_var)
    Fpp = sp.diff(Fp, r_var)
    return sp.simplify(Fpp**2 + 4*Fp**2/r_var**2 + 4*(1 - F)**2/r_var**4), sp.simplify(Fp), sp.simplify(Fpp)

def kretschmann_int_flrw(F, r_var):
    Fp = sp.diff(F, r_var)
    return sp.simplify(3*Fp**2/r_var**2 + 12*(1 - F)**2/r_var**4)

# 1. Exact Model 3B jump ratio at r_min = (M*(alpha/2 - 2*l^2))^(1/3)
F_h2 = 1 - 2*M*r**2/D + alpha*M**2*r**2/D**2
K_h2, Fp_h2, Fpp_h2 = kretschmann(F_h2, r)
K_h2_int = kretschmann_int_flrw(F_h2, r)
rm_expr = (M*(alpha/2 - 2*l**2))**sp.Rational(1, 3)
# Substitute r^3 = M*(alpha/2 - 2*l^2) via dummy symbol
u = sp.Symbol('u', positive=True)
# Note r * F''(r) / F'(r) is rational in r^3
ratio_expr = sp.simplify((K_h2 / K_h2_int).subs(r, rm_expr))
print("Model 3B EXACT jump ratio K_ext(r_min)/K_int(r_min):")
print(" ", sp.factor(ratio_expr))
# Check limit l -> 0 (should be 40/3!)
print("  Limit l -> 0:", sp.limit(ratio_expr, l, 0))
# Check limit alpha -> 4*l^2+ (near threshold)
eps = sp.Symbol('eps', positive=True)
print("  Limit alpha -> 4*l^2 + eps:", sp.limit(ratio_expr.subs(alpha, 4*l**2 + eps), eps, 0))

# 2. Sub-extremal Model 3A: M=100, l=1, alpha=0.5 (Q^2/M^2 = 0.5 < 1)
print("\n" + "="*72)
print("SUB-EXTREMAL MODEL 3A: M=100, l=1, alpha=0.5")
print("="*72)
F_h1 = 1 - 2*M*r**2/D + alpha*M**2*r**4/D**2
K_h1, Fp_h1, Fpp_h1 = kretschmann(F_h1, r)
K_h1_int = kretschmann_int_flrw(F_h1, r)

M_val, l_val, a_val = 100.0, 1.0, 0.5
rts_b = np.roots([2.0, -a_val*M_val, 0.0, 4.0*l_val**2*M_val])
pos_b = np.sort([rt.real for rt in rts_b if abs(rt.imag) < 1e-9 and rt.real > 0])
r_in_b, r_out_b = pos_b[0], pos_b[-1]
print(f"alpha^3 M^2 = {a_val**3 * M_val**2:.1f} vs 108 l^2 = {108*l_val**2:.1f}")
print(f"Bounce zeros of 1-F=0: r_inner={r_in_b:.6f}, r_min={r_out_b:.6f}")

poly_expr = sp.Poly(sp.expand(D**2 - 2*M*r**2*D + alpha*M**2*r**4).subs({M: M_val, l: l_val, alpha: a_val}), r)
hrts = np.roots(poly_expr.all_coeffs())
hpos = np.sort([rt.real for rt in hrts if abs(rt.imag) < 1e-8 and rt.real > 0])
Fp1_fn = sp.lambdify(r, Fp_h1.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
K1_fn = sp.lambdify(r, K_h1.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
K1i_fn = sp.lambdify(r, K_h1_int.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
print("Horizons:", [float(h) for h in hpos])
for h in hpos:
    print(f"  r_h = {float(h):.6f}, kappa = |F'(r_h)|/2 = {0.5*abs(float(Fp1_fn(float(h)))):.6f}")

rs = np.concatenate(([0.0], np.logspace(-4, 2.6, 10000)))
ks = np.array([24.0 if rv == 0 else float(K1_fn(rv)) for rv in rs])
imax = np.argmax(ks)
print(f"Global max K = {ks[imax]:.6f} at r = {rs[imax]:.6f}")
print(f"At r_min={r_out_b:.5f}: K_ext={float(K1_fn(r_out_b)):.6e}, K_int={float(K1i_fn(r_out_b)):.6e}, Jump={float(K1_fn(r_out_b))/float(K1i_fn(r_out_b)):.6f}")

# 3. Sub-extremal Model 3B: M=100, l=1, alpha=10 and M=100, l=1, alpha=5
print("\n" + "="*72)
print("SUB-EXTREMAL MODEL 3B: M=100, l=1")
print("="*72)
for a_val in [5.0, 10.0]:
    r_m = (M_val*(a_val/2.0 - 2.0*l_val**2))**(1.0/3.0)
    poly_h2 = sp.Poly(sp.expand(D**2 - 2*M*r**2*D + alpha*M**2*r**2).subs({M: M_val, l: l_val, alpha: a_val}), r)
    hrts = np.roots(poly_h2.all_coeffs())
    hpos = np.sort([rt.real for rt in hrts if abs(rt.imag) < 1e-8 and rt.real > 0])
    Fp2_fn = sp.lambdify(r, Fp_h2.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
    K2_fn = sp.lambdify(r, K_h2.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
    K2i_fn = sp.lambdify(r, K_h2_int.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
    K2_0 = 3.0*(-a_val + 4.0*l_val**2)**2/(2.0*l_val**8)
    print(f"\n  alpha={a_val}: r_min={r_m:.6f}, K(0)={K2_0:.4f}, Jump={float(K2_fn(r_m))/float(K2i_fn(r_m)):.6f}")
    print(f"    Horizons: {[round(float(h),6) for h in hpos]}")
    for h in hpos:
        print(f"      r_h = {float(h):.6f}, kappa = |F'(r_h)|/2 = {0.5*abs(float(Fp2_fn(float(h)))):.6f}")
    # Max K
    rs2 = np.concatenate(([0.0], np.logspace(-4, 2.5, 10000)))
    ks2 = np.array([K2_0 if rv == 0 else float(K2_fn(rv)) for rv in rs2])
    im = np.argmax(ks2)
    print(f"    Global max K = {ks2[im]:.6f} at r = {rs2[im]:.6f}")

# 4. Proper time divergence check for Model 1 & Model 2
print("\n" + "="*72)
print("PROPER TIME TO r -> 0 (MODEL 1 & MODEL 2)")
print("="*72)
print("Model 1 (Hayward): near r->0, 1 - F_Hay(r) = r^2 / l^2 + O(r^5)")
print("  dot(r_b) = -sqrt(1 - F_Hay(r_b)) ~ -r_b / l  =>  tau(r_b) ~ -l * ln(r_b) -> +inf as r_b -> 0+")
print("Model 2 (Bonanno-Reuter AS): near r->0, 1 - F_AS(r) = 2*r^2 / (w*gam*G0) + O(r^3)")
print("  dot(r_b) ~ -sqrt(2/(w*gam*G0)) * r_b  =>  tau(r_b) ~ -sqrt(w*gam*G0/2) * ln(r_b) -> +inf as r_b -> 0+")
