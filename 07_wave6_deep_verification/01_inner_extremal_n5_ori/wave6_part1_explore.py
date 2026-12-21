import sympy as sp
import numpy as np
from scipy.optimize import minimize_scalar, brentq

r, M, r_m, r_p, r_min, a, d = sp.symbols('r M r_m r_p r_min a d', positive=True, real=True)

P5 = (r - r_m)**3 * (r - r_p) * (r + a)
D4 = 2 * M * r**2 * (r - r_min) * (r + d)
Q5 = P5 + D4
F5 = P5 / Q5

# Asymptotic expansion in 1/r
inv_r = sp.symbols('u', positive=True, real=True)
F5_u = sp.simplify(F5.subs(r, 1/inv_r))
series_u = sp.series(F5_u, inv_r, 0, 5).removeO()
print("=== Asymptotic series of F5(1/u) ===")
for k in range(5):
    coeff = sp.simplify(series_u.coeff(inv_r, k))
    print(f"  u^{k} (1/r^{k}): {coeff}")

# Enforce r_p = 2M and c2 = 0
c2_expr = sp.simplify(series_u.coeff(inv_r, 2).subs(r_p, 2*M))
a_sol = sp.solve(c2_expr, a)[0]
print(f"\n=== Exact solution for c2 = 0 (with r_p = 2M) ===")
print(f"  a = {sp.simplify(a_sol)}")

c3_expr = sp.simplify(series_u.coeff(inv_r, 3).subs({r_p: 2*M, a: a_sol}))
print(f"  c3 = {sp.factor(c3_expr)}")

F5_exact = F5.subs({r_p: 2*M, a: a_sol})
# Check derivatives at r = r_m
F5_p = sp.diff(F5_exact, r)
F5_pp = sp.diff(F5_p, r)
F5_ppp = sp.diff(F5_pp, r)
print("\n=== Triple-root check at r = r_m ===")
print("  F5(r_m)   =", sp.simplify(F5_exact.subs(r, r_m)))
print("  F5'(r_m)  =", sp.simplify(F5_p.subs(r, r_m)))
print("  F5''(r_m) =", sp.simplify(F5_pp.subs(r, r_m)))
F5_ppp_rm = sp.simplify(F5_ppp.subs(r, r_m))
print("  F5'''(r_m) =", sp.factor(F5_ppp_rm))

# Check core F5(0), F5'(0), F5''(0), K(0)
F5_0 = sp.simplify(F5_exact.subs(r, 0))
F5_p_0 = sp.simplify(F5_p.subs(r, 0))
F5_pp_0 = sp.simplify(F5_pp.subs(r, 0))
print("\n=== Core check at r = 0 ===")
print("  F5(0)   =", F5_0)
print("  F5'(0)  =", F5_p_0)
print("  F5''(0) =", sp.factor(F5_pp_0))
K0 = sp.simplify(F5_pp_0**2 + 4*F5_pp_0**2 + 4*(F5_pp_0/2)**2)
print("  K(0)    =", sp.factor(K0))

# Outer horizon surface gravity kappa_+ / kappa_Schw (where kappa_Schw = 1/(4M))
kp_ratio = sp.simplify(4*M * sp.Rational(1,2) * F5_p.subs(r, 2*M))
print("\n=== Outer horizon surface gravity ratio kappa_+/kappa_Schw ===")
print("  kappa_+/kappa_Schw =", sp.factor(kp_ratio))

# Numerical check across several values of d for M=10 and M=100
def eval_model(M_val, d_val, ell=1.0):
    rm_val = (2.0 * ell**2 * M_val)**(1.0/3.0)
    rmin_val = 0.5 * rm_val
    rp_val = 2.0 * M_val
    a_val = float(a_sol.subs({M: M_val, r_m: rm_val, r_min: rmin_val, d: d_val}))

    def P(rv): return (rv - rm_val)**3 * (rv - rp_val) * (rv + a_val)
    def D(rv): return 2.0 * M_val * rv**2 * (rv - rmin_val) * (rv + d_val)
    def Q(rv): return P(rv) + D(rv)

    # Check Q > 0 everywhere on [0, 3*M]
    r_grid = np.concatenate([
        np.linspace(0, rm_val*2, 5000),
        np.linspace(rm_val*2, rp_val*1.5, 5000),
        np.linspace(rp_val*1.5, rp_val*10, 1000)
    ])
    Q_vals = Q(r_grid)
    min_Q = np.min(Q_vals)
    r_at_min_Q = r_grid[np.argmin(Q_vals)]
    # Refine min_Q near r_at_min_Q
    if r_at_min_Q > 0:
        res = minimize_scalar(Q, bounds=(max(0, r_at_min_Q - rm_val*0.5), r_at_min_Q + rm_val*0.5), method='bounded')
        if res.fun < min_Q:
            min_Q = res.fun
            r_at_min_Q = res.x

    # Check F(r) numerically and derivatives via sympy lambdify
    f_expr = F5_exact.subs({M: M_val, r_m: rm_val, r_min: rmin_val, d: d_val})
    fp_expr = sp.diff(f_expr, r)
    fpp_expr = sp.diff(fp_expr, r)
    f_fn = sp.lambdify(r, f_expr, 'numpy')
    fp_fn = sp.lambdify(r, fp_expr, 'numpy')
    fpp_fn = sp.lambdify(r, fpp_expr, 'numpy')

    kp = float(kp_ratio.subs({M: M_val, r_m: rm_val, r_min: rmin_val, d: d_val}))
    c3 = float(c3_expr.subs({M: M_val, r_m: rm_val, r_min: rmin_val, d: d_val}))
    fppp_rm = float(F5_ppp_rm.subs({M: M_val, r_m: rm_val, r_min: rmin_val, d: d_val}))
    k0 = float(K0.subs({M: M_val, r_m: rm_val, r_min: rmin_val, d: d_val}))

    # WEC/NEC: rho = (1 - F - r F')/(8 pi r^2), p_r = -rho, p_t = -(r F'' + 2 F')/(16 pi r)
    # NEC: rho + p_t >= 0 <=> 2(1 - F) - r^2 F'' - 4 r F' >= 0 (wait let's double check)
    # WEC: rho >= 0 AND rho + p_t >= 0
    return {
        'd': d_val, 'a': a_val, 'min_Q': min_Q, 'r_minQ': r_at_min_Q,
        'kp_ratio': kp, 'c3': c3, 'Fppp_rm': fppp_rm, 'K0': k0
    }

print("\n=== Scanning d values for M=10, ell=1 (r_m = 20^(1/3) = {:.4f}) ===".format(20**(1/3)))
for dv in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]:
    info = eval_model(10.0, dv)
    print(f"  d={dv:5.1f} | a={info['a']:7.3f} | min_Q={info['min_Q']:12.3e} @r={info['r_minQ']:6.3f} | kp/kS={info['kp_ratio']:.6f} | c3={info['c3']:10.2f} | F'''(r-)={info['Fppp_rm']:10.4e} | K(0)={info['K0']:.4e}")

print("\n=== Scanning d values for M=100, ell=1 (r_m = 200^(1/3) = {:.4f}) ===".format(200**(1/3)))
for dv in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
    info = eval_model(100.0, dv)
    print(f"  d={dv:5.1f} | a={info['a']:7.3f} | min_Q={info['min_Q']:12.3e} @r={info['r_minQ']:6.3f} | kp/kS={info['kp_ratio']:.6f} | c3={info['c3']:10.2f} | F'''(r-)={info['Fppp_rm']:10.4e} | K(0)={info['K0']:.4e}")
