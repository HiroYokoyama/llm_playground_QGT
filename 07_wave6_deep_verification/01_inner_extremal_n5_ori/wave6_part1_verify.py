import sympy as sp
import numpy as np
from scipy.optimize import minimize_scalar

r, M, r_m, r_p, r_min = sp.symbols('r M r_m r_p r_min', positive=True, real=True)

# === Symbolic formulas ===
P4 = (r - r_m)**3 * (r - r_p)
D3 = 2 * M * r**2 * (r - r_min)
Q4 = P4 + D3
F4 = (P4 / Q4).subs(r_p, 2*M)

a5 = 3*r_m - r_min
P5 = (r - r_m)**3 * (r - r_p) * (r + a5)
D4 = 2 * M * r**3 * (r - r_min)
Q5 = P5 + D4
F5 = (P5 / Q5).subs(r_p, 2*M)

# Purely symbolic checks (fast!)
u = sp.symbols('u', positive=True, real=True)
ser4 = sp.series(F4.subs(r, 1/u), u, 0, 4).removeO()
ser5 = sp.series(F5.subs(r, 1/u), u, 0, 5).removeO()
print("=== Symbolic asymptotics F4 (n=4) ===")
for k in range(4):
    print(f"  u^{k}: {sp.factor(ser4.coeff(u, k))}")
print("=== Symbolic asymptotics F5 (n=5, d=0) ===")
for k in range(5):
    print(f"  u^{k}: {sp.factor(ser5.coeff(u, k))}")

F5_p_sym = sp.diff(F5, r)
F5_pp_sym = sp.diff(F5_p_sym, r)
F5_ppp_sym = sp.diff(F5_pp_sym, r)
print("\n=== Symbolic F5 properties ===")
print("  F5(r_m)   =", sp.simplify(F5.subs(r, r_m)))
print("  F5'(r_m)  =", sp.simplify(F5_p_sym.subs(r, r_m)))
print("  F5''(r_m) =", sp.simplify(F5_pp_sym.subs(r, r_m)))
print("  F5'''(r_m)=", sp.factor(F5_ppp_sym.subs(r, r_m)))
print("  kappa_+/kappa_Schw =", sp.factor(2*M*F5_p_sym.subs(r, 2*M)))
print("  F5(0) =", sp.simplify(F5.subs(r, 0)), ", F5'(0) =", sp.simplify(F5_p_sym.subs(r, 0)), ", F5''(0) =", sp.simplify(F5_pp_sym.subs(r, 0)), ", F5'''(0) =", sp.factor(F5_ppp_sym.subs(r, 0)))

# Also compute lambdified numeric functions for F, F', F''
def poly_derivs_and_eval(P_poly_coeffs, Q_poly_coeffs, rv):
    # P(r), Q(r) as np.poly1d
    P = np.poly1d(P_poly_coeffs)
    Q = np.poly1d(Q_poly_coeffs)
    Pp = P.deriv()
    Ppp = Pp.deriv()
    Qp = Q.deriv()
    Qpp = Qp.deriv()
    pv, ppv, pppv = P(rv), Pp(rv), Ppp(rv)
    qv, qpv, qppv = Q(rv), Qp(rv), Qpp(rv)
    f = pv / qv
    fp = (ppv * qv - pv * qpv) / (qv**2)
    fpp = (pppv * qv - pv * qppv) / (qv**2) - 2.0 * qpv * fp / qv
    return f, fp, fpp

def eval_full(name, P_expr, Q_expr, F_expr, M_val, ell=1.0):
    rm_val = (2.0 * ell**2 * M_val)**(1.0/3.0)
    rmin_val = 0.5 * rm_val
    subs = {M: M_val, r_m: rm_val, r_min: rmin_val, r_p: 2.0*M_val}

    P_coeffs = [float(c) for c in sp.Poly(sp.expand(P_expr.subs(subs)), r).all_coeffs()]
    Q_coeffs = [float(c) for c in sp.Poly(sp.expand(Q_expr.subs(subs)), r).all_coeffs()]
    roots = np.roots(Q_coeffs)
    real_nonneg_roots = [float(rt.real) for rt in roots if abs(rt.imag) < 1e-8 and rt.real >= -1e-10]

    # Asymptotic coeffs via polynomial long division / sympy on exact symbols
    ser = sp.series(F_expr.subs(r, 1/u), u, 0, 5).removeO()
    c1 = float(ser.coeff(u, 1).subs(subs))
    c2 = float(ser.coeff(u, 2).subs(subs))
    c3 = float(ser.coeff(u, 3).subs(subs))
    c4 = float(ser.coeff(u, 4).subs(subs))

    # Horizons
    f_rm, fp_rm, fpp_rm = poly_derivs_and_eval(P_coeffs, Q_coeffs, rm_val)
    # Third derivative at r_m numerically via exact formula using P'''(r_m)/Q(r_m)
    P_p = np.poly1d(P_coeffs)
    Q_p = np.poly1d(Q_coeffs)
    fppp_rm = float(P_p.deriv(3)(rm_val) / Q_p(rm_val))
    km = 0.5 * abs(fp_rm)

    f_rp, fp_rp, _ = poly_derivs_and_eval(P_coeffs, Q_coeffs, 2.0*M_val)
    kp = 0.5 * fp_rp
    kp_ratio = kp / (1.0 / (4.0 * M_val))

    # Core and bounce
    f_0, fp_0, fpp_0 = poly_derivs_and_eval(P_coeffs, Q_coeffs, 0.0)
    f_rmin, _, _ = poly_derivs_and_eval(P_coeffs, Q_coeffs, rmin_val)
    # K(0) = 6 * F''(0)^2 since F(r) = 1 + (F''(0)/2) r^2 + ...
    K0 = 6.0 * (fpp_0**2)

    r_grid = np.concatenate([
        np.geomspace(1e-4, rmin_val, 3000),
        np.linspace(rmin_val, 2*rm_val, 5000),
        np.linspace(2*rm_val, 3*M_val, 5000)
    ])
    fv, fpv, fppv = poly_derivs_and_eval(P_coeffs, Q_coeffs, r_grid)
    Kv = fppv**2 + 4.0*(fpv/r_grid)**2 + 4.0*((1.0 - fv)/(r_grid**2))**2
    idx_maxK = int(np.argmax(Kv))
    maxK = float(Kv[idx_maxK])
    r_maxK = float(r_grid[idx_maxK])
    lo = max(1e-6, float(r_grid[max(0, idx_maxK-3)]))
    hi = float(r_grid[min(len(r_grid)-1, idx_maxK+3)])
    def negK(x):
        fx, fpx, fppx = poly_derivs_and_eval(P_coeffs, Q_coeffs, x)
        return -(fppx**2 + 4.0*(fpx/x)**2 + 4.0*((1.0 - fx)/(x**2))**2)
    res_K = minimize_scalar(negK, bounds=(lo, hi), method='bounded')
    if -res_K.fun > maxK:
        maxK = float(-res_K.fun)
        r_maxK = float(res_K.x)

    # WEC / NEC (units 8*pi=1):
    # rho = (1 - F - r F') / r^2
    # rho + p_r = 0 identically
    # rho + p_t = (2(1 - F) + r^2 F'') / (2 r^2)
    rho_v = (1.0 - fv - r_grid*fpv) / (r_grid**2)
    rpp_v = (2.0*(1.0 - fv) + (r_grid**2)*fppv) / (2.0 * r_grid**2)

    # Check also large r up to 100*M
    r_far = np.linspace(3*M_val, 100*M_val, 2000)
    ff, fpf, fppf = poly_derivs_and_eval(P_coeffs, Q_coeffs, r_far)
    rho_far = (1.0 - ff - r_far*fpf) / (r_far**2)
    rpp_far = (2.0*(1.0 - ff) + (r_far**2)*fppf) / (2.0 * r_far**2)
    r_all = np.concatenate([r_grid, r_far])
    rho_all = np.concatenate([rho_v, rho_far])
    rpp_all = np.concatenate([rpp_v, rpp_far])

    def find_intervals(mask, rg):
        intervals = []
        in_seg = False
        start = None
        for i, m in enumerate(mask):
            if m and not in_seg:
                in_seg = True
                start = float(rg[i])
            elif not m and in_seg:
                in_seg = False
                intervals.append((start, float(rg[i-1])))
        if in_seg:
            intervals.append((start, float(rg[-1])))
        return intervals

    print(f"\n================ {name} | M={M_val}, ell={ell} ================")
    print(f"  r_- = {rm_val:.6f}, r_min = {rmin_val:.6f}, r_+ = {2*M_val:.6f}")
    print(f"  Q(r) non-neg real roots: {real_nonneg_roots}")
    print(f"  Q(r) all roots: {[complex(round(z.real,4), round(z.imag,4)) for z in roots]}")
    print(f"  Asymptotics: c1 = {c1:.6f}, c2 = {c2:.3e}, c3 = {c3:.4f}, c4 = {c4:.4f}")
    print(f"  F(r_-)={f_rm:.2e}, F'(r_-)={fp_rm:.2e}, F''(r_-)={fpp_rm:.2e}, kappa_-={km:.2e}")
    print(f"  F'''(r_-) = {fppp_rm:.6f}")
    print(f"  F(r_+)={f_rp:.2e}, kappa_+={kp:.6f}, kappa_+/kappa_Schw={kp_ratio:.6f}")
    print(f"  F(0)={f_0:.6f}, F'(0)={fp_0:.2e}, F''(0)={fpp_0:.2e}, F(r_min)={f_rmin:.6f}")
    print(f"  K(0)={K0:.6f}, max K={maxK:.6f} at r={r_maxK:.6f}")
    print(f"  rho >= 0:         {[(round(a,4), round(b,4)) for a,b in find_intervals(rho_all >= 0, r_all)]}")
    print(f"  NEC (rho+p_t>=0): {[(round(a,4), round(b,4)) for a,b in find_intervals(rpp_all >= 0, r_all)]}")
    print(f"  WEC:              {[(round(a,4), round(b,4)) for a,b in find_intervals((rho_all >= 0) & (rpp_all >= 0), r_all)]}")

eval_full("F_IE-hyb (n=4, Wave 5)", P4, Q4, F4, 10.0)
eval_full("F_5 (n=5, d=0, c2=0)", P5, Q5, F5, 10.0)
eval_full("F_IE-hyb (n=4, Wave 5)", P4, Q4, F4, 100.0)
eval_full("F_5 (n=5, d=0, c2=0)", P5, Q5, F5, 100.0)
