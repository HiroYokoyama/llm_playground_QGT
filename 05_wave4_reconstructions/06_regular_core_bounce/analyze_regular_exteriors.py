import sympy as sp
import numpy as np
from scipy import optimize

r, M, l, G0, w, gam, alpha = sp.symbols('r M l G0 w gam alpha', positive=True, real=True)

def kretschmann(F, r_var):
    Fp = sp.diff(F, r_var)
    Fpp = sp.diff(Fp, r_var)
    K = sp.simplify(Fpp**2 + 4*Fp**2/r_var**2 + 4*(1 - F)**2/r_var**4)
    return K, sp.simplify(Fp), sp.simplify(Fpp)

def kretschmann_int_flrw(F, r_var):
    # Matched flat FLRW interior: H^2 = (1 - F)/r^2, dot(H) + H^2 = -F'/(2r)
    Fp = sp.diff(F, r_var)
    K_int = sp.simplify(3*Fp**2/r_var**2 + 12*(1 - F)**2/r_var**4)
    return K_int

def effective_stress_energy(F, r_var):
    # Static spherically symmetric effective fluid (G0 = 1)
    # G^t_t = G^r_r = (r F' + F - 1)/r^2 = -8*pi*rho_eff
    # G^theta_theta = (r F'' + 2 F')/(2 r) = 8*pi*p_t
    Fp = sp.diff(F, r_var)
    Fpp = sp.diff(Fp, r_var)
    rho = sp.simplify((1 - F - r_var*Fp)/(8*sp.pi*r_var**2))
    pr = -rho
    pt = sp.simplify((r_var*Fpp + 2*Fp)/(16*sp.pi*r_var))
    wec_null_t = sp.simplify(rho + pt)
    return rho, pr, pt, wec_null_t

print("="*72)
print("MODEL 1: HAYWARD REGULAR EXTERIOR")
print("="*72)
F_hay = 1 - 2*M*r**2 / (r**3 + 2*l**2*M)
K_hay, Fp_hay, Fpp_hay = kretschmann(F_hay, r)
K_hay_int = kretschmann_int_flrw(F_hay, r)
rho_hay, pr_hay, pt_hay, rpt_hay = effective_stress_energy(F_hay, r)

print("F_Hay(r) =", F_hay)
print("K_Hay(r) =", sp.factor(K_hay))
print("K_Hay(0) =", sp.limit(K_hay, r, 0))
print("K_Hay_series(0) =", sp.series(K_hay, r, 0, 5))
print("K_Hay_inf =", sp.series(K_hay, r, sp.oo, 8))
print("1 - F_Hay(r) =", sp.simplify(1 - F_hay))
print("H^2_Hay(r_b) =", sp.simplify((1 - F_hay)/r**2))
print("rho_Hay(r) =", sp.factor(rho_hay))
print("rho_Hay + p_t =", sp.factor(rpt_hay))
print("rho_Hay(0) =", sp.limit(rho_hay, r, 0))
print("rho_Hay + p_t (0) =", sp.limit(rpt_hay, r, 0))

# Dimensionless Hayward: x = r / (2 M l^2)^(1/3)
# Let a^3 = 2 M l^2. Then 1 - F = (2M/a) x^2 / (x^3 + 1).
# K_Hay(r) = (48 M^2 / a^6) * P(x) / (x^3 + 1)^6
# Since a^6 = 4 M^2 l^4, 48 M^2 / a^6 = 12 / l^4.
x = sp.Symbol('x', positive=True, real=True)
F_hay_x = 1 - x**2/(x**3 + 1)
K_hay_x, _, _ = kretschmann(F_hay_x, x)
print("Dimensionless K_Hay / (1/l^4) (with x = r/(2Ml^2)^(1/3)):")
K_hay_norm = sp.factor(K_hay_x)
print("  K_Hay(r) * l^4 =", K_hay_norm)
print("  At x=0:", sp.limit(K_hay_norm, x, 0))
dK_hay = sp.simplify(sp.diff(K_hay_norm, x))
print("  dK/dx =", sp.factor(dK_hay))
# Check max numerically
K_hay_fn = sp.lambdify(x, K_hay_norm, 'numpy')
xs = np.linspace(0, 10, 10000)
vals = K_hay_fn(xs)
imax = np.argmax(vals)
print(f"  Global max over x in [0, 10]: {vals[imax]:.10f} at x = {xs[imax]:.6f} (at x=0: {K_hay_fn(0.0):.10f})")

# Check horizons for Hayward: F_Hay(r) = 0 => r^3 - 2Mr^2 + 2l^2 M = 0
# Critical M/l: derivative 3r^2 - 4Mr = 0 => r = 4M/3 => (4M/3)^3 - 2M(4M/3)^2 + 2l^2 M = 0
# => -32 M^3/27 + 2 l^2 M = 0 => M_crit = 3*sqrt(3)/4 * l
print(f"  Hayward extremal mass M_crit / l = 3*sqrt(3)/4 = {3*np.sqrt(3)/4:.6f}")

# Numerical table for Hayward with M = 10, l = 1 (and also M = 100, l = 1)
for M_val, l_val in [(10.0, 1.0), (100.0, 1.0)]:
    roots = np.roots([1.0, -2*M_val, 0.0, 2*l_val**2*M_val])
    pos_roots = np.sort([rt.real for rt in roots if abs(rt.imag) < 1e-9 and rt.real > 0])
    Fp_fn = sp.lambdify(r, Fp_hay.subs({M: M_val, l: l_val}), 'numpy')
    print(f"  M={M_val}, l={l_val}: horizons r- = {pos_roots[0]:.6f}, r+ = {pos_roots[1]:.6f}, "
          f"kappa- = {0.5*abs(Fp_fn(pos_roots[0])):.6f}, kappa+ = {0.5*abs(Fp_fn(pos_roots[1])):.6f}")

print("\n" + "="*72)
print("MODEL 2: BONANNO-REUTER ASYMPTOTICALLY-SAFE EXTERIOR")
print("="*72)
G_as = G0 * r**3 / (r**3 + w*G0*(r + gam*G0*M))
F_as = 1 - 2*G_as*M/r
K_as, Fp_as, Fpp_as = kretschmann(F_as, r)
rho_as, pr_as, pt_as, rpt_as = effective_stress_energy(F_as, r)

print("G(r) =", G_as)
print("F_AS(r) =", sp.simplify(F_as))
print("K_AS(0) =", sp.limit(K_as, r, 0))
print("K_AS(0) simplified =", sp.factor(sp.limit(K_as, r, 0)))
print("1 - F_AS(r) =", sp.simplify(1 - F_as))
print("H^2_AS(r_b) =", sp.simplify((1 - F_as)/r**2))
print("rho_AS(0) =", sp.factor(sp.limit(rho_as, r, 0)))
print("rho_AS + p_t (0) =", sp.factor(sp.limit(rpt_as, r, 0)))

# Numerical checks for both w = 1/0.7073 and w = 118/(15*pi), gam = 9/2, G0 = 1
for label, w_val in [("FRG g*=0.7073 (w=1/g*)", 1.0/0.7073), ("Standard BR (w=118/(15*pi))", 118.0/(15.0*np.pi))]:
    gam_val = 4.5
    G0_val = 1.0
    K0 = float(sp.limit(K_as, r, 0).subs({w: w_val, gam: gam_val, G0: G0_val}))
    print(f"\n  {label}: w = {w_val:.6f}, gam = {gam_val}")
    print(f"    Exact K_AS(0) = 96 / (w^2 * gam^2 * G0^2) = {K0:.6f}  (independent of M!)")
    for M_val in [5.0, 10.0, 100.0]:
        K_fn = sp.lambdify(r, K_as.subs({M: M_val, w: w_val, gam: gam_val, G0: G0_val}), 'numpy')
        F_fn = sp.lambdify(r, F_as.subs({M: M_val, w: w_val, gam: gam_val, G0: G0_val}), 'numpy')
        Fp_fn = sp.lambdify(r, Fp_as.subs({M: M_val, w: w_val, gam: gam_val, G0: G0_val}), 'numpy')
        rs = np.concatenate(([0.0], np.logspace(-4, 2.5, 5000)))
        ks = np.array([K0 if rv == 0 else K_fn(rv) for rv in rs])
        imax = np.argmax(ks)
        # horizons: r^3 - 2 M r^2 + w r + w gam M = 0
        rts = np.roots([1.0, -2*M_val, w_val, w_val*gam_val*M_val])
        pos = np.sort([rt.real for rt in rts if abs(rt.imag) < 1e-9 and rt.real > 0])
        h_str = f"r-={pos[0]:.5f}, r+={pos[1]:.5f}, kappa-={0.5*abs(Fp_fn(pos[0])):.5f}, kappa+={0.5*abs(Fp_fn(pos[1])):.5f}" if len(pos)==2 else f"horizons={pos}"
        print(f"    M={M_val:5.1f}: K(0)={K0:.4f}, max K={ks[imax]:.4f} at r={rs[imax]:.4f} | {h_str}")
        # Check if 1 - F_AS(r) ever <= 0
        one_minus_F = 1.0 - F_fn(rs[1:])
        print(f"            min(1 - F_AS(r)) on (0, 316] = {np.min(one_minus_F):.6e}")
        # Also check r_c where F_AS has minimum
        res = optimize.minimize_scalar(F_fn, bounds=(1e-4, 2*M_val), method='bounded')
        print(f"            min F_AS = {res.fun:.6f} at r = {res.x:.6f}")

# Check M_crit for Bonanno-Reuter
print("\n  Check Bonanno-Reuter M_crit (extremal horizon):")
for label, w_val in [("FRG g*=0.7073", 1.0/0.7073), ("Standard BR", 118.0/(15.0*np.pi))]:
    gam_val = 4.5
    def f_min(Mv):
        rts = np.roots([1.0, -2*Mv, w_val, w_val*gam_val*Mv])
        pos = [rt.real for rt in rts if abs(rt.imag) < 1e-9 and rt.real > 0]
        if len(pos) == 0:
            return 1.0
        # derivative 3r^2 - 4Mr + w = 0
        r_ext = (4*Mv + np.sqrt(16*Mv**2 - 12*w_val))/6.0
        return r_ext**3 - 2*Mv*r_ext**2 + w_val*r_ext + w_val*gam_val*Mv
    # find where minimum touches 0
    M_low = np.sqrt(3*w_val)/2.0 + 1e-4
    M_high = 20.0
    M_crit = optimize.brentq(f_min, M_low, M_high)
    print(f"    {label}: M_crit = {M_crit:.6f} M_Pl (using w={w_val:.5f}, gam={gam_val})")

print("\n" + "="*72)
print("MODEL 3A: HYBRID REGULAR-CORE BOUNCE METRIC (PROMPT FORMULA)")
print("F_hyb(r) = 1 - 2 M r^2 / (r^3 + 2 l^2 M) + alpha M^2 r^4 / (r^3 + 2 l^2 M)^2")
print("="*72)
D = r**3 + 2*l**2*M
F_h1 = 1 - 2*M*r**2/D + alpha*M**2*r**4/D**2
K_h1, Fp_h1, Fpp_h1 = kretschmann(F_h1, r)
K_h1_int = kretschmann_int_flrw(F_h1, r)
rho_h1, pr_h1, pt_h1, rpt_h1 = effective_stress_energy(F_h1, r)

print("1 - F_h1(r) =", sp.factor(1 - F_h1))
print("  Zero of 1 - F_h1(r) = 0 for r > 0: 2*(r^3 + 2*l^2*M) = alpha * M * r^2")
print("  Cubic: 2*r^3 - alpha*M*r^2 + 4*l^2*M = 0")
print("K_h1(0) =", sp.limit(K_h1, r, 0))
print("K_h1_int(0) =", sp.limit(K_h1_int, r, 0))
print("rho_h1(0) =", sp.limit(rho_h1, r, 0))
print("rho_h1 + p_t (0) =", sp.limit(rpt_h1, r, 0))
print("K_h1_inf =", sp.series(K_h1, r, sp.oo, 6))

# Check existence of real positive root of 2 r^3 - alpha M r^2 + 4 l^2 M = 0
# Minimum of g(r) = 2 r^3 - alpha M r^2 + 4 l^2 M is at r = alpha*M/3
# g(alpha*M/3) = -alpha^3 M^3 / 27 + 4 l^2 M <= 0 <=> alpha^3 M^2 >= 108 l^2
print("  Existence condition for r_min > 0: alpha^3 * M^2 >= 108 * l^2")
print("  i.e. alpha >= (108 * l^2 / M^2)^(1/3)")

# Numerical study for M = 10, l = 1, alpha = 1.0 (and also alpha = 0.5, M = 100)
for M_val, l_val, a_val in [(10.0, 1.0, 1.0), (10.0, 1.0, 2.0), (100.0, 1.0, 1.0)]:
    rts_b = np.roots([2.0, -a_val*M_val, 0.0, 4.0*l_val**2*M_val])
    pos_b = np.sort([rt.real for rt in rts_b if abs(rt.imag) < 1e-9 and rt.real > 0])
    print(f"\n  Params: M={M_val}, l={l_val}, alpha={a_val} (alpha^3 M^2 = {a_val**3*M_val**2:.1f} vs 108 l^2 = {108*l_val**2:.1f})")
    if len(pos_b) == 0:
        print("    NO real bounce root r_min > 0!")
        continue
    r_bounce_outer = pos_b[-1]
    r_bounce_inner = pos_b[0]
    print(f"    Roots of 1-F=0: r_inner_zero={r_bounce_inner:.6f}, r_min(outer)={r_bounce_outer:.6f}")

    F_fn = sp.lambdify(r, F_h1.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
    Fp_fn = sp.lambdify(r, Fp_h1.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
    Fpp_fn = sp.lambdify(r, Fpp_h1.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
    K_fn = sp.lambdify(r, K_h1.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
    Ki_fn = sp.lambdify(r, K_h1_int.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
    rho_fn = sp.lambdify(r, rho_h1.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
    rpt_fn = sp.lambdify(r, rpt_h1.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')

    # Global max of K_h1
    rs = np.concatenate(([0.0], np.logspace(-4, 2.5, 10000)))
    K0 = float(sp.limit(K_h1, r, 0).subs({M: M_val, l: l_val, alpha: a_val}))
    ks = np.array([K0 if rv == 0 else float(K_fn(rv)) for rv in rs])
    imax = np.argmax(ks)
    print(f"    Global max K_hyb = {ks[imax]:.6f} at r = {rs[imax]:.6f} (K(0) = {K0:.6f})")

    # Check K jump ratio at r_min
    Ke_rm = float(K_fn(r_bounce_outer))
    Ki_rm = float(Ki_fn(r_bounce_outer))
    ratio_rm = Ke_rm / Ki_rm
    print(f"    At r_min={r_bounce_outer:.5f}: K_ext={Ke_rm:.6f}, K_int={Ki_rm:.6f}, Jump K_ext/K_int={ratio_rm:.6f}")

    # Check at r_b = r_min, 0.5 r_min, 0.1 r_min, 0.01 r_min, 0
    for frac in [1.0, 0.5, 0.1, 0.01, 0.0]:
        rb = frac * r_bounce_outer
        if rb == 0.0:
            Ke = K0
            Ki = float(sp.limit(K_h1_int, r, 0).subs({M: M_val, l: l_val, alpha: a_val}))
            rh = float(sp.limit(rho_h1, r, 0).subs({M: M_val, l: l_val, alpha: a_val}))
            rp = float(sp.limit(rpt_h1, r, 0).subs({M: M_val, l: l_val, alpha: a_val}))
            Fv = 1.0
        else:
            Ke = float(K_fn(rb))
            Ki = float(Ki_fn(rb))
            rh = float(rho_fn(rb))
            rp = float(rpt_fn(rb))
            Fv = float(F_fn(rb))
        print(f"      r_b = {frac:4.2f} r_min ({rb:8.5f}): F={Fv:9.5f}, 1-F={1-Fv:9.5f}, K_ext={Ke:10.4f}, K_int={Ki:10.4f}, K_e/K_i={Ke/Ki:7.4f}, rho={rh:9.5f}, rho+pt={rp:9.5f}")

    # Check horizons F_h1(r) = 0
    # Wait: F_h1 = 0 => (r^3 + 2 l^2 M)^2 - 2 M r^2 (r^3 + 2 l^2 M) + alpha M^2 r^4 = 0
    # Expand polynomial in r of degree 6
    poly_expr = sp.Poly(sp.expand(D**2 - 2*M*r**2*D + alpha*M**2*r**4).subs({M: M_val, l: l_val, alpha: a_val}), r)
    hrts = np.roots(poly_expr.all_coeffs())
    hpos = np.sort([rt.real for rt in hrts if abs(rt.imag) < 1e-8 and rt.real > 0])
    print(f"    Horizons: {hpos}")
    for hh in hpos:
        print(f"      r_h = {hh:.6f}, |F'(r_h)|/2 (kappa) = {0.5*abs(float(Fp_fn(hh))):.6f}")
    # Check WEC/NEC in core (r=0 to r_min)
    rc_grid = np.linspace(1e-4, r_bounce_outer*1.5, 2000)
    rho_min = np.min(rho_fn(rc_grid))
    rpt_min = np.min(rpt_fn(rc_grid))
    print(f"    On [0, 1.5 r_min]: min rho_eff = {rho_min:.6f}, min (rho_eff + p_t) = {rpt_min:.6f}")

print("\n" + "="*72)
print("MODEL 3B: LMYZ-ASYMPTOTIC REGULAR-CORE VARIANT")
print("F_hyb2(r) = 1 - 2 M r^2 / (r^3 + 2 l^2 M) + alpha M^2 r^2 / (r^3 + 2 l^2 M)^2")
print("="*72)
F_h2 = 1 - 2*M*r**2/D + alpha*M**2*r**2/D**2
K_h2, Fp_h2, Fpp_h2 = kretschmann(F_h2, r)
K_h2_int = kretschmann_int_flrw(F_h2, r)
rho_h2, pr_h2, pt_h2, rpt_h2 = effective_stress_energy(F_h2, r)

print("1 - F_h2(r) =", sp.factor(1 - F_h2))
print("  Zero of 1 - F_h2(r) = 0 for r > 0: r^3 = alpha*M/2 - 2*l^2*M")
print("  EXACT r_min = (M * (alpha/2 - 2*l^2))^(1/3)  [exists iff alpha > 4*l^2]")
print("K_h2(0) =", sp.factor(sp.limit(K_h2, r, 0)))
print("K_h2_inf =", sp.series(K_h2, r, sp.oo, 8))

# Test M = 10, l = 1, alpha = 10 (so alpha/2 - 2 l^2 = 3 > 0)
M_val, l_val, a_val = 10.0, 1.0, 10.0
r_min2 = (M_val * (a_val/2.0 - 2.0*l_val**2))**(1.0/3.0)
K2_fn = sp.lambdify(r, K_h2.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
K2i_fn = sp.lambdify(r, K_h2_int.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
F2_fn = sp.lambdify(r, F_h2.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
Fp2_fn = sp.lambdify(r, Fp_h2.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
rho2_fn = sp.lambdify(r, rho_h2.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
rpt2_fn = sp.lambdify(r, rpt_h2.subs({M: M_val, l: l_val, alpha: a_val}), 'numpy')
K2_0 = float(sp.limit(K_h2, r, 0).subs({M: M_val, l: l_val, alpha: a_val}))
rs = np.concatenate(([0.0], np.logspace(-4, 2.5, 10000)))
ks2 = np.array([K2_0 if rv == 0 else float(K2_fn(rv)) for rv in rs])
imax2 = np.argmax(ks2)
print(f"\n  Params: M={M_val}, l={l_val}, alpha={a_val}")
print(f"    Exact r_min = {r_min2:.6f}")
print(f"    K_hyb2(0) = {K2_0:.6f}, global max K_hyb2 = {ks2[imax2]:.6f} at r = {rs[imax2]:.6f}")
print(f"    At r_min: K_ext = {float(K2_fn(r_min2)):.6f}, K_int = {float(K2i_fn(r_min2)):.6f}, Jump K_ext/K_int = {float(K2_fn(r_min2))/float(K2i_fn(r_min2)):.6f}")
for frac in [1.0, 0.5, 0.1, 0.01, 0.0]:
    rb = frac * r_min2
    if rb == 0.0:
        Ke, Ki, Fv = K2_0, float(sp.limit(K_h2_int, r, 0).subs({M: M_val, l: l_val, alpha: a_val})), 1.0
        rh, rp = float(sp.limit(rho_h2, r, 0).subs({M: M_val, l: l_val, alpha: a_val})), float(sp.limit(rpt_h2, r, 0).subs({M: M_val, l: l_val, alpha: a_val}))
    else:
        Ke, Ki, Fv = float(K2_fn(rb)), float(K2i_fn(rb)), float(F2_fn(rb))
        rh, rp = float(rho2_fn(rb)), float(rpt2_fn(rb))
    print(f"      r_b = {frac:4.2f} r_min ({rb:8.5f}): F={Fv:9.5f}, 1-F={1-Fv:9.5f}, K_ext={Ke:10.4f}, K_int={Ki:10.4f}, K_e/K_i={Ke/Ki:7.4f}, rho={rh:9.5f}, rho+pt={rp:9.5f}")
