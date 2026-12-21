import math
import numpy as np
from scipy import optimize, integrate

# Check if sympy / mpmath are available
HAS_MPMATH = False
try:
    import mpmath as mp
    mp.mp.dps = 80
    HAS_MPMATH = True
except ImportError:
    pass

HAS_SYMPY = False
try:
    import sympy as sp
    HAS_SYMPY = True
except ImportError:
    pass

print(f"HAS_MPMATH={HAS_MPMATH}, HAS_SYMPY={HAS_SYMPY}")

# ==============================================================================
# 1. BLACK HOLE SHADOW & RINGDOWN QNMs FOR F_5(r)
# ==============================================================================
print("\n" + "="*80)
print("PART 1: F_5(r) BLACK HOLE SHADOW & RINGDOWN QNMs")
print("="*80)

if HAS_SYMPY:
    r, M_s, rm, rmin, ell = sp.symbols('r M r_m r_min ell', positive=True)
    num = (r - rm)**3 * (r - 2*M_s) * (r + 3*rm - rmin)
    den = num + 2*M_s * r**3 * (r - rmin)
    F5_sym = num / den
    # Substitute rmin = rm / 2
    F5_sub = F5_sym.subs(rmin, rm/2)
    # Series expansion at r -> infinity (set u = 1/r)
    u = sp.symbols('u', positive=True)
    F5_u = F5_sub.subs(r, 1/u)
    ser = sp.series(F5_u, u, 0, 6).removeO()
    print("\nAsymptotic expansion of F_5(r) as r -> inf (with r_min = 0.5*r_-):")
    for k in range(6):
        coeff = sp.simplify(ser.coeff(u, k))
        print(f"  u^{k} (1/r^{k}): {coeff}")
    # Also expand in rm
    print("\nLeading terms in r_- for each 1/r^k:")
    for k in range(1, 6):
        coeff = sp.simplify(ser.coeff(u, k))
        c_ser = sp.series(coeff, rm, 0, 4).removeO()
        print(f"  1/r^{k}: {c_ser}")

if HAS_MPMATH:
    def F5_mp(r, M, ell):
        r = mp.mpf(r)
        M = mp.mpf(M)
        ell = mp.mpf(ell)
        rm = (2 * ell**2 * M)**(mp.mpf(1)/3)
        rmin = mp.mpf('0.5') * rm
        num = (r - rm)**3 * (r - 2*M) * (r + 3*rm - rmin)
        den = num + 2*M * r**3 * (r - rmin)
        return num / den

    def photon_sphere_eq(r, M, ell):
        F = F5_mp(r, M, ell)
        dF = mp.diff(lambda x: F5_mp(x, M, ell), r)
        return r * dF - 2 * F

    def analyze_bh_mp(ell_over_M):
        M = mp.mpf(1)
        ell = mp.mpf(ell_over_M)
        # Schwarzschild values
        r_ph_s = mp.mpf(3)
        b_s = mp.sqrt(27)
        omega_s = 1 / b_s
        lam_s = 1 / mp.sqrt(27)

        r_ph = mp.findroot(lambda r: photon_sphere_eq(r, M, ell), mp.mpf(3))
        F_ph = F5_mp(r_ph, M, ell)
        b_crit = r_ph / mp.sqrt(F_ph)
        omega_c = 1 / b_crit

        def g_eff(x):
            return F5_mp(x, M, ell) / (x**2)

        g_dd = mp.diff(g_eff, r_ph, 2)
        lam = mp.sqrt(-r_ph**2 / F_ph * g_dd) / mp.sqrt(2)

        # Event horizon r_H (near 2M)
        r_H = mp.findroot(lambda r: F5_mp(r, M, ell), mp.mpf(2))

        db = (b_crit - b_s) / b_s
        domega = (omega_c - omega_s) / omega_s
        dlam = (lam - lam_s) / lam_s
        drph = (r_ph - r_ph_s) / r_ph_s
        return {
            'ell/M': float(ell),
            'r_-/M': float((2 * ell**2)**(mp.mpf(1)/3)),
            'r_H/M': float(r_H),
            'r_ph/M': float(r_ph),
            'b_crit/M': float(b_crit),
            'Omega_c*M': float(omega_c),
            'lambda*M': float(lam),
            'dr_ph': float(drph),
            'db/b': float(db),
            'domega/omega': float(domega),
            'dlambda/lambda': float(dlam),
        }

    ell_vals = ['1e-1', '1e-2', '1e-3', '1e-6']
    print("\nNumerical results for F_5(r) (M=1):")
    print(f"{'ell/M':>8} {'r_-/M':>12} {'r_H/M':>10} {'r_ph/M':>12} {'b_crit/M':>14} {'Omega_c M':>14} {'lambda M':>14} {'db/b':>15} {'domega/omega':>15} {'dlam/lam':>15}")
    results = []
    for ev in ell_vals:
        res = analyze_bh_mp(ev)
        results.append(res)
        print(f"{res['ell/M']:>8.0e} {res['r_-/M']:>12.5e} {res['r_H/M']:>10.6f} {res['r_ph/M']:>12.8f} {res['b_crit/M']:>14.10f} {res['Omega_c*M']:>14.10f} {res['lambda*M']:>14.10f} {res['db/b']:>15.6e} {res['domega/omega']:>15.6e} {res['dlambda/lambda']:>15.6e}")

    # Check exact power-law scaling
    print("\nEffective power-law slopes p between consecutive ell/M points (for |db/b| = C * (ell/M)^p):")
    for i in range(len(results)-1):
        r1, r2 = results[i], results[i+1]
        p_b = math.log(abs(r2['db/b'] / r1['db/b'])) / math.log(r2['ell/M'] / r1['ell/M'])
        p_w = math.log(abs(r2['domega/omega'] / r1['domega/omega'])) / math.log(r2['ell/M'] / r1['ell/M'])
        p_l = math.log(abs(r2['dlambda/lambda'] / r1['dlambda/lambda'])) / math.log(r2['ell/M'] / r1['ell/M'])
        C_b = r2['db/b'] / (r2['ell/M']**p_b)
        print(f"  {r1['ell/M']:.0e} -> {r2['ell/M']:.0e}: p_b={p_b:.6f}, p_omega={p_w:.6f}, p_lam={p_l:.6f}, C_b~{C_b:.6f}")

    # Check coefficient C for p=2
    print("\nCoefficient db/b / (ell/M)^2 and db/b / (ell/M)^(2/3):")
    for res in results:
        print(f"  ell/M={res['ell/M']:.0e}: db/b / (ell/M)^2 = {res['db/b'] / res['ell/M']**2:.8f},  db/b / (ell/M)^(2/3) = {res['db/b'] / res['ell/M']**(2/3):.8e},  db/b / (ell/M)^(4/3) = {res['db/b'] / res['ell/M']**(4/3):.8e}")

    # Also evaluate exact asymptotic analytical check via small-ell expansion
    r_eval = mp.mpf(3)
    # Test small ell = 1e-12
    res_tiny = analyze_bh_mp('1e-12')
    print(f"\nTiny ell/M=1e-12 check:")
    print(f"  db/b = {res_tiny['db/b']:.10e}")
    print(f"  db/b / (ell/M)^2 = {res_tiny['db/b'] / (1e-12)**2:.10f}")
    print(f"  domega/omega / (ell/M)^2 = {res_tiny['domega/omega'] / (1e-12)**2:.10f}")
    print(f"  dlambda/lambda / (ell/M)^2 = {res_tiny['dlambda/lambda'] / (1e-12)**2:.10f}")

    # Check physical masses with Planck length
    l_Pl = 1.616255e-35       # m
    G_N = 6.67430e-11         # m^3 kg^-1 s^-2
    c_light = 299792458.0     # m/s
    M_sun = 1.98840987e30     # kg
    r_g_sun = G_N * M_sun / c_light**2  # ~1476.6 m (M in geometric units)

    C_b_asym = res_tiny['db/b'] / (1e-12)**2
    C_w_asym = res_tiny['domega/omega'] / (1e-12)**2
    C_l_asym = res_tiny['dlambda/lambda'] / (1e-12)**2

    print("\nPhysical constants:")
    print(f"  l_Pl = {l_Pl:.6e} m")
    print(f"  GM_sun/c^2 = {r_g_sun:.4f} m")

    for name, M_in_sun in [("10 M_sun (LIGO/ET)", 10.0), ("4.3e6 M_sun (Sgr A* / EHT / LISA)", 4.3e6)]:
        M_geom = M_in_sun * r_g_sun
        ell_over_M = l_Pl / M_geom
        db_val = C_b_asym * ell_over_M**2
        dw_val = C_w_asym * ell_over_M**2
        dl_val = C_l_asym * ell_over_M**2
        print(f"\nPlanckian core (ell = l_Pl) for {name}:")
        print(f"  M_geom = GM/c^2 = {M_geom:.4e} m")
        print(f"  l_Pl / M = {ell_over_M:.4e}")
        print(f"  |db/b| = {abs(db_val):.4e}  (sign: {'+' if db_val>0 else '-'})")
        print(f"  |domega/omega| = {abs(dw_val):.4e}")
        print(f"  |dlambda/lambda| = {abs(dl_val):.4e}")

    # Upper bounds on mesoscopic ell
    print("\nUpper bounds on mesoscopic ell (assuming leading |db/b| ~ |C_b| (ell/M)^2):")
    for exp_name, tol, M_in_sun in [
        ("EHT Sgr A* shadow (~10%)", 0.10, 4.3e6),
        ("LISA ringdown (~1%)", 0.01, 4.3e6),
        ("LISA ringdown (~0.1%)", 0.001, 4.3e6),
        ("ET ringdown (~1%)", 0.01, 10.0),
        ("ET ringdown (~0.1%)", 0.001, 10.0),
    ]:
        M_geom = M_in_sun * r_g_sun
        # Invert exact relation using numerical root find if tol is large
        ell_M_bound_approx = math.sqrt(tol / abs(C_b_asym))
        if tol <= 0.10:
            # Find exact ell/M where |db/b| = tol
            try:
                f_bound = lambda e: abs(analyze_bh_mp(e)['db/b']) - tol
                ell_M_exact = float(mp.findroot(lambda e: abs((analyze_bh_mp(float(e))['db/b'])) - tol, ell_M_bound_approx, solver='secant'))
            except Exception:
                ell_M_exact = ell_M_bound_approx
        else:
            ell_M_exact = ell_M_bound_approx
        ell_m = ell_M_exact * M_geom
        print(f"  {exp_name}: (ell/M) <= {ell_M_exact:.4f} (asym: {ell_M_bound_approx:.4f})  =>  ell <= {ell_m:.4e} m = {ell_m/1e3:.4e} km = {ell_m/l_Pl:.4e} l_Pl")

else:
    print("mpmath not available - skipping high-precision BH calc")
