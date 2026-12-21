import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar

r = sp.Symbol('r', real=True, positive=True)

def build_functions(F_expr):
    """Compile F, F', F'', F''', K, 8pi*rho, 8pi*(rho+pt) to fast numpy callables."""
    dF = sp.diff(F_expr, r)
    d2F = sp.diff(F_expr, r, 2)
    d3F = sp.diff(F_expr, r, 3)
    K = d2F**2 + 4*dF**2/r**2 + 4*(1 - F_expr)**2/r**4
    rho8 = (1 - F_expr - r*dF) / r**2
    necp8 = (r**2*d2F/2 + 1 - F_expr) / r**2
    mods = ['numpy']
    return {
        'F': sp.lambdify(r, F_expr, mods),
        'dF': sp.lambdify(r, dF, mods),
        'd2F': sp.lambdify(r, d2F, mods),
        'd3F': sp.lambdify(r, d3F, mods),
        'K': sp.lambdify(r, K, mods),
        'rho8': sp.lambdify(r, rho8, mods),
        'necp8': sp.lambdify(r, necp8, mods),
    }

def find_pos_roots(func, r_max, n_grid=20000):
    grid = np.linspace(1e-6, r_max, n_grid)
    vals = func(grid)
    roots = []
    for i in range(len(grid)-1):
        if vals[i]*vals[i+1] < 0:
            rt = brentq(func, grid[i], grid[i+1], xtol=1e-14, rtol=1e-14)
            roots.append(rt)
    return roots

def analyze_model(name, F_expr, Q_expr, M_val, ell_val, rm_exact=None, rp_exact=None, rmin_exact=None):
    fns = build_functions(F_expr)
    Q_fn = sp.lambdify(r, Q_expr, 'numpy')
    
    # Check denominator positivity on [0, 2.5*2M]
    r_hi = 4.5 * M_val
    grid_dense = np.concatenate([
        np.linspace(0.0, 5.0*ell_val, 20000),
        np.linspace(5.0*ell_val, r_hi, 30000)
    ])
    Q_vals = Q_fn(grid_dense)
    Q_min = float(np.min(Q_vals))
    Q_min_r = float(grid_dense[np.argmin(Q_vals)])
    
    # Also find exact roots of Q if Q_min <= 0
    Q_roots = find_pos_roots(Q_fn, r_hi, n_grid=20000)
    
    print(f"\n==================================================================")
    print(f"MODEL: {name}  (M={M_val}, ell={ell_val})")
    print(f"Denominator Q(r): min={Q_min:.6e} at r={Q_min_r:.4f} | positive roots={Q_roots}")
    if Q_min <= 0:
        print("  [!] SINGULARITY / POLE DETECTED: Q(r) is not strictly positive!")
        return
    
    # Horizons
    if rm_exact is not None and rp_exact is not None:
        r_minus = float(rm_exact)
        r_plus = float(rp_exact)
    else:
        roots = find_pos_roots(fns['F'], r_hi, n_grid=40000)
        print(f"  Numerical roots of F(r): {[round(x, 8) for x in roots]}")
        r_minus, r_plus = roots[0], roots[-1]
    
    F_rm = float(fns['F'](r_minus))
    dF_rm = float(fns['dF'](r_minus))
    d2F_rm = float(fns['d2F'](r_minus))
    d3F_rm = float(fns['d3F'](r_minus))
    kappa_m = 0.5 * abs(dF_rm)
    
    F_rp = float(fns['F'](r_plus))
    dF_rp = float(fns['dF'](r_plus))
    kappa_p = 0.5 * abs(dF_rp)
    kappa_schw = 1.0 / (4.0 * M_val)
    
    # Curvature K(0) and max K(r)
    K_0 = float(sp.limit(
        sp.diff(F_expr, r, 2)**2 + 4*sp.diff(F_expr, r)**2/r**2 + 4*(1 - F_expr)**2/r**4,
        r, 0
    ).evalf())
    
    # Grid search for max K(r) on (0, 2*r_plus]
    r_eval = np.concatenate([
        np.geomspace(1e-5, 2.0*r_plus, 30000),
        np.linspace(max(1e-4, r_minus - 0.5), r_minus + 0.5, 5000)
    ])
    r_eval = np.unique(r_eval)
    K_vals = fns['K'](r_eval)
    K_max_idx = int(np.argmax(K_vals))
    K_max = float(K_vals[K_max_idx])
    r_Kmax = float(r_eval[K_max_idx])
    
    # Bounce radius r_min (1 - F(r) = 0 for r > 0)
    if rmin_exact is not None:
        r_min_val = float(rmin_exact)
        K_ext = float(fns['K'](r_min_val))
        # Homogeneous dust interior K_int = 60 M^2 / r_b^6 (OS collapse)
        K_int_dust = 60.0 * M_val**2 / r_min_val**6
        # Also Hayward/dS density scale 48 M^2 / r_b^6 (Schwarzschild exterior at r_b)
        K_schw_rb = 48.0 * M_val**2 / r_min_val**6
        jump_dust = K_ext / K_int_dust
        jump_schw = K_ext / K_schw_rb
        bounce_str = f"r_min={r_min_val:.6f} | K_ext={K_ext:.6e} | K_ext/K_int(dust)={jump_dust:.6f} | K_ext/K_Schw(r_min)={jump_schw:.6f}"
    else:
        one_minus_F = lambda x: 1.0 - fns['F'](x)
        omf_roots = find_pos_roots(one_minus_F, 2.0*r_plus, n_grid=20000)
        if omf_roots:
            r_min_val = omf_roots[0]
            K_ext = float(fns['K'](r_min_val))
            K_int_dust = 60.0 * M_val**2 / r_min_val**6
            K_schw_rb = 48.0 * M_val**2 / r_min_val**6
            bounce_str = f"r_min={r_min_val:.6f} | K_ext={K_ext:.6e} | K_ext/K_int(dust)={K_ext/K_int_dust:.6f} | K_ext/K_Schw(r_min)={K_ext/K_schw_rb:.6f}"
        else:
            r_min_val = None
            bounce_str = "NONE (F(r) < 1 for all r > 0; no turning point)"
            
    # Energy conditions on [0, 2*r_plus]
    r_ec = np.geomspace(1e-5, 2.0*r_plus, 30000)
    rho8_vals = fns['rho8'](r_ec)
    necp8_vals = fns['necp8'](r_ec)
    rho_min, rho_min_r = float(np.min(rho8_vals)), float(r_ec[np.argmin(rho8_vals)])
    necp_min, necp_min_r = float(np.min(necp8_vals)), float(r_ec[np.argmin(necp8_vals)])
    
    # Violation fraction / intervals (approx)
    rho_neg_r = r_ec[rho8_vals < -1e-12]
    necp_neg_r = r_ec[necp8_vals < -1e-12]
    rho_viol = f"[{rho_neg_r[0]:.4f}, {rho_neg_r[-1]:.4f}]" if len(rho_neg_r) else "NONE"
    necp_viol = f"[{necp_neg_r[0]:.4f}, {necp_neg_r[-1]:.4f}]" if len(necp_neg_r) else "NONE"
    
    print(f"  r_- = {r_minus:.8f} | F(r_-)={F_rm:.3e} | F'(r_-)={dF_rm:.3e} | F''(r_-)={d2F_rm:.3e} | F'''(r_-)={d3F_rm:.6e}")
    print(f"  r_+ = {r_plus:.8f}  | F(r_+)={F_rp:.3e} | kappa_- = {kappa_m:.3e} | kappa_+ = {kappa_p:.8f} (Schw={kappa_schw:.8f}, ratio={kappa_p/kappa_schw:.6f})")
    print(f"  K(0) = {K_0:.6e} | max K = {K_max:.6e} at r = {r_Kmax:.6f}")
    print(f"  Bounce: {bounce_str}")
    print(f"  8pi*rho min    = {rho_min:.6e} at r={rho_min_r:.4f} | neg on {rho_viol}")
    print(f"  8pi*(rho+pt) min = {necp_min:.6e} at r={necp_min_r:.4f} | neg on {necp_viol}")

ell_val = 1.0
for M_val in [10.0, 100.0]:
    # 1. Wave 4 Baseline: F_hyb,2 with alpha = 8 ell^2
    alpha_val = 8.0 * ell_val**2
    D_hyb = r**3 + 2 * ell_val**2 * M_val
    F_hyb2 = 1 - 2 * M_val * r**2 / D_hyb + alpha_val * M_val**2 * r**2 / D_hyb**2
    Q_hyb2 = D_hyb**2
    analyze_model("Wave 4 Baseline: F_hyb,2 (alpha=8*ell^2)", F_hyb2, Q_hyb2, M_val, ell_val)
    
    # 2. Ansatz (a-i): Carballo-Rubio n=4 with r_- = ell, r_+ = 2M
    rm_val = ell_val
    rp_val = 2.0 * M_val
    P3_cr = 2 * M_val * r**3 + (rm_val**3 * rp_val / ell_val**2) * r**2
    Q4_cr = (r - rm_val)**3 * (r - rp_val) + P3_cr
    F_cr = (r - rm_val)**3 * (r - rp_val) / Q4_cr
    analyze_model("Ansatz (a-i): F_CR (r_-=ell, r_+=2M)", F_cr, Q4_cr, M_val, ell_val, rm_exact=rm_val, rp_exact=rp_val)

    # 3. Ansatz (a-ii): Carballo-Rubio n=4 with r_- = (2 ell^2 M)^(1/3), r_+ = 2M
    rm_val = (2.0 * ell_val**2 * M_val)**(1.0/3.0)
    rp_val = 2.0 * M_val
    P3_cr2 = 2 * M_val * r**3 + (rm_val**3 * rp_val / ell_val**2) * r**2
    Q4_cr2 = (r - rm_val)**3 * (r - rp_val) + P3_cr2
    F_cr2 = (r - rm_val)**3 * (r - rp_val) / Q4_cr2
    analyze_model("Ansatz (a-ii): F_CR (r_-=(2l^2 M)^{1/3}, r_+=2M)", F_cr2, Q4_cr2, M_val, ell_val, rm_exact=rm_val, rp_exact=rp_val)

    # 4. Ansatz (b-i): Bouncing Inner-Extremal Hybrid with r_- = (2 ell^2 M)^(1/3), r_min = 0.5*r_-
    rm_val = (2.0 * ell_val**2 * M_val)**(1.0/3.0)
    rp_val = 2.0 * M_val
    rmin_val = 0.5 * rm_val
    P3_b1 = 2 * M_val * r**2 * (r - rmin_val)
    Q4_b1 = (r - rm_val)**3 * (r - rp_val) + P3_b1
    F_b1 = (r - rm_val)**3 * (r - rp_val) / Q4_b1
    analyze_model("Ansatz (b-i): F_IE-hyb (r_-=Hayward, r_min=0.5*r_-)", F_b1, Q4_b1, M_val, ell_val, rm_exact=rm_val, rp_exact=rp_val, rmin_exact=rmin_val)
    
    # 5. Ansatz (b-ii): Bouncing Inner-Extremal Hybrid with r_- = (2 ell^2 M)^(1/3), r_min = 0.8*r_- (closer bounce)
    rmin_val = 0.8 * rm_val
    P3_b2 = 2 * M_val * r**2 * (r - rmin_val)
    Q4_b2 = (r - rm_val)**3 * (r - rp_val) + P3_b2
    F_b2 = (r - rm_val)**3 * (r - rp_val) / Q4_b2
    analyze_model("Ansatz (b-ii): F_IE-hyb (r_-=Hayward, r_min=0.8*r_-)", F_b2, Q4_b2, M_val, ell_val, rm_exact=rm_val, rp_exact=rp_val, rmin_exact=rmin_val)
