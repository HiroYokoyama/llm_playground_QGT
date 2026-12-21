import sympy as sp
import numpy as np

print("=" * 80)
print("PART 1: EXACT f(R) = R + R^2/(6 M_St^2) + gamma_3 R^3 / M_St^4 PROPAGATOR AUDIT")
print("=" * 80)

# Symbolic variables
R, M, g3, H = sp.symbols('R M_St gamma_3 H', positive=True)
g3_s = sp.symbols('gamma_3', real=True)
x = sp.symbols('x', nonnegative=True)  # x = R0 / M_St^2 = 12 (H/M_St)^2

f_R = R + R**2 / (6 * M**2) + g3_s * R**3 / M**4
fp = sp.diff(f_R, R)
fpp = sp.diff(f_R, R, 2)
fppp = sp.diff(f_R, R, 3)

m_phi_sq = sp.simplify(sp.Rational(1, 3) * (fp / fpp - R))
m_phi_sq_x = sp.simplify(m_phi_sq.subs(R, x * M**2) / M**2)
fp_x = sp.simplify(fp.subs(R, x * M**2))
fpp_x = sp.simplify(fpp.subs(R, x * M**2) * M**2)

print(f"f(R)            = {f_R}")
print(f"Z_2(R0) = f'(R0) = {fp}")
print(f"f''(R0)         = {fpp}")
print(f"f'''(R0)        = {fppp}")
print(f"m_phi^2(R0)     = {m_phi_sq}")
print("\nIn dimensionless variable x = R0 / M_St^2 = 12 (H/M_St)^2:")
print(f"Z_2(x) = f'(x)       = {fp_x}")
print(f"M_St^2 f''(x)        = {fpp_x}")
print(f"m_phi^2(x) / M_St^2  = {m_phi_sq_x}")

# Check Minkowski limit (x = 0)
print("\nMinkowski limit (R0 = 0, x = 0):")
print(f"  Z_2(0)              = {fp_x.subs(x, 0)}")
print(f"  M_St^2 f''(0)       = {fpp_x.subs(x, 0)}")
print(f"  m_phi^2(0)/M_St^2   = {m_phi_sq_x.subs(x, 0)}")

# Critical boundaries for gamma_3 < 0 (set gamma_3 = -a, a > 0)
a = sp.symbols('a', positive=True)
g3_neg_fpp_zero = sp.solve(fpp_x.subs(g3_s, -a), a)[0]
g3_neg_fp_zero = sp.solve(fp_x.subs(g3_s, -a), a)[0]
g3_neg_m2_num = sp.simplify(sp.numer(m_phi_sq_x.subs(g3_s, -a)))
g3_neg_m2_den = sp.simplify(sp.denom(m_phi_sq_x.subs(g3_s, -a)))

print("\nFor gamma_3 = -|gamma_3| < 0:")
print(f"  Scalaron ghost/singular wall (f''(R0) = 0): |gamma_3|_ghost = {g3_neg_fpp_zero} = 1/(216 (H/M_St)^2)")
print(f"  Spin-2 ghost wall (f'(R0) = 0):             |gamma_3|_spin2 = {g3_neg_fp_zero}")
print(f"  m_phi^2(x)/M_St^2 = ({g3_neg_m2_num}) / ({g3_neg_m2_den})")
print("  Note: numerator 1 + 3|gamma_3|x^2 > 0 always, so m_phi^2 > 0 <=> f''(R0) > 0.")

# Compare which wall is hit first for x > 0
diff_walls = sp.simplify(g3_neg_fp_zero - g3_neg_fpp_zero)
print(f"  |gamma_3|_spin2 - |gamma_3|_ghost = {sp.factor(diff_walls)}  (strictly > 0 for all x > 0)")

# For gamma_3 > 0 (contrast)
g3_pos_m2_zero = sp.solve(sp.numer(m_phi_sq_x), g3_s)[0]
print(f"\nFor gamma_3 > 0 (contrast):")
print(f"  f'(R0) > 0 and f''(R0) > 0 always; tachyon wall m_phi^2 = 0 at gamma_3 = {g3_pos_m2_zero}")

# Starobinsky inflation scale evaluations
h_inf = 0.4936
x_inf = 12 * h_inf**2
x_inf_rounded = 2.923
g3_planck = 3.075e-6

print("\n" + "-" * 80)
print("STAROBINSKY INFLATION SCALE EVALUATIONS")
print("-" * 80)
for label, xv in [("Exact h_inf=0.4936 (x=12 h^2)", x_inf), ("Prompt rounded x=2.923", x_inf_rounded)]:
    a_ghost = 1.0 / (18.0 * xv)
    a_spin2 = (1.0 + xv / 3.0) / (3.0 * xv**2)
    margin = a_ghost / g3_planck
    z2_val = 1.0 + xv / 3.0 - 3.0 * g3_planck * xv**2
    fpp_val = (1.0 / 3.0) - 6.0 * g3_planck * xv
    m2_val = (1.0 + 3.0 * g3_planck * xv**2) / (1.0 - 18.0 * g3_planck * xv)
    # Also at gamma_3 = 0 (pure Starobinsky)
    z2_0 = 1.0 + xv / 3.0
    fpp_0 = 1.0 / 3.0
    m2_0 = 1.0
    print(f"\n[{label}]: x = {xv:.6f}, H/M_St = {np.sqrt(xv/12):.6f}")
    print(f"  |gamma_3|_ghost (f''=0)      = {a_ghost:.6e}")
    print(f"  |gamma_3|_spin2 (f'=0)       = {a_spin2:.6e}")
    print(f"  Safety margin |g3|_ghost/|g3|_Planck = {margin:.2f}x  (log10 = {np.log10(margin):.3f} orders of magnitude)")
    print(f"  At |gamma_3| = {g3_planck:.3e} (gamma_3 < 0):")
    print(f"    Z_2 = f'(R0)        = {z2_val:.8f}  (vs pure Starobinsky {z2_0:.8f}, rel shift {(z2_val/z2_0 - 1)*100:+.5f}%)")
    print(f"    M_St^2 f''(R0)      = {fpp_val:.8f}  (vs pure Starobinsky {fpp_0:.8f}, rel shift {(fpp_val/fpp_0 - 1)*100:+.5f}%)")
    print(f"    m_phi^2 / M_St^2    = {m2_val:.8f}  (vs pure Starobinsky {m2_0:.8f}, rel shift {(m2_val/m2_0 - 1)*100:+.5f}%)")
    print(f"    m_phi / H_inf       = {np.sqrt(m2_val) / np.sqrt(xv/12):.6f}  (m_phi > H_inf: {np.sqrt(m2_val) > np.sqrt(xv/12)})")
    # Einstein-frame canonical kinetic check: V''(phi) / M_St^2 ~ ...
    # Also compute exact scalaron potential shift at R0 if relevant
    # Note: ratio m_phi^2 / H^2 = 12 m_phi^2 / (x M_St^2)
    print(f"    m_phi^2 / H_inf^2   = {12 * m2_val / xv:.6f}")

# Stability domain table across H/M_St
print("\n" + "-" * 80)
print("STABILITY DOMAIN TABLE (gamma_3 < 0) IN (H/M_St, gamma_3) PLANE")
print("-" * 80)
hdr_g = '|g3|_ghost(f"=0)'
hdr_s2 = "|g3|_spin2(f'=0)"
print(f"{'H/M_St':>8} {'x=R0/M^2':>10} {hdr_g:>18} {hdr_s2:>18} {'Margin @ 3.075e-6':>18}")
for h_val in [0.0, 0.1, 0.25, 0.4936, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0]:
    xv = 12.0 * h_val**2
    if xv == 0:
        print(f"{h_val:8.4f} {xv:10.4f} {'inf':>18} {'inf':>18} {'inf':>18}")
    else:
        ag = 1.0 / (18.0 * xv)
        as2 = (1.0 + xv / 3.0) / (3.0 * xv**2)
        mg = ag / g3_planck
        print(f"{h_val:8.4f} {xv:10.4f} {ag:18.6e} {as2:18.6e} {mg:17.2f}x")

# Maximum H/M_St where |gamma_3| = 3.075e-6 hits f'' = 0 wall
x_max = 1.0 / (18.0 * g3_planck)
h_max = np.sqrt(x_max / 12.0)
print(f"\nAt fixed |gamma_3| = {g3_planck:.3e} (gamma_3 < 0), scalaron wall f''(R0) = 0 occurs at:")
print(f"  x_max = {x_max:.2f},  (H/M_St)_max = {h_max:.4f}  (i.e. {h_max/h_inf:.2f}x H_inf)")
print(f"  In Planck units (M_St = 1.24e-5 M_Pl): H_max = {h_max * 1.24e-5:.4e} M_Pl")

print("\n" + "=" * 80)
print("PART 2: WEYL-SQUARED (-c_W C_{munurhosigma}^2) SPIN-2 STELLE GHOST AUDIT")
print("=" * 80)

p2, Mpl, cW, kUV = sp.symbols('p^2 M_Pl c_W k_UV', positive=True)
p2_s = sp.symbols('p^2')  # general complex/real p^2 (Euclidean convention p_E^2)
f_p = sp.symbols('f_p', positive=True)  # f'(R0)

# Minkowski propagator (Euclidean convention: D_2(p_E^2) = 1 / [p_E^2 (1 + 2 c_W p_E^2 / M_Pl^2)])
D2 = 1 / (p2_s * (1 + 2 * cW * p2_s / Mpl**2))
D2_pf = sp.apart(D2, p2_s)
m_ghost_sq = Mpl**2 / (2 * cW)
res_0 = sp.simplify(sp.limit(p2_s * D2, p2_s, 0))
res_ghost = sp.simplify(sp.limit((p2_s + m_ghost_sq) * D2, p2_s, -m_ghost_sq))

print(f"D_2(p_E^2) [Minkowski]          = {D2}")
print(f"Partial fraction decomposition  = {D2_pf}")
print(f"m_ghost^2                       = {m_ghost_sq}")
print(f"Residue at p_E^2 = 0 (graviton) = {res_0}")
print(f"Residue at p_E^2 = -m_ghost^2   = {res_ghost}")

# de Sitter background modification via f'(R0)
D2_dS = 1 / (p2_s * (f_p + 2 * cW * p2_s / Mpl**2))
m_ghost_sq_dS = f_p * Mpl**2 / (2 * cW)
print(f"\nOn de Sitter background (effective spin-2 kinetic factor f'(R0)):")
print(f"  m_ghost^2(R0) = f'(R0) M_Pl^2 / (2 c_W) = {m_ghost_sq_dS}")
z2_inf = 1.0 + x_inf / 3.0 - 3.0 * g3_planck * x_inf**2
print(f"  At Starobinsky inflation (f'(R0) = {z2_inf:.6f}): m_ghost(R0)/m_ghost(0) = {np.sqrt(z2_inf):.6f} (+{(np.sqrt(z2_inf)-1)*100:.2f}%)")

# Numerical c_W thresholds
M_St_rel = 1.24e-5  # M_St / M_Pl
H_inf_rel = h_inf * M_St_rel  # H_inf / M_Pl

cW_Mpl = 0.5
cW_MSt = 1.0 / (2.0 * M_St_rel**2)
cW_Hinf = 1.0 / (2.0 * H_inf_rel**2)
cW_Hinf_dS = z2_inf / (2.0 * H_inf_rel**2)

print("\nNumerical scale comparisons (in units of M_Pl):")
print(f"  M_St  = {M_St_rel:.4e} M_Pl")
print(f"  H_inf = {H_inf_rel:.4e} M_Pl")
print(f"  k_UV  = 1.0000e+00 M_Pl")
print("\nUpper bounds on c_W for ghost decoupling (Minkowski):")
print(f"  m_ghost > k_UV (= M_Pl)  <=> c_W < {cW_Mpl:.6f}")
print(f"  m_ghost > M_St           <=> c_W < {cW_MSt:.4e}")
print(f"  m_ghost > H_inf          <=> c_W < {cW_Hinf:.4e}")
print(f"  m_ghost > 10 H_inf       <=> c_W < {cW_Hinf/100:.4e}")
print(f"  m_ghost(R0) > H_inf (dS) <=> c_W < {cW_Hinf_dS:.4e}")

print("\nGhost mass table vs c_W:")
print(f"{'c_W':>12} {'m_ghost/M_Pl':>14} {'m_ghost/M_St':>14} {'m_ghost/H_inf':>14} {'Decoupled vs H_inf?':>20}")
for cw_val in [0.01, 0.1, 0.5, 1.0, 10.0, 1e3, 1e6, 1e8, 3.25e9, 1.33e10, 1e11]:
    mg_mpl = 1.0 / np.sqrt(2.0 * cw_val)
    mg_mst = mg_mpl / M_St_rel
    mg_hinf = mg_mpl / H_inf_rel
    dec = "YES" if mg_hinf > 1.0 else "NO (active ghost!)"
    print(f"{cw_val:12.3e} {mg_mpl:14.4e} {mg_mst:14.4e} {mg_hinf:14.4e} {dec:>20}")

# FRG running analysis: Z_N(p_E^2) ~ (p_E^2 / k^2)^{-eta_N/2} with eta_N = -2
print("\n" + "-" * 80)
print("FRG RUNNING ANALYSIS: Z_N(p_E^2) with eta_N = -2")
print("-" * 80)
eta_N = sp.Integer(-2)
# Interpolating running: Z_N(p_E^2) = 1 + (p_E^2 / k_UV^2)^(-eta_N/2) = 1 + p_E^2 / k_UV^2
Z_N = 1 + (p2_s / kUV**2)**(-eta_N / 2)
Gamma_2_FRG = sp.factor(p2_s * Z_N + 2 * cW * p2_s**2 / Mpl**2)
D2_FRG = 1 / Gamma_2_FRG
m_eff_sq = sp.simplify(1 / (1 / kUV**2 + 2 * cW / Mpl**2))
res_0_frg = sp.simplify(sp.limit(p2_s * D2_FRG, p2_s, 0))
res_g_frg = sp.simplify(sp.limit((p2_s + m_eff_sq) * D2_FRG, p2_s, -m_eff_sq))

print(f"Interpolating Z_N(p_E^2) = 1 + (p_E^2/k_UV^2)^(-eta_N/2) = {Z_N}")
print(f"Gamma_2^(2)(p_E^2) = {Gamma_2_FRG}")
print(f"m_eff_ghost^2      = {m_eff_sq}")
print(f"Residue at p_E^2=0 = {res_0_frg}")
print(f"Residue at ghost   = {res_g_frg}")

# For k_UV = M_Pl and c_W = 0.5, 1.0, 10
print("\nNumerical effective ghost mass with FRG running (k_UV = M_Pl, eta_N = -2):")
for cw_val in [0.0, 0.01, 0.1, 0.5, 1.0, 10.0, 1e6]:
    m_eff = 1.0 / np.sqrt(1.0 + 2.0 * cw_val)
    m_bare = np.inf if cw_val == 0 else 1.0 / np.sqrt(2.0 * cw_val)
    print(f"  c_W = {cw_val:8.2e}: m_bare/M_Pl = {m_bare:10.4e}  ->  m_eff/M_Pl = {m_eff:.6f}")

# Check pure UV asymptotic limit: Z_N = p_E^2 / k_UV^2
Gamma_2_UV = p2_s * (p2_s / kUV**2) + 2 * cW * p2_s**2 / Mpl**2
print(f"\nPure UV limit (Z_N = p_E^2/k_UV^2): Gamma_2^(2)(p_E^2) = {sp.factor(Gamma_2_UV)}")
print("  Double pole at p_E^2 = 0 (dipole ghost / non-unitary 1/p^4 propagator unless resolved).")

# Check condition for complex-conjugate Lee-Wick / fakeon poles
print("\nLee-Wick / Fakeon pole check:")
print("  With Z_N(p_E^2) = 1 + p_E^2/k_UV^2 (eta_N = -2), the factor [1 + A p_E^2] is LINEAR in p_E^2:")
print("  -> Strictly REAL negative-residue pole at p_E^2 = -1/A (NO complex-conjugate Lee-Wick pair!).")
print("  -> Complex-conjugate poles in p_E^2 require a quadratic term [1 + c_1 p_E^2 + c_2 p_E^4] with c_1^2 < 4 c_2")
print("     (e.g., from R + C^2 + C Box C, or a non-local AS form factor f_C(p_E^2)).")
print("  -> Note: With Anselmi-Piva fakeon prescription, the real negative-residue ghost pole at m_ghost^2")
print("     can be projected out of the physical spectrum without requiring complex poles (purely virtual particle).")
