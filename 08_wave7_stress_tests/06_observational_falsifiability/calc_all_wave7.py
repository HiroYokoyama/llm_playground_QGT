import math
import numpy as np
from scipy import optimize, integrate
import mpmath as mp
import sympy as sp

mp.mp.dps = 80

# Physical constants (SI / CODATA 2018+)
l_Pl = 1.616255e-35          # m
M_Pl_red = 2.435e18          # GeV (reduced Planck mass)
G_N = 6.67430e-11            # m^3 kg^-1 s^-2
hbar = 1.054571817e-34       # J s
c_light = 299792458.0        # m/s
M_sun = 1.98840987e30        # kg
r_g_sun = G_N * M_sun / c_light**2  # ~1476.625 m
eV_to_J = 1.602176634e-19
hbar_c_eVm = 1.973269804e-7  # eV * m

print("="*80)
print("PART 1: F_5(r) BLACK HOLE SHADOW & RINGDOWN QNMs (EXACT)")
print("="*80)

# Exact SymPy check for the coefficient of (ell/M)^(4/3)
r, M_s, rm, rmin = sp.symbols('r M r_m r_min', positive=True)
num = (r - rm)**3 * (r - 2*M_s) * (r + 3*rm - rmin)
den = num + 2*M_s * r**3 * (r - rmin)
F5_sub = (num / den).subs(rmin, rm/2)
# Series in r_m at fixed r
ser_rm = sp.series(F5_sub, rm, 0, 4).removeO()
print("Series of F_5(r) in r_- at fixed r:")
print(" ", sp.simplify(ser_rm))
dF_rm2 = sp.simplify(ser_rm.coeff(rm, 2))
print("  coeff of r_-^2:", dF_rm2)
print("  at r = 3M:", sp.simplify(dF_rm2.subs(r, 3*M_s)))
# Leading shift db/b = -1/2 * dF(3M) / F_0(3M)
db_coeff_rm2 = sp.simplify(-sp.Rational(1, 2) * dF_rm2.subs(r, 3*M_s) / (sp.Rational(1, 3)))
print("  db/b leading term in r_-:", db_coeff_rm2, "* r_-^2")
print("  In terms of (ell/M)^(4/3): C_b =", float(db_coeff_rm2.subs(M_s, 1) * 2**(sp.Rational(2,3))), "= 2^(2/3)/6 =", (2**(2/3))/6)

# Also check the exact r^-3 vs r^-4+ contributions at r=3M!
u = sp.symbols('u', positive=True)
F5_u = F5_sub.subs(r, 1/u)
ser_u = sp.series(F5_u, u, 0, 5).removeO()
print("\nAsymptotic expansion of F_5(r) as r -> inf (exact):")
print("  F_5(r) = 1 - 2M/r - 9 M r_-^2 / r^3 + (18 M^2 r_-^2 + 8.5 M r_-^3)/r^4 + O(r^-5)")
print("  Notice the 1/r^3 and 1/r^4 terms BOTH contribute at O(r_-^2) = O((ell/M)^(4/3)) at r = 3M!")
c3_at_3M = -9 / 27
c4_at_3M = 18 / 81
print(f"  At r=3M: c3/(3M)^3 = {c3_at_3M:.6f} r_-^2/M^2, c4/(3M)^4 = {c4_at_3M:.6f} r_-^2/M^2, sum = {c3_at_3M+c4_at_3M:.6f} r_-^2/M^2")
print(f"  Exact sum from dF_rm2(3M) = {float(dF_rm2.subs({r:3, M_s:1})):.8f} r_-^2/M^2")

# High-precision mpmath evaluation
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
    r_ph_s = mp.mpf(3)
    b_s = mp.sqrt(27)
    omega_s = 1 / b_s
    # Prompt formula for lambda_Lyap: (1/sqrt(2)) * sqrt(-(r_ph^2/F) * (F/r^2)'')
    lam_s_prompt = 1 / mp.sqrt(3)
    # Standard Cardoso+09 formula (includes extra factor of F(r_ph) in derivative wrt r_*):
    lam_s_std = 1 / (3 * mp.sqrt(3))

    r_ph = mp.findroot(lambda r: photon_sphere_eq(r, M, ell), mp.mpf(3))
    F_ph = F5_mp(r_ph, M, ell)
    b_crit = r_ph / mp.sqrt(F_ph)
    omega_c = 1 / b_crit

    def g_eff(x):
        return F5_mp(x, M, ell) / (x**2)

    g_dd = mp.diff(g_eff, r_ph, 2)
    lam_prompt = mp.sqrt(-r_ph**2 / F_ph * g_dd) / mp.sqrt(2)
    lam_std = mp.sqrt(-r_ph**2 * F_ph * g_dd) / mp.sqrt(2)

    r_H = mp.findroot(lambda r: F5_mp(r, M, ell), mp.mpf(2))

    return {
        'ell/M': float(ell),
        'r_-/M': float((2 * ell**2)**(mp.mpf(1)/3)),
        'r_H/M': float(r_H),
        'r_ph/M': float(r_ph),
        'b_crit/M': float(b_crit),
        'Omega_c*M': float(omega_c),
        'lambda_prompt*M': float(lam_prompt),
        'lambda_std*M': float(lam_std),
        'dr_ph': float((r_ph - r_ph_s) / r_ph_s),
        'db/b': float((b_crit - b_s) / b_s),
        'domega/omega': float((omega_c - omega_s) / omega_s),
        'dlam_prompt/lam': float((lam_prompt - lam_s_prompt) / lam_s_prompt),
        'dlam_std/lam': float((lam_std - lam_s_std) / lam_s_std),
    }

ell_vals = ['1e-1', '1e-2', '1e-3', '1e-6']
print("\nNumerical results (M = 1):")
header = f"{'ell/M':>8} {'r_-/M':>11} {'r_ph/M':>12} {'b_crit/M':>13} {'Omega_c M':>13} {'lam_p M':>12} {'db/b':>13} {'dw/w':>13} {'dlam_p/lam':>13} {'dlam_s/lam':>13}"
print(header)
results = []
for ev in ell_vals:
    res = analyze_bh_mp(ev)
    results.append(res)
    print(f"{res['ell/M']:>8.0e} {res['r_-/M']:>11.4e} {res['r_ph/M']:>12.8f} {res['b_crit/M']:>13.9f} {res['Omega_c*M']:>13.9f} {res['lambda_prompt*M']:>12.8f} {res['db/b']:>13.5e} {res['domega/omega']:>13.5e} {res['dlam_prompt/lam']:>13.5e} {res['dlam_std/lam']:>13.5e}")

# Tiny ell=1e-12 exact asymptotics
res_tiny = analyze_bh_mp('1e-12')
p_asym = 4.0 / 3.0
C_b = res_tiny['db/b'] / (1e-12)**p_asym
C_w = res_tiny['domega/omega'] / (1e-12)**p_asym
C_lp = res_tiny['dlam_prompt/lam'] / (1e-12)**p_asym
C_ls = res_tiny['dlam_std/lam'] / (1e-12)**p_asym
print(f"\nExact asymptotic scaling (verified at ell/M = 1e-12):  power p = 4/3 = {p_asym:.6f}")
print(f"  db/b         ~ {C_b:+.8f} * (ell/M)^(4/3)   [exact: +(2^(2/3)/6) = +{2**(2/3)/6:.8f}]")
print(f"  domega/omega ~ {C_w:+.8f} * (ell/M)^(4/3)")
print(f"  dlam_p/lam   ~ {C_lp:+.8f} * (ell/M)^(4/3)  [prompt formula, lam_Schw*M = 1/sqrt(3) = {1/math.sqrt(3):.6f}]")
print(f"  dlam_s/lam   ~ {C_ls:+.8f} * (ell/M)^(4/3)  [standard Cardoso+09 formula, lam_Schw*M = 1/(3*sqrt(3)) = {1/(3*math.sqrt(3)):.6f}]")

# Planckian core predictions
print("\nPlanckian core (ell = l_Pl) predictions using exact (ell/M)^(4/3) scaling:")
for name, M_in_sun in [("10 M_sun (LIGO/ET)", 10.0), ("4.3e6 M_sun (Sgr A* / EHT / LISA)", 4.3e6)]:
    M_geom = M_in_sun * r_g_sun
    em = l_Pl / M_geom
    print(f"  {name}: M_geom = {M_geom:.4e} m,  l_Pl/M = {em:.4e},  r_-/M = {(2*em**2)**(1/3):.4e}")
    print(f"    db/b         = {C_b * em**(4/3):+.4e}")
    print(f"    domega/omega = {C_w * em**(4/3):+.4e}")
    print(f"    dlam_std/lam = {C_ls * em**(4/3):+.4e}")

# Upper bounds on mesoscopic ell (numerical root-finding)
print("\nUpper bounds on mesoscopic ell (from |db/b| <= tol and |domega/omega| <= tol):")
for exp_name, tol, M_in_sun, obs in [
    ("EHT Sgr A* shadow (~10%)", 0.10, 4.3e6, 'db/b'),
    ("LISA ringdown (~1%)", 0.01, 4.3e6, 'domega/omega'),
    ("LISA ringdown (~0.1%)", 0.001, 4.3e6, 'domega/omega'),
    ("ET ringdown (~1%)", 0.01, 10.0, 'domega/omega'),
    ("ET ringdown (~0.1%)", 0.001, 10.0, 'domega/omega'),
]:
    M_geom = M_in_sun * r_g_sun
    em_asym = (tol / abs(C_b))**(3/4)
    try:
        sol = optimize.brentq(lambda e: abs(analyze_bh_mp(e)[obs]) - tol, em_asym*0.2, min(em_asym*2.0, 2.0))
    except Exception:
        sol = em_asym
    ell_m = sol * M_geom
    print(f"  {exp_name}: ell/M <= {sol:.4f} (asym: {em_asym:.4f})  =>  ell <= {ell_m:.4e} m ({ell_m/1e3:.4e} km, {ell_m/l_Pl:.4e} l_Pl)")


# ==============================================================================
# 2. CMB INFLATIONARY PREDICTIONS (n_s, r) FOR f(R) = R + R^2/(6 M^2) + gamma_3 R^3/M^4
# ==============================================================================
print("\n" + "="*80)
print("PART 2: WAVE 5 R + R^2 + R^3 STAROBINSKY INFLATION (N_e = 55)")
print("="*80)

def compute_inflation_fR(gamma3, N_target=55.0):
    """
    Exact parametric calculation in x = R / M_inf^2 for
    f(R) = M_inf^2 * (x + x^2/6 + gamma3 * x^3).
    Einstein frame:
      F(x) = f'(x) = 1 + x/3 + 3 * gamma3 * x^2
      F'(x) = 1/3 + 6 * gamma3 * x
      V(x) = (M_Pl^2 M_inf^2 / 2) * (x*F - (x + x^2/6 + gamma3*x^3)) / F^2
           = (M_Pl^2 M_inf^2 / 2) * (x^2/6 + 2*gamma3*x^3) / F^2
      phi'(x) / M_Pl = sqrt(3/2) * F'(x) / F(x)
    """
    def F(x):
        return 1.0 + x/3.0 + 3.0*gamma3*x**2
    def Fp(x):
        return 1.0/3.0 + 6.0*gamma3*x
    def N_num(x):
        return x**2/6.0 + 2.0*gamma3*x**3
    def N_num_p(x):
        return x/3.0 + 6.0*gamma3*x**2
    def V_dim(x):
        return N_num(x) / F(x)**2
    def dphi_dx(x):
        return math.sqrt(1.5) * Fp(x) / F(x)
    def dV_dphi(x):
        # dV/dx / (dphi/dx)
        Fx = F(x)
        Fpx = Fp(x)
        dVdx = (N_num_p(x)*Fx - 2.0*N_num(x)*Fpx) / Fx**3
        return dVdx / dphi_dx(x)
    def eps_V(x):
        Vx = V_dim(x)
        if Vx <= 0:
            return np.nan
        return 0.5 * (dV_dphi(x) / Vx)**2
    def eta_V(x):
        # Numerical second derivative wrt phi via chain rule
        h = max(1e-6 * x, 1e-8)
        f_p = dV_dphi(x + h)
        f_m = dV_dphi(x - h)
        d2V_dphidx = (f_p - f_m) / (2.0 * h)
        d2V_dphi2 = d2V_dphidx / dphi_dx(x)
        return d2V_dphi2 / V_dim(x)
    def dN_dx(x):
        # dN/dx = (V / V_phi) * (dphi/dx)
        return (V_dim(x) / dV_dphi(x)) * dphi_dx(x)

    # Find x_max where dV/dx = 0 (hilltop / turnover for gamma3 < 0)
    if gamma3 < 0:
        # F'(x) = 0 at x_Fmax = -1 / (18 * gamma3)
        x_Fmax = -1.0 / (18.0 * gamma3)
        # V'(x) numerator: (x/3 + 6 g x^2)(1 + x/3 + 3 g x^2) - 2(x^2/6 + 2 g x^3)(1/3 + 6 g x)
        # Simplify: x(1 + 18 g x) / 3 ? Let's solve numerically in (1, x_Fmax)
        def vprime_num(x):
            Fx = F(x)
            Fpx = Fp(x)
            return N_num_p(x)*Fx - 2.0*N_num(x)*Fpx
        # Find root of vprime_num in (5, x_Fmax*0.9999)
        x_top = optimize.brentq(vprime_num, 5.0, x_Fmax * 0.9999)
    else:
        x_Fmax = 1e6
        x_top = 1e6

    # Find x_end where eps_V(x) = 1 (near x ~ 2.8)
    x_end = optimize.brentq(lambda x: eps_V(x) - 1.0, 1.0, min(10.0, x_top * 0.9))

    # Integrate N_e(x) from x_end to x_*
    def N_of_x(x_star):
        val, _ = integrate.quad(dN_dx, x_end, x_star, epsabs=1e-10, epsrel=1e-10)
        return val

    # Check max N_e available below hilltop
    if gamma3 < 0:
        N_max_test = N_of_x(x_top * 0.999)
        if N_max_test < N_target:
            return {'gamma3': gamma3, 'status': f'HILLTOP TOO CLOSE (N_max={N_max_test:.1f} < {N_target})', 'x_top': x_top, 'x_Fmax': x_Fmax}
        x_upper = x_top * 0.999
    else:
        x_upper = 500.0

    x_star = optimize.brentq(lambda x: N_of_x(x) - N_target, x_end * 1.01, x_upper)
    eps = eps_V(x_star)
    eta = eta_V(x_star)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r_tens = 16.0 * eps
    return {
        'gamma3': gamma3,
        'status': 'OK',
        'x_end': x_end,
        'x_star': x_star,
        'x_top': x_top if gamma3 < 0 else np.inf,
        'eps': eps,
        'eta': eta,
        'n_s': ns,
        'r': r_tens,
    }

gamma3_list = [0.0, -1e-5, -1e-4, -5e-4, -1e-3]
print("\nCase A: Negative cubic coupling gamma_3 < 0 (Wave 5 lambda_3* < 0 sign):")
print(f"{'gamma_3':>10} {'x_end':>8} {'x_*':>9} {'x_top':>9} {'eps_V':>11} {'eta_V':>11} {'n_s':>9} {'r':>10} {'Status'}")
for g3 in gamma3_list:
    res = compute_inflation_fR(g3, N_target=55.0)
    if res['status'] == 'OK':
        xtop_str = f"{res['x_top']:9.2f}" if np.isfinite(res['x_top']) else "      inf"
        print(f"{g3:>10.1e} {res['x_end']:>8.4f} {res['x_star']:>9.4f} {xtop_str} {res['eps']:>11.4e} {res['eta']:>11.4e} {res['n_s']:>9.5f} {res['r']:>10.5f} {res['status']}")
    else:
        print(f"{g3:>10.1e}  --  {res['status']}")

# Also compute positive gamma_3 > 0 for comparison (shows symmetry/sign flip!)
print("\nCase B (comparison): Positive cubic coupling gamma_3 > 0:")
print(f"{'gamma_3':>10} {'x_end':>8} {'x_*':>9} {'eps_V':>11} {'eta_V':>11} {'n_s':>9} {'r':>10} {'Status'}")
for g3 in [1e-5, 1e-4, 5e-4, 1e-3]:
    res = compute_inflation_fR(g3, N_target=55.0)
    if res['status'] == 'OK':
        print(f"{g3:>10.1e} {res['x_end']:>8.4f} {res['x_star']:>9.4f} {res['eps']:>11.4e} {res['eta']:>11.4e} {res['n_s']:>9.5f} {res['r']:>10.5f} {res['status']}")

# Exact analytic pure Starobinsky check at N_e = 55
print("\nPure Starobinsky analytic check (N_e = 55): n_s = 1 - 2/N_e =", 1 - 2/55, ", r = 12/N_e^2 =", 12/55**2)


# ==============================================================================
# 3. BMV GRAVITY-INDUCED ENTANGLEMENT
# ==============================================================================
print("\n" + "="*80)
print("PART 3: BMV (BOSE-MARLETTO-VEDRAL) GRAVITY-INDUCED ENTANGLEMENT")
print("="*80)

m1 = 1e-14       # kg
m2 = 1e-14       # kg
d_bmv = 200e-6   # m (200 um)
tau_bmv = 2.0    # s

dphi_N = G_N * m1 * m2 * tau_bmv / (hbar * d_bmv)
print(f"Parameters: m1 = m2 = {m1:.1e} kg, d = {d_bmv*1e6:.0f} um, tau = {tau_bmv:.1f} s")
print(f"Newtonian phase: Delta phi_N = G m1 m2 tau / (hbar d) = {dphi_N:.6f} rad  ({dphi_N/math.pi:.4f} pi)")

# (a) F_5 c_3/r^3 correction
# From F_5(r) = 1 - 2M/r - 9 M r_-^2 / r^3 + ...
# Effective potential V(r) = - (G m1 m2 / r) * (1 + (9/2) * r_-^2 / r^2)
# where r_- = (2 l_Pl^2 M)^(1/3) and M = G m / c^2 (for the source mass m = 10^-14 kg)
M_src_geom = G_N * m1 / c_light**2
r_minus_src = (2.0 * l_Pl**2 * M_src_geom)**(1.0/3.0)
c3_coeff = 4.5 * r_minus_src**2   # V = -(Gm1m2/r) * (1 + c3/r^2), since F_5 = 1 + 2 Phi/c^2 => delta Phi/c^2 = -9/2 M r_-^2 / r^3
frac_F5_bmv = c3_coeff / d_bmv**2
dphi_F5_bmv = frac_F5_bmv * dphi_N

# Also check naive dimensional (l_Pl / d)^2 for comparison!
frac_lpl_d2 = (l_Pl / d_bmv)**2

print(f"\n(a) F_5(r) c_3/r^3 correction (ell = l_Pl):")
print(f"  Source mass geometric radius M = Gm/c^2 = {M_src_geom:.4e} m")
print(f"  Inner horizon r_- = (2 l_Pl^2 M)^(1/3) = {r_minus_src:.4e} m")
print(f"  c_3 / d^2 = (9/2) * (r_- / d)^2 = {frac_F5_bmv:.4e}")
print(f"  Delta phi_F5 = {dphi_F5_bmv:.4e} rad")
print(f"  [Comparison: naive (l_Pl/d)^2 = {frac_lpl_d2:.4e}]")

# (b) Yukawa R^2 scalaron of mass M_inf = 3e13 GeV
M_inf_GeV = 3.0e13
M_inf_eV = M_inf_GeV * 1e9
lambda_scal = hbar_c_eVm / M_inf_eV   # Compton wavelength in meters
exponent = d_bmv / lambda_scal
print(f"\n(b) R^2 Yukawa scalaron (M_inf = {M_inf_GeV:.1e} GeV):")
print(f"  Compton wavelength lambda_s = hbar*c / M_inf = {lambda_scal:.4e} m")
print(f"  Exponent d / lambda_s = {exponent:.4e}")
print(f"  Delta phi_Yukawa / Delta phi_N = (1/3) * exp(-{exponent:.4e}) = 10^(-{exponent / math.log(10):.4e})  (indistinguishable from 0 in IEEE float64)")
