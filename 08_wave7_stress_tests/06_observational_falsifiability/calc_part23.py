import math
import numpy as np
from scipy import optimize, integrate

# Physical constants (SI / CODATA 2018+)
l_Pl = 1.616255e-35          # m
M_Pl_red = 2.435e18          # GeV (reduced Planck mass)
G_N = 6.67430e-11            # m^3 kg^-1 s^-2
hbar = 1.054571817e-34       # J s
c_light = 299792458.0        # m/s
hbar_c_eVm = 1.973269804e-7  # eV * m

print("="*80)
print("PART 2: WAVE 5 R + R^2 + R^3 STAROBINSKY INFLATION (N_e = 55)")
print("="*80)

def compute_inflation_fR(gamma3, N_target=55.0):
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
    def dV_dx(x):
        Fx = F(x)
        Fpx = Fp(x)
        return (N_num_p(x)*Fx - 2.0*N_num(x)*Fpx) / Fx**3
    def dV_dphi(x):
        return dV_dx(x) / dphi_dx(x)
    def eps_V(x):
        Vx = V_dim(x)
        if Vx <= 0:
            return np.nan
        return 0.5 * (dV_dphi(x) / Vx)**2
    def eta_V(x):
        h = max(1e-6 * x, 1e-8)
        d2V_dphidx = (dV_dphi(x + h) - dV_dphi(x - h)) / (2.0 * h)
        return (d2V_dphidx / dphi_dx(x)) / V_dim(x)
    def dN_dx(x):
        return (V_dim(x) / dV_dphi(x)) * dphi_dx(x)

    # Check domain upper limit:
    # For gamma3 < 0: F'(x) = 1/3 + 6 g3 x = 0 at x_Fmax = -1 / (18 g3). Beyond this f''(R) < 0 (scalaron tachyon/ghost).
    # For gamma3 > 0: V'(x) can vanish (hilltop maximum) when g3 x^3 term drives V -> 0 as x -> inf.
    if gamma3 < 0:
        x_Fmax = -1.0 / (18.0 * gamma3)
        x_upper_search = x_Fmax * 0.99999
        note_limit = f"x_Fmax={x_Fmax:.1f}"
    elif gamma3 > 0:
        x_Fmax = np.inf
        # Check where V'(x) = 0 (since V ~ 2 g3 x^3 / (9 g3^2 x^4) = 2/(9 g3 x) -> 0!)
        # For g3 > 0, V has a hilltop maximum!
        def vp(x):
            return N_num_p(x)*F(x) - 2.0*N_num(x)*Fp(x)
        xs = np.logspace(0.5, 5, 2000)
        vals = [vp(xi) for xi in xs]
        x_top = np.inf
        for i in range(len(xs)-1):
            if vals[i] > 0 and vals[i+1] <= 0:
                x_top = optimize.brentq(vp, xs[i], xs[i+1])
                break
        x_upper_search = x_top * 0.9999
        note_limit = f"x_top={x_top:.1f}"
    else:
        x_Fmax = np.inf
        x_upper_search = 1e4
        note_limit = "inf"

    x_end = optimize.brentq(lambda x: eps_V(x) - 1.0, 1.0, min(10.0, x_upper_search * 0.5))

    def N_of_x(x_star):
        val, _ = integrate.quad(dN_dx, x_end, x_star, epsabs=1e-10, epsrel=1e-10, limit=200)
        return val

    N_max = N_of_x(x_upper_search)
    if N_max < N_target:
        return {'gamma3': gamma3, 'status': f'MAX N_e={N_max:.1f} < {N_target} ({note_limit})', 'note': note_limit}

    x_star = optimize.brentq(lambda x: N_of_x(x) - N_target, x_end * 1.01, x_upper_search)
    eps = eps_V(x_star)
    eta = eta_V(x_star)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r_tens = 16.0 * eps
    return {
        'gamma3': gamma3,
        'status': 'OK',
        'x_end': x_end,
        'x_star': x_star,
        'note': note_limit,
        'eps': eps,
        'eta': eta,
        'n_s': ns,
        'r': r_tens,
        'N_max': N_max,
    }

print("\nCase A: NEGATIVE cubic coupling gamma_3 < 0 (Wave 5 lambda_3* < 0 sign):")
print(f"{'gamma_3':>10} {'x_end':>7} {'x_*':>9} {'x_limit':>12} {'eps_V':>11} {'eta_V':>11} {'n_s':>9} {'r':>10} {'Status'}")
for g3 in [0.0, -1e-5, -1e-4, -5e-4, -1e-3]:
    res = compute_inflation_fR(g3, N_target=55.0)
    if res['status'] == 'OK':
        print(f"{g3:>10.1e} {res['x_end']:>7.4f} {res['x_star']:>9.3f} {res['note']:>12} {res['eps']:>11.4e} {res['eta']:>11.4e} {res['n_s']:>9.5f} {res['r']:>10.5f} {res['status']}")
    else:
        print(f"{g3:>10.1e}  --     --       {res['note']:>12}  --          --          --        --         {res['status']}")

print("\nCase B (comparison): POSITIVE cubic coupling gamma_3 > 0 (hilltop regime):")
print(f"{'gamma_3':>10} {'x_end':>7} {'x_*':>9} {'x_limit':>12} {'eps_V':>11} {'eta_V':>11} {'n_s':>9} {'r':>10} {'Status'}")
for g3 in [1e-5, 1e-4, 5e-4, 1e-3]:
    res = compute_inflation_fR(g3, N_target=55.0)
    if res['status'] == 'OK':
        print(f"{g3:>10.1e} {res['x_end']:>7.4f} {res['x_star']:>9.3f} {res['note']:>12} {res['eps']:>11.4e} {res['eta']:>11.4e} {res['n_s']:>9.5f} {res['r']:>10.5f} {res['status']}")
    else:
        print(f"{g3:>10.1e}  --     --       {res['note']:>12}  --          --          --        --         {res['status']}")

# Compare against Planck 2018 + BICEP/Keck: n_s = 0.9649 +/- 0.0042, r < 0.036
print("\nComparison with Planck 2018 + BICEP/Keck (n_s = 0.9649 +/- 0.0042, r < 0.036):")
print("  At N_e = 55, pure Starobinsky gives n_s = 0.96498, r = 0.00350 (analytic: 1-2/N = 0.96364, 12/N^2 = 0.00397).")
print("  Find critical |gamma_3| where n_s leaves 1-sigma (0.9607..0.9691) and 2-sigma (0.9565..0.9733) for gamma_3 < 0:")
for label, ns_target in [("n_s = 0.9691 (+1 sigma)", 0.9691), ("n_s = 0.9733 (+2 sigma)", 0.9733)]:
    g_crit = optimize.brentq(lambda g: compute_inflation_fR(g, 55.0)['n_s'] - ns_target, -1e-5, -1e-8)
    res_c = compute_inflation_fR(g_crit, 55.0)
    print(f"  {label}: gamma_3 = {g_crit:.4e} (r = {res_c['r']:.5f}, x_* = {res_c['x_star']:.2f})")

print("\n  Fine scan near Planck bound (gamma_3 < 0):")
for g3 in [-1e-6, -2e-6, -5e-6]:
    res_c = compute_inflation_fR(g3, 55.0)
    print(f"  gamma_3 = {g3:.1e}: n_s = {res_c['n_s']:.5f}, r = {res_c['r']:.5f}, eps_V = {res_c['eps']:.4e}, eta_V = {res_c['eta']:.4e}, x_* = {res_c['x_star']:.2f}")

# Also find exact gamma_3 < 0 where N_max = 55
print("\n  Check gamma_3 < 0: f''(R) = 1/3 + 6 gamma_3 x vanishes at x_Fmax = 1/(18|gamma_3|).")
print("  At x_* for gamma_3 = -1e-3, x_Fmax = 55.56 -> maximum slow-roll e-folds < 55? Check above!")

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
# Weak-field potential: Phi/c^2 = (F_5 - 1)/2 = -M/r - (9/2) M r_-^2 / r^3
# => V(r) = -(G m1 m2 / r) * (1 + (9/2) r_-^2 / r^2)
M_src_geom = G_N * m1 / c_light**2
r_minus_src = (2.0 * l_Pl**2 * M_src_geom)**(1.0/3.0)
c3_over_M = 4.5 * r_minus_src**2   # m^2
frac_F5_bmv = c3_over_M / d_bmv**2
dphi_F5_bmv = frac_F5_bmv * dphi_N
frac_lpl_d2 = (l_Pl / d_bmv)**2

print(f"\n(a) F_5(r) c_3/r^3 correction (ell = l_Pl):")
print(f"  Source mass geometric radius M = Gm/c^2 = {M_src_geom:.4e} m")
print(f"  Inner horizon r_- = (2 l_Pl^2 M)^(1/3) = {r_minus_src:.4e} m")
print(f"  c_3 / M = (9/2) r_-^2 = {c3_over_M:.4e} m^2")
print(f"  Delta phi_F5 / Delta phi_N = (9/2)(r_-/d)^2 = {frac_F5_bmv:.4e}")
print(f"  Delta phi_F5 = {dphi_F5_bmv:.4e} rad")
print(f"  [Comparison: naive (l_Pl / d)^2 = {frac_lpl_d2:.4e}]")

# (b) Yukawa R^2 scalaron of mass M_inf = 3e13 GeV
M_inf_GeV = 3.0e13
M_inf_eV = M_inf_GeV * 1e9
lambda_scal = hbar_c_eVm / M_inf_eV   # Compton wavelength in meters
exponent = d_bmv / lambda_scal
print(f"\n(b) R^2 Yukawa scalaron (M_inf = {M_inf_GeV:.1e} GeV):")
print(f"  Compton wavelength lambda_s = hbar*c / M_inf = {lambda_scal:.4e} m")
print(f"  Ratio d / lambda_s = {exponent:.4e}")
print(f"  Delta phi_Yukawa / Delta phi_N = (1/3) * exp(-{exponent:.4e}) = 10^(-{exponent / math.log(10):.4e})")
