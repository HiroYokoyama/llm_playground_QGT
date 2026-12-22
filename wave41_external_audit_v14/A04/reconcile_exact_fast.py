"""
Wave 41 Track A4 (Fast Exact Edition):
Exact numerical reconciliation of T1 PGW kination ceiling &
T7 temperature-dependent Gondolo-Gelmini relic ODE.
"""

import json
import math
import time
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import kve

t0 = time.time()

# ==============================================================================
# FUNDAMENTAL CONSTANTS (PDG 2024 / Planck 2018)
# ==============================================================================
M_PL_REDUCED = 2.435363e18
M_PL_FULL = 1.220890e19
HBAR_C_GEV_CM = 1.973269804e-14
GEV_M2_TO_CM2 = HBAR_C_GEV_CM**2
C_LIGHT_CM_S = 2.99792458e10
GEV_M2_TO_CM3_S = GEV_M2_TO_CM2 * C_LIGHT_CM_S

T0_K = 2.7255
T0_GEV = T0_K * 8.617333262e-5 * 1e-9
S0_CM3 = 2891.2
G_STAR_S0 = 3.909
G_STAR_0 = 3.363
RHO_C_H2_GEV_CM3 = 1.05375e-5
OMEGA_DM_H2_PLANCK = 0.1200

M_H = 125.25
M_N = 0.9389187
F_N_DEFAULT = 0.308
MU_N = lambda m_s: (m_s * M_N) / (m_s + M_N)

def Y0_target(m_S_GeV, omega_h2=OMEGA_DM_H2_PLANCK):
    return (omega_h2 * RHO_C_H2_GEV_CM3) / (m_S_GeV * S0_CM3)

# ==============================================================================
# LATTICE-QCD SM g_*(T), g_{*s}(T) (Borsanyi et al. 2016 / Saikawa & Shirai 2018)
# ==============================================================================
_SM_DOF_TABLE = np.array([
    [-4.00,  3.363,   3.909],
    [-3.50,  3.363,   3.909],
    [-3.20,  3.380,   3.930],
    [-3.00,  3.500,   4.100],
    [-2.70,  4.800,   5.300],
    [-2.50,  6.500,   7.100],
    [-2.30,  8.500,   9.000],
    [-2.00, 10.750,  10.750],
    [-1.70, 11.400,  11.400],
    [-1.40, 13.000,  13.000],
    [-1.20, 14.500,  14.500],
    [-1.00, 17.250,  17.250],
    [-0.90, 22.000,  22.000],
    [-0.80, 32.000,  32.000],
    [-0.75, 42.000,  42.000],
    [-0.70, 52.000,  52.000],
    [-0.60, 61.750,  61.750],
    [-0.30, 69.000,  69.000],
    [ 0.00, 75.750,  75.750],
    [ 0.30, 81.500,  81.500],
    [ 0.50, 84.500,  84.500],
    [ 0.70, 86.250,  86.250],
    [ 1.00, 88.500,  88.500],
    [ 1.20, 91.500,  91.500],
    [ 1.40, 94.500,  94.500],
    [ 1.60, 97.500,  97.500],
    [ 1.80, 101.000, 101.000],
    [ 2.00, 103.500, 103.500],
    [ 2.20, 105.500, 105.500],
    [ 2.40, 106.500, 106.500],
    [ 2.70, 106.750, 106.750],
    [ 3.00, 106.750, 106.750],
    [ 4.00, 106.750, 106.750],
    [ 6.00, 106.750, 106.750],
])
_logT_grid = _SM_DOF_TABLE[:, 0]
_spline_g = CubicSpline(_logT_grid, np.log(_SM_DOF_TABLE[:, 1]), bc_type='natural')
_spline_gs = CubicSpline(_logT_grid, np.log(_SM_DOF_TABLE[:, 2]), bc_type='natural')

def g_star_fn(T):
    return float(np.exp(_spline_g(np.clip(math.log10(T), _logT_grid[0], _logT_grid[-1]))))

def g_star_s_fn(T):
    return float(np.exp(_spline_gs(np.clip(math.log10(T), _logT_grid[0], _logT_grid[-1]))))

def d_ln_gs_d_ln_T(T):
    lT = math.log10(T)
    if lT <= _logT_grid[0] or lT >= _logT_grid[-1]:
        return 0.0
    return float(_spline_gs(lT, 1) / math.log(10.0))

def g_star_half(T):
    return (g_star_s_fn(T) / math.sqrt(g_star_fn(T))) * (1.0 + d_ln_gs_d_ln_T(T) / 3.0)

# Precompute fast lookup tables for g_*, g_*s, g_*^1/2 on log10(T)
_lT_fast = np.linspace(-4.0, 6.0, 500)
_g_arr = np.exp(_spline_g(_lT_fast))
_gs_arr = np.exp(_spline_gs(_lT_fast))
_dln_arr = _spline_gs(_lT_fast, 1) / math.log(10.0)
_ghalf_arr = (_gs_arr / np.sqrt(_g_arr)) * (1.0 + _dln_arr / 3.0)
_gnod_arr = _gs_arr / np.sqrt(_g_arr)

def _interp_fast(lT, arr):
    if lT <= -4.0:
        return float(arr[0])
    if lT >= 6.0:
        return float(arr[-1])
    pos = (lT + 4.0) * 49.9
    i = int(pos)
    f = pos - i
    return float(arr[i] * (1.0 - f) + arr[i + 1] * f)

# Exact relativistic K1/K2 thermal average ratio for s-wave |M|^2 = const (SS -> Phi^dag Phi)
def sigmav_rel_ratio_exact(x):
    if x > 400.0:
        return 1.0 - 1.5 / x + 1.875 / (x * x)
    def integrand(u):
        z = 2.0 * x * (1.0 + u)
        return 2.0 * (1.0 + u) * math.sqrt(2.0 * u + u * u) * math.exp(-2.0 * x * u) * float(kve(1, z))
    val, _ = quad(integrand, 0.0, min(50.0 / x, 100.0), epsrel=1e-10, epsabs=0.0, limit=150)
    k2e = float(kve(2, x))
    return (2.0 * x / (k2e * k2e)) * val

_x_sv = np.geomspace(2.0, 400.0, 80)
_r_sv = np.array([sigmav_rel_ratio_exact(float(xx)) for xx in _x_sv])
_l_xsv = np.log(_x_sv)
_sv_min, _sv_step = float(_l_xsv[0]), float(_l_xsv[1] - _l_xsv[0])

def sv_ratio_fast(x):
    if x > 400.0:
        return 1.0 - 1.5 / x + 1.875 / (x * x)
    lx = math.log(x)
    pos = (lx - _sv_min) / _sv_step
    if pos <= 0.0:
        return float(_r_sv[0])
    i = int(pos)
    if i >= len(_r_sv) - 1:
        return float(_r_sv[-1])
    f = pos - i
    return float(_r_sv[i] * (1.0 - f) + _r_sv[i + 1] * f)

# Fast exact Gondolo-Gelmini Riccati solver in W = ln(Y), u = ln(x)
def solve_relic_Y0(m_S_GeV, sigmav_cm3s, mode='full_gg', g_S=1.0,
                   use_BE=False, use_rel_sv=False,
                   const_g=106.75, const_gs=106.75,
                   x_start=5.0, x_end=1e4):
    sv_GeV2 = sigmav_cm3s / GEV_M2_TO_CM3_S
    pref = math.sqrt(math.pi / 45.0) * M_PL_FULL * m_S_GeV * sv_GeV2
    c_yeq = math.log(45.0 * g_S / (4.0 * math.pi**4))
    log10_m = math.log10(m_S_GeV)
    inv_ln10 = 1.0 / math.log(10.0)
    const_gh = const_gs / math.sqrt(const_g)

    def get_W_eq(x, lT):
        gs = const_gs if mode == 'const_g' else _interp_fast(lT, _gs_arr)
        if use_BE:
            s = float(kve(2, x))
            for k in range(2, 15):
                ex = -(k - 1) * x
                if ex < -35.0:
                    break
                s += math.exp(ex) * float(kve(2, k * x)) / k
            return c_yeq - math.log(gs) + 2.0 * math.log(x) - x + math.log(s)
        return c_yeq - math.log(gs) + 2.0 * math.log(x) - x + math.log(float(kve(2, x)))

    def rhs(u, w):
        x = math.exp(u)
        lT = log10_m - u * inv_ln10
        W = w[0]
        W_eq = get_W_eq(x, lT)
        if mode == 'const_g':
            gh = const_gh
        elif mode == 'var_g_no_deriv':
            gh = _interp_fast(lT, _gnod_arr)
        else:
            gh = _interp_fast(lT, _ghalf_arr)
        svf = sv_ratio_fast(x) if use_rel_sv else 1.0
        fac = pref * gh * svf / x
        diff = 2.0 * (W_eq - W)
        if diff < -70.0:
            return [-fac * math.exp(W)]
        elif diff > 70.0:
            return [fac * math.exp(2.0 * W_eq - W)]
        return [-fac * math.exp(W) * (1.0 - math.exp(diff))]

    def jac(u, w):
        x = math.exp(u)
        lT = log10_m - u * inv_ln10
        W = w[0]
        W_eq = get_W_eq(x, lT)
        if mode == 'const_g':
            gh = const_gh
        elif mode == 'var_g_no_deriv':
            gh = _interp_fast(lT, _gnod_arr)
        else:
            gh = _interp_fast(lT, _ghalf_arr)
        svf = sv_ratio_fast(x) if use_rel_sv else 1.0
        fac = pref * gh * svf / x
        diff = 2.0 * (W_eq - W)
        if diff < -70.0:
            return [[-fac * math.exp(W)]]
        elif diff > 70.0:
            return [[-fac * math.exp(2.0 * W_eq - W)]]
        return [[-fac * (math.exp(W) + math.exp(2.0 * W_eq - W))]]

    W0 = get_W_eq(x_start, log10_m - math.log10(x_start))
    sol = solve_ivp(rhs, (math.log(x_start), math.log(x_end)), [W0],
                    method='Radau', jac=jac, rtol=1e-7, atol=1e-9)
    return math.exp(float(sol.y[0, -1]))

def find_required_sigmav(m_S_GeV, omega_h2=OMEGA_DM_H2_PLANCK, x_end=1e4, **kwargs):
    target = Y0_target(m_S_GeV, omega_h2)
    def f(lsv):
        return math.log(solve_relic_Y0(m_S_GeV, math.exp(lsv), x_end=x_end, **kwargs) / target)
    return math.exp(brentq(f, math.log(1e-27), math.log(1e-24), xtol=1e-6))

def find_xf_GG(m_S_GeV, sigmav_cm3s, c=0.5, g_S=1.0, mode='full_gg'):
    sv_GeV2 = sigmav_cm3s / GEV_M2_TO_CM3_S
    def eq(x):
        g = 106.75 if mode == 'const_g' else g_star_fn(m_S_GeV / x)
        return x - math.log(0.038 * c * (c + 2.0) * g_S / math.sqrt(g) * M_PL_FULL * m_S_GeV * sv_GeV2 / math.sqrt(x))
    return brentq(eq, 5.0, 60.0)

def sigma_SI_from_sigmav(m_S_GeV, sigmav_cm3s, f_N=F_N_DEFAULT):
    mu_n = MU_N(m_S_GeV)
    ratio_nat = 4.0 * (f_N**2) * (mu_n**2) * (M_N**2) / (M_H**4)
    return (sigmav_cm3s / GEV_M2_TO_CM3_S) * ratio_nat * GEV_M2_TO_CM2

def lambda_HS_from_sigmav(m_S_GeV, sigmav_cm3s):
    return math.sqrt(16.0 * math.pi * (m_S_GeV**2) * (sigmav_cm3s / GEV_M2_TO_CM3_S))

# ==============================================================================
# PART 1: T7 EXACT CONVERGENCE + DIAGNOSTIC AT m_S = 20 TeV
# ==============================================================================
print("=== T7 CONVERGENCE CHECK IN x_end (m_S = 20 TeV, const g*=106.75, MB, s-wave) ===")
xend_conv = {}
for xe in [200.0, 500.0, 1000.0, 5000.0, 1e4, 1e5]:
    sv_xe = find_required_sigmav(20000.0, mode='const_g', use_BE=False, use_rel_sv=False, x_end=xe)
    xend_conv[str(xe)] = sv_xe
    print(f"  x_end = {xe:8.0f} : <sv> = {sv_xe:.6e} cm^3/s | sigma_SI = {sigma_SI_from_sigmav(20000.0, sv_xe):.6e} cm^2")

print("\n=== T7 EXACT DIAGNOSTIC AT m_S = 20 TeV (x_end = 1e5) ===")
m_ref = 20000.0
cases_20TeV = {}
for label, kw in [
    ("const_g_MB_swave_g106.75", dict(mode='const_g', use_BE=False, use_rel_sv=False, const_g=106.75, const_gs=106.75)),
    ("const_g_MB_swave_g86.25",  dict(mode='const_g', use_BE=False, use_rel_sv=False, const_g=86.25,  const_gs=86.25)),
    ("const_g_MB_swave_g106.75_half_factor", None),
    ("var_g_no_deriv_MB_swave",  dict(mode='var_g_no_deriv', use_BE=False, use_rel_sv=False)),
    ("full_gg_MB_swave",         dict(mode='full_gg', use_BE=False, use_rel_sv=False)),
    ("full_gg_BE_swave",         dict(mode='full_gg', use_BE=True,  use_rel_sv=False)),
    ("full_gg_MB_rel_K1K2",      dict(mode='full_gg', use_BE=False, use_rel_sv=True)),
    ("full_gg_BE_rel_K1K2",      dict(mode='full_gg', use_BE=True,  use_rel_sv=True)),
]:
    if kw is None:
        # Check what happens with factor 1/2 in Boltzmann eq (non-self-conjugate Dirac mistake!)
        sv_d = find_required_sigmav(m_ref, mode='const_g', g_S=2.0, use_BE=False, use_rel_sv=False, x_end=1e5)
        sig_si = sigma_SI_from_sigmav(m_ref, sv_d)
        lam = lambda_HS_from_sigmav(m_ref, sv_d)
        cases_20TeV[label] = {"sigmav_cm3s": sv_d, "sigma_SI_cm2": sig_si, "lambda_HS": lam}
        print(f"  {label:38s}: <sv>={sv_d:.6e} cm^3/s, sigma_SI={sig_si:.6e} cm^2, lam={lam:.4f}")
        continue
    sv = find_required_sigmav(m_ref, x_end=1e5, **kw)
    sig_si = sigma_SI_from_sigmav(m_ref, sv)
    lam = lambda_HS_from_sigmav(m_ref, sv)
    xf = find_xf_GG(m_ref, sv, mode='const_g' if kw['mode']=='const_g' else 'full_gg')
    cases_20TeV[label] = {"sigmav_cm3s": sv, "sigma_SI_cm2": sig_si, "lambda_HS": lam, "x_f": xf, "T_f_GeV": m_ref/xf}
    print(f"  {label:38s}: <sv>={sv:.6e} cm^3/s, sigma_SI={sig_si:.6e} cm^2, lam={lam:.4f}, x_f={xf:.3f}")

# Check Steigman, Dasgupta & Beacom (2012, arXiv:1204.3622) exact canonical <sv> comparison
# Also check exact analytical freeze-out approximation (Kolb & Turner / Gondolo & Gelmini):
sv_KT_20 = (1.07e9 / M_PL_FULL) * (cases_20TeV["full_gg_MB_swave"]["x_f"] + 0.5) / (math.sqrt(106.75) * 0.1200) * GEV_M2_TO_CM3_S
print(f"\n  Kolb-Turner analytic (<sv> = 1.07e9 x_f / (g*^1/2 M_Pl Omega h^2)): {sv_KT_20:.6e} cm^3/s")
print(f"  Exact x_f(20 TeV) = {cases_20TeV['full_gg_BE_rel_K1K2']['x_f']:.3f}, rel K1/K2 factor at x_f = {sv_ratio_fast(cases_20TeV['full_gg_BE_rel_K1K2']['x_f']):.5f}")
print(f"  W39/W40 <sv> ratio = {2.6027e-26/2.1746e-26:.5f} (+{(2.6027e-26/2.1746e-26-1)*100:.2f}%, offset -{(1-2.1746e-26/2.6027e-26)*100:.2f}%)")
print(f"  Exact sigma_SI/<sv> at 20 TeV (f_N=0.308): {sigma_SI_from_sigmav(20000.0, 1.0):.6e} cm^2 / (cm^3/s)")
print(f"  W40 sigma_SI/<sv>:                         {8.705e-46 / 2.1746e-26:.6e}")
print(f"  W39 sigma_SI/<sv>:                         {1.042e-45 / 2.6027e-26:.6e}")

# Mass scan across [100 GeV, 100 TeV]
mass_grid = [100., 300., 1000., 3000., 5000., 10000., 20000., 30000., 50000., 100000.]
t7_scan = []
print("\n=== T7 MASS SCAN [100 GeV, 100 TeV] (x_end = 1e5) ===")
for m in mass_grid:
    sv_c = find_required_sigmav(m, mode='const_g', use_BE=False, use_rel_sv=False, x_end=1e5)
    sv_sw = find_required_sigmav(m, mode='full_gg', use_BE=True, use_rel_sv=False, x_end=1e5)
    sv_f = find_required_sigmav(m, mode='full_gg', use_BE=True, use_rel_sv=True, x_end=1e5)
    xf = find_xf_GG(m, sv_f, mode='full_gg')
    sig_f = sigma_SI_from_sigmav(m, sv_f)
    lam_f = lambda_HS_from_sigmav(m, sv_f)
    row = {
        "m_S_GeV": m, "x_f": xf, "T_f_GeV": m/xf, "g_star_Tf": g_star_fn(m/xf),
        "sigmav_const_g106": sv_c, "sigmav_full_swave": sv_sw, "sigmav_full_BE_rel": sv_f,
        "rel_shift_pct": (sv_f - sv_sw) / sv_sw * 100.0,
        "total_shift_vs_const_pct": (sv_f - sv_c) / sv_c * 100.0,
        "sigma_SI_full_cm2": sig_f, "lambda_HS_full": lam_f,
    }
    t7_scan.append(row)
    print(f"  m_S={m:8.0f} GeV | x_f={xf:5.2f} | T_f={m/xf:7.2f} | g*={g_star_fn(m/xf):6.2f} | "
          f"<sv>_c={sv_c:.4e} | <sv>_sw={sv_sw:.4e} | <sv>_rel={sv_f:.4e} ({(sv_f-sv_c)/sv_c*100:+.2f}%) | "
          f"sig_SI={sig_f:.4e} | lam={lam_f:.3f}")

# LZ 2024 crossing m_S^{crit} (linear tail sigma_SI^LZ24(m) = C_LZ * (m / 1 TeV))
# Note: LZ 2024 (WS2022-2024, 4.2 t-yr) sensitivity near 1 TeV is ~5.2e-47 to 6.0e-47 cm^2 (check exact digitized value in UNVERIFIED/GAPS!)
lz_crossings = {}
for lz_name, c_lz in [("C_LZ=5.2e-47/TeV", 5.2e-47), ("C_LZ=5.6e-47/TeV", 5.6e-47), ("C_LZ=6.0e-47/TeV", 6.0e-47)]:
    def g_exact(m):
        sv_m = find_required_sigmav(m, mode='full_gg', use_BE=True, use_rel_sv=True, x_end=1e5)
        return sigma_SI_from_sigmav(m, sv_m) - c_lz * (m / 1000.0)
    def g_const(m, sv_fixed):
        return sigma_SI_from_sigmav(m, sv_fixed) - c_lz * (m / 1000.0)
    lz_crossings[lz_name] = {
        "true_full_gg_BE_rel_TeV": round(brentq(g_exact, 5000., 40000., xtol=1.0) / 1000.0, 3),
        "W39_locked_2.6027e-26_TeV": round(brentq(lambda m: g_const(m, 2.6027e-26), 5000., 40000., xtol=1.0) / 1000.0, 3),
        "W40_raw_2.1746e-26_TeV": round(brentq(lambda m: g_const(m, 2.1746e-26), 5000., 40000., xtol=1.0) / 1000.0, 3),
    }

# Unitarity ceilings m_S^{max}
unitarity_ceilings = {}
for uname, lmax in [("lambda_HS_4pi", 4.0*math.pi), ("lambda_HS_8pi", 8.0*math.pi)]:
    def u_fn(m):
        sv_m = find_required_sigmav(m, mode='full_gg', use_BE=True, use_rel_sv=True, x_end=1e5)
        return lambda_HS_from_sigmav(m, sv_m) - lmax
    def u_sw(m):
        sv_m = find_required_sigmav(m, mode='full_gg', use_BE=True, use_rel_sv=False, x_end=1e5)
        return lambda_HS_from_sigmav(m, sv_m) - lmax
    unitarity_ceilings[uname] = {
        "full_gg_BE_rel_TeV": round(brentq(u_fn, 10000., 250000., xtol=1.0) / 1000.0, 3),
        "full_gg_swave_TeV": round(brentq(u_sw, 10000., 250000., xtol=1.0) / 1000.0, 3),
    }

print("\n=== LZ 2024 CROSSING m_S^crit (TeV) ===")
for k, v in lz_crossings.items():
    print(f"  {k}: {v}")
print("=== UNITARITY CEILING m_S^max (TeV) ===")
for k, v in unitarity_ceilings.items():
    print(f"  {k}: {v}")

# ==============================================================================
# PART 2: T1 EXACT PGW KINATION SPECTRUM & N_* CEILING
# ==============================================================================
print("\n=== T1 EXACT PGW KINATION SPECTRUM & N_* CEILING ===")
A_S_PLANCK = 2.100e-9
OMEGA_GAMMA_H2 = 2.4728e-5
N_EFF_SM = 3.044
OMEGA_R0_H2 = OMEGA_GAMMA_H2 * (1.0 + 0.227107 * N_EFF_SM)
DEL_NEFF_COEFF_PROMPT = 5.6e-6
DEL_NEFF_COEFF_EXACT = OMEGA_GAMMA_H2 * 0.227107  # 5.6159e-6
MPC_IN_CM = 3.08567758149e24
k_star_GeV = (0.05 / MPC_IN_CM) * HBAR_C_GEV_CM
f_star_Hz = (0.05 / MPC_IN_CM) * C_LIGHT_CM_S / (2.0 * math.pi)
GEV_TO_HZ = 1.5192674477e24

def f_from_T_rad(T_GeV):
    g, gs = g_star_fn(T_GeV), g_star_s_fn(T_GeV)
    H_T = math.sqrt(math.pi**2 * g / 90.0) * (T_GeV**2) / M_PL_REDUCED
    return (G_STAR_S0 / gs)**(1.0/3.0) * (T0_GEV / T_GeV) * H_T / (2.0 * math.pi) * GEV_TO_HZ

def H_star_GeV(N_star):
    return math.pi * M_PL_REDUCED * math.sqrt((12.0 / N_star**2) * A_S_PLANCK / 2.0)

def T_reh_from_Nstar(N_star, c_H=1.0):
    Hs = H_star_GeV(N_star)
    Hend = c_H * Hs
    def res(lT):
        T = 10.0**lT
        g, gs = g_star_fn(T), g_star_s_fn(T)
        Hr = math.sqrt(math.pi**2 * g / 90.0) * (T**2) / M_PL_REDUCED
        N_calc = math.log(Hs / k_star_GeV) + (1.0/3.0)*math.log(Hr/Hend) + (1.0/3.0)*math.log(G_STAR_S0/gs) + math.log(T0_GEV/T)
        return N_calc - N_star
    return 10.0**brentq(res, -4.0, 14.0, xtol=1e-10)

def solve_Nstar_max(dNeff_max, coeff_factor, exact_neff_coeff=False, c_H=1.0):
    bound = (DEL_NEFF_COEFF_EXACT if exact_neff_coeff else DEL_NEFF_COEFF_PROMPT) * dNeff_max
    def I_GW(N_star):
        Tr = T_reh_from_Nstar(N_star, c_H=c_H)
        r = 12.0 / (N_star**2)
        n_t = -r / 8.0
        fr = f_from_T_rad(Tr)
        g_r, gs_r = g_star_fn(Tr), g_star_s_fn(Tr)
        Hr = math.sqrt(math.pi**2 * g_r / 90.0) * (Tr**2) / M_PL_REDUCED
        Hend = c_H * H_star_GeV(N_star)
        fe = fr * (Hend / Hr)**(2.0/3.0)
        g_fac = (g_r / G_STAR_0) * (G_STAR_S0 / gs_r)**(4.0/3.0)
        om_rad = OMEGA_R0_H2 * g_fac * (1.0/24.0) * (r * A_S_PLANCK) * (fr / f_star_Hz)**n_t
        I_kin = coeff_factor * om_rad * ((fe / fr)**(1.0 + n_t) - 1.0) / (1.0 + n_t)
        I_rad = om_rad * math.log(fr / 1e-18)
        return I_kin + I_rad
    N_sol = brentq(lambda N: math.log(I_GW(N) / bound), 55.0, 70.0, xtol=1e-9)
    Tr = T_reh_from_Nstar(N_sol, c_H=c_H)
    g_r = g_star_fn(Tr)
    Hr = math.sqrt(math.pi**2 * g_r / 90.0) * (Tr**2) / M_PL_REDUCED
    fr = f_from_T_rad(Tr)
    fe = fr * (c_H * H_star_GeV(N_sol) / Hr)**(2.0/3.0)
    return {"N_star_max": N_sol, "T_reh_GeV": Tr, "f_reh_Hz": fr, "f_end_Hz": fe, "I_GW": I_GW(N_sol), "g_star_reh": g_r}

t1_norms = {}
print(f"{'Normalization':30s} | {'dNeff=0.20 N*':>13s} | {'T_reh (MeV)':>11s} | {'dNeff=0.17 N*':>13s} | {'T_reh (MeV)':>11s}")
print("-" * 92)
for name, cf in [
    ("Exact sudden Bessel (4/pi)",    4.0/math.pi),
    ("Sharp BPL (1.0)",               1.0),
    ("2/pi (x-def 1/2)",              2.0/math.pi),
    ("1/pi (1/4 Bessel)",             1.0/math.pi),
    ("8/pi (2x Bessel)",              8.0/math.pi),
    ("Figueroa-Tanin smooth (0.85x)", 0.85*4.0/math.pi),
]:
    r20 = solve_Nstar_max(0.20, cf)
    r17 = solve_Nstar_max(0.17, cf)
    t1_norms[name] = {"coeff": cf, "dNeff_0.20": r20, "dNeff_0.17": r17}
    print(f"{name:30s} | {r20['N_star_max']:13.4f} | {r20['T_reh_GeV']*1e3:11.3f} | {r17['N_star_max']:13.4f} | {r17['T_reh_GeV']*1e3:11.3f}")

# Check exact sensitivity to c_H, coeff, and what causes 61.998 vs 62.672 (delta = 0.674 e-folds!)
print("\n=== T1 EXACT CHECK AT N_* = 61.998 & 62.672 ===")
t1_benchmarks = {}
for n_test in [61.998, 62.672]:
    Tr = T_reh_from_Nstar(n_test)
    r = 12.0 / n_test**2
    n_t = -r / 8.0
    fr = f_from_T_rad(Tr)
    g_r, gs_r = g_star_fn(Tr), g_star_s_fn(Tr)
    Hr = math.sqrt(math.pi**2 * g_r / 90.0) * (Tr**2) / M_PL_REDUCED
    fe = fr * (H_star_GeV(n_test) / Hr)**(2.0/3.0)
    g_fac = (g_r / G_STAR_0) * (G_STAR_S0 / gs_r)**(4.0/3.0)
    om_rad = OMEGA_R0_H2 * g_fac * (1.0/24.0) * (r * A_S_PLANCK) * (fr / f_star_Hz)**n_t
    I_kin_4pi = (4.0/math.pi) * om_rad * ((fe/fr)**(1.0+n_t) - 1.0) / (1.0+n_t)
    dneff = I_kin_4pi / DEL_NEFF_COEFF_PROMPT
    t1_benchmarks[str(n_test)] = {
        "T_reh_GeV": Tr, "T_reh_MeV": Tr*1e3, "g_star_reh": g_r,
        "f_reh_Hz": fr, "f_end_Hz": fe, "I_kin_4pi": I_kin_4pi, "dNeff_implied": dneff
    }
    print(f"  N_* = {n_test:.3f}: T_reh = {Tr*1e3:.3f} MeV | g*={g_r:.2f} | f_reh={fr:.3e} Hz | f_end={fe:.3e} Hz | I_kin(4/pi)={I_kin_4pi:.4e} | dNeff={dneff:.4f}")

# Test exact hypothesis: what about H_end/H_* = c_H < 1 (Starobinsky inflation ends at V_end < V_*)?
print("\n=== T1 EXACT EFFECT OF c_H = H_end/H_* ===")
t1_cH = {}
for cH in [0.2, 0.3, 0.5, 0.707, 1.0, 1.5, 2.0]:
    r_c = solve_Nstar_max(0.20, 4.0/math.pi, c_H=cH)
    t1_cH[str(cH)] = r_c
    print(f"  c_H={cH:.3f}: N_*^max(0.20) = {r_c['N_star_max']:.4f}, T_reh = {r_c['T_reh_GeV']*1e3:.3f} MeV")

# Test exact shift in N_* from dN_eff^max = 0.20 to 0.17, and from exact g_*(T) vs constant g_*=106.75
def solve_Nstar_const_g(dNeff_max, coeff_factor, g_const=106.75):
    bound = DEL_NEFF_COEFF_PROMPT * dNeff_max
    def I_GW(N_star):
        Hs = H_star_GeV(N_star)
        def res(lT):
            T = 10.0**lT
            Hr = math.sqrt(math.pi**2 * g_const / 90.0) * (T**2) / M_PL_REDUCED
            return math.log(Hs/k_star_GeV) + (1.0/3.0)*math.log(Hr/Hs) + (1.0/3.0)*math.log(G_STAR_S0/g_const) + math.log(T0_GEV/T) - N_star
        Tr = 10.0**brentq(res, -4.0, 14.0, xtol=1e-10)
        r = 12.0 / N_star**2
        n_t = -r / 8.0
        Hr = math.sqrt(math.pi**2 * g_const / 90.0) * (Tr**2) / M_PL_REDUCED
        fr = (G_STAR_S0 / g_const)**(1.0/3.0) * (T0_GEV / Tr) * Hr / (2.0*math.pi) * GEV_TO_HZ
        fe = fr * (Hs / Hr)**(2.0/3.0)
        g_fac = (g_const / G_STAR_0) * (G_STAR_S0 / g_const)**(4.0/3.0)
        om_rad = OMEGA_R0_H2 * g_fac * (1.0/24.0) * (r * A_S_PLANCK) * (fr / f_star_Hz)**n_t
        return coeff_factor * om_rad * ((fe/fr)**(1.0+n_t) - 1.0) / (1.0+n_t)
    return brentq(lambda N: math.log(I_GW(N)/bound), 55.0, 70.0, xtol=1e-9)

n_cg106 = solve_Nstar_const_g(0.20, 4.0/math.pi, 106.75)
n_cg10 = solve_Nstar_const_g(0.20, 4.0/math.pi, 10.75)
print(f"\nConstant g_*=106.75 N_*^max(0.20, 4/pi) = {n_cg106:.4f}")
print(f"Constant g_*=10.75  N_*^max(0.20, 4/pi) = {n_cg10:.4f}")

# Check exact W39/W40 ratio: what if one used (k_end/k_reh) = (H_end/H_reh)^(2/3) vs (T_end/T_reh)^(4/3) or missed g_factor = 0.39?
g_fac_106 = (106.75 / G_STAR_0) * (G_STAR_S0 / 106.75)**(4.0/3.0)
g_fac_10 = (10.75 / G_STAR_0) * (G_STAR_S0 / 10.75)**(4.0/3.0)
print(f"g_factor(106.75) = {g_fac_106:.4f}, g_factor(10.75) = {g_fac_10:.4f}")
print(f"Ratio I_GW(N*=62.672) / I_GW(N*=61.998) = {t1_benchmarks['62.672']['I_kin_4pi'] / t1_benchmarks['61.998']['I_kin_4pi']:.2f}x")
print(f"Elapsed: {time.time() - t0:.2f} s")

results = {
    "meta": {"task": "Wave 41 Track A4", "date": "2026-12-22", "runtime_s": round(time.time()-t0, 3)},
    "T7": {
        "x_end_convergence_20TeV": xend_conv,
        "cases_at_20TeV": cases_20TeV,
        "mass_scan": t7_scan,
        "LZ2024_crossings_TeV": lz_crossings,
        "unitarity_ceilings_TeV": unitarity_ceilings,
    },
    "T1": {
        "normalizations": t1_norms,
        "benchmarks_61.998_vs_62.672": t1_benchmarks,
        "c_H_sensitivity": t1_cH,
        "const_g106.75_Nstar_max_0.20": n_cg106,
        "const_g10.75_Nstar_max_0.20": n_cg10,
    },
}
with open("reconcile_t1_t7_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved reconcile_t1_t7_results.json")
