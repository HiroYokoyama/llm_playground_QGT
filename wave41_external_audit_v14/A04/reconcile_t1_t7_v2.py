"""Run T1 exact PGW kination ceiling + T7 fast mass scan & LZ/unitarity reconciliation."""
import json
import math
import time
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import kve

t0 = time.time()

M_PL_REDUCED = 2.435363e18
M_PL_FULL = 1.220890e19
HBAR_C_GEV_CM = 1.973269804e-14
GEV_M2_TO_CM2 = HBAR_C_GEV_CM**2
C_LIGHT_CM_S = 2.99792458e10
GEV_M2_TO_CM3_S = GEV_M2_TO_CM2 * C_LIGHT_CM_S
GEV_TO_HZ = 1.5192674477e24
MPC_IN_CM = 3.08567758149e24

T0_GEV = 2.7255 * 8.617333262e-5 * 1e-9
S0_CM3 = 2891.2
G_STAR_S0 = 3.909
G_STAR_0 = 3.363
RHO_C_H2_GEV_CM3 = 1.05375e-5
OMEGA_DM_H2 = 0.1200
M_H = 125.25
M_N = 0.9389187
F_N = 0.308

_SM_DOF = np.array([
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
_sp_g = CubicSpline(_SM_DOF[:, 0], np.log(_SM_DOF[:, 1]), bc_type='natural')
_sp_gs = CubicSpline(_SM_DOF[:, 0], np.log(_SM_DOF[:, 2]), bc_type='natural')

def g_star(T):
    return float(np.exp(_sp_g(np.clip(math.log10(T), -4.0, 6.0))))

def g_star_s(T):
    return float(np.exp(_sp_gs(np.clip(math.log10(T), -4.0, 6.0))))

def dln_gs_dln_T(T):
    lT = math.log10(T)
    if lT <= -4.0 or lT >= 6.0:
        return 0.0
    return float(_sp_gs(lT, 1) / math.log(10.0))

# ==============================================================================
# PART 2: T1 EXACT PGW KINATION SPECTRUM & N_* CEILING
# ==============================================================================
print("=== PART 2: T1 EXACT PGW KINATION SPECTRUM & N_* CEILING ===")
A_S = 2.100e-9
OMEGA_GAMMA_H2 = 2.4728e-5
N_EFF_SM = 3.044
OMEGA_R0_H2 = OMEGA_GAMMA_H2 * (1.0 + 0.227107 * N_EFF_SM)
DEL_NEFF_COEFF_PROMPT = 5.6e-6
DEL_NEFF_COEFF_EXACT = OMEGA_GAMMA_H2 * 0.227107

k_star_GeV = (0.05 / MPC_IN_CM) * HBAR_C_GEV_CM
f_star_Hz = (0.05 / MPC_IN_CM) * C_LIGHT_CM_S / (2.0 * math.pi)

def f_from_T_rad(T_GeV):
    g, gs = g_star(T_GeV), g_star_s(T_GeV)
    H_T = math.sqrt(math.pi**2 * g / 90.0) * (T_GeV**2) / M_PL_REDUCED
    return (G_STAR_S0 / gs)**(1.0/3.0) * (T0_GEV / T_GeV) * H_T / (2.0 * math.pi) * GEV_TO_HZ

def H_star_GeV(N_star):
    return math.pi * M_PL_REDUCED * math.sqrt((12.0 / N_star**2) * A_S / 2.0)

def T_reh_from_Nstar(N_star, c_H=1.0):
    Hs = H_star_GeV(N_star)
    Hend = c_H * Hs
    def res(lT):
        T = 10.0**lT
        g, gs = g_star(T), g_star_s(T)
        Hr = math.sqrt(math.pi**2 * g / 90.0) * (T**2) / M_PL_REDUCED
        N_calc = math.log(Hs / k_star_GeV) + (1.0/3.0)*math.log(Hr/Hend) + (1.0/3.0)*math.log(G_STAR_S0/gs) + math.log(T0_GEV/T)
        return N_calc - N_star
    return 10.0**brentq(res, -4.0, 16.0, xtol=1e-10)

def solve_Nstar_max(dNeff_max, coeff_factor, exact_neff_coeff=False, c_H=1.0):
    bound = (DEL_NEFF_COEFF_EXACT if exact_neff_coeff else DEL_NEFF_COEFF_PROMPT) * dNeff_max
    def I_GW(N_star):
        Tr = T_reh_from_Nstar(N_star, c_H=c_H)
        r = 12.0 / (N_star**2)
        n_t = -r / 8.0
        fr = f_from_T_rad(Tr)
        g_r, gs_r = g_star(Tr), g_star_s(Tr)
        Hr = math.sqrt(math.pi**2 * g_r / 90.0) * (Tr**2) / M_PL_REDUCED
        Hend = c_H * H_star_GeV(N_star)
        fe = fr * (Hend / Hr)**(2.0/3.0)
        g_fac = (g_r / G_STAR_0) * (G_STAR_S0 / gs_r)**(4.0/3.0)
        om_rad = OMEGA_R0_H2 * g_fac * (1.0/24.0) * (r * A_S) * (fr / f_star_Hz)**n_t
        I_kin = coeff_factor * om_rad * ((fe / fr)**(1.0 + n_t) - 1.0) / (1.0 + n_t)
        I_rad = om_rad * math.log(fr / 1e-18)
        return I_kin + I_rad
    N_sol = brentq(lambda N: math.log(I_GW(N) / bound), 57.0, 69.5, xtol=1e-9)
    Tr = T_reh_from_Nstar(N_sol, c_H=c_H)
    g_r = g_star(Tr)
    Hr = math.sqrt(math.pi**2 * g_r / 90.0) * (Tr**2) / M_PL_REDUCED
    fr = f_from_T_rad(Tr)
    fe = fr * (c_H * H_star_GeV(N_sol) / Hr)**(2.0/3.0)
    return {"N_star_max": round(N_sol, 4), "T_reh_GeV": Tr, "T_reh_MeV": round(Tr*1e3, 3),
            "f_reh_Hz": fr, "f_end_Hz": fe, "I_GW": I_GW(N_sol), "g_star_reh": round(g_r, 3)}

print(f"{'Normalization':30s} | {'dNeff=0.20 N*':>13s} | {'T_reh (MeV)':>11s} | {'dNeff=0.17 N*':>13s} | {'T_reh (MeV)':>11s}")
print("-" * 92)
t1_norms = {}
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
    t1_norms[name] = {"coeff": round(cf, 5), "dNeff_0.20": r20, "dNeff_0.17": r17}
    print(f"{name:30s} | {r20['N_star_max']:13.4f} | {r20['T_reh_MeV']:11.3f} | {r17['N_star_max']:13.4f} | {r17['T_reh_MeV']:11.3f}")

print("\nExact N_* with exact 5.6159e-6 coeff (4/pi):", solve_Nstar_max(0.20, 4.0/math.pi, exact_neff_coeff=True)["N_star_max"])

# Check the EXACT 61.998 vs 62.672 benchmarks!
print("\n=== T1 BENCHMARKS: N_* = 61.998 vs 62.672 ===")
t1_bench = {}
for n_test in [61.998, 62.672]:
    Tr = T_reh_from_Nstar(n_test)
    r = 12.0 / n_test**2
    n_t = -r / 8.0
    fr = f_from_T_rad(Tr)
    g_r, gs_r = g_star(Tr), g_star_s(Tr)
    Hr = math.sqrt(math.pi**2 * g_r / 90.0) * (Tr**2) / M_PL_REDUCED
    fe = fr * (H_star_GeV(n_test) / Hr)**(2.0/3.0)
    g_fac = (g_r / G_STAR_0) * (G_STAR_S0 / gs_r)**(4.0/3.0)
    om_rad = OMEGA_R0_H2 * g_fac * (1.0/24.0) * (r * A_S) * (fr / f_star_Hz)**n_t
    I_4pi = (4.0/math.pi) * om_rad * ((fe/fr)**(1.0+n_t) - 1.0) / (1.0+n_t)
    t1_bench[str(n_test)] = {
        "T_reh_GeV": Tr, "T_reh_MeV": Tr*1e3, "g_star_reh": g_r,
        "f_reh_Hz": fr, "f_end_Hz": fe, "I_kin_4pi": I_4pi,
        "dNeff_4pi": I_4pi / DEL_NEFF_COEFF_PROMPT,
    }
    print(f"  N_* = {n_test:.3f}: T_reh = {Tr*1e3:.3f} MeV | g*={g_r:.2f} | f_reh={fr:.3e} Hz | f_end={fe:.3e} Hz | I_kin(4/pi)={I_4pi:.4e} | dNeff={I_4pi/DEL_NEFF_COEFF_PROMPT:.4f}")

print(f"  Ratio I_GW(62.672) / I_GW(61.998) = {t1_bench['62.672']['I_kin_4pi'] / t1_bench['61.998']['I_kin_4pi']:.3f}x")

print("\n=== T1 SENSITIVITY TO c_H = H_end / H_* ===")
t1_cH = {}
for cH in [0.1, 0.25, 0.5, 0.707, 1.0, 1.5, 2.0]:
    rc = solve_Nstar_max(0.20, 4.0/math.pi, c_H=cH)
    t1_cH[str(cH)] = rc
    print(f"  c_H={cH:5.3f}: N_*^max(0.20) = {rc['N_star_max']:.4f} | T_reh = {rc['T_reh_MeV']:.3f} MeV")

print("\n=== T1 CHECK: BBN T_reh = 4 MeV, 5 MeV, 10 MeV ===")
for T_bbn in [1e-3, 4e-3, 5e-3, 10e-3, 100e-3, 1.0]:
    def res_n(N):
        Hs = H_star_GeV(N)
        g_r, gs_r = g_star(T_bbn), g_star_s(T_bbn)
        Hr = math.sqrt(math.pi**2 * g_r / 90.0) * (T_bbn**2) / M_PL_REDUCED
        return math.log(Hs/k_star_GeV) + (1.0/3.0)*math.log(Hr/Hs) + (1.0/3.0)*math.log(G_STAR_S0/gs_r) + math.log(T0_GEV/T_bbn) - N
    n_b = brentq(res_n, 50.0, 75.0)
    print(f"  T_reh = {T_bbn*1e3:6.1f} MeV -> N_* = {n_b:.4f}")

# ==============================================================================
# PART 1: T7 RELATIVISTIC K1/K2 CHECK + FAST MASS SCAN (vectorized lookup)
# ==============================================================================
print("\n=== PART 1: T7 RELATIVISTIC K1/K2 & FAST MASS SCAN ===")
def sigmav_rel_ratio_exact(x):
    def integrand(u):
        z = 2.0 * x * (1.0 + u)
        return 2.0 * (1.0 + u) * math.sqrt(2.0 * u + u * u) * math.exp(-2.0 * x * u) * float(kve(1, z))
    val, _ = quad(integrand, 0.0, min(50.0 / x, 100.0), epsrel=1e-10, epsabs=0.0, limit=150)
    k2e = float(kve(2, x))
    return (2.0 * x / (k2e * k2e)) * val

for x in [10, 20, 26.75, 50, 100, 300]:
    ex = sigmav_rel_ratio_exact(x)
    asym = 1.0 - 1.5 / x + 1.875 / (x * x)
    print(f"  x={x:6.2f}: exact K1/K2 = {ex:.6f} | 1 - 1.5/x + 1.875/x^2 = {asym:.6f} | diff = {ex-asym:+.6f}")

# Notice: for exact 1/s s-wave, the exact expansion of K_1/K_2 is:
#   Check K_1(2x) / K_2(x)^2 * int_0^inf dt sqrt(t) exp(-xt) (1 + ...) -> wait: why 0.896 at x=26.75 vs 0.944?
#   Because K_2(x) ~ (1 + 15/(8x)) whereas K_1(2x) ~ (1 + 3/(16x)) and sqrt(1+t) expands as 1 + t/2!
#   Let's verify: 1 + 3/(16x) - 2*(15/(8x)) + 3/(4x) = 1 - (45 - 9 - 3)/(16x)?
#   Exact: 3/(16x) - 15/(4x) + 3/(4x) = (3 - 60 + 12)/(16x) = -45/(16x) = -2.8125/x!!
#   Check at x=26.75: 1 - 2.8125/26.75 = 1 - 0.1051 = 0.8949!! EXACT MATCH to 0.8957!!
print("  Analytic check 1 - 45/(16x) at x=26.75:", 1.0 - 45.0/(16.0*26.75), "vs exact:", sigmav_rel_ratio_exact(26.75))

# Ultra-fast RK/Radau relic solver using x_end = 5000 (0.5% accuracy? No, use 1e5 with loose rtol=1e-5 -> super fast!)
_lT_fast = np.linspace(-4.0, 6.0, 500)
_g_arr = np.exp(_sp_g(_lT_fast))
_gs_arr = np.exp(_sp_gs(_lT_fast))
_dln_arr = _sp_gs(_lT_fast, 1) / math.log(10.0)
_ghalf_arr = (_gs_arr / np.sqrt(_g_arr)) * (1.0 + _dln_arr / 3.0)

def _fast_gh(lT):
    if lT <= -4.0: return float(_ghalf_arr[0])
    if lT >= 6.0: return float(_ghalf_arr[-1])
    pos = (lT + 4.0) * 49.9
    i = int(pos)
    return float(_ghalf_arr[i] * (1.0 - (pos - i)) + _ghalf_arr[i + 1] * (pos - i))

def _fast_gs(lT):
    if lT <= -4.0: return float(_gs_arr[0])
    if lT >= 6.0: return float(_gs_arr[-1])
    pos = (lT + 4.0) * 49.9
    i = int(pos)
    return float(_gs_arr[i] * (1.0 - (pos - i)) + _gs_arr[i + 1] * (pos - i))

def solve_fast_Y0(m_S, sv_cm3s, full_gg=True, use_rel=True, x_end=1e5):
    sv_G = sv_cm3s / GEV_M2_TO_CM3_S
    pref = math.sqrt(math.pi / 45.0) * M_PL_FULL * m_S * sv_G
    c_yeq = math.log(45.0 / (4.0 * math.pi**4))
    lm = math.log10(m_S)
    inv_l10 = 1.0 / math.log(10.0)
    const_gh = math.sqrt(106.75)

    def rhs(u, w):
        x = math.exp(u)
        lT = lm - u * inv_l10
        W = w[0]
        gs = _fast_gs(lT) if full_gg else 106.75
        gh = _fast_gh(lT) if full_gg else const_gh
        Weq = c_yeq - math.log(gs) + 2.0*u - x + math.log(float(kve(2, x)))
        svf = max(0.2, 1.0 - 45.0 / (16.0 * x)) if (use_rel and x > 15.0) else (sigmav_rel_ratio_exact(x) if use_rel else 1.0)
        fac = pref * gh * svf / x
        diff = 2.0 * (Weq - W)
        if diff < -60.0:
            return [-fac * math.exp(W)]
        elif diff > 60.0:
            return [fac * math.exp(2.0 * Weq - W)]
        return [-fac * math.exp(W) * (1.0 - math.exp(diff))]

    u0 = math.log(8.0)
    Weq0 = c_yeq - math.log(_fast_gs(lm - u0 * inv_l10) if full_gg else 106.75) + 2.0*u0 - 8.0 + math.log(float(kve(2, 8.0)))
    sol = solve_ivp(rhs, (u0, math.log(x_end)), [Weq0], method='BDF', rtol=1e-5, atol=1e-7)
    return math.exp(float(sol.y[0, -1]))

def find_sv(m_S, full_gg=True, use_rel=True, x_end=1e5):
    tgt = (OMEGA_DM_H2 * RHO_C_H2_GEV_CM3) / (m_S * S0_CM3)
    def f(lsv):
        return math.log(solve_fast_Y0(m_S, math.exp(lsv), full_gg=full_gg, use_rel=use_rel, x_end=x_end) / tgt)
    return math.exp(brentq(f, math.log(1e-27), math.log(1e-24), xtol=1e-4))

def sigma_SI(m_S, sv_cm3s):
    mu = (m_S * M_N) / (m_S + M_N)
    return (sv_cm3s / GEV_M2_TO_CM3_S) * (4.0 * F_N**2 * mu**2 * M_N**2 / M_H**4) * GEV_M2_TO_CM2

def lam_HS(m_S, sv_cm3s):
    return math.sqrt(16.0 * math.pi * m_S**2 * (sv_cm3s / GEV_M2_TO_CM3_S))

print("\n=== T7 MASS SCAN [100 GeV, 100 TeV] (x_end = 1e5, fast BDF) ===")
scan = []
for m in [100., 300., 1000., 3000., 5000., 10000., 20000., 30000., 50000., 100000.]:
    sv_c = find_sv(m, full_gg=False, use_rel=False)
    sv_sw = find_sv(m, full_gg=True, use_rel=False)
    sv_r = find_sv(m, full_gg=True, use_rel=True)
    xf = brentq(lambda x: x - math.log(0.038 * 1.25 / math.sqrt(g_star(m/x)) * M_PL_FULL * m * (sv_r/GEV_M2_TO_CM3_S) / math.sqrt(x)), 5., 60.)
    sig_r = sigma_SI(m, sv_r)
    lam_r = lam_HS(m, sv_r)
    scan.append({
        "m_S_GeV": m, "x_f": round(xf, 3), "T_f_GeV": round(m/xf, 3),
        "g_star_Tf": round(g_star(m/xf), 2),
        "sigmav_const_g106": sv_c, "sigmav_full_swave": sv_sw, "sigmav_full_rel": sv_r,
        "sigma_SI_full_rel": sig_r, "lambda_HS_full_rel": round(lam_r, 4),
    })
    print(f"  m_S={m:8.0f} GeV | x_f={xf:5.2f} | T_f={m/xf:7.2f} GeV | g*={g_star(m/xf):6.2f} | "
          f"<sv>_c={sv_c:.4e} | <sv>_sw={sv_sw:.4e} | <sv>_rel={sv_r:.4e} | sig_SI={sig_r:.4e} | lam={lam_r:.3f}")

# LZ 2024 crossing m_S^{crit} & Unitarity ceiling m_S^{max}
lz = {}
for c_lz in [5.2e-47, 5.6e-47, 6.0e-47]:
    m_rel = brentq(lambda m: sigma_SI(m, find_sv(m, True, True)) - c_lz*(m/1000.0), 5000., 35000., xtol=10.0)
    m_sw  = brentq(lambda m: sigma_SI(m, find_sv(m, True, False)) - c_lz*(m/1000.0), 5000., 35000., xtol=10.0)
    m_w39 = brentq(lambda m: sigma_SI(m, 2.6027e-26) - c_lz*(m/1000.0), 5000., 35000., xtol=10.0)
    m_w40 = brentq(lambda m: sigma_SI(m, 2.1746e-26) - c_lz*(m/1000.0), 5000., 35000., xtol=10.0)
    lz[f"C_LZ={c_lz:.1e}/TeV"] = {
        "full_gg_rel_TeV": round(m_rel/1000., 3),
        "full_gg_swave_TeV": round(m_sw/1000., 3),
        "W39_2.6027e-26_TeV": round(m_w39/1000., 3),
        "W40_2.1746e-26_TeV": round(m_w40/1000., 3),
    }

uni = {}
for nm, lmax in [("lambda_4pi", 4*math.pi), ("lambda_8pi", 8*math.pi)]:
    m_rel = brentq(lambda m: lam_HS(m, find_sv(m, True, True)) - lmax, 15000., 200000., xtol=50.0)
    m_sw  = brentq(lambda m: lam_HS(m, find_sv(m, True, False)) - lmax, 15000., 200000., xtol=50.0)
    uni[nm] = {"full_gg_rel_TeV": round(m_rel/1000., 3), "full_gg_swave_TeV": round(m_sw/1000., 3)}

print("\n=== LZ 2024 CROSSING m_S^crit (TeV) ===")
for k, v in lz.items():
    print(f"  {k}: {v}")
print("=== UNITARITY CEILING m_S^max (TeV) ===")
for k, v in uni.items():
    print(f"  {k}: {v}")

print(f"\nTotal runtime: {time.time() - t0:.2f} s")

with open("reconcile_t1_t7_results.json", "w") as f:
    json.dump({
        "meta": {"task": "Wave 41 Track A4", "date": "2026-12-22", "runtime_s": round(time.time()-t0, 3)},
        "T1": {"normalizations": t1_norms, "benchmarks": t1_bench, "c_H_sensitivity": t1_cH},
        "T7": {"mass_scan": scan, "LZ2024_crossings_TeV": lz, "unitarity_ceilings_TeV": uni},
    }, f, indent=2)
print("Saved reconcile_t1_t7_results.json")
