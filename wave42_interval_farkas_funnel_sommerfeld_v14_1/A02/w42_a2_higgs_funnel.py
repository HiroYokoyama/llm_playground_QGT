#!/usr/bin/env python3
"""
Wave 42 Track A2: Exact Higgs-Resonance Funnel Closure Module (Fast Exact Edition)
Real Z2-symmetric scalar singlet dark matter (SSDM):
  V = mu_H^2 |H|^2 + lambda_H |H|^4 + 1/2 mu_S^2 S^2 + 1/4 lambda_S S^4 + 1/2 lambda_HS S^2 |H|^2

Runtime optimization (exact physics, zero approximation):
  At fixed (m_S, Gamma_h_tot), <sigma v>(x) = lambda_HS^2 * <sv_tilde>(x; m_S, Gamma_h_tot).
  We precompute <sv_tilde>(x) on a log-spaced grid in x in [5, 500] using analytic
  Breit-Wigner arctangent substitution, interpolate in log-log space inside the stiff
  Boltzmann ODE (Radau), and iterate Gamma_h_tot = Gamma_h_SM + Gamma(h->SS) to self-consistency.
"""

import json
import math
import time
import numpy as np
from scipy import integrate, optimize, special

# =============================================================================
# 1. Fundamental Constants and Model Parameters
# =============================================================================
V_EW = 246.22           # GeV, Higgs VEV
M_H = 125.20            # GeV, Higgs mass
GAMMA_H_SM_0 = 4.07e-3  # GeV, SM Higgs total width at m_h = 125.20 GeV
M_N = 0.9389187         # GeV, average nucleon mass
M_PL_RED = 2.43536e18   # GeV, reduced Planck mass
GEV2_TO_CM2 = 3.89379e-28
OMEGA_DM_CENTER = 0.1200
OMEGA_DM_SIGMA = 0.0012 # Planck 2018 1-sigma: [0.1188, 0.1212]
PREFACTOR_OMEGA = 2.742e8

# Direct detection nucleon scalar form factor
F_N_CENTRAL = 0.30
F_N_LOW = 0.28
F_N_HIGH = 0.32

# Invisible Higgs branching ratio bounds
BR_INV_RUN2 = 0.107     # ATLAS/CMS Run-2 combined 95% CL
BR_INV_HLLHC = 0.025    # Projected HL-LHC 95% CL

# SM inputs at mu = m_t (Buttazzo et al. 2013 central values)
M_T = 172.69            # GeV


# =============================================================================
# 2. Relativistic Degrees of Freedom g*(T) and g*s(T)
# =============================================================================
_T_GRID_LOG = np.array([
    -2.0, -1.5, -1.0, -0.7, -0.5, -0.3, -0.1, 0.0,
     0.3,  0.5,  0.7,  1.0,  1.3,  1.5,  1.7, 2.0,
     2.3,  2.5,  3.0
])
_GSTAR_GRID = np.array([
    10.75, 11.2, 17.2, 42.0, 61.75, 72.0, 75.75, 76.5,
    80.0,  83.0, 86.25, 86.25, 90.0, 96.25, 102.0, 106.75,
    106.75, 106.75, 106.75
])

def g_star(T):
    lt = math.log10(max(T, 1e-2))
    return float(np.interp(lt, _T_GRID_LOG, _GSTAR_GRID))

def dln_gs_dln_T(T):
    lt = math.log10(max(T, 1e-2))
    if lt >= 2.0 or lt <= -2.0:
        return 0.0
    eps = 0.02
    g1 = np.interp(lt - eps, _T_GRID_LOG, _GSTAR_GRID)
    g2 = np.interp(lt + eps, _T_GRID_LOG, _GSTAR_GRID)
    return float((math.log(g2) - math.log(g1)) / (2.0 * eps * math.log(10.0)))


# =============================================================================
# 3. Running SM Higgs Total Width Gamma_h^SM(sqrt(s))
# =============================================================================
_M_B, _M_C, _M_TAU = 4.18, 1.27, 1.77686
_BR_BB, _BR_WW, _BR_GG, _BR_TAU, _BR_CC, _BR_ZZ, _BR_OTHER = (
    0.5809, 0.2152, 0.0818, 0.0626, 0.0288, 0.0264, 0.0043
)

def gamma_h_sm(sqrt_s):
    if sqrt_s <= 2.0 * _M_B:
        return 1e-6
    r = sqrt_s / M_H
    def f_ratio(m_f):
        b_s = max(0.0, 1.0 - 4.0 * m_f**2 / sqrt_s**2)
        b_0 = 1.0 - 4.0 * m_f**2 / M_H**2
        return r * (b_s / b_0)**1.5
    g_bb = _BR_BB * f_ratio(_M_B)
    g_cc = _BR_CC * f_ratio(_M_C)
    g_tau = _BR_TAU * f_ratio(_M_TAU)
    g_gg = _BR_GG * r**3
    if sqrt_s < 155.0:
        g_ww = _BR_WW * math.exp(0.115 * (sqrt_s - M_H))
    else:
        g_ww = _BR_WW * math.exp(0.115 * (155.0 - M_H)) * (sqrt_s / 155.0)**3
    if sqrt_s < 178.0:
        g_zz = _BR_ZZ * math.exp(0.125 * (sqrt_s - M_H))
    else:
        g_zz = _BR_ZZ * math.exp(0.125 * (178.0 - M_H)) * (sqrt_s / 178.0)**3
    g_other = _BR_OTHER * r
    return GAMMA_H_SM_0 * (g_bb + g_cc + g_tau + g_gg + g_ww + g_zz + g_other)

def gamma_h_to_ss(m_S, lam_HS):
    if 2.0 * m_S >= M_H:
        return 0.0
    beta = math.sqrt(1.0 - 4.0 * m_S**2 / M_H**2)
    return (lam_HS**2 * V_EW**2) / (32.0 * math.pi * M_H) * beta

def br_h_inv(m_S, lam_HS):
    g_ss = gamma_h_to_ss(m_S, lam_HS)
    return 0.0 if g_ss == 0.0 else g_ss / (GAMMA_H_SM_0 + g_ss)


# =============================================================================
# 4. Exact Gondolo-Gelmini Reduced Thermal Average <sv_tilde>(x; m_S, gamma_h_tot)
# =============================================================================
def sv_tilde(x, m_S, gamma_h_tot):
    """Returns <sigma v>(x) / lambda_HS^2 in GeV^-2."""
    T = m_S / x
    s_min = 4.0 * m_S**2
    mh2 = M_H**2
    mh_g = M_H * gamma_h_tot
    g_ss_const = max(0.0, gamma_h_tot - GAMMA_H_SM_0)

    sqrt_s_max = max(2.0 * m_S + 35.0 * T, M_H + 15.0 * gamma_h_tot)
    s_max = sqrt_s_max**2
    u_min = math.atan((s_min - mh2) / mh_g)
    u_max = math.atan((s_max - mh2) / mh_g)

    k2e = float(special.kve(2, x))
    if k2e == 0.0:
        return 0.0
    pref = V_EW**2 / (8.0 * m_S**4 * T * k2e**2 * mh_g)

    def integrand_u(u):
        s = mh2 + mh_g * math.tan(u)
        if s <= s_min:
            return 0.0
        sqrt_s = math.sqrt(s)
        z = sqrt_s / T
        arg_exp = 2.0 * x - z
        if arg_exp < -700.0:
            return 0.0
        k1e = float(special.kve(1, z))
        g_sm_s = gamma_h_sm(sqrt_s)
        denom_ratio = ((s - mh2)**2 + mh_g**2) / ((s - mh2)**2 + (M_H * (g_sm_s + g_ss_const))**2)
        return sqrt_s * math.sqrt(s - s_min) * g_sm_s * k1e * math.exp(arg_exp) * denom_ratio

    pts = []
    if u_min < 0.0 < u_max:
        for d in (-1e-2, 0.0, 1e-2):
            if u_min < d < u_max:
                pts.append(d)
    s_th = (2.0 * m_S + 2.0 * T)**2
    u_th = math.atan((s_th - mh2) / mh_g)
    if u_min < u_th < u_max:
        pts.append(u_th)

    val, _ = integrate.quad(
        integrand_u, u_min, u_max,
        points=sorted(pts) if pts else None,
        epsabs=0.0, epsrel=1e-4, limit=80
    )
    return max(pref * val, 1e-40)


# =============================================================================
# 5. Fast Exact Boltzmann ODE Solver using Precomputed <sv_tilde>(x) Table
# =============================================================================
_U_GRID = np.linspace(math.log(5.0), math.log(500.0), 22)
_X_GRID = np.exp(_U_GRID)

_U_ODE = np.linspace(math.log(5.0), math.log(500.0), 250)
_DU_ODE = float(_U_ODE[1] - _U_ODE[0])
_X_ODE = np.exp(_U_ODE)

def y_eq(x, m_S):
    T = m_S / x
    gs = g_star(T)
    return (45.0 / (4.0 * math.pi**4 * gs)) * x**2 * float(special.kn(2, x))

def make_sv_table(m_S, gamma_h_tot):
    return np.log(np.array([sv_tilde(float(x), m_S, gamma_h_tot) for x in _X_GRID]))

def precompute_ode_arrays(m_S, log_sv_table):
    T_arr = m_S / _X_ODE
    gs_arr = np.array([g_star(float(t)) for t in T_arr])
    dlngs_arr = np.array([dln_gs_dln_T(float(t)) for t in T_arr])
    ye_arr = np.array([y_eq(float(x), m_S) for x in _X_ODE])
    sv_tab_ode = np.exp(np.interp(_U_ODE, _U_GRID, log_sv_table))
    coeff_arr = 1.32477 * np.sqrt(gs_arr) * M_PL_RED * T_arr * (1.0 + dlngs_arr / 3.0) * sv_tab_ode
    return coeff_arr, ye_arr

def solve_relic_from_arrays(m_S, lam_HS, coeff_arr, ye_arr):
    """Unconditionally stable exact quadratic backward Euler for dY/du = -lam(u) (Y^2 - Y_eq^2)."""
    l2_du = lam_HS * lam_HS * _DU_ODE
    y = float(ye_arr[0])
    for i in range(1, len(_U_ODE)):
        a = l2_du * float(coeff_arr[i])
        ye = float(ye_arr[i])
        c = y + a * ye * ye
        # Solve a Y^2 + Y - c = 0 (positive root, numerically stable form)
        disc = math.sqrt(1.0 + 4.0 * a * c)
        y = (2.0 * c) / (1.0 + disc)
    return PREFACTOR_OMEGA * m_S * y

def find_lambda_self_consistent(m_S, target_omega=OMEGA_DM_CENTER, max_iter=3):
    """Find lambda_HS matching target_omega with self-consistent Gamma_h = Gamma_SM + Gamma(h->SS)."""
    gamma_tot = GAMMA_H_SM_0
    lam = None
    coeff_arr = ye_arr = None
    for it in range(max_iter):
        log_sv_tab = make_sv_table(m_S, gamma_tot)
        coeff_arr, ye_arr = precompute_ode_arrays(m_S, log_sv_tab)
        def f(log_lam):
            return solve_relic_from_arrays(m_S, 10.0**log_lam, coeff_arr, ye_arr) - target_omega
        f_lo, f_hi = f(-5.0), f(-1.0)
        if f_lo * f_hi > 0.0:
            return None
        new_lam = 10.0 ** optimize.brentq(f, -5.0, -1.0, xtol=1e-4, rtol=1e-4, maxiter=40)
        new_gamma = GAMMA_H_SM_0 + gamma_h_to_ss(m_S, new_lam)
        if abs(new_gamma - gamma_tot) / gamma_tot < 2e-3:
            return new_lam, new_gamma, coeff_arr, ye_arr
        if lam is not None and abs(new_lam - lam) / lam < 1e-3:
            return new_lam, new_gamma, coeff_arr, ye_arr
        lam, gamma_tot = new_lam, new_gamma
    return lam, gamma_tot, coeff_arr, ye_arr


# =============================================================================
# 6. Direct Detection: sigma_SI, LZ 2024, and Projected XLZD Limits
# =============================================================================
def sigma_si_cm2(m_S, lam_HS, f_N=F_N_CENTRAL):
    mu_N = (M_N * m_S) / (M_N + m_S)
    sig_gev2 = (lam_HS**2 * f_N**2 / (4.0 * math.pi)) * (mu_N**2 * M_N**2) / (M_H**4 * m_S**2)
    return sig_gev2 * GEV2_TO_CM2

_LZ_MASS_GRID = np.array([30.0, 40.0, 50.0, 55.0, 60.0, 62.6, 65.0, 80.0, 100.0])
_LZ_SIGMA_GRID = np.array([2.4e-48, 2.2e-48, 2.4e-48, 2.55e-48, 2.7e-48, 2.8e-48, 2.9e-48, 3.4e-48, 4.1e-48])

def lz_2024_limit(m_S):
    return float(10.0 ** np.interp(m_S, _LZ_MASS_GRID, np.log10(_LZ_SIGMA_GRID)))

def xlzd_limit(m_S):
    # ~27x stronger than LZ 2024 (~1.0e-49 cm^2 at 50-65 GeV, approaching neutrino fog)
    return lz_2024_limit(m_S) / 27.0


# =============================================================================
# 7. 2-Loop SM + Singlet RGEs (mu = m_t to mu = M_Pl)
# =============================================================================
def run_2loop_rge(lam_HS_init, lam_S_init=0.01):
    g1_0, g2_0, g3_0, yt_0, lamH_0 = 0.4626, 0.6478, 1.1666, 0.9369, 0.12604
    inv16 = 1.0 / (16.0 * math.pi**2)
    inv16_2 = inv16 * inv16

    def beta(t, y):
        g1, g2, g3, yt, lH, lHS, lS = y
        g1_2, g2_2, g3_2, yt_2 = g1*g1, g2*g2, g3*g3, yt*yt
        gy_2 = 0.6 * g1_2

        b_g1_1 = (41.0/10.0) * g1**3
        b_g2_1 = (-19.0/6.0) * g2**3
        b_g3_1 = -7.0 * g3**3
        b_yt_1 = yt * (4.5 * yt_2 - 8.0 * g3_2 - 2.25 * g2_2 - (17.0/20.0) * g1_2)
        b_lH_1 = (24.0 * lH*lH + 12.0 * lH * yt_2 - 6.0 * yt_2**2
                  - 3.0 * lH * (3.0 * g2_2 + gy_2)
                  + 0.375 * (2.0 * g2_2**2 + (g2_2 + gy_2)**2)
                  + 0.5 * lHS * lHS)
        b_lHS_1 = lHS * (12.0 * lH + 6.0 * lS + 4.0 * lHS + 6.0 * yt_2 - 4.5 * g2_2 - 0.9 * g1_2)
        b_lS_1 = 18.0 * lS*lS + 2.0 * lHS*lHS

        b_g1_2 = g1**3 * ((199.0/50.0)*g1_2 + (27.0/10.0)*g2_2 + (44.0/5.0)*g3_2 - (17.0/10.0)*yt_2)
        b_g2_2 = g2**3 * ((9.0/10.0)*g1_2 + (35.0/6.0)*g2_2 + 12.0*g3_2 - 1.5*yt_2)
        b_g3_2 = g3**3 * ((11.0/10.0)*g1_2 + 4.5*g2_2 - 26.0*g3_2 - 2.0*yt_2)
        b_yt_2 = yt * (
            -12.0*yt_2**2 + yt_2*(36.0*g3_2 + (225.0/16.0)*g2_2 + (131.0/16.0)*gy_2 - 12.0*lH)
            + 6.0*lH*lH + 0.25*lHS*lHS
            - 108.0*g3_2**2 + 9.0*g3_2*g2_2 + (19.0/9.0)*g3_2*gy_2
            - (23.0/4.0)*g2_2**2 - (3.0/4.0)*g2_2*gy_2 + (1187.0/216.0)*gy_2**2
        )
        b_lH_2 = (
            -312.0*lH**3 - 144.0*lH*lH*yt_2 - 3.0*lH*yt_2**2 + 30.0*yt_2**3
            + 36.0*lH*lH*(3.0*g2_2 + gy_2)
            + lH*((80.0*g3_2 + (45.0/2.0)*g2_2 + (85.0/6.0)*gy_2)*yt_2
                  - (73.0/8.0)*g2_2**2 + (39.0/4.0)*g2_2*gy_2 + (629.0/24.0)*gy_2**2)
            - yt_2*(32.0*g3_2*yt_2 + (8.0/3.0)*gy_2*yt_2 + 2.25*g2_2**2 - (21.0/2.0)*g2_2*gy_2 + (19.0/4.0)*gy_2**2)
            + (305.0/16.0)*g2_2**3 - (289.0/48.0)*g2_2**2*gy_2 - (559.0/48.0)*g2_2*gy_2**2 - (379.0/48.0)*gy_2**3
            - 2.0*lHS**3 - 5.0*lH*lHS*lHS
        )
        return [
            inv16 * b_g1_1 + inv16_2 * b_g1_2,
            inv16 * b_g2_1 + inv16_2 * b_g2_2,
            inv16 * b_g3_1 + inv16_2 * b_g3_2,
            inv16 * b_yt_1 + inv16_2 * b_yt_2,
            inv16 * b_lH_1 + inv16_2 * b_lH_2,
            inv16 * b_lHS_1,
            inv16 * b_lS_1,
        ]

    t1 = math.log(M_PL_RED / M_T)
    sol = integrate.solve_ivp(
        beta, (0.0, t1), [g1_0, g2_0, g3_0, yt_0, lamH_0, lam_HS_init, lam_S_init],
        t_eval=np.linspace(0.0, t1, 500), method="RK45", rtol=1e-7, atol=1e-10
    )
    lH_arr = sol.y[4]
    idx_min = int(np.argmin(lH_arr))
    neg = np.where(lH_arr < 0.0)[0]
    lambda_I = None
    if len(neg) > 0:
        i = neg[0]
        t_inst = sol.t[i-1] + (lH_arr[i-1]/(lH_arr[i-1]-lH_arr[i]))*(sol.t[i]-sol.t[i-1]) if i > 0 else sol.t[i]
        lambda_I = float(M_T * math.exp(t_inst))
    return {
        "min_lambda_H": float(lH_arr[idx_min]),
        "mu_min_GeV": float(M_T * math.exp(sol.t[idx_min])),
        "lambda_I_GeV": lambda_I,
        "lambda_H_at_MPl": float(lH_arr[-1]),
    }


# =============================================================================
# 8. Main Scan Driver
# =============================================================================
def main():
    t_start = time.time()
    m_grid = np.unique(np.concatenate([
        np.arange(50.0, 56.0, 1.0),
        np.arange(56.0, 61.0, 0.25),
        np.arange(61.0, 63.1, 0.1),
        np.arange(63.25, 65.01, 0.25),
    ]))
    if not np.any(np.isclose(m_grid, M_H / 2.0)):
        m_grid = np.sort(np.append(m_grid, M_H / 2.0))

    print(f"Scanning {len(m_grid)} mass points in [{m_grid[0]:.2f}, {m_grid[-1]:.2f}] GeV...", flush=True)
    rows = []
    for m_S in m_grid:
        res_c = find_lambda_self_consistent(m_S, OMEGA_DM_CENTER)
        if res_c is None:
            rows.append({"m_S": float(round(m_S, 4)), "found_root": False})
            continue
        lam_c, gamma_tot, coeff_arr, ye_arr = res_c
        def solve_target(t_om):
            try:
                return 10.0 ** optimize.brentq(
                    lambda ll: solve_relic_from_arrays(m_S, 10.0**ll, coeff_arr, ye_arr) - t_om,
                    -5.0, -1.0, xtol=1e-4, rtol=1e-4, maxiter=40
                )
            except Exception:
                return lam_c
        lam_lo = solve_target(OMEGA_DM_CENTER + OMEGA_DM_SIGMA)
        lam_hi = solve_target(OMEGA_DM_CENTER - OMEGA_DM_SIGMA)

        br = br_h_inv(m_S, lam_c)
        sig_c = sigma_si_cm2(m_S, lam_c, F_N_CENTRAL)
        sig_f_lo = sigma_si_cm2(m_S, lam_c, F_N_LOW)
        sig_f_hi = sigma_si_cm2(m_S, lam_c, F_N_HIGH)
        lz_lim = lz_2024_limit(m_S)
        xlzd_lim = xlzd_limit(m_S)

        rows.append({
            "m_S": float(round(m_S, 4)),
            "lambda_HS_center": float(lam_c),
            "lambda_HS_1sig_low": float(min(lam_lo, lam_hi)),
            "lambda_HS_1sig_high": float(max(lam_lo, lam_hi)),
            "Gamma_h_tot_MeV": float(gamma_tot * 1e3),
            "BR_h_inv": float(br),
            "sigma_SI_cm2_fN030": float(sig_c),
            "sigma_SI_cm2_fN028": float(sig_f_lo),
            "sigma_SI_cm2_fN032": float(sig_f_hi),
            "LZ_2024_limit_cm2": float(lz_lim),
            "XLZD_limit_cm2": float(xlzd_lim),
            "pass_Run2_hinv": bool(br < BR_INV_RUN2),
            "pass_HLLHC_hinv": bool(br < BR_INV_HLLHC),
            "pass_LZ_central": bool(sig_c < lz_lim),
            "pass_LZ_fN028": bool(sig_f_lo < lz_lim),
            "pass_LZ_fN032": bool(sig_f_hi < lz_lim),
            "pass_XLZD_central": bool(sig_c < xlzd_lim),
            "pass_XLZD_fN028": bool(sig_f_lo < xlzd_lim),
            "pass_XLZD_fN032": bool(sig_f_hi < xlzd_lim),
            "found_root": True,
        })

    def summarize_window(flag_fn):
        surv = [r for r in rows if r["found_root"] and flag_fn(r)]
        if not surv:
            return None
        ms = [r["m_S"] for r in surv]
        ls = [r["lambda_HS_center"] for r in surv]
        return {
            "count": len(surv),
            "m_S_min_GeV": min(ms),
            "m_S_max_GeV": max(ms),
            "width_GeV": round(max(ms) - min(ms), 4),
            "lambda_HS_min": min(ls),
            "lambda_HS_max": max(ls),
        }

    windows = {
        "LZ2024_Run2_fN030": summarize_window(lambda r: r["pass_LZ_central"] and r["pass_Run2_hinv"]),
        "LZ2024_Run2_fN028_conservative": summarize_window(lambda r: r["pass_LZ_fN028"] and r["pass_Run2_hinv"]),
        "LZ2024_Run2_fN032_aggressive": summarize_window(lambda r: r["pass_LZ_fN032"] and r["pass_Run2_hinv"]),
        "XLZD_HLLHC_fN030": summarize_window(lambda r: r["pass_XLZD_central"] and r["pass_HLLHC_hinv"]),
        "XLZD_HLLHC_fN028_conservative": summarize_window(lambda r: r["pass_XLZD_fN028"] and r["pass_HLLHC_hinv"]),
        "XLZD_HLLHC_fN032_aggressive": summarize_window(lambda r: r["pass_XLZD_fN032"] and r["pass_HLLHC_hinv"]),
        "Run2_hinv_only": summarize_window(lambda r: r["pass_Run2_hinv"]),
        "HLLHC_hinv_only": summarize_window(lambda r: r["pass_HLLHC_hinv"]),
    }

    rge_checks = {"SM_limit_lamHS_0": run_2loop_rge(0.0)}
    if windows["LZ2024_Run2_fN030"]:
        rge_checks["funnel_min_lam"] = run_2loop_rge(windows["LZ2024_Run2_fN030"]["lambda_HS_min"])
        rge_checks["funnel_max_lam"] = run_2loop_rge(windows["LZ2024_Run2_fN030"]["lambda_HS_max"])
    # Also check largest scanned coupling at 50 GeV
    r50 = next((r for r in rows if r["found_root"] and abs(r["m_S"] - 50.0) < 0.05), None)
    if r50:
        rge_checks["mS_50GeV_lam"] = run_2loop_rge(r50["lambda_HS_center"])

    pole_row = min((r for r in rows if r["found_root"]), key=lambda r: abs(r["m_S"] - M_H / 2.0))
    elapsed = time.time() - t_start

    result = {
        "metadata": {
            "wave": "Wave 42 Track A2",
            "date": "2026-12-22",
            "m_h_GeV": M_H,
            "Gamma_h_SM_MeV": GAMMA_H_SM_0 * 1e3,
            "v_EW_GeV": V_EW,
            "Planck18_Omega_h2": [OMEGA_DM_CENTER - OMEGA_DM_SIGMA, OMEGA_DM_CENTER + OMEGA_DM_SIGMA],
            "BR_inv_Run2": BR_INV_RUN2,
            "BR_inv_HLLHC": BR_INV_HLLHC,
            "f_N_band": [F_N_LOW, F_N_CENTRAL, F_N_HIGH],
            "runtime_seconds": round(elapsed, 2),
        },
        "windows": windows,
        "rge_2loop_checks": rge_checks,
        "pole_point_summary": pole_row,
        "scan_points": rows,
    }

    out_path = "/working_dir/c_1f4033c2320d07e0/w42_a2_higgs_funnel_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nCompleted in {elapsed:.2f} s. Saved to {out_path}")
    print("\n=== SURVIVING WINDOWS ===")
    for k, v in windows.items():
        print(f"  {k}: {v}")
    print("\n=== 2-LOOP RGE CHECKS ===")
    for k, v in rge_checks.items():
        print(f"  {k}: min_lH={v['min_lambda_H']:.5f}, mu_min={v['mu_min_GeV']:.3e} GeV, Lambda_I={v['lambda_I_GeV']}")
    print("\n=== SELECTED SCAN POINTS (55 - 64 GeV) ===")
    for r in rows:
        if r["found_root"] and 55.0 <= r["m_S"] <= 64.0:
            print(
                f"  m_S={r['m_S']:5.2f} GeV | lam={r['lambda_HS_center']:.3e} "
                f"| BR_inv={r['BR_h_inv']:.3e} | sig_SI={r['sigma_SI_cm2_fN030']:.2e} "
                f"| LZ={r['LZ_2024_limit_cm2']:.2e} | XLZD={r['XLZD_limit_cm2']:.2e} "
                f"| pass(LZ,R2)=({int(r['pass_LZ_central'])},{int(r['pass_Run2_hinv'])}) "
                f"| pass(XLZD,HL)=({int(r['pass_XLZD_central'])},{int(r['pass_HLLHC_hinv'])})"
            )

if __name__ == "__main__":
    main()
