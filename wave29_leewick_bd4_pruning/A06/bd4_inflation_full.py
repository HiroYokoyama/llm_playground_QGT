import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
import mpmath as mp
import json
import csv

# ==============================================================================
# 1. EXACT 4D BENINCASA-DOWKER (BD4) SYMBOL F_4(z)
# ==============================================================================
mp.mp.dps = 40
C_BD4 = [1, -9, 16, -8]

def g_mellin(s):
    return sum(C_BD4[n] * mp.gamma(n + 1 + s) / mp.factorial(n) for n in range(4))

def gp_mellin(s):
    return sum(C_BD4[n] * mp.gamma(n + 1 + s) * mp.digamma(n + 1 + s) / mp.factorial(n) for n in range(4))

def build_F4():
    pref = (4 / mp.sqrt(6)) * 12
    coeffs = []
    for m in range(65):
        fac = (24 / mp.pi)**(mp.mpf(m)/2) / (mp.mpf(4)**m * mp.factorial(m) * mp.factorial(m+1))
        gm = g_mellin(mp.mpf(m)/2)
        gpm = gp_mellin(mp.mpf(m)/2)
        psi_avg = (mp.digamma(m+1) + mp.digamma(m+2)) / 2
        const_in_bracket = mp.mpf(1)/4 * mp.log(24 / mp.pi) - mp.log(2) - psi_avg
        c_log = pref * fac * gm * mp.mpf(1)/2
        c_val = pref * fac * (gm * const_in_bracket + mp.mpf(1)/4 * gpm)
        if m == 0:
            c_val -= 4 / mp.sqrt(6)
        coeffs.append((c_val, c_log))

    c2 = float(mp.re(coeffs[2][0]))
    c2_log = float(mp.re(coeffs[2][1]))
    c3 = float(mp.re(coeffs[3][0]))
    c3_log = float(mp.re(coeffs[3][1]))
    uv_limit = float(4 / np.sqrt(6))

    def F4_mp(z):
        z = mp.mpc(z)
        if z == 0:
            return mp.mpc(0)
        lz = mp.log(z)
        return sum((z**m) * (cv + cl * lz) for m, (cv, cl) in enumerate(coeffs))

    logz_grid = np.linspace(-12.0, 2.0, 420)
    R_vals = np.array([float(mp.re(-F4_mp(mp.mpf(10)**lz) / (mp.mpf(10)**lz))) for lz in logz_grid])
    R_spline = CubicSpline(logz_grid, R_vals)

    def omega_ratio_sq(z):
        if z <= 0.0:
            return 1.0
        if z < 1e-12:
            return 1.0 - c2*z - c2_log*z*np.log(z) - c3*z*z - c3_log*z*z*np.log(z)
        if z > 100.0:
            return uv_limit / z
        return float(R_spline(np.log10(z)))

    return c2, c2_log, c3, c3_log, uv_limit, omega_ratio_sq

c2, c2_log, c3, c3_log, uv_limit, omega_ratio_sq = build_F4()

# ==============================================================================
# 2. STAROBINSKY & BD4 PARAMETERS
# ==============================================================================
H_INF_GEV = 1.3e13
M_PL_UNRED = 1.22091e19
M_LW_RE = 5.05223865397     # Re(M_LW * ell_s)
M_LW_IM = 0.375598331441    # |Im(M_LW * ell_s)|
M_LW_ABS = np.hypot(M_LW_RE, M_LW_IM)

EPS1 = 0.0002
N_STAR = np.sqrt(3.0 / (4.0 * EPS1))
EPS2 = 2.0 / N_STAR
NU_S = 1.5 + EPS1 + 0.5 * EPS2
NU_T = 1.5 + EPS1
R_0 = 16.0 * EPS1
SIGMA_CRIT = np.sqrt(2.0 / np.sqrt(6.0))        # 0.90360
H_OVER_MLW_CRIT = SIGMA_CRIT / M_LW_RE          # 0.17885

# Experimental sensitivities (1-sigma unless noted)
EXPERIMENTS = {
    "Planck_2018": {"sigma_ns": 0.0042, "sigma_alphas": 0.0067, "r_95": 0.056, "sigma_fNL_eq": 47.0, "sigma_fNL_or": 24.0},
    "ACT_DR6":     {"sigma_ns": 0.0030, "sigma_alphas": 0.0050},
    "LiteBIRD":    {"sigma_r": 0.0010,  "delta_r_over_r_1sig": 0.0010 / R_0},
    "CMB_S4":      {"sigma_alphas": 0.0020, "sigma_fNL_eq": 20.0, "sigma_r": 0.0005},
    "SPHEREx_Euclid": {"sigma_fNL_eq": 12.0, "sigma_fNL_or": 12.0, "sigma_fNL_loc": 0.8},
}

# ==============================================================================
# 3. EXACT MUKHANOV-SASAKI SOLVER (WITH ANALYTIC SMALL-sigma PRECISION)
# ==============================================================================
def solve_ms_power_ratio(sigma, nu=1.5, vacuum="local_bd", x_end=0.005):
    nu_term = nu * nu - 0.25
    def W2(x):
        if sigma == 0.0:
            return 1.0 - nu_term / (x * x)
        return omega_ratio_sq((sigma * x)**2) - nu_term / (x * x)

    if sigma == 0.0:
        x_init = 60.0
    elif vacuum == "local_bd":
        x_init = min(60.0, max(12.0, 0.25 / sigma))
    else:
        x_init = max(60.0, 8.0 / sigma)

    w2_i = W2(x_init)
    if w2_i <= 0.0:
        return None
    w_i = np.sqrt(w2_i)
    dx = x_init * 1e-4
    wp_over_w = (W2(x_init + dx) - W2(x_init - dx)) / (4.0 * dx * w2_i)
    v0 = 1.0 / np.sqrt(2.0 * w_i)
    vp0 = (1j * w_i - 0.5 * wp_over_w) * v0

    state0 = np.array([v0.real, v0.imag, (x_init * vp0).real, (x_init * vp0).imag])
    def rhs(y, state):
        x = np.exp(y)
        vr, vi, pr, pi = state
        xw2 = x * x * W2(x)
        return [pr, pi, pr - xw2 * vr, pi - xw2 * vi]

    sol = solve_ivp(rhs, (np.log(x_init), np.log(x_end)), state0, method="DOP853", rtol=1e-11, atol=1e-13)
    vr, vi = sol.y[0, -1], sol.y[1, -1]
    return vr * vr + vi * vi

ref_S = solve_ms_power_ratio(0.0, nu=NU_S)
ref_T = solve_ms_power_ratio(0.0, nu=NU_T)

def compute_point(h_over_mlw, label=""):
    sigma = M_LW_RE * h_over_mlw
    ells_over_ellp = sigma * (M_PL_UNRED / H_INF_GEV)
    m_lw_gev = H_INF_GEV / h_over_mlw

    # Power spectrum shifts via exact ODE (local_bd & uv_wkb)
    pS_loc = solve_ms_power_ratio(sigma, nu=NU_S, vacuum="local_bd")
    pT_loc = solve_ms_power_ratio(sigma, nu=NU_T, vacuum="local_bd")
    pS_uv  = solve_ms_power_ratio(sigma, nu=NU_S, vacuum="uv_wkb")

    dP_S = (pS_loc / ref_S - 1.0) if pS_loc is not None else None
    dP_T = (pT_loc / ref_T - 1.0) if pT_loc is not None else None
    dP_S_uv = (pS_uv / ref_S - 1.0) if pS_uv is not None else None

    # Exact logarithmic derivatives with respect to ln(sigma) via 5-point central difference
    # Note: d/d(ln k) = -eps1 * d/d(ln sigma) since H(k) ~ k^{-eps1}
    dls = 0.015
    if dP_S is not None and sigma < 0.85:
        def lP_S(ls):
            val = solve_ms_power_ratio(np.exp(ls), nu=NU_S, vacuum="local_bd")
            return np.log(val / ref_S)
        def lP_T(ls):
            val = solve_ms_power_ratio(np.exp(ls), nu=NU_T, vacuum="local_bd")
            return np.log(val / ref_T)
        ls0 = np.log(sigma)
        f_p = lP_S(ls0 + dls)
        f_0 = lP_S(ls0)
        f_m = lP_S(ls0 - dls)
        d_dls = (f_p - f_m) / (2.0 * dls)
        d2_dls2 = (f_p - 2.0 * f_0 + f_m) / (dls * dls)

        delta_ns = -EPS1 * d_dls
        delta_alphas = (EPS1**2) * d2_dls2 - (EPS1 * EPS2) * d_dls

        g_p = lP_T(ls0 + dls)
        g_m = lP_T(ls0 - dls)
        delta_nT = -EPS1 * (g_p - g_m) / (2.0 * dls)
        delta_r_over_r_univ = (pT_loc / ref_T) / (pS_loc / ref_S) - 1.0
    else:
        delta_ns = delta_alphas = delta_nT = delta_r_over_r_univ = None

    # Effective sound speed at horizon crossing z_* = sigma^2
    cs2_eff = omega_ratio_sq(sigma * sigma)
    inv_cs2_m1 = (1.0 / cs2_eff) - 1.0

    # EFT of Inflation non-Gaussianities (Senatore-Smith-Zaldarriaga 2010, pure c_s shift)
    fNL_equil_cs = -(85.0 / 324.0) * inv_cs2_m1
    fNL_ortho_cs = -(10.0 / 243.0) * inv_cs2_m1

    # Higher-derivative c_3 = O(1) contribution from non-local BD4 kinetic operator
    fNL_equil_total_est = fNL_equil_cs - (35.0 / 108.0) * inv_cs2_m1

    # Lee-Wick complex-pole Cosmological Collider non-perturbative amplitude:
    # mu = Re[sqrt((M_LW/H)^2 - 9/4)], damping = exp(-pi * mu)
    m_over_h_complex = complex(M_LW_RE, -M_LW_IM) / sigma
    mu_complex = np.sqrt(m_over_h_complex**2 - 2.25)
    cc_boltzmann = float(np.exp(-np.pi * mu_complex.real))
    cc_log10 = float(-np.pi * mu_complex.real / np.log(10.0))

    # Local EFT tree-level contribution from integrating out LW pair: ~ (H/M_LW)^2
    lw_tree_eft = h_over_mlw**2

    return {
        "label": label,
        "H_over_MLW": float(h_over_mlw),
        "sigma_H_ells": float(sigma),
        "ells_over_ellP": float(ells_over_ellp),
        "M_LW_GeV": float(m_lw_gev),
        "cs2_eff_horizon": float(cs2_eff),
        "dP_S_over_P": float(dP_S) if dP_S is not None else None,
        "dP_S_uv_wkb": float(dP_S_uv) if dP_S_uv is not None else None,
        "dP_T_over_P": float(dP_T) if dP_T is not None else None,
        "delta_r_over_r_universal": float(delta_r_over_r_univ) if delta_r_over_r_univ is not None else None,
        "delta_r_over_r_tensor_only": float(dP_T) if dP_T is not None else None,
        "delta_r_abs_tensor_only": float(R_0 * dP_T) if dP_T is not None else None,
        "delta_ns": float(delta_ns) if delta_ns is not None else None,
        "delta_alphas": float(delta_alphas) if delta_alphas is not None else None,
        "delta_nT": float(delta_nT) if delta_nT is not None else None,
        "fNL_equil_cs": float(fNL_equil_cs),
        "fNL_ortho_cs": float(fNL_ortho_cs),
        "fNL_equil_with_c3": float(fNL_equil_total_est),
        "lw_tree_eft_H2_M2": float(lw_tree_eft),
        "cc_mu_real": float(mu_complex.real),
        "cc_mu_imag": float(mu_complex.imag),
        "cc_log10_boltzmann": cc_log10,
        "uv_valid": bool(sigma < SIGMA_CRIT),
    }

# Key benchmark points + full logarithmic scan across [1e-4, 0.3]
benchmarks = [
    (4.911e-5, "W27-A2_min (ell_s/ell_P = 233)"),
    (1.0e-4,   "Scan_min (H/M_LW = 1e-4)"),
    (1.0e-3,   "H/M_LW = 1e-3"),
    (1.138e-2, "W27-A2_max (ell_s/ell_P = 5.4e4)"),
    (5.0e-2,   "H/M_LW = 0.05"),
    (1.0e-1,   "H/M_LW = 0.10"),
    (0.17885,  "UV_critical (sigma = 0.9036)"),
    (0.25,     "Strong_nonlocal (H/M_LW = 0.25)"),
    (0.30,     "Scan_max (H/M_LW = 0.30)"),
]

scan_grid = np.geomspace(1e-4, 0.3, 25)
results = []
print("Running full BD4 inflationary scan...")
for hmlw, lbl in benchmarks:
    res = compute_point(hmlw, lbl)
    results.append(res)

print("\n=== BENCHMARK RESULTS ===")
header = f"{'Label':<34} {'H/M_LW':>8} {'ell_s H':>8} {'dP_S/P':>11} {'d_ns':>11} {'d_alpha':>11} {'d_nT':>11} {'fNL_eq':>10} {'fNL_or':>10} {'log10_CC':>9}"
print(header)
print("-" * len(header))
for r in results:
    def fmt(v, f="+.3e"):
        return f"{v:{f}}" if v is not None else "   N/A   "
    print(f"{r['label']:<34} {r['H_over_MLW']:8.4e} {r['sigma_H_ells']:8.4f} {fmt(r['dP_S_over_P']):>11} {fmt(r['delta_ns']):>11} {fmt(r['delta_alphas']):>11} {fmt(r['delta_nT']):>11} {r['fNL_equil_cs']:+10.4f} {r['fNL_ortho_cs']:+10.4f} {r['cc_log10_boltzmann']:9.1f}")

# Compute full 25-point scan for CSV
scan_results = [compute_point(float(x), f"grid_{i:02d}") for i, x in enumerate(scan_grid)]

# Save CSV
csv_fields = list(scan_results[0].keys())
with open("bd4_inflation_scan.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=csv_fields)
    w.writeheader()
    for row in scan_results:
        w.writerow(row)

# Save JSON
full_out = {
    "bd4_constants": {
        "c2": c2, "c2_log": c2_log, "c3": c3, "c3_log": c3_log,
        "M_LW_Re_ells": M_LW_RE, "M_LW_Im_ells": -M_LW_IM,
        "M_LW_abs_ells": M_LW_ABS, "Gamma_LW_ells": 2*M_LW_IM,
        "UV_saturation_limit": uv_limit,
        "sigma_crit": SIGMA_CRIT, "H_over_MLW_crit": H_OVER_MLW_CRIT,
    },
    "starobinsky": {
        "H_inf_GeV": H_INF_GEV, "M_Pl_unred_GeV": M_PL_UNRED,
        "eps1": EPS1, "eps2": EPS2, "N_star": N_STAR, "r_0": R_0,
    },
    "experiments": EXPERIMENTS,
    "benchmarks": results,
    "scan": scan_results,
}
with open("bd4_inflation_results.json", "w") as f:
    json.dump(full_out, f, indent=2)

print("\nSaved bd4_inflation_scan.csv and bd4_inflation_results.json")
