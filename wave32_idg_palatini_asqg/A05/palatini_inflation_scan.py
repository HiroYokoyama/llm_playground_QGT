import json
import csv
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

# Constants (reduced Planck mass M_P = 1 in internal units, also report in GeV)
M_P_GEV = 2.435e18
A_S_OBS = 2.10e-9          # Planck 2018 A_s
N_S_PACT = 0.9743          # P-ACT-LB central
SIG_NS_PACT = 0.0034       # P-ACT-LB 1-sigma
OMEGA_R_H2 = 4.18e-5       # present radiation density parameter * h^2
G_STAR_REH = 106.75        # SM relativistic degrees of freedom
G_STAR_BBN = 10.75
T_BBN_GEV = 4.0e-3         # conservative BBN reheating floor (4 MeV)
DN_EFF_BBN_MAX = 0.28      # 95% CL upper bound (approx BBN + CMB)
OMEGA_GW_BBN_MAX = 5.6e-6 * DN_EFF_BBN_MAX  # ~1.57e-6

# Exact Palatini R + alpha R^2 + xi h^2 R functions (M_P = 1)
# Action: S = int sqrt(-g) [ (1/2)(1 + xi h^2) R + alpha R^2 - (1/2)(dh)^2 - (lam/4) h^4 ]
def f_func(h, xi):
    return 1.0 + xi * h**2

def V_func(h, lam):
    return 0.25 * lam * h**4

def G_func(h, xi, alpha, lam):
    f = f_func(h, xi)
    V = V_func(h, lam)
    return 1.0 + 16.0 * alpha * V / (f**2)

def U_func(h, xi, alpha, lam):
    f = f_func(h, xi)
    V = V_func(h, lam)
    return V / (f**2 + 16.0 * alpha * V)

def dphi_dh_sq(h, xi, alpha, lam):
    f = f_func(h, xi)
    G = G_func(h, xi, alpha, lam)
    return 1.0 / (f * G)

def eps_U(h, xi, alpha, lam):
    """Exact potential slow-roll parameter epsilon_U = (1/2)(d ln U / d phi)^2."""
    f = f_func(h, xi)
    G = G_func(h, xi, alpha, lam)
    # U_bar = (lam/4) h^4 / f^2 => d ln U_bar / dh = 4/h - 2 f'/f = 4 / (h f)
    dlnUbar_dh = 4.0 / (h * f)
    eps_bar = 0.5 * f * dlnUbar_dh**2  # = 8 / (h^2 f)
    return eps_bar / G

def slow_roll_params(h, xi, alpha, lam):
    """Exact (eps_U, eta_U, xi2_U) computed analytically + stable finite diff in phi."""
    # Analytic eps_bar = 8 / (h^2 f)
    f = f_func(h, xi)
    G = G_func(h, xi, alpha, lam)
    eps = 8.0 / (h**2 * f * G)

    # dU/dphi = (dU/dh) / (dphi/dh), using ln U and central finite diff in h for eta and xi2
    def lnU_prime_phi(hv):
        fv = f_func(hv, xi)
        Gv = G_func(hv, xi, alpha, lam)
        # d ln U / dh = (1/G) * 4/(h f)
        dlnU_dh = 4.0 / (hv * fv * Gv)
        dphi_dh = 1.0 / np.sqrt(fv * Gv)
        return dlnU_dh / dphi_dh

    # Use chain rule d/dphi = (1 / dphi_dh) d/dh
    dphi_dh = 1.0 / np.sqrt(f * G)
    dh = h * 1e-5
    lp = lnU_prime_phi(h)
    lp_p = lnU_prime_phi(h + dh)
    lp_m = lnU_prime_phi(h - dh)
    dlp_dphi = (lp_p - lp_m) / (2.0 * dh * dphi_dh)
    # eta_U = U''/U = (ln U)'' + ((ln U)')^2 = dlp_dphi + 2 eps
    eta = dlp_dphi + 2.0 * eps

    # For alpha_s = d n_s / d ln k = 16 eps eta - 24 eps^2 - 2 xi2_U
    # xi2_U = U' U''' / U^2 = lp * (d eta / dphi + lp * eta - 2 * lp * eps)
    # Actually simpler: evaluate n_s(N) at h +/- dh to get d n_s / d ln k = - d n_s / d N directly!
    def ns_at(hv):
        fv = f_func(hv, xi)
        Gv = G_func(hv, xi, alpha, lam)
        ev = 8.0 / (hv**2 * fv * Gv)
        dp = 1.0 / np.sqrt(fv * Gv)
        dd = hv * 1e-5
        dl = (lnU_prime_phi(hv + dd) - lnU_prime_phi(hv - dd)) / (2.0 * dd * dp)
        etv = dl + 2.0 * ev
        return 1.0 - 6.0 * ev + 2.0 * etv

    # d ln k / dh = - dN / dh = - (1/M_P^2) (U/U') (dphi/dh)^2 = - 1 / (lp * dphi_dh)
    # Since dN/dh = (h f / 4) * (1 / (f G))? Wait:
    # dN/dh = (U / U_h) * (dphi/dh)^2 = (h f G / 4) * (1 / (f G)) = h / 4  (EXACT!)
    dN_dh = h / 4.0
    dns_dh = (ns_at(h + dh) - ns_at(h - dh)) / (2.0 * dh)
    alpha_s = -dns_dh / dN_dh

    # Sound speed c_s^2 during slow roll:
    # X = (1/2) dot(phi)^2 ~ (1/3) eps_U * U
    U = U_func(h, xi, alpha, lam)
    X_sr = (1.0 / 3.0) * eps * U
    q = 4.0 * alpha * G * X_sr  # dimensionless coefficient c4 * X
    cs2 = (1.0 + 2.0 * q) / (1.0 + 6.0 * q)

    return eps, eta, alpha_s, np.sqrt(cs2), q

def find_h_end(xi, alpha, lam):
    """Find h_end where exact eps_U(h_end) = 1."""
    # Upper bound: in large field eps_U -> 8 / (xi h^4 * (1 + 4 alpha lam / xi^2))
    # For alpha = 0, eps_bar = 1 => h^2 (1 + xi h^2) = 8 => h_end ~ (8/xi)^{1/4}
    lo = 1e-8
    hi = max(10.0, 10.0 / xi**0.25)
    while eps_U(hi, xi, alpha, lam) > 1.0:
        hi *= 2.0
    while eps_U(lo, xi, alpha, lam) < 1.0:
        lo *= 0.1
        if lo < 1e-18:
            # Extremely large alpha can make eps_U < 1 everywhere? Check!
            return lo
    return brentq(lambda h: eps_U(h, xi, alpha, lam) - 1.0, lo, hi, rtol=1e-12)

def find_h_star(h_end, N_star):
    """Exact analytic inverse of N(h) = int_{h_end}^{h_*} (h/4) dh = (h_*^2 - h_end^2)/8!"""
    return np.sqrt(h_end**2 + 8.0 * N_star)

def compute_observables(xi, alpha, lam, N_star):
    h_end = find_h_end(xi, alpha, lam)
    h_star = find_h_star(h_end, N_star)
    U_star = U_func(h_star, xi, alpha, lam)
    U_end = U_func(h_end, xi, alpha, lam)
    eps, eta, alpha_s, cs, q = slow_roll_params(h_star, xi, alpha, lam)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    # Exact tensor-to-scalar ratio in P(X) inflation: r = 16 * eps * c_s
    r = 16.0 * eps * cs
    # Scalar amplitude A_s = U / (24 pi^2 eps c_s)
    A_s = U_star / (24.0 * np.pi**2 * eps * cs)
    H_star = np.sqrt(U_star / 3.0)
    return {
        "xi": xi, "alpha": alpha, "lam": lam, "N_star": N_star,
        "h_end": h_end, "h_star": h_star,
        "n_s": n_s, "r": r, "alpha_s": alpha_s, "c_s": cs,
        "q_PX": q, "A_s": A_s,
        "U_star_GeV": (U_star**0.25) * M_P_GEV,
        "U_end_GeV": (U_end**0.25) * M_P_GEV,
        "H_star_GeV": H_star * M_P_GEV,
        "Lambda_UV_Palatini_GeV": M_P_GEV / np.sqrt(xi),
        "Lambda_UV_Metric_GeV": M_P_GEV / xi,
    }

def solve_lam_for_COBE(xi, alpha, N_star=55.0):
    """Find lambda such that A_s = A_S_OBS at given (xi, alpha, N_star)."""
    # For alpha = 0, A_s ~ lam * N_*^2 / (12 pi^2 xi) => lam ~ 12 pi^2 xi A_s / N_*^2
    # Since A_s is strictly independent of alpha at leading order, this is an awesome guess!
    lam_guess = 12.0 * np.pi**2 * xi * A_S_OBS / (N_star**2)
    lo = lam_guess * 0.1
    hi = lam_guess * 10.0
    if lo < 1e-18:
        lo = 1e-18
    res = brentq(lambda l: compute_observables(xi, alpha, l, N_star)["A_s"] - A_S_OBS, lo, hi, rtol=1e-10)
    return res

def N_star_instant_reh(xi, alpha, lam):
    """Self-consistent N_* for instantaneous reheating (w_reh = 1/3, rho_reh = rho_end ~ 2 U_end)."""
    # Liddle-Leach formula for k_* = 0.05 Mpc^-1, g_* = 106.75:
    # N_* = 61.1 + 0.25 * ln(U_*^2 / (M_P^4 * rho_end))
    N_g = 53.0
    for _ in range(10):
        obs = compute_observables(xi, alpha, lam, N_g)
        U_star = (obs["U_star_GeV"] / M_P_GEV)**4
        rho_end = 1.5 * (obs["U_end_GeV"] / M_P_GEV)**4  # eps=1 => kinetic = U/2 => rho = 3/2 U
        N_new = 61.1 + 0.25 * np.log(U_star**2 / rho_end)
        if abs(N_new - N_g) < 1e-6:
            break
        N_g = N_new
    return N_g

# ---- 1. Verify slow-roll vs FULL exact P(phi, X) background ODE evolution ----
def verify_exact_ode(xi=1e5, alpha=1e8, N_target=55.0):
    lam = solve_lam_for_COBE(xi, alpha, N_target)
    obs_sr = compute_observables(xi, alpha, lam, N_target)
    # Start slightly before h_star and evolve using N as time variable? Better: physical time t in units of M_P^-1
    h0 = obs_sr["h_star"] * 1.05
    # Slow-roll initial dh/dt:
    U0 = U_func(h0, xi, alpha, lam)
    H0 = np.sqrt(U0 / 3.0)
    f0 = f_func(h0, xi)
    G0 = G_func(h0, xi, alpha, lam)
    dphi_dh0 = 1.0 / np.sqrt(f0 * G0)
    dlnU_dh0 = 4.0 / (h0 * f0 * G0)
    dphi_dt0 = -(U0 * dlnU_dh0 / dphi_dh0) / (3.0 * H0)
    dh_dt0 = dphi_dt0 / dphi_dh0

    # Evolve in (h, dh_dt, N) using canonical variable transformation numerically:
    # Actually evolve (phi, v, N) where v = dphi/dt, computing h(phi) via Newton or evolve (h, dh_dt) directly!
    # Evolving (h, v_phi) where h' = v_phi / dphi_dh is super clean!
    def rhs(t, y):
        h, v, _ = y
        if h <= 1e-10:
            return [0.0, 0.0, 0.0]
        f = f_func(h, xi)
        G = G_func(h, xi, alpha, lam)
        U = U_func(h, xi, alpha, lam)
        dphi_dh = 1.0 / np.sqrt(f * G)
        c4 = 4.0 * alpha * G
        # dc4/dphi = (dc4/dh) / dphi_dh
        dh_fd = h * 1e-6
        dc4_dh = (4.0 * alpha * G_func(h + dh_fd, xi, alpha, lam) - 4.0 * alpha * G_func(h - dh_fd, xi, alpha, lam)) / (2.0 * dh_fd)
        dc4_dphi = dc4_dh / dphi_dh
        dU_dphi = U * 4.0 / (h * f * G) / dphi_dh
        X = 0.5 * v**2
        rho = X + 3.0 * c4 * X**2 + U
        H = np.sqrt(rho / 3.0)
        # (1 + 6 c4 X) dv/dt + 3 H (1 + 2 c4 X) v + 3 c4_phi X^2 + U_phi = 0
        dv_dt = -(3.0 * H * (1.0 + 2.0 * c4 * X) * v + 3.0 * dc4_dphi * X**2 + dU_dphi) / (1.0 + 6.0 * c4 * X)
        dh_dt = v / dphi_dh
        return [dh_dt, dv_dt, H]

    def eps_H_val(h, v):
        f = f_func(h, xi)
        G = G_func(h, xi, alpha, lam)
        U = U_func(h, xi, alpha, lam)
        c4 = 4.0 * alpha * G
        X = 0.5 * v**2
        rho = X + 3.0 * c4 * X**2 + U
        P = X + c4 * X**2 - U
        # eps_H = -dot(H)/H^2 = (3/2)(rho + P)/rho = 3 X (1 + 2 c4 X) / rho
        return 3.0 * X * (1.0 + 2.0 * c4 * X) / rho

    def event_end(t, y):
        return eps_H_val(y[0], y[1]) - 1.0
    event_end.terminal = True
    event_end.direction = 1

    # Integrate forward until eps_H = 1
    t_max = 100.0 / H0
    sol = solve_ivp(rhs, [0.0, t_max], [h0, dphi_dt0, 0.0], events=event_end, rtol=1e-9, atol=1e-12, max_step=0.2/H0)
    h_end_ode = sol.y[0, -1]
    N_tot = sol.y[2, -1]
    # Find index closest to N_end - N_target
    N_arr = sol.y[2]
    idx = np.argmin(np.abs((N_tot - N_arr) - N_target))
    h_star_ode = sol.y[0, idx]
    v_star_ode = sol.y[1, idx]
    eps_H_star = eps_H_val(h_star_ode, v_star_ode)
    G_s = G_func(h_star_ode, xi, alpha, lam)
    X_s = 0.5 * v_star_ode**2
    q_s = 4.0 * alpha * G_s * X_s
    cs_ode = np.sqrt((1.0 + 2.0 * q_s) / (1.0 + 6.0 * q_s))
    r_ode = 16.0 * eps_H_star * cs_ode
    return {
        "xi": xi, "alpha": alpha, "lam": lam,
        "h_end_sr": obs_sr["h_end"], "h_end_ode": h_end_ode,
        "h_star_sr": obs_sr["h_star"], "h_star_ode": h_star_ode,
        "r_sr": obs_sr["r"], "r_ode": r_ode,
        "cs_sr": obs_sr["c_s"], "cs_ode": cs_ode,
        "q_PX_sr": obs_sr["q_PX"], "q_PX_ode": q_s,
        "rel_diff_r": abs(r_ode - obs_sr["r"]) / obs_sr["r"],
        "rel_diff_h_star": abs(h_star_ode - obs_sr["h_star"]) / obs_sr["h_star"],
    }

# ---- 2. Main grid scan across xi in [10^2, 10^10], alpha in [0, 10^12] ----
xi_grid = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10]
alpha_grid = [0.0, 1e2, 1e4, 1e6, 1e8, 1e10, 1e12]

rows = []
for xi in xi_grid:
    # Fix lambda(xi) using COBE normalization at N_* = 55 (alpha=0 => valid for all alpha!)
    # Note: for SM Higgs inflation, lam ~ 0.01 at high scale, which corresponds to xi ~ 10^7-10^8 in Palatini!
    lam_cobe = solve_lam_for_COBE(xi, 0.0, 55.0)
    for alpha in alpha_grid:
        for N_star in [50.0, 53.0, 56.0]:
            obs = compute_observables(xi, alpha, lam_cobe, N_star)
            obs["regime"] = f"pert_N{int(N_star)}"
            rows.append(obs)
        N_inst = N_star_instant_reh(xi, alpha, lam_cobe)
        obs_inst = compute_observables(xi, alpha, lam_cobe, N_inst)
        obs_inst["regime"] = "instant_reh"
        rows.append(obs_inst)

# Save CSV
csv_path = "/working_dir/c_ef73b567effb2943/palatini_scan_results.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# ---- 3. Full ODE cross-check for benchmarks ----
ode_checks = [
    verify_exact_ode(xi=1e4, alpha=0.0, N_target=55.0),
    verify_exact_ode(xi=1e6, alpha=1e8, N_target=55.0),
    verify_exact_ode(xi=1e8, alpha=1e12, N_target=55.0),
]

# ---- 4. Exact Palatini SM Higgs benchmark (fixing lam_inf = 0.01, solving for xi) ----
def solve_xi_for_lam(lam_fixed, alpha, N_star=55.0):
    xi_guess = lam_fixed * N_star**2 / (12.0 * np.pi**2 * A_S_OBS)
    return brentq(lambda x: compute_observables(x, alpha, lam_fixed, N_star)["A_s"] - A_S_OBS, xi_guess * 0.2, xi_guess * 5.0, rtol=1e-10)

higgs_benchmarks = []
for lam_fix in [1e-4, 1e-3, 1e-2, 5e-2]:
    xi_fix = solve_xi_for_lam(lam_fix, 0.0, 55.0)
    for alpha in [0.0, 1e7, 1e9, 1e11, 1e12]:
        N_inst = N_star_instant_reh(xi_fix, alpha, lam_fix)
        obs = compute_observables(xi_fix, alpha, lam_fix, N_inst)
        obs["r_analytic_scaling"] = (2.0 / (xi_fix * N_inst**2)) / (1.0 + 4.0 * alpha * lam_fix / xi_fix**2)
        higgs_benchmarks.append(obs)

# ---- 5. P-ACT-LB & BBN-safe kination window audit ----
# During kination (w = 1) from rho_end down to rho_reh:
#   Delta N_* = (1/12) * ln(rho_end / rho_reh) = (1/3) * ln(T_end / T_reh)
#   Exact boosted high-f GW density (at peak k_end, integrated over k_reh..k_end):
#   d Omega_GW / d ln k = Omega_r * (r A_s / (12 pi^2)) * (k / k_reh)
#   Wait: standard Caprini & Figueroa (2018) / Figueroa & Tanin (2019) formula:
#   Omega_GW(f) h^2 ~ Omega_r h^2 * (1/12) * P_T(f) * (f / f_reh) for f_reh < f < f_end
#   with P_T = r * A_s, integral from f_reh to f_end gives (f_end / f_reh) - 1 ~ f_end / f_reh.
#   And f_end / f_reh = (a_end H_end) / (a_reh H_reh) = (rho_end / rho_reh)^(1/3) = exp(4 Delta N_*).
#   Therefore: Omega_GW_tot h^2 = (Omega_r h^2 / (12 * pi^2)) * (pi^2) ... wait let's be exact:
#   For tensor modes entering during kination: transfer function gives
#   Omega_GW(k) h^2 = (Omega_r h^2 / 12) * (k / k_eq)^0 ... exact coefficient for kination is:
#   Omega_GW(k) h^2 = (Omega_r h^2 / 24) * (4 / pi) * P_T(k) * (k / k_reh) ~ 0.053 * Omega_r h^2 * r * A_s * (f/f_reh).
#   Let's use standard conservative prefactor (1 / 24) * (4 / pi) * (G_STAR_BBN/G_STAR_REH)^(1/3) ~ 0.025 * Omega_r h^2 * r * A_s.
#   Integral over d ln f gives: Omega_GW_tot h^2 = C_kin * r * A_s * exp(4 Delta N_*)
C_KIN = 0.025 * OMEGA_R_H2 * A_S_OBS  # ~ 2.19e-15

kination_audit = []
for r_val in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12]:
    # Max Delta N_* allowed by BBN (Omega_GW_tot h^2 <= OMEGA_GW_BBN_MAX)
    max_dN_bbn = 0.25 * np.log(OMEGA_GW_BBN_MAX / (C_KIN * r_val))
    # Assume instant reheating baseline N_base = 55.0 (optimistic upper bound for Palatini)
    N_base = 55.0
    N_max = N_base + max_dN_bbn
    ns_max = 1.0 - 2.0 / N_max
    tension_sigma_base = (N_S_PACT - (1.0 - 2.0 / N_base)) / SIG_NS_PACT
    tension_sigma_max = (N_S_PACT - ns_max) / SIG_NS_PACT
    # Required Delta N_* to hit 1-sigma lower edge (0.9709) and central (0.9743)
    N_1sig = 2.0 / (1.0 - (N_S_PACT - SIG_NS_PACT))
    N_cen = 2.0 / (1.0 - N_S_PACT)
    dN_1sig = N_1sig - N_base
    dN_cen = N_cen - N_base
    omega_gw_1sig = C_KIN * r_val * np.exp(4.0 * dN_1sig)
    omega_gw_cen = C_KIN * r_val * np.exp(4.0 * dN_cen)
    kination_audit.append({
        "r": r_val,
        "N_base": N_base,
        "max_dN_bbn": max_dN_bbn,
        "N_max_bbn": N_max,
        "ns_max_bbn": ns_max,
        "tension_sigma_base": tension_sigma_base,
        "tension_sigma_max_bbn": tension_sigma_max,
        "reaches_2sig_PACT": bool(ns_max >= (N_S_PACT - 2.0 * SIG_NS_PACT)),
        "reaches_1sig_PACT": bool(ns_max >= (N_S_PACT - SIG_NS_PACT)),
        "log10_OmegaGW_1sig": np.log10(omega_gw_1sig),
        "log10_OmegaGW_cen": np.log10(omega_gw_cen),
    })

summary = {
    "ode_checks": ode_checks,
    "higgs_benchmarks": higgs_benchmarks,
    "kination_audit": kination_audit,
    "constants": {
        "M_P_GEV": M_P_GEV,
        "A_S_OBS": A_S_OBS,
        "N_S_PACT": N_S_PACT,
        "SIG_NS_PACT": SIG_NS_PACT,
        "OMEGA_GW_BBN_MAX": OMEGA_GW_BBN_MAX,
        "C_KIN": C_KIN,
    }
}

json_path = "/working_dir/c_ef73b567effb2943/palatini_inflation_summary.json"
with open(json_path, "w") as f:
    json.dump(summary, f, indent=2)

print("=== ODE vs SLOW-ROLL CROSS-CHECK ===")
for c in ode_checks:
    print(f"xi={c['xi']:.0e}, alpha={c['alpha']:.0e}: r_sr={c['r_sr']:.4e}, r_ode={c['r_ode']:.4e} (rel={c['rel_diff_r']:.3%}), "
          f"h*_rel={c['rel_diff_h_star']:.3%}, c_s={c['cs_ode']:.8f}, q_PX={c['q_PX_ode']:.3e}")

print("\n=== PALATINI SM HIGGS BENCHMARKS (COBE-normalized, instant reheating) ===")
for b in higgs_benchmarks:
    if b["lam"] in [1e-3, 1e-2]:
        print(f"lam={b['lam']:.0e}, xi={b['xi']:.3e}, alpha={b['alpha']:.0e}, N*={b['N_star']:.2f}: "
              f"n_s={b['n_s']:.5f}, r={b['r']:.3e} (analytic={b['r_analytic_scaling']:.3e}), "
              f"alpha_s={b['alpha_s']:.5f}, c_s={b['c_s']:.8f}, U*^(1/4)={b['U_star_GeV']:.2e} GeV, "
              f"Lam_Pal={b['Lambda_UV_Palatini_GeV']:.2e} GeV, Lam_Met={b['Lambda_UV_Metric_GeV']:.2e} GeV")

print("\n=== P-ACT-LB & BBN-SAFE KINATION WINDOW AUDIT (N_base = 55) ===")
for k in kination_audit:
    print(f"r={k['r']:.0e}: max_dN_BBN={k['max_dN_bbn']:.2f}, N_max={k['N_max_bbn']:.2f}, "
          f"ns_max={k['ns_max_bbn']:.4f} ({k['tension_sigma_max_bbn']:.2f} sigma), "
          f"2sig={k['reaches_2sig_PACT']}, 1sig={k['reaches_1sig_PACT']}, "
          f"log10(OGW@1sig)={k['log10_OmegaGW_1sig']:.2f}, log10(OGW@cen)={k['log10_OmegaGW_cen']:.2f}")
print("\nSaved:", csv_path, json_path)
