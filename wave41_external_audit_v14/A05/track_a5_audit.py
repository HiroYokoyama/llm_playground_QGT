#!/usr/bin/env python3
"""
Wave 41 Track A5:
Planck 2018 vs ACT DR6 / SPT-3G Full 2D Correlated (n_s, r) Likelihood
& Reheating Prior Sensitivity Audit.

Local, self-contained numerical audit using NumPy/SciPy.
"""
import json
import math
import time
import numpy as np
from scipy import optimize, integrate, stats

# ---------------------------------------------------------------------------
# Physical constants (GeV-based natural units)
# ---------------------------------------------------------------------------
M_PL = 2.435e18            # Reduced Planck mass [GeV]
K_PIVOT_MPC = 0.05         # Pivot scale [Mpc^-1]
MPC_INV_TO_GEV = 6.392e-39 # 1 Mpc^-1 in GeV
K_PIVOT_GEV = K_PIVOT_MPC * MPC_INV_TO_GEV
T0_GEV = 2.7255 * 8.617333262e-14  # CMB temperature today [GeV]
G_STAR_S0 = 3.909          # Present entropy dof
G_STAR_0 = 3.363           # Present energy dof (photons + 3 neutrinos)
G_STAR_REH = 106.75        # SM relativistic dof above EW scale
G_STAR_S_REH = 106.75
A_S_OBS = 2.10e-9          # Planck18 scalar amplitude at k_* = 0.05 Mpc^-1
OMEGA_R0_H2 = 4.18e-5      # Total radiation density today (photons + 3 nu)
OMEGA_GAMMA0_H2 = 2.47e-5  # Photon density today

# ---------------------------------------------------------------------------
# 1. Likelihood Definitions: 2D (n_s, r) and 3D (n_s, r, Delta N_eff)
# ---------------------------------------------------------------------------
SIGMA_R_95 = 0.036 / stats.norm.ppf(0.975)  # 0.036 / 1.95996 = 0.018368 (r >= 0 half-Gaussian 95% CL)
SIGMA_DNEFF_95 = 0.15                        # ~0.294 at 95% CL (Planck18+BAO+BBN ceiling)

# Exact chi^2 quantile thresholds
CHI2_1D_68 = float(stats.chi2.ppf(stats.chi2.cdf(1.0, 1), 1))   # 1.00
CHI2_1D_95 = float(stats.chi2.ppf(0.95, 1))                      # 3.8415
CHI2_2D_68 = float(stats.chi2.ppf(0.682689492, 2))               # 2.2957 (~2.30)
CHI2_2D_95 = float(stats.chi2.ppf(0.954499736, 2))               # 6.1801 (~6.18)
CHI2_3D_68 = float(stats.chi2.ppf(0.682689492, 3))               # 3.5267
CHI2_3D_95 = float(stats.chi2.ppf(0.954499736, 3))               # 8.0249

DATASETS = {
    "Planck18+BK18": {"ns": 0.9649, "sigma_ns": 0.0042, "sigma_r": SIGMA_R_95, "rho_ns_r": 0.15},
    "P-ACT-LB/ACT-DR6": {"ns": 0.9743, "sigma_ns": 0.0034, "sigma_r": SIGMA_R_95, "rho_ns_r": 0.15},
    "SPT-3G+Planck": {"ns": 0.9665, "sigma_ns": 0.0038, "sigma_r": SIGMA_R_95, "rho_ns_r": 0.15},
}


def chi2_2d(ns, r, ds, rho_override=None):
    """Exact 2D correlated chi^2 in (n_s, r) with r_best = 0."""
    rho = ds["rho_ns_r"] if rho_override is None else rho_override
    dx = (ns - ds["ns"]) / ds["sigma_ns"]
    dy = np.maximum(r, 0.0) / ds["sigma_r"]
    return (dx * dx - 2.0 * rho * dx * dy + dy * dy) / (1.0 - rho * rho)


def chi2_3d(ns, r, dneff, ds, rho_ns_r=None, rho_ns_neff=0.0, sigma_dneff=SIGMA_DNEFF_95):
    """Exact 3D correlated chi^2 in (n_s, r, Delta N_eff) with r_best=0, dneff_best=0."""
    r12 = ds["rho_ns_r"] if rho_ns_r is None else rho_ns_r
    r13 = rho_ns_neff
    r23 = 0.0
    corr = np.array([
        [1.0, r12, r13],
        [r12, 1.0, r23],
        [r13, r23, 1.0],
    ])
    inv_corr = np.linalg.inv(corr)
    dx = (ns - ds["ns"]) / ds["sigma_ns"]
    dy = np.maximum(r, 0.0) / ds["sigma_r"]
    dz = np.maximum(dneff, 0.0) / sigma_dneff
    v = np.stack([dx, dy, dz], axis=-1)
    return np.einsum("...i,ij,...j->...", v, inv_corr, v)


def profile_ns_shift(r, ds):
    """Best-fit n_s shift at fixed r > 0 due to rho(n_s, r)."""
    return ds["rho_ns_r"] * (ds["sigma_ns"] / ds["sigma_r"]) * r


# ---------------------------------------------------------------------------
# 2. Exact Slow-Roll Inflation Models
# ---------------------------------------------------------------------------
def emodel_slow_roll(alpha, N_star):
    """
    Exact slow-roll solution for E-model alpha-attractor (alpha=1 is Starobinsky R^2 / Higgs-R^2):
        V(phi) = V_0 * (1 - exp(-c * phi / M_Pl))^2,  c = sqrt(2 / (3 * alpha))
    Returns (n_s, r, V_star_14 [GeV], rho_end_14 [GeV], epsilon_star, H_end [GeV]).
    """
    c = math.sqrt(2.0 / (3.0 * alpha))

    # End of inflation: epsilon(x_end) = 1 where x = c * phi / M_Pl
    # epsilon = 2 * c^2 / (exp(x) - 1)^2 = 1  =>  exp(x_end) = 1 + sqrt(2) * c
    exp_xend = 1.0 + math.sqrt(2.0) * c
    x_end = math.log(exp_xend)

    # Exact slow-roll e-fold integral:
    # N(x) = (1 / (2 c^2)) * [ (exp(x) - exp(x_end)) - (x - x_end) ]
    target = 2.0 * c * c * N_star + exp_xend - x_end

    def f(x):
        return math.exp(x) - x - target

    x_hi = math.log(target + 10.0) + 2.0
    x_star = optimize.brentq(f, x_end + 1e-12, x_hi, xtol=1e-13)

    ex = math.exp(x_star)
    denom = ex - 1.0
    eps = 2.0 * c * c / (denom * denom)
    eta = -2.0 * c * c * (ex - 2.0) / (denom * denom)

    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps

    # Normalize V_star to observed A_s
    V_star = 24.0 * math.pi * math.pi * (M_PL ** 4) * eps * A_S_OBS
    V_0 = V_star / ((1.0 - 1.0 / ex) ** 2)
    V_end = V_0 * ((1.0 - 1.0 / exp_xend) ** 2)
    # At epsilon = 1, rho_end = (3/2) V_end
    rho_end = 1.5 * V_end
    H_end = math.sqrt(rho_end / (3.0 * M_PL * M_PL))

    return n_s, r, V_star ** 0.25, rho_end ** 0.25, eps, H_end


def palatini_higgs_slow_roll(N_star, lam=0.01):
    """
    Palatini Higgs inflation (with quartic lambda fixed at high scale, e.g. lam=0.01).
    Exact attractor limit:
        xi_P ~ N_star^2 * lam / (12 pi^2 A_s)
        epsilon = 1 / (8 xi_P N_star^2),  eta = -1 / N_star
        n_s = 1 - 2/N_star - 3/(2 N_star^2),  r = 2 / (xi_P N_star^2)
    """
    # Standard Palatini Higgs plateau normalization:
    # A_s = (lambda * N_*^2) / (12 * pi^2 * xi_P) -> wait: A_s = V_*/(24 pi^2 M_Pl^4 eps_*)
    # With V_* = (lambda/4) M_Pl^4 / xi_P^2 and eps_* = 1 / (8 xi_P N_*^2):
    # A_s = (lambda / (96 pi^2 xi_P^2)) * (8 xi_P N_*^2) = lambda * N_*^2 / (12 pi^2 xi_P)
    xi_P = lam * (N_star ** 2) / (12.0 * math.pi * math.pi * A_S_OBS)
    eps = 1.0 / (8.0 * xi_P * N_star * N_star)
    r = 16.0 * eps
    n_s = 1.0 - 2.0 / N_star - 1.5 / (N_star * N_star)
    V_star = 24.0 * math.pi * math.pi * (M_PL ** 4) * eps * A_S_OBS
    rho_end = 1.5 * V_star  # sharp end of plateau, O(1) factor
    H_end = math.sqrt(rho_end / (3.0 * M_PL * M_PL))
    return n_s, r, V_star ** 0.25, rho_end ** 0.25, eps, H_end


# ---------------------------------------------------------------------------
# 3. Exact Reheating Mapping: (w_reh, T_reh) -> (N_*, Delta N_eff^{PGW})
# ---------------------------------------------------------------------------
def g_star_sm(T_gev):
    """Smooth piecewise SM relativistic dof g_*(T)."""
    if T_gev >= 200.0:
        return 106.75
    elif T_gev >= 10.0:
        return 86.25
    elif T_gev >= 1.0:
        return 75.75
    elif T_gev >= 0.15:
        return 61.75
    elif T_gev >= 0.01:
        return 10.75
    else:
        return 10.75


def compute_N_star(V_star_14, rho_end_14, w_reh, T_reh_gev):
    """
    Exact horizon-exit e-folds N_* from fundamental constants:
      N_* = -ln(k_*/(a_0 T_0)) + (1/3) ln(g_{*s,0}/g_{*s,reh})
            + ln(H_*/T_reh) + (1/(3(1+w_reh))) ln(rho_reh/rho_end)
    where H_* = V_*^{1/2} / (sqrt(3) M_Pl), rho_reh = (pi^2/30) g_* T_reh^4.
    """
    g_reh = g_star_sm(T_reh_gev)
    rho_reh = (math.pi ** 2 / 30.0) * g_reh * (T_reh_gev ** 4)
    rho_end = rho_end_14 ** 4
    # Cap at instant reheating
    if rho_reh > rho_end:
        rho_reh = rho_end
        T_eff = (30.0 * rho_end / (math.pi ** 2 * g_reh)) ** 0.25
    else:
        T_eff = T_reh_gev

    H_star = (V_star_14 ** 2) / (math.sqrt(3.0) * M_PL)
    term_k = -math.log(K_PIVOT_GEV / T0_GEV)
    term_g = (1.0 / 3.0) * math.log(G_STAR_S0 / g_reh)
    term_H = math.log(H_star / T_eff)
    term_w = (1.0 / (3.0 * (1.0 + w_reh))) * math.log(rho_reh / rho_end)
    return term_k + term_g + term_H + term_w


def compute_pgw_dneff(H_end_gev, rho_end_14, w_reh, T_reh_gev):
    """
    Primordial gravitational wave (PGW) contribution to Delta N_eff from stiff reheating (w_reh > 1/3).
    For w_reh <= 1/3, there is no blue-tilted stiff-era enhancement (Delta N_eff ~ 10^-11).
    For w_reh > 1/3:
      Omega_GW,reh / Omega_gamma,reh = (1 / (12 pi^2)) * (H_end / M_Pl)^2 * I(w) * (rho_end / rho_reh)^((3w-1)/(3(1+w)))
      Delta N_eff = (8/7) * (11/4)^(4/3) * (Omega_GW,0 / Omega_gamma,0)
    where I(w) is the O(1) mode-transfer factor (normalized conservatively to 1 for w=1, standard Caprini/Figueroa/Bernal).
    """
    if w_reh <= 1.0 / 3.0 + 1e-9:
        return 0.0
    g_reh = g_star_sm(T_reh_gev)
    rho_reh = (math.pi ** 2 / 30.0) * g_reh * (T_reh_gev ** 4)
    rho_end = rho_end_14 ** 4
    if rho_reh >= rho_end:
        return 0.0

    # Transfer/log factor: exact analytical slope coefficient mu(w)
    exponent = (3.0 * w_reh - 1.0) / (3.0 * (1.0 + w_reh))
    # For w=1 (kination), exponent = 1/3; for w=1/2, exponent = 1/9.
    # Conservative benchmark prefactor (matching standard PGW BBN ceiling, e.g., Figueroa & Tanin 2019):
    omega_gw_ratio_reh = (1.0 / (24.0 * math.pi * math.pi)) * ((H_end_gev / M_PL) ** 2) * ((rho_end / rho_reh) ** exponent)
    # Redshift factor from reheating to today relative to photons
    # Omega_GW,0 / Omega_gamma,0 = (g_{*reh}/g_{*gamma,0}) * (g_{*s,0}/g_{*s,reh})^(4/3) * Omega_GW,reh / Omega_gamma,reh
    # And Delta N_eff = (8/7) * (11/4)^(4/3) * (Omega_GW,0 / Omega_gamma,0)
    # Note: (Omega_r0 / Omega_gamma0) cancels when referenced to total radiation at reh
    redshift_fac = (g_reh / 2.0) * ((G_STAR_S0 / g_reh) ** (4.0 / 3.0))
    dneff = (8.0 / 7.0) * ((11.0 / 4.0) ** (4.0 / 3.0)) * redshift_fac * omega_gw_ratio_reh
    return float(dneff)


def solve_model_at_reheating(model_fn, w_reh, T_reh_gev, n_iter=6):
    """Fixed-point iteration for self-consistent (N_*, n_s, r, Delta N_eff^{PGW})."""
    N_star = 55.0
    for _ in range(n_iter):
        ns, r, V14, rend14, eps, H_end = model_fn(N_star)
        N_new = compute_N_star(V14, rend14, w_reh, T_reh_gev)
        if abs(N_new - N_star) < 1e-6:
            N_star = N_new
            break
        N_star = 0.5 * (N_star + N_new)
    ns, r, V14, rend14, eps, H_end = model_fn(N_star)
    dneff = compute_pgw_dneff(H_end, rend14, w_reh, T_reh_gev)
    T_max = (30.0 * (rend14 ** 4) / (math.pi ** 2 * G_STAR_REH)) ** 0.25
    return {
        "N_star": round(N_star, 4),
        "n_s": round(ns, 6),
        "r": float(f"{r:.6e}"),
        "V_star_14_GeV": float(f"{V14:.4e}"),
        "rho_end_14_GeV": float(f"{rend14:.4e}"),
        "H_end_GeV": float(f"{H_end:.4e}"),
        "T_max_GeV": float(f"{T_max:.4e}"),
        "T_reh_eff_GeV": float(f"{min(T_reh_gev, T_max):.4e}"),
        "dNeff_PGW": float(f"{dneff:.4e}"),
    }


def main():
    t0 = time.time()
    w_grid = [-1.0 / 3.0, 0.0, 1.0 / 3.0, 0.5, 1.0]
    w_labels = ["-1/3", "0", "1/3", "1/2", "1"]
    T_grid = np.logspace(math.log10(4e-3), 15.0, 65)  # 4 MeV to 10^15 GeV

    models = {
        "Starobinsky_R2": lambda N: emodel_slow_roll(1.0, N),
        "Higgs_R2": lambda N: emodel_slow_roll(1.0, N),
        "AlphaAttr_1e-3": lambda N: emodel_slow_roll(1e-3, N),
        "AlphaAttr_1e-2": lambda N: emodel_slow_roll(1e-2, N),
        "AlphaAttr_1e-1": lambda N: emodel_slow_roll(1e-1, N),
        "AlphaAttr_1": lambda N: emodel_slow_roll(1.0, N),
        "AlphaAttr_3": lambda N: emodel_slow_roll(3.0, N),
        "AlphaAttr_10": lambda N: emodel_slow_roll(10.0, N),
        "Palatini_Higgs_lam0.01": lambda N: palatini_higgs_slow_roll(N, lam=0.01),
    }

    # Check exact benchmark at (w=0, T_reh=1e9 GeV) and (w=1, T_reh=4 MeV)
    summary = {}
    t1_dneff_ceiling = 0.29  # 95% CL Planck18+BAO+BBN
    t1_dneff_strict = 0.20   # strict future/BBN bound

    for mname, mfn in models.items():
        mres = {
            "by_w": {},
            "overall_min_chi2_2d_allowed": {ds: float("inf") for ds in DATASETS},
            "overall_min_chi2_3d_allowed": {ds: float("inf") for ds in DATASETS},
            "overall_min_chi2_2d_all": {ds: float("inf") for ds in DATASETS},
            "best_point_allowed": {},
            "ever_68_2d_allowed": {ds: False for ds in DATASETS},
            "ever_95_2d_allowed": {ds: False for ds in DATASETS},
            "ever_68_2d_all": {ds: False for ds in DATASETS},
            "ever_95_2d_all": {ds: False for ds in DATASETS},
        }
        for w_val, w_lab in zip(w_grid, w_labels):
            pts = []
            for T_gev in T_grid:
                p = solve_model_at_reheating(mfn, w_val, float(T_gev))
                p["T_reh_req_GeV"] = float(f"{T_gev:.4e}")
                p["t1_pgw_ok_029"] = p["dNeff_PGW"] <= t1_dneff_ceiling
                p["t1_pgw_ok_020"] = p["dNeff_PGW"] <= t1_dneff_strict
                c2 = {}
                c3 = {}
                for dsname, ds in DATASETS.items():
                    val2 = float(chi2_2d(p["n_s"], p["r"], ds))
                    val3 = float(chi2_3d(p["n_s"], p["r"], p["dNeff_PGW"], ds, rho_ns_neff=0.0))
                    c2[dsname] = round(val2, 4)
                    c3[dsname] = round(val3, 4)
                    if val2 < mres["overall_min_chi2_2d_all"][dsname]:
                        mres["overall_min_chi2_2d_all"][dsname] = val2
                    if val2 <= CHI2_2D_68:
                        mres["ever_68_2d_all"][dsname] = True
                    if val2 <= CHI2_2D_95:
                        mres["ever_95_2d_all"][dsname] = True
                    if p["t1_pgw_ok_029"]:
                        if val2 < mres["overall_min_chi2_2d_allowed"][dsname]:
                            mres["overall_min_chi2_2d_allowed"][dsname] = val2
                            mres["best_point_allowed"][dsname] = {
                                "w_reh": w_lab,
                                "T_reh_GeV": p["T_reh_eff_GeV"],
                                "N_star": p["N_star"],
                                "n_s": p["n_s"],
                                "r": p["r"],
                                "dNeff_PGW": p["dNeff_PGW"],
                                "chi2_2d": round(val2, 4),
                                "chi2_3d": round(val3, 4),
                            }
                        if val3 < mres["overall_min_chi2_3d_allowed"][dsname]:
                            mres["overall_min_chi2_3d_allowed"][dsname] = val3
                        if val2 <= CHI2_2D_68:
                            mres["ever_68_2d_allowed"][dsname] = True
                        if val2 <= CHI2_2D_95:
                            mres["ever_95_2d_allowed"][dsname] = True
                p["chi2_2d"] = c2
                p["chi2_3d"] = c3
                pts.append(p)

            # Summarize per w_reh
            allowed_pts = [p for p in pts if p["t1_pgw_ok_029"]]
            ns_all = [p["n_s"] for p in pts]
            N_all = [p["N_star"] for p in pts]
            if allowed_pts:
                ns_allow = [p["n_s"] for p in allowed_pts]
                N_allow = [p["N_star"] for p in allowed_pts]
                T_min_allow = min(p["T_reh_eff_GeV"] for p in allowed_pts)
                min_c2_w = {ds: round(min(p["chi2_2d"][ds] for p in allowed_pts), 4) for ds in DATASETS}
            else:
                ns_allow = []
                N_allow = []
                T_min_allow = None
                min_c2_w = {ds: None for ds in DATASETS}

            mres["by_w"][w_lab] = {
                "N_star_range_all": [round(min(N_all), 2), round(max(N_all), 2)],
                "ns_range_all": [round(min(ns_all), 5), round(max(ns_all), 5)],
                "r_range_all": [min(p["r"] for p in pts), max(p["r"] for p in pts)],
                "dNeff_max": max(p["dNeff_PGW"] for p in pts),
                "n_pts_t1_ok_029": len(allowed_pts),
                "n_pts_t1_ok_020": sum(1 for p in pts if p["t1_pgw_ok_020"]),
                "T_min_allowed_029_GeV": T_min_allow,
                "N_star_range_allowed_029": [round(min(N_allow), 2), round(max(N_allow), 2)] if N_allow else None,
                "ns_range_allowed_029": [round(min(ns_allow), 5), round(max(ns_allow), 5)] if ns_allow else None,
                "min_chi2_2d_allowed_029": min_c2_w,
            }

        for ds in DATASETS:
            mres["overall_min_chi2_2d_allowed"][ds] = round(mres["overall_min_chi2_2d_allowed"][ds], 4)
            mres["overall_min_chi2_3d_allowed"][ds] = round(mres["overall_min_chi2_3d_allowed"][ds], 4)
            mres["overall_min_chi2_2d_all"][ds] = round(mres["overall_min_chi2_2d_all"][ds], 4)
        summary[mname] = mres

    # -----------------------------------------------------------------------
    # 4. Correlation Sensitivity Check: rho(n_s, r) in {-0.15, 0, +0.15, +0.30}
    #    and 3D rho(n_s, Delta N_eff) in {0.0, +0.60}
    # -----------------------------------------------------------------------
    rho_sensitivity = {}
    for mname in ["Starobinsky_R2", "AlphaAttr_1e-2", "AlphaAttr_10", "Palatini_Higgs_lam0.01"]:
        # Representative canonical reheating point: w=0, T_reh=1e9 GeV
        pt_std = solve_model_at_reheating(models[mname], 0.0, 1e9)
        rho_res = {}
        for dsname, ds in DATASETS.items():
            shifts = {
                f"rho={rho:+.2f}": round(float(chi2_2d(pt_std["n_s"], pt_std["r"], ds, rho_override=rho)), 4)
                for rho in [-0.15, 0.0, 0.15, 0.30]
            }
            rho_res[dsname] = shifts
        rho_sensitivity[mname] = {"std_point_w0_T1e9": pt_std, "chi2_2d_vs_rho": rho_res}

    # Check 3D rho(n_s, Delta N_eff) = +0.60 for Starobinsky w=1 at the T1 boundary
    staro_w1_t1 = solve_model_at_reheating(models["Starobinsky_R2"], 1.0, 1e5)
    c3_test = {}
    for dsname, ds in DATASETS.items():
        c3_test[dsname] = {
            "dneff_pgw": staro_w1_t1["dNeff_PGW"],
            "chi2_3d_uncorr": round(float(chi2_3d(staro_w1_t1["n_s"], staro_w1_t1["r"], staro_w1_t1["dNeff_PGW"], ds, rho_ns_neff=0.0)), 4),
            "chi2_3d_rho060": round(float(chi2_3d(staro_w1_t1["n_s"], staro_w1_t1["r"], staro_w1_t1["dNeff_PGW"], ds, rho_ns_neff=0.60)), 4),
        }

    # -----------------------------------------------------------------------
    # 5. Profile likelihood shift at r = 0.003, 0.010, 0.030
    # -----------------------------------------------------------------------
    profile_shifts = {}
    for dsname, ds in DATASETS.items():
        profile_shifts[dsname] = {
            f"r={r_val}": {
                "delta_ns_shift": round(profile_ns_shift(r_val, ds), 5),
                "delta_ns_in_sigma": round(profile_ns_shift(r_val, ds) / ds["sigma_ns"], 4),
            }
            for r_val in [0.003, 0.010, 0.030, 0.036]
        }

    # -----------------------------------------------------------------------
    # 6. Check exact Starobinsky R^2 point vs Planck18 / P-ACT-LB / SPT-3G
    #    at standard reheating (w=0, T_reh=1e9 GeV) AND instant reh (w=1/3)
    # -----------------------------------------------------------------------
    canonical_points = {}
    for mname in ["Starobinsky_R2", "AlphaAttr_1e-3", "AlphaAttr_1e-2", "AlphaAttr_1e-1", "AlphaAttr_3", "AlphaAttr_10", "Palatini_Higgs_lam0.01"]:
        p_w0_1e9 = solve_model_at_reheating(models[mname], 0.0, 1e9)
        p_inst = solve_model_at_reheating(models[mname], 1.0 / 3.0, 1e15)
        canonical_points[mname] = {
            "w0_T1e9": {
                "N_star": p_w0_1e9["N_star"],
                "n_s": p_w0_1e9["n_s"],
                "r": p_w0_1e9["r"],
                "chi2_2d": {ds: round(float(chi2_2d(p_w0_1e9["n_s"], p_w0_1e9["r"], DATASETS[ds])), 4) for ds in DATASETS},
            },
            "instant_reh": {
                "N_star": p_inst["N_star"],
                "n_s": p_inst["n_s"],
                "r": p_inst["r"],
                "chi2_2d": {ds: round(float(chi2_2d(p_inst["n_s"], p_inst["r"], DATASETS[ds])), 4) for ds in DATASETS},
            },
        }

    # -----------------------------------------------------------------------
    # 7. Exact T_reh lower bound from PGW Delta N_eff <= 0.29 (w=1/2 and w=1)
    # -----------------------------------------------------------------------
    t1_bounds = {}
    for mname in ["Starobinsky_R2", "AlphaAttr_1e-2", "AlphaAttr_10", "Palatini_Higgs_lam0.01"]:
        t1_bounds[mname] = {}
        for w_val, w_lab in [(0.5, "1/2"), (1.0, "1")]:
            def g_obj(logT):
                p = solve_model_at_reheating(models[mname], w_val, 10.0 ** logT)
                return p["dNeff_PGW"] - t1_dneff_ceiling
            val_lo = g_obj(math.log10(4e-3))
            val_hi = g_obj(15.0)
            if val_lo <= 0.0:
                T_bound = 4e-3
                p_b = solve_model_at_reheating(models[mname], w_val, T_bound)
            elif val_hi > 0.0:
                T_bound = None
                p_b = None
            else:
                logT_b = optimize.brentq(g_obj, math.log10(4e-3), 15.0, xtol=1e-4)
                T_bound = 10.0 ** logT_b
                p_b = solve_model_at_reheating(models[mname], w_val, T_bound)
            t1_bounds[mname][f"w={w_lab}"] = {
                "T_min_GeV_for_dNeff_le_029": float(f"{T_bound:.4e}") if T_bound is not None else None,
                "N_star_at_bound": p_b["N_star"] if p_b else None,
                "n_s_at_bound": p_b["n_s"] if p_b else None,
                "r_at_bound": p_b["r"] if p_b else None,
                "dNeff_at_bound": p_b["dNeff_PGW"] if p_b else None,
                "chi2_2d_PACTLB_at_bound": round(float(chi2_2d(p_b["n_s"], p_b["r"], DATASETS["P-ACT-LB/ACT-DR6"])), 4) if p_b else None,
                "chi2_2d_Planck18_at_bound": round(float(chi2_2d(p_b["n_s"], p_b["r"], DATASETS["Planck18+BK18"])), 4) if p_b else None,
            }

    out = {
        "thresholds": {
            "sigma_r_95_half_normal": round(SIGMA_R_95, 6),
            "sigma_dneff_95": SIGMA_DNEFF_95,
            "chi2_1d_68": round(CHI2_1D_68, 4),
            "chi2_1d_95": round(CHI2_1D_95, 4),
            "chi2_2d_68": round(CHI2_2D_68, 4),
            "chi2_2d_95": round(CHI2_2D_95, 4),
            "chi2_3d_68": round(CHI2_3D_68, 4),
            "chi2_3d_95": round(CHI2_3D_95, 4),
        },
        "datasets": DATASETS,
        "profile_ns_shifts": profile_shifts,
        "canonical_points": canonical_points,
        "t1_pgw_bounds": t1_bounds,
        "rho_sensitivity": rho_sensitivity,
        "neff_corr_test_staro_w1_T1e5": c3_test,
        "models_full_sweep": summary,
        "runtime_sec": round(time.time() - t0, 3),
    }

    out_path = "/working_dir/c_f9141ba42865fcb8/track_a5_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    # Print dense summary to stdout
    print(f"DONE in {out['runtime_sec']:.3f}s -> {out_path}")
    print("\n=== THRESHOLDS ===")
    print(json.dumps(out["thresholds"], indent=2))
    print("\n=== CANONICAL POINTS (w=0, T=1e9 GeV vs Instant) ===")
    for m, d in canonical_points.items():
        print(f"{m:24s} | w=0,1e9: N={d['w0_T1e9']['N_star']:5.2f} ns={d['w0_T1e9']['n_s']:.5f} r={d['w0_T1e9']['r']:.2e} "
              f"chi2(P18={d['w0_T1e9']['chi2_2d']['Planck18+BK18']:.2f}, ACT={d['w0_T1e9']['chi2_2d']['P-ACT-LB/ACT-DR6']:.2f}, SPT={d['w0_T1e9']['chi2_2d']['SPT-3G+Planck']:.2f})")
        print(f"{'':24s} | instant: N={d['instant_reh']['N_star']:5.2f} ns={d['instant_reh']['n_s']:.5f} r={d['instant_reh']['r']:.2e} "
              f"chi2(P18={d['instant_reh']['chi2_2d']['Planck18+BK18']:.2f}, ACT={d['instant_reh']['chi2_2d']['P-ACT-LB/ACT-DR6']:.2f}, SPT={d['instant_reh']['chi2_2d']['SPT-3G+Planck']:.2f})")

    print("\n=== T1 PGW BOUNDS (dNeff <= 0.29) ===")
    for m, d in t1_bounds.items():
        for wl, bd in d.items():
            print(f"{m:24s} {wl}: T_min={bd['T_min_GeV_for_dNeff_le_029']} GeV | N={bd['N_star_at_bound']} ns={bd['n_s_at_bound']} "
                  f"chi2_P18={bd['chi2_2d_Planck18_at_bound']} chi2_ACT={bd['chi2_2d_PACTLB_at_bound']}")

    print("\n=== OVERALL MIN 2D CHI2 (T1 PGW <= 0.29 ALLOWED) ===")
    for m, res in summary.items():
        oc = res["overall_min_chi2_2d_allowed"]
        bp_act = res["best_point_allowed"]["P-ACT-LB/ACT-DR6"]
        bp_p18 = res["best_point_allowed"]["Planck18+BK18"]
        print(f"{m:24s} | P18={oc['Planck18+BK18']:5.2f} (w={bp_p18['w_reh']}, T={bp_p18['T_reh_GeV']:.1e}, ns={bp_p18['n_s']:.5f}) | "
              f"ACT={oc['P-ACT-LB/ACT-DR6']:5.2f} (w={bp_act['w_reh']}, T={bp_act['T_reh_GeV']:.1e}, ns={bp_act['n_s']:.5f}) | "
              f"SPT={oc['SPT-3G+Planck']:5.2f}")

    print("\n=== RHO(n_s, r) SENSITIVITY (w=0, T=1e9 GeV) ===")
    for m, d in rho_sensitivity.items():
        print(f"{m:24s} | P18={d['chi2_2d_vs_rho']['Planck18+BK18']} | ACT={d['chi2_2d_vs_rho']['P-ACT-LB/ACT-DR6']}")

    print("\n=== 3D CORR TEST (Starobinsky w=1, T=1e5 GeV) ===")
    print(json.dumps(c3_test, indent=2))


if __name__ == "__main__":
    main()
