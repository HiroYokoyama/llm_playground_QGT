#!/usr/bin/env python3
"""
Wave 40 Track A7: Definitive 2028-2050 Multi-Messenger Roadmap v3
Exact numerical Python/SciPy analysis:
  1. 9-observable Multi-Messenger Matrix across Epochs E1-E4 with non-diagonal correlations
  2. Exact Starobinsky R^2 slow-roll predictions (N_* in [50, 62]) vs Planck18, ACT DR6 (P-ACT-LB), SPT-3G+Planck
     + LiteBIRD / CMB-S4 / CMB-HD tensor detection significance (r = 0.0030-0.0042)
  3. Pairwise separation years (3-sigma and 5-sigma) with vs without Delta N_eff
     + Pre-2050 Stealth Floor (thermalized RHN/scalar/axion vs FIMP + alpha < 0.06)
"""

import json
import math
import numpy as np
from scipy import optimize, stats, linalg

# ==============================================================================
# 1. OBSERVABLES, EPOCHS, AND CORRELATED COVARIANCE / FISHER MATRICES
# ==============================================================================

OBSERVABLES = [
    "n_s",          # 0: scalar spectral index (dimensionless)
    "r",            # 1: tensor-to-scalar ratio at k_* = 0.05 Mpc^-1
    "n_T",          # 2: tensor spectral index
    "f_NL_local",   # 3: local primordial non-Gaussianity
    "dN_eff",       # 4: Delta N_eff (extra relativistic d.o.f.)
    "kappa_lambda", # 5: Higgs trilinear self-coupling modifier (lambda / lambda_SM)
    "dsigma_ZH",    # 6: fractional ZH cross-section shift at e+e- collider
    "sigma_SI_e48", # 7: spin-independent DM-nucleon cross section [10^-48 cm^2]
    "Omega_GW_e11", # 8: stochastic GW background h^2 Omega_GW [10^-11]
]
IDX = {name: i for i, name in enumerate(OBSERVABLES)}

EPOCHS = {
    "E1_2028": {
        "year": 2028.0,
        "label": "SO + DESI + LZ24",
        "sigma": np.array([
            0.0020,   # n_s
            0.0030,   # r
            0.2500,   # n_T
            5.0000,   # f_NL_local
            0.0800,   # dN_eff
            1.5000,   # kappa_lambda (early HL-LHC projection)
            0.0500,   # dsigma_ZH
            10.000,   # sigma_SI_e48 (1e-47 cm^2)
            100.00,   # Omega_GW_e11 (1e-9)
        ]),
    },
    "E2_2034": {
        "year": 2034.0,
        "label": "LiteBIRD + SPHEREx/Euclid + XRISM + ADMX",
        "sigma": np.array([
            0.0018,   # n_s
            0.0010,   # r (LiteBIRD target)
            0.0800,   # n_T
            0.8000,   # f_NL_local (SPHEREx/Euclid)
            0.0600,   # dN_eff
            0.5000,   # kappa_lambda (full HL-LHC)
            0.0200,   # dsigma_ZH
            2.5000,   # sigma_SI_e48 (2.5e-48 cm^2)
            20.000,   # Omega_GW_e11 (2e-10)
        ]),
    },
    "E3_2041": {
        "year": 2041.0,
        "label": "CMB-S4 + XLZD + LISA + MADMAX + LSST",
        "sigma": np.array([
            0.0014,   # n_s
            0.0005,   # r (CMB-S4: prompt spec 5e-4)
            0.0300,   # n_T
            0.5000,   # f_NL_local (LSST+SPHEREx)
            0.0300,   # dN_eff (CMB-S4: prompt spec 0.03)
            0.3500,   # kappa_lambda
            0.0100,   # dsigma_ZH
            0.0500,   # sigma_SI_e48 (XLZD: 5e-50 cm^2)
            0.1000,   # Omega_GW_e11 (LISA: 1e-12)
        ]),
    },
    "E4_2048p5": {
        "year": 2048.5,
        "label": "CMB-HD/PICO + FCC-ee + BBO + Athena + ALPHA",
        "sigma": np.array([
            0.0008,   # n_s
            0.0001,   # r (CMB-HD/PICO: prompt spec 1e-4)
            0.0080,   # n_T
            0.3000,   # f_NL_local
            0.0140,   # dN_eff (CMB-HD/PICO: prompt spec 0.014)
            0.1500,   # kappa_lambda (FCC-ee single-Higgs/ZH)
            0.0020,   # dsigma_ZH (0.2% FCC-ee)
            0.0200,   # sigma_SI_e48 (2e-50 cm^2, neutrino-fog limited)
            0.0005,   # Omega_GW_e11 (BBO: 5e-15)
        ]),
    },
}


def build_correlation_matrix(epoch_key: str) -> np.ndarray:
    """
    Construct realistic symmetric positive-definite 9x9 correlation matrix R
    reflecting genuine degeneracies across CMB, LSS, collider, and GW blocks.
    """
    R = np.eye(9, dtype=float)

    def set_corr(a: str, b: str, val: float):
        i, j = IDX[a], IDX[b]
        R[i, j] = val
        R[j, i] = val

    if epoch_key in ("E1_2028", "E2_2034"):
        # Classical CMB damping-tail degeneracy (n_s, dN_eff)
        set_corr("n_s", "dN_eff", 0.45)
        # Mild (n_s, r) foreground/tilt correlation
        set_corr("n_s", "r", 0.15)
        # Tensor amplitude-tilt degeneracy
        set_corr("r", "n_T", -0.70)
        # Weak LSS bias / cosmic variance coupling
        set_corr("n_s", "f_NL_local", -0.10)
        set_corr("dN_eff", "f_NL_local", 0.10)
        # Electroweak 1-loop coupling between kappa_lambda and ZH cross section
        set_corr("kappa_lambda", "dsigma_ZH", 0.55)
        # Primordial tensor tail into GW band (very weak pre-LISA)
        set_corr("r", "Omega_GW_e11", 0.05)
    else:
        # Tighter damping-tail constraint at E3/E4 slightly modifies degeneracies
        set_corr("n_s", "dN_eff", 0.38 if epoch_key == "E3_2041" else 0.32)
        set_corr("n_s", "r", 0.10)
        set_corr("r", "n_T", -0.75 if epoch_key == "E3_2041" else -0.80)
        set_corr("n_s", "f_NL_local", -0.08)
        set_corr("dN_eff", "f_NL_local", 0.08)
        # FCC-ee precision loop sensitivity correlates kappa_lambda and ZH more strongly
        set_corr("kappa_lambda", "dsigma_ZH", 0.60 if epoch_key == "E3_2041" else 0.65)
        # Direct GW + primordial B-mode overlap (LISA / BBO)
        set_corr("r", "Omega_GW_e11", 0.20 if epoch_key == "E3_2041" else 0.30)
        # Faint astrophysical/cosmological background correlation
        set_corr("dN_eff", "Omega_GW_e11", 0.08)

    # Validate SPD
    evals = np.linalg.eigvalsh(R)
    assert np.all(evals > 0.0), f"Correlation matrix for {epoch_key} not SPD: min eig={evals.min()}"
    return R


def build_epoch_matrices():
    """Return covariance C, Fisher F = C^-1, normalized Fisher, and spectral diagnostics per epoch."""
    out = {}
    for key, cfg in EPOCHS.items():
        sigma = cfg["sigma"]
        R = build_correlation_matrix(key)
        D = np.diag(sigma)
        C = D @ R @ D
        # Compute inverse via correlation matrix for numerical stability
        R_inv = np.linalg.inv(R)
        D_inv = np.diag(1.0 / sigma)
        F = D_inv @ R_inv @ D_inv
        evals_R = np.linalg.eigvalsh(R)
        # Marginalized vs unmarginalized (conditional) 1-sigma errors
        sigma_marg = np.sqrt(np.diag(C))            # = sigma by construction
        sigma_cond = 1.0 / np.sqrt(np.diag(F))      # fixed other parameters
        out[key] = {
            "year": cfg["year"],
            "label": cfg["label"],
            "sigma": sigma,
            "sigma_cond": sigma_cond,
            "R": R,
            "C": C,
            "F": F,
            "min_eig_R": float(evals_R.min()),
            "max_eig_R": float(evals_R.max()),
            "cond_R": float(evals_R.max() / evals_R.min()),
        }
    return out


# ==============================================================================
# 2. EXACT STAROBINSKY R^2 SLOW-ROLL & CMB TENSION / TENSOR SIGNIFICANCE
# ==============================================================================

ALPHA_STARO = math.sqrt(2.0 / 3.0)
Y_END_STARO = math.sqrt(3.0) / (2.0 + math.sqrt(3.0))  # exact root of eps_V = 1


def starobinsky_exact(N_star: float) -> dict:
    """
    Exact Einstein-frame slow-roll parameters for Starobinsky R^2 inflation:
      V(chi) = V_0 * (1 - exp(-sqrt(2/3) * chi))^2,  y = exp(-sqrt(2/3) * chi).
    Solves N_* = (3/4) * [1/y_* - 1/y_end + ln(y_*/y_end)] exactly via brentq.
    """
    def residual(y):
        return 0.75 * ((1.0 / y - 1.0 / Y_END_STARO) + math.log(y / Y_END_STARO)) - N_star

    # y_* is strictly smaller than Y_END_STARO and positive
    y_star = optimize.brentq(residual, 1e-6, Y_END_STARO - 1e-9, xtol=1e-14, rtol=1e-14)
    chi_star = -math.log(y_star) / ALPHA_STARO

    eps_V = (4.0 * y_star**2) / (3.0 * (1.0 - y_star)**2)
    eta_V = (4.0 * y_star * (2.0 * y_star - 1.0)) / (3.0 * (1.0 - y_star)**2)

    n_s_exact = 1.0 - 6.0 * eps_V + 2.0 * eta_V
    r_exact = 16.0 * eps_V
    n_T_exact = -2.0 * eps_V  # = -r_exact / 8

    # Leading-order approximations for comparison
    n_s_lo = 1.0 - 2.0 / N_star
    r_lo = 12.0 / (N_star**2)
    n_T_lo = -1.5 / (N_star**2)

    return {
        "N_star": float(N_star),
        "chi_star_Mpl": float(chi_star),
        "y_star": float(y_star),
        "eps_V": float(eps_V),
        "eta_V": float(eta_V),
        "n_s_exact": float(n_s_exact),
        "r_exact": float(r_exact),
        "n_T_exact": float(n_T_exact),
        "n_s_leading": float(n_s_lo),
        "r_leading": float(r_lo),
        "n_T_leading": float(n_T_lo),
        "delta_ns_exact_minus_lo": float(n_s_exact - n_s_lo),
    }


def analyze_starobinsky():
    datasets = {
        "Planck18": {"mean": 0.9649, "sigma": 0.0042},
        "P_ACT_LB_DR6": {"mean": 0.9743, "sigma": 0.0034},
        "SPT3G_Planck_rep": {"mean": 0.9665, "sigma": 0.0038},
    }

    N_grid = [50.0, 55.0, 58.0, 60.0, 62.0]
    predictions = {f"N={int(N)}": starobinsky_exact(N) for N in N_grid}

    # Exact tension table: signed (model - obs) / sigma and absolute |z|
    tensions = {}
    for dname, d in datasets.items():
        rows = {}
        for k, pred in predictions.items():
            z = (pred["n_s_exact"] - d["mean"]) / d["sigma"]
            rows[k] = {
                "n_s_model": pred["n_s_exact"],
                "delta_ns": pred["n_s_exact"] - d["mean"],
                "z_signed": float(z),
                "z_abs": float(abs(z)),
                "p_two_sided": float(2.0 * stats.norm.sf(abs(z))),
            }
        # Best N_* in [50, 62] minimizing |n_s(N_*) - mean|
        ns_50 = predictions["N=50"]["n_s_exact"]
        ns_62 = predictions["N=62"]["n_s_exact"]
        if d["mean"] <= ns_50:
            best_N = 50.0
        elif d["mean"] >= ns_62:
            best_N = 62.0
        else:
            best_N = optimize.brentq(
                lambda N: starobinsky_exact(N)["n_s_exact"] - d["mean"], 50.0, 62.0
            )
        best_pred = starobinsky_exact(best_N)
        min_z = abs(best_pred["n_s_exact"] - d["mean"]) / d["sigma"]
        tensions[dname] = {
            "obs_mean": d["mean"],
            "obs_sigma": d["sigma"],
            "grid": rows,
            "best_N_in_50_62": float(best_N),
            "min_tension_sigma": float(min_z),
            "tension_range_sigma": [
                float(min(r["z_abs"] for r in rows.values())),
                float(max(r["z_abs"] for r in rows.values())),
            ],
        }

    # Dataset-to-dataset shift (Planck18 vs P-ACT-LB, quadrature sum of uncertainties as conservative metric)
    shift_P18_ACT = (datasets["P_ACT_LB_DR6"]["mean"] - datasets["Planck18"]["mean"]) / math.sqrt(
        datasets["P_ACT_LB_DR6"]["sigma"]**2 + datasets["Planck18"]["sigma"]**2
    )
    shift_P18_SPT = (datasets["SPT3G_Planck_rep"]["mean"] - datasets["Planck18"]["mean"]) / math.sqrt(
        datasets["SPT3G_Planck_rep"]["sigma"]**2 + datasets["Planck18"]["sigma"]**2
    )

    # Tensor detection significance for r in [0.0030, 0.0042]
    r_values = [0.0030, 0.0033, 0.0035, 0.0038, 0.0040, 0.0042]
    sigma_r_inst = {
        "SO_E1": 0.0030,
        "LiteBIRD_E2": 0.0010,
        "CMB_S4_E3": 0.0005,
        "LB_plus_S4": 1.0 / math.sqrt(1.0 / 0.0010**2 + 1.0 / 0.0005**2),
        "CMB_HD_PICO_E4": 0.0001,
    }
    tensor_sig = {}
    for inst, sig_r in sigma_r_inst.items():
        tensor_sig[inst] = {
            "sigma_r": float(sig_r),
            "by_r": {
                f"r={rv:.4f}": {
                    "snr_sigma": float(rv / sig_r),
                    "p_one_sided": float(stats.norm.sf(rv / sig_r)),
                }
                for rv in r_values
            },
        }

    return {
        "starobinsky_exact_grid": predictions,
        "tensions_vs_n_s_datasets": tensions,
        "dataset_shifts_sigma": {
            "P_ACT_LB_minus_Planck18_quadrature": float(shift_P18_ACT),
            "SPT3G_Planck_minus_Planck18_quadrature": float(shift_P18_SPT),
        },
        "tensor_detection_significance": tensor_sig,
    }


# ==============================================================================
# 3. PAIRWISE SEPARATION YEARS (WITH vs WITHOUT dN_eff) & STEALTH FLOOR
# ==============================================================================

def thermal_dNeff(g_star_S_dec: float, g_X: float = 1.0, is_fermion: bool = False) -> float:
    """
    Exact entropy-conservation formula for a light thermalized relic decoupling at g_*S(T_dec):
      Delta N_eff = (4/7) * f_stats * g_X * ( (43/4) / g_*S_dec )^(4/3)
    where f_stats = 1 for real boson (scalar/axion), 7/8 for Weyl/Majorana fermion (RHN).
    Note: 106.75 = full SM d.o.f. above EW scale; 17.25 = just above QCD crossover (~1 GeV).
    """
    f_stats = 0.875 if is_fermion else 1.0
    return (4.0 / 7.0) * f_stats * g_X * ((43.0 / 4.0) / g_star_S_dec) ** (4.0 / 3.0)


def build_model_branches() -> dict:
    """
    7 representative physical model branches spanning the 9-observable roadmap.
    Units: [n_s, r, n_T, f_NL_local, dN_eff, kappa_lambda, dsigma_ZH, sigma_SI_e48, Omega_GW_e11]
    """
    # Exact thermal benchmark values
    dneff_real_scalar_EW = thermal_dNeff(106.75, g_X=1.0, is_fermion=False)   # ~0.0268
    dneff_weyl_RHN_EW = thermal_dNeff(106.75, g_X=2.0, is_fermion=True)       # 1 Weyl = g_X=2 spin states -> ~0.0469
    dneff_3Weyl_RHN_EW = thermal_dNeff(106.75, g_X=6.0, is_fermion=True)      # 3 Weyl RHNs -> ~0.1407
    dneff_axion_QCD = thermal_dNeff(50.0, g_X=1.0, is_fermion=False)          # ~0.0738

    staro58 = starobinsky_exact(58.0)
    ns_s58, r_s58, nT_s58 = staro58["n_s_exact"], staro58["r_exact"], staro58["n_T_exact"]

    return {
        "M0_SM_Null": {
            "desc": "LCDM + SM null baseline (zero BSM signal)",
            "vec": np.array([0.9665, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        },
        "M1_Staro_ThermScalar": {
            "desc": "Starobinsky R^2 (N=58) + 1 thermalized real scalar/Goldstone (T_dec > T_EW, dN_eff=0.027)",
            "vec": np.array([ns_s58, r_s58, nT_s58, 0.0, dneff_real_scalar_EW, 1.0, 0.0, 0.0, 0.0]),
        },
        "M2_Staro_ThermRHN_1": {
            "desc": "Starobinsky R^2 (N=58) + 1 thermalized Weyl RHN (T_dec > T_EW, dN_eff=0.047)",
            "vec": np.array([ns_s58, r_s58, nT_s58, 0.0, dneff_weyl_RHN_EW, 1.0, 0.0, 0.0, 0.0]),
        },
        "M3_Staro_ThermAxion_QCD": {
            "desc": "Starobinsky R^2 (N=58) + thermalized axion/ALP decoupling near g_*S=50 (dN_eff=0.074)",
            "vec": np.array([ns_s58, r_s58, nT_s58, 0.0, dneff_axion_QCD, 1.0, 0.0, 0.0, 0.0]),
        },
        "M4_Staro_3RHN_0141": {
            "desc": "Starobinsky R^2 (N=58) + 3 thermalized Weyl RHNs (T_dec > T_EW, dN_eff=0.141)",
            "vec": np.array([ns_s58, r_s58, nT_s58, 0.0, dneff_3Weyl_RHN_EW, 1.0, 0.0, 0.0, 0.0]),
        },
        "M5_FIMP_Stealth": {
            "desc": "Strictly out-of-equilibrium FIMP + weak EWPT (alpha < 0.06, dN_eff=0.003, low-scale r=0.0002)",
            "vec": np.array([0.9665, 0.0002, -0.000025, 0.0, 0.003, 1.01, 0.0005, 0.0, 0.0002]),
        },
        "M6_ThermalPortal_EWPT": {
            "desc": "Thermal scalar portal + strong EWPT (dN_eff=0.027, kappa_l=1.35, dsig_ZH=1.2%, XLZD+LISA visible)",
            "vec": np.array([0.9665, 0.0002, -0.000025, 0.0, dneff_real_scalar_EW, 1.35, 0.012, 0.15, 0.80]),
        },
    }


def interpolate_fisher(t: float, epoch_mats: dict, mask: np.ndarray) -> np.ndarray:
    """
    Piecewise-linear interpolation of the Fisher matrix F(t) across epoch years.
    Guarantees strict positive-definiteness for all t in [2028, 2048.5].
    """
    keys = ["E1_2028", "E2_2034", "E3_2041", "E4_2048p5"]
    years = [epoch_mats[k]["year"] for k in keys]
    if t <= years[0]:
        F = epoch_mats[keys[0]]["F"]
    elif t >= years[-1]:
        F = epoch_mats[keys[-1]]["F"]
    else:
        for i in range(len(years) - 1):
            if years[i] <= t <= years[i + 1]:
                w = (t - years[i]) / (years[i + 1] - years[i])
                F = (1.0 - w) * epoch_mats[keys[i]]["F"] + w * epoch_mats[keys[i + 1]]["F"]
                break
    return F[np.ix_(mask, mask)]


def separation_year(vec_a: np.ndarray, vec_b: np.ndarray, epoch_mats: dict,
                    mask: np.ndarray, target_sigma: float = 3.0) -> dict:
    """
    Find earliest year t in [2028, 2048.5] where sqrt(delta^T F(t) delta) >= target_sigma.
    Also returns SNR at E1, E2, E3, E4.
    """
    delta = (vec_a - vec_b)[mask]

    def snr(t):
        F = interpolate_fisher(t, epoch_mats, mask)
        chi2 = float(delta @ F @ delta)
        return math.sqrt(max(chi2, 0.0))

    snrs = {k: snr(epoch_mats[k]["year"]) for k in ["E1_2028", "E2_2034", "E3_2041", "E4_2048p5"]}

    if snr(2028.0) >= target_sigma:
        yr = 2028.0
        status = "BY_2028"
    elif snr(2048.5) < target_sigma:
        yr = None
        status = "POST_2050_STEALTH"
    else:
        yr = optimize.brentq(lambda t: snr(t) - target_sigma, 2028.0, 2048.5, xtol=1e-4)
        status = "RESOLVED_2028_2050"

    return {
        "year": None if yr is None else round(float(yr), 2),
        "status": status,
        "snr_at_epochs": {k: round(v, 3) for k, v in snrs.items()},
    }


def analyze_separation_and_stealth(epoch_mats: dict):
    branches = build_model_branches()

    mask_9 = np.ones(9, dtype=bool)
    mask_8_no_dneff = np.ones(9, dtype=bool)
    mask_8_no_dneff[IDX["dN_eff"]] = False

    # Diagonal comparison (check effect of non-diagonal correlations at E3/E4)
    def diag_epoch_mats():
        dm = {}
        for k, m in epoch_mats.items():
            F_d = np.diag(1.0 / (m["sigma"] ** 2))
            dm[k] = {"year": m["year"], "F": F_d}
        return dm

    epoch_mats_diag = diag_epoch_mats()

    # Key pairs comparing thermalized dN_eff hook vs Starobinsky base, null, and FIMP stealth
    pairs = [
        ("M0_SM_Null", "M1_Staro_ThermScalar"),
        ("M0_SM_Null", "M2_Staro_ThermRHN_1"),
        ("M0_SM_Null", "M3_Staro_ThermAxion_QCD"),
        ("M0_SM_Null", "M4_Staro_3RHN_0141"),
        ("M0_SM_Null", "M5_FIMP_Stealth"),
        ("M0_SM_Null", "M6_ThermalPortal_EWPT"),
        ("M1_Staro_ThermScalar", "M2_Staro_ThermRHN_1"),
        ("M1_Staro_ThermScalar", "M3_Staro_ThermAxion_QCD"),
        ("M1_Staro_ThermScalar", "M4_Staro_3RHN_0141"),
        ("M2_Staro_ThermRHN_1", "M4_Staro_3RHN_0141"),
        ("M5_FIMP_Stealth", "M6_ThermalPortal_EWPT"),
    ]

    # Also test pure dN_eff separation holding inflation fixed (identical n_s, r, n_T)
    staro58 = starobinsky_exact(58.0)
    pure_staro = np.array([staro58["n_s_exact"], staro58["r_exact"], staro58["n_T_exact"],
                           0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    pure_dneff_pairs = {
        "PureStaro_vs_ThermScalar_0027": (pure_staro, branches["M1_Staro_ThermScalar"]["vec"]),
        "PureStaro_vs_ThermRHN_0047": (pure_staro, branches["M2_Staro_ThermRHN_1"]["vec"]),
        "PureStaro_vs_ThermAxion_0074": (pure_staro, branches["M3_Staro_ThermAxion_QCD"]["vec"]),
        "PureStaro_vs_3RHN_0141": (pure_staro, branches["M4_Staro_3RHN_0141"]["vec"]),
        "PureStaro_vs_FIMP_0003": (pure_staro, np.array([staro58["n_s_exact"], staro58["r_exact"],
                                                         staro58["n_T_exact"], 0.0, 0.003, 1.0, 0.0, 0.0, 0.0])),
    }

    pair_results = {}
    for a, b in pairs:
        va, vb = branches[a]["vec"], branches[b]["vec"]
        r9_3 = separation_year(va, vb, epoch_mats, mask_9, 3.0)
        r8_3 = separation_year(va, vb, epoch_mats, mask_8_no_dneff, 3.0)
        r9_5 = separation_year(va, vb, epoch_mats, mask_9, 5.0)
        r8_5 = separation_year(va, vb, epoch_mats, mask_8_no_dneff, 5.0)
        r9_diag_3 = separation_year(va, vb, epoch_mats_diag, mask_9, 3.0)

        accel_3 = None
        if r9_3["year"] is not None and r8_3["year"] is not None:
            accel_3 = round(r8_3["year"] - r9_3["year"], 2)
        elif r9_3["year"] is not None and r8_3["year"] is None:
            accel_3 = "NEWLY_RESOLVED_BEFORE_2050"

        pair_results[f"{a}__vs__{b}"] = {
            "with_dNeff_3sigma": r9_3,
            "without_dNeff_3sigma": r8_3,
            "accel_years_3sigma": accel_3,
            "with_dNeff_5sigma": r9_5,
            "without_dNeff_5sigma": r8_5,
            "diagonal_with_dNeff_3sigma": r9_diag_3,
        }

    pure_dneff_results = {}
    for name, (va, vb) in pure_dneff_pairs.items():
        pure_dneff_results[name] = {
            "with_dNeff_3sigma": separation_year(va, vb, epoch_mats, mask_9, 3.0),
            "with_dNeff_5sigma": separation_year(va, vb, epoch_mats, mask_9, 5.0),
            "cond_with_dNeff_3sigma": separation_year(va, vb, epoch_mats_diag, mask_9, 3.0),
        }

    # Exact thermal dN_eff benchmarks
    thermal_benchmarks = {
        "real_scalar_EW_106.75": thermal_dNeff(106.75, g_X=1.0, is_fermion=False),
        "weyl_RHN_EW_106.75": thermal_dNeff(106.75, g_X=2.0, is_fermion=True),
        "axion_g50": thermal_dNeff(50.0, g_X=1.0, is_fermion=False),
        "dirac_or_2weyl_EW_106.75": thermal_dNeff(106.75, g_X=4.0, is_fermion=True),
        "3weyl_RHN_EW_106.75": thermal_dNeff(106.75, g_X=6.0, is_fermion=True),
    }

    # Pre-2050 Stealth Floor thresholds for Delta N_eff (marginalized vs conditional)
    stealth_floor = {}
    for k in ["E1_2028", "E2_2034", "E3_2041", "E4_2048p5"]:
        sm = epoch_mats[k]["sigma"][IDX["dN_eff"]]
        sc = epoch_mats[k]["sigma_cond"][IDX["dN_eff"]]
        stealth_floor[k] = {
            "sigma_dNeff_marginalized": float(sm),
            "sigma_dNeff_conditional": float(sc),
            "floor_3sigma_marg": float(3.0 * sm),
            "floor_5sigma_marg": float(5.0 * sm),
            "floor_3sigma_cond": float(3.0 * sc),
            "floor_5sigma_cond": float(5.0 * sc),
            "r_floor_3sigma_marg": float(3.0 * epoch_mats[k]["sigma"][IDX["r"]]),
            "sigma_SI_floor_3sigma_cm2": float(3.0 * epoch_mats[k]["sigma"][IDX["sigma_SI_e48"]] * 1e-48),
            "Omega_GW_floor_3sigma": float(3.0 * epoch_mats[k]["sigma"][IDX["Omega_GW_e11"]] * 1e-11),
        }

    # Fraction of the thermalized dN_eff in [0.027, 0.141] interval excluded at 3-sigma (marginalized)
    lo_t, hi_t = 0.027, 0.141
    excl_frac = {}
    for k in ["E1_2028", "E2_2034", "E3_2041", "E4_2048p5"]:
        f3 = stealth_floor[k]["floor_3sigma_marg"]
        f2 = 2.0 * stealth_floor[k]["sigma_dNeff_marginalized"]
        excl_frac[k] = {
            "excluded_fraction_3sigma": float(max(0.0, min(1.0, (hi_t - f3) / (hi_t - lo_t)))),
            "excluded_fraction_2sigma": float(max(0.0, min(1.0, (hi_t - f2) / (hi_t - lo_t)))),
        }

    return {
        "thermal_dNeff_benchmarks": thermal_benchmarks,
        "model_branches": {
            k: {"desc": v["desc"], "vec": [float(x) for x in v["vec"]]}
            for k, v in branches.items()
        },
        "pairwise_separations": pair_results,
        "pure_dNeff_hook_separations": pure_dneff_results,
        "stealth_floor_by_epoch": stealth_floor,
        "thermal_0027_0141_exclusion_fraction": excl_frac,
    }


def main():
    epoch_mats = build_epoch_matrices()
    staro_res = analyze_starobinsky()
    sep_res = analyze_separation_and_stealth(epoch_mats)

    # Serialize results cleanly
    results = {
        "metadata": {
            "track": "Wave 40 Track A7",
            "date": "2026-12-22",
            "observables": OBSERVABLES,
        },
        "epochs": {
            k: {
                "year": v["year"],
                "label": v["label"],
                "sigma_marginalized": [float(x) for x in v["sigma"]],
                "sigma_conditional": [float(x) for x in v["sigma_cond"]],
                "min_eig_R": v["min_eig_R"],
                "max_eig_R": v["max_eig_R"],
                "cond_R": v["cond_R"],
                "correlation_matrix_R": [[float(c) for c in row] for row in v["R"]],
            }
            for k, v in epoch_mats.items()
        },
        "starobinsky_and_tensors": staro_res,
        "separation_and_stealth": sep_res,
    }

    out_path = "/working_dir/c_93d315558ea954a4/roadmap_v3_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("=== SAVED:", out_path, "===")
    print("\n--- 1. EPOCH MATRIX DIAGNOSTICS ---")
    for k, v in results["epochs"].items():
        print(f"{k} ({v['label']}): min_eig(R)={v['min_eig_R']:.4f}, cond(R)={v['cond_R']:.2f}, "
              f"sig_marg(dNeff)={v['sigma_marginalized'][4]:.4f}, sig_cond(dNeff)={v['sigma_conditional'][4]:.4f}")

    print("\n--- 2. STAROBINSKY EXACT SLOW-ROLL & TENSIONS ---")
    for Nkey, p in staro_res["starobinsky_exact_grid"].items():
        print(f"{Nkey}: n_s_exact={p['n_s_exact']:.6f} (LO={p['n_s_leading']:.6f}, diff={p['delta_ns_exact_minus_lo']:+.6f}), "
              f"r_exact={p['r_exact']:.6f} (LO={p['r_leading']:.6f}), n_T={p['n_T_exact']:.6f}")
    print("\nTensions vs Datasets:")
    for dname, t in staro_res["tensions_vs_n_s_datasets"].items():
        print(f"  {dname} ({t['obs_mean']} +/- {t['obs_sigma']}): best N_*={t['best_N_in_50_62']:.2f}, "
              f"min_tension={t['min_tension_sigma']:.2f} sigma, range=[{t['tension_range_sigma'][0]:.2f}, {t['tension_range_sigma'][1]:.2f}] sigma")
        for Nkey in ["N=50", "N=55", "N=60", "N=62"]:
            r = t["grid"][Nkey]
            print(f"    {Nkey}: delta={r['delta_ns']:+.5f}, z={r['z_signed']:+.2f} sigma (p={r['p_two_sided']:.4g})")

    print(f"\nDataset shifts: P-ACT-LB - Planck18 = {staro_res['dataset_shifts_sigma']['P_ACT_LB_minus_Planck18_quadrature']:.2f} sigma, "
          f"SPT-3G+P - Planck18 = {staro_res['dataset_shifts_sigma']['SPT3G_Planck_minus_Planck18_quadrature']:.2f} sigma")

    print("\nTensor Detection Significance (r = 0.0030 - 0.0042):")
    for inst in ["SO_E1", "LiteBIRD_E2", "CMB_S4_E3", "LB_plus_S4", "CMB_HD_PICO_E4"]:
        ts = staro_res["tensor_detection_significance"][inst]
        vals = ", ".join(f"{k}: {v['snr_sigma']:.2f}s" for k, v in ts["by_r"].items())
        print(f"  {inst} (sig_r={ts['sigma_r']:.5f}): {vals}")

    print("\n--- 3. THERMAL dN_eff BENCHMARKS ---")
    for k, v in sep_res["thermal_dNeff_benchmarks"].items():
        print(f"  {k}: {v:.5f}")

    print("\n--- 4. PAIRWISE SEPARATION YEARS (3-sigma, with vs without dN_eff) ---")
    for pkey, pr in sep_res["pairwise_separations"].items():
        print(f"  {pkey}:")
        print(f"    3s: WITH dNeff={pr['with_dNeff_3sigma']['year']} ({pr['with_dNeff_3sigma']['status']}) | "
              f"NO dNeff={pr['without_dNeff_3sigma']['year']} ({pr['without_dNeff_3sigma']['status']}) | "
              f"accel={pr['accel_years_3sigma']}")
        print(f"    5s: WITH dNeff={pr['with_dNeff_5sigma']['year']} | NO dNeff={pr['without_dNeff_5sigma']['year']} | "
              f"diag_3s={pr['diagonal_with_dNeff_3sigma']['year']}")

    print("\n--- 5. PURE dN_eff HOOK (FIXED STAROBINSKY N*=58) ---")
    for pkey, pr in sep_res["pure_dNeff_hook_separations"].items():
        print(f"  {pkey}: 3s={pr['with_dNeff_3sigma']['year']} ({pr['with_dNeff_3sigma']['status']}), "
              f"E3_SNR={pr['with_dNeff_3sigma']['snr_at_epochs']['E3_2041']}, "
              f"E4_SNR={pr['with_dNeff_3sigma']['snr_at_epochs']['E4_2048p5']}, "
              f"5s={pr['with_dNeff_5sigma']['year']}")

    print("\n--- 6. PRE-2050 STEALTH FLOOR & THERMAL EXCLUSION ---")
    for k, sf in sep_res["stealth_floor_by_epoch"].items():
        ef = sep_res["thermal_0027_0141_exclusion_fraction"][k]
        print(f"  {k}: dNeff 3s floor marg={sf['floor_3sigma_marg']:.4f} (cond={sf['floor_3sigma_cond']:.4f}), "
              f"5s marg={sf['floor_5sigma_marg']:.4f} | "
              f"thermal [0.027,0.141] excl 2s={ef['excluded_fraction_2sigma']*100:.1f}%, 3s={ef['excluded_fraction_3sigma']*100:.1f}%")


if __name__ == "__main__":
    main()
