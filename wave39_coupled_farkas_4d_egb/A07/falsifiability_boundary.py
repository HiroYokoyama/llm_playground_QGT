#!/usr/bin/env python3
"""
Wave 39 Track A7: Pre-2050 Stealth Model Floor & Exact Falsifiability Boundary Theorem.
Computes multi-messenger detection reach (2028-2050), exact parameter-space falsification
fractions across 4 surviving non-thermal/stealth model classes, and the exact
Irreducible Pre-2050 Stealth Floor.

All calculations are self-contained (NumPy/SciPy only) with zero external network calls.
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy import integrate

OUT_DIR = Path("/working_dir/c_a6953142c5be2669")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Multi-Messenger Facility Sensitivity Table (2028-2050)
# ---------------------------------------------------------------------------
FACILITIES = {
    "CMB": {
        "Simons_Observatory_2028": {
            "epoch": 2028,
            "sigma_r": 2.0e-3,
            "sigma_ns": 0.0020,
            "observable": "r, n_s",
        },
        "LiteBIRD_2033": {
            "epoch": 2033,
            "sigma_r": 1.0e-3,
            "sigma_ns": 0.0030,
            "observable": "r, n_s (standalone)",
        },
        "CMB_S4_2041": {
            "epoch": 2041,
            "sigma_r": 5.0e-4,
            "sigma_ns": 0.0012,
            "observable": "r, n_s",
        },
        "CMB_HD_PICO_2050": {
            "epoch": 2050,
            "sigma_r": 1.0e-4,
            "sigma_ns": 0.0010,
            "observable": "r, n_s (delensing-limited)",
        },
    },
    "Direct_Detection": {
        "LZ_2024": {
            "epoch": 2024,
            "exposure_t_yr": 4.2,
            "sigma_SI_min_cm2": 2.2e-48,
            "m_chi_min_GeV": 40.0,
            "note": "90% CL minimum at ~40 GeV",
        },
        "XLZD_DARWIN_40tyr_2041": {
            "epoch": 2041,
            "exposure_t_yr": 40.0,
            "sigma_SI_min_cm2": 2.5e-49,
            "m_chi_min_GeV": 50.0,
            "note": "40 t-yr Xe neutrino fog boundary (benchmark)",
        },
        "XLZD_DARWIN_200tyr_2050": {
            "epoch": 2050,
            "exposure_t_yr": 200.0,
            "sigma_SI_min_cm2": 5.0e-50,
            "m_chi_min_GeV": 100.0,
            "note": "Pre-2050 asymptotic neutrino fog ceiling (~100 GeV)",
        },
    },
    "Sterile_Neutrino_Xray_WDM": {
        "XRISM_2035": {
            "epoch": 2035,
            "m_s_range_keV": [4.0, 24.0],
            "sin2_2theta_at_7keV": 3.0e-11,
            "sin2_2theta_at_10keV": 2.0e-11,
            "note": "Resolve microcalorimeter line search",
        },
        "Athena_2045": {
            "epoch": 2045,
            "m_s_range_keV": [3.0, 30.0],
            "sin2_2theta_at_7keV": 1.5e-12,
            "sin2_2theta_at_10keV": 1.0e-12,
            "note": "NewAthena/Athena X-IFU benchmark line search",
        },
        "Rubin_LSST_2035": {
            "epoch": 2035,
            "m_wdm_bound_keV": 7.0,
            "m_s_dw_equiv_keV": 3.9 * (7.0 ** (4.0 / 3.0)),
            "m_s_rp_cold_keV": 10.5,
            "note": "2-sigma subhalo / stellar-stream WDM thermal relic lower bound (~6.5-7.5 keV)",
        },
    },
    "Axion_Haloscopes": {
        "ADMX_2035": {
            "epoch": 2035,
            "m_a_min_ueV": 26.0,
            "m_a_max_ueV": 40.0,
            "coupling_reach": "DFSZ",
            "note": "Overlap with post-inflationary PQ window [26, 500] ueV",
        },
        "ADMX_MADMAX_2041": {
            "epoch": 2041,
            "m_a_min_ueV": 26.0,
            "m_a_max_ueV": 200.0,
            "coupling_reach": "KSVZ/DFSZ",
            "note": "ADMX (26-40) + MADMAX (40-200) baseline by 2041",
        },
        "ADMX_MADMAX_ALPHA_2050": {
            "epoch": 2050,
            "m_a_min_ueV": 26.0,
            "m_a_max_ueV": 400.0,
            "coupling_reach": "KSVZ/DFSZ",
            "note": "Full dielectric + plasma haloscope coverage up to 400 ueV; [400, 500] ueV gap",
        },
    },
    "Gravitational_Waves": {
        "LISA_2041": {
            "epoch": 2041,
            "f_band_Hz": [1.0e-4, 1.0e-1],
            "f_peak_Hz": 3.0e-3,
            "Omega_GW_h2_peak": 1.0e-12,
            "Omega_GW_h2_band_threshold": 1.0e-11,
            "M_PBH_window_g": [2.0e18, 2.0e23],
        },
        "BBO_2050": {
            "epoch": 2050,
            "f_band_Hz": [1.0e-2, 10.0],
            "f_peak_Hz": 0.3,
            "Omega_GW_h2_peak": 1.0e-17,
            "Omega_GW_h2_band_threshold": 1.0e-16,
            "M_PBH_window_g": [1.0e16, 1.0e22],
        },
    },
    "Colliders": {
        "HL_LHC_2041": {
            "epoch": 2041,
            "delta_sigma_ZH": 0.025,
            "delta_kappa_lambda": 0.50,
            "note": "3 ab^-1 combined ATLAS+CMS",
        },
        "FCC_ee_2050": {
            "epoch": 2050,
            "delta_sigma_ZH": 0.002,
            "delta_kappa_lambda_prompt_benchmark": 0.05,
            "delta_kappa_lambda_fcc_ee_plus_hllhc": 0.25,
            "note": "Prompt uses delta_kappa_lambda ~ 5% (canonically FCC-hh target; FCC-ee+HL-LHC ~20-30%)",
        },
    },
}

# Inverse-variance combined CMB sigma_r by epoch
def inv_var_sigma(sigmas):
    return float(1.0 / np.sqrt(np.sum(1.0 / np.asarray(sigmas, dtype=float) ** 2)))

CMB_EPOCHS = {
    2035: {
        "single_best_sigma_r": 1.0e-3,
        "combined_sigma_r": inv_var_sigma([2.0e-3, 1.0e-3]),
        "sigma_ns": 0.0018,
        "label": "SO + LiteBIRD",
    },
    2041: {
        "single_best_sigma_r": 5.0e-4,
        "combined_sigma_r": inv_var_sigma([2.0e-3, 1.0e-3, 5.0e-4]),
        "sigma_ns": 0.0012,
        "label": "SO + LiteBIRD + CMB-S4",
    },
    2050: {
        "single_best_sigma_r": 1.0e-4,
        "combined_sigma_r": inv_var_sigma([2.0e-3, 1.0e-3, 5.0e-4, 1.0e-4]),
        "sigma_ns": 0.0010,
        "label": "SO + LiteBIRD + CMB-S4 + CMB-HD/PICO",
    },
}

# ---------------------------------------------------------------------------
# 2. Physics Relations
# ---------------------------------------------------------------------------
def r_alpha_attractor(alpha, N_star=60.0):
    return 12.0 * alpha / (N_star ** 2)

def alpha_from_r(r, N_star=60.0):
    return r * (N_star ** 2) / 12.0

def ns_alpha_attractor(N_star=60.0):
    return 1.0 - 2.0 / N_star

def log_uniform_fraction_above(x_min, x_max, x_thresh):
    if x_thresh <= x_min:
        return 1.0
    if x_thresh >= x_max:
        return 0.0
    return float(np.log(x_max / x_thresh) / np.log(x_max / x_min))

def log_uniform_fraction_in_interval(x_min, x_max, a, b):
    lo = max(x_min, a)
    hi = min(x_max, b)
    if hi <= lo:
        return 0.0
    return float(np.log(hi / lo) / np.log(x_max / x_min))

# nuMSM sterile neutrino parameter curves (m_s in [2, 50] keV)
def sin2_2theta_current_xray(m_s):
    """Current combined X-ray upper bound (NuSTAR/XMM/Chandra/XRISM-early), smooth log-law."""
    # ~1e-10 at 7 keV, scaling roughly as (m_s / 7)^(-2.0) between 2 and 50 keV
    return np.clip(1.0e-10 * (m_s / 7.0) ** (-2.0), 1.0e-13, 1.0e-7)

def sin2_2theta_sf_min(m_s):
    """Shi-Fuller BBN lepton-asymmetry lower floor for Omega_s h^2 = 0.12."""
    # ~1.5e-12 at 7 keV, ~1.0e-12 at 10 keV, ~3e-13 at 25 keV
    return 1.5e-12 * (m_s / 7.0) ** (-1.0)

def sin2_2theta_xrism_2035(m_s):
    """XRISM Resolve 2035 sensitivity reach (m_s in [4, 24] keV)."""
    out = np.full_like(m_s, np.inf, dtype=float)
    mask = (m_s >= 4.0) & (m_s <= 24.0)
    out[mask] = 3.0e-11 * (m_s[mask] / 7.0) ** (-1.2)
    return out

def sin2_2theta_athena_2050(m_s):
    """Athena/NewAthena 2045-2050 sensitivity reach (m_s in [3, 30] keV)."""
    out = np.full_like(m_s, np.inf, dtype=float)
    mask = (m_s >= 3.0) & (m_s <= 30.0)
    out[mask] = 1.5e-12 * (m_s[mask] / 7.0) ** (-1.2)
    return out

def compute_nuMSM_falsified_fraction(epoch, include_lsst=True, m_s_min=2.0, m_s_max=50.0, n_grid=20000):
    """
    Exact numerical quadrature (trapezoidal in log m_s) of the fraction of the
    log-uniform viable (m_s, sin^2(2theta)) nuMSM band falsified by X-ray + LSST.
    """
    log_m = np.linspace(np.log(m_s_min), np.log(m_s_max), n_grid)
    m_s = np.exp(log_m)
    s_hi = sin2_2theta_current_xray(m_s)
    s_lo = np.minimum(sin2_2theta_sf_min(m_s), 0.99 * s_hi)
    log_width = np.log(s_hi / s_lo)
    total_area = np.trapezoid(log_width, log_m)

    if epoch <= 2035:
        s_xray = sin2_2theta_xrism_2035(m_s)
        lsst_cut = 10.5  # maximally cold RP lower bound from LSST m_WDM ~ 7 keV
    elif epoch <= 2041:
        s_xray = sin2_2theta_xrism_2035(m_s)
        lsst_cut = 10.5
    else:
        s_xray = sin2_2theta_athena_2050(m_s)
        lsst_cut = 12.0  # LSST + strong lensing / 21cm combined by 2050

    fals_height = np.zeros_like(m_s)
    for i in range(n_grid):
        if include_lsst and m_s[i] < lsst_cut:
            fals_height[i] = log_width[i]
        else:
            lim = s_xray[i]
            if lim <= s_lo[i]:
                fals_height[i] = log_width[i]
            elif lim < s_hi[i]:
                fals_height[i] = np.log(s_hi[i] / lim)
            else:
                fals_height[i] = 0.0

    fals_area = np.trapezoid(fals_height, log_m)
    # Also compute X-ray only (no LSST)
    fals_xray_height = np.where(
        s_xray <= s_lo,
        log_width,
        np.where(s_xray < s_hi, np.log(s_hi / np.minimum(s_xray, s_hi)), 0.0),
    )
    fals_xray_area = np.trapezoid(fals_xray_height, log_m)

    return {
        "total_falsified_fraction": float(fals_area / total_area),
        "xray_only_falsified_fraction": float(fals_xray_area / total_area),
        "lsst_rp_mass_cut_keV": float(lsst_cut),
        "surviving_gap_10keV": {
            "sf_min": float(sin2_2theta_sf_min(np.array([10.0]))[0]),
            "xray_limit": float(
                (sin2_2theta_xrism_2035 if epoch <= 2041 else sin2_2theta_athena_2050)(
                    np.array([10.0])
                )[0]
            ),
            "current_xray": float(sin2_2theta_current_xray(np.array([10.0]))[0]),
        },
    }

# ---------------------------------------------------------------------------
# 3. PBH -> SIGW peak frequency mapping
# ---------------------------------------------------------------------------
def f_gw_from_M_pbh_g(M_g):
    """Peak SIGW frequency [Hz] corresponding to horizon mass M_PBH [g]."""
    # Standard RD horizon-mass relation: M_H = 1e20 g -> f ~ 0.03 Hz
    return 0.03 * (M_g / 1.0e20) ** (-0.5)

def M_pbh_g_from_f_gw(f_hz):
    return 1.0e20 * (0.03 / f_hz) ** 2

def pbh_gw_coverage(M_min=1.0e17, M_max=1.0e22):
    """
    Fraction of asteroid-mass PBH window [1e17, 1e22] g (log-uniform) whose peak SIGW
    falls inside LISA ([1e-4, 1e-1] Hz) or LISA+BBO ([1e-4, 10] Hz) frequency bands,
    assuming standard Gaussian USR peak (Omega_SIGW h^2 ~ 1e-9 to 1e-8 for f_PBH = 1).
    """
    f_hi = f_gw_from_M_pbh_g(M_min)
    f_lo = f_gw_from_M_pbh_g(M_max)
    # LISA band
    M_lisa_lo = M_pbh_g_from_f_gw(1.0e-1)
    M_lisa_hi = M_pbh_g_from_f_gw(1.0e-4)
    frac_lisa = log_uniform_fraction_in_interval(M_min, M_max, M_lisa_lo, M_lisa_hi)
    # BBO band
    M_bbo_lo = M_pbh_g_from_f_gw(10.0)
    M_bbo_hi = M_pbh_g_from_f_gw(1.0e-2)
    frac_bbo = log_uniform_fraction_in_interval(M_min, M_max, M_bbo_lo, M_bbo_hi)
    # LISA + BBO union
    frac_union = log_uniform_fraction_in_interval(M_min, M_max, M_bbo_lo, M_lisa_hi)
    return {
        "M_PBH_window_g": [M_min, M_max],
        "f_GW_window_Hz": [float(f_lo), float(f_hi)],
        "M_lisa_g": [float(M_lisa_lo), float(M_lisa_hi)],
        "M_bbo_g": [float(M_bbo_lo), float(M_bbo_hi)],
        "frac_in_LISA_band": float(frac_lisa),
        "frac_in_BBO_band": float(frac_bbo),
        "frac_in_LISA_plus_BBO": float(frac_union),
    }

# ---------------------------------------------------------------------------
# 4. Compute All 4 Model Classes Across Epochs (2035, 2041, 2050)
# ---------------------------------------------------------------------------
def main():
    N_STAR = 60.0
    ALPHA_MIN, ALPHA_MAX = 1.0e-3, 10.0
    W38_ALPHA_MIN, W38_ALPHA_MAX = 0.03, 0.10

    # Sanity check W38-A10 numbers
    w38_r_min = r_alpha_attractor(W38_ALPHA_MIN, N_STAR)
    w38_r_max = r_alpha_attractor(W38_ALPHA_MAX, N_STAR)
    w38_ns = ns_alpha_attractor(N_STAR)
    staro_r_60 = r_alpha_attractor(1.0, 60.0)
    staro_r_55 = r_alpha_attractor(1.0, 55.0)
    staro_r_50 = r_alpha_attractor(1.0, 50.0)

    # FIMP cross-section vs neutrino fog
    fimp_sigma_SI = 8.65e-65
    fog_40tyr = 2.5e-49
    fog_200tyr = 5.0e-50
    fimp_gap_orders_2041 = float(np.log10(fog_40tyr / fimp_sigma_SI))
    fimp_gap_orders_2050 = float(np.log10(fog_200tyr / fimp_sigma_SI))

    # Non-minimal coupling collider effect
    v_ew = 246.22  # GeV
    M_Pl_red = 2.435e18  # GeV
    xi_H_bench = 10.0
    delta_sigma_ZH_xiH = float((xi_H_bench * v_ew / M_Pl_red) ** 2)

    results = {
        "metadata": {
            "track": "Wave 39 Track A7",
            "date": "2026-12-22",
            "N_star_benchmark": N_STAR,
            "alpha_prior": f"log-uniform [{ALPHA_MIN}, {ALPHA_MAX}]",
            "w38_a10_stealth_box": {
                "alpha_range": [W38_ALPHA_MIN, W38_ALPHA_MAX],
                "r_range_N60": [w38_r_min, w38_r_max],
                "ns_N60": w38_ns,
                "sigma_at_LiteBIRD_1e-3": [w38_r_min / 1e-3, w38_r_max / 1e-3],
                "sigma_at_CMBS4_5e-4": [w38_r_min / 5e-4, w38_r_max / 5e-4],
                "sigma_at_CMBHD_PICO_1e-4": [w38_r_min / 1e-4, w38_r_max / 1e-4],
                "fimp_sigma_SI_cm2": fimp_sigma_SI,
                "fimp_gap_below_40tyr_fog_dex": fimp_gap_orders_2041,
                "fimp_gap_below_200tyr_fog_dex": fimp_gap_orders_2050,
                "delta_sigma_ZH_xiH10": delta_sigma_ZH_xiH,
            },
            "starobinsky_r_range_N50_60": [staro_r_60, staro_r_55, staro_r_50],
        },
        "facilities": FACILITIES,
        "cmb_epochs": CMB_EPOCHS,
        "models": {},
        "stealth_floor_theorem": {},
    }

    # --- Class 1: alpha-attractor + xi_H + FIMP ---
    c1 = {}
    for yr, info in CMB_EPOCHS.items():
        c1[str(yr)] = {}
        for mode_key in ["single_best_sigma_r", "combined_sigma_r"]:
            sig = info[mode_key]
            sub = {}
            for n_sig in [2, 3, 5]:
                r_lim = n_sig * sig
                a_lim = alpha_from_r(r_lim, N_STAR)
                frac_full = log_uniform_fraction_above(ALPHA_MIN, ALPHA_MAX, a_lim)
                frac_w38 = log_uniform_fraction_above(W38_ALPHA_MIN, W38_ALPHA_MAX, a_lim)
                sub[f"{n_sig}sigma"] = {
                    "r_threshold": float(r_lim),
                    "alpha_threshold_N60": float(a_lim),
                    "falsified_frac_alpha_1e-3_to_10": float(frac_full),
                    "stealth_frac_alpha_1e-3_to_10": float(1.0 - frac_full),
                    "falsified_frac_W38_box_0.03_to_0.10": float(frac_w38),
                }
            c1[str(yr)][mode_key] = sub
    results["models"]["1_alpha_attractor_xiH_FIMP"] = c1

    # --- Class 2: alpha-attractor + xi_H + nuMSM keV sterile nu ---
    c2 = {}
    for yr, info in CMB_EPOCHS.items():
        nu_res = compute_nuMSM_falsified_fraction(yr, include_lsst=True)
        sig_single = info["single_best_sigma_r"]
        sig_comb = info["combined_sigma_r"]
        r_2s_single = 2.0 * sig_single
        r_2s_comb = 2.0 * sig_comb
        r_5s_single = 5.0 * sig_single
        f_cmb_2s_single = log_uniform_fraction_above(ALPHA_MIN, ALPHA_MAX, alpha_from_r(r_2s_single, N_STAR))
        f_cmb_2s_comb = log_uniform_fraction_above(ALPHA_MIN, ALPHA_MAX, alpha_from_r(r_2s_comb, N_STAR))
        f_cmb_5s_single = log_uniform_fraction_above(ALPHA_MIN, ALPHA_MAX, alpha_from_r(r_5s_single, N_STAR))
        f_nu = nu_res["total_falsified_fraction"]
        f_nu_xray = nu_res["xray_only_falsified_fraction"]
        c2[str(yr)] = {
            "nuMSM_sector": nu_res,
            "joint_2sigma_single_CMB": float(1.0 - (1.0 - f_cmb_2s_single) * (1.0 - f_nu)),
            "joint_2sigma_combined_CMB": float(1.0 - (1.0 - f_cmb_2s_comb) * (1.0 - f_nu)),
            "joint_5sigma_single_CMB": float(1.0 - (1.0 - f_cmb_5s_single) * (1.0 - f_nu)),
            "joint_2sigma_single_CMB_xray_only": float(1.0 - (1.0 - f_cmb_2s_single) * (1.0 - f_nu_xray)),
            "stealth_2sigma_single_CMB": float((1.0 - f_cmb_2s_single) * (1.0 - f_nu)),
            "stealth_2sigma_combined_CMB": float((1.0 - f_cmb_2s_comb) * (1.0 - f_nu)),
        }
    results["models"]["2_alpha_attractor_xiH_nuMSM"] = c2

    # --- Class 3: Starobinsky + Post-inf PQ Axion + Stabilizer ---
    # Post-inflationary PQ axion window: m_a in [26, 500] ueV (log-uniform)
    AX_MIN, AX_MAX = 26.0, 500.0
    ax_ranges = {
        2035: (26.0, 40.0),   # ADMX overlap
        2041: (26.0, 200.0),  # ADMX + MADMAX phase 1
        2050: (26.0, 400.0),  # ADMX + MADMAX + ALPHA
    }
    c3 = {}
    for yr, info in CMB_EPOCHS.items():
        sig = info["single_best_sigma_r"]
        sig_comb = info["combined_sigma_r"]
        snr_min = staro_r_60 / sig
        snr_max = staro_r_50 / sig
        snr_comb_min = staro_r_60 / sig_comb
        lo, hi = ax_ranges[yr]
        f_ax = log_uniform_fraction_in_interval(AX_MIN, AX_MAX, lo, hi)
        c3[str(yr)] = {
            "starobinsky_snr_single_N60_to_N50": [float(snr_min), float(snr_max)],
            "starobinsky_snr_combined_N60": float(snr_comb_min),
            "total_model_detected_2sigma": True,
            "total_model_detected_5sigma": bool(snr_min >= 5.0),
            "axion_window_covered_ueV": [lo, hi],
            "axion_sector_falsified_frac": float(f_ax),
            "axion_sector_stealth_frac": float(1.0 - f_ax),
            "axion_uncovered_tail_ueV": [hi, AX_MAX],
        }
    results["models"]["3_Starobinsky_PostInf_PQ_Axion_Stabilizer"] = c3

    # --- Class 4: Starobinsky + PBH + Stabilizer ---
    pbh_cov = pbh_gw_coverage(1.0e17, 1.0e22)
    c4 = {}
    for yr, info in CMB_EPOCHS.items():
        sig = info["single_best_sigma_r"]
        snr_min = staro_r_60 / sig
        if yr == 2035:
            gw_frac = 0.0  # LISA just launching / first data
            gw_note = "Pre-LISA science operations"
        elif yr == 2041:
            gw_frac = pbh_cov["frac_in_LISA_band"]
            gw_note = "LISA full science band [1e-4, 1e-1] Hz (Gaussian USR PBH)"
        else:
            gw_frac = pbh_cov["frac_in_LISA_plus_BBO"]
            gw_note = "LISA + BBO band [1e-4, 10] Hz (Gaussian USR PBH)"
        c4[str(yr)] = {
            "starobinsky_snr_single_N60": float(snr_min),
            "total_model_detected_2sigma": True,
            "total_model_detected_5sigma": bool(snr_min >= 5.0),
            "pbh_gw_coverage_note": gw_note,
            "pbh_sector_falsified_frac_Gaussian_USR": float(gw_frac),
            "pbh_sector_stealth_frac_Gaussian_USR": float(1.0 - gw_frac),
        }
    c4["pbh_mass_frequency_mapping"] = pbh_cov
    results["models"]["4_Starobinsky_PBH_Stabilizer"] = c4

    # --- 5. Exact Irreducible Pre-2050 Stealth Floor Theorem ---
    sig_r_2050_single = CMB_EPOCHS[2050]["single_best_sigma_r"]
    sig_r_2050_comb = CMB_EPOCHS[2050]["combined_sigma_r"]
    results["stealth_floor_theorem"] = {
        "r_tensor_to_scalar": {
            "2sigma_single_CMB_HD_PICO": float(2.0 * sig_r_2050_single),
            "3sigma_single_CMB_HD_PICO": float(3.0 * sig_r_2050_single),
            "5sigma_single_CMB_HD_PICO": float(5.0 * sig_r_2050_single),
            "2sigma_combined_all_CMB": float(2.0 * sig_r_2050_comb),
            "5sigma_combined_all_CMB": float(5.0 * sig_r_2050_comb),
            "alpha_upper_bound_2sigma_N60": float(alpha_from_r(2.0 * sig_r_2050_single, N_STAR)),
            "alpha_upper_bound_5sigma_N60": float(alpha_from_r(5.0 * sig_r_2050_single, N_STAR)),
            "formula": "r < n_sigma * sigma_r^eff(2050); alpha < (N_*^2 / 12) * r",
        },
        "sigma_SI_direct_detection_cm2": {
            "40tyr_neutrino_fog_2041": fog_40tyr,
            "200tyr_asymptotic_fog_2050": fog_200tyr,
            "benchmark_FIMP": fimp_sigma_SI,
            "note": "Hard irreducible floor set by solar/atmospheric neutrino fog at m_chi ~ 50-100 GeV",
        },
        "sin2_2theta_sterile_neutrino": {
            "at_7keV_Athena_2050": 1.5e-12,
            "at_10keV_Athena_2050": 1.0e-12,
            "at_20keV_Athena_2050": float(sin2_2theta_athena_2050(np.array([20.0]))[0]),
            "above_30keV_unprobed": "Outside optimal Athena X-IFU band",
            "note": "Must lie above Shi-Fuller BBN lower bound ~1.5e-12*(m_s/7 keV)^(-1)",
        },
        "delta_sigma_ZH_collider": {
            "FCC_ee_1sigma": 0.002,
            "FCC_ee_2sigma_exclusion": 0.004,
            "FCC_ee_5sigma_discovery": 0.010,
            "kappa_lambda_prompt_benchmark_1sigma": 0.05,
            "kappa_lambda_fcc_ee_hllhc_1sigma": 0.25,
            "xiH10_effective_delta_sigma_ZH": delta_sigma_ZH_xiH,
        },
        "Omega_GW_h2": {
            "LISA_band_1e-4_to_1e-1_Hz_2041": 1.0e-11,
            "LISA_peak_3mHz_2041": 1.0e-12,
            "BBO_band_1e-2_to_10_Hz_2050": 1.0e-16,
            "BBO_peak_0.3Hz_2050": 1.0e-17,
            "note": "Signals below these thresholds (or outside [1e-4, 10] Hz) are undetectable pre-2050",
        },
        "m_a_post_inf_axion_ueV": {
            "uncovered_high_mass_window_2050": [400.0, 500.0],
            "note": "Assumes DFSZ/KSVZ coupling; accidental E/N ~ 1.92 anomaly cancellation lowers reach further",
        },
    }

    # Save JSON
    out_json = OUT_DIR / "falsifiability_boundary_2050.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print dense summary to stdout
    print("=== SAVED:", out_json)
    print(f"W38-A10 alpha in [0.03, 0.10], N_*=60 -> r = [{w38_r_min:.3e}, {w38_r_max:.3e}], n_s = {w38_ns:.4f}")
    print(f"  LiteBIRD (1e-3): {w38_r_min/1e-3:.3f} - {w38_r_max/1e-3:.3f} sigma")
    print(f"  CMB-S4 (5e-4):   {w38_r_min/5e-4:.3f} - {w38_r_max/5e-4:.3f} sigma")
    print(f"  CMB-HD/PICO (1e-4): {w38_r_min/1e-4:.3f} - {w38_r_max/1e-4:.3f} sigma")
    print(f"  FIMP gap below 40 t-yr fog: {fimp_gap_orders_2041:.2f} dex | below 200 t-yr fog: {fimp_gap_orders_2050:.2f} dex")
    print(f"  xi_H=10 delta_sigma_ZH ~ {delta_sigma_ZH_xiH:.2e}")
    print(f"Starobinsky r (N*=60,55,50): {staro_r_60:.4e}, {staro_r_55:.4e}, {staro_r_50:.4e}")
    print("\n--- CMB Combined sigma_r ---")
    for yr, info in CMB_EPOCHS.items():
        print(f"  {yr} ({info['label']}): single={info['single_best_sigma_r']:.2e}, combined={info['combined_sigma_r']:.2e}, sigma_ns={info['sigma_ns']:.4f}")
    print("\n--- Class 1: alpha-attractor + xi_H + FIMP (alpha in [1e-3, 10] log-uniform) ---")
    for yr in ["2035", "2041", "2050"]:
        s2 = c1[yr]["single_best_sigma_r"]["2sigma"]
        s5 = c1[yr]["single_best_sigma_r"]["5sigma"]
        c2s = c1[yr]["combined_sigma_r"]["2sigma"]
        print(f"  {yr}: 2sig(single)={s2['falsified_frac_alpha_1e-3_to_10']*100:.2f}% (a_lim={s2['alpha_threshold_N60']:.4f}), "
              f"2sig(comb)={c2s['falsified_frac_alpha_1e-3_to_10']*100:.2f}% (a_lim={c2s['alpha_threshold_N60']:.4f}), "
              f"5sig(single)={s5['falsified_frac_alpha_1e-3_to_10']*100:.2f}% (a_lim={s5['alpha_threshold_N60']:.4f}) | "
              f"W38 box 2sig={s2['falsified_frac_W38_box_0.03_to_0.10']*100:.1f}%")
    print("\n--- Class 2: alpha-attractor + xi_H + nuMSM keV sterile nu ---")
    for yr in ["2035", "2041", "2050"]:
        d = c2[yr]
        print(f"  {yr}: DM(X-ray+LSST)={d['nuMSM_sector']['total_falsified_fraction']*100:.2f}% "
              f"(X-ray only={d['nuMSM_sector']['xray_only_falsified_fraction']*100:.2f}%), "
              f"Joint 2sig(single)={d['joint_2sigma_single_CMB']*100:.2f}%, "
              f"Joint 2sig(comb)={d['joint_2sigma_combined_CMB']*100:.2f}%, "
              f"Stealth(single)={d['stealth_2sigma_single_CMB']*100:.2f}%")
    print("\n--- Class 3: Starobinsky + Post-inf PQ Axion + Stabilizer ---")
    for yr in ["2035", "2041", "2050"]:
        d = c3[yr]
        print(f"  {yr}: Staro SNR={d['starobinsky_snr_single_N60_to_N50'][0]:.2f}-{d['starobinsky_snr_single_N60_to_N50'][1]:.2f}sig, "
              f"Axion [{d['axion_window_covered_ueV'][0]:.0f},{d['axion_window_covered_ueV'][1]:.0f}] ueV -> "
              f"{d['axion_sector_falsified_frac']*100:.2f}% (stealth={d['axion_sector_stealth_frac']*100:.2f}%)")
    print("\n--- Class 4: Starobinsky + PBH + Stabilizer ---")
    print(f"  PBH window [1e17, 1e22] g -> f_GW [{pbh_cov['f_GW_window_Hz'][0]:.4f}, {pbh_cov['f_GW_window_Hz'][1]:.4f}] Hz")
    print(f"  LISA mass range: [{pbh_cov['M_lisa_g'][0]:.2e}, {pbh_cov['M_lisa_g'][1]:.2e}] g -> {pbh_cov['frac_in_LISA_band']*100:.2f}%")
    print(f"  BBO mass range:  [{pbh_cov['M_bbo_g'][0]:.2e}, {pbh_cov['M_bbo_g'][1]:.2e}] g -> {pbh_cov['frac_in_BBO_band']*100:.2f}%")
    print(f"  LISA+BBO union:  {pbh_cov['frac_in_LISA_plus_BBO']*100:.2f}%")
    for yr in ["2035", "2041", "2050"]:
        d = c4[yr]
        print(f"  {yr}: Staro SNR={d['starobinsky_snr_single_N60']:.2f}sig, PBH GW={d['pbh_sector_falsified_frac_Gaussian_USR']*100:.2f}%")

if __name__ == "__main__":
    main()
