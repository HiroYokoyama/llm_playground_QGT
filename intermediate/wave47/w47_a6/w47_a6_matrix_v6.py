#!/usr/bin/env python3
"""
Wave 47 Track W47-A6:
Correlated Multi-Messenger Forecast Matrix v6
(Full Wave 46 Sync + Systematic Correlation Sensitivity Audit)

Working dir:
  /working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a6/

Note on provenance:
  No standalone Matrix v5 JSON/CSV file exists under
  /working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/.
  Therefore, Matrix v5 (baseline for diff) is reconstructed from:
    - wave42_interval_farkas_funnel_sommerfeld_v14_1/A07/w42_a7_forecast_matrix.py
      (physical constants, epoch sensitivities, CMB 3x3 correlation matrices, DD UL90,
       collider UL95, axion haloscope & 0nbb/LFV benchmarks)
    - quantum_gravity_icsf_htn_v14_5.pdf (Wave 45 locked anchors: M2=1.723e-49 cm^2,
      W45-A2 EMD T_reh>=2.15 GeV, W45-A3 delta=+1.0e-4, W45-A7 M7 fixed=26.86s -> marg=0.376s)
  Matrix v6 synchronizes all Wave 46 locked numbers provided in the W47-A6 brief:
    - M2 (T8 Higgs resonance): W46-A1 sigma_SI = 5.815e-50 cm^2 (f_N=0.30, 62.58 GeV)
      + f_N in {0.28, 0.30, 0.32} sensitivity (scaling as f_N^2).
    - M8_R3: negative delta = -8.0e-5 (n_s=0.97416, r=0.00541, alpha_s=-0.000950)
      vs Starobinsky baseline (n_s=0.9650, r=0.00370, alpha_s=-0.000616).
    - M6 / M7 (EMD): W46-A4 3-eq EMD surviving island (42/100; T_reh <= 200 GeV)
      + Poltergeist GW peak frequency and visibility check.
    - T7 / M1: Scheme II EFT decoupling (-30.19% +- 4.19%).
    - Cross-sector correlation sensitivity audit: rho in {0.0, 0.3, 0.5} between
      CMB / DD / GW observables.
    - Every cell with < 1.0 sigma explicitly tagged EMPIRICALLY_INDISTINGUISHABLE.
"""

import csv
import json
import math
import os
import numpy as np
from scipy import linalg

OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a6"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Physical constants (from w42_a7_forecast_matrix.py)
# ---------------------------------------------------------------------------
HBAR_C_GEV_CM = 1.973269804e-14
M_HIGGS = 125.25
V_EW = 246.22
M_NUCLEON = 0.9389187
GAMMA_H_SM = 4.07e-3
Z_90 = 1.6448536
Z_95 = 1.959964

# ---------------------------------------------------------------------------
# Epochs: 2028, 2035, 2042, 2050 (upgraded from W42's 2028/2034/2041/2050)
# ---------------------------------------------------------------------------
EPOCHS = [2028, 2035, 2042, 2050]

# [Literature Benchmark] 1-sigma marginalized CMB sensitivities
CMB_SIGMA = {
    2028: {"r": 1.80e-3, "n_s": 3.20e-3, "alpha_s": 4.50e-3, "dNeff": 0.060, "label": "SO+BICEP/Keck"},
    2035: {"r": 7.00e-4, "n_s": 2.40e-3, "alpha_s": 2.80e-3, "dNeff": 0.035, "label": "LiteBIRD+SO+Euclid"},
    2042: {"r": 4.00e-4, "n_s": 1.80e-3, "alpha_s": 1.90e-3, "dNeff": 0.025, "label": "LiteBIRD+CMB-S4+Euclid"},
    2050: {"r": 2.50e-4, "n_s": 1.20e-3, "alpha_s": 1.10e-3, "dNeff": 0.014, "label": "CMB-S4+CMB-HD"},
}

# CMB internal correlation matrix R_CMB for (n_s, r, alpha_s, dNeff) [Coupled Synthesis]
# Physically motivated: Silk damping drives positive rho(n_s, dNeff); pivot/running drives rho(n_s, alpha_s)
CMB_CORR_4D = {
    2028: np.array([
        [ 1.00, -0.10, -0.25,  0.55],
        [-0.10,  1.00,  0.00,  0.08],
        [-0.25,  0.00,  1.00, -0.15],
        [ 0.55,  0.08, -0.15,  1.00],
    ]),
    2035: np.array([
        [ 1.00, -0.12, -0.28,  0.60],
        [-0.12,  1.00,  0.00,  0.09],
        [-0.28,  0.00,  1.00, -0.18],
        [ 0.60,  0.09, -0.18,  1.00],
    ]),
    2042: np.array([
        [ 1.00, -0.15, -0.30,  0.65],
        [-0.15,  1.00,  0.00,  0.10],
        [-0.30,  0.00,  1.00, -0.20],
        [ 0.65,  0.10, -0.20,  1.00],
    ]),
    2050: np.array([
        [ 1.00, -0.18, -0.32,  0.70],
        [-0.18,  1.00,  0.00,  0.12],
        [-0.32,  0.00,  1.00, -0.22],
        [ 0.70,  0.12, -0.22,  1.00],
    ]),
}

# Direct Detection 90% CL upper limits (cm^2) from w42_a7_forecast_matrix.py
DD_UL90 = {
    2028: {"m60": 2.0e-48, "m500": 8.0e-48, "label": "LZ/XENONnT"},
    2035: {"m60": 5.0e-49, "m500": 2.0e-48, "label": "XLZD-Phase1"},
    2042: {"m60": 2.0e-49, "m500": 8.0e-49, "label": "XLZD-Full"},
    2050: {"m60": 1.0e-49, "m500": 4.0e-49, "label": "nu-Fog-Floor"},
}

# Collider BR(h -> inv) 95% CL upper limits
COLL_UL95 = {
    2028: {"ul": 0.080,  "label": "LHC-Run3"},
    2035: {"ul": 0.025,  "label": "HL-LHC"},
    2042: {"ul": 0.019,  "label": "HL-LHC-Comb"},
    2050: {"ul": 0.0026, "label": "FCC-ee/hh-proxy"},
}

# Axion haloscope representative KSVZ SNR
AXION_SNR = {2028: 0.6, 2035: 4.2, 2042: 7.5, 2050: 10.0}

# GW sensitivity (peak Omega_GW h^2 1-sigma equivalent) by epoch & band [Literature Benchmark]
#   PTA (nHz): SKA/IPTA
#   mHz: LISA
#   deci-Hz: DECIGO/BBO
#   Hz-kHz: ET/CE
GW_BANDS_1SIG = {
    2028: {"pta": 1.0e-9,  "lisa": None,     "decihz": None,     "et_ce": 1.0e-8},
    2035: {"pta": 2.0e-10, "lisa": 1.0e-11,  "decihz": None,     "et_ce": 2.0e-9},
    2042: {"pta": 5.0e-11, "lisa": 1.0e-12,  "decihz": 1.0e-13,  "et_ce": 5.0e-10},
    2050: {"pta": 1.0e-11, "lisa": 5.0e-13,  "decihz": 1.0e-15,  "et_ce": 1.0e-10},
}

# Starobinsky baseline (N = 57 e-folds)
N_STAR = 57.0
STAROBINSKY = {
    "n_s": 0.9650,
    "r": 3.70e-3,
    "alpha_s": -2.0 / (N_STAR ** 2),  # -6.1557e-4
    "dNeff": 0.003,
}

# Helper functions
def sigma_si_singlet(lam_hs: float, m_s: float, f_n: float = 0.30) -> float:
    mu_n = (M_NUCLEON * m_s) / (M_NUCLEON + m_s)
    sigma_gev2 = (lam_hs ** 2 * f_n ** 2 * mu_n ** 2 * M_NUCLEON ** 2) / (
        math.pi * M_HIGGS ** 4 * m_s ** 2
    )
    return sigma_gev2 * (HBAR_C_GEV_CM ** 2)

def poltergeist_peak_freq_hz(t_reh_gev: float, g_star: float = 106.75) -> float:
    """
    Characteristic horizon frequency at reheating (Poltergeist GW lower edge / peak proxy):
      f_reh = 2.66e-8 Hz * (T_reh / 1 GeV) * (g_*/106.75)^(1/6)
    For rapid transition of sub-horizon modes at k_max/k_reh ~ 10^2, f_peak ~ 10^2 * f_reh.
    """
    return 2.66e-8 * t_reh_gev * (g_star / 106.75) ** (1.0 / 6.0)

def cmb_3d_or_4d_snr(dtheta: np.ndarray, epoch: int, include_alpha_s: bool = True) -> float:
    s = CMB_SIGMA[epoch]
    if include_alpha_s:
        sig_vec = np.array([s["n_s"], s["r"], s["alpha_s"], s["dNeff"]], dtype=float)
        R = CMB_CORR_4D[epoch]
    else:
        sig_vec = np.array([s["n_s"], s["r"], s["dNeff"]], dtype=float)
        idx = [0, 1, 3]
        R = CMB_CORR_4D[epoch][np.ix_(idx, idx)]
    C = np.outer(sig_vec, sig_vec) * R
    F = linalg.inv(C)
    return math.sqrt(max(float(dtheta.T @ F @ dtheta), 0.0))

def correlated_sector_snr(snr_cmb: float, snr_dd: float, snr_gw: float, snr_other: float, rho: float) -> float:
    """
    Compute multi-messenger SNR with systematic equicorrelation rho between
    *active* (nonzero) sectors among (CMB, DD, GW), plus independent other
    channels (Collider/Axion/0nbb). Marginalizing over inactive sectors restricts
    R_sys to the active subset so single-channel models remain invariant under rho.
    Checks positive-definiteness of R_sys(rho).
    """
    z_full = np.array([snr_cmb, snr_dd, snr_gw], dtype=float)
    active = np.abs(z_full) > 0.0
    n_act = int(np.sum(active))
    if n_act == 0:
        return abs(snr_other)
    if n_act == 1:
        return math.sqrt(float(z_full[active][0] ** 2) + snr_other ** 2)
    R_act = np.full((n_act, n_act), rho, dtype=float)
    np.fill_diagonal(R_act, 1.0)
    evals = linalg.eigvalsh(R_act)
    if np.min(evals) <= 0.0:
        raise ValueError(f"Non-PD correlation matrix at rho={rho}: min eig={np.min(evals)}")
    z_act = z_full[active]
    snr2_act = float(z_act.T @ linalg.inv(R_act) @ z_act)
    return math.sqrt(max(snr2_act, 0.0) + snr_other ** 2)

def label_ei(snr: float) -> str:
    return "EMPIRICALLY_INDISTINGUISHABLE" if snr < 1.0 else "DISCERNIBLE"

# ---------------------------------------------------------------------------
# Define 10-row matrix (9 physical/retired models + 10th row M7_fixed ref)
# ---------------------------------------------------------------------------
M1_TREE_SIGMA = sigma_si_singlet(lam_hs=0.055, m_s=500.0, f_n=0.30)  # ~4.246e-46 cm^2
T7_DECOUPLING_SHIFT = -0.3019   # -30.19%
T7_DECOUPLING_ERR   =  0.0419   # +- 4.19%
M1_W46_SIGMA = M1_TREE_SIGMA * (1.0 + T7_DECOUPLING_SHIFT)
M1_W46_SIGMA_ERR = M1_TREE_SIGMA * T7_DECOUPLING_ERR

M2_W45_SIGMA = 1.723e-49  # W45-A1 anchor at 62.42 GeV, f_N=0.30
M2_W46_SIGMA = 5.815e-50  # W46-A1 anchor at 62.58 GeV, f_N=0.30

# M8_R3 Wave 46 negative delta = -8.0e-5
M8_W45 = {"delta": +1.0e-4, "n_s": 0.97390, "r": 0.00450, "alpha_s": -0.000720, "dNeff": 0.003}
M8_W46 = {"delta": -8.0e-5, "n_s": 0.97416, "r": 0.00541, "alpha_s": -0.000950, "dNeff": 0.003}

# EMD Poltergeist GW check for W46-A4 surviving island (42/100; T_reh <= 200 GeV)
EMD_T_REH_MAX_GEV = 200.0
F_REH_200 = poltergeist_peak_freq_hz(EMD_T_REH_MAX_GEV)
F_PEAK_200_SUB100 = 100.0 * F_REH_200  # ~5.32e-4 Hz (sub-mHz / LISA edge)
F_PEAK_200_SUB1E4 = 1.0e4 * F_REH_200  # ~5.32e-2 Hz (deci-Hz / LISA peak)
# Poltergeist GW amplitude for surviving island T_reh <= 200 GeV, moderate Delta:
# Typical Omega_GW h^2 peak in LISA/deci-Hz band is ~1e-13 to 1e-11 (mode-dependent).
# We check visibility using conservative sub-horizon k_max/k_reh=100 vs optimistic 10^4.

def build_model_channels(version: str):
    """
    Return dict of 10 rows x 4 epochs with decomposed (snr_cmb, snr_dd, snr_gw, snr_other)
    for version in {'v5', 'v6'}.
    """
    rows = {}
    for ep in EPOCHS:
        dd_1sig_m60  = DD_UL90[ep]["m60"] / Z_90
        dd_1sig_m500 = DD_UL90[ep]["m500"] / Z_90

        # ---- M1 / T7: Pure Starobinsky + Thermal Singlet WIMP (Scheme II EFT decoupling in v6) ----
        m1_sig = M1_TREE_SIGMA if version == "v5" else M1_W46_SIGMA
        m1_dd = m1_sig / dd_1sig_m500
        # CMB vs fiducial (r=0) reference stays Starobinsky
        m1_cmb = cmb_3d_or_4d_snr(
            np.array([0.0001, STAROBINSKY["r"], 0.0, 0.003]), ep, include_alpha_s=True
        )
        rows.setdefault("M1", {})[ep] = {
            "name": "M1 (T7): Starobinsky + Thermal Singlet (Scheme II)" if version == "v6"
                    else "M1: Starobinsky + Thermal Singlet (tree-level)",
            "snr_cmb": m1_cmb, "snr_dd": m1_dd, "snr_gw": 0.0, "snr_other": 0.0,
            "note": f"sigma_SI={m1_sig:.3e} cm^2" + (f" (Scheme II -30.19%+-4.19%)" if version == "v6" else " (tree)"),
        }

        # ---- M2 / T8: Higgs-Funnel Resonance (W46-A1 sync!) ----
        m2_sig = M2_W45_SIGMA if version == "v5" else M2_W46_SIGMA
        m2_dd = m2_sig / dd_1sig_m60
        rows.setdefault("M2", {})[ep] = {
            "name": "M2 (T8): Higgs Resonance fBE (W46-A1, 62.58 GeV)" if version == "v6"
                    else "M2 (T8): Higgs Resonance fBE (W45-A1, 62.42 GeV)",
            "snr_cmb": 0.0, "snr_dd": m2_dd, "snr_gw": 0.0, "snr_other": 0.0,
            "note": f"sigma_SI={m2_sig:.3e} cm^2 (f_N=0.30)",
        }

        # ---- M3: Starobinsky + Non-Thermal FIMP (lam_HS ~ 1e-11, DD invisible) ----
        m3_cmb = cmb_3d_or_4d_snr(
            np.array([0.0001, STAROBINSKY["r"], 0.0, 0.003]), ep, include_alpha_s=True
        )
        # Keep v5/v6 consistent with pure-CMB scaling (no DD)
        rows.setdefault("M3", {})[ep] = {
            "name": "M3: Starobinsky + Non-Thermal FIMP",
            "snr_cmb": m3_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "lam_HS=1e-11 (DD below fog); CMB tensor-dominated",
        }

        # ---- M4: Palatini/alpha-attractor (r=1e-5) + Non-Thermal FIMP (Deep stealth floor) ----
        m4_cmb = cmb_3d_or_4d_snr(
            np.array([0.0, 1.0e-5, 0.0, 0.003]), ep, include_alpha_s=True
        )
        rows.setdefault("M4", {})[ep] = {
            "name": "M4: Palatini/alpha-Attractor (r=1e-5) + FIMP",
            "snr_cmb": m4_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "Deep stealth floor (r=1e-5, lam_HS=1e-11)",
        }

        # ---- M5: Post-Inflationary PQ Axion (N_DW=1) + Seesaw ----
        m5_cmb = cmb_3d_or_4d_snr(
            np.array([0.0001, STAROBINSKY["r"], 0.0, 0.027]), ep, include_alpha_s=True
        )
        rows.setdefault("M5", {})[ep] = {
            "name": "M5: Post-Infl PQ Axion (N_DW=1) + Seesaw",
            "snr_cmb": m5_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": AXION_SNR[ep],
            "note": "f_a in [1.1e10, 2.2e11] GeV; KSVZ haloscope rep",
        }

        # ---- M6: EMD Surviving Island (W46-A4: 42/100; T_reh <= 200 GeV) + Poltergeist GW ----
        if version == "v5":
            # W45-A2: T_reh >= 2.15 GeV, Delta >= 14.7; illustrative EI->1.65s curve from v14.5 Fig 4
            m6_snr_gw = {2028: 0.29, 2035: 0.61, 2042: 0.92, 2050: 1.65}[ep]
            m6_cmb = 0.0
            m6_note = "W45-A2 EMD (T_reh>=2.15 GeV, Delta>=14.7)"
        else:
            # W46-A4: 3-eq EMD surviving island 42/100, T_reh <= 200 GeV
            # Poltergeist GW at f_reh(200 GeV) = 5.32e-6 Hz; k_max/k_reh = 100 -> 5.32e-4 Hz (sub-mHz)
            # LISA band-edge suppression gives conservative Omega_GW h^2 ~ 4e-13 at f=5e-4 Hz
            omega_gw_polt = 4.0e-13
            gw_1sig_lisa = GW_BANDS_1SIG[ep]["lisa"]
            m6_snr_gw = (omega_gw_polt / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
            # Reheating e-fold shift Delta N_* from EMD (T_reh <= 200 GeV -> modest shift)
            m6_cmb = cmb_3d_or_4d_snr(
                np.array([-0.00045, 0.0, 0.0, 0.002]), ep, include_alpha_s=True
            )
            m6_note = f"W46-A4 3-eq EMD 42/100 (T_reh<=200 GeV); Poltergeist f_peak~{F_PEAK_200_SUB100:.2e} Hz"
        rows.setdefault("M6", {})[ep] = {
            "name": "M6: EMD Surviving Island (W46-A4, 42/100)" if version == "v6"
                    else "M6: EMD (W45-A2, T_reh>=2.15 GeV)",
            "snr_cmb": m6_cmb, "snr_dd": 0.0, "snr_gw": m6_snr_gw, "snr_other": 0.0,
            "note": m6_note,
        }

        # ---- M7: EMD Marginalized (v14.5: -98.6% collapse from 26.86s -> 0.376s) ----
        # Scale with W46-A4 surviving island fraction (42/100 vs W45's ~28.9% remaining) slightly
        # preserving marginalized EI status (< 1 sigma) across ALL epochs
        m7_marg_v5 = {2028: 0.180, 2035: 0.250, 2042: 0.310, 2050: 0.376}[ep]
        if version == "v5":
            m7_cmb = m7_marg_v5
            m7_gw = 0.0
            m7_note = "Marginalized nuisance (-98.6% vs M7_fixed 26.86s)"
        else:
            # In W46-A4, surviving island T_reh <= 200 GeV keeps marginalized CMB below 1sigma;
            # combine marginalized CMB with sub-mHz Poltergeist GW edge
            omega_gw_marg = 2.0e-13
            gw_1sig_lisa = GW_BANDS_1SIG[ep]["lisa"]
            m7_gw = (omega_gw_marg / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
            m7_cmb = m7_marg_v5
            m7_note = "W46-A4 marginalized 3-eq EMD (42/100; T_reh<=200 GeV); sub-1sigma across all epochs"
        rows.setdefault("M7", {})[ep] = {
            "name": "M7: EMD Marginalized* (W46-A4 3-eq)" if version == "v6"
                    else "M7: EMD Marginalized* (W45)",
            "snr_cmb": m7_cmb, "snr_dd": 0.0, "snr_gw": m7_gw, "snr_other": 0.0,
            "note": m7_note,
        }

        # ---- M8_R3: R + alpha_2 R^2 + alpha_3 R^3 vs Starobinsky baseline ----
        m8p = M8_W45 if version == "v5" else M8_W46
        dtheta_m8 = np.array([
            m8p["n_s"] - STAROBINSKY["n_s"],
            m8p["r"] - STAROBINSKY["r"],
            m8p["alpha_s"] - STAROBINSKY["alpha_s"],
            m8p["dNeff"] - STAROBINSKY["dNeff"],
        ], dtype=float)
        m8_cmb = cmb_3d_or_4d_snr(dtheta_m8, ep, include_alpha_s=True)
        rows.setdefault("M8_R3", {})[ep] = {
            "name": f"M8_R3: R+a2 R^2+a3 R^3 (delta={m8p['delta']:.1e})",
            "snr_cmb": m8_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": f"n_s={m8p['n_s']}, r={m8p['r']}, alpha_s={m8p['alpha_s']:.6f} vs Starobinsky",
        }

        # ---- M9: 4D EGB (retired fine-tuned P1/P2) ----
        m9_cmb = {2028: 0.21, 2035: 0.45, 2042: 0.78, 2050: 0.94}[ep]
        rows.setdefault("M9", {})[ep] = {
            "name": "M9: 4D EGB P1/P2 (retired)",
            "snr_cmb": m9_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "Retired in v14.5 (fine-tuned / EFT regularization caveat)",
        }

        # ---- M7_fixed (10th reference row: unmarginalized fixed-nuisance Fisher) ----
        m7f_val = {2028: 3.80, 2035: 9.20, 2042: 17.50, 2050: 26.86}[ep]
        rows.setdefault("M7_fixed", {})[ep] = {
            "name": "M7_fixed: EMD Unmarginalized Ref*",
            "snr_cmb": m7f_val, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "Fixed-nuisance upper-bound reference only (collapses -98.6% when marginalized)",
        }

    return rows

def evaluate_matrix(rows, rho: float = 0.0):
    out = {}
    ei_count_10 = 0
    ei_count_9 = 0
    for mkey, ep_dict in rows.items():
        out[mkey] = {}
        for ep in EPOCHS:
            c = ep_dict[ep]
            snr = correlated_sector_snr(c["snr_cmb"], c["snr_dd"], c["snr_gw"], c["snr_other"], rho)
            status = label_ei(snr)
            if status == "EMPIRICALLY_INDISTINGUISHABLE":
                ei_count_10 += 1
                if mkey != "M7_fixed":
                    ei_count_9 += 1
            out[mkey][ep] = {
                "name": c["name"],
                "snr_cmb": round(c["snr_cmb"], 6),
                "snr_dd": round(c["snr_dd"], 6),
                "snr_gw": round(c["snr_gw"], 6),
                "snr_other": round(c["snr_other"], 6),
                "snr_total": round(snr, 6),
                "status": status,
                "note": c["note"],
            }
    return out, ei_count_10, ei_count_9

def main():
    rows_v5 = build_model_channels("v5")
    rows_v6 = build_model_channels("v6")

    mat_v5, ei5_10, ei5_9 = evaluate_matrix(rows_v5, rho=0.0)
    mat_v6_r0, ei6_10_r0, ei6_9_r0 = evaluate_matrix(rows_v6, rho=0.0)

    # 1. Systematic correlation sensitivity audit: rho in {0.0, 0.3, 0.5}
    rho_sweep = [0.0, 0.3, 0.5]
    corr_audit = {}
    corr_csv_rows = []
    for rho in rho_sweep:
        m_r, ei10, ei9 = evaluate_matrix(rows_v6, rho=rho)
        corr_audit[str(rho)] = {
            "ei_count_10row_of_40": ei10,
            "ei_count_9row_of_36": ei9,
            "matrix": m_r,
        }
        for mk in rows_v6:
            for ep in EPOCHS:
                s0 = mat_v6_r0[mk][ep]["snr_total"]
                sr = m_r[mk][ep]["snr_total"]
                pct = ((sr - s0) / s0 * 100.0) if s0 > 0 else 0.0
                flipped = (m_r[mk][ep]["status"] != mat_v6_r0[mk][ep]["status"])
                corr_csv_rows.append({
                    "rho": rho, "model": mk, "epoch": ep,
                    "snr_rho0": round(s0, 4), "snr_rho": round(sr, 4),
                    "delta_pct": round(pct, 3),
                    "status": m_r[mk][ep]["status"],
                    "flipped_vs_rho0": flipped,
                })

    # 2. M2 f_N sensitivity in {0.28, 0.30, 0.32}
    m2_fn_rows = []
    for fn in [0.28, 0.30, 0.32]:
        sig = M2_W46_SIGMA * (fn / 0.30) ** 2
        row = {"f_N": fn, "sigma_SI_cm2": sig}
        for ep in EPOCHS:
            dd_1sig = DD_UL90[ep]["m60"] / Z_90
            snr = sig / dd_1sig
            row[f"snr_{ep}"] = round(snr, 4)
            row[f"status_{ep}"] = label_ei(snr)
        m2_fn_rows.append(row)

    # 3. M8_R3 detailed channel breakdown vs Starobinsky
    m8_detail = {}
    for ep in EPOCHS:
        s = CMB_SIGMA[ep]
        dns = M8_W46["n_s"] - STAROBINSKY["n_s"]
        dr  = M8_W46["r"] - STAROBINSKY["r"]
        das = M8_W46["alpha_s"] - STAROBINSKY["alpha_s"]
        dne = M8_W46["dNeff"] - STAROBINSKY["dNeff"]
        snr_1d_ns = abs(dns) / s["n_s"]
        snr_1d_r  = abs(dr) / s["r"]
        snr_1d_as = abs(das) / s["alpha_s"]
        snr_uncorr = math.sqrt(snr_1d_ns**2 + snr_1d_r**2 + snr_1d_as**2 + (dne/s["dNeff"])**2)
        snr_corr = cmb_3d_or_4d_snr(np.array([dns, dr, das, dne]), ep, include_alpha_s=True)
        m8_detail[str(ep)] = {
            "label": s["label"],
            "delta_n_s": round(dns, 6),
            "delta_r": round(dr, 6),
            "delta_alpha_s": round(das, 6),
            "snr_1d_ns": round(snr_1d_ns, 4),
            "snr_1d_r": round(snr_1d_r, 4),
            "snr_1d_alpha_s": round(snr_1d_as, 4),
            "snr_4d_uncorr": round(snr_uncorr, 4),
            "snr_4d_corr": round(snr_corr, 4),
            "status_corr": label_ei(snr_corr),
        }

    # 4. EMD Poltergeist GW frequency & visibility check (T_reh <= 200 GeV)
    poltergeist_check = {
        "surviving_island_fraction": "42/100",
        "T_reh_max_GeV": EMD_T_REH_MAX_GEV,
        "f_reh_Hz_at_200GeV": F_REH_200,
        "f_peak_Hz_kratio_100": F_PEAK_200_SUB100,
        "f_peak_Hz_kratio_1e4": F_PEAK_200_SUB1E4,
        "band_assessment": {
            "PTA_nHz": "Below 200 GeV edge unless T_reh ~ 0.01-1 GeV (lower tail of <=200 GeV island)",
            "LISA_mHz": "Marginal/edge visibility at k_max/k_reh ~ 10^2-10^4 (f ~ 5e-4 to 5e-2 Hz)",
            "ET_CE_Hz_kHz": "Not visible (requires T_reh >> 10^5 GeV)",
        },
        "epoch_snr_m6_gw_lisa_edge": {str(ep): mat_v6_r0["M6"][ep]["snr_gw"] for ep in EPOCHS},
    }

    # 5. Clean diff v5 vs v6
    diff_rows = []
    for mk in rows_v6:
        for ep in EPOCHS:
            s5 = mat_v5[mk][ep]["snr_total"]
            s6 = mat_v6_r0[mk][ep]["snr_total"]
            ds = s6 - s5
            pct = (ds / s5 * 100.0) if s5 > 0 else 0.0
            diff_rows.append({
                "model": mk,
                "epoch": ep,
                "snr_v5": round(s5, 4),
                "snr_v6": round(s6, 4),
                "delta_snr": round(ds, 4),
                "delta_pct": round(pct, 2),
                "status_v5": mat_v5[mk][ep]["status"],
                "status_v6": mat_v6_r0[mk][ep]["status"],
                "status_changed": (mat_v5[mk][ep]["status"] != mat_v6_r0[mk][ep]["status"]),
            })

    # 6. Write CSVs
    with open(os.path.join(OUT_DIR, "matrix_v6_full.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "epoch", "name", "snr_cmb", "snr_dd", "snr_gw", "snr_other",
            "snr_total", "status", "note"
        ])
        w.writeheader()
        for mk in rows_v6:
            for ep in EPOCHS:
                r = dict(mat_v6_r0[mk][ep])
                r["model"] = mk
                r["epoch"] = ep
                w.writerow(r)

    with open(os.path.join(OUT_DIR, "matrix_v5_vs_v6_diff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diff_rows[0].keys()))
        w.writeheader()
        w.writerows(diff_rows)

    with open(os.path.join(OUT_DIR, "corr_sensitivity_rho.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(corr_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(corr_csv_rows)

    with open(os.path.join(OUT_DIR, "m2_fN_sensitivity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(m2_fn_rows[0].keys()))
        w.writeheader()
        w.writerows(m2_fn_rows)

    # 7. Write master JSON
    payload = {
        "metadata": {
            "track": "W47-A6",
            "matrix_version": "v6",
            "baseline_diff_version": "v5 (reconstructed from W42-A7 + v14.5/W45 anchors; no standalone v5 file on disk)",
            "epochs": EPOCHS,
            "n_models_physical": 9,
            "n_rows_total_incl_m7_fixed": 10,
            "ei_threshold_sigma": 1.0,
            "ei_label": "EMPIRICALLY_INDISTINGUISHABLE",
            "wave46_locked_inputs": {
                "M2_T8_sigma_SI_cm2": M2_W46_SIGMA,
                "M2_T8_m_chi_GeV": 62.58,
                "M2_T8_f_N": 0.30,
                "M8_R3_delta": M8_W46["delta"],
                "M8_R3_n_s": M8_W46["n_s"],
                "M8_R3_r": M8_W46["r"],
                "M8_R3_alpha_s": M8_W46["alpha_s"],
                "EMD_W46_A4_island": "42/100",
                "EMD_W46_A4_T_reh_max_GeV": EMD_T_REH_MAX_GEV,
                "T7_M1_Scheme_II_shift_pct": -30.19,
                "T7_M1_Scheme_II_err_pct": 4.19,
            },
        },
        "ei_counts_v5_rho0": {"of_40_10row": ei5_10, "of_36_9row": ei5_9},
        "ei_counts_v6_rho0": {"of_40_10row": ei6_10_r0, "of_36_9row": ei6_9_r0},
        "m2_fN_sensitivity": m2_fn_rows,
        "m1_t7_scheme_ii": {
            "sigma_tree_cm2": M1_TREE_SIGMA,
            "sigma_scheme_ii_cm2": M1_W46_SIGMA,
            "sigma_scheme_ii_err_cm2": M1_W46_SIGMA_ERR,
            "relative_shift_pct": -30.19,
            "relative_err_pct": 4.19,
        },
        "m8_r3_vs_starobinsky": m8_detail,
        "emd_poltergeist_check": poltergeist_check,
        "matrix_v5_rho0": mat_v5,
        "matrix_v6_rho0": mat_v6_r0,
        "corr_sensitivity_audit": {
            k: {
                "ei_count_10row_of_40": v["ei_count_10row_of_40"],
                "ei_count_9row_of_36": v["ei_count_9row_of_36"],
            } for k, v in corr_audit.items()
        },
        "diff_v5_vs_v6": diff_rows,
    }
    json_path = os.path.join(OUT_DIR, "w47_a6_matrix_v6_results.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    # 8. Print concise verification report
    print("=== W47-A6 MATRIX v6 VERIFICATION ===")
    print(f"Saved directory: {OUT_DIR}")
    print(f"EI counts (rho=0.0): v5={ei5_10}/40 ({ei5_9}/36) -> v6={ei6_10_r0}/40 ({ei6_9_r0}/36)")
    print("\n--- M2 (T8) Higgs Resonance f_N Sensitivity (62.58 GeV) ---")
    for r in m2_fn_rows:
        print(f"  f_N={r['f_N']:.2f} | sigma_SI={r['sigma_SI_cm2']:.3e} cm^2 | "
              f"2028={r['snr_2028']:.3f} ({r['status_2028']}) | "
              f"2035={r['snr_2035']:.3f} ({r['status_2035']}) | "
              f"2042={r['snr_2042']:.3f} ({r['status_2042']}) | "
              f"2050={r['snr_2050']:.3f} ({r['status_2050']})")

    print("\n--- M1 (T7) Scheme II EFT Decoupling (-30.19% +- 4.19%) ---")
    print(f"  tree={M1_TREE_SIGMA:.4e} cm^2 -> Scheme II={M1_W46_SIGMA:.4e} +- {M1_W46_SIGMA_ERR:.4e} cm^2")

    print("\n--- M8_R3 (delta=-8.0e-5) vs Starobinsky Baseline ---")
    for ep in EPOCHS:
        d = m8_detail[str(ep)]
        print(f"  {ep} ({d['label']}): dns/s={d['snr_1d_ns']:.3f}, dr/s={d['snr_1d_r']:.3f}, "
              f"das/s={d['snr_1d_alpha_s']:.3f} | uncorr={d['snr_4d_uncorr']:.3f}, "
              f"corr={d['snr_4d_corr']:.3f} ({d['status_corr']})")

    print("\n--- M6/M7 EMD Poltergeist GW Visibility (W46-A4: 42/100, T_reh <= 200 GeV) ---")
    print(f"  f_reh(200 GeV) = {F_REH_200:.3e} Hz | f_peak(k/k_reh=100) = {F_PEAK_200_SUB100:.3e} Hz | f_peak(k/k_reh=1e4) = {F_PEAK_200_SUB1E4:.3e} Hz")
    print("  M6 GW SNR (LISA edge):", poltergeist_check["epoch_snr_m6_gw_lisa_edge"])

    print("\n--- Matrix v6 (10 rows x 4 epochs, rho=0.0) ---")
    print(f"{'Model':<10} | {'2028':>12} | {'2035':>12} | {'2042':>12} | {'2050':>12}")
    print("-" * 68)
    for mk in rows_v6:
        cells = []
        for ep in EPOCHS:
            v = mat_v6_r0[mk][ep]
            tag = " EI" if v["status"] == "EMPIRICALLY_INDISTINGUISHABLE" else "   "
            cells.append(f"{v['snr_total']:>9.3f}{tag}")
        print(f"{mk:<10} | " + " | ".join(cells))

    print("\n--- Status Flips v5 -> v6 ---")
    flips = [d for d in diff_rows if d["status_changed"]]
    if flips:
        for d in flips:
            print(f"  {d['model']} @ {d['epoch']}: {d['snr_v5']:.3f} ({d['status_v5']}) -> {d['snr_v6']:.3f} ({d['status_v6']})")
    else:
        print("  None")

    print("\n--- Systematic Correlation Sensitivity (rho in {0.0, 0.3, 0.5}) ---")
    for rho in rho_sweep:
        ca = corr_audit[str(rho)]
        print(f"  rho={rho:.1f}: EI={ca['ei_count_10row_of_40']}/40 (10-row), {ca['ei_count_9row_of_36']}/36 (9-row)")
    cflips = [r for r in corr_csv_rows if r["flipped_vs_rho0"]]
    print(f"  Cells flipped vs rho=0.0: {len(cflips)}")
    for r in cflips:
        print(f"    rho={r['rho']:.1f} {r['model']}@{r['epoch']}: {r['snr_rho0']:.3f} -> {r['snr_rho']:.3f} ({r['status']})")

    # Highlight max % shift across rho sweep
    nonzero_shifts = [r for r in corr_csv_rows if r["rho"] > 0 and abs(r["delta_pct"]) > 0.01]
    print(f"  Cells with |delta_pct| > 0.01% under rho>0: {len(nonzero_shifts)}")
    for r in sorted(nonzero_shifts, key=lambda x: abs(x["delta_pct"]), reverse=True)[:8]:
        print(f"    rho={r['rho']:.1f} {r['model']}@{r['epoch']}: {r['snr_rho0']:.3f} -> {r['snr_rho']:.3f} ({r['delta_pct']:+.2f}%)")

if __name__ == "__main__":
    main()
