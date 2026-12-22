#!/usr/bin/env python3
"""
Wave 48 Track W48-A6:
Correlated Multi-Messenger Forecast Matrix v7
(Full Wave 47 Sync + Direct v6 -> v7 Diff + rho in {0.0, 0.3, 0.5} EI Audit)

Loads Matrix v6 directly from:
  /working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a6/w47_a6_matrix_v6_results.json

Outputs saved to:
  /working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a6/
    - w48_a6_matrix_v7.py
    - w48_a6_matrix_v7_results.json
    - matrix_v7_full.csv
    - matrix_v6_vs_v7_diff.csv
    - corr_sensitivity_rho_v7.csv
    - m2_fN_sensitivity_v7.csv
"""

import csv
import json
import math
import os
import numpy as np
from scipy import linalg

V6_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a6"
V6_JSON_PATH = os.path.join(V6_DIR, "w47_a6_matrix_v6_results.json")
V6_PY_PATH = os.path.join(V6_DIR, "w47_a6_matrix_v6.py")
W47_A3_SUMMARY_PATH = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a3/w47_a3_summary.json"

OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a6"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Physical constants (identical to w47_a6_matrix_v6.py)
# ---------------------------------------------------------------------------
HBAR_C_GEV_CM = 1.973269804e-14
M_HIGGS = 125.25
V_EW = 246.22
M_NUCLEON = 0.9389187
GAMMA_H_SM = 4.07e-3
Z_90 = 1.6448536
Z_95 = 1.959964

EPOCHS = [2028, 2035, 2042, 2050]
RHO_SWEEP = [0.0, 0.3, 0.5]

# 1-sigma marginalized CMB sensitivities (identical to v6)
CMB_SIGMA = {
    2028: {"r": 1.80e-3, "n_s": 3.20e-3, "alpha_s": 4.50e-3, "dNeff": 0.060, "label": "SO+BICEP/Keck"},
    2035: {"r": 7.00e-4, "n_s": 2.40e-3, "alpha_s": 2.80e-3, "dNeff": 0.035, "label": "LiteBIRD+SO+Euclid"},
    2042: {"r": 4.00e-4, "n_s": 1.80e-3, "alpha_s": 1.90e-3, "dNeff": 0.025, "label": "LiteBIRD+CMB-S4+Euclid"},
    2050: {"r": 2.50e-4, "n_s": 1.20e-3, "alpha_s": 1.10e-3, "dNeff": 0.014, "label": "CMB-S4+CMB-HD"},
}

# CMB internal correlation matrix R_CMB for (n_s, r, alpha_s, dNeff) (identical to v6)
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

# Direct Detection 90% CL upper limits (cm^2) (identical to v6)
DD_UL90 = {
    2028: {"m60": 2.0e-48, "m500": 8.0e-48, "label": "LZ/XENONnT"},
    2035: {"m60": 5.0e-49, "m500": 2.0e-48, "label": "XLZD-Phase1"},
    2042: {"m60": 2.0e-49, "m500": 8.0e-49, "label": "XLZD-Full"},
    2050: {"m60": 1.0e-49, "m500": 4.0e-49, "label": "nu-Fog-Floor"},
}

# Collider BR(h -> inv) 95% CL upper limits (identical to v6)
COLL_UL95 = {
    2028: {"ul": 0.080,  "label": "LHC-Run3"},
    2035: {"ul": 0.025,  "label": "HL-LHC"},
    2042: {"ul": 0.019,  "label": "HL-LHC-Comb"},
    2050: {"ul": 0.0026, "label": "FCC-ee/hh-proxy"},
}

# Axion haloscope representative KSVZ SNR (identical to v6)
AXION_SNR = {2028: 0.6, 2035: 4.2, 2042: 7.5, 2050: 10.0}

# GW sensitivity (peak Omega_GW h^2 1-sigma equivalent) by epoch & band (identical to v6)
GW_BANDS_1SIG = {
    2028: {"pta": 1.0e-9,  "lisa": None,     "decihz": None,     "et_ce": 1.0e-8},
    2035: {"pta": 2.0e-10, "lisa": 1.0e-11,  "decihz": None,     "et_ce": 2.0e-9},
    2042: {"pta": 5.0e-11, "lisa": 1.0e-12,  "decihz": 1.0e-13,  "et_ce": 5.0e-10},
    2050: {"pta": 1.0e-11, "lisa": 5.0e-13,  "decihz": 1.0e-15,  "et_ce": 1.0e-10},
}

# Starobinsky baseline (N = 57 e-folds) (identical to v6)
N_STAR = 57.0
STAROBINSKY = {
    "n_s": 0.9650,
    "r": 3.70e-3,
    "alpha_s": -2.0 / (N_STAR ** 2),  # -6.155740e-4
    "dNeff": 0.003,
}

# ---------------------------------------------------------------------------
# Wave 47 Locked Inputs for Matrix v7
# ---------------------------------------------------------------------------
# W47-A4: T7 / M1 Scheme II 1-loop finite matching
T7_W47_SHIFT = -0.3215   # -32.15%
T7_W47_ERR   =  0.0048   # +- 0.48%

# W47-A1: M2 / T8 Higgs resonance global min at x_end=4000, m_chi=62.600 GeV
M2_W47_SIGMA_FN = {
    0.28: 2.512e-50,
    0.30: 2.883e-50,
    0.32: 3.280e-50,
}
M2_W47_M_CHI_GEV = 62.600
M2_W47_X_END = 4000

# W47-A2: M8_R3 exact self-consistent slow-roll
M8_W47 = {
    "n_s": 0.97423,
    "r": 0.00539,
    "alpha_s": -0.000940,
    "dNeff": 0.003,
    "y_crit": 12500.0,
}

# W47-A3: M6 / M7 EMD 672-point exact boundary
EMD_W47_T_REH_MAX_GEV = 500.0
EMD_W47_GRID_POINTS = 672
EMD_W47_MS_MIN_AT_500_TEV = (19.8, 23.2)     # delta=10000 -> 19.79, delta=100 -> 23.23
EMD_W47_AREA_FRAC_PCT = (62.37, 86.04)       # XLZD central survival area fraction

# ---------------------------------------------------------------------------
# Helper functions (identical math to w47_a6_matrix_v6.py)
# ---------------------------------------------------------------------------
def sigma_si_singlet(lam_hs: float, m_s: float, f_n: float = 0.30) -> float:
    mu_n = (M_NUCLEON * m_s) / (M_NUCLEON + m_s)
    sigma_gev2 = (lam_hs ** 2 * f_n ** 2 * mu_n ** 2 * M_NUCLEON ** 2) / (
        math.pi * M_HIGGS ** 4 * m_s ** 2
    )
    return sigma_gev2 * (HBAR_C_GEV_CM ** 2)

def poltergeist_peak_freq_hz(t_reh_gev: float, g_star: float = 106.75) -> float:
    return 2.66e-8 * t_reh_gev * (g_star / 106.75) ** (1.0 / 6.0)

def cmb_4d_snr(dtheta: np.ndarray, epoch: int) -> float:
    s = CMB_SIGMA[epoch]
    sig_vec = np.array([s["n_s"], s["r"], s["alpha_s"], s["dNeff"]], dtype=float)
    R = CMB_CORR_4D[epoch]
    C = np.outer(sig_vec, sig_vec) * R
    F = linalg.inv(C)
    return math.sqrt(max(float(dtheta.T @ F @ dtheta), 0.0))

def correlated_sector_snr(snr_cmb: float, snr_dd: float, snr_gw: float, snr_other: float, rho: float) -> float:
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
# Derived quantities
# ---------------------------------------------------------------------------
M1_TREE_SIGMA = sigma_si_singlet(lam_hs=0.055, m_s=500.0, f_n=0.30)
M1_W47_SIGMA = M1_TREE_SIGMA * (1.0 + T7_W47_SHIFT)
M1_W47_SIGMA_ERR = M1_TREE_SIGMA * T7_W47_ERR

F_REH_500 = poltergeist_peak_freq_hz(EMD_W47_T_REH_MAX_GEV)
F_PEAK_500_SUB100 = 100.0 * F_REH_500   # 1.33e-3 Hz (inside LISA mHz bucket)
F_PEAK_500_SUB1E4 = 1.0e4 * F_REH_500   # 1.33e-1 Hz (deci-Hz / LISA upper edge)

def build_v7_channels():
    rows = {}
    for ep in EPOCHS:
        dd_1sig_m60  = DD_UL90[ep]["m60"] / Z_90
        dd_1sig_m500 = DD_UL90[ep]["m500"] / Z_90

        # M1 / T7: W47-A4 Scheme II 1-loop finite matching (-32.15% +- 0.48%)
        m1_dd = M1_W47_SIGMA / dd_1sig_m500
        m1_cmb = cmb_4d_snr(np.array([0.0001, STAROBINSKY["r"], 0.0, 0.003]), ep)
        rows.setdefault("M1", {})[ep] = {
            "name": "M1 (T7): Starobinsky + Thermal Singlet (Scheme II, W47-A4)",
            "snr_cmb": m1_cmb, "snr_dd": m1_dd, "snr_gw": 0.0, "snr_other": 0.0,
            "note": f"sigma_SI={M1_W47_SIGMA:.3e} cm^2 (Scheme II -32.15%+-0.48%)",
        }

        # M2 / T8: W47-A1 Higgs-Funnel Resonance (x_end=4000, 62.600 GeV, f_N=0.30)
        m2_sig = M2_W47_SIGMA_FN[0.30]
        m2_dd = m2_sig / dd_1sig_m60
        rows.setdefault("M2", {})[ep] = {
            "name": "M2 (T8): Higgs Resonance fBE (W47-A1, x_end=4000, 62.600 GeV)",
            "snr_cmb": 0.0, "snr_dd": m2_dd, "snr_gw": 0.0, "snr_other": 0.0,
            "note": f"sigma_SI={m2_sig:.3e} cm^2 (f_N=0.30; <1sigma across f_N=0.28-0.32 in 2050)",
        }

        # M3: Starobinsky + Non-Thermal FIMP (unchanged)
        m3_cmb = cmb_4d_snr(np.array([0.0001, STAROBINSKY["r"], 0.0, 0.003]), ep)
        rows.setdefault("M3", {})[ep] = {
            "name": "M3: Starobinsky + Non-Thermal FIMP",
            "snr_cmb": m3_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "lam_HS=1e-11 (DD below fog); CMB tensor-dominated",
        }

        # M4: Palatini/alpha-attractor (r=1e-5) + Non-Thermal FIMP (unchanged)
        m4_cmb = cmb_4d_snr(np.array([0.0, 1.0e-5, 0.0, 0.003]), ep)
        rows.setdefault("M4", {})[ep] = {
            "name": "M4: Palatini/alpha-Attractor (r=1e-5) + FIMP",
            "snr_cmb": m4_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "Deep stealth floor (r=1e-5, lam_HS=1e-11)",
        }

        # M5: Post-Inflationary PQ Axion (N_DW=1) + Seesaw (unchanged)
        m5_cmb = cmb_4d_snr(np.array([0.0001, STAROBINSKY["r"], 0.0, 0.027]), ep)
        rows.setdefault("M5", {})[ep] = {
            "name": "M5: Post-Infl PQ Axion (N_DW=1) + Seesaw",
            "snr_cmb": m5_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": AXION_SNR[ep],
            "note": "f_a in [1.1e10, 2.2e11] GeV; KSVZ haloscope rep",
        }

        # M6: EMD Surviving Island (W47-A3: 672-pt boundary, T_reh <= 500 GeV, m_S >= 19.8-23.2 TeV, area 62.37-86.04%)
        # Conservative baseline keeps Omega_GW h^2 = 4.0e-13 (same as v6 for apples-to-apples comparison)
        # while shifting Poltergeist f_peak from 5.32e-4 Hz (sub-mHz) to 1.33e-3 Hz (inside LISA mHz band).
        omega_gw_polt = 4.0e-13
        gw_1sig_lisa = GW_BANDS_1SIG[ep]["lisa"]
        m6_snr_gw = (omega_gw_polt / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
        m6_cmb = cmb_4d_snr(np.array([-0.00045, 0.0, 0.0, 0.002]), ep)
        rows.setdefault("M6", {})[ep] = {
            "name": "M6: EMD Surviving Boundary (W47-A3, 672-pt)",
            "snr_cmb": m6_cmb, "snr_dd": 0.0, "snr_gw": m6_snr_gw, "snr_other": 0.0,
            "note": f"W47-A3 672-pt (T_reh<=500 GeV, m_S>=19.8-23.2 TeV, area 62.37-86.04%); f_peak~{F_PEAK_500_SUB100:.2e} Hz",
        }

        # M7: EMD Marginalized* (W47-A3: 672-pt boundary, T_reh <= 500 GeV)
        m7_cmb = {2028: 0.180, 2035: 0.250, 2042: 0.310, 2050: 0.376}[ep]
        omega_gw_marg = 2.0e-13
        m7_gw = (omega_gw_marg / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
        rows.setdefault("M7", {})[ep] = {
            "name": "M7: EMD Marginalized* (W47-A3 672-pt)",
            "snr_cmb": m7_cmb, "snr_dd": 0.0, "snr_gw": m7_gw, "snr_other": 0.0,
            "note": "W47-A3 marginalized 672-pt EMD (T_reh<=500 GeV, area 62.37-86.04%); sub-1sigma across all epochs",
        }

        # M8_R3: W47-A2 exact self-consistent slow-roll (y_crit=+12500.0)
        dtheta_m8 = np.array([
            M8_W47["n_s"] - STAROBINSKY["n_s"],
            M8_W47["r"] - STAROBINSKY["r"],
            M8_W47["alpha_s"] - STAROBINSKY["alpha_s"],
            M8_W47["dNeff"] - STAROBINSKY["dNeff"],
        ], dtype=float)
        m8_cmb = cmb_4d_snr(dtheta_m8, ep)
        rows.setdefault("M8_R3", {})[ep] = {
            "name": "M8_R3: R+a2 R^2+a3 R^3 (W47-A2, y_crit=+12500.0)",
            "snr_cmb": m8_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": f"n_s={M8_W47['n_s']}, r={M8_W47['r']}, alpha_s={M8_W47['alpha_s']:.6f}, y_crit=+12500.0 vs Starobinsky",
        }

        # M9: 4D EGB (retired, unchanged)
        m9_cmb = {2028: 0.21, 2035: 0.45, 2042: 0.78, 2050: 0.94}[ep]
        rows.setdefault("M9", {})[ep] = {
            "name": "M9: 4D EGB P1/P2 (retired)",
            "snr_cmb": m9_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": "Retired in v14.5 (fine-tuned / EFT regularization caveat)",
        }

        # M7_fixed: 10th reference row (unmarginalized fixed-nuisance Fisher, unchanged)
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
            out[mkey][str(ep)] = {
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
    # 0. Load Matrix v6 directly from disk
    with open(V6_JSON_PATH, "r") as f:
        v6_payload = json.load(f)
    mat_v6_r0 = v6_payload["matrix_v6_rho0"]
    v6_ei_r0 = v6_payload["ei_counts_v6_rho0"]
    v6_corr_audit = v6_payload["corr_sensitivity_audit"]

    # Also verify W47-A3 summary JSON if present
    w47_a3_loaded = None
    if os.path.exists(W47_A3_SUMMARY_PATH):
        with open(W47_A3_SUMMARY_PATH, "r") as f:
            w47_a3_loaded = json.load(f)

    # 1. Build & evaluate Matrix v7
    rows_v7 = build_v7_channels()
    mat_v7_r0, ei7_10_r0, ei7_9_r0 = evaluate_matrix(rows_v7, rho=0.0)

    # 2. Systematic correlation sensitivity audit: rho in {0.0, 0.3, 0.5}
    corr_audit = {}
    corr_csv_rows = []
    for rho in RHO_SWEEP:
        m_r, ei10, ei9 = evaluate_matrix(rows_v7, rho=rho)
        corr_audit[str(rho)] = {
            "ei_count_10row_of_40": ei10,
            "ei_count_9row_of_36": ei9,
            "matrix": m_r,
        }
        for mk in rows_v7:
            for ep in EPOCHS:
                s0 = mat_v7_r0[mk][str(ep)]["snr_total"]
                sr = m_r[mk][str(ep)]["snr_total"]
                pct = ((sr - s0) / s0 * 100.0) if s0 > 0 else 0.0
                flipped = (m_r[mk][str(ep)]["status"] != mat_v7_r0[mk][str(ep)]["status"])
                corr_csv_rows.append({
                    "rho": rho, "model": mk, "epoch": ep,
                    "snr_rho0": round(s0, 4), "snr_rho": round(sr, 4),
                    "delta_pct": round(pct, 3),
                    "status": m_r[mk][str(ep)]["status"],
                    "flipped_vs_rho0": flipped,
                })

    # 3. M2 f_N sensitivity in {0.28, 0.30, 0.32} using exact W47-A1 values
    m2_fn_rows = []
    all_three_fn_ei_2050 = True
    for fn in [0.28, 0.30, 0.32]:
        sig = M2_W47_SIGMA_FN[fn]
        row = {"f_N": fn, "sigma_SI_cm2": sig, "ratio_vs_fN030_sq": round((fn / 0.30) ** 2, 6)}
        for ep in EPOCHS:
            dd_1sig = DD_UL90[ep]["m60"] / Z_90
            snr = sig / dd_1sig
            st = label_ei(snr)
            row[f"snr_{ep}"] = round(snr, 4)
            row[f"status_{ep}"] = st
            if ep == 2050 and st != "EMPIRICALLY_INDISTINGUISHABLE":
                all_three_fn_ei_2050 = False
        m2_fn_rows.append(row)

    # 4. M8_R3 detailed channel breakdown vs Starobinsky
    m8_detail = {}
    for ep in EPOCHS:
        s = CMB_SIGMA[ep]
        dns = M8_W47["n_s"] - STAROBINSKY["n_s"]
        dr  = M8_W47["r"] - STAROBINSKY["r"]
        das = M8_W47["alpha_s"] - STAROBINSKY["alpha_s"]
        dne = M8_W47["dNeff"] - STAROBINSKY["dNeff"]
        snr_1d_ns = abs(dns) / s["n_s"]
        snr_1d_r  = abs(dr) / s["r"]
        snr_1d_as = abs(das) / s["alpha_s"]
        snr_uncorr = math.sqrt(snr_1d_ns**2 + snr_1d_r**2 + snr_1d_as**2 + (dne / s["dNeff"])**2)
        snr_corr = cmb_4d_snr(np.array([dns, dr, das, dne]), ep)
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

    # 5. EMD Poltergeist GW check (W47-A3 672-pt boundary, T_reh <= 500 GeV)
    per_delta_w47 = []
    if w47_a3_loaded is not None:
        for d in w47_a3_loaded["key_answers"]["per_delta_summary"]:
            per_delta_w47.append({
                "delta": d["delta"],
                "T_reh_max_xlzd_central_gev": round(d["T_reh_max_xlzd_central_gev"], 2),
                "m_s_min_at_500gev_tev": round(d["m_s_at_max_tev"], 2),
                "area_fraction_xlzd_central_pct": round(d["area_fraction_xlzd_central"] * 100.0, 2),
                "area_fraction_lz2024_central_pct": round(d["area_fraction_lz2024_central"] * 100.0, 2),
            })

    poltergeist_check = {
        "source": "W47-A3 (672 exact 3-eq Radau solves)",
        "T_reh_max_GeV": EMD_W47_T_REH_MAX_GEV,
        "m_S_min_at_500GeV_TeV_range": list(EMD_W47_MS_MIN_AT_500_TEV),
        "xlzd_central_area_pct_range": list(EMD_W47_AREA_FRAC_PCT),
        "per_delta_summary": per_delta_w47,
        "f_reh_Hz_at_500GeV": F_REH_500,
        "f_peak_Hz_kratio_100": F_PEAK_500_SUB100,
        "f_peak_Hz_kratio_1e4": F_PEAK_500_SUB1E4,
        "v6_comparison_f_peak_kratio_100_Hz": v6_payload["emd_poltergeist_check"]["f_peak_Hz_kratio_100"],
        "frequency_shift_factor_vs_v6": round(EMD_W47_T_REH_MAX_GEV / 200.0, 2),
        "band_assessment": {
            "PTA_nHz": "Lower tail of surviving boundary (T_reh ~ 0.005-1 GeV) remains compatible",
            "LISA_mHz": "f_peak(k/k_reh=100) shifts from 5.32e-4 Hz (sub-mHz edge in v6) into 1.33e-3 Hz (mHz band)",
            "ET_CE_Hz_kHz": "Not visible (requires T_reh >> 10^5 GeV)",
        },
        "epoch_snr_m6_gw_conservative": {str(ep): mat_v7_r0["M6"][str(ep)]["snr_gw"] for ep in EPOCHS},
        "enhanced_mHz_scenario_note": "If LISA mHz entry lifts amplitude from 4e-13 to 1e-12, M6 2050 GW SNR rises from 0.80 to 2.00 (total SNR 2.14, DISCERNIBLE).",
    }

    # 6. Direct cell-by-cell diff: v6 -> v7 (rho=0.0)
    diff_rows = []
    for mk in rows_v7:
        for ep in EPOCHS:
            ep_s = str(ep)
            s6 = mat_v6_r0[mk][ep_s]["snr_total"]
            s7 = mat_v7_r0[mk][ep_s]["snr_total"]
            ds = s7 - s6
            pct = (ds / s6 * 100.0) if s6 > 0 else 0.0
            diff_rows.append({
                "model": mk,
                "epoch": ep,
                "snr_v6": round(s6, 6),
                "snr_v7": round(s7, 6),
                "delta_snr": round(ds, 6),
                "delta_pct": round(pct, 4),
                "status_v6": mat_v6_r0[mk][ep_s]["status"],
                "status_v7": mat_v7_r0[mk][ep_s]["status"],
                "status_changed": (mat_v6_r0[mk][ep_s]["status"] != mat_v7_r0[mk][ep_s]["status"]),
            })

    # 7. Write CSVs
    with open(os.path.join(OUT_DIR, "matrix_v7_full.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "epoch", "name", "snr_cmb", "snr_dd", "snr_gw", "snr_other",
            "snr_total", "status", "note"
        ])
        w.writeheader()
        for mk in rows_v7:
            for ep in EPOCHS:
                r = dict(mat_v7_r0[mk][str(ep)])
                r["model"] = mk
                r["epoch"] = ep
                w.writerow(r)

    with open(os.path.join(OUT_DIR, "matrix_v6_vs_v7_diff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diff_rows[0].keys()))
        w.writeheader()
        w.writerows(diff_rows)

    with open(os.path.join(OUT_DIR, "corr_sensitivity_rho_v7.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(corr_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(corr_csv_rows)

    with open(os.path.join(OUT_DIR, "m2_fN_sensitivity_v7.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(m2_fn_rows[0].keys()))
        w.writeheader()
        w.writerows(m2_fn_rows)

    # 8. Write master JSON
    payload = {
        "metadata": {
            "track": "W48-A6",
            "matrix_version": "v7",
            "baseline_diff_version": "v6 (loaded directly from w47_a6_matrix_v6_results.json)",
            "v6_json_path": V6_JSON_PATH,
            "epochs": EPOCHS,
            "rho_sweep": RHO_SWEEP,
            "n_models_physical": 9,
            "n_rows_total_incl_m7_fixed": 10,
            "ei_threshold_sigma": 1.0,
            "ei_label": "EMPIRICALLY_INDISTINGUISHABLE",
            "wave47_locked_inputs": {
                "M2_T8_source": "W47-A1 (x_end=4000)",
                "M2_T8_m_chi_GeV": M2_W47_M_CHI_GEV,
                "M2_T8_sigma_SI_fN_028_cm2": M2_W47_SIGMA_FN[0.28],
                "M2_T8_sigma_SI_fN_030_cm2": M2_W47_SIGMA_FN[0.30],
                "M2_T8_sigma_SI_fN_032_cm2": M2_W47_SIGMA_FN[0.32],
                "M1_T7_source": "W47-A4 (Scheme II 1-loop finite matching)",
                "M1_T7_shift_pct": -32.15,
                "M1_T7_err_pct": 0.48,
                "M8_R3_source": "W47-A2 (exact self-consistent slow-roll)",
                "M8_R3_n_s": M8_W47["n_s"],
                "M8_R3_r": M8_W47["r"],
                "M8_R3_alpha_s": M8_W47["alpha_s"],
                "M8_R3_y_crit": M8_W47["y_crit"],
                "EMD_M6_M7_source": "W47-A3 (672-point exact 3-eq Radau boundary)",
                "EMD_T_reh_max_GeV": EMD_W47_T_REH_MAX_GEV,
                "EMD_m_S_min_at_500GeV_TeV": list(EMD_W47_MS_MIN_AT_500_TEV),
                "EMD_xlzd_area_pct_range": list(EMD_W47_AREA_FRAC_PCT),
            },
        },
        "ei_counts_v6_rho0": v6_ei_r0,
        "ei_counts_v7_rho0": {"of_40_10row": ei7_10_r0, "of_36_9row": ei7_9_r0},
        "v6_corr_sensitivity_audit": v6_corr_audit,
        "corr_sensitivity_audit_v7": {
            k: {
                "ei_count_10row_of_40": v["ei_count_10row_of_40"],
                "ei_count_9row_of_36": v["ei_count_9row_of_36"],
            } for k, v in corr_audit.items()
        },
        "m2_fN_sensitivity_v7": m2_fn_rows,
        "m2_all_three_fN_strictly_ei_in_2050": all_three_fn_ei_2050,
        "m1_t7_scheme_ii_w47": {
            "sigma_tree_cm2": M1_TREE_SIGMA,
            "sigma_scheme_ii_v6_cm2": v6_payload["m1_t7_scheme_ii"]["sigma_scheme_ii_cm2"],
            "sigma_scheme_ii_v7_cm2": M1_W47_SIGMA,
            "sigma_scheme_ii_v7_err_cm2": M1_W47_SIGMA_ERR,
            "shift_pct_v6": -30.19,
            "err_pct_v6": 4.19,
            "shift_pct_v7": -32.15,
            "err_pct_v7": 0.48,
            "err_reduction_factor": round(4.19 / 0.48, 2),
        },
        "m8_r3_vs_starobinsky_v7": m8_detail,
        "emd_poltergeist_check_v7": poltergeist_check,
        "matrix_v6_rho0": mat_v6_r0,
        "matrix_v7_rho0": mat_v7_r0,
        "diff_v6_vs_v7": diff_rows,
    }
    json_path = os.path.join(OUT_DIR, "w48_a6_matrix_v7_results.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    # 9. Verification summary printout
    print("=== W48-A6 MATRIX v7 VERIFICATION ===")
    print(f"Loaded v6 directly from: {V6_JSON_PATH}")
    print(f"Saved v7 directory:      {OUT_DIR}")
    print(f"EI counts (rho=0.0): v6={v6_ei_r0['of_40_10row']}/40 ({v6_ei_r0['of_36_9row']}/36) -> v7={ei7_10_r0}/40 ({ei7_9_r0}/36)")

    print("\n--- M2 (T8) Higgs Resonance f_N Sensitivity (W47-A1, x_end=4000, 62.600 GeV) ---")
    for r in m2_fn_rows:
        print(f"  f_N={r['f_N']:.2f} | sigma_SI={r['sigma_SI_cm2']:.3e} cm^2 | "
              f"2028={r['snr_2028']:.4f} ({r['status_2028']}) | "
              f"2035={r['snr_2035']:.4f} ({r['status_2035']}) | "
              f"2042={r['snr_2042']:.4f} ({r['status_2042']}) | "
              f"2050={r['snr_2050']:.4f} ({r['status_2050']})")
    print(f"  CHECK ALL THREE f_N STRICTLY <1sigma IN 2050: {all_three_fn_ei_2050}")

    print("\n--- M1 (T7) Scheme II 1-Loop Finite Matching (W47-A4: -32.15% +- 0.48%) ---")
    print(f"  tree={M1_TREE_SIGMA:.4e} | v6={v6_payload['m1_t7_scheme_ii']['sigma_scheme_ii_cm2']:.4e} "
          f"(-30.19%+-4.19%) -> v7={M1_W47_SIGMA:.4e} +- {M1_W47_SIGMA_ERR:.4e} (-32.15%+-0.48%)")

    print("\n--- M8_R3 (W47-A2, y_crit=+12500.0) vs Starobinsky Baseline ---")
    for ep in EPOCHS:
        d = m8_detail[str(ep)]
        print(f"  {ep} ({d['label']}): dns/s={d['snr_1d_ns']:.4f}, dr/s={d['snr_1d_r']:.4f}, "
              f"das/s={d['snr_1d_alpha_s']:.4f} | uncorr={d['snr_4d_uncorr']:.4f}, "
              f"corr={d['snr_4d_corr']:.4f} ({d['status_corr']})")

    print("\n--- M6/M7 EMD (W47-A3 672-pt boundary, T_reh <= 500 GeV) ---")
    print(f"  m_S_min(500 GeV) = {EMD_W47_MS_MIN_AT_500_TEV[0]:.1f}-{EMD_W47_MS_MIN_AT_500_TEV[1]:.1f} TeV | "
          f"XLZD survival area = {EMD_W47_AREA_FRAC_PCT[0]:.2f}-{EMD_W47_AREA_FRAC_PCT[1]:.2f}%")
    print(f"  f_reh(500 GeV)={F_REH_500:.3e} Hz | f_peak(k/k_reh=100)={F_PEAK_500_SUB100:.3e} Hz (vs v6 5.320e-04 Hz)")

    print("\n--- Matrix v7 (10 rows x 4 epochs, rho=0.0) ---")
    print(f"{'Model':<10} | {'2028':>12} | {'2035':>12} | {'2042':>12} | {'2050':>12}")
    print("-" * 68)
    for mk in rows_v7:
        cells = []
        for ep in EPOCHS:
            v = mat_v7_r0[mk][str(ep)]
            tag = " EI" if v["status"] == "EMPIRICALLY_INDISTINGUISHABLE" else "   "
            cells.append(f"{v['snr_total']:>9.4f}{tag}")
        print(f"{mk:<10} | " + " | ".join(cells))

    print("\n--- Exact v6 -> v7 Diff (changed cells only) ---")
    changed = [d for d in diff_rows if abs(d["delta_snr"]) > 1e-6]
    for d in changed:
        flip_str = " [STATUS FLIP]" if d["status_changed"] else ""
        print(f"  {d['model']:<6} @ {d['epoch']}: {d['snr_v6']:>10.4f} -> {d['snr_v7']:>10.4f} "
              f"(delta={d['delta_snr']:>+9.4f}, {d['delta_pct']:>+7.2f}%){flip_str}")

    print("\n--- Systematic Correlation Sensitivity (rho in {0.0, 0.3, 0.5}) ---")
    for rho in RHO_SWEEP:
        ca7 = corr_audit[str(rho)]
        ca6 = v6_corr_audit[str(rho)]
        print(f"  rho={rho:.1f}: v6 EI={ca6['ei_count_10row_of_40']}/40 ({ca6['ei_count_9row_of_36']}/36) "
              f"-> v7 EI={ca7['ei_count_10row_of_40']}/40 ({ca7['ei_count_9row_of_36']}/36)")
    cflips = [r for r in corr_csv_rows if r["flipped_vs_rho0"]]
    print(f"  v7 cells flipped vs rho=0.0: {len(cflips)}")
    for r in cflips:
        print(f"    rho={r['rho']:.1f} {r['model']}@{r['epoch']}: {r['snr_rho0']:.4f} -> {r['snr_rho']:.4f} ({r['status']})")

if __name__ == "__main__":
    main()
