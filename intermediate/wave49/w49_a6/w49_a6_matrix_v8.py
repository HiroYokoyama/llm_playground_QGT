#!/usr/bin/env python3
"""
Wave 49 Track W49-A6:
Correlated Multi-Messenger Forecast Matrix v8
(Full Wave 48 Synchronization + Collider Channel Audit)

Loads Matrix v7 directly from:
  /working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a6/w48_a6_matrix_v7_results.json
Loads W48-A2 EMD closure summary directly from:
  /working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a2/w48_a2_summary.json

Outputs saved to:
  /working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave49/w49_a6/
    - w49_a6_matrix_v8.py
    - w49_a6_matrix_v8_results.json
    - matrix_v8_full.csv
    - matrix_v7_vs_v8_diff.csv
    - corr_sensitivity_rho_v8.csv
    - m2_fN_collider_audit_v8.csv
    - m8_r3_stiff_starobinsky_v8.csv
"""

import csv
import json
import math
import os
import numpy as np
from scipy import linalg

V7_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a6"
V7_JSON_PATH = os.path.join(V7_DIR, "w48_a6_matrix_v7_results.json")
V7_PY_PATH = os.path.join(V7_DIR, "w48_a6_matrix_v7.py")
W48_A2_SUMMARY_PATH = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a2/w48_a2_summary.json"

OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave49/w49_a6"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Physical constants (identical to w48_a6_matrix_v7.py)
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

# 1-sigma marginalized CMB sensitivities (identical to v6/v7)
CMB_SIGMA = {
    2028: {"r": 1.80e-3, "n_s": 3.20e-3, "alpha_s": 4.50e-3, "dNeff": 0.060, "label": "SO+BICEP/Keck"},
    2035: {"r": 7.00e-4, "n_s": 2.40e-3, "alpha_s": 2.80e-3, "dNeff": 0.035, "label": "LiteBIRD+SO+Euclid"},
    2042: {"r": 4.00e-4, "n_s": 1.80e-3, "alpha_s": 1.90e-3, "dNeff": 0.025, "label": "LiteBIRD+CMB-S4+Euclid"},
    2050: {"r": 2.50e-4, "n_s": 1.20e-3, "alpha_s": 1.10e-3, "dNeff": 0.014, "label": "CMB-S4+CMB-HD"},
}

# CMB internal correlation matrix R_CMB for (n_s, r, alpha_s, dNeff) (identical to v6/v7)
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

# Direct Detection 90% CL upper limits (cm^2) (identical to v6/v7)
DD_UL90 = {
    2028: {"m60": 2.0e-48, "m500": 8.0e-48, "label": "LZ/XENONnT"},
    2035: {"m60": 5.0e-49, "m500": 2.0e-48, "label": "XLZD-Phase1"},
    2042: {"m60": 2.0e-49, "m500": 8.0e-49, "label": "XLZD-Full"},
    2050: {"m60": 1.0e-49, "m500": 4.0e-49, "label": "nu-Fog-Floor"},
}

# Collider BR(h -> inv) 95% CL upper limits (identical to v6/v7)
COLL_UL95 = {
    2028: {"ul": 0.080,  "label": "LHC-Run3"},
    2035: {"ul": 0.025,  "label": "HL-LHC"},
    2042: {"ul": 0.019,  "label": "HL-LHC-Comb"},
    2050: {"ul": 0.0026, "label": "FCC-ee/hh-proxy"},
}

# Axion haloscope representative KSVZ SNR (identical to v6/v7)
AXION_SNR = {2028: 0.6, 2035: 4.2, 2042: 7.5, 2050: 10.0}

# GW sensitivity (peak Omega_GW h^2 1-sigma equivalent) by epoch & band (identical to v6/v7)
GW_BANDS_1SIG = {
    2028: {"pta": 1.0e-9,  "lisa": None,     "decihz": None,     "et_ce": 1.0e-8},
    2035: {"pta": 2.0e-10, "lisa": 1.0e-11,  "decihz": None,     "et_ce": 2.0e-9},
    2042: {"pta": 5.0e-11, "lisa": 1.0e-12,  "decihz": 1.0e-13,  "et_ce": 5.0e-10},
    2050: {"pta": 1.0e-11, "lisa": 5.0e-13,  "decihz": 1.0e-15,  "et_ce": 1.0e-10},
}

# Starobinsky baseline (N = 57 e-folds) (identical to v6/v7)
N_STAR = 57.0
STAROBINSKY = {
    "n_s": 0.9650,
    "r": 3.70e-3,
    "alpha_s": -2.0 / (N_STAR ** 2),  # -6.155740e-4
    "dNeff": 0.003,
}

# ---------------------------------------------------------------------------
# Wave 48 Locked Inputs for Matrix v8
# ---------------------------------------------------------------------------
# W48-A3: T7 / M1 canonical shift at 20 TeV
T7_W48_SHIFT = -0.3968   # -39.68%
T7_W48_ERR   =  0.0047   # +- 0.47%
T7_W48_M_REF_TEV = 20.0

# W48-A1: M2 / T8 Higgs resonance global min at x_end=15000, m_chi=62.600 GeV
M2_W48_SIGMA_FN = {
    0.28: 2.161e-50,
    0.30: 2.481e-50,
    0.32: 2.823e-50,
}
M2_W48_M_CHI_GEV = 62.600
M2_W48_X_END = 15000

# W48-A7: Collider channel check for M2 (2050 FCC-ee / FCC-hh upper bounds)
M2_FCCEE_BR_HSS_SNR_UB = 0.002   # < 0.002 sigma
M2_FCCHH_DKL_SNR_UB = 0.04       # < 0.04 sigma
M2_COLL_COMBINED_SNR_UB_2050 = math.sqrt(M2_FCCEE_BR_HSS_SNR_UB ** 2 + M2_FCCHH_DKL_SNR_UB ** 2)

# W48-A4: M8_R3 exact self-consistent slow-roll & stiff-reheating Starobinsky non-degeneracy
M8_W48 = {
    "n_s": 0.97423,
    "r": 0.00539,
    "alpha_s": -0.000940,
    "dNeff": 0.003,
    "y_crit": 12500.0,
}
STIFF_STAROBINSKY_R = 0.00192  # W48-A4 stiff-reheating Starobinsky benchmark

# W48-A2: M6 / M7 EMD closure ceiling (m_S = 35 TeV)
EMD_W48_MS_MAX_TEV = 35.0
EMD_W48_T_REH_ABS_MAX_LOW_GEV = 956.0
EMD_W48_T_REH_ABS_MAX_HIGH_GEV = 1025.0

# ---------------------------------------------------------------------------
# Helper functions (identical math to w48_a6_matrix_v7.py)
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
M1_W48_SIGMA = M1_TREE_SIGMA * (1.0 + T7_W48_SHIFT)
M1_W48_SIGMA_ERR = M1_TREE_SIGMA * T7_W48_ERR

F_REH_956 = poltergeist_peak_freq_hz(EMD_W48_T_REH_ABS_MAX_LOW_GEV)
F_REH_1025 = poltergeist_peak_freq_hz(EMD_W48_T_REH_ABS_MAX_HIGH_GEV)
F_PEAK_956_SUB100 = 100.0 * F_REH_956
F_PEAK_1025_SUB100 = 100.0 * F_REH_1025
F_PEAK_956_SUB1E4 = 1.0e4 * F_REH_956
F_PEAK_1025_SUB1E4 = 1.0e4 * F_REH_1025

def build_v8_channels():
    rows = {}
    for ep in EPOCHS:
        dd_1sig_m60  = DD_UL90[ep]["m60"] / Z_90
        dd_1sig_m500 = DD_UL90[ep]["m500"] / Z_90

        # M1 / T7: W48-A3 canonical (-39.68% +- 0.47% at 20 TeV)
        m1_dd = M1_W48_SIGMA / dd_1sig_m500
        m1_cmb = cmb_4d_snr(np.array([0.0001, STAROBINSKY["r"], 0.0, 0.003]), ep)
        rows.setdefault("M1", {})[ep] = {
            "name": "M1 (T7): Starobinsky + Thermal Singlet (W48-A3 canonical, 20 TeV)",
            "snr_cmb": m1_cmb, "snr_dd": m1_dd, "snr_gw": 0.0, "snr_other": 0.0,
            "note": f"sigma_SI={M1_W48_SIGMA:.3e} cm^2 (W48-A3 -39.68%+-0.47% at 20 TeV)",
        }

        # M2 / T8: W48-A1 asymptotic (x_end=15000, 62.600 GeV, f_N=0.30) + W48-A7 collider UB at 2050
        m2_sig = M2_W48_SIGMA_FN[0.30]
        m2_dd = m2_sig / dd_1sig_m60
        m2_coll_ub = M2_COLL_COMBINED_SNR_UB_2050 if ep == 2050 else 0.0
        rows.setdefault("M2", {})[ep] = {
            "name": "M2 (T8): Higgs Resonance fBE (W48-A1 x_end=15000 + W48-A7 Collider)",
            "snr_cmb": 0.0, "snr_dd": m2_dd, "snr_gw": 0.0, "snr_other": m2_coll_ub,
            "note": (
                f"sigma_SI={m2_sig:.3e} cm^2 (f_N=0.30); "
                + ("FCC-ee BR(h->SS)<0.002s, FCC-hh dkl<0.04s UB incl." if ep == 2050 else "DD only (pre-FCC)")
            ),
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

        # M6: EMD Surviving Boundary (W48-A2: T_reh^{abs-max} = 956-1025 GeV at m_S=35 TeV)
        omega_gw_polt = 4.0e-13
        gw_1sig_lisa = GW_BANDS_1SIG[ep]["lisa"]
        m6_snr_gw = (omega_gw_polt / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
        m6_cmb = cmb_4d_snr(np.array([-0.00045, 0.0, 0.0, 0.002]), ep)
        rows.setdefault("M6", {})[ep] = {
            "name": "M6: EMD Surviving Boundary (W48-A2, T_reh<=956-1025 GeV)",
            "snr_cmb": m6_cmb, "snr_dd": 0.0, "snr_gw": m6_snr_gw, "snr_other": 0.0,
            "note": f"W48-A2 closure ceiling T_reh^abs-max=956-1025 GeV (m_S=35 TeV); f_peak~{F_PEAK_956_SUB100:.2e}-{F_PEAK_1025_SUB100:.2e} Hz",
        }

        # M7: EMD Marginalized* (W48-A2: T_reh^{abs-max} = 956-1025 GeV at m_S=35 TeV)
        m7_cmb = {2028: 0.180, 2035: 0.250, 2042: 0.310, 2050: 0.376}[ep]
        omega_gw_marg = 2.0e-13
        m7_gw = (omega_gw_marg / gw_1sig_lisa) if gw_1sig_lisa is not None else 0.0
        rows.setdefault("M7", {})[ep] = {
            "name": "M7: EMD Marginalized* (W48-A2, T_reh<=956-1025 GeV)",
            "snr_cmb": m7_cmb, "snr_dd": 0.0, "snr_gw": m7_gw, "snr_other": 0.0,
            "note": "W48-A2 marginalized EMD (T_reh^abs-max=956-1025 GeV, m_S=35 TeV); sub-1sigma across all epochs",
        }

        # M8_R3: W48-A4 exact self-consistent slow-roll (non-degenerate vs stiff Starobinsky r=0.00192)
        dtheta_m8 = np.array([
            M8_W48["n_s"] - STAROBINSKY["n_s"],
            M8_W48["r"] - STAROBINSKY["r"],
            M8_W48["alpha_s"] - STAROBINSKY["alpha_s"],
            M8_W48["dNeff"] - STAROBINSKY["dNeff"],
        ], dtype=float)
        m8_cmb = cmb_4d_snr(dtheta_m8, ep)
        rows.setdefault("M8_R3", {})[ep] = {
            "name": "M8_R3: R+a2 R^2+a3 R^3 (W48-A4, r=0.00539 vs stiff 0.00192)",
            "snr_cmb": m8_cmb, "snr_dd": 0.0, "snr_gw": 0.0, "snr_other": 0.0,
            "note": f"n_s={M8_W48['n_s']}, r={M8_W48['r']}, alpha_s={M8_W48['alpha_s']:.6f}; non-deg vs stiff-reh Starobinsky (r=0.00192)",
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
    # 0. Load Matrix v7 directly from disk
    with open(V7_JSON_PATH, "r") as f:
        v7_payload = json.load(f)
    mat_v7_r0 = v7_payload["matrix_v7_rho0"]
    v7_ei_r0 = v7_payload["ei_counts_v7_rho0"]
    v7_corr_audit = v7_payload["corr_sensitivity_audit_v7"]

    # Load W48-A2 summary JSON from disk
    with open(W48_A2_SUMMARY_PATH, "r") as f:
        w48_a2_loaded = json.load(f)

    # 1. Build & evaluate Matrix v8
    rows_v8 = build_v8_channels()
    mat_v8_r0, ei8_10_r0, ei8_9_r0 = evaluate_matrix(rows_v8, rho=0.0)

    # 2. Systematic correlation sensitivity audit: rho in {0.0, 0.3, 0.5}
    corr_audit = {}
    corr_csv_rows = []
    for rho in RHO_SWEEP:
        m_r, ei10, ei9 = evaluate_matrix(rows_v8, rho=rho)
        corr_audit[str(rho)] = {
            "ei_count_10row_of_40": ei10,
            "ei_count_9row_of_36": ei9,
            "matrix": m_r,
        }
        for mk in rows_v8:
            for ep in EPOCHS:
                s0 = mat_v8_r0[mk][str(ep)]["snr_total"]
                sr = m_r[mk][str(ep)]["snr_total"]
                pct = ((sr - s0) / s0 * 100.0) if s0 > 0 else 0.0
                flipped = (m_r[mk][str(ep)]["status"] != mat_v8_r0[mk][str(ep)]["status"])
                corr_csv_rows.append({
                    "rho": rho, "model": mk, "epoch": ep,
                    "snr_rho0": round(s0, 4), "snr_rho": round(sr, 4),
                    "delta_pct": round(pct, 3),
                    "status": m_r[mk][str(ep)]["status"],
                    "flipped_vs_rho0": flipped,
                })

    # 3. M2 f_N sensitivity in {0.28, 0.30, 0.32} + W48-A7 collider channel audit
    m2_fn_rows = []
    all_three_fn_ei_2050_dd = True
    all_three_fn_ei_2050_dd_coll = True
    for fn in [0.28, 0.30, 0.32]:
        sig = M2_W48_SIGMA_FN[fn]
        row = {
            "f_N": fn,
            "sigma_SI_cm2": sig,
            "ratio_vs_fN030_sq": round((fn / 0.30) ** 2, 6),
        }
        for ep in EPOCHS:
            dd_1sig = DD_UL90[ep]["m60"] / Z_90
            snr_dd = sig / dd_1sig
            st_dd = label_ei(snr_dd)
            row[f"snr_dd_{ep}"] = round(snr_dd, 4)
            row[f"status_dd_{ep}"] = st_dd
            if ep == 2050:
                snr_dd_coll = math.sqrt(snr_dd ** 2 + M2_COLL_COMBINED_SNR_UB_2050 ** 2)
                st_dd_coll = label_ei(snr_dd_coll)
                row["fccee_br_hss_snr_ub_2050"] = M2_FCCEE_BR_HSS_SNR_UB
                row["fcchh_dkl_snr_ub_2050"] = M2_FCCHH_DKL_SNR_UB
                row["coll_combined_snr_ub_2050"] = round(M2_COLL_COMBINED_SNR_UB_2050, 6)
                row["snr_dd_plus_coll_ub_2050"] = round(snr_dd_coll, 4)
                row["status_dd_plus_coll_2050"] = st_dd_coll
                if st_dd != "EMPIRICALLY_INDISTINGUISHABLE":
                    all_three_fn_ei_2050_dd = False
                if st_dd_coll != "EMPIRICALLY_INDISTINGUISHABLE":
                    all_three_fn_ei_2050_dd_coll = False
        m2_fn_rows.append(row)

    # 4. M8_R3 non-degeneracy audit vs standard Starobinsky (r=0.00370) AND stiff-reheating Starobinsky (r=0.00192)
    m8_stiff_rows = []
    for ep in EPOCHS:
        s = CMB_SIGMA[ep]
        # vs standard Starobinsky (4D correlated)
        dns = M8_W48["n_s"] - STAROBINSKY["n_s"]
        dr_std = M8_W48["r"] - STAROBINSKY["r"]
        das = M8_W48["alpha_s"] - STAROBINSKY["alpha_s"]
        dne = M8_W48["dNeff"] - STAROBINSKY["dNeff"]
        snr_4d_std = cmb_4d_snr(np.array([dns, dr_std, das, dne]), ep)
        # vs stiff-reheating Starobinsky (1D tensor channel r=0.00539 vs r=0.00192)
        dr_stiff = M8_W48["r"] - STIFF_STAROBINSKY_R
        snr_1d_r_std = abs(dr_std) / s["r"]
        snr_1d_r_stiff = abs(dr_stiff) / s["r"]
        m8_stiff_rows.append({
            "epoch": ep,
            "label": s["label"],
            "sigma_r": s["r"],
            "m8_r3_r": M8_W48["r"],
            "starobinsky_std_r": STAROBINSKY["r"],
            "starobinsky_stiff_r": STIFF_STAROBINSKY_R,
            "delta_r_vs_std": round(dr_std, 6),
            "delta_r_vs_stiff": round(dr_stiff, 6),
            "snr_1d_r_vs_std": round(snr_1d_r_std, 4),
            "snr_1d_r_vs_stiff": round(snr_1d_r_stiff, 4),
            "snr_4d_corr_vs_std": round(snr_4d_std, 4),
            "status_vs_stiff_1d_r": label_ei(snr_1d_r_stiff),
            "non_degenerate_vs_stiff": (snr_1d_r_stiff >= 1.0),
        })

    # 5. EMD Poltergeist GW check (W48-A2 closure ceiling at m_S = 35 TeV)
    per_delta_w48 = []
    for row in w48_a2_loaded["results_by_delta"]:
        c = row["closure_curves"]["w47_a4_central"]
        per_delta_w48.append({
            "delta": row["delta"],
            "m_s_tev": c["m_s_tev"][-1],
            "T_reh_abs_max_gev": round(c["T_reh_max_gev"][-1], 2),
            "binding_constraint": c["binding_constraint"][-1],
        })

    poltergeist_check_v8 = {
        "source": "W48-A2 (w48_a2_summary.json, w47_a4_central curve)",
        "m_s_max_TeV": EMD_W48_MS_MAX_TEV,
        "T_reh_abs_max_GeV_range": [EMD_W48_T_REH_ABS_MAX_LOW_GEV, EMD_W48_T_REH_ABS_MAX_HIGH_GEV],
        "per_delta_summary": per_delta_w48,
        "f_reh_Hz_range": [F_REH_956, F_REH_1025],
        "f_peak_Hz_kratio_100_range": [F_PEAK_956_SUB100, F_PEAK_1025_SUB100],
        "f_peak_Hz_kratio_1e4_range": [F_PEAK_956_SUB1E4, F_PEAK_1025_SUB1E4],
        "v7_comparison_f_peak_kratio_100_Hz": v7_payload["emd_poltergeist_check_v7"]["f_peak_Hz_kratio_100"],
        "frequency_shift_factor_vs_v7_range": [
            round(EMD_W48_T_REH_ABS_MAX_LOW_GEV / 500.0, 3),
            round(EMD_W48_T_REH_ABS_MAX_HIGH_GEV / 500.0, 3),
        ],
        "band_assessment": {
            "PTA_nHz": "Lower tail remains compatible",
            "LISA_mHz": "f_peak(k/k_reh=100) shifts from 1.33e-3 Hz (v7) to 2.54e-3 - 2.73e-3 Hz (deep in LISA mHz bucket)",
            "ET_CE_Hz_kHz": "Not visible (requires T_reh >> 10^5 GeV)",
        },
        "epoch_snr_m6_gw_conservative": {str(ep): mat_v8_r0["M6"][str(ep)]["snr_gw"] for ep in EPOCHS},
        "enhanced_mHz_scenario_note": "If LISA mHz peak lifts amplitude from 4e-13 to 1e-12, M6 2050 GW SNR rises from 0.80 to 2.00 (total SNR 2.14, DISCERNIBLE).",
    }

    # 6. Direct cell-by-cell diff: v7 -> v8 (rho=0.0)
    diff_rows = []
    for mk in rows_v8:
        for ep in EPOCHS:
            ep_s = str(ep)
            s7 = mat_v7_r0[mk][ep_s]["snr_total"]
            s8 = mat_v8_r0[mk][ep_s]["snr_total"]
            ds = s8 - s7
            pct = (ds / s7 * 100.0) if s7 > 0 else 0.0
            diff_rows.append({
                "model": mk,
                "epoch": ep,
                "snr_v7": round(s7, 6),
                "snr_v8": round(s8, 6),
                "delta_snr": round(ds, 6),
                "delta_pct": round(pct, 4),
                "status_v7": mat_v7_r0[mk][ep_s]["status"],
                "status_v8": mat_v8_r0[mk][ep_s]["status"],
                "status_changed": (mat_v7_r0[mk][ep_s]["status"] != mat_v8_r0[mk][ep_s]["status"]),
            })

    # 7. Write CSVs
    with open(os.path.join(OUT_DIR, "matrix_v8_full.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "epoch", "name", "snr_cmb", "snr_dd", "snr_gw", "snr_other",
            "snr_total", "status", "note"
        ])
        w.writeheader()
        for mk in rows_v8:
            for ep in EPOCHS:
                r = dict(mat_v8_r0[mk][str(ep)])
                r["model"] = mk
                r["epoch"] = ep
                w.writerow(r)

    with open(os.path.join(OUT_DIR, "matrix_v7_vs_v8_diff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diff_rows[0].keys()))
        w.writeheader()
        w.writerows(diff_rows)

    with open(os.path.join(OUT_DIR, "corr_sensitivity_rho_v8.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(corr_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(corr_csv_rows)

    with open(os.path.join(OUT_DIR, "m2_fN_collider_audit_v8.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(m2_fn_rows[0].keys()))
        w.writeheader()
        w.writerows(m2_fn_rows)

    with open(os.path.join(OUT_DIR, "m8_r3_stiff_starobinsky_v8.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(m8_stiff_rows[0].keys()))
        w.writeheader()
        w.writerows(m8_stiff_rows)

    # 8. Write master JSON
    payload = {
        "metadata": {
            "track": "W49-A6",
            "matrix_version": "v8",
            "baseline_diff_version": "v7 (loaded directly from w48_a6_matrix_v7_results.json)",
            "v7_json_path": V7_JSON_PATH,
            "w48_a2_summary_path": W48_A2_SUMMARY_PATH,
            "epochs": EPOCHS,
            "rho_sweep": RHO_SWEEP,
            "n_models_physical": 9,
            "n_rows_total_incl_m7_fixed": 10,
            "ei_threshold_sigma": 1.0,
            "ei_label": "EMPIRICALLY_INDISTINGUISHABLE",
            "wave48_locked_inputs": {
                "M1_T7_source": "W48-A3 canonical (20 TeV)",
                "M1_T7_shift_pct": -39.68,
                "M1_T7_err_pct": 0.47,
                "M1_T7_m_ref_TeV": T7_W48_M_REF_TEV,
                "M2_T8_source": "W48-A1 asymptotic (x_end=15000)",
                "M2_T8_m_chi_GeV": M2_W48_M_CHI_GEV,
                "M2_T8_sigma_SI_fN_028_cm2": M2_W48_SIGMA_FN[0.28],
                "M2_T8_sigma_SI_fN_030_cm2": M2_W48_SIGMA_FN[0.30],
                "M2_T8_sigma_SI_fN_032_cm2": M2_W48_SIGMA_FN[0.32],
                "M2_collider_source": "W48-A7",
                "M2_fccee_br_hss_snr_ub": M2_FCCEE_BR_HSS_SNR_UB,
                "M2_fcchh_dkl_snr_ub": M2_FCCHH_DKL_SNR_UB,
                "M2_coll_combined_snr_ub_2050": round(M2_COLL_COMBINED_SNR_UB_2050, 6),
                "EMD_M6_M7_source": "W48-A2 closure ceiling (m_S=35 TeV)",
                "EMD_T_reh_abs_max_GeV_range": [EMD_W48_T_REH_ABS_MAX_LOW_GEV, EMD_W48_T_REH_ABS_MAX_HIGH_GEV],
                "M8_R3_source": "W48-A4 non-degeneracy vs stiff-reheating Starobinsky",
                "M8_R3_r": M8_W48["r"],
                "stiff_starobinsky_r": STIFF_STAROBINSKY_R,
            },
        },
        "ei_counts_v7_rho0": v7_ei_r0,
        "ei_counts_v8_rho0": {"of_40_10row": ei8_10_r0, "of_36_9row": ei8_9_r0},
        "v7_corr_sensitivity_audit": v7_corr_audit,
        "corr_sensitivity_audit_v8": {
            k: {
                "ei_count_10row_of_40": v["ei_count_10row_of_40"],
                "ei_count_9row_of_36": v["ei_count_9row_of_36"],
            } for k, v in corr_audit.items()
        },
        "m1_t7_canonical_w48": {
            "sigma_tree_cm2": M1_TREE_SIGMA,
            "sigma_v7_cm2": v7_payload["m1_t7_scheme_ii_w47"]["sigma_scheme_ii_v7_cm2"],
            "sigma_v8_cm2": M1_W48_SIGMA,
            "sigma_v8_err_cm2": M1_W48_SIGMA_ERR,
            "shift_pct_v7": -32.15,
            "err_pct_v7": 0.48,
            "shift_pct_v8": -39.68,
            "err_pct_v8": 0.47,
            "ratio_v8_over_v7": round((1.0 + T7_W48_SHIFT) / (1.0 - 0.3215), 6),
        },
        "m2_fN_collider_audit_v8": m2_fn_rows,
        "m2_all_three_fN_strictly_ei_2050_dd": all_three_fn_ei_2050_dd,
        "m2_all_three_fN_strictly_ei_2050_dd_plus_collider": all_three_fn_ei_2050_dd_coll,
        "m8_r3_vs_stiff_starobinsky_v8": m8_stiff_rows,
        "emd_poltergeist_check_v8": poltergeist_check_v8,
        "matrix_v7_rho0": mat_v7_r0,
        "matrix_v8_rho0": mat_v8_r0,
        "diff_v7_vs_v8": diff_rows,
    }
    json_path = os.path.join(OUT_DIR, "w49_a6_matrix_v8_results.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    # 9. Verification printout
    print("=== W49-A6 MATRIX v8 VERIFICATION ===")
    print(f"Loaded v7 directly from: {V7_JSON_PATH}")
    print(f"Loaded W48-A2 from:      {W48_A2_SUMMARY_PATH}")
    print(f"Saved v8 directory:      {OUT_DIR}")
    print(f"EI counts (rho=0.0): v7={v7_ei_r0['of_40_10row']}/40 ({v7_ei_r0['of_36_9row']}/36) -> v8={ei8_10_r0}/40 ({ei8_9_r0}/36)")

    print("\n--- M1 (T7) W48-A3 Canonical (-39.68% +- 0.47% at 20 TeV) ---")
    print(f"  tree={M1_TREE_SIGMA:.4e} | v7={payload['m1_t7_canonical_w48']['sigma_v7_cm2']:.4e} (-32.15%+-0.48%) "
          f"-> v8={M1_W48_SIGMA:.4e} +- {M1_W48_SIGMA_ERR:.4e} (-39.68%+-0.47%)")

    print("\n--- M2 (T8) Asymptotic (W48-A1 x_end=15000, 62.600 GeV) + W48-A7 Collider UB ---")
    for r in m2_fn_rows:
        print(f"  f_N={r['f_N']:.2f} | sigma_SI={r['sigma_SI_cm2']:.3e} | "
              f"2050 DD={r['snr_dd_2050']:.4f} ({r['status_dd_2050']}) | "
              f"2050 DD+Coll_UB={r['snr_dd_plus_coll_ub_2050']:.4f} ({r['status_dd_plus_coll_2050']})")
    print(f"  FCC-ee BR(h->SS) < {M2_FCCEE_BR_HSS_SNR_UB}s, FCC-hh dkl < {M2_FCCHH_DKL_SNR_UB}s -> combined coll UB = {M2_COLL_COMBINED_SNR_UB_2050:.6f}s")
    print(f"  ALL THREE f_N STRICTLY EI IN 2050 (DD):      {all_three_fn_ei_2050_dd}")
    print(f"  ALL THREE f_N STRICTLY EI IN 2050 (DD+COLL): {all_three_fn_ei_2050_dd_coll}")

    print("\n--- M6/M7 EMD Closure Ceiling (W48-A2, m_S = 35 TeV) ---")
    for d in per_delta_w48:
        print(f"  delta={d['delta']:.0f}: T_reh^abs-max={d['T_reh_abs_max_gev']:.2f} GeV ({d['binding_constraint']})")
    print(f"  f_peak(k/k_reh=100): {F_PEAK_956_SUB100:.3e} - {F_PEAK_1025_SUB100:.3e} Hz (vs v7 1.330e-03 Hz)")

    print("\n--- M8_R3 Non-Degeneracy vs Stiff-Reheating Starobinsky (W48-A4: r=0.00539 vs 0.00192) ---")
    for r in m8_stiff_rows:
        print(f"  {r['epoch']} ({r['label']}): sigma_r={r['sigma_r']:.2e} | "
              f"1D r vs std={r['snr_1d_r_vs_std']:.4f}s | 1D r vs stiff={r['snr_1d_r_vs_stiff']:.4f}s ({r['status_vs_stiff_1d_r']}) | "
              f"4D corr vs std={r['snr_4d_corr_vs_std']:.4f}s")

    print("\n--- Matrix v8 (10 rows x 4 epochs, rho=0.0) ---")
    print(f"{'Model':<10} | {'2028':>12} | {'2035':>12} | {'2042':>12} | {'2050':>12}")
    print("-" * 68)
    for mk in rows_v8:
        cells = []
        for ep in EPOCHS:
            v = mat_v8_r0[mk][str(ep)]
            tag = " EI" if v["status"] == "EMPIRICALLY_INDISTINGUISHABLE" else "   "
            cells.append(f"{v['snr_total']:>9.4f}{tag}")
        print(f"{mk:<10} | " + " | ".join(cells))

    print("\n--- Exact v7 -> v8 Diff (changed cells only) ---")
    changed = [d for d in diff_rows if abs(d["delta_snr"]) > 1e-6]
    for d in changed:
        flip_str = " [STATUS FLIP]" if d["status_changed"] else ""
        print(f"  {d['model']:<6} @ {d['epoch']}: {d['snr_v7']:>10.4f} -> {d['snr_v8']:>10.4f} "
              f"(delta={d['delta_snr']:>+9.4f}, {d['delta_pct']:>+7.2f}%){flip_str}")

    print("\n--- Systematic Correlation Sensitivity (rho in {0.0, 0.3, 0.5}) ---")
    for rho in RHO_SWEEP:
        ca8 = corr_audit[str(rho)]
        ca7 = v7_corr_audit[str(rho)]
        print(f"  rho={rho:.1f}: v7 EI={ca7['ei_count_10row_of_40']}/40 ({ca7['ei_count_9row_of_36']}/36) "
              f"-> v8 EI={ca8['ei_count_10row_of_40']}/40 ({ca8['ei_count_9row_of_36']}/36)")
    cflips = [r for r in corr_csv_rows if r["flipped_vs_rho0"]]
    print(f"  v8 cells flipped vs rho=0.0: {len(cflips)}")
    for r in cflips:
        print(f"    rho={r['rho']:.1f} {r['model']}@{r['epoch']}: {r['snr_rho0']:.4f} -> {r['snr_rho']:.4f} ({r['status']})")

if __name__ == "__main__":
    main()
