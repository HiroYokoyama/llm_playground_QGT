#!/usr/bin/env python3
"""
Wave 38 Track A8: Expanded 8x8 Multi-Messenger Experimental Matrix (2028-2050)
Including Curvaton M6 (k_eff >= 6) and Inverted-gamma Gauss-Bonnet M7.

Computes exact non-diagonal Fisher/Mahalanobis pairwise separations sigma_ij
and Asimov log-Bayes factors ln B_ij = 0.5 * sigma_ij^2 across epochs E1-E4.
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy import linalg

OUT_DIR = Path("/working_dir/c_d511b45443214f08")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Observable vector (8 observables)
# ---------------------------------------------------------------------------
OBSERVABLES = [
    "n_s",          # scalar spectral index [dimensionless]
    "r",            # tensor-to-scalar ratio [dimensionless]
    "n_T",          # tensor spectral index [dimensionless]
    "f_NL_local",   # local primordial non-Gaussianity [dimensionless]
    "kappa_lambda", # Higgs trilinear modifier lambda_hhh / lambda_SM [dimless]
    "delta_sig_ZH", # fractional shift in e+e- -> ZH cross section [%]
    "sigma_SI_DM",  # spin-independent DM-nucleon cross section [1e-47 cm^2]
    "Omega_GW",     # stochastic GW density h^2 Omega_GW at LISA/BBO [1e-16]
]

# ---------------------------------------------------------------------------
# 2. Models M0-M7
# ---------------------------------------------------------------------------
MODELS = {
    "M0": {
        "name": "Pure Starobinsky R^2 (Branch I baseline)",
        "k_eff": 2,
        "theta": np.array([0.9643, 0.00383, -0.00047875, 0.015, 1.000, 0.00, 0.00, 1.80]),
    },
    "M1": {
        "name": "Palatini R^2",
        "k_eff": 2,
        "theta": np.array([0.9643, 0.00001, -0.00000125, 0.015, 1.000, 0.00, 0.00, 0.005]),
    },
    "M2": {
        "name": "Singlet-R^2 (S_W35, Branch I EW-stabilized)",
        "k_eff": 4,
        "theta": np.array([0.9652, 0.00360, -0.00045000, 0.015, 1.120, -0.65, 3.20, 8500.0]),
    },
    "M3": {
        "name": "alpha-attractor + Singlet",
        "k_eff": 5,
        "theta": np.array([0.9645, 0.00115, -0.00014375, 0.015, 1.120, -0.65, 3.20, 8500.0]),
    },
    "M4": {
        "name": "IPL Hilltop + Singlet (Branch II)",
        "k_eff": 5,
        "theta": np.array([0.9660, 0.00035, -0.00004375, 0.014, 1.180, -1.10, 5.80, 14000.0]),
    },
    "M5": {
        "name": "Warm Linear Inflation (Branch III)",
        "k_eff": 4,
        "theta": np.array([0.9675, 0.00190, -0.00028000, -0.450, 1.000, 0.00, 0.00, 0.90]),
    },
    "M6": {
        "name": "Curvaton + R^2 + Singlet (k_eff>=6 conditional escape)",
        "k_eff": 6,
        # Prompt: n_s = 0.97535, r = 0.00245, f_NL^local in [-1.5, +8.0]
        # For R^2 inflaton sector with r_inf=0.00383 -> n_T = -0.00047875, r/(-8 n_T) = 0.640
        # Nominal f_NL^local = +2.50 (also scanned across [-1.5, +8.0])
        "theta": np.array([0.97535, 0.00245, -0.00047875, 2.500, 1.120, -0.65, 3.20, 8500.0]),
    },
    "M7": {
        "name": "Inverted-gamma Gauss-Bonnet (conditional escape)",
        "k_eff": 4,
        # Prompt: n_s = 0.9709, r = 0.0042, r/(-8 n_T) = 1.10 => n_T = -0.0042 / 8.8 = -0.00047727
        "theta": np.array([0.97090, 0.00420, -0.00047727, 0.012, 1.000, 0.00, 0.00, 2.00]),
    },
}

MODEL_IDS = list(MODELS.keys())
N_MOD = len(MODEL_IDS)
N_OBS = len(OBSERVABLES)

# ---------------------------------------------------------------------------
# 3. Experimental Epochs E1-E4 (1-sigma absolute uncertainties)
# ---------------------------------------------------------------------------
EPOCHS = {
    "E1": {
        "year": 2028.0,
        "label": "2028: SO + DESI + LZ24 + HL-LHC early",
        "sigma": np.array([0.0020, 0.0030, 0.05000, 3.50, 0.85, 100.0, 2.00, 1.0e6]),
    },
    "E2": {
        "year": 2034.0,  # midpoint of 2033-2035
        "label": "2033-2035: LiteBIRD + CMB-S4(early) + SPHEREx/Euclid + DARWIN",
        "sigma": np.array([0.0012, 0.0007, 0.01000, 0.50, 0.50, 100.0, 0.50, 1.0e5]),
    },
    "E3": {
        "year": 2041.0,
        "label": "2041: full CMB-S4 + LISA + HL-LHC final",
        "sigma": np.array([0.0008, 0.00035, 0.00200, 0.35, 0.25, 50.0, 0.35, 1000.0]),
    },
    "E4": {
        "year": 2048.5,  # midpoint of 2047-2050
        "label": "2047-2050: FCC-ee + BBO/DECIGO",
        "sigma": np.array([0.0006, 0.00010, 0.00004, 0.20, 0.05, 0.20, 0.20, 0.15]),
    },
}

EPOCH_IDS = list(EPOCHS.keys())

# ---------------------------------------------------------------------------
# 4. Non-diagonal 8x8 correlation matrix R
#    Includes realistic n_s-r, r-n_T, kappa_lambda-delta_sig_ZH, r/n_T-Omega_GW
# ---------------------------------------------------------------------------
R = np.eye(N_OBS, dtype=float)
pairs = [
    (0, 1, +0.35),  # n_s - r
    (1, 2, -0.55),  # r - n_T
    (0, 2, -0.18),  # n_s - n_T
    (0, 3, +0.12),  # n_s - f_NL_local
    (4, 5, -0.60),  # kappa_lambda - delta_sig_ZH
    (5, 6, +0.30),  # delta_sig_ZH - sigma_SI_DM
    (4, 6, -0.22),  # kappa_lambda - sigma_SI_DM
    (1, 7, +0.42),  # r - Omega_GW
    (2, 7, +0.38),  # n_T - Omega_GW
]
for i, j, val in pairs:
    R[i, j] = val
    R[j, i] = val

# Verify SPD
eigvals = linalg.eigvalsh(R)
det_R = float(linalg.det(R))
cond_R = float(eigvals.max() / eigvals.min())
assert eigvals.min() > 0, f"Correlation matrix R not SPD: min eig = {eigvals.min()}"

# Also verify 6-observable subset (excluding n_T, f_NL) for comparison with W37-A8
idx_6 = [0, 1, 4, 5, 6, 7]
R6 = R[np.ix_(idx_6, idx_6)]
eig6 = linalg.eigvalsh(R6)
det_R6 = float(linalg.det(R6))
cond_R6 = float(eig6.max() / eig6.min())

R_inv = linalg.inv(R)


def compute_matrices(models_dict, corr_inv, epochs_dict):
    """Compute 8x8 sigma_ij and ln B_ij matrices for each epoch."""
    results = {}
    for eid, edata in epochs_dict.items():
        sig = edata["sigma"]
        # C_inv = D^{-1} R^{-1} D^{-1}
        inv_sig = 1.0 / sig
        C_inv = np.outer(inv_sig, inv_sig) * corr_inv
        sigma_mat = np.zeros((N_MOD, N_MOD), dtype=float)
        lnB_mat = np.zeros((N_MOD, N_MOD), dtype=float)
        for i, mi in enumerate(MODEL_IDS):
            ti = models_dict[mi]["theta"]
            for j, mj in enumerate(MODEL_IDS):
                if i == j:
                    continue
                dt = ti - models_dict[mj]["theta"]
                chi2 = float(dt @ C_inv @ dt)
                s = math.sqrt(max(chi2, 0.0))
                sigma_mat[i, j] = s
                lnB_mat[i, j] = 0.5 * chi2
        results[eid] = {
            "year": edata["year"],
            "label": edata["label"],
            "sigma_ij": sigma_mat,
            "lnB_ij": lnB_mat,
        }
    return results


def interp_crossing_year(epoch_results, i, j, threshold):
    """Log-linear or linear interpolation of the calendar year where sigma_ij crosses threshold."""
    years = [epoch_results[eid]["year"] for eid in EPOCH_IDS]
    vals = [epoch_results[eid]["sigma_ij"][i, j] for eid in EPOCH_IDS]
    if vals[0] >= threshold:
        return f"<={years[0]:.1f} (E1)"
    for k in range(len(years) - 1):
        if vals[k] < threshold <= vals[k + 1]:
            # Linear interpolation in sigma
            frac = (threshold - vals[k]) / (vals[k + 1] - vals[k])
            yr = years[k] + frac * (years[k + 1] - years[k])
            return f"{yr:.1f}"
    return ">2050 (DEGENERATE)"


def main():
    # Nominal non-diagonal run
    nom = compute_matrices(MODELS, R_inv, EPOCHS)

    # Diagonal ablation (R = I)
    diag = compute_matrices(MODELS, np.eye(N_OBS), EPOCHS)

    # Sensitivity scan for M6 f_NL^local in [-1.5, +8.0] and worst-case f_NL^local = 0.015
    fnl_cases = {
        "worst_case_0.015": 0.015,
        "low_neg_1.5": -1.5,
        "nominal_pos_2.5": 2.5,
        "high_pos_8.0": 8.0,
    }
    fnl_scan = {}
    for cname, fnl_val in fnl_cases.items():
        mcopy = {k: {"name": v["name"], "k_eff": v["k_eff"], "theta": v["theta"].copy()} for k, v in MODELS.items()}
        mcopy["M6"]["theta"][3] = fnl_val
        res_c = compute_matrices(mcopy, R_inv, EPOCHS)
        fnl_scan[cname] = {
            "f_NL_local": fnl_val,
            "E4_min_sigma_M6_vs_others": float(min(res_c["E4"]["sigma_ij"][6, j] for j in range(N_MOD) if j != 6)),
            "E4_sigma_M6_by_partner": {
                MODEL_IDS[j]: round(float(res_c["E4"]["sigma_ij"][6, j]), 4)
                for j in range(N_MOD) if j != 6
            },
            "E3_sigma_M6_by_partner": {
                MODEL_IDS[j]: round(float(res_c["E3"]["sigma_ij"][6, j]), 4)
                for j in range(N_MOD) if j != 6
            },
            "year_5sigma_M6_M7": interp_crossing_year(res_c, 6, 7, 5.0),
            "year_5sigma_M6_M2": interp_crossing_year(res_c, 6, 2, 5.0),
            "year_5sigma_M6_M0": interp_crossing_year(res_c, 6, 0, 5.0),
        }

    # Exact separation years for all pairs (3-sigma and 5-sigma)
    crossing_3s = {}
    crossing_5s = {}
    degenerate_3s_2050 = []
    degenerate_5s_2050 = []
    for i in range(N_MOD):
        for j in range(i + 1, N_MOD):
            key = f"{MODEL_IDS[i]}-{MODEL_IDS[j]}"
            c3 = interp_crossing_year(nom, i, j, 3.0)
            c5 = interp_crossing_year(nom, i, j, 5.0)
            crossing_3s[key] = c3
            crossing_5s[key] = c5
            if nom["E4"]["sigma_ij"][i, j] < 3.0:
                degenerate_3s_2050.append({"pair": key, "sigma_E4": round(float(nom["E4"]["sigma_ij"][i, j]), 4)})
            if nom["E4"]["sigma_ij"][i, j] < 5.0:
                degenerate_5s_2050.append({"pair": key, "sigma_E4": round(float(nom["E4"]["sigma_ij"][i, j]), 4)})

    # Occam-adjusted ln B_ij (penalty -0.5 * Delta_k_eff * ln(N_eff), N_eff = 8 observables)
    occam_E4 = {}
    ln_Neff = math.log(N_OBS)
    for i, mi in enumerate(MODEL_IDS):
        for j, mj in enumerate(MODEL_IDS):
            if i == j:
                continue
            dk = MODELS[mi]["k_eff"] - MODELS[mj]["k_eff"]
            if i == 6 or j == 6 or i == 7 or j == 7:
                raw_lnB = float(nom["E4"]["lnB_ij"][i, j])
                adj_lnB = raw_lnB - 0.5 * dk * ln_Neff
                occam_E4[f"{mi}_vs_{mj}"] = {
                    "raw_lnB": round(raw_lnB, 2),
                    "delta_k_eff": dk,
                    "occam_shift": round(-0.5 * dk * ln_Neff, 2),
                    "adj_lnB": round(adj_lnB, 2),
                }

    # Save full JSON output
    payload = {
        "metadata": {
            "track": "Wave 38 Track A8",
            "date": "2026-12-22",
            "observables": OBSERVABLES,
            "models": {k: {"name": v["name"], "k_eff": v["k_eff"], "theta": v["theta"].tolist()} for k, v in MODELS.items()},
            "epochs": {k: {"year": v["year"], "label": v["label"], "sigma": v["sigma"].tolist()} for k, v in EPOCHS.items()},
            "correlation_matrix_R": R.tolist(),
            "R_diagnostics_8x8": {
                "det_R": round(det_R, 6),
                "cond_R": round(cond_R, 4),
                "min_eig": round(float(eigvals.min()), 6),
                "max_eig": round(float(eigvals.max()), 6),
                "eigenvalues": [round(float(x), 6) for x in eigvals],
            },
            "R_diagnostics_6x6_subset": {
                "det_R6": round(det_R6, 6),
                "cond_R6": round(cond_R6, 4),
            },
            "w37_a8_reference_note": "W37-A8 reported det R = 0.4787, kappa = 4.522 for 6-model framework.",
        },
        "matrices_non_diagonal": {
            eid: {
                "year": val["year"],
                "sigma_ij": [[round(float(x), 4) for x in row] for row in val["sigma_ij"]],
                "lnB_ij": [[round(float(x), 3) for x in row] for row in val["lnB_ij"]],
            }
            for eid, val in nom.items()
        },
        "matrices_diagonal_ablation": {
            eid: {
                "year": val["year"],
                "sigma_ij": [[round(float(x), 4) for x in row] for row in val["sigma_ij"]],
                "lnB_ij": [[round(float(x), 3) for x in row] for row in val["lnB_ij"]],
            }
            for eid, val in diag.items()
        },
        "crossing_years_3sigma": crossing_3s,
        "crossing_years_5sigma": crossing_5s,
        "degenerate_below_3sigma_2050": degenerate_3s_2050,
        "degenerate_below_5sigma_2050": degenerate_5s_2050,
        "m6_fnl_sensitivity_scan": fnl_scan,
        "occam_adjusted_E4_M6_M7": occam_E4,
    }

    out_json = OUT_DIR / "w38_a8_8x8_results.json"
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    # Print crisp console summary for verification
    print(f"=== W38-A8 8x8 Multi-Messenger Matrix ===")
    print(f"8x8 R: det = {det_R:.6f}, kappa = {cond_R:.4f}, min_eig = {eigvals.min():.6f}, max_eig = {eigvals.max():.6f}")
    print(f"6x6 R subset: det = {det_R6:.6f}, kappa = {cond_R6:.4f}")
    print(f"Saved JSON to: {out_json}")

    print("\n--- Separation Years (Non-Diagonal, Nominal M6 f_NL=+2.5) ---")
    for key in sorted(crossing_5s.keys()):
        if "M6" in key or "M7" in key:
            print(f"  {key:6s}: 3sig={crossing_3s[key]:>12s} | 5sig={crossing_5s[key]:>12s}")

    print("\n--- Any Pairs Degenerate in 2050 (E4)? ---")
    print(f"  <3 sigma: {degenerate_3s_2050}")
    print(f"  <5 sigma: {degenerate_5s_2050}")

    print("\n--- Key Epoch E4 sigma_ij (Non-Diagonal) ---")
    header = "     " + " ".join(f"{m:>8s}" for m in MODEL_IDS)
    print(header)
    for i, mi in enumerate(MODEL_IDS):
        row_str = f"{mi:>4s} " + " ".join(f"{nom['E4']['sigma_ij'][i, j]:8.2f}" for j in range(N_MOD))
        print(row_str)

    print("\n--- Key Epoch E4 ln B_ij = 0.5 * sigma^2 (Non-Diagonal) ---")
    print(header)
    for i, mi in enumerate(MODEL_IDS):
        row_str = f"{mi:>4s} " + " ".join(f"{nom['E4']['lnB_ij'][i, j]:8.1f}" for j in range(N_MOD))
        print(row_str)

    print("\n--- Diagonal vs Non-Diagonal E4 Check (M6/M7 key pairs) ---")
    for i, j in [(0, 6), (2, 6), (5, 6), (6, 7), (0, 7), (2, 7)]:
        s_nd = nom["E4"]["sigma_ij"][i, j]
        s_d = diag["E4"]["sigma_ij"][i, j]
        print(f"  {MODEL_IDS[i]}-{MODEL_IDS[j]}: non-diag={s_nd:.2f}σ vs diag={s_d:.2f}σ (ratio={s_nd/s_d:.3f})")

    print("\n--- M6 f_NL^local Sensitivity Scan (E3 & E4) ---")
    for cname, data in fnl_scan.items():
        print(f"  {cname:18s} (f_NL={data['f_NL_local']:+.3f}): E4_min={data['E4_min_sigma_M6_vs_others']:.2f}σ | "
              f"5σ(M6-M7)={data['year_5sigma_M6_M7']} | 5σ(M6-M2)={data['year_5sigma_M6_M2']} | 5σ(M6-M0)={data['year_5sigma_M6_M0']}")


if __name__ == "__main__":
    main()
