#!/usr/bin/env python3
"""
Wave 15 Agent 10: 2026-2040 Multi-Messenger Bayesian Model Selection Matrix
Combines:
  - CMB-S4 + LiteBIRD (2028-2035)
  - DESI + Euclid (2026-2035, correlated with CMB)
  - ET+CE 5-yr BBH GW echo population stack (from Wave 15 script 1 JSON)
  - LISA  5-yr MBH GW echo population stack (from Wave 15 script 1 JSON)
Models:
  - M0: Pure Starobinsky + Kerr GR   (k=0, alpha_log=0,     R0=0)
  - M1: ICSF-HTN Pade [1/1] + F5_PF  (k=2, alpha_eff=0.0045, R0>0)
  - M2: ICSF-HTN Log-RG + F5_PF      (k=2, alpha_log=0.0100, R0>0)
  - M3: LW-truncated high-k_UV       (k=2, cutoff-only,      R0=0)
"""

import json
import numpy as np

# Load exact Wave 15 echo population stacking results
with open("wave15_echo_stacking_results.json", "r") as f:
    stack_data = json.load(f)

def get_r0_pop(detector_label, prior_label):
    for row in stack_data["main_results"]:
        if row["detector"] == detector_label and row["prior"] == prior_label:
            return row["R0_pop_5sigma_coh"][1]
    raise KeyError(f"Missing {detector_label} / {prior_label}")

R0_ETCE_HIER = get_r0_pop("ET+CE (5 yr)", "hierarchical")
R0_ETCE_UNIM = get_r0_pop("ET+CE (5 yr)", "unimodal")
R0_LISA_HIER = get_r0_pop("LISA (5 yr)", "hierarchical")
R0_LISA_UNIM = get_r0_pop("LISA (5 yr)", "unimodal")

# Models & Occam penalties (Laplace approximation, k extra params relative to M0)
MODELS = [
    ("M0: Starobinsky+Kerr GR", 0, 0.0),
    ("M1: ICSF-HTN Pade[1/1]+F5_PF", 2, -5.0),
    ("M2: ICSF-HTN Log-RG+F5_PF", 2, -5.0),
    ("M3: LW-truncated high-k_UV", 2, -5.0),
]
MODEL_SHORT = ["M0_GR", "M1_Pade", "M2_LogRG", "M3_LW"]

# Wave 14 correlated CMB+LSS anchor for M2 (alpha_log = 0.010):
#   4.65 sigma (pessimistic) -> 5.36 sigma (baseline) -> 6.07 sigma (optimistic)
# Decompose joint CMB+LSS chi^2 for M2 vs M0 at baseline 5.36 sigma:
#   CMB-S4 + LiteBIRD alone: 3.40 sigma (chi2 = 11.56)
#   DESI + Euclid alone:     3.10 sigma (chi2 = 9.61)
#   Correlated cross-cov boost: +7.56 -> total joint chi2 = 28.73 (5.36 sigma!)
DCHI2_CMB_M2 = 3.40**2
DCHI2_LSS_M2 = 3.10**2
DCHI2_CMBLSS_JOINT_M2 = 5.36**2
DCHI2_CROSS_M2 = DCHI2_CMBLSS_JOINT_M2 - (DCHI2_CMB_M2 + DCHI2_LSS_M2)

# Residual chi^2 penalty relative to true M2 in CMB+LSS (2026-2035):
#   - M2 (true): 0.00
#   - M1 (Pade [1/1], alpha_eff=0.0045 -> 45% of Log-RG template amplitude):
#     (1 - 0.45)^2 * 28.73 = 8.69
#   - M3 (LW-truncated high-k_UV: captures ~25% overlap in high-k tilt, misses smooth log tail):
#     (1 - 0.25)^2 * 28.73 = 16.16
#   - M0 (Pure Starobinsky GR, alpha=0): 28.73
CMB_LSS_RESID_WHEN_M2_TRUE = {
    "M0_GR":    (DCHI2_CMB_M2, DCHI2_LSS_M2, DCHI2_CROSS_M2),
    "M1_Pade":  (0.3025 * DCHI2_CMB_M2, 0.3025 * DCHI2_LSS_M2, 0.3025 * DCHI2_CROSS_M2),
    "M2_LogRG": (0.0, 0.0, 0.0),
    "M3_LW":    (0.5625 * DCHI2_CMB_M2, 0.5625 * DCHI2_LSS_M2, 0.5625 * DCHI2_CROSS_M2),
}

# Residual chi^2 relative to true M0 (Pure Starobinsky + Kerr GR):
#   In the null hypothesis, extra template amplitudes fit noise (~0 mean),
#   so delta chi^2 ~ 0 for all nested/superset models, and selection is driven by Occam penalty!
CMB_LSS_RESID_WHEN_M0_TRUE = {
    "M0_GR":    (0.0, 0.0, 0.0),
    "M1_Pade":  (0.0, 0.0, 0.0),
    "M2_LogRG": (0.0, 0.0, 0.0),
    "M3_LW":    (0.0, 0.0, 0.0),
}

def gw_dchi2_if_r0_true(model_short, r0_true, r0_etce, r0_lisa):
    """
    If Nature has F5_PF reflectivity R0 = r0_true:
      - M1 and M2 both include F5_PF (R0 free) -> chi2_GW = 0.0
      - M0 (Kerr GR) and M3 (LW-truncated) predict R0 = 0 -> chi2_GW = SNR_pop^2(r0_true)
    """
    if model_short in ("M1_Pade", "M2_LogRG"):
        return 0.0, 0.0
    snr_etce = 5.0 * (r0_true / r0_etce)
    snr_lisa = 5.0 * (r0_true / r0_lisa)
    return snr_etce**2, snr_lisa**2

def compute_log_evidences(scenario, r0_true, r0_etce, r0_lisa):
    """Return dict of model -> breakdown and total ln Z (relative to arbitrary constant)."""
    out = {}
    resid_map = CMB_LSS_RESID_WHEN_M2_TRUE if scenario == "M2_TRUE" else CMB_LSS_RESID_WHEN_M0_TRUE
    for (full_name, k, occam), short in zip(MODELS, MODEL_SHORT):
        c_cmb, c_lss, c_cross = resid_map[short]
        c_etce, c_lisa = gw_dchi2_if_r0_true(short, r0_true, r0_etce, r0_lisa)
        lnZ_cmb = -0.5 * c_cmb
        lnZ_lss = -0.5 * c_lss
        lnZ_cross = -0.5 * c_cross
        lnZ_etce = -0.5 * c_etce
        lnZ_lisa = -0.5 * c_lisa
        lnZ_tot = lnZ_cmb + lnZ_lss + lnZ_cross + lnZ_etce + lnZ_lisa + occam
        out[short] = {
            "name": full_name,
            "k": k,
            "occam": occam,
            "lnZ_cmb": lnZ_cmb,
            "lnZ_lss": lnZ_lss,
            "lnZ_cross": lnZ_cross,
            "lnZ_etce": lnZ_etce,
            "lnZ_lisa": lnZ_lisa,
            "lnZ_total": lnZ_tot,
        }
    return out

def jeffreys_label(lnB):
    a = abs(lnB)
    if a < 1.0:
        return "Inconclusive"
    elif a < 2.5:
        return "Weak"
    elif a < 5.0:
        return "Moderate"
    elif a < 11.5:
        return "Strong/Decisive"
    else:
        return "Overwhelming (>5sig)"

def print_matrix(title, ev):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)
    print(f"{'Model':<30} {'Occam':>7} {'CMB':>8} {'LSS':>8} {'Cross':>8} {'ET+CE':>9} {'LISA':>8} {'ln Z':>9}")
    print("-" * 88)
    for s in MODEL_SHORT:
        e = ev[s]
        print(f"{e['name']:<30} {e['occam']:7.2f} {e['lnZ_cmb']:8.2f} {e['lnZ_lss']:8.2f} "
              f"{e['lnZ_cross']:8.2f} {e['lnZ_etce']:9.2f} {e['lnZ_lisa']:8.2f} {e['lnZ_total']:9.2f}")

    print("\nPairwise log Bayes factor matrix: ln B_ij = ln Z_i - ln Z_j (row i vs column j)")
    label_hdr = "i \\ j"
    header = f"{label_hdr:<12}" + "".join(f"{s:>12}" for s in MODEL_SHORT)
    print(header)
    print("-" * (12 * (len(MODEL_SHORT) + 1)))
    mat = {}
    for si in MODEL_SHORT:
        row_str = f"{si:<12}"
        mat[si] = {}
        for sj in MODEL_SHORT:
            val = ev[si]["lnZ_total"] - ev[sj]["lnZ_total"]
            mat[si][sj] = val
            row_str += f"{val:12.2f}"
        print(row_str)
    return mat

def main():
    print("=" * 88)
    print("WAVE 15 AGENT 10: 2026-2040 MULTI-MESSENGER BAYESIAN MODEL SELECTION MATRIX")
    print("=" * 88)
    print(f"Loaded Wave 15 5-yr coherent R0_pop floors:")
    print(f"  ET+CE: unimodal={R0_ETCE_UNIM:.4f}, hierarchical(f=0.15)={R0_ETCE_HIER:.4f}")
    print(f"  LISA:  unimodal={R0_LISA_UNIM:.4f}, hierarchical(f=0.15)={R0_LISA_HIER:.4f}")

    # Canonical Scenario A: M2 (Log-RG + F5_PF) is True, R0 = 0.05, hierarchical spins
    ev_A_005 = compute_log_evidences("M2_TRUE", 0.05, R0_ETCE_HIER, R0_LISA_HIER)
    mat_A_005 = print_matrix("SCENARIO A (CANONICAL): M2 (Log-RG+F5_PF) TRUE, R0=0.05, Hierarchical Spins", ev_A_005)

    # Scenario B: M0 (Pure Starobinsky + Kerr GR) is True (Null hypothesis)
    ev_B = compute_log_evidences("M0_TRUE", 0.0, R0_ETCE_HIER, R0_LISA_HIER)
    mat_B = print_matrix("SCENARIO B (NULL): M0 (Pure Starobinsky+Kerr GR) TRUE, R0=0.00", ev_B)

    # R0 sweep for M2_TRUE: ln B(M2 vs M0), ln B(M2 vs M1), ln B(M2 vs M3)
    print("\n" + "=" * 88)
    print("R0 SENSITIVITY SWEEP (Scenario A: M2 TRUE, Hierarchical Spins, Baseline CMB+LSS 5.36sig)")
    print("=" * 88)
    print(f"{'R0_true':>8} {'SNR_ETCE':>10} {'SNR_LISA':>10} {'lnB(M2/M0)':>12} {'lnB(M2/M1)':>12} {'lnB(M2/M3)':>12} {'Verdict (M2/M0)':>22}")
    print("-" * 88)
    sweep = []
    for r0 in [0.00, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20]:
        ev = compute_log_evidences("M2_TRUE", r0, R0_ETCE_HIER, R0_LISA_HIER)
        b20 = ev["M2_LogRG"]["lnZ_total"] - ev["M0_GR"]["lnZ_total"]
        b21 = ev["M2_LogRG"]["lnZ_total"] - ev["M1_Pade"]["lnZ_total"]
        b23 = ev["M2_LogRG"]["lnZ_total"] - ev["M3_LW"]["lnZ_total"]
        se = 5.0 * r0 / R0_ETCE_HIER
        sl = 5.0 * r0 / R0_LISA_HIER
        print(f"{r0:8.2f} {se:10.2f} {sl:10.2f} {b20:12.2f} {b21:12.2f} {b23:12.2f} {jeffreys_label(b20):>22}")
        sweep.append({"R0_true": r0, "snr_etce": se, "snr_lisa": sl,
                      "lnB_M2_M0": b20, "lnB_M2_M1": b21, "lnB_M2_M3": b23})

    # Also check Wave 14 CMB+LSS uncertainty band (4.65 - 6.07 sigma) at R0 = 0.00 (pure CMB+LSS)
    print("\n--- CMB+LSS Significance Band Check (R0=0, Occam=-5.0 for M2 vs M0) ---")
    for sig in [4.65, 5.36, 6.07]:
        lnB_20 = 0.5 * sig**2 - 5.0
        print(f"  CMB+LSS = {sig:.2f} sigma -> ln B(M2/M0) = {lnB_20:6.2f} ({jeffreys_label(lnB_20)})")

    out_payload = {
        "inputs": {
            "R0_ETCE_unimodal": R0_ETCE_UNIM,
            "R0_ETCE_hierarchical": R0_ETCE_HIER,
            "R0_LISA_unimodal": R0_LISA_UNIM,
            "R0_LISA_hierarchical": R0_LISA_HIER,
            "CMB_LSS_baseline_sigma": 5.36,
            "CMB_LSS_range_sigma": [4.65, 6.07],
        },
        "scenario_A_M2_true_R0_005": {"evidences": ev_A_005, "matrix": mat_A_005},
        "scenario_B_M0_true_null": {"evidences": ev_B, "matrix": mat_B},
        "R0_sweep": sweep,
    }
    with open("wave15_bayesian_model_selection_results.json", "w") as f:
        json.dump(out_payload, f, indent=2)
    print("\nSaved: wave15_bayesian_model_selection_results.json")

if __name__ == "__main__":
    main()
