#!/usr/bin/env python3
"""
Wave 33 Track A10 — Pillar 1 Independent Verification:
Single Fundamental Action vs Epicycle Stacking (Exact k_eff, AIC/BIC Penalties)
"""
import csv
import json
import math
from pathlib import Path

OUT_DIR = Path("/working_dir/c_6b165eaafd045032")

# Observational benchmark: P-ACT-LB-like cosmological + EW constraints
# Number of independent compressed high-leverage observables in the joint target:
# 1. A_s (scalar amplitude)
# 2. n_s (spectral tilt, P-ACT-LB: 0.9743 +/- 0.0034)
# 3. r (tensor-to-scalar ratio upper bound, effective 1 dof)
# 4. alpha_s (running, effective 1 dof)
# 5. M_H (Higgs pole mass)
# 6. m_t (top pole mass)
# 7. alpha_s(M_Z) (strong coupling)
# 8. v_EW (electroweak VEV)
# 9. Lambda_CC (cosmological constant scale)
# Note: in inflationary/UV-completion comparison, we evaluate Delta AIC/BIC relative
# to the minimal Starobinsky R^2 + SM baseline using N_eff = 4 key inflationary+EW
# observables (A_s, n_s, r, M_H/lambda_H stability) AND full N_eff = 9 joint observables.
N_OBS_INF = 4
N_OBS_JOINT = 9

# Model definitions:
# Each entry separates:
#   - continuous_action_params: free continuous parameters in the fundamental action
#   - ad_hoc_ansatz_params: phenomenological / matching / threshold parameters not derived from the action
#   - discrete_choices: unfixed regulator, gauge, truncation, RG-scale-ID, or multiplet choices
#     (counted as 1 effective dof each in conservative k_eff_strict, 0.5 in k_eff_mid)
models = [
    {
        "id": "BASELINE_R2_SM",
        "name": "Minimal Starobinsky R^2 + SM (IR EFT Benchmark)",
        "continuous_action_params": 2,  # M_P (fixed), alpha_R2 (1) + SM Higgs lambda_H (1) -> 2 beyond SM fixed inputs
        "ad_hoc_ansatz_params": 1,      # N_* (reheating history)
        "discrete_choices": 1,          # Metric vs Palatini frame choice
        "delta_chi2_best_case": 0.0,    # Baseline (n_s ~ 0.965 at N*=55, tension ~2.7 sigma with P-ACT-LB 0.9743)
        "single_action": True,
        "notes": "No UV completion for gravity; SM Higgs still metastable at mu_I ~ 2e10 GeV for m_t=172.7 GeV."
    },
    {
        "id": "W33_1_LORENTZIAN_FRG",
        "name": "Track 1: Lorentzian Spectral FRG (ASQG pure gravity)",
        "continuous_action_params": 2,  # g_*, lambda_* (predicted at NGFP, but truncation-dependent)
        "ad_hoc_ansatz_params": 3,      # regulator shape R_k, gauge params (alpha, beta), spectral kernel cutoff
        "discrete_choices": 4,          # truncation order, Lorentzian Wick/spectral ansatz, background-fluctuation split, graviton positivity prescription
        "delta_chi2_best_case": 0.0,    # Does not solve inflation or EW stability alone
        "single_action": False,
        "notes": "UV fixed point depends on truncation/regulator; OZ superconvergence threatens Kallen-Lehmann positivity."
    },
    {
        "id": "W33_2_ASQG_SM_RGF_R",
        "name": "Track 2: ASQG+SM (f_y, f_g, f_lambda) + RG-improved f(R) inflation",
        "continuous_action_params": 3,  # g_2 (R^2), lambda_H, y_t boundary / f_g, f_lambda, f_y (effective UV inputs)
        "ad_hoc_ansatz_params": 5,      # f_g, f_lambda, f_y (truncation-sensitive), RG-scale ID k(R)=xi*R^(1/2), delta_eff threshold jump, N_*
        "discrete_choices": 4,          # FRG truncation, scale-ID prescription, threshold matching shape, reheating sector
        "delta_chi2_best_case": -6.5,   # Best-case reduction if delta_eff shifts n_s from 0.965 -> 0.9743 (~2.5 sigma -> 0)
        "single_action": False,
        "notes": "Stitches FRG UV fixed point + ad hoc RG-scale identification + delta_eff/threshold jump."
    },
    {
        "id": "W33_3_ASQG_BH",
        "name": "Track 3: ASQG RG-improved Black Hole (Bonanno-Reuter/Platania)",
        "continuous_action_params": 2,  # omega_tilde, gamma
        "ad_hoc_ansatz_params": 3,      # cutoff identification k(r), Kretschmann vs proper-distance, smoothing exponent
        "discrete_choices": 3,          # metric ansatz, iteration scheme (single vs self-consistent), horizon-regulator choice
        "delta_chi2_best_case": 0.0,    # No current EHT/GW discriminant at M >> M_P
        "single_action": False,
        "notes": "Phenomenological substitution G -> G(k(r)), NOT a solution of quantum effective equations of motion."
    },
    {
        "id": "W33_4_WARM_INFLATION",
        "name": "Track 4: Warm Inflation (Q > 0, Gamma = C_T T) atop ASQG+SM",
        "continuous_action_params": 4,  # V0/lambda_phi, C_T (or Yukawa y, portal g), plus ASQG (g_*, lambda_*)
        "ad_hoc_ansatz_params": 4,      # thermalization ansatz, dissipation form Gamma(T)=C_T*T^m/phi^n, N_*, T/H target
        "discrete_choices": 4,          # new dissipation multiplet (N_Y, N_psi), symmetry protection (WLI), noise kernel, coupling to SM
        "delta_chi2_best_case": -7.3,   # Can hit P-ACT-LB n_s=0.9743 and suppress r arbitrarily
        "single_action": False,
        "notes": "Adds an entire separate dissipation multiplet (often O(10-100) fields) disconnected from ASQG action."
    },
    {
        "id": "W33_5_PALATINI_CW_XI",
        "name": "Track 5: Radiative-Tilt Palatini CW + xi_phi",
        "continuous_action_params": 3,  # xi_phi, lambda_0, beta_lambda (anomalous slope / portal coupling)
        "ad_hoc_ansatz_params": 2,      # renormalization scale mu(phi) prescription, N_* (reheating)
        "discrete_choices": 2,          # Palatini vs metric connection, CW field content (SM Higgs vs BSM scalar)
        "delta_chi2_best_case": -7.0,   # Can shift n_s upward into 0.972-0.978 via radiative tilt
        "single_action": False,
        "notes": "IR EFT only (already demoted in Wave 32); no UV gravity completion; needs BSM or tuned m_t for EW stability."
    },
    {
        "id": "W33_COMBINED_STACK",
        "name": "Combined Wave 33 Stack: ASQG+SM + RG-f(R) + Warm + Threshold Jump",
        "continuous_action_params": 7,  # g_*, lambda_*, g_2, lambda_H, y_t, C_T, lambda_phi/xi_phi
        "ad_hoc_ansatz_params": 8,      # f_g, f_lambda, f_y, k(R), delta_eff, threshold jump, Gamma(T) form, N_*
        "discrete_choices": 7,          # FRG truncation, regulator, scale-ID, spectral prescription, warm multiplet, noise kernel, reheating
        "delta_chi2_best_case": -7.3,   # Cannot beat ~0 chi^2 on P-ACT-LB (baseline tension ~2.7 sigma -> max gain ~7.3)
        "single_action": False,
        "notes": "Maximum epicycle stacking: 15 continuous+ansatz parameters + 7 discrete choices to explain 4-9 observables."
    }
]

results = []
baseline_k_eff = None
for m in models:
    k_cont = m["continuous_action_params"]
    k_adhoc = m["ad_hoc_ansatz_params"]
    k_disc = m["discrete_choices"]
    k_eff_min = k_cont + k_adhoc
    k_eff_mid = k_cont + k_adhoc + 0.5 * k_disc
    k_eff_strict = k_cont + k_adhoc + k_disc
    if m["id"] == "BASELINE_R2_SM":
        baseline_k_eff = k_eff_mid

    delta_k = k_eff_mid - baseline_k_eff
    dchi2 = m["delta_chi2_best_case"]

    # AIC = chi2 + 2k, BIC = chi2 + k*ln(N)
    # Using k_eff_mid (conservative: half-weight for discrete choices)
    dAIC = dchi2 + 2.0 * delta_k
    dBIC_inf = dchi2 + delta_k * math.log(N_OBS_INF)
    dBIC_joint = dchi2 + delta_k * math.log(N_OBS_JOINT)

    # Also compute AIC using ONLY continuous + ad_hoc (zero weight for discrete choices)
    dAIC_cont_only = dchi2 + 2.0 * (k_eff_min - (2 + 1))

    # Verdict
    if dAIC <= 2.0 and m["single_action"]:
        verdict = "PASS"
    elif dAIC <= 6.0 and k_eff_mid <= 6.0:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    results.append({
        "id": m["id"],
        "name": m["name"],
        "k_cont": k_cont,
        "k_adhoc": k_adhoc,
        "k_disc": k_disc,
        "k_eff_min": k_eff_min,
        "k_eff_mid": k_eff_mid,
        "k_eff_strict": k_eff_strict,
        "delta_k_vs_baseline": round(delta_k, 2),
        "delta_chi2_best_case": dchi2,
        "delta_AIC_mid": round(dAIC, 2),
        "delta_AIC_cont_only": round(dAIC_cont_only, 2),
        "delta_BIC_N4": round(dBIC_inf, 2),
        "delta_BIC_N9": round(dBIC_joint, 2),
        "overparameterized_N9": k_eff_mid > N_OBS_JOINT,
        "verdict": verdict,
        "notes": m["notes"],
    })

out_json = OUT_DIR / "pillar1_results.json"
out_csv = OUT_DIR / "pillar1_summary.csv"
with open(out_json, "w") as f:
    json.dump({"N_obs_inf": N_OBS_INF, "N_obs_joint": N_OBS_JOINT, "models": results}, f, indent=2)

with open(out_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("=== PILLAR 1: SINGLE FUNDAMENTAL ACTION vs EPICYCLE STACKING ===")
print(f"{'ID':<24} {'k_c':>3} {'k_a':>3} {'k_d':>3} {'k_mid':>6} {'k_str':>5} {'dchi2':>6} {'dAIC':>6} {'dBIC4':>6} {'dBIC9':>6} {'Verdict':>8}")
for r in results:
    print(f"{r['id']:<24} {r['k_cont']:>3} {r['k_adhoc']:>3} {r['k_disc']:>3} {r['k_eff_mid']:>6.1f} {r['k_eff_strict']:>5} {r['delta_chi2_best_case']:>6.1f} {r['delta_AIC_mid']:>6.1f} {r['delta_BIC_N4']:>6.1f} {r['delta_BIC_N9']:>6.1f} {r['verdict']:>8}")
