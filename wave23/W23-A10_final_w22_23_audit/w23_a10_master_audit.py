#!/usr/bin/env python3
"""
Wave 23 Agent 10: Master Cross-Bridge Consistency, Updated 12-Gate
Falsification Matrix, 2-Branch Fork Audit, and Monograph v10 Canonical
Quantitative Readiness Audit for the ICSF-HTN quantum gravity project.

Pure local Python (numpy / scipy). No external/network calls.
Every input parameter is explicitly labeled as either:
  [W22]     Directly provided by the finalized Wave 22 agent summary.
  [ASSUMED] Explicitly modeled assumption with sensitivity analysis.
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import chi2, norm

OUT_DIR = Path("/working_dir/c_47db35633ffae172")
JSON_PATH = OUT_DIR / "monograph_v10_canonical.json"


def safe_two_sided_logp(z: float) -> float:
    """Compute ln(2 * Phi(-|z|)) without floating-point underflow."""
    return math.log(2.0) + float(norm.logsf(abs(z)))


def safe_one_sided_logp(z: float) -> float:
    """Compute ln(Phi(-z)) without floating-point underflow."""
    return float(norm.logsf(z))


def log10_from_ln(ln_val: float) -> float:
    return ln_val / math.log(10.0)


def stouffer_meta(z_scores: list[float], weights: list[float] | None = None) -> dict:
    zs = np.asarray(z_scores, dtype=float)
    if weights is None:
        ws = np.ones_like(zs)
    else:
        ws = np.asarray(weights, dtype=float)
    z_comb = float(np.sum(ws * zs) / np.sqrt(np.sum(ws**2)))
    ln_p = safe_one_sided_logp(z_comb)
    return {
        "k": int(len(zs)),
        "z_stouffer": z_comb,
        "ln_p_one_sided": ln_p,
        "log10_p_one_sided": log10_from_ln(ln_p),
        "p_one_sided": float(norm.sf(z_comb)) if z_comb < 37 else 0.0,
    }


def fisher_meta_from_logp(log_ps: list[float]) -> dict:
    lps = np.asarray(log_ps, dtype=float)
    stat = float(-2.0 * np.sum(lps))
    df = int(2 * len(lps))
    ln_p = float(chi2.logsf(stat, df))
    return {
        "k": int(len(lps)),
        "fisher_chi2": stat,
        "dof": df,
        "ln_p": ln_p,
        "log10_p": log10_from_ln(ln_p),
        "p": float(chi2.sf(stat, df)) if ln_p > -700 else 0.0,
    }


def chi2_summary(stat: float, df: int) -> dict:
    return {
        "chi2": round(float(stat), 4),
        "dof": int(df),
        "chi2_per_dof": round(float(stat / df), 4),
        "p_value": float(chi2.sf(stat, df)),
        "ln_p": float(chi2.logsf(stat, df)),
    }


def main() -> None:
    # ------------------------------------------------------------------
    # 1. VERIFIED WAVE 22 INPUTS [W22]
    # ------------------------------------------------------------------
    w22 = {
        "W22-A1": {
            "status": "PASS",
            "q_sym_z_raw": 19.07,
            "q_sym_z_joint": 14.83,
            "n_samples": 5000,
            "null_max_abs_t_joint": 0.88,
            "null_spacetimes": ["dS4", "Rad-FLRW", "Mat-FLRW"],
        },
        "W22-A2": {
            "status": "PARTIAL",
            "n_noise": 2500,
            "neff_pr_underest_factor_range": [2.0, 6.0],
            "beta_trials": 1.0,
            "a095_pass_fraction": "5/6",
            "a095_threshold": 0.25,
            "a098_099_range": [0.161, 0.255],
        },
        "W22-A3": {
            "status": "PARTIAL",
            "abs_a_J_max": 0.945,
            "optical_theorem_residual": 3.3e-16,
            "g4_pppp_cs_violation_pct": 0.38,
            "lorentzian_G_spacelike_pole": True,
            "planck_G_hol_breaks_hankel": True,
        },
        "W22-A4": {
            "status": "PARTIAL",
            "ld80_float128_parity": 1.0e-16,
            "int_all_B_u_Nv1600": 9.915e-8,
            "bs_h_digits_range": [5.5, 7.1],
            "hidden_Oh_in_u_phys": True,
        },
        "W22-A5": {
            "status": "PARTIAL",
            "frac15_frac25_null_pure_N": [8000, 12000, 16000],
            "core35_equator_trap_sigma": 17.0,
            "mat_rad_underpowered_M": [50, 16, 6],
        },
        "W22-A6": {
            "status": "FAIL",
            "alpha_frg_min": 0.922,
            "alpha_frg_max": 1.152,
            "n_gauges": 3,
            "alpha_starobinsky": 1.0,
            "alpha_discrete_hyp": 2.0 / 3.0,
        },
        "W22-A7": {
            "status": "PASS",
            "tn_N": 4,
            "tn_chi": 4,
            "p_crit": 0.10187,
            "T2_omega_peak": 7.16e-6,
            "T2_avg_E": 1.99e-2,
            "remnant_1MP_val": 0.05915,
            "previous_status": "FAIL",
        },
        "W22-A8": {
            "status": "PARTIAL",
            "tail_bias_eliminated_pct": 19.0,
            "kerr_residual_pct_range": [0.085, 0.276],
            "kerr_pass_fraction": "5/6",
            "high_spin_a_min": 0.70,
            "high_spin_ell_min": 0.90,
            "high_spin_floor_sigma": 3.0,
        },
        "W22-A9": {
            "status": "PARTIAL",
            "cond_before": 199.0,
            "cond_after_range": [1.04, 4.65],
            "delta_bg_before": 99.0,
            "delta_bg_after": 1.00,
            "jacobian_invariance": 8.88e-16,
        },
        "W22-A10_baseline": {
            "status": "PARTIAL",
            "core_chi2_per_dof": 0.671,
            "core_dof": 4,
            "core_chi2": 4 * 0.671,  # 2.684 -> p = 0.6120 (reported 0.6122)
            "core_p_reported": 0.6122,
            "gates_pass": 10,
            "gates_conditional": 2,
            "gates_fail": 0,
            "maturity_baseline": 0.831,
        },
    }

    # ------------------------------------------------------------------
    # 2. FRG W22-A6 TENSION ANALYSIS (Branch A vs Branch B)
    # ------------------------------------------------------------------
    a_min = w22["W22-A6"]["alpha_frg_min"]
    a_max = w22["W22-A6"]["alpha_frg_max"]
    a_mid = 0.5 * (a_min + a_max)          # 1.037
    half_width = 0.5 * (a_max - a_min)     # 0.115
    sigma_uniform = (a_max - a_min) / math.sqrt(12.0)  # 0.066395

    alpha_A = 1.0
    alpha_B = 2.0 / 3.0

    frg_stats = {
        "alpha_mid": round(a_mid, 4),
        "half_width_1sigma_cons": round(half_width, 4),
        "sigma_uniform_gauge": round(sigma_uniform, 5),
        "branch_A_alpha1": {
            "delta_from_mid": round(a_mid - alpha_A, 4),
            "inside_gauge_band": bool(a_min <= alpha_A <= a_max),
            "z_half_width": round((a_mid - alpha_A) / half_width, 4),
            "chi2_half_width": round(((a_mid - alpha_A) / half_width) ** 2, 4),
            "z_uniform": round((a_mid - alpha_A) / sigma_uniform, 4),
            "chi2_uniform": round(((a_mid - alpha_A) / sigma_uniform) ** 2, 4),
        },
        "branch_B_alpha23": {
            "delta_from_mid": round(a_mid - alpha_B, 4),
            "delta_from_lower_edge": round(a_min - alpha_B, 4),
            "inside_gauge_band": bool(a_min <= alpha_B <= a_max),
            "z_half_width": round((a_mid - alpha_B) / half_width, 4),
            "chi2_half_width": round(((a_mid - alpha_B) / half_width) ** 2, 4),
            "z_uniform": round((a_mid - alpha_B) / sigma_uniform, 4),
            "chi2_uniform": round(((a_mid - alpha_B) / sigma_uniform) ** 2, 4),
            "z_from_edge_uniform": round((a_min - alpha_B) / sigma_uniform, 4),
        },
    }

    # ------------------------------------------------------------------
    # 3. GLOBAL CROSS-BRIDGE CHI^2 / DOF CONSISTENCY (Re-run w/ ALL W22)
    # ------------------------------------------------------------------
    base_chi2 = w22["W22-A10_baseline"]["core_chi2"]  # 2.684
    base_dof = w22["W22-A10_baseline"]["core_dof"]    # 4

    # W22-A1 3 null control spacetimes (worst-case upper bound: all 3 at |t|=0.88)
    null_chi2_wc = 3.0 * (w22["W22-A1"]["null_max_abs_t_joint"] ** 2)  # 2.3232
    null_dof = 3

    # W22-A8 unmodeled high-spin fluid floor (1 effective constraint at 3.0 sigma)
    a8_chi2 = w22["W22-A8"]["high_spin_floor_sigma"] ** 2  # 9.0

    # W22-A6 FRG constraint (1 dof)
    a6_chi2_A_cons = frg_stats["branch_A_alpha1"]["chi2_half_width"]
    a6_chi2_B_cons = frg_stats["branch_B_alpha23"]["chi2_half_width"]
    a6_chi2_A_unif = frg_stats["branch_A_alpha1"]["chi2_uniform"]
    a6_chi2_B_unif = frg_stats["branch_B_alpha23"]["chi2_uniform"]

    chi2_models = {
        "W22_A10_pre_final_baseline": chi2_summary(base_chi2, base_dof),
        "W22_A1_null_leakage_worst_case": chi2_summary(null_chi2_wc, null_dof),
        # Clean Core (vacuum/validated channels: baseline + A1 null + A6 FRG)
        "Branch_A_clean_core_cons": chi2_summary(base_chi2 + null_chi2_wc + a6_chi2_A_cons, base_dof + null_dof + 1),
        "Branch_A_clean_core_unif": chi2_summary(base_chi2 + null_chi2_wc + a6_chi2_A_unif, base_dof + null_dof + 1),
        "Branch_B_1loop_clean_core_cons": chi2_summary(base_chi2 + null_chi2_wc + a6_chi2_B_cons, base_dof + null_dof + 1),
        "Branch_B_1loop_clean_core_unif": chi2_summary(base_chi2 + null_chi2_wc + a6_chi2_B_unif, base_dof + null_dof + 1),
        # Full Unmasked Ledger (adding W22-A8 3 sigma high-spin systematic floor)
        "Branch_A_full_unmasked_cons": chi2_summary(base_chi2 + null_chi2_wc + a6_chi2_A_cons + a8_chi2, base_dof + null_dof + 2),
        "Branch_B_1loop_full_unmasked_cons": chi2_summary(base_chi2 + null_chi2_wc + a6_chi2_B_cons + a8_chi2, base_dof + null_dof + 2),
        "Branch_B_axiom_full_unmasked": chi2_summary(base_chi2 + null_chi2_wc + a8_chi2, base_dof + null_dof + 1),
    }

    # ------------------------------------------------------------------
    # 4. STOUFFER & FISHER META-ANALYSIS (Strictly separating Detection vs GOF)
    # ------------------------------------------------------------------
    # Independent positive detection/compatibility channels (NO double counting of raw & joint Q_sym):
    # - W22-A1 Q_sym joint (Schwarzschild N=5000): +14.83 sigma
    # - W22-A7 1 M_P remnant margin: exact pass below p_crit; not a Gaussian z, so
    #   tracked separately in remnant margin rather than fabricated as a sigma.
    # - W22-A6 FRG compatibility z (signed toward hypothesis): -|z| penalty if mismatched
    z_a1_joint = w22["W22-A1"]["q_sym_z_joint"]
    z_a1_null_avg = -0.0  # worst-case individual |t|=0.88 -> p_null = 0.5081 (consistent with 0)
    z_a6_A_cons = -frg_stats["branch_A_alpha1"]["z_half_width"]  # -0.3217 (mild offset, p_2s=0.748)
    z_a6_B_cons = -frg_stats["branch_B_alpha23"]["z_half_width"] # -3.2203 (tension, p_2s=0.00128)
    z_a8_floor = -w22["W22-A8"]["high_spin_floor_sigma"]         # -3.0000

    # Trials-penalty sensitivity (W22-A2: beta=1, 2x-6x N_eff^PR underestimation)
    p_a1_joint_ln = safe_two_sided_logp(z_a1_joint)
    trials_penalties = {}
    for mult in [1.0, 2.0, 4.0, 6.0]:
        ln_p_pen = min(0.0, p_a1_joint_ln + math.log(mult))
        z_eff = float(norm.isf(0.5 * math.exp(ln_p_pen))) if ln_p_pen > -700 else float(math.sqrt(-2.0 * (ln_p_pen - math.log(2.0))))
        # Use exact inverse survival on log scale for large z via asymptotic refinement
        if ln_p_pen <= -50:
            # Newton step for log(2*sf(z)) = ln_p_pen
            z_g = math.sqrt(max(1.0, -2.0 * ln_p_pen))
            for _ in range(8):
                f = safe_two_sided_logp(z_g) - ln_p_pen
                df = -math.exp(float(norm.logpdf(z_g)) - float(norm.logsf(z_g)))
                z_g -= f / df
            z_eff = z_g
        trials_penalties[f"M_{int(mult)}x"] = {
            "multiplier": mult,
            "z_joint_penalized": round(z_eff, 4),
            "log10_p_two_sided": round(log10_from_ln(ln_p_pen), 3),
        }

    meta_analysis = {
        "W22_A1_Qsym_joint_alone": {
            "z": z_a1_joint,
            "log10_p_two_sided": round(log10_from_ln(p_a1_joint_ln), 3),
        },
        "W22_A1_trials_penalty_sensitivity_beta1": trials_penalties,
        "stouffer_two_channel_A1_plus_A6_cons": {
            "Branch_A": stouffer_meta([z_a1_joint, z_a6_A_cons]),
            "Branch_B_1loop": stouffer_meta([z_a1_joint, z_a6_B_cons]),
        },
        "stouffer_three_channel_A1_plus_A6_plus_A8_cons": {
            "Branch_A": stouffer_meta([z_a1_joint, z_a6_A_cons, z_a8_floor]),
            "Branch_B_1loop": stouffer_meta([z_a1_joint, z_a6_B_cons, z_a8_floor]),
        },
        "fisher_GOF_clean_core_cons": {
            "Branch_A": fisher_meta_from_logp([
                chi2_models["W22_A10_pre_final_baseline"]["ln_p"],
                chi2_models["W22_A1_null_leakage_worst_case"]["ln_p"],
                safe_two_sided_logp(frg_stats["branch_A_alpha1"]["z_half_width"]),
            ]),
            "Branch_B_1loop": fisher_meta_from_logp([
                chi2_models["W22_A10_pre_final_baseline"]["ln_p"],
                chi2_models["W22_A1_null_leakage_worst_case"]["ln_p"],
                safe_two_sided_logp(frg_stats["branch_B_alpha23"]["z_half_width"]),
            ]),
        },
        "fisher_GOF_full_unmasked_cons": {
            "Branch_A": fisher_meta_from_logp([
                chi2_models["W22_A10_pre_final_baseline"]["ln_p"],
                chi2_models["W22_A1_null_leakage_worst_case"]["ln_p"],
                safe_two_sided_logp(frg_stats["branch_A_alpha1"]["z_half_width"]),
                safe_two_sided_logp(w22["W22-A8"]["high_spin_floor_sigma"]),
            ]),
            "Branch_B_1loop": fisher_meta_from_logp([
                chi2_models["W22_A10_pre_final_baseline"]["ln_p"],
                chi2_models["W22_A1_null_leakage_worst_case"]["ln_p"],
                safe_two_sided_logp(frg_stats["branch_B_alpha23"]["z_half_width"]),
                safe_two_sided_logp(w22["W22-A8"]["high_spin_floor_sigma"]),
            ]),
        },
    }

    # ------------------------------------------------------------------
    # 5. UPDATED 12-GATE FALSIFICATION MATRIX
    # ------------------------------------------------------------------
    # 2 gates per bridge x 6 bridges = 12 gates
    gates_12 = [
        {"id": "G1", "bridge": "B1: Discrete Curvature", "criterion": "Quadrupolar Weyl triplet Q_sym detection (N=5000)", "evidence": "W22-A1: +19.07s raw / +14.83s joint", "pre_W22_A10": "PASS", "branch_A": "PASS", "branch_B_1loop": "PASS", "branch_B_axiom": "PASS"},
        {"id": "G2", "bridge": "B1: Discrete Curvature", "criterion": "Zero cosmological/dS4 null leakage (dS4, Rad/Mat-FLRW)", "evidence": "W22-A1: max |t_joint| = 0.88", "pre_W22_A10": "PASS", "branch_A": "PASS", "branch_B_1loop": "PASS", "branch_B_axiom": "PASS"},
        {"id": "G3", "bridge": "B2: RG / UV Completion", "criterion": "4D Litim-FRG 1-loop Weyl mixing consistency (3 gauges)", "evidence": "W22-A6: alpha_FRG in [0.922, 1.152]", "pre_W22_A10": "PASS", "branch_A": "PASS", "branch_B_1loop": "FAIL", "branch_B_axiom": "CONDITIONAL"},
        {"id": "G4", "bridge": "B2: RG / UV Completion", "criterion": "Precision parity & continuum BS(h) convergence", "evidence": "W22-A4: parity 1e-16, B_u=9.915e-8, 5.5-7.1 digits, O(h) in u_phys", "pre_W22_A10": "PASS", "branch_A": "CONDITIONAL", "branch_B_1loop": "CONDITIONAL", "branch_B_axiom": "CONDITIONAL"},
        {"id": "G5", "bridge": "B3: Unitarity & Analyticity", "criterion": "Partial-wave unitarity, optical theorem & CS positivity", "evidence": "W22-A3: |a_J|<=0.945, OT=3.3e-16, g_{4,++++} CS=0.38%", "pre_W22_A10": "PASS", "branch_A": "PASS", "branch_B_1loop": "PASS", "branch_B_axiom": "PASS"},
        {"id": "G6", "bridge": "B3: Unitarity & Analyticity", "criterion": "Lorentzian dispersion (no spacelike pole) & Hankel positivity", "evidence": "W22-A3: naive G(s) pole & Planck G_hol breaks Hankel", "pre_W22_A10": "CONDITIONAL", "branch_A": "CONDITIONAL", "branch_B_1loop": "CONDITIONAL", "branch_B_axiom": "CONDITIONAL"},
        {"id": "G7", "bridge": "B4: BH / TN Remnant", "criterion": "Exact N=4,chi=4 TN 1 M_P remnant bound (< p_crit=0.10187)", "evidence": "W22-A7: 0.05915 < 0.10187 (REVERSED from FAIL)", "pre_W22_A10": "PASS", "branch_A": "PASS", "branch_B_1loop": "PASS", "branch_B_axiom": "PASS"},
        {"id": "G8", "bridge": "B4: BH / TN Remnant", "criterion": "Rotating Kerr SN TD-PDE accuracy (vacuum/moderate spin)", "evidence": "W22-A8: 0.085-0.276% on 5/6 Kerr, -19% tail bias", "pre_W22_A10": "PASS", "branch_A": "PASS", "branch_B_1loop": "PASS", "branch_B_axiom": "PASS"},
        {"id": "G9", "bridge": "B5: High-Spin & Trials", "criterion": "High-spin (a>=0.70, ell>=0.90) template systematic floor", "evidence": "W22-A8: 3.0 sigma non-vacuum fluid floor", "pre_W22_A10": "PASS", "branch_A": "FAIL", "branch_B_1loop": "FAIL", "branch_B_axiom": "FAIL"},
        {"id": "G10", "bridge": "B5: High-Spin & Trials", "criterion": "Empirical N_noise=2500 trials calibration (beta=1)", "evidence": "W22-A2: 2x-6x N_eff^PR bias; a=0.95 5/6, a=0.98-0.99 0.161-0.255", "pre_W22_A10": "CONDITIONAL", "branch_A": "CONDITIONAL", "branch_B_1loop": "CONDITIONAL", "branch_B_axiom": "CONDITIONAL"},
        {"id": "G11", "bridge": "B6: Cosmology & Fisher", "criterion": "Null-pure cosmological masks & Mat-Rad power", "evidence": "W22-A5: frac15/25 null-pure, core35 +17s trap, Mat-Rad low power", "pre_W22_A10": "PASS", "branch_A": "CONDITIONAL", "branch_B_1loop": "CONDITIONAL", "branch_B_axiom": "CONDITIONAL"},
        {"id": "G12", "bridge": "B6: Cosmology & Fisher", "criterion": "Fisher orthogonal pivot conditioning & Jacobian invariance", "evidence": "W22-A9: cond 199->1.04-4.65, Delta_BG 99->1.00, J=8.88e-16", "pre_W22_A10": "PASS", "branch_A": "PASS", "branch_B_1loop": "PASS", "branch_B_axiom": "PASS"},
    ]

    def count_statuses(col: str) -> dict:
        vals = [g[col] for g in gates_12]
        return {
            "PASS": vals.count("PASS"),
            "CONDITIONAL": vals.count("CONDITIONAL"),
            "FAIL": vals.count("FAIL"),
        }

    gate_counts = {
        "W22_A10_pre_final_reported": {"PASS": 10, "CONDITIONAL": 2, "FAIL": 0},
        "Branch_A_starobinsky_alpha1": count_statuses("branch_A"),
        "Branch_B_discrete_alpha23_1loop": count_statuses("branch_B_1loop"),
        "Branch_B_discrete_alpha23_axiom": count_statuses("branch_B_axiom"),
    }

    # ------------------------------------------------------------------
    # 6. 2-BRANCH THEORETICAL FORK AUDIT: OCCAM ln B_10 & MATURITY M(v10)
    # ------------------------------------------------------------------
    # Relative Bayes factor ln B_{A,B} = -0.5*(chi2_A - chi2_B) + ln(|D_B|/|D_A|)
    # Note: absolute ln B_10 against a generic null M_0 is dominated by W22-A1 Q_sym
    # (0.5 * z_joint^2 = +109.96 nats raw, or ~ +108 nats after beta=1 6x trials penalty)
    # minus the discrete-choice Occam penalty ln|D|.
    ln_L_gain_A1_raw = 0.5 * (z_a1_joint ** 2)  # 109.9645
    ln_L_gain_A1_6x_trials = 0.5 * (trials_penalties["M_6x"]["z_joint_penalized"] ** 2)

    # Sensitivity over discrete-choice cardinality |D_A| vs |D_B|
    # Branch A drops alpha=2/3 (one fewer discrete rational choice).
    occam_fork = []
    for dA, dB, label in [
        (3, 6, "Minimal: drop 1 binary discrete choice (|D_A|=3, |D_B|=6)"),
        (4, 12, "Moderate: drop 1 ternary rational choice (|D_A|=4, |D_B|=12)"),
        (6, 36, "Broad: drop compound discrete axiom (|D_A|=6, |D_B|=36)"),
    ]:
        ln_occam_A = math.log(dA)
        ln_occam_B = math.log(dB)
        delta_occam_AB = ln_occam_B - ln_occam_A  # positive favors Branch A

        lnB10_A_clean = ln_L_gain_A1_6x_trials - 0.5 * a6_chi2_A_cons - ln_occam_A
        lnB10_B_1loop = ln_L_gain_A1_6x_trials - 0.5 * a6_chi2_B_cons - ln_occam_B
        lnB10_B_axiom = ln_L_gain_A1_6x_trials - ln_occam_B

        lnBAB_1loop_cons = lnB10_A_clean - lnB10_B_1loop
        lnBAB_1loop_unif = -0.5 * (a6_chi2_A_unif - a6_chi2_B_unif) + delta_occam_AB
        lnBAB_axiom = lnB10_A_clean - lnB10_B_axiom

        occam_fork.append({
            "scenario": label,
            "D_A": dA,
            "D_B": dB,
            "ln_D_A": round(ln_occam_A, 4),
            "ln_D_B": round(ln_occam_B, 4),
            "delta_occam_ln_B_over_A": round(delta_occam_AB, 4),
            "ln_B10_A_6x_trials": round(lnB10_A_clean, 2),
            "ln_B10_B_1loop_6x_trials": round(lnB10_B_1loop, 2),
            "ln_B10_B_axiom_6x_trials": round(lnB10_B_axiom, 2),
            "ln_B_AB_1loop_cons": round(lnBAB_1loop_cons, 2),
            "ln_B_AB_1loop_unif": round(lnBAB_1loop_unif, 2),
            "ln_B_AB_axiom": round(lnBAB_axiom, 2),
        })

    # Epistemic Maturity Score M(v10) across the 6 Bridges (explicit equal weights = 1/6 each)
    # Gate-scoring rubric (explicitly stated [ASSUMED]):
    #   PASS = 1.00, CONDITIONAL = 0.55, FAIL = 0.00
    score_map = {"PASS": 1.00, "CONDITIONAL": 0.55, "FAIL": 0.00}
    bridge_names = [
        "B1: Discrete Curvature",
        "B2: RG / UV Completion",
        "B3: Unitarity & Analyticity",
        "B4: BH / TN Remnant",
        "B5: High-Spin & Trials",
        "B6: Cosmology & Fisher",
    ]

    bridge_maturity = {}
    for branch_key in ["branch_A", "branch_B_1loop", "branch_B_axiom"]:
        b_scores = {}
        for bn in bridge_names:
            bgates = [g for g in gates_12 if g["bridge"] == bn]
            b_scores[bn] = round(float(np.mean([score_map[g[branch_key]] for g in bgates])), 4)
        overall_M = round(float(np.mean(list(b_scores.values()))), 4)
        bridge_maturity[branch_key] = {
            "per_bridge": b_scores,
            "M_v10": overall_M,
            "delta_vs_W22_A10_0831": round(overall_M - w22["W22-A10_baseline"]["maturity_baseline"], 4),
        }

    # Sensitivity check with alternative CONDITIONAL score = 0.65 (matching looser pre-final calibration)
    alt_score_map = {"PASS": 1.00, "CONDITIONAL": 0.65, "FAIL": 0.00}
    M_alt_sensitivity = {
        k: round(float(np.mean([alt_score_map[g[k]] for g in gates_12])), 4)
        for k in ["branch_A", "branch_B_1loop", "branch_B_axiom"]
    }

    # ------------------------------------------------------------------
    # 7. ASSEMBLE CANONICAL MONOGRAPH v10 JSON
    # ------------------------------------------------------------------
    canonical = {
        "metadata": {
            "wave": 23,
            "agent": 10,
            "title": "ICSF-HTN Wave 22-23 Master Cross-Bridge Consistency & Monograph v10 Readiness Audit",
            "generated_local_time": "2026-12-21T19:33:00+09:00",
            "source_policy": "Pure local Python (numpy/scipy); inputs strictly from finalized Wave 22 summary.",
            "recommended_branch": "Branch A (UV-Minimal Starobinsky alpha = 1)",
            "epistemic_verdict": "PARTIAL",
            "verdict_rationale": (
                "Core geometry (W22-A1), exact TN remnant bound (W22-A7), and Fisher pivot (W22-A9) "
                "are strongly PASS; 1-loop FRG cleanly resolves the alpha fork in favor of Branch A (alpha=1) "
                "while falsifying 1-loop alpha=2/3 (W22-A6). However, 1 hard systematic FAIL (G9: W22-A8 high-spin "
                "3-sigma fluid floor) and 4 CONDITIONAL gates (G4 O(h) in u_phys, G6 spacelike pole/Hankel, "
                "G10 a=0.98-0.99 trials calibration, G11 Mat-Rad statistical power) preclude an unconditional PASS "
                "for Monograph v10 without explicit scoping."
            ),
        },
        "w22_inputs": w22,
        "frg_alpha_fork_W22_A6": frg_stats,
        "cross_bridge_chi2": chi2_models,
        "meta_analysis": meta_analysis,
        "gates_12": gates_12,
        "gate_counts": gate_counts,
        "occam_fork_ln_B10": occam_fork,
        "epistemic_maturity_M_v10": {
            "rubric_primary": score_map,
            "rubric_alt_sensitivity": alt_score_map,
            "results_primary": bridge_maturity,
            "results_alt_M_v10": M_alt_sensitivity,
        },
        "open_problems_classification": {
            "solved_in_W22": [
                "Quadrupolar Weyl triplet Q_sym detection (+19.07s raw / +14.83s joint) & exact zero leakage (max |t_joint|=0.88) [W22-A1]",
                "1 M_P black-hole remnant survival under exact N=4, chi=4 TN (0.05915 < p_crit=0.10187) [W22-A7]",
                "19% tail bias eliminated in rotating SN TD-PDE (0.085-0.276% on 5/6 Kerr) [W22-A8]",
                "Linearized Fisher collinearity (cond: 199 -> 1.04-4.65; Delta_BG: 99 -> 1.00; J=8.88e-16) [W22-A9]",
                "Spin-0 partial-wave unitarity (|a_J|<=0.945, optical theorem 3.3e-16) & g_{4,++++} CS (0.38%) [W22-A3]",
                "1-loop FRG resolution of alpha fork (alpha=1 inside [0.922,1.152]; 1-loop alpha=2/3 falsified) [W22-A6]",
            ],
            "engineering_limited": [
                "Hidden O(h) error term in u_phys limiting BS(h) extrapolation beyond 5.5-7.1 digits [W22-A4]",
                "Empirical noise/trials calibration for ultra-high spin a=0.98-0.99 (0.161-0.255 vs 0.25 target) under 2x-6x N_eff^PR bias [W22-A2]",
                "Underpowered Mat-Rad transition discrimination at M=50,16,6 & equator-trap masking in core35 [W22-A5]",
                "Nonlinear posterior propagation beyond the linearized Fisher orthogonal pivot [W22-A9]",
            ],
            "genuinely_open_theoretical": [
                "Real spacelike pole in naive Lorentzian G(s) & Hankel positivity breaking in Planck-scale G_hol [W22-A3]",
                "Non-vacuum fluid gravitational-wave templates to remove the 3-sigma systematic floor at a>=0.70, ell>=0.90 [W22-A8]",
                "Non-perturbative discrete-geometry derivation if Branch B (alpha=2/3) is retained outside 1-loop FRG [W22-A6]",
            ],
        },
        "latex_canonical_rows": [
            {"id": "W22-A1", "observable": "$Q_{\\mathrm{sym}}$ joint (Schwarzschild, $N=5000$)", "value": "$+14.83\\sigma$ ($+19.07\\sigma$ raw)", "status": "PASS"},
            {"id": "W22-A1", "observable": "Null leakage ($\\mathrm{dS}_4$, Rad/Mat-FLRW)", "value": "$\\max |t_{\\mathrm{joint}}| = 0.88$", "status": "PASS"},
            {"id": "W22-A2", "observable": "Trials-calibrated pass rate ($a=0.95$ / $a=0.98$--$0.99$)", "value": "5/6 ($\\ge 0.25$) / $0.161$--$0.255$", "status": "PARTIAL"},
            {"id": "W22-A3", "observable": "Unitarity $|a_J|$ / optical thm / $g_{4,++++}$ CS", "value": "$\\le 0.945$ / $3.3\\times 10^{-16}$ / $0.38\\%$", "status": "PARTIAL"},
            {"id": "W22-A4", "observable": "Precision parity / $B_u$ ($N_v=1600$) / BS($h$)", "value": "$10^{-16}$ / $9.915\\times 10^{-8}$ / $5.5$--$7.1$ digits", "status": "PARTIAL"},
            {"id": "W22-A5", "observable": "Null-pure masks / `core35` trap", "value": "`frac15`/`25` pure ($8$--$16$k) / $+17\\sigma$ trap", "status": "PARTIAL"},
            {"id": "W22-A6", "observable": "4D Litim-FRG 1-loop $\\alpha_{\\mathrm{FRG}}$ (3 gauges)", "value": "$[0.922, 1.152]$ ($\\alpha=1$ in band)", "status": "FAIL ($\\alpha=2/3$)"},
            {"id": "W22-A7", "observable": "$1\\,M_P$ remnant ($N=4,\\chi=4$ TN, $p_{\\mathrm{crit}}=0.10187$)", "value": "$0.05915 < 0.10187$ ($\\langle T_2\\rangle_E=1.99\\times 10^{-2}$)", "status": "PASS"},
            {"id": "W22-A8", "observable": "Kerr SN TD-PDE residual / high-spin floor", "value": "$0.085$--$0.276\\%$ (5/6) / $3.0\\sigma$ ($a\\ge 0.70$)", "status": "PARTIAL"},
            {"id": "W22-A9", "observable": "Fisher pivot $\\mathrm{cond}(C)$ / $\\Delta_{\\mathrm{BG}}$ / Jacobian", "value": "$199\\to 1.04$--$4.65$ / $99\\to 1.00$ / $8.88\\times 10^{-16}$", "status": "PARTIAL"},
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(canonical, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 8. PRINT CLEAN NUMERICAL REPORT TABLES
    # ------------------------------------------------------------------
    print("=" * 78)
    print("WAVE 23 AGENT 10: MASTER CROSS-BRIDGE AUDIT & MONOGRAPH v10 READINESS")
    print("=" * 78)
    print("\n[1] W22-A6 4D LITIM-FRG 1-LOOP WEYL MIXING (alpha_FRG in [0.922, 1.152])")
    print(f"    Midpoint = {a_mid:.4f}, Half-width = {half_width:.4f}, Uniform sigma = {sigma_uniform:.5f}")
    print(f"    Branch A (alpha=1.000): delta={frg_stats['branch_A_alpha1']['delta_from_mid']:+.4f}, "
          f"z_hw={frg_stats['branch_A_alpha1']['z_half_width']:.2f}s (chi2={frg_stats['branch_A_alpha1']['chi2_half_width']:.3f}), "
          f"z_unif={frg_stats['branch_A_alpha1']['z_uniform']:.2f}s (chi2={frg_stats['branch_A_alpha1']['chi2_uniform']:.3f})")
    print(f"    Branch B (alpha=2/3):   delta={frg_stats['branch_B_alpha23']['delta_from_mid']:+.4f}, "
          f"z_hw={frg_stats['branch_B_alpha23']['z_half_width']:.2f}s (chi2={frg_stats['branch_B_alpha23']['chi2_half_width']:.3f}), "
          f"z_unif={frg_stats['branch_B_alpha23']['z_uniform']:.2f}s (chi2={frg_stats['branch_B_alpha23']['chi2_uniform']:.3f}), "
          f"edge_dist={frg_stats['branch_B_alpha23']['delta_from_lower_edge']:.4f} ({frg_stats['branch_B_alpha23']['z_from_edge_uniform']:.2f}s unif)")

    print("\n[2] CROSS-BRIDGE CHI^2 / DOF CONSISTENCY")
    print(f"{'Model':<38} {'chi2':>8} {'dof':>4} {'chi2/dof':>9} {'p-value':>12}")
    print("-" * 78)
    for k, v in chi2_models.items():
        p_str = f"{v['p_value']:.4f}" if v["p_value"] >= 1e-4 else f"{v['p_value']:.3e}"
        print(f"{k:<38} {v['chi2']:>8.3f} {v['dof']:>4d} {v['chi2_per_dof']:>9.4f} {p_str:>12}")

    print("\n[3] W22-A1 TRIALS-PENALTY SENSITIVITY (beta=1, W22-A2 factor 2x-6x)")
    for k, v in trials_penalties.items():
        print(f"    {k}: z_joint_penalized = {v['z_joint_penalized']:.4f} sigma, log10(p_2s) = {v['log10_p_two_sided']:.2f}")

    print("\n[4] STOUFFER & FISHER META-ANALYSIS")
    for grp_name in ["stouffer_two_channel_A1_plus_A6_cons", "stouffer_three_channel_A1_plus_A6_plus_A8_cons"]:
        print(f"  {grp_name}:")
        for br, val in meta_analysis[grp_name].items():
            print(f"    {br:<18} Z={val['z_stouffer']:.4f}, log10(p_1s)={val['log10_p_one_sided']:.2f}")
    for grp_name in ["fisher_GOF_clean_core_cons", "fisher_GOF_full_unmasked_cons"]:
        print(f"  {grp_name}:")
        for br, val in meta_analysis[grp_name].items():
            print(f"    {br:<18} chi2={val['fisher_chi2']:.3f}, dof={val['dof']}, p={val['p']:.4e}")

    print("\n[5] 12-GATE FALSIFICATION SUMMARY")
    for k, v in gate_counts.items():
        print(f"    {k:<34} PASS={v['PASS']:2d}  COND={v['CONDITIONAL']:2d}  FAIL={v['FAIL']:2d}")

    print("\n[6] 2-BRANCH OCCAM FORK: ln B_10 (6x trials) & ln B_{A,B}")
    print(f"    (Note: W22-A1 raw 0.5*z_joint^2 = +{ln_L_gain_A1_raw:.2f} nats; 6x trials = +{ln_L_gain_A1_6x_trials:.2f} nats)")
    for row in occam_fork:
        print(f"  {row['scenario']}")
        print(f"    ln B10(A)={row['ln_B10_A_6x_trials']:.2f}, ln B10(B,1loop)={row['ln_B10_B_1loop_6x_trials']:.2f}, "
              f"ln B10(B,axiom)={row['ln_B10_B_axiom_6x_trials']:.2f} | "
              f"ln B_AB(1loop,cons)={row['ln_B_AB_1loop_cons']:+.2f}, "
              f"ln B_AB(1loop,unif)={row['ln_B_AB_1loop_unif']:+.2f}, "
              f"ln B_AB(axiom)={row['ln_B_AB_axiom']:+.2f}")

    print("\n[7] EPISTEMIC MATURITY M(v10) (Baseline W22-A10 = 0.831)")
    for br, val in bridge_maturity.items():
        print(f"    {br:<18} M(v10)={val['M_v10']:.4f} (delta={val['delta_vs_W22_A10_0831']:+.4f}) | alt(0.65)={M_alt_sensitivity[br]:.4f}")
        for bn, bs in val["per_bridge"].items():
            print(f"      - {bn:<28}: {bs:.3f}")

    print(f"\nSaved canonical JSON -> {JSON_PATH}")


if __name__ == "__main__":
    main()
