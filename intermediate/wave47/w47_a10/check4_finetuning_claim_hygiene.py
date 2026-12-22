#!/usr/bin/env python3
"""
Wave 47 Track W47-A10 — Check 4 (Independent from scratch)
Fine-Tuning & Claim-Hygiene Audit across all surviving islands as of Wave 46/47:
  1. T8 Real scalar Higgs-portal DM: m_S = 62.58 GeV (~0.13% mass tuning vs m_h/2 = 62.50 GeV)
  2. Starobinsky + R^3 inflation: |c_4| < 1e-8 operator tuning (and |c_3| ~ 1e-5 hierarchy)
  3. EMD freeze-out: T_reh <= 200 GeV window (vs BBN floor ~4-5 MeV and M_inf ~ 3e13 GeV)
  4. Quantitative naturalness / Barbieri-Giudice table and residual-hype / pre-2050
     falsifiability audit across all 9 models.

Outputs: check4_results.json in the same directory.
"""
import json
import math
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    # --- Island 1: T8 Real Scalar Higgs-Portal DM ---
    m_S = 62.58
    m_h_nom = 125.00
    m_h_pdg = 125.25
    m_h_pdg_err = 0.17
    dm_nom = abs(m_S - 0.5 * m_h_nom)
    frac_t8_nom = dm_nom / (0.5 * m_h_nom)
    bg_t8_nom = m_S / dm_nom
    dm_pdg = abs(m_S - 0.5 * m_h_pdg)
    frac_t8_pdg = dm_pdg / (0.5 * m_h_pdg)
    bg_t8_pdg = m_S / dm_pdg
    # Note: fractional uncertainty in m_h/2 itself
    half_mh_err = 0.5 * m_h_pdg_err

    # --- Island 2: Starobinsky + R^3 Inflation (|c_4| < 1e-8) ---
    # At horizon exit N* = 55, y_* = R_*/M^2 ~ 150-165 (Starobinsky: y_* ~ 4 N* / 3 ~ 73? Wait:
    # Let's compute exact y_* in pure Starobinsky: f'(y) = 1 + y/3 = exp(sqrt(2/3) phi/m_P) ~ 4 N*/3
    # => y_* ~ 4 N* = 220! For N*=50 -> y_* ~ 200; N*=60 -> y_* ~ 240!
    N_star = 55.0
    y_star_staro = 4.0 * N_star  # exact leading-order Starobinsky result: y_* = 4 N*
    # Potential perturbation from c_4 R^4 / M^6 relative to R^2 / (6 M^2):
    #   eps_4 = |c_4| * y_*^4 / (y_*^2 / 6) = 6 |c_4| y_*^2
    #   And in Einstein frame, delta_eta / eta ~ (4/3) * 6 c_4 y_*^2 / (1 / (3 N_*)) ...
    #   More precisely, U(phi) ~ (3/4) M^2 m_P^2 [1 - 2 e^{-x} - 6 c_4 y^2 ... ] where x = sqrt(2/3) phi/m_P
    #   To keep |delta n_s| < 0.004 (Planck 1-sigma), we need the c_4 term in dU/dphi to stay < O(0.1) * (2 e^{-x}):
    #   In U(y), c_4 y^4 contributes relative correction 6 c_4 y^2 to F(y), and in f'(y) contributes 4 c_4 y^3
    #   which dominates over y/3 by factor 12 c_4 y^2. In U(y) ~ (y fR - F)/(2 fR^2), the leading shift is:
    #     delta U / U ~ -2 c_4 y^2  (wait: y*4c4*y^3 - c4*y^4 = 3 c4 y^4; divided by y^2/6 -> 18 c4 y^2;
    #     minus 2 * (12 c4 y^2) = -6 c4 y^2!)
    #   For slope delta(epsilon_V) / epsilon_V ~ |6 c_4 y_*^2 * (2 y_*)| / ... -> ~ 12 c_4 y_*^3!
    #   Requiring 12 |c_4| y_*^3 < 0.05 (so delta r / r < 5%, delta n_s < 0.002) at y_* = 220:
    c4_bound_exact = 0.05 / (12.0 * y_star_staro**3)
    c4_claimed = 1.0e-8
    # Relative to O(1) Wilson coefficient in generic quantum gravity EFT:
    c4_log10_tuning = math.log10(c4_claimed)
    c3_claimed_abs = 1.0 / (18.0 * 6667.0)  # 8.333e-6
    c3_log10_tuning = math.log10(c3_claimed_abs)
    # Also compute actual perturbation to F and slope at |c_4| = 1e-8
    c4_F_ratio = 6.0 * c4_claimed * y_star_staro**2
    c4_slope_ratio = 12.0 * c4_claimed * y_star_staro**3

    # --- Island 3: EMD Freeze-Out (T_reh <= 200 GeV) ---
    T_reh_max = 200.0        # GeV
    T_BBN_min = 0.004        # GeV (4 MeV standard BBN lower bound; de Salas et al. 2015)
    M_inf = 3.0e13           # GeV (Starobinsky scalaron mass M ~ 1.3e-5 m_P)
    log_window_bbn = math.log10(T_reh_max / T_BBN_min)
    ln_window_bbn = math.log(T_reh_max / T_BBN_min)
    log_gap_to_Minf = math.log10(T_reh_max / M_inf)
    # Required decay rate Gamma_phi ~ H(T_reh) = sqrt(pi^2 g_* / 90) T_reh^2 / m_P
    m_P = 2.4353e18
    g_star = 106.75
    H_at_200GeV = math.sqrt(math.pi**2 * g_star / 90.0) * T_reh_max**2 / m_P
    # If modulus decays gravitationally Gamma_phi ~ m_phi^3 / (4 pi m_P^2):
    m_phi_grav_200GeV = (4.0 * math.pi * m_P**2 * H_at_200GeV) ** (1.0 / 3.0)

    # --- Combined multiplicative tuning (naively assuming independent parameters) ---
    # T8 * R^3 c_4 * R^3 c_3 (NOT multiplying EMD log-window since 4.7 decades is broad!)
    naive_combined_tuning_factor = (1.0 / frac_t8_nom) * (1.0 / c4_claimed) * (1.0 / c3_claimed_abs)

    # --- Audit of claimed surviving islands & residual hype ---
    claim_hygiene_findings = [
        {
            "issue_id": "H1",
            "severity": "HIGH",
            "finding": "Patchwork EFT packaged as a single unified framework",
            "detail": (
                "No single action generates Starobinsky R^2 + R^3, the real scalar Higgs-portal S, "
                "the heavy EMD modulus Phi, and the UV quantum-gravity dispersion scale M_f ~ M_P. "
                "The Starobinsky coupling alpha_R = m_P^2 / (6 M^2) ~ 9.86e8 is disconnected by ~9 orders "
                "of magnitude from standard asymptotic safety / 1-loop SM running."
            ),
        },
        {
            "issue_id": "H2",
            "severity": "HIGH",
            "finding": "No genuinely unique pre-2050 falsifiable signature",
            "detail": (
                "Every surviving pre-2050 observable is either (a) degenerate with standard literature "
                "baselines (Starobinsky+R^3 CMB observables, Higgs-portal singlet DM, standard SM EFT "
                "RG running of lambda_hS), or (b) buried below the neutrino fog (T8 sigma_SI ~ 5.8e-50 cm^2)."
            ),
        },
        {
            "issue_id": "H3",
            "severity": "MEDIUM",
            "finding": "Overclaiming f_BE vs Gondolo-Gelmini significance at T8",
            "detail": (
                "At freeze-out x_f ~ 20-25, Bose-Einstein vs Maxwell-Boltzmann distributions differ by "
                "O(exp(-x_f)) ~ 1e-9. The real suppression near 62.58 GeV comes from exact resonance "
                "kinematics and thermal averaging, and swings by ~1-2 orders of magnitude within the "
                "PDG 2024 Higgs mass error bar (125.25 +- 0.17 GeV)."
            ),
        },
        {
            "issue_id": "H4",
            "severity": "MEDIUM",
            "finding": "Unstated |c_4| < 1e-8 and |c_3| ~ 8.3e-6 Wilson coefficient fine-tuning",
            "detail": (
                "In a generic curvature expansion with O(1) Wilson coefficients at scale M, preserving "
                "Starobinsky inflation requires suppressing c_3 to ~10^-5 and c_4 to <10^-8 (12 orders "
                "of magnitude below naive O(1) in slope sensitivity). This is not protected by any "
                "symmetry derived from the framework."
            ),
        },
        {
            "issue_id": "H5",
            "severity": "LOW-MEDIUM",
            "finding": "Convention mismatch between delta = -8.0e-5 and y_crit = +6667",
            "detail": (
                "Standard f(R) = R + (R^2/6M^2)(1 + delta R/M^2) gives y_crit = 1/(3|delta|) = 4166.7, "
                "not 6667. Reaching y_crit = 6667 requires |c_3| = 1/(18*6667) = 8.333e-6 = |delta|/9.6."
            ),
        },
    ]

    summary = {
        "check": "Check 4: Independent fine-tuning & claim-hygiene audit",
        "islands": {
            "T8_higgs_portal_resonance": {
                "m_S_GeV": m_S,
                "m_h_nominal_GeV": m_h_nom,
                "Delta_m_S_nominal_GeV": dm_nom,
                "fractional_tuning_nominal_pct": 100.0 * frac_t8_nom,
                "BG_sensitivity_nominal": bg_t8_nom,
                "m_h_PDG2024_GeV": m_h_pdg,
                "m_h_PDG2024_half_error_GeV": half_mh_err,
                "Delta_m_S_PDG_GeV": dm_pdg,
                "fractional_tuning_PDG_pct": 100.0 * frac_t8_pdg,
                "BG_sensitivity_PDG": bg_t8_pdg,
                "verdict": "FINE-TUNED (0.13% nominal; uncertainty in m_h/2 exceeds offset)",
            },
            "Starobinsky_R3_higher_curvatures": {
                "y_star_approx_at_N55": y_star_staro,
                "c3_abs_for_ycrit_6667": c3_claimed_abs,
                "c3_log10_suppression": c3_log10_tuning,
                "c4_claimed_upper_bound": c4_claimed,
                "c4_analytic_bound_from_slope_lt_5pct": c4_bound_exact,
                "c4_log10_suppression": c4_log10_tuning,
                "at_c4_1e_8_F_ratio": c4_F_ratio,
                "at_c4_1e_8_slope_ratio": c4_slope_ratio,
                "verdict": "SEVERELY FINE-TUNED (|c_4| < 1e-8 required without symmetry protection)",
            },
            "EMD_freeze_out_window": {
                "T_reh_upper_GeV": T_reh_max,
                "T_BBN_lower_GeV": T_BBN_min,
                "viable_decades_above_BBN": log_window_bbn,
                "viable_efolds_above_BBN": ln_window_bbn,
                "decades_below_M_inf": log_gap_to_Minf,
                "H_at_200GeV_in_GeV": H_at_200GeV,
                "grav_decay_modulus_mass_for_200GeV_in_GeV": m_phi_grav_200GeV,
                "verdict": "NOT FINE-TUNED in log space (4.7 decades), but adds ad-hoc hidden modulus sector",
            },
        },
        "naive_combined_tuning_factor_T8_x_R3": naive_combined_tuning_factor,
        "claim_hygiene_findings": claim_hygiene_findings,
        "verdict": "FAIL",
        "verdict_rationale": (
            "The surviving islands require unmotivated fine-tuning (0.13% mass tuning in T8, "
            "|c_4| < 1e-8 and |c_3| ~ 8.3e-6 in R^3 inflation) plus an ad-hoc hidden modulus "
            "sector for EMD freeze-out (4.7 decades above BBN, no tuning in log space, but "
            "structurally disconnected). Residual claims of unification or unique pre-2050 "
            "falsifiability fail adversarial referee review."
        ),
    }

    out_path = os.path.join(OUT_DIR, "check4_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== CHECK 4 SUMMARY ===")
    print(f"T8 tuning (m_h=125.00): {100*frac_t8_nom:.3f}% (BG={bg_t8_nom:.0f})")
    print(f"T8 tuning (m_h=125.25): {100*frac_t8_pdg:.3f}% (BG={bg_t8_pdg:.0f}), m_h/2 err=+-{half_mh_err:.3f} GeV")
    print(f"R^3 |c_4| analytic slope<5% bound at y_*={y_star_staro:.0f}: {c4_bound_exact:.2e} (claimed < 1e-8)")
    print(f"EMD viable window above BBN: {log_window_bbn:.2f} decades (m_phi_grav ~ {m_phi_grav_200GeV:.2e} GeV)")
    print(f"Naive combined tuning factor (T8 * c3 * c4): {naive_combined_tuning_factor:.2e}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
