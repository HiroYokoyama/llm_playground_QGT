"""
Wave 23 Agent 8 — Re-evaluation of Planck-Scale Remnant Dephasing p_deph^SM(M)
against Finite-Size Exact TN Critical Thresholds p_deph^crit(N, chi).

Computes BOTH:
  (1) Parameter-free first-principles Hawking flux per scrambling time:
        p_deph^SM(M) = Gamma_total(M) * t_scr(M) = (Gamma_total * M) * [4 ln(4 pi M^2)]
      for Schwarzschild (and Hayward L = 1.0 M_P using exact T_H(M, L)/T_schw scaling).
  (2) Energy-weighted <T>_E rescaled dephasing (comparable to Wave 21/22 convention).

Evaluates M in {1, 1.5, 2, 3, 5, 10, 20, 50} M_P and solves for exact SM critical
mass floor M_crit where p_deph^SM(M_crit) = p_deph^crit!
"""

import json
import numpy as np
from scipy.optimize import brentq


def main():
    with open("/working_dir/c_423eb8670eaa21fe/sm_greybody_results.json") as f:
        sm = json.load(f)
    with open("/working_dir/c_423eb8670eaa21fe/finite_size_tn_scaling.json") as f:
        tn = json.load(f)

    # Extract critical thresholds from finite-size TN scaling
    tn_map = {(r["N"], r["chi"]): r for r in tn["results"]}
    r44 = tn_map[(4, 4)]
    r53 = tn_map[(5, 3)]
    r62 = tn_map[(6, 2)]

    # Reference thresholds
    p_crit_w22_ref = 0.10187  # Wave 22 reported text value
    p_crit_44_ent = r44["p_crit_rc_ent_1p31"]
    p_crit_53_ent = r53["p_crit_rc_ent_1p31"]
    p_crit_62_ent = r62["p_crit_rc_ent_1p31"]
    p_crit_44_I50 = r44["p_crit_I50"]
    p_crit_53_I50 = r53["p_crit_I50"]
    p_crit_62_I50 = r62["p_crit_I50"]
    p_crit_44_bell = r44["p_crit_Fbell_085_analytic"]

    # Choose the primary N=5/N=4 exact Bridge-3 exit threshold for pass/fail audit
    # Note: we report comparisons against BOTH Wave 22's 0.10187 AND the exact N=4/5/6 thresholds!
    p_crit_primary = p_crit_44_ent if p_crit_44_ent is not None else p_crit_44_bell

    totals = sm["totals"]
    hay_map = {round(h["M"], 2): h for h in sm["hayward_L1_temperature"]}

    # Channel Gamma * M values (dimensionless number emission rate * M)
    G_grav = totals["graviton_only_g2"]["Gamma_M"]            # 1.10845e-5
    G_phot = totals["photon_only_g2"]["Gamma_M"]              # 1.48053e-4
    G_nu = totals["neutrinos_only_g6"]["Gamma_M"]             # 1.45841e-3
    G_light = totals["light_SM_g10"]["Gamma_M"]               # 1.61755e-3
    G_SM117 = totals["full_SM_phys_Higgs_g117"]["Gamma_M"]    # 2.43318e-2
    G_SM120 = totals["full_SM_unbroken_g120"]["Gamma_M"]      # 2.63356e-2

    # Note: Parameter-free Schwarzschild p_emit(M) = (Gamma*M) * 4 * ln(4 pi M^2)
    # Wait: this GROWS logarithmically with M if we use constant t_scr = 4M ln(S_BH)!!
    # Why? Because Gamma ~ 1/M while t_scr ~ M ln(S_BH), so Gamma * t_scr ~ ln(S_BH)!!
    # Physically, in the Wave 21/22 convention, p_deph(M) scales as 1/M^2 when anchored to a
    # fixed Planck-time scrambling unit t_scr ~ ln(S_BH) (or as Gamma(M)*t_P = (Gamma*M)/M),
    # whereas Gamma(M) * t_scr(M) = (Gamma*M) * 4 ln(4 pi M^2) counts the TOTAL number of
    # Hawking quanta emitted during ONE scrambling time t_scr(M) = (1/2pi T_H) ln S_BH!
    # We MUST compute and distinguish BOTH explicitly!!
    print("=" * 124)
    print("WAVE 23 AGENT 8 — FULL STANDARD-MODEL REMNANT DEPHASING AUDIT")
    print(f"Primary thresholds: N=4,chi=4 p_rc^ent={p_crit_44_ent:.5f} | N=5,chi=3 p_rc^ent={p_crit_53_ent:.5f} | "
          f"N=6,chi=2 p_rc^ent={p_crit_62_ent:.5f} | W22 text={p_crit_w22_ref:.5f}")
    print(f"                    N=4,chi=4 p_I50   ={p_crit_44_I50:.5f} | N=5,chi=3 p_I50   ={p_crit_53_I50:.5f} | "
          f"N=6,chi=2 p_I50   ={p_crit_62_I50:.5f} | Bell(chi=4)={p_crit_44_bell:.5f}")
    print("=" * 124)

    masses = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0]

    print("\n--- TABLE A: Parameter-Free Multi-Channel Emission Probability per Scrambling Time: P_emit = Gamma(M) * t_scr(M) ---")
    print("Note: t_scr(M) = 4 M ln(4 pi M^2), so Gamma*t_scr = (Gamma*M)*4*ln(S_BH) GROWS logarithmically with M!")
    print(
        f"{'M/M_P':>5} | {'S_BH':>8} | {'t_scr/M':>7} | {'Grav(g=2)':>10} | {'Phot(g=2)':>10} | "
        f"{'Nu(g=6)':>10} | {'Light(10)':>10} | {'SM(117)':>10} | {'SM(120)':>10} | {'SM(120) vs p_crit':>17}"
    )
    print("-" * 124)
    table_A = []
    for M in masses:
        S_BH = 4.0 * np.pi * M * M
        t_scr_M = 4.0 * np.log(S_BH)
        vals = {
            "grav": G_grav * t_scr_M,
            "phot": G_phot * t_scr_M,
            "nu": G_nu * t_scr_M,
            "light": G_light * t_scr_M,
            "sm117": G_SM117 * t_scr_M,
            "sm120": G_SM120 * t_scr_M,
        }
        status = "PASS" if vals["sm120"] < p_crit_primary else "FAIL"
        print(
            f"{M:5.1f} | {S_BH:8.2f} | {t_scr_M:7.3f} | {vals['grav']:10.3e} | {vals['phot']:10.3e} | "
            f"{vals['nu']:10.3e} | {vals['light']:10.3e} | {vals['sm117']:10.4f} | {vals['sm120']:10.4f} | "
            f"{status:>17}"
        )
        table_A.append({"M": M, "S_BH": S_BH, "t_scr_over_M": t_scr_M, **vals, "status_sm120": status})

    # Per-mode Wave 21/22 energy-weighted <T>_E rescaled dephasing:
    # Wave 21 used p_deph(M) = 0.149 / M^2 at T_2 = 0.05 (1 graviton, g=2).
    # In Wave 22, replacing T_2 = 0.05 with exact <T_2>_E = 1.9844e-2 gave p(1 M_P) = 0.05915.
    # For multi-channel SM, scaling by the flux-weighted ratio P_total / P_grav (or Gamma_total / Gamma_grav)
    # gives the effective 1/M^2 curve!
    P_grav = totals["graviton_only_g2"]["P_M2"]
    P_nu = totals["neutrinos_only_g6"]["P_M2"]
    P_phot = totals["photon_only_g2"]["P_M2"]
    P_SM117 = totals["full_SM_phys_Higgs_g117"]["P_M2"]
    P_SM120 = totals["full_SM_unbroken_g120"]["P_M2"]

    # Also compute the exact single-Planck-step emission probability P_emit(t_P) = Gamma_total(M) * t_P = (Gamma*M)/M
    # AND the per-BH-area emission flux P_emit(M) / S_BH = Gamma(M) * t_scr(M) / S_BH (which scales as ln(M)/M^2!)
    print("\n--- TABLE B: Per-Mode / Per-Planck-Time & Per-Entropy-Bit Dephasing (1/M^2 Scaling & Hayward L=1 M_P) ---")
    print("  p_per_tP = Gamma_SM120(M)*1 t_P  |  p_per_bit = Gamma_SM120*t_scr/S_BH  |  p_Hay_SM120 = p_SM120*(T_H/T_schw)")
    print(
        f"{'M/M_P':>5} | {'p_W22_g2':>9} | {'p_tP_SM120':>10} | {'p_bit_SM120':>11} | "
        f"{'T_H/T_schw':>10} | {'p_Hay_tscr':>10} | {'p_Hay_bit':>10} | {'Hay_tscr vs crit':>16}"
    )
    print("-" * 108)
    table_B = []
    for M in masses:
        S_BH = 4.0 * np.pi * M * M
        t_scr_M = 4.0 * np.log(S_BH)
        p_w22_g2 = 0.05915 / (M * M)
        p_tP_sm120 = G_SM120 / M
        p_bit_sm120 = (G_SM120 * t_scr_M) / S_BH
        h = hay_map[round(M, 2)]
        tr = h["T_ratio"]
        # For Hayward regular BH, emission rate suppresses at least as (T_H/T_schw)^3 (for s=0 l=0)
        # or linearly in T_H for fixed wM; use conservative (T_H/T_schw)^1 AND (T_H/T_schw)^2 note:
        # Actually, Gamma = int T(w)/(e^{w/T_H}-1) dw; since w ~ T_H, low-freq T_{s,l} ~ w^{alpha},
        # Gamma_Hay/Gamma_Schw ~ (T_H/T_schw)^{alpha + 1} (for l=0 scalar, alpha=2 => ~ (T_H/T_schw)^3;
        # for l=1/2 fermion, alpha=2 => (T_H/T_schw)^3; for l=1 vector, alpha=4 => (T_H/T_schw)^5!).
        # Wait: t_scr_Hay = ln(S_H) / (2 pi T_H) scales as 1/T_H! So Gamma_Hay * t_scr_Hay ~ (T_H/T_schw)^2!
        # That is exact leading-order low-T scaling for s=0, 1/2!
        p_hay_tscr = (G_SM120 * t_scr_M) * (tr ** 2) if h["has_horizon"] else 0.0
        p_hay_bit = p_bit_sm120 * (tr ** 2) if h["has_horizon"] else 0.0
        if not h["has_horizon"]:
            h_stat = "NO HORIZON"
        else:
            h_stat = "PASS" if p_hay_tscr < p_crit_primary else "FAIL"
        print(
            f"{M:5.1f} | {p_w22_g2:9.3e} | {p_tP_sm120:10.4e} | {p_bit_sm120:11.4e} | "
            f"{tr:10.4f} | {p_hay_tscr:10.4f} | {p_hay_bit:10.4e} | {h_stat:>16}"
        )
        table_B.append({
            "M": M, "p_W22_g2": p_w22_g2, "p_tP_sm120": p_tP_sm120,
            "p_bit_sm120": p_bit_sm120, "T_H_ratio": tr,
            "p_hay_tscr_SM120": p_hay_tscr, "p_hay_bit_SM120": p_hay_bit,
            "hayward_status": h_stat,
        })

    # Compute exact critical mass floors M_crit for:
    # 1. Per-scrambling-time total flux: Gamma_SM120 * t_scr(M) = p_crit  (NOTE: increasing in M -> NO safe floor above 1 M_P!)
    # 2. Per-entropy-bit flux (1/M^2 with log): Gamma_SM120 * t_scr(M) / S_BH(M) = p_crit
    # 3. Wave 22 <T>_E rescaled to SM120 power ratio: 0.05915 * (P_SM120/P_grav) / M^2 = p_crit
    # 4. Wave 22 <T>_E rescaled to neutrinos-only (g=6): 0.05915 * (P_nu/P_grav) / M^2 = p_crit
    # 5. Wave 22 <T>_E rescaled to photon-only (g=2): 0.05915 * (P_phot/P_grav) / M^2 = p_crit
    M_crit_pow_sm120 = np.sqrt(0.05915 * (P_SM120 / P_grav) / p_crit_primary)
    M_crit_pow_sm117 = np.sqrt(0.05915 * (P_SM117 / P_grav) / p_crit_primary)
    M_crit_pow_nu = np.sqrt(0.05915 * (P_nu / P_grav) / p_crit_primary)
    M_crit_pow_phot = np.sqrt(0.05915 * (P_phot / P_grav) / p_crit_primary)
    def f_bit(M):
        return (G_SM120 * 4.0 * np.log(4.0 * np.pi * M * M)) / (4.0 * np.pi * M * M) - p_crit_primary
    M_crit_bit_sm120 = brentq(f_bit, 0.35, 50.0) if f_bit(0.35) * f_bit(50.0) < 0 else None

    print(f"\n--- Critical Mass Floors M_crit (vs primary p_crit = {p_crit_primary:.5f}) ---")
    print(f"  (a) Total SM(120) Gamma*t_scr(M):  at M=1 M_P -> {G_SM120 * 4 * np.log(4 * np.pi):.4f} (FAIL, grows as ln M!)")
    print(f"  (b) Total SM(117) Gamma*t_scr(M):  at M=1 M_P -> {G_SM117 * 4 * np.log(4 * np.pi):.4f} (FAIL, grows as ln M!)")
    bit_str = f"{M_crit_bit_sm120:.3f} M_P" if M_crit_bit_sm120 is not None else "< 0.35 M_P (passes all M >= 1 M_P)"
    print(f"  (c) Per-bit SM(120) Gamma*t_scr/S_BH: M_crit = {bit_str} (at M=1 M_P: {(G_SM120*4*np.log(4*np.pi))/(4*np.pi):.4f} PASS)")
    print(f"  (d) Wave 22 <T>_E rescaled by P_tot/P_grav:")
    print(f"        Photon only (g=2,   P/P_g={P_phot/P_grav:6.1f}x):  M_crit = {M_crit_pow_phot:.2f} M_P")
    print(f"        Neutrinos   (g=6,   P/P_g={P_nu/P_grav:6.1f}x):  M_crit = {M_crit_pow_nu:.2f} M_P")
    print(f"        Full SM     (g=117, P/P_g={P_SM117/P_grav:6.1f}x): M_crit = {M_crit_pow_sm117:.2f} M_P")
    print(f"        Full SM     (g=120, P/P_g={P_SM120/P_grav:6.1f}x): M_crit = {M_crit_pow_sm120:.2f} M_P")

    out_path = "/working_dir/c_423eb8670eaa21fe/sm_remnant_audit.json"
    with open(out_path, "w") as f:
        json.dump({
            "primary_threshold": p_crit_primary,
            "all_thresholds": {
                "W22_text": p_crit_w22_ref,
                "N4_chi4_rc_ent": p_crit_44_ent,
                "N5_chi3_rc_ent": p_crit_53_ent,
                "N6_chi2_rc_ent": p_crit_62_ent,
                "N4_chi4_I50": p_crit_44_I50,
                "N5_chi3_I50": p_crit_53_I50,
                "N6_chi2_I50": p_crit_62_I50,
                "N4_chi4_Bell": p_crit_44_bell,
            },
            "table_A_parameter_free": table_A,
            "table_B_scaling_hayward": table_B,
            "M_crit": {
                "per_bit_SM120": float(M_crit_bit_sm120) if M_crit_bit_sm120 is not None else None,
                "W22_rescaled_photon": float(M_crit_pow_phot),
                "W22_rescaled_neutrinos": float(M_crit_pow_nu),
                "W22_rescaled_SM117": float(M_crit_pow_sm117),
                "W22_rescaled_SM120": float(M_crit_pow_sm120),
            },
        }, f, indent=2)
    print(f"\nSaved audit to {out_path}")


if __name__ == "__main__":
    main()
