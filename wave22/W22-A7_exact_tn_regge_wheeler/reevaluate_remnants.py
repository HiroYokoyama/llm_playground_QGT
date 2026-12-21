"""
Wave 22 Agent 7 — Re-evaluation of Planck-Scale Remnant Horizon-Scrambling Dephasing
p_deph(M) for M in {1, 1.5, 2, 3, 5, 10} M_P using:
  - Exact Schwarzschild Regge-Wheeler s=-2, l=2 greybody barrier T_2(w)
  - Exact Hayward regular BH (L = 1.0 M_P) comparison
  - Exact chi=4 (dim = 256) TN uncalibrated critical thresholds p_deph^crit
"""

import json
import numpy as np


def main():
    with open("/working_dir/c_c9d596897949115f/regge_wheeler_results.json") as f:
        rw = json.load(f)
    with open("/working_dir/c_c9d596897949115f/chi4_tn_results.json") as f:
        tn = json.load(f)

    # Wave 21 reference parameters
    p_crit_w21 = 0.13301
    T2_w21 = 0.05
    p_1MP_w21 = 0.149

    # Wave 22 exact greybody values
    T2_peak_schw = rw["hawking_peak_2p82"]["T"]          # 7.157842e-6
    T2_avg_N = rw["thermal_averages"]["T2_avg_N"]        # 5.687091e-3
    T2_avg_E = rw["thermal_averages"]["T2_avg_E"]        # 1.985057e-2
    Gamma2_axial_M = rw["thermal_averages"]["Gamma2_times_M"]
    Gamma2_total_M = 2.0 * Gamma2_axial_M                # axial (RW) + polar (Zerilli) isospectral

    # Wave 22 exact chi=4 TN critical thresholds
    p_crit_I50 = tn["critical_thresholds"]["p_crit_I_BR_50pct"]                # 0.05365
    p_crit_rc_ent = tn["critical_thresholds"]["p_crit_rc_norm_ent_1p31"]       # 0.10187
    p_crit_bell = tn["critical_thresholds"]["p_crit_Fpetz_bell_085_analytic"]  # 0.10557
    p_crit_cav = tn["critical_thresholds"]["p_crit_Fpetz_cav_085"]             # 0.15236

    # Strictest exact TN threshold (entropy-scaled Bridge 3 exit)
    p_crit_ref = p_crit_rc_ent

    masses = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    hayward_map = {round(h["M"], 2): h for h in rw["hayward_L1_peak"]}

    print("=" * 116)
    print("WAVE 22 AGENT 7 — PLANCK-SCALE REMNANT DEPHASING p_deph(M) RE-EVALUATION")
    print(f"Wave 21 baseline: T_2 = {T2_w21}, p_deph(1 M_P) = {p_1MP_w21}, p_crit^W21 = {p_crit_w21}")
    print(f"Wave 22 exact RW: T_2(w_peak) = {T2_peak_schw:.6e}, <T_2>_N = {T2_avg_N:.6e}, <T_2>_E = {T2_avg_E:.6e}")
    print(f"Wave 22 exact TN: p_crit(r_c^ent=1.31) = {p_crit_rc_ent:.5f}, p_crit(Bell) = {p_crit_bell:.5f}, p_crit(cav) = {p_crit_cav:.5f}, p_crit(I50) = {p_crit_I50:.5f}")
    print("=" * 116)
    print(
        f"{'M/M_P':>5} | {'S_BH':>8} | {'p_W21':>8} | {'p_peak':>10} | {'p_<T2>_N':>10} | "
        f"{'p_<T2>_E':>10} | {'P_emit_scr':>10} | {'p_Hay(pk)':>10} | {'Status (vs 0.102)':>17}"
    )
    print("-" * 116)

    rows = []
    for M in masses:
        S_BH = 4.0 * np.pi * M * M
        t_scr_over_M = 4.0 * np.log(S_BH)  # t_scr = (1 / 2 pi T_H) ln S_BH = 4 M ln(4 pi M^2)

        # Wave 21 parametric curve: p_deph(M) = 0.149 / M^2
        p_w21 = p_1MP_w21 / (M * M)

        # Rescaled with exact Schwarzschild T_2(w_peak), <T_2>_N, <T_2>_E
        p_peak = p_w21 * (T2_peak_schw / T2_w21)
        p_avg_N = p_w21 * (T2_avg_N / T2_w21)
        p_avg_E = p_w21 * (T2_avg_E / T2_w21)

        # First-principles parameter-free Hawking graviton emission probability per scrambling time:
        # P_emit(M) = Gamma_2_total(M) * t_scr(M) = (2 * Gamma_2_axial * M) * (4 ln(4 pi M^2))
        P_emit_scr = Gamma2_total_M * t_scr_over_M

        # Hayward L=1.0 M_P rescaled at w_peak
        h = hayward_map[round(M, 2)]
        if h["has_horizon"]:
            p_hay = p_w21 * (h["T"] / T2_w21)
            p_hay_str = f"{p_hay:10.3e}"
        else:
            p_hay = None
            p_hay_str = "NO HORIZON"

        # Status against strictest Bridge 3 exit (0.10187) across all exact-T_2 models
        max_exact_p = max(p_peak, p_avg_N, p_avg_E, P_emit_scr)
        if max_exact_p < p_crit_I50:
            status = "PASS (all)"
        elif max_exact_p < p_crit_ref:
            status = "PASS (Bridge 3)"
        else:
            status = "FAIL"

        print(
            f"{M:5.1f} | {S_BH:8.2f} | {p_w21:8.5f} | {p_peak:10.3e} | {p_avg_N:10.3e} | "
            f"{p_avg_E:10.3e} | {P_emit_scr:10.3e} | {p_hay_str:>10} | {status:>17}"
        )

        rows.append({
            "M_over_MP": M,
            "S_BH": float(S_BH),
            "t_scr_over_M": float(t_scr_over_M),
            "p_W21_param": float(p_w21),
            "p_exact_peak": float(p_peak),
            "p_exact_avg_N": float(p_avg_N),
            "p_exact_avg_E": float(p_avg_E),
            "P_emit_per_tscr": float(P_emit_scr),
            "p_hayward_L1_peak": float(p_hay) if p_hay is not None else None,
            "margin_vs_0p10187_peak": float(p_crit_ref / p_peak),
            "margin_vs_0p10187_avg_E": float(p_crit_ref / p_avg_E),
            "margin_vs_0p10187_P_emit": float(p_crit_ref / P_emit_scr),
            "status_vs_0p10187": status,
        })

    # Also print worst-case check: if Wave 21's p_1MP = 0.149 is ALREADY anchored at <T_2>_E = 0.05?
    # No, Wave 21 explicitly used T_2 = 0.05 as a parametric guess; replacing T_2 = 0.05 with exact values
    # gives safety margins at M = 1 M_P:
    r1 = rows[0]
    print("\n--- M = 1.0 M_P Safety Margin vs Exact chi=4 TN p_crit = 0.10187 ---")
    print(f"  Exact Hawking peak T_2(w_peak) = {T2_peak_schw:.6e}: p_deph = {r1['p_exact_peak']:.3e}  (safety factor {r1['margin_vs_0p10187_peak']:.1f}x below p_crit)")
    print(f"  Exact number-avg  <T_2>_N      = {T2_avg_N:.6e}: p_deph = {r1['p_exact_avg_N']:.3e}  (safety factor {p_crit_ref / r1['p_exact_avg_N']:.1f}x below p_crit)")
    print(f"  Exact energy-avg  <T_2>_E      = {T2_avg_E:.6e}: p_deph = {r1['p_exact_avg_E']:.3e}  (safety factor {r1['margin_vs_0p10187_avg_E']:.2f}x below p_crit)")
    print(f"  First-principles  Gamma_2*tscr = {r1['P_emit_per_tscr']:.3e}: p_deph = {r1['P_emit_per_tscr']:.3e}  (safety factor {r1['margin_vs_0p10187_P_emit']:.0f}x below p_crit)")
    print(f"  Contrast: Wave 21 parametric T_2 = 0.05:          p_deph = {r1['p_W21_param']:.5f}  (FAIL: > 0.13301 and > 0.10187)")

    out_path = "/working_dir/c_c9d596897949115f/remnant_reevaluation.json"
    with open(out_path, "w") as f:
        json.dump({"thresholds": {
            "p_crit_W21": p_crit_w21,
            "p_crit_I50": p_crit_I50,
            "p_crit_rc_ent": p_crit_rc_ent,
            "p_crit_bell_petz": p_crit_bell,
            "p_crit_cav_petz": p_crit_cav,
        }, "rows": rows}, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
