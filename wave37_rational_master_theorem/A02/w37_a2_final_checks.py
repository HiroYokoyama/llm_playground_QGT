"""
Wave 37 Track A2 - Part 3:
1. Small-Q_* scan for Warm Linear Inflation c=1 to locate exact P-ACT-LB
   1-sigma crossing (n_s in [0.9709, 0.9777]).
2. Option 1 fine-tuned Higgs-funnel check (M_S in [61, 64] GeV, lHS=0.28).
3. Consolidated JSON + CSV summary table of ALL 6 axioms (A1-A6).
"""
import csv
import json
import numpy as np
from w37_a2_gq_and_background import warm_linear_observables
from w37_a2_ew_and_dm import singlet_dm_observables
from scipy.interpolate import CubicSpline

def main():
    with open("/working_dir/c_dde75676184fc538/w37_a2_gq_bg.json") as f:
        bg = json.load(f)
    Q_grid = np.array(bg["G_Q_scan"]["Q"])
    G_vals = np.array(bg["G_Q_scan"]["G_num_c1"])
    cs_logG = CubicSpline(np.log10(Q_grid), np.log10(np.maximum(G_vals, 1e-6)))

    print("=== 1. Small-Q_* P-ACT-LB Crossing Check (Warm Linear c=1, N_*=60) ===")
    print(f"{'Q_*':>10} | {'n_s (th)':>9} | {'n_s (nt)':>9} | {'T/H (th)':>9} | {'r (th)':>10} | {'P-ACT-LB?':>9}")
    print("-" * 70)
    small_q_rows = []
    for Qs in [1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2]:
        o_th = warm_linear_observables(Qs, N_star=60.0, cs_logG=cs_logG, thermalized=True)
        o_nt = warm_linear_observables(Qs, N_star=60.0, cs_logG=cs_logG, thermalized=False)
        small_q_rows.append({"Q_star": Qs, "th": o_th, "nt": o_nt})
        flag = "PASS" if o_th["in_PACTLB_1sig"] else "FAIL"
        print(f"{Qs:10.5f} | {o_th['n_s']:9.5f} | {o_nt['n_s']:9.5f} | {o_th['T_over_H']:9.2f} | {o_th['r']:10.2e} | {flag:>9}")

    print("\n=== 2. Option 1 Higgs Funnel Check (M_S in [61.5, 64.0] GeV, lHS=0.28) ===")
    funnel_rows = []
    for ms in [61.5, 62.0, 62.4, 62.55, 62.7, 63.0, 63.5, 64.0]:
        d = singlet_dm_observables(ms, lambda_HS=0.28)
        funnel_rows.append(d)
        print(f"  M_S={ms:6.2f} GeV | Omega h^2={d['Omega_h2']:.2e} | sig_eff={d['sigma_SI_eff_cm2']:.2e} | "
              f"BR_inv={d['BR_h_inv']:.3f} | LZ={str(d['passes_LZ']):>5} | Hinv={str(d['passes_Hinv']):>5}")

    # 3. Consolidated 6-Axiom Matrix
    matrix = [
        {
            "Model": "Baseline C7 (Warm Linear c=1, pure SM)",
            "A1_Perturbativity_Unitarity": "PASS (g,h in [0.05,0.15], m_max/T<=0.10)",
            "A2_Reheating_BBN": "PASS (graceful warm exit; rho_R dominates naturally)",
            "A3_PACTLB_1sig_Thermal": "FAIL (exact num G(Q): n_s in [0.9839, 1.0039] at N*=60, [0.9807, 1.0023] at N*=50; r<=8.3e-4; thermal Q<<1e-3 required to dip into [0.9709,0.9777])",
            "A4_2loop_EW_Stability_MP": "FAIL (pure SM: mu_inst=9.30e9 GeV, lambda_H(M_P)=-0.01383)",
            "A5_DM_LZ2024_Relic": "PASS (no extra stable DM claimed; or N/A if external DM needed)",
            "A6_Parsimony_keff": "k_eff=2 (EFT: mu, C) / 5-6 (UV: mu, g, h, N_chi, N_psi, [M])",
            "K_max_score": "3/6 to 4/6 (exact ODE; W36-A7 cited 5/6)",
        },
        {
            "Model": "Option 1 (C7 + Real Singlet S, lHS>=0.2613)",
            "A1_Perturbativity_Unitarity": "PASS (lHS=0.28, lS=0.10: no Landau poles to M_P)",
            "A2_Reheating_BBN": "PASS (warm exit preserved; S decoupled from inflaton)",
            "A3_PACTLB_1sig_Thermal": "FAIL (same C7 n_s blueshift vs P-ACT-LB 1-sigma; thermal backreaction avoided since S not in bath)",
            "A4_2loop_EW_Stability_MP": "PASS (min lH=+0.00206 at lHS=0.28, lS=0.10; zero Landau poles to M_P)",
            "A5_DM_LZ2024_Relic": "FAIL (at Omega h^2=0.120, M_S=987.9 GeV, sigma_SI=6.12e-46 vs LZ24 5.76e-47 = 10.6x over; only fine-tuned M_S=62.55 GeV funnel survives w/ subdominant DM)",
            "A6_Parsimony_keff": "FAIL (adds +3 params: lHS, lS, M_S => k_eff=5 EFT / 8-9 UV)",
            "K_max_score": "3/6 (strict) or 4/6 (fine-tuned funnel + ignoring A3)",
        },
        {
            "Model": "Option 2 (C7 + Bath Portal lHchi>=0.26, N_chi>=1)",
            "A1_Perturbativity_Unitarity": "FAIL at N_chi>=20 (lS Landau pole < M_P); PASS for N_chi<=12",
            "A2_Reheating_BBN": "PARTIAL (chi decays to light psi via h -> risk of Delta N_eff if psi relativistic)",
            "A3_PACTLB_1sig_Thermal": "FAIL (thermal mass Delta m_chi/T=0.208>0.10 at lHchi=0.26 [0.147 alt]; ALSO inherits C7 n_s blueshift)",
            "A4_2loop_EW_Stability_MP": "PASS for N_chi in [2,8] (lHchi_min=0.187 to 0.084, zero Landau); FAIL for N_chi=1 (at 0.2603) and N_chi>=20 (Landau pole)",
            "A5_DM_LZ2024_Relic": "FAIL/N/A (unstable chi decays to psi via h; if Z2-stabilized, excluded by LZ 2024 by >10x)",
            "A6_Parsimony_keff": "FAIL (adds +2 params: lHchi, lchi => k_eff=4 EFT / 7-8 UV)",
            "K_max_score": "2/6 to 3/6",
        },
    ]

    csv_path = "/working_dir/c_dde75676184fc538/w37_a2_axiom_matrix.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(matrix[0].keys()))
        writer.writeheader()
        writer.writerows(matrix)

    out = {
        "small_Q_scan_N60": small_q_rows,
        "option1_higgs_funnel_lhs0p28": funnel_rows,
        "axiom_matrix": matrix,
    }
    json_path = "/working_dir/c_dde75676184fc538/w37_a2_summary.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nSaved {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
