"""
Wave 19 Agent 8 — Exact Quantitative Analysis & Stability Boundary Mapper.
Reads w19_a8_chi2.json and w19_a8_chi4.json and prints exact tables for:
  - Page time shift Delta t_Page(tau_cav, p_deph)
  - Bekenstein bound compliance S(R_hor) <= S_BH
  - Petz interior recovery F_Petz(R U R_hor) and F_Petz(R U R_hor U C_cav)
  - Data processing inequality check F_RC >= F_R
  - Multipartite super-additivity I(Q:B_all)/sum I(Q:B_i)
  - Mapped Planck-scale Petz critical radius r_c vs MM remnant interval [1.24, 1.31] l_P
"""
import json
import numpy as np

R_C_NAIVE_015 = 1.186
R_C_0 = R_C_NAIVE_015 / np.sqrt(1.0 - 0.15)  # 1.286387 l_P
MM_LO, MM_HI = 1.24, 1.31


def analyze_dataset(filename, label):
    data = json.load(open(filename))
    base = next(r for r in data if r["eta_back"] == 0.0)
    F0 = base["petz_r_mid"]
    t0 = base["t_page"]

    # Determine worst-case incoherent F_Petz at eta=0.15 for normalized loss calibration
    incoh_015 = [r["petz_r_mid"] for r in data if abs(r["eta_back"] - 0.15) < 1e-6 and r["p_deph"] == 1.0]
    F_min_015 = min(incoh_015) if incoh_015 else F0

    total_viols = sum(r["bek_viols"] for r in data)
    total_checks = sum(r["bek_checks"] for r in data)
    dpi_viols = sum(1 for r in data if r["petz_rc_mid"] + 1e-9 < r["petz_r_mid"])

    print(f"\n==================== {label} ({len(data)} configs) ====================")
    print(f"Anchor: r_c(0) = {R_C_0:.4f} l_P (from naive bound r_c_naive(0.15) = {R_C_NAIVE_015:.3f} l_P)")
    print(f"Baseline (eta=0, tau=0, p=0): t_Page = {t0:.3f}, peak S = {base['page_S_peak']:.3f} nats, "
          f"F_Petz(R U R_hor)@t={base['t_eval_step']} = {F0:.4f}")
    print(f"Total Bekenstein violations: {total_viols}/{total_checks} | DPI violations (F_RC < F_R): {dpi_viols}/{len(data)}")
    print()
    header = (f"{'eta':>4} {'tau':>3} {'p_d':>3} {'nSxK':>6} {'dt_Page':>8} "
              f"{'F_R':>7} {'F_RC':>7} {'SA_post':>7} {'bek':>7} "
              f"{'d_loss':>6} {'r_c^norm':>9} {'r_c^dir':>8} {'MM[1.24,1.31]':>14}")
    print(header)
    print("-" * len(header))

    pass_norm = []
    fail_norm = []
    for r in data:
        eta = r["eta_back"]
        tau = r["tau_cav"]
        p_d = r["p_deph"]
        dtp = r["t_page"] - t0
        FR = r["petz_r_mid"]
        FRC = r["petz_rc_mid"]
        SA = r["super_add_post"]
        bek_str = f"{r['bek_viols']}/{r['bek_checks']}"
        n_str = f"{r['n_seeds']}x{r['n_branches']}"

        # Normalized cavity decoherence loss factor relative to (F0 - F_min_015)
        if eta == 0.0:
            d_loss = 0.0
            rc_norm = R_C_0
        else:
            denom = max(F0 - F_min_015, 1e-6)
            d_loss = float(np.clip((F0 - FR) / denom, 0.0, 1.0))
            rc_norm = R_C_0 * np.sqrt(1.0 - eta * d_loss)

        rc_dir = R_C_0 * np.sqrt(max(FR / F0, 0.0))
        in_mm = (MM_LO <= rc_norm <= MM_HI)
        flag = "IN (PASS)" if in_mm else "OUT (FAIL)"

        if abs(eta - 0.15) < 1e-6:
            if in_mm:
                pass_norm.append((tau, p_d, rc_norm, rc_dir))
            else:
                fail_norm.append((tau, p_d, rc_norm, rc_dir))

        print(f"{eta:4.2f} {tau:3d} {p_d:3.1f} {n_str:>6} {dtp:+8.3f} "
              f"{FR:7.4f} {FRC:7.4f} {SA:7.1f} {bek_str:>7} "
              f"{d_loss:6.3f} {rc_norm:9.4f} {rc_dir:8.4f} {flag:>14}")

    print(f"\nStability boundary at eta_back = 0.15 (normalized r_c in [1.24, 1.31] l_P):")
    print(f"  PASS pairs (tau, p_deph): {[(t, p) for t, p, _, _ in pass_norm]}")
    print(f"  FAIL pairs (tau, p_deph): {[(t, p) for t, p, _, _ in fail_norm]}")


def main():
    analyze_dataset("w19_a8_chi2.json", "chi=2, N=12 (dim=4,096)")
    analyze_dataset("w19_a8_chi4.json", "chi=4, N=8  (dim=65,536)")


if __name__ == "__main__":
    main()
