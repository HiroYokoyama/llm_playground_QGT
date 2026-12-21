#!/usr/bin/env python3
"""
Wave 20 Agent 9: Monte Carlo Interval Propagation for Bridges 1, 3, and 5.
Pure local numpy only. Fixed seed for reproducibility.
"""

import json
import numpy as np


def summarize(arr: np.ndarray) -> dict:
    p2_5, p50, p97_5 = np.percentile(arr, [2.5, 50.0, 97.5])
    return {
        "mean": round(float(np.mean(arr)), 5),
        "std": round(float(np.std(arr)), 5),
        "median": round(float(p50), 5),
        "q025": round(float(p2_5), 5),
        "q975": round(float(p97_5), 5),
    }


def main() -> None:
    rng = np.random.default_rng(20261221)
    N = 100_000

    # Bridge 1: Uniform over reported intervals
    m2 = rng.uniform(8.02, 8.15, N)
    g_W = rng.uniform(8.35, 8.58, N)
    S_2loop = rng.uniform(19.0, 30.0, N)
    lam_C = 2.0 * np.pi / m2
    l_bar = 1.0 / m2
    alpha_W = (g_W**2) / (16.0 * np.pi**2)

    # Bridge 3: r_c (W18-A8) vs r_min (W16 band & W18-A6 exact point)
    r_c_w18 = rng.uniform(1.2815, 1.2837, N)
    r_min_w16 = rng.uniform(1.217, 1.31, N)
    r_min_w18 = 1.21723

    ratio_w16 = r_c_w18 / r_min_w16
    ratio_w18 = r_c_w18 / r_min_w18
    p_within_5pct_w16 = float(np.mean(np.abs(ratio_w16 - 1.0) <= 0.05))
    p_rc_gt_rmin_w16 = float(np.mean(r_c_w18 > r_min_w16))

    # Bridge 5: kappa_rad^opt and sigma_phi
    kappa = rng.uniform(0.0317, 0.1622, N)
    sphi = rng.uniform(0.052, 0.114, N)
    R_eff_lin = 1.0 - kappa
    R_eff_exp = np.exp(-kappa)
    C1 = np.exp(-0.5 * sphi**2)
    C10_inc = np.exp(-5.0 * sphi**2)
    p_ergo_stable = float(np.mean(R_eff_lin < 1.0))

    mc_results = {
        "N_samples": N,
        "bridge_1": {
            "lambda_C_lP": summarize(lam_C),
            "l_bar_lP": summarize(l_bar),
            "alpha_W": summarize(alpha_W),
            "sqrt_S_2loop": summarize(np.sqrt(S_2loop)),
        },
        "bridge_3": {
            "r_c_over_r_min_w16_band": summarize(ratio_w16),
            "r_c_over_r_min_w18_point": summarize(ratio_w18),
            "P_within_5pct_w16_band": round(p_within_5pct_w16, 4),
            "P_rc_gt_rmin_w16_band": round(p_rc_gt_rmin_w16, 4),
        },
        "bridge_5": {
            "R_eff_1_minus_kappa": summarize(R_eff_lin),
            "R_eff_exp_minus_kappa": summarize(R_eff_exp),
            "C1_single_bounce": summarize(C1),
            "C10_incoherent": summarize(C10_inc),
            "P_ergoregion_stable_R_lt_1": round(p_ergo_stable, 4),
        },
    }

    out_path = "/working_dir/c_2c12b4cea1fec541/wave20_a9_mc_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mc_results, f, indent=2)

    print(json.dumps(mc_results, indent=2))
    print(f"Saved MC JSON: {out_path}")


if __name__ == "__main__":
    main()
