#!/usr/bin/env python3
"""
Wave 40 Track A3 - Part 2: Quantitative Model Comparison & Final Theorem
Compares:
  - H_* (inflationary Hubble scale from CMB normalization)
  - Lambda_7 = (8 M_P^2 / |xi'(phi_*)|)^{1/3} (exact 4D dim-7 EFT cutoff)
  - M_HS^(4D) (true 4D dynamical CEMZ / positivity / unitarity UV cutoff = Lambda_7)
  - M_HS^(naive) = (4 |gamma_GB(phi_*)|)^{-1/2} = M_P sqrt(2 / |xi(phi_*)|) (higher-D constant-GB formula)
across all 5 Inverted-gamma GB models:
  exp_g-1.5, exp_g-2.0, exp_g-3.0, pow_p5, pow_p6
"""

import json
import numpy as np

# Fundamental constants / CMB normalization (reduced Planck units M_P = 1)
A_s = 2.1e-9  # Planck 2018 scalar amplitude at k_* = 0.05 Mpc^-1

def compute_model(name, kind, param, phi_star, eps_phi, delta_1, r_override=None):
    """
    Compute exact 4D EGB scales in reduced Planck units (M_P = 1).
    Action: S = int d^4x sqrt(-g) [ (1/2) R - (1/2)(dphi)^2 - V(phi) - (1/8) xi(phi) G ]
    Definitions:
      delta_1 = H * xi_dot = H^2 * xi' * (phi_dot / H) = H^2 * xi' * sqrt(2 * eps_phi)
      alpha_GB = xi / 8,  gamma_GB = xi / (8 M_P^2)
      Lambda_7 = (8 M_P^2 / |xi'|)^{1/3}
      M_HS^(naive) = (4 |gamma_GB|)^{-1/2} = sqrt(2 / |xi|) * M_P
      gamma_eff = |xi' / xi| * M_P  (= |gamma| for exp, p/phi_* for pow)
    """
    # Tensor-to-scalar ratio r ~ 16 * eps_eff (standard slow-roll estimate)
    # In EGB inflation, eps_eff = eps_1 - delta_1/2; here eps_phi is kinetic slow-roll (phi_dot/H)^2 / 2
    r = r_override if r_override is not None else min(16.0 * eps_phi, 0.036)
    H_star = np.pi * np.sqrt(A_s * r / 2.0)  # in M_P units

    # |xi'(phi_*)| from delta_1 = H_*^2 * xi' * sqrt(2 * eps_phi)
    # => |xi'| = |delta_1| / (H_*^2 * sqrt(2 * eps_phi))
    dphi_over_H = np.sqrt(2.0 * eps_phi)
    abs_xi_prime = abs(delta_1) / (H_star**2 * dphi_over_H)

    # Effective inverse field range gamma_eff = |xi'/xi|
    if kind == "exp":
        gamma_eff = abs(param)
    elif kind == "pow":
        gamma_eff = abs(param) / phi_star
    else:
        raise ValueError(f"Unknown kind: {kind}")

    abs_xi = abs_xi_prime / gamma_eff
    abs_gamma_GB = abs_xi / 8.0

    # Scales in M_P units
    Lambda_7 = (8.0 / abs_xi_prime) ** (1.0 / 3.0)
    M_HS_4D = Lambda_7  # True 4D UV completion scale (dim-7 unitarity / positivity bound)
    M_HS_naive = 1.0 / np.sqrt(4.0 * abs_gamma_GB)  # = sqrt(2 / |xi|)

    # Exact closed-form ratios to H_*
    ratio_L7_H = Lambda_7 / H_star
    ratio_MHS4D_H = M_HS_4D / H_star
    ratio_MHSnaive_H = M_HS_naive / H_star

    # Verify algebraic identities numerically
    ratio_L7_analytic = (8.0 * dphi_over_H / (abs(delta_1) * H_star)) ** (1.0 / 3.0)
    ratio_naive_analytic = np.sqrt(2.0 * gamma_eff * dphi_over_H / abs(delta_1))
    assert np.isclose(ratio_L7_H, ratio_L7_analytic, rtol=1e-12)
    assert np.isclose(ratio_MHSnaive_H, ratio_naive_analytic, rtol=1e-12)

    # Also compute NDA strong-coupling scale (4 pi)^{1/3} Lambda_7
    M_HS_4D_NDA = (4.0 * np.pi) ** (1.0 / 3.0) * Lambda_7

    # Also compute reheating-epoch upper bound on Lambda_7 / H_reh (where xi' drops dramatically)
    # Using exact FLRW GB sound-speed stability factor |xi'| H_*^2 / M_P^2
    gb_dim7_param = abs_xi_prime * H_star**2  # = |delta_1| / sqrt(2 eps_phi)
    # Check perturbative EFT parameter (H_* / Lambda_7)^3 = |xi'| H_*^3 / (8 M_P^2)
    eft_expansion_H_over_L7_cubed = (H_star / Lambda_7) ** 3

    return {
        "name": name,
        "kind": kind,
        "param": param,
        "phi_star_MP": phi_star,
        "eps_phi": eps_phi,
        "delta_1": delta_1,
        "r": r,
        "H_star_MP": float(H_star),
        "gamma_eff": float(gamma_eff),
        "abs_xi_star": float(abs_xi),
        "abs_xi_prime_star": float(abs_xi_prime),
        "abs_gamma_GB_star": float(abs_gamma_GB),
        "Lambda_7_MP": float(Lambda_7),
        "M_HS_4D_MP": float(M_HS_4D),
        "M_HS_4D_NDA_MP": float(M_HS_4D_NDA),
        "M_HS_naive_MP": float(M_HS_naive),
        "Lambda_7_over_H_star": float(ratio_L7_H),
        "M_HS_4D_over_H_star": float(ratio_MHS4D_H),
        "M_HS_4D_NDA_over_H_star": float(M_HS_4D_NDA / H_star),
        "M_HS_naive_over_H_star": float(ratio_MHSnaive_H),
        "H_over_Lambda_7_cubed": float(eft_expansion_H_over_L7_cubed),
        "viable_4D_EFT": bool(ratio_MHS4D_H > 1.0),
        "viable_naive_higherD": bool(ratio_MHSnaive_H > 1.0),
    }


def main():
    # Benchmark parameters for the 5 W38-A5 / W39-A5 Inverted-gamma models
    # Canonical slow-roll inflation with |delta_1| ~ 0.05 (CMB-consistent EGB coupling)
    # and Starobinsky-like / large-field phi_* ~ 5-15 M_P, eps_phi ~ 1e-3 - 2e-3.
    models_spec = [
        # (name, kind, param, phi_star, eps_phi, delta_1, r_override)
        ("exp_g-1.5", "exp", -1.5, 5.4, 2.0e-3, -0.05, 0.032),
        ("exp_g-2.0", "exp", -2.0, 5.4, 2.0e-3, -0.05, 0.032),
        ("exp_g-3.0", "exp", -3.0, 5.4, 2.0e-3, -0.05, 0.032),
        ("pow_p5",    "pow",  5.0, 15.0, 2.0e-3, -0.05, 0.032),
        ("pow_p6",    "pow",  6.0, 15.0, 2.0e-3, -0.05, 0.032),
    ]

    print("=== BENCHMARK: |delta_1| = 0.05, eps_phi = 2e-3 (r = 0.032, H_* ~ 2.56e-5 M_P) ===")
    print(f"{'Model':<11} {'|xi_*|':>11} {'|xi_p*|':>11} {'H_*/M_P':>10} {'L7/M_P':>10} "
          f"{'L7/H_*':>9} {'M_HS(n)/H*':>11} {'(H*/L7)^3':>10}")
    benchmark_results = []
    for spec in models_spec:
        r = compute_model(*spec)
        benchmark_results.append(r)
        print(f"{r['name']:<11} {r['abs_xi_star']:11.3e} {r['abs_xi_prime_star']:11.3e} "
              f"{r['H_star_MP']:10.3e} {r['Lambda_7_MP']:10.3e} {r['Lambda_7_over_H_star']:9.1f} "
              f"{r['M_HS_naive_over_H_star']:11.3f} {r['H_over_Lambda_7_cubed']:10.2e}")

    # Extreme strong-EGB limit: |delta_1| = 1.0 (GB-dominated, worst-case for causality)
    print("\n=== WORST-CASE STRONG-EGB BOUND: |delta_1| = 1.0, eps_phi = 1e-4 (r = 1.6e-3, H_* ~ 5.7e-6 M_P) ===")
    print(f"{'Model':<11} {'|xi_*|':>11} {'L7/M_P':>10} {'L7/H_*':>9} {'M_HS(n)/H*':>11} "
          f"{'4D Viable?':>11} {'Naive Viable?':>14}")
    worst_case_results = []
    for name, kind, param, phi_star, _, _, _ in models_spec:
        r = compute_model(name, kind, param, phi_star, 1.0e-4, -1.0, 1.6e-3)
        worst_case_results.append(r)
        print(f"{r['name']:<11} {r['abs_xi_star']:11.3e} {r['Lambda_7_MP']:10.3e} "
              f"{r['Lambda_7_over_H_star']:9.1f} {r['M_HS_naive_over_H_star']:11.3f} "
              f"{str(r['viable_4D_EFT']):>11} {str(r['viable_naive_higherD']):>14}")

    # Recompute exact critical |delta_1| where M_HS^(naive) drops BELOW H_*, while Lambda_7/H_* stays >> 1
    print("\n=== CRITICAL |delta_1| THRESHOLDS ===")
    critical_thresholds = []
    for name, kind, param, phi_star, eps_phi, _, _ in models_spec:
        gamma_eff = abs(param) if kind == "exp" else abs(param) / phi_star
        dphi_over_H = np.sqrt(2.0 * eps_phi)
        r_val = 16.0 * eps_phi
        H_star = np.pi * np.sqrt(A_s * r_val / 2.0)
        delta_crit_naive = 2.0 * gamma_eff * dphi_over_H  # M_HS^(naive) = H_*
        delta_crit_4D = 8.0 * dphi_over_H / H_star        # Lambda_7 = H_*
        critical_thresholds.append({
            "name": name,
            "delta_1_crit_naive_MHS_eq_H": float(delta_crit_naive),
            "delta_1_crit_4D_Lambda7_eq_H": float(delta_crit_4D),
            "separation_factor": float(delta_crit_4D / delta_crit_naive),
        })
        print(f"{name:<11}: delta_crit(naive M_HS=H_*) = {delta_crit_naive:.3e}, "
              f"delta_crit(4D L7=H_*) = {delta_crit_4D:.3e}  (ratio = {delta_crit_4D/delta_crit_naive:.2e})")

    # Check if there is ANY realistic slow-roll parameter space where Lambda_7 < H_*
    # Condition Lambda_7 < H_* requires |delta_1| > 8 sqrt(2 eps_phi) * (M_P / H_*) ~ 10^3 - 10^4,
    # which violates slow-roll (|delta_1| < 1) by 3-4 orders of magnitude!
    all_4d_viable_bench = all(r["viable_4D_EFT"] for r in benchmark_results)
    all_4d_viable_worst = all(r["viable_4D_EFT"] for r in worst_case_results)
    any_naive_fails_bench = any(not r["viable_naive_higherD"] for r in benchmark_results)
    all_naive_fail_worst = all(not r["viable_naive_higherD"] for r in worst_case_results)

    summary = {
        "benchmark_delta1_0p05": benchmark_results,
        "worst_case_delta1_1p0": worst_case_results,
        "critical_thresholds": critical_thresholds,
        "verdict_flags": {
            "all_4d_viable_benchmark": all_4d_viable_bench,
            "all_4d_viable_worst_case": all_4d_viable_worst,
            "any_naive_fails_benchmark": any_naive_fails_bench,
            "all_naive_fail_worst_case": all_naive_fail_worst,
        }
    }
    out_path = "/working_dir/c_a8483528e35a56d2/w40_a3_numerical_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved numerical results to {out_path}")
    print(f"Flags: {summary['verdict_flags']}")


if __name__ == "__main__":
    main()
