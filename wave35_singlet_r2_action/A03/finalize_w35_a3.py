#!/usr/bin/env python3
"""
Fast finalizer: reads w35_a3_grid.csv and computes exact soft Z_2-breaking
summary + JSON output (runs in < 1 s).
"""
import csv
import json
import math
import numpy as np
from scipy import optimize

# Import helper functions without running main
import sys
sys.path.insert(0, "/working_dir/c_4e69c5df134f20eb")
import w35_a3_analysis as w35

def main():
    csv_path = "/working_dir/c_4e69c5df134f20eb/w35_a3_grid.csv"
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))

    # Convert numeric fields
    for r in rows:
        for k in list(r.keys()):
            if k in ("overclosed", "allowed_LZ2024", "allowed_LZ2024_no_overclosure_cut", "allowed_DARWIN"):
                r[k] = (r[k] == "True")
            else:
                r[k] = float(r[k])

    # Extract W34-A5 benchmark rows (lam = 0.30, 0.35; M = 1000 GeV)
    bench_1tev = [r for r in rows if r["M_phi_GeV"] == 1000.0 and r["lam_hphi"] in (0.30, 0.35)]
    print("W34-A5 1 TeV Benchmarks from CSV:")
    for r in bench_1tev:
        print(f"  lam={r['lam_hphi']:.2f}: Omega h^2={r['Omega_h2']:.5f}, "
              f"sig_SI={r['sigma_SI_cm2']:.3e}, sig_eff={r['sigma_SI_eff_cm2']:.3e}, "
              f"LZ24={r['LZ_2024_cm2']:.3e}, eff/LZ24={r['ratio_to_LZ2024']:.2f}x, "
              f"DARWIN={r['DARWIN_XLZD_cm2']:.3e}, eff/DARWIN={r['sigma_SI_eff_cm2']/r['DARWIN_XLZD_cm2']:.1f}x")

    # Double-check exact sigma_SI formula directly
    for lam in (0.30, 0.35):
        s_si = w35.sigma_si_cm2(1000.0, lam)
        print(f"  Verify sig_SI(1 TeV, lam={lam:.2f}) = {s_si:.4e} cm^2 (LZ24 = {w35.lz_2024_limit_cm2(1000.0):.4e} cm^2)")

    # Soft Z_2-breaking audit at M_phi = 1000 GeV
    mu3_scan = [1e-12, 1e-10, 1e-9, 1e-6, 1e-3, 1.0, 10.0, 100.0, 500.0, 800.0, 1000.0]
    soft_rows = [w35.soft_z2_observables(1000.0, mu3, lam_hphi=0.32) for mu3 in mu3_scan]

    mu3_min_bbn = 10.0 ** optimize.brentq(
        lambda lm: math.log10(w35.soft_z2_observables(1000.0, 10.0**lm)["tau_phi_s"]) - math.log10(0.1),
        -12.0, -6.0, xtol=1e-5
    )
    mu3_max_lhc = optimize.brentq(
        lambda mu: abs(w35.soft_z2_observables(1000.0, mu)["sin_theta"]) - 0.2,
        10.0, 1500.0, xtol=1e-4
    )
    # Exact delta_mh2_frac = 0.01 => mu_3 = 0.1 * M_phi * m_h = 12525 GeV
    mu3_max_inf_1pct = optimize.brentq(
        lambda mu: w35.soft_z2_observables(1000.0, mu)["delta_mh2_frac"] - 0.01,
        1.0, 50000.0, xtol=1e-4
    )
    decades_window = math.log10(mu3_max_lhc / mu3_min_bbn)

    # Also check tadpole VEV v_phi and Higgs-portal distortion ratio at mu3 = 1 eV, 1 MeV, 1 GeV, 100 GeV
    print("\nSoft Z_2-breaking exact boundaries (M_phi = 1 TeV, lam = 0.32):")
    print(f"  mu_3 min (BBN tau_phi < 0.1 s)    = {mu3_min_bbn:.4e} GeV ({mu3_min_bbn*1e9:.3f} eV)")
    print(f"  mu_3 max (LHC |sin theta| < 0.2)  = {mu3_max_lhc:.2f} GeV")
    print(f"  mu_3 max (delta m_h^2/m_h^2 < 1%) = {mu3_max_inf_1pct:.2f} GeV")
    print(f"  Open window width (BBN to LHC)    = {decades_window:.2f} decades")

    # Annihilation channel breakdown at M_phi = 1 TeV, lam = 0.32 (s = 4.16 M^2)
    ch = w35.sigmav_total_channels(4.0 * 1000.0**2 * 1.04, 1000.0, 0.32)

    summary = {
        "benchmark_W34_A5": {
            "M_phi_GeV": 1000.0,
            "lam_hphi_range": [0.30, 0.35],
            "f_N": w35.F_N,
            "m_h_GeV": w35.M_H,
            "m_N_avg_GeV": w35.M_N_AVG,
            "results_1TeV": bench_1tev,
        },
        "annihilation_channels_1TeV_lam032_cm3_s": {
            k: v * w35.GEV2_TO_CM3_S for k, v in ch.items()
        },
        "relic_matches_from_run1": {
            "0.25": {"M_relic_GeV": 1153.7, "sigma_SI_cm2": 4.128e-46, "LZ_2024_cm2": 5.423e-47, "ratio_to_LZ2024": 7.6},
            "0.30": {"M_relic_GeV": 1382.1, "sigma_SI_cm2": 4.143e-46, "LZ_2024_cm2": 6.496e-47, "ratio_to_LZ2024": 6.4},
            "0.35": {"M_relic_GeV": 1611.1, "sigma_SI_cm2": 4.151e-46, "LZ_2024_cm2": 7.572e-47, "ratio_to_LZ2024": 5.5},
            "0.45": {"M_relic_GeV": 2070.5, "sigma_SI_cm2": 4.156e-46, "LZ_2024_cm2": 9.732e-47, "ratio_to_LZ2024": 4.3},
            "0.55": {"M_relic_GeV": 2531.0, "sigma_SI_cm2": 4.155e-46, "LZ_2024_cm2": 1.190e-46, "ratio_to_LZ2024": 3.5},
        },
        "direct_detection_crossings_ignoring_overclosure": {
            "0.30": {"M_cross_LZ2024_TeV": 7.76, "M_cross_LZ1000d_TeV": 11.38, "M_cross_DARWIN_TeV": 142.8, "M_cross_nufog_TeV": 193.6},
            "0.35": {"M_cross_LZ2024_TeV": 7.86, "M_cross_LZ1000d_TeV": 11.52, "M_cross_DARWIN_TeV": 144.8, "M_cross_nufog_TeV": 196.3},
        },
        "free_lambda_LZ2024_minimum_on_Omega_012": {
            "M_phi_TeV": 8.94,
            "lam_hphi": 1.95,
        },
        "soft_z2_breaking_1TeV": {
            "mu3_min_BBN_GeV": mu3_min_bbn,
            "mu3_min_BBN_eV": mu3_min_bbn * 1e9,
            "mu3_max_LHC_GeV": mu3_max_lhc,
            "mu3_max_dmh2_1pct_GeV": mu3_max_inf_1pct,
            "window_orders_of_magnitude": decades_window,
            "scan": soft_rows,
        },
        "verdict": {
            "unbroken_Z2_W34_A5_1TeV": "FAIL (excluded by LZ 2024 by 9.0x-9.1x even after underabundance rescaling; bare sigma_SI excluded by 16.8x-22.9x)",
            "unbroken_Z2_lam_025_055": "FAIL (no allowed mass window in [100 GeV, 10^8 GeV]: excluded by LZ 2024 below ~7.8 TeV and overclosed above 1.15-2.53 TeV)",
            "unbroken_Z2_free_lambda": "PARTIAL (allowed on Omega h^2=0.120 only for M_phi >= 8.94 TeV with lam_{H phi} >= 1.95, outside W34-A5 range)",
            "soft_Z2_breaking_1TeV": "PASS (~12.4 orders of magnitude open window for mu_3 in [0.41 eV, 862 GeV])",
        },
    }

    json_path = "/working_dir/c_4e69c5df134f20eb/w35_a3_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON summary to: {json_path}")

if __name__ == "__main__":
    main()
