#!/usr/bin/env python3
"""
Sensitivity & theorem-verification checks for Wave 39 Track A7.
Outputs /working_dir/c_a6953142c5be2669/sensitivity_checks.json.
"""
import json
from pathlib import Path
import numpy as np

OUT_DIR = Path("/working_dir/c_a6953142c5be2669")

def alpha_from_r(r, N_star):
    return r * (N_star ** 2) / 12.0

def log_frac_above(a_min, a_max, a_lim):
    if a_lim <= a_min:
        return 1.0
    if a_lim >= a_max:
        return 0.0
    return float(np.log(a_max / a_lim) / np.log(a_max / a_min))

def main():
    sigmas_2035_2041_2050 = {"2035": 1.0e-3, "2041": 5.0e-4, "2050": 1.0e-4}
    priors = {
        "log_[1e-3, 10]": (1e-3, 10.0),
        "log_[1e-2, 10]": (1e-2, 10.0),
        "log_[1e-2, 1]": (1e-2, 1.0),
        "W38_[0.03, 0.10]": (0.03, 0.10),
    }

    nstar_table = {}
    for N_star in [50, 55, 60]:
        key = f"N*={N_star}"
        nstar_table[key] = {}
        for pname, (amin, amax) in priors.items():
            nstar_table[key][pname] = {}
            for yr, sig in sigmas_2035_2041_2050.items():
                r_2s = 2.0 * sig
                a_2s = alpha_from_r(r_2s, N_star)
                r_5s = 5.0 * sig
                a_5s = alpha_from_r(r_5s, N_star)
                nstar_table[key][pname][yr] = {
                    "a_2sigma": float(a_2s),
                    "fals_2sigma_pct": float(100.0 * log_frac_above(amin, amax, a_2s)),
                    "a_5sigma": float(a_5s),
                    "fals_5sigma_pct": float(100.0 * log_frac_above(amin, amax, a_5s)),
                }

    # Exact theorem check on W38-A10 stealth benchmark
    alpha_b = 0.05
    N_b = 60.0
    r_b = 12.0 * alpha_b / (N_b ** 2)
    ns_b = 1.0 - 2.0 / N_b
    xi_b = 10.0
    d_sigma_zh_b = (xi_b * 246.22 / 2.435e18) ** 2
    sigma_si_b = 8.65e-65
    # 10 keV sterile nu just below Athena 2050 line limit (1.0e-12) and near SF floor (1.05e-12)
    m_s_b = 10.0
    sin2_2t_b = 8.0e-13

    theorem_check = {
        "benchmark_point": {
            "alpha": alpha_b,
            "N_star": N_b,
            "r": r_b,
            "n_s": ns_b,
            "xi_H": xi_b,
            "delta_sigma_ZH": d_sigma_zh_b,
            "sigma_SI_cm2": sigma_si_b,
            "m_s_keV": m_s_b,
            "sin2_2theta_sterile": sin2_2t_b,
        },
        "evades_2035_2sigma": bool(r_b < 2e-3 and sigma_si_b < 2.2e-48 and d_sigma_zh_b < 0.05 and sin2_2t_b < 2e-11),
        "evades_2041_2sigma": bool(r_b < 1e-3 and sigma_si_b < 2.5e-49 and d_sigma_zh_b < 0.05 and sin2_2t_b < 2e-11),
        "evades_2050_2sigma": bool(r_b < 2e-4 and sigma_si_b < 5.0e-50 and d_sigma_zh_b < 0.004 and sin2_2t_b < 1.0e-12),
        "evades_2050_5sigma": bool(r_b < 5e-4 and sigma_si_b < 5.0e-50 and d_sigma_zh_b < 0.010 and sin2_2t_b < 1.0e-12),
    }

    out = {"nstar_prior_sensitivity": nstar_table, "w38_benchmark_theorem_check": theorem_check}
    out_path = OUT_DIR / "sensitivity_checks.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("SAVED:", out_path)
    print(f"Benchmark r={r_b:.3e} (< 2e-4 at 2sig 2050? {theorem_check['evades_2050_2sigma']})")
    print("W38 box [0.03, 0.10] falsified% at 2sig (2050):")
    for N_star in [50, 55, 60]:
        d = nstar_table[f"N*={N_star}"]["W38_[0.03, 0.10]"]["2050"]
        print(f"  N*={N_star}: a_2sig={d['a_2sigma']:.4f}, fals_2sig={d['fals_2sigma_pct']:.1f}%, a_5sig={d['a_5sigma']:.4f}, fals_5sig={d['fals_5sigma_pct']:.1f}%")
    print("log_[1e-2, 10] falsified% at 2sig (N*=60):")
    for yr in ["2035", "2041", "2050"]:
        d = nstar_table["N*=60"]["log_[1e-2, 10]"][yr]
        print(f"  {yr}: fals_2sig={d['fals_2sigma_pct']:.2f}%, fals_5sig={d['fals_5sigma_pct']:.2f}%")

if __name__ == "__main__":
    main()
