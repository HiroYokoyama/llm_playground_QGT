#!/usr/bin/env python3
"""
Wave 31 Track A5 — Part 2: Exact UV-complete Delta N_eff boundaries,
physical diagnostic of S(k) vs H(k) tilt, and Planck+BBN-allowed detector SNRs.
"""

import json
import math
import numpy as np
from scipy.optimize import brentq
from sgwb_fqg_kination import (
    compute_fqg_observables,
    match_alpha_twin,
    N_star_from_reheating,
    compute_sgwb_spectrum,
    compute_delta_neff,
    compute_snr,
    compute_twin_separation_sigma,
    f_reh_from_T,
    DETECTORS,
)


def evaluate_model(xi_F, w_reh, T_reh_gev, f_grid):
    N_curr = 62.0
    for _ in range(6):
        fqg = compute_fqg_observables(N_curr, xi_F)
        N_curr = N_star_from_reheating(fqg, w_reh, T_reh_gev)
    fqg = compute_fqg_observables(N_curr, xi_F)
    twin = match_alpha_twin(fqg)

    om_fqg, f_reh, f_end = compute_sgwb_spectrum(f_grid, fqg, w_reh, T_reh_gev, is_fqg=True)
    om_twin, _, _ = compute_sgwb_spectrum(f_grid, twin, w_reh, T_reh_gev, is_fqg=False)

    dneff_fqg, omtot_fqg = compute_delta_neff(f_grid, om_fqg, f_bbn=1e-10)
    dneff_twin, omtot_twin = compute_delta_neff(f_grid, om_twin, f_bbn=1e-10)

    # Also compute exact analytic-consistent cutoff integration up to f_end
    dneff_full_10 = dneff_fqg  # f_grid goes up to 1e15 Hz now

    # Ratio at specific frequencies
    def ratio_at(freq):
        i = np.argmin(np.abs(f_grid - freq))
        if om_twin[i] <= 0 or om_fqg[i] <= 0:
            return None
        return float(om_fqg[i] / om_twin[i])

    snrs = {dn: compute_snr(om_fqg, dn, f_grid) for dn in DETECTORS}
    seps = {dn: compute_twin_separation_sigma(om_fqg, om_twin, dn, f_grid) for dn in DETECTORS}

    return {
        "xi_F": xi_F,
        "w_reh": w_reh,
        "T_reh_gev": T_reh_gev,
        "N_star": N_curr,
        "n_s": fqg["n_s"],
        "r_fqg": fqg["r_fqg"],
        "S_star": fqg["S_star"],
        "S_end": float(fqg["S_grid"][-1]),
        "H_end_over_Hstar": float(fqg["H_norm"][-1]),
        "H_end_over_Hstar_twin": float(twin["H_norm"][-1]),
        "alpha_twin": twin["alpha"],
        "N_twin": twin["N_star"],
        "f_reh_hz": f_reh,
        "f_end_hz": f_end,
        "peak_omega_fqg_h2": float(np.max(om_fqg)),
        "peak_omega_twin_h2": float(np.max(om_twin)),
        "delta_neff_fqg": dneff_fqg,
        "delta_neff_twin": dneff_twin,
        "ratio_1e-3Hz": ratio_at(1e-3),
        "ratio_1e2Hz": ratio_at(1e2),
        "ratio_1e6Hz": ratio_at(1e6),
        "ratio_fend_0p5": ratio_at(0.5 * f_end),
        "snrs": snrs,
        "seps": seps,
    }


def find_T_reh_for_delta_neff(xi_F, w_reh, target_dneff, f_grid):
    """Find minimum allowed T_reh such that Delta N_eff(T_reh) = target_dneff."""
    def obj(log10_T):
        res = evaluate_model(xi_F, w_reh, 10.0 ** log10_T, f_grid)
        return math.log10(max(res["delta_neff_fqg"], 1e-30)) - math.log10(target_dneff)

    lo, hi = 2.0, 12.0
    if obj(lo) < 0:
        return 10.0 ** lo
    if obj(hi) > 0:
        return 10.0 ** hi
    return 10.0 ** brentq(obj, lo, hi, xtol=1e-4)


def main():
    # UV-complete grid up to 1e15 Hz (covers f_end even for T_reh = 1e-2 GeV)
    f_grid = np.geomspace(1e-18, 1e15, 6000)

    print("=== 1. EXACT DELTA N_EFF BOUNDARIES (UV-complete to 1e15 Hz) ===")
    bounds = []
    for w_reh in [0.5, 0.75, 1.0]:
        for xi_F in [0.71, 0.85, 1.0, 2.0]:
            for label, target in [("Planck+BBN_95CL(0.28)", 0.28), ("CMB-S4_2sig(0.06)", 0.06)]:
                T_min = find_T_reh_for_delta_neff(xi_F, w_reh, target, f_grid)
                res = evaluate_model(xi_F, w_reh, T_min, f_grid)
                bounds.append({
                    "bound": label,
                    "target_dneff": target,
                    "w_reh": w_reh,
                    "xi_F": xi_F,
                    "T_reh_min_gev": T_min,
                    "N_star_max": res["N_star"],
                    "n_s_max": res["n_s"],
                    "r_fqg": res["r_fqg"],
                    "f_reh_hz": res["f_reh_hz"],
                    "f_end_hz": res["f_end_hz"],
                    "peak_omega_fqg_h2": res["peak_omega_fqg_h2"],
                    "delta_neff_fqg": res["delta_neff_fqg"],
                    "delta_neff_twin": res["delta_neff_twin"],
                    "S_star": res["S_star"],
                    "S_end": res["S_end"],
                    "H_end_over_Hstar": res["H_end_over_Hstar"],
                    "H_end_over_Hstar_twin": res["H_end_over_Hstar_twin"],
                    "ratio_fend_0p5": res["ratio_fend_0p5"],
                    "snrs": res["snrs"],
                    "seps": res["seps"],
                })
                if label.startswith("Planck"):
                    print(
                        f"  Planck+BBN | w={w_reh:.2f} | xi_F={xi_F:.2f} | "
                        f"T_min={T_min:.3e} GeV | N_max={res['N_star']:.3f} | "
                        f"n_s_max={res['n_s']:.5f} | r={res['r_fqg']:.5f} | "
                        f"f_end={res['f_end_hz']:.2e} Hz | pk_Om={res['peak_omega_fqg_h2']:.2e} | "
                        f"BBO_SNR={res['snrs']['BBO']:.2f} | BBO_sep={res['seps']['BBO']:.4e}"
                    )
                else:
                    print(
                        f"  CMB-S4 2s  | w={w_reh:.2f} | xi_F={xi_F:.2f} | "
                        f"T_min={T_min:.3e} GeV | N_max={res['N_star']:.3f} | "
                        f"n_s_max={res['n_s']:.5f}"
                    )

    print("\n=== 2. EXACT DEGENERACY BREAKING AT N_* = 62.93 (n_s = 0.96929) & w=1.0 ===")
    for xi_F in [0.71, 0.85, 1.0, 2.0]:
        # Solve T_reh for N_* = 62.93
        def obj_n(log10_T):
            s = compute_fqg_observables(62.93, xi_F)
            return N_star_from_reheating(s, 1.0, 10.0 ** log10_T) - 62.93
        T_r = 10.0 ** brentq(obj_n, 2.0, 9.0, xtol=1e-6)
        res = evaluate_model(xi_F, 1.0, T_r, f_grid)
        print(
            f"  xi_F={xi_F:.2f} | T_reh={T_r:.3e} GeV | N_*={res['N_star']:.3f} | "
            f"n_s={res['n_s']:.5f} | r={res['r_fqg']:.5f} | dNeff={res['delta_neff_fqg']:.4f} | "
            f"S_*={res['S_star']:.4f} -> S_end={res['S_end']:.4f} | "
            f"H_end/H_*={res['H_end_over_Hstar']:.4f} (twin={res['H_end_over_Hstar_twin']:.4f}) | "
            f"f_reh={res['f_reh_hz']:.2e} | f_end={res['f_end_hz']:.2e}"
        )
        print(
            f"    Ratio FQG/twin: 1e-3Hz={res['ratio_1e-3Hz']:.4f}, 1e2Hz={res['ratio_1e2Hz']:.4f}, "
            f"1e6Hz={res['ratio_1e6Hz']:.4f}, 0.5*f_end={res['ratio_fend_0p5']:.4f}"
        )
        print(
            f"    SNRs: LISA={res['snrs']['LISA']:.2e}, ET={res['snrs']['ET']:.2e}, "
            f"CE={res['snrs']['CE']:.2e}, DECIGO={res['snrs']['DECIGO']:.2e}, BBO={res['snrs']['BBO']:.2e}"
        )
        print(
            f"    Twin Sep (sigma): LISA={res['seps']['LISA']:.2e}, ET={res['seps']['ET']:.2e}, "
            f"CE={res['seps']['CE']:.2e}, DECIGO={res['seps']['DECIGO']:.2e}, BBO={res['seps']['BBO']:.2e}"
        )

    out_path = "/working_dir/c_4a85dbb74d88056e/exact_bounds_and_p_act_lb.json"
    with open(out_path, "w") as f:
        json.dump(bounds, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
