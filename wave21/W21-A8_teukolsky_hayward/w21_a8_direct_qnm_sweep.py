"""Wave 21 Agent 8: Direct non-WKB s=-2 QNM sweep for rotating NJ Hayward (F5^PF)
regular black holes across a in {0.70, 0.90, 0.99} and ell/ell_max in {0.0, 0.50, 0.90, 0.98}
for modes (2,2,0), (2,2,1), and (3,3,0).

Uses homotopy continuation from exact Leaver-verified Kerr (ell=0) to ell/ell_max=0.98,
with resolution convergence checks (N vs N_hi) at every reported target point,
and compares directly against the Wave 20 Agent 2 WKB/eikonal surrogate.

Units: G = c = M = 1.
"""
import json
import math
import numpy as np

from qnm_solver import (
    HyperboloidalTeukolskyOperator,
    find_ell_max,
    solve_qnm_secant,
)

SPINS = [0.70, 0.90, 0.99]
TARGET_FRACS = [0.0, 0.50, 0.90, 0.98]
MODES = [(2, 2, 0), (2, 2, 1), (3, 3, 0)]

# Fine continuation grid so we never jump branches even near extremality (lam_r <= 0.36)
CONT_GRID = [
    0.0, 0.15, 0.30, 0.40, 0.50,
    0.60, 0.70, 0.78, 0.84, 0.88, 0.90,
    0.92, 0.94, 0.955, 0.968, 0.975, 0.98,
]


def main():
    with open("/working_dir/c_4e4b4f5b950e42a0/kerr_qnm_exact.json") as f:
        kerr = json.load(f)
    with open("/working_dir/c_4e4b4f5b950e42a0/f5pf_multimode_qnm.json") as f:
        w20_f5 = json.load(f)

    # Index Wave 20 WKB/eikonal reference
    w20_map = {}
    for c in w20_f5["cases"]:
        if c["ell_over_ell_max"] in (0.50, 0.90, 0.98) and c["a"] in SPINS:
            w20_map[(c["a"], c["ell_over_ell_max"])] = c

    results = {
        "family": "hayward_nj_f5pf",
        "method": "direct_hyperboloidal_chebyshev_gauss_s=-2_teukolsky_resolvent_secant",
        "kerr_verification": [],
        "direct_qnm": [],
    }

    print("=== Wave 21 Agent 8: Direct Non-WKB s=-2 QNMs vs Wave 20 WKB/Eikonal Surrogate ===")
    print()

    for a in SPINS:
        emax = find_ell_max(a)
        print(f"--- Spin a = {a:.2f} (ell_max/M = {emax:.6f}) ---")
        print(
            f"{'Mode':>5} {'frac':>5} {'N':>4} {'wR_dir':>11} {'wI_dir':>11} {'Q_dir':>8} "
            f"{'Om_r_dir':>9} {'Om_r_w20':>9} {'dR%':>7} "
            f"{'lam_r_dir':>9} {'lam_r_w20':>9} {'dI%':>7} {'conv_err':>9}"
        )
        print("-" * 124)

        for (l, m, n) in MODES:
            key = f"{l}{m}{n}"
            ref = kerr[key][f"{a}"]
            w_kerr = ref["omega_R"] - 1j * ref["omega_I"]
            w_curr = w_kerr
            w_prev = None
            frac_prev = None

            # Increase spectral resolution for high spin / near-extremal regime
            N_base = 64 if a == 0.70 else (80 if a == 0.90 else 104)

            for frac in CONT_GRID:
                ell = frac * emax
                if frac >= 0.94:
                    N_use = N_base + 32
                elif frac >= 0.85:
                    N_use = N_base + 16
                else:
                    N_use = N_base

                # Linear extrapolation from previous continuation step
                if w_prev is not None and frac_prev is not None:
                    slope = (w_curr - w_prev) / (frac - frac_prev)
                    w_guess = w_curr + slope * (frac - frac_prev) * 0.5
                else:
                    w_guess = w_curr

                # Slightly relax max_step near extremality so it follows rapid damping drop
                op = HyperboloidalTeukolskyOperator(a, ell, l, m, N=N_use, s=-2)
                w_sol, Alm, sv_r, nit = solve_qnm_secant(
                    op, w_guess, delta=1e-5, tol=1e-10, max_iter=25, max_step_frac=0.04
                )

                # If we accidentally drifted into negative wI (positive imag) or jumped, fall back to w_curr
                if w_sol.imag >= 0 or abs(w_sol - w_curr) / abs(w_curr) > 0.25:
                    w_sol, Alm, sv_r, nit = solve_qnm_secant(
                        op, w_curr, delta=1e-5, tol=1e-10, max_iter=30, max_step_frac=0.02
                    )

                if frac in TARGET_FRACS:
                    # Independent convergence check at N_hi = N_use + 24
                    N_hi = N_use + 24
                    op_hi = HyperboloidalTeukolskyOperator(a, ell, l, m, N=N_hi, s=-2)
                    w_hi, _, sv_hi, _ = solve_qnm_secant(
                        op_hi, w_sol, delta=1e-6, tol=1e-11, max_iter=20, max_step_frac=0.02
                    )
                    conv_err = abs(w_hi - w_sol) / abs(w_sol)
                    w_use = w_hi if sv_hi <= sv_r else w_sol

                    wR_d = w_use.real
                    wI_d = -w_use.imag
                    Q_d = wR_d / (2.0 * wI_d)
                    om_r_d = wR_d / ref["omega_R"]
                    lam_r_d = wI_d / ref["omega_I"]

                    if frac == 0.0:
                        om_r_w20 = 1.0
                        lam_r_w20 = 1.0
                        eR = abs(wR_d - ref["omega_R"]) / ref["omega_R"] * 100.0
                        eI = abs(wI_d - ref["omega_I"]) / ref["omega_I"] * 100.0
                        results["kerr_verification"].append({
                            "mode": key, "a": a, "N": N_hi,
                            "wR_leaver": ref["omega_R"], "wR_direct": wR_d, "rel_err_wR_pct": eR,
                            "wI_leaver": ref["omega_I"], "wI_direct": wI_d, "rel_err_wI_pct": eI,
                            "sv_ratio": sv_hi,
                        })
                        dR_pct = (om_r_d - 1.0) * 100.0
                        dI_pct = (lam_r_d - 1.0) * 100.0
                    else:
                        w20_c = w20_map[(a, frac)]
                        om_r_w20 = w20_c["Omega_ratio_pro"]
                        lam_r_w20 = w20_c["lambda_ratio_pro"]
                        dR_pct = (om_r_d - om_r_w20) / om_r_w20 * 100.0
                        dI_pct = (lam_r_d - lam_r_w20) / lam_r_w20 * 100.0

                    print(
                        f"{key:>5} {frac:5.2f} {N_hi:4d} {wR_d:11.6f} {wI_d:11.6f} {Q_d:8.3f} "
                        f"{om_r_d:9.5f} {om_r_w20:9.5f} {dR_pct:+6.2f}% "
                        f"{lam_r_d:9.5f} {lam_r_w20:9.5f} {dI_pct:+6.2f}% {conv_err:9.2e}"
                    )

                    results["direct_qnm"].append({
                        "mode": key, "l": l, "m": m, "n": n,
                        "a": a, "ell_over_ell_max": frac, "ell_over_M": ell,
                        "N_base": N_use, "N_hi": N_hi, "conv_rel_err": conv_err,
                        "sv_ratio": min(sv_r, sv_hi),
                        "omega_R_direct": wR_d, "omega_I_direct": wI_d, "Q_direct": Q_d,
                        "omega_R_kerr": ref["omega_R"], "omega_I_kerr": ref["omega_I"],
                        "Q_kerr": ref["Q"],
                        "Omega_ratio_direct": om_r_d, "lambda_ratio_direct": lam_r_d,
                        "Omega_ratio_w20_wkb": om_r_w20, "lambda_ratio_w20_wkb": lam_r_w20,
                        "rel_diff_wR_vs_w20_pct": dR_pct,
                        "rel_diff_wI_vs_w20_pct": dI_pct,
                        "A_lm_real": Alm.real, "A_lm_imag": Alm.imag,
                    })

                w_prev = w_curr
                frac_prev = frac
                w_curr = w_sol
        print()

    with open("w21_a8_direct_qnm_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved w21_a8_direct_qnm_results.json")


if __name__ == "__main__":
    main()
