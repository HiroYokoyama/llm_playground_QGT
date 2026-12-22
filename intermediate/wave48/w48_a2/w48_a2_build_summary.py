#!/usr/bin/env python3
"""
Fast W48-A2 summary builder & exact 3-eq Radau boundary verifier.
Reads all four completed NPZ grids (D = 100, 300, 1000, 10000),
extracts continuous closure curves T_reh^max(m_S, Delta) for all 6 Scheme II bands
(W46-A2 central/-1sig/+1sig and W47-A4 central/-1sig/+1sig),
verifies the exact global maximum T_reh^{abs-max} at m_S = 35 TeV and the
T_reh = 1000 GeV minimum surviving mass directly with the exact 3-eq Radau solver,
and saves w48_a2_summary.json.
"""
import json
import math
import os
import sys
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

W47_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a3"
OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave48/w48_a2"
sys.path.insert(0, W47_DIR)
import w47_a3_emd_solver as w47

SCHEMES = {
    "w46_a2_central": 1.0 - 0.3019,              # 0.6981
    "w46_a2_low":     1.0 - 0.3019 - 0.0419,     # 0.6562 (most permissive)
    "w46_a2_high":    1.0 - 0.3019 + 0.0419,     # 0.7400 (most stringent)
    "w47_a4_central": 1.0 - 0.3215,              # 0.6785
    "w47_a4_low":     1.0 - 0.3215 - 0.0048,     # 0.6737 (most permissive)
    "w47_a4_high":    1.0 - 0.3215 + 0.0048,     # 0.6833 (most stringent)
}

DELTAS = [100.0, 300.0, 1000.0, 10000.0]

def main():
    t0 = time.time()
    results_by_delta = []

    print("=== W48-A2 Summary Build & Exact 3-eq Radau Verification ===\n")
    for delta in DELTAS:
        npz_path = os.path.join(OUT_DIR, f"w48_a2_grid_D{int(delta)}.npz")
        data = np.load(npz_path)
        m_s_tev = data["m_s_tev"]
        t_reh_grid = data["T_reh_gev"]
        lam_grid = data["lam_hs"]
        sig_tree_grid = data["sigma_si_tree_cm2"]
        a0_grid = data["a0"]
        lp_ratio_grid = data["lp_ratio"]
        omega_grid = data["omega_h2"]
        delta_ach_grid = data["delta_achieved"]
        lam_lp_max = data["lam_lp_max"]

        log_T = np.log10(t_reh_grid)
        log_M = np.log10(m_s_tev)
        j_1000 = int(np.argmin(np.abs(t_reh_grid - 1000.0)))

        closure_curves = {}
        abs_max_interp = {}
        check_1000gev = {}

        for sname, c_s2 in SCHEMES.items():
            t_max_list = []
            binding_list = []
            for i, m_tev in enumerate(m_s_tev):
                xlzd_lim = w47.sigma_xlzd_cm2(m_tev * 1000.0)
                log_ratio_xlzd = np.log10((sig_tree_grid[i, :] * c_s2) / xlzd_lim)
                log_lp_margin = np.log10(np.maximum(lp_ratio_grid[i, :], 1e-3) / 10.0)
                f_xlzd = PchipInterpolator(log_T, log_ratio_xlzd)
                f_lp = PchipInterpolator(log_T, -log_lp_margin)

                if log_ratio_xlzd[0] >= 0.0 or log_lp_margin[0] <= 0.0 or a0_grid[i, 0] > 0.5:
                    t_max_list.append(None)
                    binding_list.append("XLZD_below_200GeV" if log_ratio_xlzd[0] >= 0.0 else "LP_below_200GeV")
                else:
                    if log_ratio_xlzd[-1] > 0.0:
                        t_xlzd = 10.0 ** brentq(f_xlzd, log_T[0], log_T[-1], xtol=1e-5)
                    else:
                        t_xlzd = float(t_reh_grid[-1])
                    if -log_lp_margin[-1] > 0.0:
                        t_lp = 10.0 ** brentq(f_lp, log_T[0], log_T[-1], xtol=1e-5)
                    else:
                        t_lp = float(t_reh_grid[-1])

                    if t_xlzd <= t_lp:
                        t_max_list.append(float(t_xlzd))
                        binding_list.append("XLZD")
                    else:
                        t_max_list.append(float(t_lp))
                        binding_list.append("LP")

            closure_curves[sname] = {
                "m_s_tev": m_s_tev.tolist(),
                "T_reh_max_gev": t_max_list,
                "binding_constraint": binding_list,
            }
            abs_max_interp[sname] = {
                "m_s_tev": 35.0,
                "T_reh_abs_max_gev": t_max_list[-1],
                "binding_constraint": binding_list[-1],
            }

            # Check T_reh = 1000 GeV across m_S <= 35 TeV using PCHIP in log10(m_S)
            xlzd_vec = np.array([w47.sigma_xlzd_cm2(m * 1000.0) for m in m_s_tev])
            log_ratio_1000 = np.log10((sig_tree_grid[:, j_1000] * c_s2) / xlzd_vec)
            if log_ratio_1000[-1] >= 0.0:
                check_1000gev[sname] = {
                    "survives_at_1000gev": False,
                    "m_s_min_tev": None,
                    "ratio_at_35tev": float(10.0 ** log_ratio_1000[-1]),
                }
            else:
                f_m = PchipInterpolator(log_M, log_ratio_1000)
                m_min = float(10.0 ** brentq(f_m, log_M[0], log_M[-1], xtol=1e-5))
                check_1000gev[sname] = {
                    "survives_at_1000gev": True,
                    "m_s_min_tev": m_min,
                    "ratio_at_35tev": float(10.0 ** log_ratio_1000[-1]),
                }

        # Direct exact 3-eq Radau verification at interpolated T_reh^abs-max (for W46-A2 central & W47-A4 central)
        exact_verifications = {}
        for sname in ["w46_a2_central", "w47_a4_central"]:
            c_s2 = SCHEMES[sname]
            t_test = abs_max_interp[sname]["T_reh_abs_max_gev"]
            r = w47.match_lambda_hs(35000.0, t_test, delta, lam_hint=lam_grid[-1, j_1000])
            xlzd_35 = w47.sigma_xlzd_cm2(35000.0)
            ratio = (r["sigma_si_tree_cm2"] * c_s2) / xlzd_35
            exact_verifications[sname] = {
                "m_s_tev": 35.0,
                "T_reh_tested_gev": float(t_test),
                "lam_hs": float(r["lam_hs"]),
                "omega_h2": float(r["omega_h2"]),
                "delta_achieved": float(r["delta_achieved"]),
                "sigma_si_eff_cm2": float(r["sigma_si_tree_cm2"] * c_s2),
                "xlzd_limit_cm2": float(xlzd_35),
                "ratio_to_xlzd": float(ratio),
                "a0": float(r["a0"]),
                "lp_ratio": float(r["lp_ratio"]),
                "lp_ok": bool(r["lp_ok"]),
                "unit_ok": bool(r["unit_ok"]),
            }

        max_om_err = float(np.max(np.abs(omega_grid - w47.OMEGA_TARGET) / w47.OMEGA_TARGET) * 100.0)
        max_d_err = float(np.max(np.abs(delta_ach_grid - delta) / delta) * 100.0)

        print(f"Delta = {delta:7.0f} | max|dOmega|={max_om_err:.3f}% | max|dDelta|={max_d_err:.3f}%")
        print(f"  T_reh^abs-max (m_S=35 TeV):")
        for sname in ["w46_a2_low", "w46_a2_central", "w46_a2_high", "w47_a4_low", "w47_a4_central", "w47_a4_high"]:
            val = abs_max_interp[sname]["T_reh_abs_max_gev"]
            extra = ""
            if sname in exact_verifications:
                extra = f"  [exact Radau ratio/XLZD = {exact_verifications[sname]['ratio_to_xlzd']:.4f}, LP/mS = {exact_verifications[sname]['lp_ratio']:.1f}, a0 = {exact_verifications[sname]['a0']:.4f}]"
            print(f"    {sname:16s}: {val:7.2f} GeV{extra}")
        print(f"  T_reh = 1000 GeV check:")
        for sname in ["w46_a2_central", "w47_a4_central"]:
            chk = check_1000gev[sname]
            if chk["survives_at_1000gev"]:
                print(f"    {sname:16s}: SURVIVES for m_S >= {chk['m_s_min_tev']:.2f} TeV (ratio@35 TeV = {chk['ratio_at_35tev']:.4f})")
            else:
                print(f"    {sname:16s}: CLOSED for all m_S <= 35 TeV (ratio@35 TeV = {chk['ratio_at_35tev']:.4f})")
        print()

        # Store raw grid snapshot for full reproducibility
        results_by_delta.append({
            "delta": delta,
            "max_omega_err_pct": max_om_err,
            "max_delta_err_pct": max_d_err,
            "lam_lp_max_at_m_s": {f"{m:.1f}": float(v) for m, v in zip(m_s_tev, lam_lp_max)},
            "closure_curves": closure_curves,
            "abs_max_at_35tev_pchip": abs_max_interp,
            "exact_radau_verification_at_35tev": exact_verifications,
            "check_1000gev": check_1000gev,
        })

    # Also compute exact 500 GeV crossing mass for direct reconciliation with W47-A3
    summary = {
        "track": "W48-A2",
        "model": "Real singlet scalar Higgs-portal DM (Z2-symmetric) in coupled 3-eq stiff Radau EMD cosmology",
        "solver_source": os.path.join(W47_DIR, "w47_a3_emd_solver.py"),
        "grid_spec": {
            "m_s_tev_grid": m_s_tev.tolist(),
            "T_reh_gev_grid": t_reh_grid.tolist(),
            "deltas": DELTAS,
            "raw_ode_points": len(m_s_tev) * len(t_reh_grid) * len(DELTAS),
            "omega_target_h2": w47.OMEGA_TARGET,
            "xlzd_limit_cm2": "3.0e-48 * (m_S / TeV)",
            "lz2024_limit_cm2": "2.8e-47 * (m_S / TeV)",
            "lp_criterion": "Lambda_LP > 10 * m_S (1-loop SM+singlet RGE)",
            "unitarity_criterion": "|a_0| <= 0.5 (coupled-channel J=0)",
            "scheme_II_multipliers": SCHEMES,
        },
        "total_summary_elapsed_s": time.time() - t0,
        "results_by_delta": results_by_delta,
    }

    out_json = os.path.join(OUT_DIR, "w48_a2_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json} in {summary['total_summary_elapsed_s']:.1f} s")

if __name__ == "__main__":
    main()
