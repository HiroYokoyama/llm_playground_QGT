#!/usr/bin/env python3
"""
Finish D=1000 and D=10000 grids, run exact Brent root-finding for all 4 Deltas,
and assemble the complete W48-A2 JSON summary.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
M_S_TEV_GRID = np.array([10.0, 12.5, 15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0])
T_REH_GRID = np.array([200.0, 320.0, 500.0, 750.0, 1000.0, 1250.0, 1500.0])

_BG_CACHE = {}

def match_lambda_fast(m_s: float, T_reh: float, delta: float, lam_hint: float | None = None,
                      rtol: float = 1e-5, atol: float = 1e-7, xtol_brent: float = 1e-3) -> dict:
    T_i = max(m_s / 3.0, 5.0 * T_reh) if delta > 1.0001 else (m_s / 3.0)
    key = (round(T_i, 4), round(T_reh, 4), round(delta, 4))
    if key not in _BG_CACHE:
        r_i, u_f, delta_ach, _ = w47.solve_background_calibration(T_i, T_reh, delta)
        _BG_CACHE[key] = (r_i, u_f, delta_ach)
    r_i, u_f, delta_ach = _BG_CACHE[key]

    log_target = math.log10(w47.OMEGA_TARGET)

    def obj(log10_lam: float) -> float:
        om, _ = w47.solve_3eq_relic(m_s, T_reh, delta, 10.0**log10_lam, r_i, u_f, T_i, rtol=rtol, atol=atol)
        return math.log10(max(om, 1e-30)) - log_target

    if lam_hint is not None and lam_hint > 0.0:
        lam_guess = lam_hint
    else:
        lam_std_guess = 0.305 * (m_s / 1000.0)
        lam_guess = lam_std_guess / math.sqrt(max(delta, 1.0)) if T_reh < m_s / 20.0 else lam_std_guess

    lg = math.log10(lam_guess)
    fg = obj(lg)
    if fg > 0.0:
        lo, f_lo = lg, fg
        hi = lg + 0.25
        f_hi = obj(hi)
        while f_hi > 0.0 and hi < 2.0:
            lo, f_lo = hi, f_hi
            hi += 0.4
            f_hi = obj(hi)
    else:
        hi, f_hi = lg, fg
        lo = lg - 0.25
        f_lo = obj(lo)
        while f_lo < 0.0 and lo > -8.0:
            hi, f_hi = lo, f_lo
            lo -= 0.4
            f_lo = obj(lo)

    log10_lam_opt = brentq(obj, lo, hi, xtol=xtol_brent, rtol=xtol_brent)
    lam_opt = 10.0**log10_lam_opt
    om_check, T_f = w47.solve_3eq_relic(m_s, T_reh, delta, lam_opt, r_i, u_f, T_i, rtol=rtol, atol=atol)

    sig_tree = w47.sigma_si_tree_cm2(m_s, lam_opt)
    a0 = w47.max_partial_wave_a0(lam_opt, 0.0)
    lp_ok, lp_ratio = w47.landau_pole_ratio(m_s, lam_opt, 0.0, target_ratio=10.0)
    xlzd_lim = w47.sigma_xlzd_cm2(m_s)
    lz_lim = w47.sigma_lz2024_cm2(m_s)

    return {
        "m_s_tev": m_s / 1000.0,
        "T_reh_gev": T_reh,
        "delta_target": delta,
        "delta_achieved": delta_ach,
        "lam_hs": lam_opt,
        "omega_h2": om_check,
        "sigma_si_tree_cm2": sig_tree,
        "xlzd_limit_cm2": xlzd_lim,
        "lz2024_limit_cm2": lz_lim,
        "a0": a0,
        "lp_ratio": lp_ratio,
        "bbn_ok": T_reh >= w47.T_BBN_MIN_GEV,
        "unit_ok": a0 <= 0.5,
        "lp_ok": lp_ok,
    }


def process_delta(delta: float) -> dict:
    t_start = time.time()
    npz_path = os.path.join(OUT_DIR, f"w48_a2_grid_D{int(delta)}.npz")

    if os.path.exists(npz_path):
        print(f"[Delta={delta:7.0f}] Loading cached NPZ {npz_path}", flush=True)
        data = np.load(npz_path)
        lam_grid = data["lam_hs"]
        sig_tree_grid = data["sigma_si_tree_cm2"]
        a0_grid = data["a0"]
        lp_ratio_grid = data["lp_ratio"]
        omega_grid = data["omega_h2"]
        delta_ach_grid = data["delta_achieved"]
        lam_lp_max = data["lam_lp_max"]
    else:
        print(f"[Delta={delta:7.0f}] Computing exact 3-eq Radau grid...", flush=True)
        n_m = len(M_S_TEV_GRID)
        n_t = len(T_REH_GRID)
        lam_grid = np.zeros((n_m, n_t))
        sig_tree_grid = np.zeros((n_m, n_t))
        a0_grid = np.zeros((n_m, n_t))
        lp_ratio_grid = np.zeros((n_m, n_t))
        omega_grid = np.zeros((n_m, n_t))
        delta_ach_grid = np.zeros((n_m, n_t))

        for i, m_tev in enumerate(M_S_TEV_GRID):
            hint = None
            for j, t_reh in enumerate(T_REH_GRID):
                res = match_lambda_fast(m_tev * 1000.0, t_reh, delta, lam_hint=hint,
                                        rtol=1e-5, atol=1e-7, xtol_brent=1e-3)
                lam_grid[i, j] = res["lam_hs"]
                sig_tree_grid[i, j] = res["sigma_si_tree_cm2"]
                a0_grid[i, j] = res["a0"]
                lp_ratio_grid[i, j] = res["lp_ratio"]
                omega_grid[i, j] = res["omega_h2"]
                delta_ach_grid[i, j] = res["delta_achieved"]
                hint = res["lam_hs"]

        lam_lp_max = np.zeros(n_m)
        for i, m_tev in enumerate(M_S_TEV_GRID):
            m_s = m_tev * 1000.0
            def lp_diff(lh):
                _, ratio = w47.landau_pole_ratio(m_s, lh, 0.0, target_ratio=10.0)
                return math.log10(max(ratio, 1e-3)) - 1.0
            lam_lp_max[i] = brentq(lp_diff, 3.0, 9.0, xtol=1e-3)

        np.savez(
            npz_path,
            m_s_tev=M_S_TEV_GRID,
            T_reh_gev=T_REH_GRID,
            lam_hs=lam_grid,
            sigma_si_tree_cm2=sig_tree_grid,
            a0=a0_grid,
            lp_ratio=lp_ratio_grid,
            omega_h2=omega_grid,
            delta_achieved=delta_ach_grid,
            lam_lp_max=lam_lp_max,
        )
        print(f"[Delta={delta:7.0f}] Grid saved in {time.time() - t_start:.1f} s", flush=True)

    # Interpolate closure curves T_reh^max(m_S, Delta)
    log_T = np.log10(T_REH_GRID)
    closure_curves = {}
    for sname, c_s2 in SCHEMES.items():
        t_max_list = []
        binding_list = []
        for i, m_tev in enumerate(M_S_TEV_GRID):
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
                    t_xlzd = 10.0 ** brentq(f_xlzd, log_T[0], log_T[-1], xtol=1e-4)
                else:
                    t_xlzd = float(T_REH_GRID[-1])
                if -log_lp_margin[-1] > 0.0:
                    t_lp = 10.0 ** brentq(f_lp, log_T[0], log_T[-1], xtol=1e-4)
                else:
                    t_lp = float(T_REH_GRID[-1])

                if t_xlzd <= t_lp:
                    t_max_list.append(float(t_xlzd))
                    binding_list.append("XLZD")
                else:
                    t_max_list.append(float(t_lp))
                    binding_list.append("LP")
        closure_curves[sname] = {
            "m_s_tev": M_S_TEV_GRID.tolist(),
            "T_reh_max_gev": t_max_list,
            "binding_constraint": binding_list,
        }

    # Exact Brent root-finding verification at m_S = 35 TeV (for all 6 schemes)
    exact_abs_max = {}
    exact_1000gev_min_mass = {}
    j_1000 = int(np.argmin(np.abs(T_REH_GRID - 1000.0)))
    xlzd_35 = w47.sigma_xlzd_cm2(35000.0)

    for sname, c_s2 in SCHEMES.items():
        t_guess = closure_curves[sname]["T_reh_max_gev"][-1]
        lo = max(200.0, t_guess - 40.0)
        hi = min(1500.0, t_guess + 40.0)
        def obj_t(t_val: float) -> float:
            r = match_lambda_fast(35000.0, t_val, delta, lam_hint=lam_grid[-1, j_1000],
                                  rtol=1e-5, atol=1e-7, xtol_brent=8e-4)
            return math.log10((r["sigma_si_tree_cm2"] * c_s2) / xlzd_35)
        f_lo = obj_t(lo)
        f_hi = obj_t(hi)
        if f_lo > 0.0:
            lo = max(200.0, lo - 100.0)
        if f_hi < 0.0:
            hi = min(1500.0, hi + 100.0)
        t_opt = brentq(obj_t, lo, hi, xtol=1.0, rtol=1e-3)
        r_opt = match_lambda_fast(35000.0, t_opt, delta, lam_hint=lam_grid[-1, j_1000],
                                  rtol=1e-6, atol=1e-8, xtol_brent=5e-4)
        exact_abs_max[sname] = {
            "m_s_tev": 35.0,
            "T_reh_abs_max_gev": float(t_opt),
            "lam_hs": float(r_opt["lam_hs"]),
            "a0": float(r_opt["a0"]),
            "lp_ratio": float(r_opt["lp_ratio"]),
            "sigma_si_eff_cm2": float(r_opt["sigma_si_tree_cm2"] * c_s2),
            "xlzd_limit_cm2": float(xlzd_35),
            "ratio_to_xlzd": float((r_opt["sigma_si_tree_cm2"] * c_s2) / xlzd_35),
            "omega_h2": float(r_opt["omega_h2"]),
            "delta_achieved": float(r_opt["delta_achieved"]),
            "lp_ok": bool(r_opt["lp_ok"]),
            "unit_ok": bool(r_opt["unit_ok"]),
        }

        sig_1000_35 = sig_tree_grid[-1, j_1000] * c_s2
        if sig_1000_35 >= xlzd_35:
            exact_1000gev_min_mass[sname] = {
                "survives_at_1000gev": False,
                "m_s_min_tev": None,
                "ratio_at_35tev": float(sig_1000_35 / xlzd_35),
            }
        else:
            def obj_m(m_tev: float) -> float:
                r = match_lambda_fast(m_tev * 1000.0, 1000.0, delta, lam_hint=lam_grid[-1, j_1000],
                                      rtol=1e-5, atol=1e-7, xtol_brent=8e-4)
                return math.log10((r["sigma_si_tree_cm2"] * c_s2) / w47.sigma_xlzd_cm2(m_tev * 1000.0))
            m_min = brentq(obj_m, 32.5, 35.0, xtol=0.05, rtol=1e-3)
            r_min = match_lambda_fast(m_min * 1000.0, 1000.0, delta, lam_hint=lam_grid[-1, j_1000],
                                      rtol=1e-6, atol=1e-8, xtol_brent=5e-4)
            exact_1000gev_min_mass[sname] = {
                "survives_at_1000gev": True,
                "m_s_min_tev": float(m_min),
                "ratio_at_35tev": float(sig_1000_35 / xlzd_35),
                "lam_hs_at_min": float(r_min["lam_hs"]),
                "a0_at_min": float(r_min["a0"]),
                "lp_ratio_at_min": float(r_min["lp_ratio"]),
            }

    elapsed = time.time() - t_start
    print(f"[Delta={delta:7.0f}] DONE in {elapsed:.1f} s | "
          f"T_reh^abs-max (W46-A2) = {exact_abs_max['w46_a2_central']['T_reh_abs_max_gev']:.1f} GeV, "
          f"(W47-A4) = {exact_abs_max['w47_a4_central']['T_reh_abs_max_gev']:.1f} GeV", flush=True)

    return {
        "delta": delta,
        "elapsed_s": elapsed,
        "max_omega_err_pct": float(np.max(np.abs(omega_grid - w47.OMEGA_TARGET) / w47.OMEGA_TARGET) * 100.0),
        "max_delta_err_pct": float(np.max(np.abs(delta_ach_grid - delta) / delta) * 100.0),
        "lam_lp_max_at_m_s": {f"{m:.1f}": float(v) for m, v in zip(M_S_TEV_GRID, lam_lp_max)},
        "closure_curves": closure_curves,
        "exact_abs_max_at_35tev": exact_abs_max,
        "check_1000gev": exact_1000gev_min_mass,
    }


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(process_delta, DELTAS))

    summary = {
        "track": "W48-A2",
        "model": "Real singlet scalar Higgs-portal DM (Z2-symmetric) in coupled 3-eq stiff Radau EMD cosmology",
        "solver_source": os.path.join(W47_DIR, "w47_a3_emd_solver.py"),
        "grid_spec": {
            "m_s_tev_grid": M_S_TEV_GRID.tolist(),
            "T_reh_gev_grid": T_REH_GRID.tolist(),
            "deltas": DELTAS,
            "raw_ode_points": len(M_S_TEV_GRID) * len(T_REH_GRID) * len(DELTAS),
            "omega_target_h2": w47.OMEGA_TARGET,
            "xlzd_limit_cm2": "3.0e-48 * (m_S / TeV)",
            "lz2024_limit_cm2": "2.8e-47 * (m_S / TeV)",
            "lp_criterion": "Lambda_LP > 10 * m_S (1-loop SM+singlet RGE)",
            "unitarity_criterion": "|a_0| <= 0.5 (coupled-channel J=0)",
            "scheme_II_multipliers": SCHEMES,
        },
        "total_elapsed_s": time.time() - t0,
        "results_by_delta": results,
    }

    out_json = os.path.join(OUT_DIR, "w48_a2_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL DONE! Saved {out_json} in {summary['total_elapsed_s']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
