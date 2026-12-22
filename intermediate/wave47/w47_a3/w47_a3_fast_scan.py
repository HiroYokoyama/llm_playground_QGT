#!/usr/bin/env python3
"""
Wave 47 Track W47-A3:
Exact 3-Equation Coupled EMD High-Resolution 2D Grid Scan, Survival Boundary,
BBN/XLZD Pincer, and Direct High-Precision Verification.

Saves:
  - w47_a3_summary.json (complete numerical results & key answers)
  - w47_a3_grid.npz (exact 2D grids of lam_HS, sigma_SI, a0, LP/mS for all Deltas)
"""

import concurrent.futures
import json
import math
import os
import time
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

import w47_a3_emd_solver as emd

OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a3"
os.makedirs(OUT_DIR, exist_ok=True)

DELTAS = [100.0, 300.0, 1000.0, 10000.0]
M_S_MIN_GEV = 1000.0      # 1 TeV
M_S_MAX_GEV = 35000.0     # 35 TeV
T_REH_MIN_GEV = 5.0e-3    # 5 MeV
T_REH_MAX_GEV = 500.0     # 500 GeV

N_M = 12   # 12 log-spaced masses in [1, 35] TeV
N_T = 14   # 14 log-spaced T_reh in [5 MeV, 500 GeV]

LOG_M_MIN = math.log10(M_S_MIN_GEV)
LOG_M_MAX = math.log10(M_S_MAX_GEV)
LOG_T_MIN = math.log10(T_REH_MIN_GEV)
LOG_T_MAX = math.log10(T_REH_MAX_GEV)


def fast_match_lambda(m_s: float, T_reh: float, delta: float,
                      lam_hint: float | None = None,
                      rtol: float = 1e-4, atol: float = 1e-6) -> dict:
    """Exact 3-eq coupled EMD relic-density match with warm start and fast Radau tol."""
    T_i = max(m_s / 3.0, 5.0 * T_reh) if delta > 1.0001 else (m_s / 3.0)
    r_i, u_f, delta_ach, _ = emd.solve_background_calibration(T_i, T_reh, delta)
    log_target = math.log10(emd.OMEGA_TARGET)

    def obj(log10_lam: float) -> float:
        om, _ = emd.solve_3eq_relic(m_s, T_reh, delta, 10.0**log10_lam, r_i, u_f, T_i,
                                    rtol=rtol, atol=atol)
        return math.log10(max(om, 1e-30)) - log_target

    if lam_hint is not None and lam_hint > 0.0:
        lam_guess = lam_hint
    else:
        lam_std = 0.33 * (m_s / 1000.0)
        lam_guess = lam_std / math.sqrt(max(delta, 1.0)) if T_reh < m_s / 20.0 else lam_std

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

    log10_lam_opt = brentq(obj, lo, hi, xtol=1e-3, rtol=1e-3)
    lam_opt = 10.0**log10_lam_opt
    om_check, T_f = emd.solve_3eq_relic(m_s, T_reh, delta, lam_opt, r_i, u_f, T_i,
                                        rtol=rtol, atol=atol)

    sig_tree = emd.sigma_si_tree_cm2(m_s, lam_opt)
    a0 = emd.max_partial_wave_a0(lam_opt, 0.0)
    lp_ok, lp_ratio = emd.landau_pole_ratio(m_s, lam_opt, 0.0, target_ratio=10.0)
    return {
        "lam_hs": lam_opt,
        "omega_h2": om_check,
        "delta_achieved": delta_ach,
        "sig_tree": sig_tree,
        "a0": a0,
        "lp_ok": lp_ok,
        "lp_ratio": lp_ratio,
        "T_f": T_f,
    }


def scan_delta(delta: float) -> dict:
    t0 = time.time()
    m_grid = np.logspace(LOG_M_MIN, LOG_M_MAX, N_M)
    t_grid = np.logspace(LOG_T_MIN, LOG_T_MAX, N_T)

    lam_mat = np.zeros((N_M, N_T))
    sig_tree_mat = np.zeros((N_M, N_T))
    a0_mat = np.zeros((N_M, N_T))
    lp_mat = np.zeros((N_M, N_T))
    om_mat = np.zeros((N_M, N_T))
    dach_mat = np.zeros((N_M, N_T))

    print(f"[Delta={int(delta):5d}] Running {N_M}x{N_T} = {N_M*N_T} exact 3-eq ODE points...", flush=True)
    for i, m_s in enumerate(m_grid):
        hint = None
        for j, t_reh in enumerate(t_grid):
            res = fast_match_lambda(float(m_s), float(t_reh), delta, lam_hint=hint)
            lam_mat[i, j] = res["lam_hs"]
            sig_tree_mat[i, j] = res["sig_tree"]
            a0_mat[i, j] = res["a0"]
            lp_mat[i, j] = res["lp_ratio"]
            om_mat[i, j] = res["omega_h2"]
            dach_mat[i, j] = res["delta_achieved"]
            hint = res["lam_hs"]
        print(f"  [D={int(delta):5d}] row {i+1:2d}/{N_M} m_S={m_s/1000:5.2f} TeV done "
              f"(lam: {lam_mat[i,0]:.4f} -> {lam_mat[i,-1]:.4f}, elapsed {time.time()-t0:.1f}s)", flush=True)

    # High-resolution interpolation in (log10 m_S, log10 T_reh)
    log_m = np.log10(m_grid)
    log_t = np.log10(t_grid)
    f_log_lam = RegularGridInterpolator((log_m, log_t), np.log10(lam_mat), method="linear")
    f_log_sig = RegularGridInterpolator((log_m, log_t), np.log10(sig_tree_mat), method="linear")
    f_a0 = RegularGridInterpolator((log_m, log_t), a0_mat, method="linear")
    f_log_lp = RegularGridInterpolator((log_m, log_t), np.log10(np.clip(lp_mat, 1.0, 1e4)), method="linear")

    NH = 400
    hm = np.linspace(LOG_M_MIN, LOG_M_MAX, NH)
    ht = np.linspace(LOG_T_MIN, LOG_T_MAX, NH)
    MM, TT = np.meshgrid(hm, ht, indexing="ij")
    pts = np.stack([MM.ravel(), TT.ravel()], axis=-1)

    sig_tree_hr = 10.0**f_log_sig(pts).reshape(NH, NH)
    a0_hr = f_a0(pts).reshape(NH, NH)
    lp_hr = 10.0**f_log_lp(pts).reshape(NH, NH)
    ms_hr = 10.0**MM
    tr_hr = 10.0**TT

    xlzd_hr = emd.sigma_xlzd_cm2(ms_hr)
    lz_hr = emd.sigma_lz2024_cm2(ms_hr)
    theo_hr = (tr_hr >= emd.T_BBN_MIN_GEV) & (a0_hr <= 0.5) & (lp_hr > 10.0)

    def analyze_mask(mask):
        frac = float(np.mean(mask))
        # Also extract boundary curve T_reh^max(m_S)
        t_max_curve = []
        for i_m in range(NH):
            idx = np.where(mask[i_m, :])[0]
            if idx.size > 0:
                t_max_curve.append(float(tr_hr[i_m, idx[-1]]))
            else:
                t_max_curve.append(0.0)
        t_max_arr = np.array(t_max_curve)
        best_i = int(np.argmax(t_max_arr))
        best_t = float(t_max_arr[best_i]) if t_max_arr[best_i] > 0 else None
        best_m = float(ms_hr[best_i, 0] / 1000.0) if best_t is not None else None
        return frac, best_t, best_m, t_max_arr

    mask_xc = theo_hr & (sig_tree_hr * emd.SCHEME2_CENTRAL < xlzd_hr)
    mask_xlo = theo_hr & (sig_tree_hr * emd.SCHEME2_LOW < xlzd_hr)
    mask_xhi = theo_hr & (sig_tree_hr * emd.SCHEME2_HIGH < xlzd_hr)
    mask_lzc = theo_hr & (sig_tree_hr * emd.SCHEME2_CENTRAL < lz_hr)
    mask_theo_only = theo_hr

    # Also check pure unitarity+LP boundary (max allowed m_S where survival holds)
    frac_xc, tmax_xc, ms_xc, curve_xc = analyze_mask(mask_xc)
    frac_xlo, tmax_xlo, ms_xlo, curve_xlo = analyze_mask(mask_xlo)
    frac_xhi, tmax_xhi, ms_xhi, curve_xhi = analyze_mask(mask_xhi)
    frac_lzc, tmax_lzc, ms_lzc, curve_lzc = analyze_mask(mask_lzc)
    frac_theo, _, _, _ = analyze_mask(mask_theo_only)

    # Check exact maximum m_S surviving XLZD (central)
    surv_any_t = np.any(mask_xc, axis=1)
    ms_max_surv = float(ms_hr[np.where(surv_any_t)[0][-1], 0] / 1000.0) if np.any(surv_any_t) else None
    ms_min_surv = float(ms_hr[np.where(surv_any_t)[0][0], 0] / 1000.0) if np.any(surv_any_t) else None

    # Exact high-precision 3-eq Radau verification at the global peak (ms_xc, tmax_xc)
    verif = None
    if tmax_xc is not None and ms_xc is not None:
        v_res = emd.match_lambda_hs(ms_xc * 1000.0, tmax_xc, delta)
        xlzd_at_peak = emd.sigma_xlzd_cm2(ms_xc * 1000.0)
        verif = {
            "m_s_tev": ms_xc,
            "T_reh_gev": tmax_xc,
            "delta_achieved": v_res["delta_achieved"],
            "lam_hs": v_res["lam_hs"],
            "omega_h2": v_res["omega_h2"],
            "sigma_si_s2_central_cm2": v_res["sigma_si_s2_central_cm2"],
            "xlzd_limit_cm2": xlzd_at_peak,
            "ratio_sig_to_xlzd": v_res["sigma_si_s2_central_cm2"] / xlzd_at_peak,
            "a0": v_res["a0"],
            "lp_ratio": v_res["lp_ratio"],
            "theo_ok": v_res["bbn_ok"] and v_res["unit_ok"] and v_res["lp_ok"],
            "survive_xlzd_central": v_res["survive_xlzd_central"],
        }

    # Subsample 20-point boundary curve for JSON storage
    sub_idx = np.linspace(0, NH - 1, 20, dtype=int)
    bnd_curve = [
        {
            "m_s_tev": float(ms_hr[k, 0] / 1000.0),
            "T_reh_max_xlzd_central_gev": float(curve_xc[k]) if curve_xc[k] > 0 else None,
            "T_reh_max_xlzd_low_gev": float(curve_xlo[k]) if curve_xlo[k] > 0 else None,
            "T_reh_max_xlzd_high_gev": float(curve_xhi[k]) if curve_xhi[k] > 0 else None,
            "T_reh_max_lz2024_central_gev": float(curve_lzc[k]) if curve_lzc[k] > 0 else None,
        }
        for k in sub_idx
    ]

    # Save raw NPZ for plotting/re-analysis
    np.savez(
        os.path.join(OUT_DIR, f"w47_a3_grid_D{int(delta)}.npz"),
        delta=delta, m_grid=m_grid, t_grid=t_grid,
        lam_mat=lam_mat, sig_tree_mat=sig_tree_mat,
        a0_mat=a0_mat, lp_mat=lp_mat, om_mat=om_mat, dach_mat=dach_mat,
        hm=hm, ht=ht, curve_xc=curve_xc, curve_xlo=curve_xlo, curve_xhi=curve_xhi,
        curve_lzc=curve_lzc,
    )

    dt = round(time.time() - t0, 2)
    print(f"[Delta={int(delta):5d}] DONE in {dt:.1f}s | max T_reh(XLZD)={tmax_xc:.2f} GeV @ m_S={ms_xc:.2f} TeV | "
          f"area_frac(XLZD)={frac_xc:.4f} [{frac_xhi:.4f}, {frac_xlo:.4f}] | "
          f">=200 GeV: {(tmax_xc is not None and tmax_xc >= 200.0)}", flush=True)

    return {
        "delta": delta,
        "runtime_sec": dt,
        "max_omega_err_pct": float(np.max(np.abs(om_mat - emd.OMEGA_TARGET) / emd.OMEGA_TARGET) * 100.0),
        "max_delta_err_pct": float(np.max(np.abs(dach_mat - delta) / delta) * 100.0),
        "T_reh_max_xlzd_central_gev": tmax_xc,
        "m_s_at_max_xlzd_central_tev": ms_xc,
        "T_reh_max_xlzd_low_gev": tmax_xlo,
        "m_s_at_max_xlzd_low_tev": ms_xlo,
        "T_reh_max_xlzd_high_gev": tmax_xhi,
        "m_s_at_max_xlzd_high_tev": ms_xhi,
        "T_reh_max_lz2024_central_gev": tmax_lzc,
        "m_s_at_max_lz2024_central_tev": ms_lzc,
        "m_s_min_surv_xlzd_central_tev": ms_min_surv,
        "m_s_max_surv_xlzd_central_tev": ms_max_surv,
        "survives_ge_200gev_xlzd_central": (tmax_xc is not None and tmax_xc >= 200.0),
        "survives_ge_200gev_xlzd_low": (tmax_xlo is not None and tmax_xlo >= 200.0),
        "survives_ge_200gev_xlzd_high": (tmax_xhi is not None and tmax_xhi >= 200.0),
        "area_fraction_theo_only": frac_theo,
        "area_fraction_xlzd_central": frac_xc,
        "area_fraction_xlzd_low": frac_xlo,
        "area_fraction_xlzd_high": frac_xhi,
        "area_fraction_lz2024_central": frac_lzc,
        "peak_exact_verification": verif,
        "boundary_curve_20pt": bnd_curve,
    }


if __name__ == "__main__":
    t_all = time.time()
    print("=== W47-A3 Exact 3-Equation Coupled EMD Grid & Boundary Scan ===", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(scan_delta, DELTAS))

    out = {
        "track": "W47-A3",
        "model": "Real singlet scalar Higgs-portal DM (Z2-symmetric) in coupled 3-eq EMD cosmology",
        "grid_spec": {
            "m_S_range_tev": [M_S_MIN_GEV / 1000.0, M_S_MAX_GEV / 1000.0],
            "T_reh_range_gev": [T_REH_MIN_GEV, T_REH_MAX_GEV],
            "N_m": N_M,
            "N_T": N_T,
            "interp_grid": "400x400 in (log10 m_S, log10 T_reh)",
            "deltas": DELTAS,
            "omega_target_h2": emd.OMEGA_TARGET,
            "f_N": emd.F_N,
            "scheme_II_multiplier": f"{emd.SCHEME2_CENTRAL:.4f} +- {emd.SCHEME2_ERR:.4f}",
            "bbn_bound_gev": emd.T_BBN_MIN_GEV,
            "lz2024_limit_cm2": "2.8e-47 * (m_S / TeV)",
            "xlzd_limit_cm2": "3.0e-48 * (m_S / TeV)",
            "total_runtime_sec": round(time.time() - t_all, 2),
        },
        "key_answers": {
            "any_point_Treh_ge_200GeV_survives_xlzd_central": any(r["survives_ge_200gev_xlzd_central"] for r in results),
            "any_point_Treh_ge_200GeV_survives_xlzd_low": any(r["survives_ge_200gev_xlzd_low"] for r in results),
            "any_point_Treh_ge_200GeV_survives_xlzd_high": any(r["survives_ge_200gev_xlzd_high"] for r in results),
        },
        "results_by_delta": results,
    }

    summary_path = os.path.join(OUT_DIR, "w47_a3_summary.json")
    with open(summary_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL DONE in {out['grid_spec']['total_runtime_sec']:.1f}s. Saved {summary_path}", flush=True)
