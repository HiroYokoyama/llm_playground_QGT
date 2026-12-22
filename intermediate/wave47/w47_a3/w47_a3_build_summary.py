#!/usr/bin/env python3
"""
Wave 47 Track W47-A3:
Assemble final JSON summary, exact cross-checks, and 4-panel survival boundary
figure from the 4 exact 3-equation coupled EMD NPZ grids.
"""

import json
import math
import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import w47_a3_emd_solver as emd

OUT_DIR = "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a3"
DELTAS = [100.0, 300.0, 1000.0, 10000.0]

LOG_M_MIN, LOG_M_MAX = math.log10(1000.0), math.log10(35000.0)
LOG_T_MIN, LOG_T_MAX = math.log10(5.0e-3), math.log10(500.0)
NH = 400


def analyze_npz(delta: float) -> dict:
    d = np.load(os.path.join(OUT_DIR, f"w47_a3_grid_D{int(delta)}.npz"))
    m_grid = d["m_grid"]
    t_grid = d["t_grid"]
    lam_mat = d["lam_mat"]
    sig_tree_mat = d["sig_tree_mat"]
    a0_mat = d["a0_mat"]
    lp_mat = d["lp_mat"]
    om_mat = d["om_mat"]
    dach_mat = d["dach_mat"]

    log_m = np.log10(m_grid)
    log_t = np.log10(t_grid)
    f_log_sig = RegularGridInterpolator((log_m, log_t), np.log10(sig_tree_mat), method="linear")
    f_log_lam = RegularGridInterpolator((log_m, log_t), np.log10(lam_mat), method="linear")
    f_a0 = RegularGridInterpolator((log_m, log_t), a0_mat, method="linear")
    f_log_lp = RegularGridInterpolator((log_m, log_t), np.log10(np.clip(lp_mat, 1.0, 1e4)), method="linear")

    hm = np.linspace(LOG_M_MIN, LOG_M_MAX, NH)
    ht = np.linspace(LOG_T_MIN, LOG_T_MAX, NH)
    MM, TT = np.meshgrid(hm, ht, indexing="ij")
    pts = np.stack([MM.ravel(), TT.ravel()], axis=-1)

    sig_tree_hr = 10.0**f_log_sig(pts).reshape(NH, NH)
    lam_hr = 10.0**f_log_lam(pts).reshape(NH, NH)
    a0_hr = f_a0(pts).reshape(NH, NH)
    lp_hr = 10.0**f_log_lp(pts).reshape(NH, NH)
    ms_hr = 10.0**MM
    tr_hr = 10.0**TT

    xlzd_hr = emd.sigma_xlzd_cm2(ms_hr)
    lz_hr = emd.sigma_lz2024_cm2(ms_hr)
    theo_hr = (tr_hr >= emd.T_BBN_MIN_GEV) & (a0_hr <= 0.5) & (lp_hr > 10.0)

    mask_xc = theo_hr & (sig_tree_hr * emd.SCHEME2_CENTRAL < xlzd_hr)
    mask_xlo = theo_hr & (sig_tree_hr * emd.SCHEME2_LOW < xlzd_hr)
    mask_xhi = theo_hr & (sig_tree_hr * emd.SCHEME2_HIGH < xlzd_hr)
    mask_lzc = theo_hr & (sig_tree_hr * emd.SCHEME2_CENTRAL < lz_hr)

    def extract_stats(mask):
        frac = float(np.mean(mask))
        t_curve = np.zeros(NH)
        for i in range(NH):
            idx = np.where(mask[i, :])[0]
            if idx.size > 0:
                t_curve[i] = float(tr_hr[i, idx[-1]])
        best_i = int(np.argmax(t_curve))
        tmax = float(t_curve[best_i]) if t_curve[best_i] > 0 else None
        m_at_max = float(ms_hr[best_i, 0] / 1000.0) if tmax is not None else None
        # Also min m_S where T_reh >= 200 GeV survives
        mask_200 = mask & (tr_hr >= 200.0)
        any_200 = bool(np.any(mask_200))
        if any_200:
            m_200_idx = np.where(np.any(mask_200, axis=1))[0]
            m_min_200 = float(ms_hr[m_200_idx[0], 0] / 1000.0)
            m_max_200 = float(ms_hr[m_200_idx[-1], 0] / 1000.0)
        else:
            m_min_200, m_max_200 = None, None
        # Also check at T_reh = 500 GeV (top edge)
        mask_500 = mask[:, -1]
        any_500 = bool(np.any(mask_500))
        if any_500:
            m_500_idx = np.where(mask_500)[0]
            m_min_500 = float(ms_hr[m_500_idx[0], 0] / 1000.0)
            m_max_500 = float(ms_hr[m_500_idx[-1], 0] / 1000.0)
        else:
            m_min_500, m_max_500 = None, None
        return {
            "area_frac": frac,
            "T_reh_max_gev": tmax,
            "m_s_at_max_tev": m_at_max,
            "survives_ge_200gev": any_200,
            "m_s_range_at_200gev_tev": [m_min_200, m_max_200] if any_200 else None,
            "survives_500gev": any_500,
            "m_s_range_at_500gev_tev": [m_min_500, m_max_500] if any_500 else None,
            "t_curve": t_curve,
        }

    st_xc = extract_stats(mask_xc)
    st_xlo = extract_stats(mask_xlo)
    st_xhi = extract_stats(mask_xhi)
    st_lzc = extract_stats(mask_lzc)

    # T_reh^max at representative fixed m_S [TeV]
    fixed_ms = [1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0, 35.0]
    fixed_table = []
    for m_tev in fixed_ms:
        idx_m = int(np.argmin(np.abs(ms_hr[:, 0] - m_tev * 1000.0)))
        tc = float(st_xc["t_curve"][idx_m])
        tlo = float(st_xlo["t_curve"][idx_m])
        thi = float(st_xhi["t_curve"][idx_m])
        tlz = float(st_lzc["t_curve"][idx_m])
        fixed_table.append({
            "m_s_tev": float(ms_hr[idx_m, 0] / 1000.0),
            "T_reh_max_xlzd_central_gev": tc if tc > 0 else None,
            "T_reh_max_xlzd_low_gev": tlo if tlo > 0 else None,
            "T_reh_max_xlzd_high_gev": thi if thi > 0 else None,
            "T_reh_max_lz2024_central_gev": tlz if tlz > 0 else None,
        })

    # Exact survival mass window (at any T_reh >= 5 MeV)
    surv_any = np.any(mask_xc, axis=1)
    m_min_s = float(ms_hr[np.where(surv_any)[0][0], 0] / 1000.0) if np.any(surv_any) else None
    m_max_s = float(ms_hr[np.where(surv_any)[0][-1], 0] / 1000.0) if np.any(surv_any) else None

    return {
        "delta": delta,
        "max_omega_err_pct": float(np.max(np.abs(om_mat - emd.OMEGA_TARGET) / emd.OMEGA_TARGET) * 100.0),
        "max_delta_err_pct": float(np.max(np.abs(dach_mat - delta) / delta) * 100.0),
        "area_fraction_theo_only": float(np.mean(theo_hr)),
        "xlzd_central": {k: v for k, v in st_xc.items() if k != "t_curve"},
        "xlzd_low_minus1sigma": {k: v for k, v in st_xlo.items() if k != "t_curve"},
        "xlzd_high_plus1sigma": {k: v for k, v in st_xhi.items() if k != "t_curve"},
        "lz2024_central": {k: v for k, v in st_lzc.items() if k != "t_curve"},
        "m_s_surviving_window_xlzd_central_tev": [m_min_s, m_max_s],
        "fixed_mass_T_reh_max": fixed_table,
        "_plot": {
            "ms_tev": ms_hr[:, 0] / 1000.0,
            "tr_gev": tr_hr[0, :],
            "mask_xc": mask_xc,
            "mask_xlo": mask_xlo,
            "mask_xhi": mask_xhi,
            "mask_lzc": mask_lzc,
            "theo_hr": theo_hr,
            "curve_xc": st_xc["t_curve"],
            "curve_xlo": st_xlo["t_curve"],
            "curve_xhi": st_xhi["t_curve"],
            "curve_lzc": st_lzc["t_curve"],
        },
    }


def make_figure(all_res: list[dict]):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, r in zip(axes, all_res):
        p = r["_plot"]
        ms = p["ms_tev"]
        tr = p["tr_gev"]
        # Shade surviving regions
        ax.contourf(ms, tr, p["mask_lzc"].T.astype(float), levels=[0.5, 1.5],
                    colors=["#cfe2f3"], alpha=0.65)
        ax.contourf(ms, tr, p["mask_xc"].T.astype(float), levels=[0.5, 1.5],
                    colors=["#2b8cbe"], alpha=0.72)
        # Boundary curves
        valid_lz = p["curve_lzc"] > 0
        valid_xc = p["curve_xc"] > 0
        valid_xlo = p["curve_xlo"] > 0
        valid_xhi = p["curve_xhi"] > 0
        if np.any(valid_lz):
            ax.plot(ms[valid_lz], p["curve_lzc"][valid_lz], ls="--", color="#1f4e78", lw=1.6,
                    label="LZ 2024 (Scheme II central)")
        if np.any(valid_xc):
            ax.plot(ms[valid_xc], p["curve_xc"][valid_xc], color="#08306b", lw=2.2,
                    label=f"XLZD 2050 ({r['xlzd_central']['area_frac']*100:.2f}% area)")
        if np.any(valid_xlo) and np.any(valid_xhi):
            ax.fill_between(ms, np.where(valid_xhi, p["curve_xhi"], np.nan),
                            np.where(valid_xlo, p["curve_xlo"], np.nan),
                            color="#08306b", alpha=0.18, label=r"Scheme II $\pm 4.19\%$ band")
        # Reference lines
        ax.axhline(200.0, color="#d95f02", ls=":", lw=1.4, label=r"$T_{\rm reh}=200$ GeV")
        ax.axhline(4.7e-3, color="#b2182b", ls="-.", lw=1.2, label=r"BBN $4.7$ MeV")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1.0, 35.0)
        ax.set_ylim(4.0e-3, 550.0)
        ax.grid(True, which="both", alpha=0.22)
        ax.set_title(rf"$\Delta = {int(r['delta'])}$  |  XLZD surviving area = {r['xlzd_central']['area_frac']*100:.2f}%",
                     fontsize=11, fontweight="bold")
        ax.legend(loc="lower left", fontsize=7.5, framealpha=0.88)

    for ax in axes[2:]:
        ax.set_xlabel(r"$m_S$ [TeV]", fontsize=11)
    for ax in [axes[0], axes[2]]:
        ax.set_ylabel(r"$T_{\rm reh}$ [GeV]", fontsize=11)
    fig.suptitle(r"W47-A3: Exact 3-Equation Coupled EMD Survival Boundary & BBN/XLZD Pincer"
                 "\n" + r"(Real Singlet Scalar Higgs Portal, $\Omega_S h^2=0.1200$, Scheme II $-30.19\%\pm 4.19\%$, $|a_0|\leq 1/2$, $\Lambda_{\rm LP}>10\,m_S$)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = os.path.join(OUT_DIR, "w47_a3_survival_boundary.png")
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return fig_path


if __name__ == "__main__":
    results = [analyze_npz(d) for d in DELTAS]
    fig_path = make_figure(results)

    # Run direct high-precision 3-eq Radau verification at key T_reh = 200 GeV & 500 GeV benchmarks
    verif_points = [
        (100.0, 20000.0, 200.0),
        (300.0, 20000.0, 200.0),
        (300.0, 20000.0, 500.0),
        (1000.0, 10000.0, 200.0),
        (1000.0, 20000.0, 500.0),
        (10000.0, 20000.0, 500.0),
    ]
    verifications = []
    for delta, ms, treh in verif_points:
        r = emd.match_lambda_hs(ms, treh, delta)
        xlzd = emd.sigma_xlzd_cm2(ms)
        verifications.append({
            "delta": delta,
            "m_s_tev": ms / 1000.0,
            "T_reh_gev": treh,
            "delta_achieved": r["delta_achieved"],
            "lam_hs": r["lam_hs"],
            "omega_h2": r["omega_h2"],
            "sigma_si_s2_central_cm2": r["sigma_si_s2_central_cm2"],
            "xlzd_limit_cm2": xlzd,
            "ratio_to_xlzd": r["sigma_si_s2_central_cm2"] / xlzd,
            "a0": r["a0"],
            "lp_ratio": r["lp_ratio"],
            "bbn_ok": r["bbn_ok"],
            "unit_ok": r["unit_ok"],
            "lp_ok": r["lp_ok"],
            "survive_xlzd_central": r["survive_xlzd_central"],
        })

    # Strip _plot arrays before saving JSON
    clean_results = [{k: v for k, v in r.items() if k != "_plot"} for r in results]
    summary = {
        "track": "W47-A3",
        "model": "Real singlet scalar Higgs-portal DM (Z2-symmetric) in coupled 3-eq EMD cosmology",
        "grid_spec": {
            "m_S_range_tev": [1.0, 35.0],
            "T_reh_range_gev": [5.0e-3, 500.0],
            "deltas": DELTAS,
            "raw_ode_grid_per_delta": "12 x 14 = 168 exact 3-eq Radau solves (672 total)",
            "interp_grid": "400 x 400 in (log10 m_S, log10 T_reh)",
            "omega_target_h2": emd.OMEGA_TARGET,
            "f_N": emd.F_N,
            "scheme_II_shift": "-30.19% +- 4.19% (multiplier 0.6981 +- 0.0419)",
            "bbn_bound_gev": emd.T_BBN_MIN_GEV,
            "lz2024_limit_cm2": "2.8e-47 * (m_S / TeV)",
            "xlzd_limit_cm2": "3.0e-48 * (m_S / TeV)",
        },
        "key_answers": {
            "any_point_Treh_ge_200GeV_survives_xlzd_central": any(r["xlzd_central"]["survives_ge_200gev"] for r in clean_results),
            "any_point_Treh_ge_200GeV_survives_xlzd_low": any(r["xlzd_low_minus1sigma"]["survives_ge_200gev"] for r in clean_results),
            "any_point_Treh_ge_200GeV_survives_xlzd_high": any(r["xlzd_high_plus1sigma"]["survives_ge_200gev"] for r in clean_results),
            "per_delta_summary": [
                {
                    "delta": r["delta"],
                    "T_reh_max_xlzd_central_gev": r["xlzd_central"]["T_reh_max_gev"],
                    "m_s_at_max_tev": r["xlzd_central"]["m_s_at_max_tev"],
                    "survives_ge_200gev_central": r["xlzd_central"]["survives_ge_200gev"],
                    "survives_500gev_central": r["xlzd_central"]["survives_500gev"],
                    "area_fraction_xlzd_central": r["xlzd_central"]["area_frac"],
                    "area_fraction_xlzd_low_minus1sig": r["xlzd_low_minus1sigma"]["area_frac"],
                    "area_fraction_xlzd_high_plus1sig": r["xlzd_high_plus1sigma"]["area_frac"],
                    "area_fraction_lz2024_central": r["lz2024_central"]["area_frac"],
                    "m_s_window_xlzd_central_tev": r["m_s_surviving_window_xlzd_central_tev"],
                }
                for r in clean_results
            ],
        },
        "exact_radau_verifications": verifications,
        "results_by_delta": clean_results,
        "figure_path": fig_path,
    }

    out_json = os.path.join(OUT_DIR, "w47_a3_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== W47-A3 FINAL SUMMARY ===")
    for s in summary["key_answers"]["per_delta_summary"]:
        print(f"Delta={int(s['delta']):5d} | max T_reh(XLZD)={s['T_reh_max_xlzd_central_gev']:7.2f} GeV "
              f"@ m_S={s['m_s_at_max_tev']:5.2f} TeV | >=200 GeV: {str(s['survives_ge_200gev_central']):5s} | "
              f"XLZD area={s['area_fraction_xlzd_central']*100:5.2f}% "
              f"[{s['area_fraction_xlzd_high_plus1sig']*100:5.2f}%, {s['area_fraction_xlzd_low_minus1sig']*100:5.2f}%] | "
              f"LZ2024 area={s['area_fraction_lz2024_central']*100:5.2f}%")
    print("\n=== DIRECT EXACT RADAU VERIFICATIONS (rtol=1e-6) ===")
    for v in verifications:
        print(f"D={int(v['delta']):5d} m_S={v['m_s_tev']:4.1f} TeV T_reh={v['T_reh_gev']:5.1f} GeV | "
              f"lam={v['lam_hs']:.4f} Omega={v['omega_h2']:.5f} D_ach={v['delta_achieved']:.1f} | "
              f"sig/XLZD={v['ratio_to_xlzd']:.4f} | a0={v['a0']:.3f} LP/mS={v['lp_ratio']:.1f} | "
              f"SURV={v['survive_xlzd_central']}")
    print(f"\nSaved: {out_json}\nSaved: {fig_path}")
