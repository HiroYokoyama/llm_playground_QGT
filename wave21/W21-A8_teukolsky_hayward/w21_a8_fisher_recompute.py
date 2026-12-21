"""Wave 21 Agent 8: Recompute (2,2,0)+(3,3,0) marginalized Kerr-degeneracy
SNR_crit(3-sigma) and penalty factors in ET-D and CE using the DIRECT non-WKB
s=-2 rotating NJ Hayward (F5^PF) QNMs, compared directly against Wave 20 Agent 2!

Uses the exact same PSDs (ET-D, CE), M_ref = 60 M_sun, Thorne bound a_f <= 0.998,
mode basis, and multi-start optimization as Wave 20 Agent 2.
"""
import json
import math
import sys
import numpy as np

# Reuse Wave 20's exact Fisher/mismatch functions (read-only import)
sys.path.insert(0, "/working_dir/c_4e4b4f5b950e42a0")
from spectroscopy_fisher_etd_ce import (
    M_SEC, M_REF_MSUN, THORNE_A, MODES,
    psd_etd, psd_ce, build_kerr_splines, build_signal_fd,
    inner_prod, compute_degeneracy_case,
)
from scipy.optimize import brentq


def main():
    with open("/working_dir/c_4e4b4f5b950e42a0/kerr_qnm_exact.json") as f:
        kerr = json.load(f)
    with open("/working_dir/c_4e4b4f5b950e42a0/spectroscopy_fisher_results.json") as f:
        w20_fish = json.load(f)
    with open("w21_a8_direct_qnm_results.json") as f:
        w21_qnm = json.load(f)

    spl = build_kerr_splines(kerr)
    Q_thorne = kerr["220"]["0.998"]["Q"]

    # Build Q spline for single-mode mimic starting point
    from scipy.interpolate import PchipInterpolator
    a_knots = np.array(sorted(float(k) for k in kerr["220"].keys()))
    Q_spl_220 = PchipInterpolator(a_knots, [kerr["220"][f"{a}"]["Q"] for a in a_knots])

    # Frequency grid identical to Wave 20
    f = np.linspace(20.0, 1800.0, 1200)
    df = f[1] - f[0]
    w_df_etd = df / psd_etd(f)
    w_df_ce = df / psd_ce(f)

    # Index Wave 21 direct QNMs by (a, frac, mode)
    qmap = {}
    for row in w21_qnm["direct_qnm"]:
        qmap[(row["a"], row["ell_over_ell_max"], row["mode"])] = row

    # Index Wave 20 Fisher results for direct comparison
    w20_fmap = {}
    for r in w20_fish["records"]:
        w20_fmap[(r["detector"], r["a"], r["ell_over_ell_max"], r["config"])] = r

    phis = [0.0, 0.7, 1.3, 0.4]
    amp_configs = [
        ("Single (220)", [0], [1.0, 0.0, 0.0, 0.0]),
        ("2-mode (220+330, A330=0.20)", [0, 1], [1.0, 0.20, 0.0, 0.0]),
        ("2-mode (220+221, A221=0.65)", [0, 2], [1.0, 0.0, 0.65, 0.0]),
        ("3-mode (220+330+221, A330=0.20, A221=0.65)", [0, 1, 2], [1.0, 0.20, 0.65, 0.0]),
    ]

    results = {"M_ref_Msun": M_REF_MSUN, "thorne_a": THORNE_A, "records": []}

    print("=== Wave 21 Agent 8: Direct Non-WKB (2,2,0)+(3,3,0) Marginalized Kerr-Degeneracy SNR_crit(3-sigma) ===")
    print(f"M_ref = {M_REF_MSUN} M_sun, Thorne bound a_f <= {THORNE_A}, Q_Thorne(220) = {Q_thorne:.4f}\n")
    print(
        f"{'Det':<5} {'a':>4} {'frac':>5} {'Config':<28} "
        f"{'SNR3_r_W21':>10} {'SNR3_m_W21':>10} {'Pen_W21':>9} "
        f"{'SNR3_m_W20':>10} {'Pen_W20':>9} {'Ratio':>8} {'a_f_best':>8} {'M_f/M':>7}"
    )
    print("-" * 124)

    for a in [0.70, 0.90, 0.99]:
        for frac in [0.50, 0.90, 0.98]:
            md = {}
            for mkey in ("220", "330", "221"):
                row = qmap[(a, frac, mkey)]
                md[mkey] = {"omega_R": row["omega_R_direct"], "omega_I": row["omega_I_direct"]}
            # Placeholder for unused 440
            md["440"] = {"omega_R": 1.0, "omega_I": 0.1}

            Q_220 = md["220"]["omega_R"] / (2.0 * md["220"]["omega_I"])
            if Q_220 <= Q_thorne:
                a_mim = brentq(lambda ap: float(Q_spl_220(ap)) - Q_220, 0.0, THORNE_A, xtol=1e-12)
            else:
                a_mim = THORNE_A
            M_mim = float(spl["220"]["wR"](a_mim)) / md["220"]["omega_R"]

            for det_name, w_df in [("ET-D", w_df_etd), ("CE", w_df_ce)]:
                for cfg_name, act_idx, amps in amp_configs:
                    h_sig = build_signal_fd(f, md, amps, phis, M_SEC, t0=0.0)
                    norm_sq = inner_prod(h_sig, h_sig, w_df)
                    res = compute_degeneracy_case(
                        h_sig, norm_sq, f, w_df, spl, act_idx,
                        a, a_mim, M_mim, md["220"]["omega_R"], md["220"]["omega_I"],
                    )
                    w20_r = w20_fmap.get((det_name, a, frac, cfg_name))
                    rec = {
                        "detector": det_name, "a": a, "ell_over_ell_max": frac,
                        "config": cfg_name,
                        "Q_220_direct": Q_220,
                        "d_ratio_330_220_vs_kerr_pct": (
                            (md["330"]["omega_R"] / md["220"]["omega_R"])
                            / (kerr["330"][f"{a}"]["omega_R"] / kerr["220"][f"{a}"]["omega_R"]) - 1.0
                        ) * 100.0,
                        "w20_snr_marg_3s": w20_r["snr_marg_3s"] if w20_r else None,
                        "w20_penalty": w20_r["penalty"] if w20_r else None,
                        **res,
                    }
                    results["records"].append(rec)

                    if cfg_name in ("Single (220)", "2-mode (220+330, A330=0.20)"):
                        w20_s = f"{w20_r['snr_marg_3s']:10.2f}" if (w20_r and math.isfinite(w20_r['snr_marg_3s'])) else "       N/A"
                        w20_p = f"{w20_r['penalty']:8.2f}x" if (w20_r and math.isfinite(w20_r['penalty'])) else "      N/A"
                        w21_s = f"{res['snr_marg_3s']:10.2f}" if math.isfinite(res['snr_marg_3s']) else "       inf"
                        w21_p = f"{res['penalty']:8.2f}x" if math.isfinite(res['penalty']) else "      inf"
                        rat = f"{res['snr_marg_3s']/w20_r['snr_marg_3s']:7.3f}x" if (w20_r and math.isfinite(w20_r['snr_marg_3s']) and math.isfinite(res['snr_marg_3s']) and w20_r['snr_marg_3s'] > 0) else "     N/A"
                        print(
                            f"{det_name:<5} {a:4.2f} {frac:5.2f} {cfg_name:<28} "
                            f"{res['snr_raw_3s']:10.2f} {w21_s} {w21_p} "
                            f"{w20_s} {w20_p} {rat} {res['best_a_f']:8.5f} {res['best_M_ratio']:7.4f}"
                        )

    print("\n--- Full Mode-by-Mode Ablation at a=0.70, ell/ell_max=0.98 (ET-D & CE) ---")
    for rec in results["records"]:
        if rec["a"] == 0.70 and rec["ell_over_ell_max"] == 0.98:
            s3m = f"{rec['snr_marg_3s']:9.2f}" if math.isfinite(rec["snr_marg_3s"]) else "      inf"
            pen = f"{rec['penalty']:8.2f}x" if math.isfinite(rec["penalty"]) else "     inf"
            w20_s = f"{rec['w20_snr_marg_3s']:.2f}" if (rec["w20_snr_marg_3s"] and math.isfinite(rec["w20_snr_marg_3s"])) else "N/A"
            print(f"  {rec['detector']:<4} {rec['config']:<44} SNR3_raw={rec['snr_raw_3s']:6.2f}  SNR3_marg={s3m}  pen={pen}  (W20={w20_s})")

    with open("w21_a8_fisher_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved w21_a8_fisher_results.json")


if __name__ == "__main__":
    main()
