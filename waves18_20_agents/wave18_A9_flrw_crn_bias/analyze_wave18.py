import json
import numpy as np
from scipy import stats

def load_npz(path):
    d = np.load(path)
    out = {}
    for k in d.files:
        nm, field = k.split("_", 1)
        out.setdefault(nm, {})[field] = d[k]
    return out

def concat_npzs(paths):
    parts = [load_npz(p) for p in paths]
    out = {}
    for nm in ["Mink", "Rad", "Mat"]:
        out[nm] = {}
        for field in parts[0][nm].keys():
            out[nm][field] = np.concatenate([p[nm][field] for p in parts])
    return out

def analyze_dataset(label, arrays, N, f):
    print(f"\n========================================================================")
    print(f"{label}  (N={N}, f={f}, eps=0.025, th=400)")
    print(f"========================================================================")
    summary = {"label": label, "N": N, "f": f}
    for key, rt_key, klabel in [
        ("r_unif", "rt_unif", "UNIFORM BULK (n_past >= 400)"),
        ("r_depth", "rt_depth", "DEPTH-WEIGHTED (n_past^0.5)"),
        ("r_deep", "rt_deep", "DEEP BULK (n_past >= 800)"),
    ]:
        mk = arrays["Mink"][key]
        rd = arrays["Rad"][key]
        mt = arrays["Mat"][key]
        valid = np.isfinite(mk) & np.isfinite(rd) & np.isfinite(mt)
        mk, rd, mt = mk[valid], rd[valid], mt[valid]
        rt = float(np.nanmean(arrays["Mat"][rt_key][valid]))
        M = len(mt)

        m_mk, sd_mk = float(np.mean(mk)), float(np.std(mk, ddof=1))
        m_rd, sd_rd = float(np.mean(rd)), float(np.std(rd, ddof=1))
        m_mt, sd_mt = float(np.mean(mt)), float(np.std(mt, ddof=1))
        se_mk, se_rd, se_mt = sd_mk / np.sqrt(M), sd_rd / np.sqrt(M), sd_mt / np.sqrt(M)

        # Bias-corrected estimators
        r_corr = m_mt - m_mk
        se_corr_w = float(np.sqrt(se_mt**2 + se_mk**2))
        diff_mmk = mt - mk
        se_corr_p = float(np.std(diff_mmk, ddof=1) / np.sqrt(M))

        r_corr_r = m_mt - m_rd
        ratio_raw = m_mt / rt
        ratio_corr = r_corr / rt
        se_ratio_raw = se_mt / rt
        se_ratio_corr_w = se_corr_w / rt
        se_ratio_corr_p = se_corr_p / rt

        # Welch t-tests
        tw_mmk, pw_mmk = stats.ttest_ind(mt, mk, equal_var=False)
        tw_mr, pw_mr = stats.ttest_ind(mt, rd, equal_var=False)
        tw_rmk, pw_rmk = stats.ttest_ind(rd, mk, equal_var=False)

        # Paired CRN t-tests
        tp_mmk, pp_mmk = stats.ttest_rel(mt, mk)
        tp_mr, pp_mr = stats.ttest_rel(mt, rd)
        tp_rmk, pp_rmk = stats.ttest_rel(rd, mk)
        r_mmk = float(np.corrcoef(mt, mk)[0, 1])
        r_mr = float(np.corrcoef(mt, rd)[0, 1])
        r_rmk = float(np.corrcoef(rd, mk)[0, 1])

        # Antithetic pair-mean analysis (consecutive pairs are antithetic)
        n_p = M // 2
        pair_means = 0.5 * (diff_mmk[0:2*n_p:2] + diff_mmk[1:2*n_p:2])
        var_unp_pair = float(np.var(diff_mmk[:2*n_p], ddof=1) / 2.0)
        var_anti_pair = float(np.var(pair_means, ddof=1))
        vrf_anti = var_unp_pair / var_anti_pair if var_anti_pair > 0 else np.nan
        t_anti, p_anti = stats.ttest_1samp(pair_means, 0.0)

        # Required M for 5-sigma at this N
        M_req_w = float(M * (5.0 / tw_mmk) ** 2) if tw_mmk > 0 else np.inf
        M_req_p = float(M * (5.0 / tp_mmk) ** 2) if tp_mmk > 0 else np.inf
        M_req_anti = float(M * (5.0 / t_anti) ** 2) if t_anti > 0 else np.inf

        # 5-sigma N_req scaling at M=40 assuming SNR ~ sqrt(N_bulk) ~ N^0.5 (conservative) and empirical
        # Also note standard BD scaling: at fixed eps, SNR_1(N) scales with sqrt(n_bulk)
        n_bulk_mt = float(np.mean(arrays["Mat"]["n_bulk"][valid]))
        n_deep_mt = float(np.mean(arrays["Mat"]["n_deep"][valid]))

        # Relative bias reduction vs raw
        bias_raw = abs(ratio_raw - 1.0)
        bias_corr = abs(ratio_corr - 1.0)

        print(f"\n[{klabel}]  M={M} | <n_bulk>_Mat={n_bulk_mt:.0f}, <n_deep>_Mat={n_deep_mt:.0f}")
        print(f"  <R_BD> Mink : {m_mk:+.3f} ± {se_mk:.3f} (sd={sd_mk:.3f})")
        print(f"  <R_BD> Rad  : {m_rd:+.3f} ± {se_rd:.3f} (sd={sd_rd:.3f})")
        print(f"  <R_BD> Mat  : {m_mt:+.3f} ± {se_mt:.3f} (sd={sd_mt:.3f}) | <R_true>={rt:.3f}")
        print(f"  Raw  ratio Mat/R_true : {ratio_raw:+.3f} ± {se_ratio_raw:.3f}  (|err|={bias_raw:.3f})")
        print(f"  Corr Mat-Mink         : {r_corr:+.3f} ± {se_corr_w:.3f} (Welch) / ± {se_corr_p:.3f} (CRN)")
        print(f"  Corr ratio/R_true     : {ratio_corr:+.3f} ± {se_ratio_corr_w:.3f} (Welch) / ± {se_ratio_corr_p:.3f} (CRN)  (|err|={bias_corr:.3f})")
        print(f"  Welch  : M-Mk t={tw_mmk:+.3f} (p={pw_mmk:.4g}) | M-R t={tw_mr:+.3f} (p={pw_mr:.4g}) | R-Mk t={tw_rmk:+.3f} (p={pw_rmk:.4g})")
        print(f"  Paired : M-Mk t={tp_mmk:+.3f} (p={pp_mmk:.4g}, r={r_mmk:+.3f}) | M-R t={tp_mr:+.3f} (p={pp_mr:.4g}, r={r_mr:+.3f}) | R-Mk t={tp_rmk:+.3f} (p={pp_rmk:.4g}, r={r_rmk:+.3f})")
        print(f"  Anti   : VRF={vrf_anti:.3f}x | 1-samp t={t_anti:+.3f} (p={p_anti:.4g})")
        print(f"  M_req (5-sigma at N={N}): Welch={M_req_w:.1f} | Paired={M_req_p:.1f} | Anti+CRN={M_req_anti:.1f}")

        summary[key] = {
            "M": M, "n_bulk_mt": n_bulk_mt, "n_deep_mt": n_deep_mt,
            "m_mk": m_mk, "se_mk": se_mk, "sd_mk": sd_mk,
            "m_rd": m_rd, "se_rd": se_rd, "sd_rd": sd_rd,
            "m_mt": m_mt, "se_mt": se_mt, "sd_mt": sd_mt,
            "rt": rt,
            "r_corr": r_corr, "se_corr_w": se_corr_w, "se_corr_p": se_corr_p,
            "ratio_raw": ratio_raw, "se_ratio_raw": se_ratio_raw,
            "ratio_corr": ratio_corr, "se_ratio_corr_w": se_ratio_corr_w, "se_ratio_corr_p": se_ratio_corr_p,
            "tw_mmk": float(tw_mmk), "pw_mmk": float(pw_mmk),
            "tw_mr": float(tw_mr), "pw_mr": float(pw_mr),
            "tw_rmk": float(tw_rmk), "pw_rmk": float(pw_rmk),
            "tp_mmk": float(tp_mmk), "pp_mmk": float(pp_mmk),
            "tp_mr": float(tp_mr), "pp_mr": float(pp_mr),
            "tp_rmk": float(tp_rmk), "pp_rmk": float(pp_rmk),
            "r_mmk": r_mmk, "r_mr": r_mr, "r_rmk": r_rmk,
            "vrf_anti": vrf_anti, "t_anti": float(t_anti), "p_anti": float(p_anti),
            "M_req_w": M_req_w, "M_req_p": M_req_p, "M_req_anti": M_req_anti,
        }
    return summary

if __name__ == "__main__":
    d6_075 = load_npz("wave18_N6000_M40_f075.npz")
    d6_080 = load_npz("wave18_N6000_M40_f080.npz")
    d8_all = concat_npzs([
        "wave18_N8000_b1.npz",
        "wave18_N8000_b2.npz",
        "wave18_N8000_b3.npz",
        "wave18_N8000_b4.npz",
    ])
    d10_b1 = load_npz("wave18_N10000_b1.npz")

    s6_075 = analyze_dataset("N=6000, M=40, f=0.75", d6_075, 6000, 0.75)
    s6_080 = analyze_dataset("N=6000, M=40, f=0.80", d6_080, 6000, 0.80)
    s8_all = analyze_dataset("N=8000, M=80, f=0.75 (POOLED b1-b4)", d8_all, 8000, 0.75)
    s10_b1 = analyze_dataset("N=10000, M=20, f=0.75", d10_b1, 10000, 0.75)

    # Check N-scaling of per-trial SNR (t / sqrt(M)) at f=0.75 across N=6000, 8000, 10000
    print("\n========================================================================")
    print("SCALING ANALYSIS & UPDATED 5-SIGMA N_req (f=0.75, eps=0.025, th=400)")
    print("========================================================================")
    for key, klabel in [("r_unif", "UNIFORM BULK"), ("r_depth", "DEPTH-WEIGHTED"), ("r_deep", "DEEP BULK")]:
        print(f"\n--- {klabel} ---")
        rows = [
            (6000, s6_075[key]),
            (8000, s8_all[key]),
            (10000, s10_b1[key]),
        ]
        Ns = np.array([r[0] for r in rows], dtype=np.float64)
        for N_val, s in rows:
            snr1_w = s["tw_mmk"] / np.sqrt(s["M"])
            snr1_p = s["tp_mmk"] / np.sqrt(s["M"])
            nreq_m40_w = N_val * ((5.0 / (snr1_w * np.sqrt(40.0))) ** 2)
            nreq_m40_p = N_val * ((5.0 / (snr1_p * np.sqrt(40.0))) ** 2)
            print(f"  N={N_val:5d}, M={s['M']:2d}: SNR1_W={snr1_w:.3f}, SNR1_P={snr1_p:.3f} | "
                  f"M=40 N_req(alpha=0.5): W={nreq_m40_w:,.0f}, P={nreq_m40_p:,.0f}")
        # Log-log slope of SNR1 vs N (empirical power law)
        snr1_w_arr = np.array([r[1]["tw_mmk"] / np.sqrt(r[1]["M"]) for r in rows])
        snr1_p_arr = np.array([r[1]["tp_mmk"] / np.sqrt(r[1]["M"]) for r in rows])
        slope_w, int_w = np.polyfit(np.log(Ns), np.log(snr1_w_arr), 1)
        slope_p, int_p = np.polyfit(np.log(Ns), np.log(snr1_p_arr), 1)
        print(f"  Empirical log-log slope d(log SNR1)/d(log N): Welch={slope_w:+.2f}, Paired={slope_p:+.2f}")
        # Check pooled single-realization combined significance? (Just report inverse-variance meta t across independent N)
        # Note: N=6000 (M=40), N=8000 (M=80), N=10000 (M=20) are 140 INDEPENDENT matched triplets!
        z_w = sum(r[1]["tw_mmk"] for r in rows) / np.sqrt(len(rows))
        z_p = sum(r[1]["tp_mmk"] for r in rows) / np.sqrt(len(rows))
        print(f"  Stouffer combined Z across (6k,8k,10k) [140 indep triplets]: Welch Z={z_w:+.3f} (p={2*stats.norm.sf(abs(z_w)):.3e}), Paired Z={z_p:+.3f} (p={2*stats.norm.sf(abs(z_p)):.3e})")

    # Save complete summary JSON
    out_all = {"N6000_f075": s6_075, "N6000_f080": s6_080, "N8000_M80_f075": s8_all, "N10000_M20_f075": s10_b1}
    with open("wave18_summary_all.json", "w") as fp:
        json.dump(out_all, fp, indent=2)
    print("\nSaved wave18_summary_all.json")
