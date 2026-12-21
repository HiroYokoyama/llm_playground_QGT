#!/usr/bin/env python3
"""
Wave 20 Agent 8: Comprehensive Statistical & SNR-Scaling Analysis.
Loads fb_8000.json, fb_12000.json, fb_16000.json (and res_8000.json diagnostic)
and fits SNR(N) ~ C * N^beta in the deep-bulk null-pure regime.
"""

import json
import math
import numpy as np
from scipy import stats


def load_fb(path):
    with open(path) as fp:
        return json.load(fp)


def main():
    files = [
        (8000, "fb_8000.json"),
        (12000, "fb_12000.json"),
        (16000, "fb_16000.json"),
    ]
    thresholds = ["600", "800", "1000"]
    data = {N: load_fb(p) for N, p in files}

    print("=" * 110)
    print("WAVE 20 AGENT 8: FULL-BULK 4D CAUSAL-DIAMOND BD4 RESULTS (eps=0.025, f=0.75, CRN-paired triplets)")
    print("=" * 110)

    hdr = (
        f"{'N':>6s} {'npast':>6s} {'M':>3s} {'<nbulk>':>7s} | "
        f"{'Mat t_P':>8s} {'Mat p_P':>10s} {'Mat t_W':>8s} | "
        f"{'Rad t_P':>8s} {'Rad p_P':>7s} {'Rad t_W':>8s} | "
        f"{'R_corr/R_true':>15s} {'sig_pair':>8s} {'SNR_1':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))

    # Store arrays for scaling fit per threshold
    fit_store = {thr: {"N": [], "sig_pair": [], "sig_pair_rad": [], "R_true": [], "M": [], "snr1": []} for thr in thresholds}

    for N, _ in files:
        for thr in thresholds:
            s = data[N]["summary"][thr]
            raw = data[N]["raw"][thr]
            mink = np.array(raw["mink"], dtype=np.float64)
            rad = np.array(raw["rad"], dtype=np.float64)
            mat = np.array(raw["mat"], dtype=np.float64)
            dm = mat - mink
            dr = rad - mink
            sig_pair = float(dm.std(ddof=1))
            sig_pair_rad = float(dr.std(ddof=1))
            rt = float(s["R_true_mean"])
            snr1 = rt / sig_pair
            fit_store[thr]["N"].append(N)
            fit_store[thr]["sig_pair"].append(sig_pair)
            fit_store[thr]["sig_pair_rad"].append(sig_pair_rad)
            fit_store[thr]["R_true"].append(rt)
            fit_store[thr]["M"].append(s["M"])
            fit_store[thr]["snr1"].append(snr1)

            print(
                f"{N:6d} {'>='+thr:>6s} {s['M']:3d} {s['mean_n_bulk_mat']:7.0f} | "
                f"{s['t_mat_paired']:+8.3f} {s['p_mat_paired']:10.3e} {s['t_mat_welch']:+8.3f} | "
                f"{s['t_rad_paired']:+8.3f} {s['p_rad_paired']:7.3f} {s['t_rad_welch']:+8.3f} | "
                f"{s['ratio_mat']:+6.3f}+/-{s['ratio_mat_se']:5.3f} {sig_pair:8.3f} {snr1:6.3f}"
            )

    print("\n" + "=" * 110)
    print("MEANS & RAW COMPONENT BREAKDOWN (FULL-BULK)")
    print("=" * 110)
    for N, _ in files:
        for thr in thresholds:
            s = data[N]["summary"][thr]
            print(
                f"N={N:5d}, npast>={thr:4s}: "
                f"<R_mink>={s['R_mink_mean']:+.4f}+/-{s['R_mink_se']:.4f}, "
                f"<R_rad>={s['R_rad_mean']:+.4f}+/-{s['R_rad_se']:.4f}, "
                f"<R_mat>={s['R_mat_mean']:+.4f}+/-{s['R_mat_se']:.4f}, "
                f"<R_true>={s['R_true_mean']:+.4f}, "
                f"R_corr_mat={s['R_corr_mat']:+.4f}+/-{s['R_corr_mat_se']:.4f}, "
                f"R_corr_rad={s['R_corr_rad']:+.4f}+/-{s['R_corr_rad_se']:.4f}"
            )

    print("\n" + "=" * 110)
    print("EMPIRICAL SNR SCALING FIT: SNR_1(N) = R_true / sigma_pair(N) ~ C * N^beta  (and SNR(M) = sqrt(M)*SNR_1)")
    print("=" * 110)
    for thr in thresholds:
        Ns = np.array(fit_store[thr]["N"], dtype=np.float64)
        snr1 = np.array(fit_store[thr]["snr1"], dtype=np.float64)
        sigs = np.array(fit_store[thr]["sig_pair"], dtype=np.float64)
        Ms = np.array(fit_store[thr]["M"], dtype=np.float64)

        # Log-log OLS fit: ln(SNR_1) = ln(C) + beta * ln(N)
        lnN = np.log(Ns)
        lnS = np.log(snr1)
        slope, intercept, r_val, p_val, std_err = stats.linregress(lnN, lnS)
        C = math.exp(intercept)
        beta = slope

        # Predicted SNR at M=80 for N=8000, 12000, 16000
        snr80 = math.sqrt(80.0) * snr1
        # Exact M_req for 5-sigma at each N
        m_req = np.ceil((5.0 / snr1) ** 2).astype(int)

        print(f"\nThreshold n_past >= {thr}:")
        print(f"  Empirical fit (single triplet): SNR_1(N) = {C:.4e} * N^({beta:+.3f} +/- {std_err:.3f}), R^2 = {r_val**2:.4f}, p = {p_val:.4f}")
        print(f"  Projected SNR at M=80:          SNR_80(N) = {math.sqrt(80.0)*C:.4e} * N^({beta:+.3f})")
        for n_i, sp_i, s1_i, s80_i, mr_i, m_i in zip(Ns, sigs, snr1, snr80, m_req, Ms):
            print(
                f"    N={int(n_i):5d} (M={int(m_i):2d}): sigma_pair={sp_i:.3f}, "
                f"SNR_1={s1_i:.3f}, SNR(M=80)={s80_i:.2f} sigma, M_req(5-sigma)={mr_i}"
            )
        if beta > 0.05:
            # Solve sqrt(80) * C * N^beta = 5.0 => N_req = (5 / (sqrt(80)*C))^(1/beta)
            n_req_80 = (5.0 / (math.sqrt(80.0) * C)) ** (1.0 / beta)
            n_req_140 = (5.0 / (math.sqrt(140.0) * C)) ** (1.0 / beta)
            print(f"  ==> Extrapolated N_req for 5.0 sigma at M=80:  N_req = {n_req_80:,.0f}")
            print(f"  ==> Extrapolated N_req for 5.0 sigma at M=140: N_req = {n_req_140:,.0f}")
        else:
            print(f"  ==> WARNING: Fitted beta = {beta:+.3f} is flat/negative over this small-M (12/6/5) sample; cannot robustly extrapolate N_req from power law alone.")

    # Inverse-variance pooled R_corr/R_true across ALL full-bulk N at each threshold
    print("\n" + "=" * 110)
    print("INVERSE-VARIANCE POOLED ESTIMATES ACROSS N in {8000, 12000, 16000} (M_total = 23 triplets)")
    print("=" * 110)
    for thr in thresholds:
        ratios, vars_r = [], []
        t_rad_list = []
        for N, _ in files:
            s = data[N]["summary"][thr]
            ratios.append(s["ratio_mat"])
            vars_r.append(s["ratio_mat_se"] ** 2)
            t_rad_list.append((s["t_rad_paired"], s["M"]))
        w = 1.0 / np.array(vars_r)
        r_pool = float(np.sum(w * np.array(ratios)) / np.sum(w))
        se_pool = float(1.0 / math.sqrt(np.sum(w)))
        # Stouffer Z for Radiation null purity across N
        z_rad_stouffer = float(sum(t for t, _ in t_rad_list) / math.sqrt(len(t_rad_list)))
        p_rad_stouffer = float(2.0 * (1.0 - stats.norm.cdf(abs(z_rad_stouffer))))
        print(
            f"  n_past>={thr:4s}: pooled R_corr/R_true = {r_pool:+.3f} +/- {se_pool:.3f} "
            f"(z from 1.0 = {(r_pool-1.0)/se_pool:+.2f} sigma) | "
            f"Stouffer Rad-Mink Z = {z_rad_stouffer:+.3f} (p = {p_rad_stouffer:.3f})"
        )

    # Report res_8000.json sparse-subsample diagnostic separately
    try:
        r8 = load_fb("res_8000.json")
        print("\n" + "=" * 110)
        print("SPARSE-SUBSAMPLE DIAGNOSTIC (res_8000.json: N=8000, M=60, max_eval=12 [4 pts/bin])")
        print("=" * 110)
        for thr in thresholds:
            s = r8["summary"]["8000"][thr]
            print(
                f"  N= 8000, n_past>={thr:4s} (M={s['M']:2d}): "
                f"Mat-Mink t_P={s['t_mat_paired']:+.3f} (p={s['p_mat_paired']:.3e}), "
                f"Rad-Mink t_P={s['t_rad_paired']:+.3f} (p={s['p_rad_paired']:.3f}), "
                f"R_corr/R_true={s['ratio_mat']:+.3f}+/-{s['ratio_mat_se']:.3f}, "
                f"SE(R_corr_mat)={s['R_corr_mat_se']:.3f}"
            )
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
