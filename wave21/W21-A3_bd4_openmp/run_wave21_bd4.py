"""
Wave 21 Agent 3: C-Compiled High-M Deep-Bulk Matter-FLRW BD4 5-Sigma Proof
with Exact Radiation-FLRW Null Purity.

Self-contained exact conformal-FLRW 4D causal diamond CRN simulation:
  - Minkowski:      a(eta) = 1,              R_true(eta) = 0
  - Radiation-FLRW: a(eta) = eta / eta_c,    R_true(eta) = 0  (exact!)
  - Matter-FLRW:    a(eta) = (eta/eta_c)^2,  R_true(eta) = 12 * eta_c^4 / eta^6 > 0

Parameters:
  - Diamond conformal time: eta in [1.0, 3.0], eta_c = 2.0, H = 1.0
  - Spatial boundary: r <= H - |eta - eta_c|
  - BD4 smearing: eps = 0.025, n_cut = 800 (early exit on popcount(P[i] & F[j]) > n_cut)
  - Zero subsampling cap: ALL deep-bulk elements with n_past >= {600, 800, 1000} evaluated.
"""

import argparse
import ctypes
import json
import os
import time
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(SCRIPT_DIR, "libbd4.so")

lib = ctypes.CDLL(LIB_PATH)
lib.run_single_bd4.argtypes = [
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
]


def make_cdf(eta_min, eta_max, p, n_grid=20001):
    eta_c = 0.5 * (eta_min + eta_max)
    H = 0.5 * (eta_max - eta_min)
    etas = np.linspace(eta_min, eta_max, n_grid)
    a = (etas / eta_c) ** p
    r_max = np.maximum(0.0, H - np.abs(etas - eta_c))
    dV = (a ** 4) * (4.0 * np.pi / 3.0) * (r_max ** 3)
    cum = cumulative_trapezoid(dV, etas, initial=0.0)
    V_tot = float(cum[-1])
    cdf = cum / V_tot
    return etas, cdf, V_tot, eta_c, H


def sample_from_crn(u, w, nx, ny, nz, etas, cdf, eta_c, H):
    eta = np.interp(u, cdf, etas)
    r_max = np.maximum(0.0, H - np.abs(eta - eta_c))
    r = r_max * (w ** (1.0 / 3.0))
    x = r * nx
    y = r * ny
    z = r * nz
    order = np.argsort(eta)
    return (
        np.ascontiguousarray(eta[order], dtype=np.float64),
        np.ascontiguousarray(x[order], dtype=np.float64),
        np.ascontiguousarray(y[order], dtype=np.float64),
        np.ascontiguousarray(z[order], dtype=np.float64),
    )


def summarize_cut(r_mink, r_rad, r_mat, r_true, cnt_mink, cnt_rad, cnt_mat, cut):
    M = len(r_mink)
    d_mat = r_mat - r_mink
    d_rad = r_rad - r_mink
    rt_mean = float(np.mean(r_true))
    rt_se = float(np.std(r_true, ddof=1) / np.sqrt(M))

    def stats_pair(a, b, diff):
        mean_d = float(np.mean(diff))
        sd_d = float(np.std(diff, ddof=1))
        se_d = sd_d / np.sqrt(M)
        t_pair = mean_d / se_d
        p_pair_2s = float(2.0 * stats.t.sf(abs(t_pair), df=M - 1))
        p_pair_1s = float(stats.t.sf(t_pair, df=M - 1))
        # Welch two-sample t-test (unpaired comparison for completeness)
        w_res = stats.ttest_ind(a, b, equal_var=False)
        t_welch = float(w_res.statistic)
        p_welch_2s = float(w_res.pvalue)
        # Pearson correlation between paired realizations
        corr = float(np.corrcoef(a, b)[0, 1])
        return {
            "mean_diff": mean_d,
            "sd_diff": sd_d,
            "se_diff": se_d,
            "snr_1": mean_d / sd_d,
            "t_paired": t_pair,
            "p_paired_2s": p_pair_2s,
            "p_paired_1s": p_pair_1s,
            "t_welch": t_welch,
            "p_welch_2s": p_welch_2s,
            "crn_corr": corr,
        }

    s_mat = stats_pair(r_mat, r_mink, d_mat)
    s_rad = stats_pair(r_rad, r_mink, d_rad)
    ratio = s_mat["mean_diff"] / rt_mean
    ratio_se = s_mat["se_diff"] / rt_mean

    return {
        "n_past_min": cut,
        "M": M,
        "avg_pts_mink": float(np.mean(cnt_mink)),
        "avg_pts_rad": float(np.mean(cnt_rad)),
        "avg_pts_mat": float(np.mean(cnt_mat)),
        "mean_R_mink": float(np.mean(r_mink)),
        "se_R_mink": float(np.std(r_mink, ddof=1) / np.sqrt(M)),
        "mean_R_rad": float(np.mean(r_rad)),
        "se_R_rad": float(np.std(r_rad, ddof=1) / np.sqrt(M)),
        "mean_R_mat": float(np.mean(r_mat)),
        "se_R_mat": float(np.std(r_mat, ddof=1) / np.sqrt(M)),
        "mean_R_true_mat": rt_mean,
        "se_R_true_mat": rt_se,
        "R_corr_over_R_true": ratio,
        "R_corr_over_R_true_se": ratio_se,
        "matter_vs_mink": s_mat,
        "rad_vs_mink": s_rad,
    }


def run_ensemble(N, M, eps=0.025, n_cut=800, eta_min=1.0, eta_max=3.0, seed=20261221):
    cuts = [600, 800, 1000]
    min_cut = min(cuts)

    e0, c0, V0, ec, H = make_cdf(eta_min, eta_max, p=0)
    e1, c1, V1, _, _ = make_cdf(eta_min, eta_max, p=1)
    e2, c2, V2, _, _ = make_cdf(eta_min, eta_max, p=2)

    W = (N + 63) // 64
    P = np.zeros(N * W, dtype=np.uint64)
    F = np.zeros(N * W, dtype=np.uint64)
    npast = np.zeros(N, dtype=np.int32)
    Rhat = np.zeros(N, dtype=np.float64)

    rng = np.random.default_rng(seed)

    raw = {
        c: {
            "mink": np.empty(M),
            "rad": np.empty(M),
            "mat": np.empty(M),
            "rtrue": np.empty(M),
            "cnt_mink": np.empty(M, dtype=np.int32),
            "cnt_rad": np.empty(M, dtype=np.int32),
            "cnt_mat": np.empty(M, dtype=np.int32),
        }
        for c in cuts
    }

    t0 = time.perf_counter()
    for m_idx in range(M):
        u = rng.random(N)
        w = rng.random(N)
        ct = rng.uniform(-1.0, 1.0, N)
        st = np.sqrt(1.0 - ct * ct)
        ph = rng.uniform(0.0, 2.0 * np.pi, N)
        nx, ny, nz = st * np.cos(ph), st * np.sin(ph), ct

        for name, (ee, cc, VV) in [("mink", (e0, c0, V0)), ("rad", (e1, c1, V1)), ("mat", (e2, c2, V2))]:
            e, xx, yy, zz = sample_from_crn(u, w, nx, ny, nz, ee, cc, ec, H)
            lib.run_single_bd4(N, e, xx, yy, zz, N / VV, eps, n_cut, min_cut, P, F, npast, Rhat)
            for c in cuts:
                mask = npast >= c
                cnt = int(mask.sum())
                raw[c][f"cnt_{name}"][m_idx] = cnt
                raw[c][name][m_idx] = float(np.mean(Rhat[mask])) if cnt > 0 else np.nan
                if name == "mat":
                    rt = 12.0 * (ec ** 4) / (e[mask] ** 6)
                    raw[c]["rtrue"][m_idx] = float(np.mean(rt)) if cnt > 0 else np.nan

        if (m_idx + 1) % 50 == 0 or (m_idx + 1) == M:
            el = time.perf_counter() - t0
            print(f"[N={N}] {m_idx+1}/{M} triplets done in {el:.1f}s ({el/(m_idx+1):.3f} s/triplet)", flush=True)

    wall_s = time.perf_counter() - t0

    # Save per-triplet CSV
    csv_path = os.path.join(SCRIPT_DIR, f"wave21_bd4_N{N}_M{M}_raw.csv")
    header_cols = ["triplet"]
    cols = [np.arange(M)]
    for c in cuts:
        for k in ["mink", "rad", "mat", "rtrue", "cnt_mink", "cnt_rad", "cnt_mat"]:
            header_cols.append(f"c{c}_{k}")
            cols.append(raw[c][k])
    np.savetxt(
        csv_path,
        np.column_stack(cols),
        delimiter=",",
        header=",".join(header_cols),
        comments="",
        fmt="%.8f",
    )

    summaries = []
    for c in cuts:
        s = summarize_cut(
            raw[c]["mink"],
            raw[c]["rad"],
            raw[c]["mat"],
            raw[c]["rtrue"],
            raw[c]["cnt_mink"],
            raw[c]["cnt_rad"],
            raw[c]["cnt_mat"],
            c,
        )
        summaries.append(s)

    out = {
        "N": N,
        "M": M,
        "eps": eps,
        "n_cut": n_cut,
        "eta_min": eta_min,
        "eta_max": eta_max,
        "eta_c": ec,
        "H": H,
        "seed": seed,
        "V_mink": V0,
        "V_rad": V1,
        "V_mat": V2,
        "wall_time_s": wall_s,
        "s_per_triplet": wall_s / M,
        "raw_csv": csv_path,
        "results": summaries,
    }
    json_path = os.path.join(SCRIPT_DIR, f"wave21_bd4_N{N}_M{M}_summary.json")
    with open(json_path, "w") as fp:
        json.dump(out, fp, indent=2)

    print(f"\n=== SUMMARY N={N}, M={M}, eps={eps}, n_cut={n_cut}, wall={wall_s:.1f}s ({wall_s/M:.3f}s/triplet) ===")
    for s in summaries:
        c = s["n_past_min"]
        sm = s["matter_vs_mink"]
        sr = s["rad_vs_mink"]
        print(f"n_past >= {c:4d} | avg_pts(Mink/Rad/Mat)={s['avg_pts_mink']:.0f}/{s['avg_pts_rad']:.0f}/{s['avg_pts_mat']:.0f} | <R_true_M>={s['mean_R_true_mat']:.4f}")
        print(f"  Raw R_hat: Mink={s['mean_R_mink']:+.4f}+/-{s['se_R_mink']:.4f}, Rad={s['mean_R_rad']:+.4f}+/-{s['se_R_rad']:.4f}, Mat={s['mean_R_mat']:+.4f}+/-{s['se_R_mat']:.4f}")
        print(f"  Mat-Mink : {sm['mean_diff']:+.4f}+/-{sm['se_diff']:.4f} | R_corr/R_true={s['R_corr_over_R_true']:+.4f}+/-{s['R_corr_over_R_true_se']:.4f} | t_pair={sm['t_paired']:+.3f} (p2s={sm['p_paired_2s']:.3e}) | t_welch={sm['t_welch']:+.3f} (p2s={sm['p_welch_2s']:.3e}) | corr={sm['crn_corr']:+.3f}")
        print(f"  Rad-Mink : {sr['mean_diff']:+.4f}+/-{sr['se_diff']:.4f} | t_pair={sr['t_paired']:+.3f} (p2s={sr['p_paired_2s']:.4f}) | t_welch={sr['t_welch']:+.3f} (p2s={sr['p_welch_2s']:.4f}) | corr={sr['crn_corr']:+.3f}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=8000)
    parser.add_argument("--M", type=int, default=300)
    parser.add_argument("--eps", type=float, default=0.025)
    parser.add_argument("--n_cut", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    run_ensemble(args.N, args.M, eps=args.eps, n_cut=args.n_cut, seed=args.seed)


if __name__ == "__main__":
    main()
