#!/usr/bin/env python3
"""
Wave 20 Agent 8: Deep-Bulk Matter-FLRW BD4 Curvature Scaling to 5-Sigma
with Exact Radiation Null Purity.

Pure local Python (numpy / scipy) only. Zero network calls.
Implements vectorized 4D causal-diamond BD4 (epsilon=0.025, f=0.75) simulator
with Common Random Numbers (CRN) pairing across (Minkowski, Matter-FLRW, Radiation-FLRW).
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats


# Global precomputed lookup table & conformal-time inverse-CDF grids (populated per worker)
_EPS = 0.025
_F_PARAM = 0.75
_N_CUT = 800
_F4_LUT = None
_CDF_GRIDS = None


def build_f4_lut(eps: float = _EPS, n_cut: int = _N_CUT) -> np.ndarray:
    """Exact 4D Benincasa-Dowker-Glaser smearing kernel f_4(n, eps)."""
    om = 1.0 - eps
    r = eps / om
    k = np.arange(n_cut + 1, dtype=np.float64)
    return (om ** k) * (
        1.0
        - 9.0 * r * k
        + 8.0 * (r ** 2) * k * (k - 1.0)
        - (4.0 / 3.0) * (r ** 3) * k * (k - 1.0) * (k - 2.0)
    )


def build_cdf_grids(f: float = _F_PARAM, G: int = 8192) -> dict:
    """Precompute exact inverse-CDF tables for eta in [0, 2] (center eta_c = 1.0)."""
    eta_grid = np.linspace(0.0, 2.0, G, dtype=np.float64)
    r_max_grid = np.minimum(eta_grid, 2.0 - eta_grid)
    s = eta_grid - 1.0

    scales = {
        "mink": np.ones_like(eta_grid),
        # Radiation-FLRW: a(eta) = 1 + f*(eta-1), a'' = 0 => R = 0 identically
        "rad": 1.0 + f * s,
        # Matter-FLRW: a(eta) = (1 + (f/2)*(eta-1))^2, a'' = f^2/2 => R = 3 f^2 / a^3
        "mat": (1.0 + 0.5 * f * s) ** 2,
    }
    grids = {}
    for name, a in scales.items():
        if np.any(a <= 0.0):
            raise ValueError(f"Non-positive scale factor for {name} with f={f}")
        w = (a ** 4) * (r_max_grid ** 3)
        cdf = np.zeros(G, dtype=np.float64)
        cdf[1:] = np.cumsum(0.5 * (w[:-1] + w[1:]) * (eta_grid[1:] - eta_grid[:-1]))
        v_phys = (4.0 * np.pi / 3.0) * cdf[-1]
        cdf /= cdf[-1]
        grids[name] = (eta_grid, cdf, v_phys)
    return grids


def _init_worker(eps: float, f: float, n_cut: int):
    global _EPS, _F_PARAM, _N_CUT, _F4_LUT, _CDF_GRIDS
    _EPS = eps
    _F_PARAM = f
    _N_CUT = n_cut
    _F4_LUT = build_f4_lut(eps, n_cut)
    _CDF_GRIDS = build_cdf_grids(f)


def sample_diamond_from_u(
    u_t: np.ndarray,
    u_r: np.ndarray,
    cos_th: np.ndarray,
    phi: np.ndarray,
    spacetime: str,
):
    """Map CRN uniform draws onto a 4D causal diamond in conformal coordinates."""
    eta_grid, cdf, v_phys = _CDF_GRIDS[spacetime]
    eta = np.interp(u_t, cdf, eta_grid)
    r_max = np.minimum(eta, 2.0 - eta)
    r = r_max * (u_r ** (1.0 / 3.0))
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th

    order = np.argsort(eta)
    return (
        eta[order].astype(np.float32),
        x[order].astype(np.float32),
        y[order].astype(np.float32),
        z[order].astype(np.float32),
        v_phys,
    )


def true_ricci_scalar(eta: np.ndarray, spacetime: str, f: float) -> np.ndarray:
    if spacetime == "mat":
        a_sqrt = 1.0 + 0.5 * f * (eta.astype(np.float64) - 1.0)
        return (3.0 * f * f) / (a_sqrt ** 6)
    return np.zeros_like(eta, dtype=np.float64)


def eval_bd4_bulk_points(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    v_phys: float,
    spacetime: str,
    n_past_thresholds: tuple,
    max_eval_per_diamond: int,
    cand_rng: np.random.Generator,
):
    """
    Evaluate exact 4D BD4 scalar curvature on a stratified deep-bulk sample.
    Returns per-threshold mean R_BD4, mean R_true, and counts of evaluated bulk points.
    """
    N = len(t)
    rho = N / v_phys
    ell = rho ** (-0.25)
    pref = (8.0 / math.sqrt(6.0)) * math.sqrt(_EPS) / (ell * ell)
    n_min_all = min(n_past_thresholds)

    # Candidates in upper conformal half where deep bulk points live
    # For Minkowski/Rad/Mat, points with eta >= 1.02 cover essentially all n_past >= 600.
    # For exactness across all three spacetimes, scan eta >= 0.90 in chunks.
    cand_mask = t >= 0.98
    cand_idx_all = np.where(cand_mask)[0]
    if len(cand_idx_all) == 0:
        return None
    if len(cand_idx_all) > 360:
        sel_pool = cand_rng.choice(len(cand_idx_all), size=360, replace=False)
        cand_idx = np.sort(cand_idx_all[sel_pool])
    else:
        cand_idx = cand_idx_all

    # Compute exact n_past for candidate pool using chunked vectorized comparisons
    npast_cand = np.zeros(len(cand_idx), dtype=np.int32)
    ch = 180
    for i0 in range(0, len(cand_idx), ch):
        i1 = min(i0 + ch, len(cand_idx))
        c = cand_idx[i0:i1]
        c_max = int(c[-1]) + 1
        dt = t[c, None] - t[None, :c_max]
        dx = x[c, None] - x[None, :c_max]
        dy = y[c, None] - y[None, :c_max]
        dz = z[c, None] - z[None, :c_max]
        npast_cand[i0:i1] = (
            (dt > 0.0) & (dt * dt > dx * dx + dy * dy + dz * dz)
        ).sum(axis=1)

    # Draw a stratified sample from each disjoint n_past bin so every threshold
    # has ample, unbiased coverage without evaluating thousands of redundant points.
    bins = [
        (600, 800),
        (800, 1000),
        (1000, 10**9),
    ]
    n_per_bin = max(8, max_eval_per_diamond // len(bins))
    chosen_list = []
    chosen_npast = []
    bin_weights = []  # true population fraction in each bin for exact reweighting!
    total_eligible = int((npast_cand >= n_min_all).sum())
    if total_eligible == 0:
        return None

    for lo, hi in bins:
        in_bin = np.where((npast_cand >= lo) & (npast_cand < hi))[0]
        if len(in_bin) == 0:
            continue
        k = min(n_per_bin, len(in_bin))
        sel = cand_rng.choice(in_bin, size=k, replace=False)
        chosen_list.append(cand_idx[sel])
        chosen_npast.append(npast_cand[sel])
        # Each sampled point represents (len(in_bin) / k) points in the diamond
        bin_weights.append(np.full(k, len(in_bin) / k, dtype=np.float64))

    eval_idx = np.concatenate(chosen_list)
    eval_npast = np.concatenate(chosen_npast)
    eval_w = np.concatenate(bin_weights)

    # Compute exact BD4 for each chosen bulk point using zero-approx past-cone submatrix
    R_vals = np.empty(len(eval_idx), dtype=np.float64)
    R_true_vals = true_ricci_scalar(t[eval_idx], spacetime, _F_PARAM)
    f4_lut = _F4_LUT
    n_cut = _N_CUT
    eps = _EPS

    sub_ch = 256
    for idx_e, j in enumerate(eval_idx):
        dt = t[j] - t[:j]
        dx = x[j] - x[:j]
        dy = y[j] - y[:j]
        dz = z[j] - z[:j]
        past = np.where(dt * dt > dx * dx + dy * dy + dz * dz)[0]
        m = len(past)
        pt = t[past]
        px = x[past]
        py = y[past]
        pz = z[past]
        counts = np.zeros(m, dtype=np.int32)
        for a0 in range(0, m, sub_ch):
            a1 = min(a0 + sub_ch, m)
            # Only z with index > y (since past is sorted by t ascending) can be in future of y
            dtm = pt[None, a0:] - pt[a0:a1, None]
            dxm = px[None, a0:] - px[a0:a1, None]
            dym = py[None, a0:] - py[a0:a1, None]
            dzm = pz[None, a0:] - pz[a0:a1, None]
            counts[a0:a1] = (
                (dtm > 0.0) & (dtm * dtm > dxm * dxm + dym * dym + dzm * dzm)
            ).sum(axis=1)
        valid = counts <= n_cut
        R_vals[idx_e] = pref * (1.0 - eps * f4_lut[counts[valid]].sum())

    # Aggregate with exact stratified weights for each n_past_min threshold
    out = {}
    for thr in n_past_thresholds:
        mask = eval_npast >= thr
        if mask.sum() == 0:
            out[thr] = (np.nan, np.nan, 0)
        else:
            w = eval_w[mask]
            w_sum = w.sum()
            mean_r = float((w * R_vals[mask]).sum() / w_sum)
            mean_rt = float((w * R_true_vals[mask]).sum() / w_sum)
            out[thr] = (mean_r, mean_rt, int(mask.sum()))
    return out


def run_one_triplet(args):
    """Run a single CRN-paired triplet (mink, rad, mat) for given (N, seed)."""
    N, seed, n_past_thresholds, max_eval = args
    rng = np.random.default_rng(seed)
    # Common Random Numbers shared identically across Minkowski, Radiation-FLRW, Matter-FLRW
    u_t = rng.random(N)
    u_r = rng.random(N)
    cos_th = rng.uniform(-1.0, 1.0, N)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)

    res = {}
    for idx_s, st in enumerate(("mink", "rad", "mat")):
        t, x, y, z, v_phys = sample_diamond_from_u(u_t, u_r, cos_th, phi, st)
        # Paired candidate RNG seed ensures reproducible stratified sampling
        cand_rng = np.random.default_rng(seed * 10 + 1)
        res[st] = eval_bd4_bulk_points(
            t, x, y, z, v_phys, st, n_past_thresholds, max_eval, cand_rng
        )
    return seed, res


def summarize_stats(mink: np.ndarray, rad: np.ndarray, mat: np.ndarray, rt: np.ndarray):
    """Compute Paired & Welch t-stats, p-values, and curvature recovery ratio."""
    valid = np.isfinite(mink) & np.isfinite(rad) & np.isfinite(mat) & np.isfinite(rt)
    mink, rad, mat, rt = mink[valid], rad[valid], mat[valid], rt[valid]
    M = len(mink)
    if M < 3:
        return {"M": M}

    dm = mat - mink
    dr = rad - mink

    # Paired t-tests
    t_mat_p, p_mat_p = stats.ttest_rel(mat, mink)
    t_rad_p, p_rad_p = stats.ttest_rel(rad, mink)

    # Welch t-tests
    t_mat_w, p_mat_w = stats.ttest_ind(mat, mink, equal_var=False)
    t_rad_w, p_rad_w = stats.ttest_ind(rad, mink, equal_var=False)

    r_true_mean = float(rt.mean())
    r_corr_mean = float(dm.mean())
    r_corr_se = float(dm.std(ddof=1) / math.sqrt(M))

    r_rad_mean = float(dr.mean())
    r_rad_se = float(dr.std(ddof=1) / math.sqrt(M))

    return {
        "M": int(M),
        "R_mink_mean": float(mink.mean()),
        "R_mink_se": float(mink.std(ddof=1) / math.sqrt(M)),
        "R_rad_mean": float(rad.mean()),
        "R_rad_se": float(rad.std(ddof=1) / math.sqrt(M)),
        "R_mat_mean": float(mat.mean()),
        "R_mat_se": float(mat.std(ddof=1) / math.sqrt(M)),
        "R_true_mean": r_true_mean,
        "R_corr_mat": r_corr_mean,
        "R_corr_mat_se": r_corr_se,
        "ratio_mat": r_corr_mean / r_true_mean,
        "ratio_mat_se": r_corr_se / r_true_mean,
        "t_mat_paired": float(t_mat_p),
        "p_mat_paired": float(p_mat_p),
        "t_mat_welch": float(t_mat_w),
        "p_mat_welch": float(p_mat_w),
        "R_corr_rad": r_rad_mean,
        "R_corr_rad_se": r_rad_se,
        "t_rad_paired": float(t_rad_p),
        "p_rad_paired": float(p_rad_p),
        "t_rad_welch": float(t_rad_w),
        "p_rad_welch": float(p_rad_w),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eps", type=float, default=0.025)
    parser.add_argument("--f", type=float, default=0.75)
    parser.add_argument("--n-cut", type=int, default=800)
    parser.add_argument("--max-eval", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--m-8000", type=int, default=64)
    parser.add_argument("--m-12000", type=int, default=48)
    parser.add_argument("--m-16000", type=int, default=36)
    parser.add_argument("--seed-base", type=int, default=200800)
    parser.add_argument("--out-json", type=str, default="wave20_bd4_results.json")
    args = parser.parse_args()

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    n_past_thresholds = (600, 800, 1000)
    schedule = [
        (8000, args.m_8000),
        (12000, args.m_12000),
        (16000, args.m_16000),
    ]

    all_data = {
        "config": {
            "eps": args.eps,
            "f": args.f,
            "n_cut": args.n_cut,
            "max_eval": args.max_eval,
            "n_past_thresholds": list(n_past_thresholds),
            "schedule": schedule,
            "seed_base": args.seed_base,
        },
        "raw": {},
        "summary": {},
    }

    t_global = time.time()
    for N, M in schedule:
        t0 = time.time()
        print(f"\n=== Running N={N}, M={M} CRN triplets (max_eval={args.max_eval}, workers={args.workers}) ===", flush=True)
        tasks = [
            (N, args.seed_base + N + m, n_past_thresholds, args.max_eval)
            for m in range(M)
        ]
        raw_n = {str(thr): {"mink": [], "rad": [], "mat": [], "rt_mat": []} for thr in n_past_thresholds}

        done = 0
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.eps, args.f, args.n_cut),
        ) as ex:
            for seed, res in ex.map(run_one_triplet, tasks):
                done += 1
                if any(res[st] is None for st in ("mink", "rad", "mat")):
                    continue
                for thr in n_past_thresholds:
                    raw_n[str(thr)]["mink"].append(res["mink"][thr][0])
                    raw_n[str(thr)]["rad"].append(res["rad"][thr][0])
                    raw_n[str(thr)]["mat"].append(res["mat"][thr][0])
                    raw_n[str(thr)]["rt_mat"].append(res["mat"][thr][1])
                if done % 8 == 0 or done == M:
                    elapsed = time.time() - t0
                    print(f"  [N={N}] {done}/{M} triplets done ({elapsed:.1f}s, {elapsed/done:.2f}s/triplet)", flush=True)

        all_data["raw"][str(N)] = raw_n
        all_data["summary"][str(N)] = {}
        for thr in n_past_thresholds:
            d = raw_n[str(thr)]
            s = summarize_stats(
                np.array(d["mink"], dtype=np.float64),
                np.array(d["rad"], dtype=np.float64),
                np.array(d["mat"], dtype=np.float64),
                np.array(d["rt_mat"], dtype=np.float64),
            )
            all_data["summary"][str(N)][str(thr)] = s
            if "t_mat_paired" in s:
                print(
                    f"  N={N:5d}, n_past>={thr:4d} (M={s['M']:2d}) | "
                    f"Mat-Mink: t_P={s['t_mat_paired']:+.3f} (p={s['p_mat_paired']:.3e}), "
                    f"t_W={s['t_mat_welch']:+.3f} | "
                    f"Rad-Mink: t_P={s['t_rad_paired']:+.3f} (p={s['p_rad_paired']:.3f}), "
                    f"t_W={s['t_rad_welch']:+.3f} | "
                    f"R_corr/R_true={s['ratio_mat']:.3f}+/-{s['ratio_mat_se']:.3f}",
                    flush=True,
                )
            else:
                print(f"  N={N:5d}, n_past>={thr:4d} (M={s['M']:2d}) | insufficient samples", flush=True)

        # Save incremental checkpoint after each N
        with open(args.out_json, "w") as fp:
            json.dump(all_data, fp, indent=2)

    print(f"\nTotal runtime: {time.time() - t_global:.1f}s. Saved to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
