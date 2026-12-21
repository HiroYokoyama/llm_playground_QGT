#!/usr/bin/env python3
"""
Wave 20 Agent 8: Full-Bulk Vectorized 4D Causal-Diamond BD4 Scaling Simulator.

Uses BLAS float32 matrix multiplication (C @ C[:, bulk]) to evaluate ALL
deep-bulk points simultaneously per CRN-paired triplet (Minkowski, Matter-FLRW,
Radiation-FLRW), reducing single-point Poisson variance by ~sqrt(K_bulk) ~ 30x-70x.

Pure local Python (numpy / scipy) only. Zero network calls.
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats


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


def sample_diamond_from_u(u_t, u_r, cos_th, phi, spacetime):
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


def true_ricci_scalar(eta, spacetime, f):
    if spacetime == "mat":
        a_sqrt = 1.0 + 0.5 * f * (eta.astype(np.float64) - 1.0)
        return (3.0 * f * f) / (a_sqrt ** 6)
    return np.zeros_like(eta, dtype=np.float64)


def eval_full_bulk_diamond(t, x, y, z, v_phys, spacetime, thresholds, max_bulk=None):
    """
    Build exact strictly-upper-triangular causal matrix C (float32) and compute
    exact BD4 scalar curvature across ALL bulk points via BLAS matmul C @ C[:, bulk].
    """
    N = len(t)
    rho = N / v_phys
    ell = rho ** (-0.25)
    pref = (8.0 / math.sqrt(6.0)) * math.sqrt(_EPS) / (ell * ell)
    n_min = min(thresholds)

    C = np.zeros((N, N), dtype=np.float32)
    ch = 512
    for i0 in range(0, N, ch):
        i1 = min(i0 + ch, N)
        dt = t[None, i0:] - t[i0:i1, None]
        dx = x[None, i0:] - x[i0:i1, None]
        dy = y[None, i0:] - y[i0:i1, None]
        dz = z[None, i0:] - z[i0:i1, None]
        C[i0:i1, i0:] = (dt > 0.0) & (dt * dt > dx * dx + dy * dy + dz * dz)

    npast = C.sum(axis=0).astype(np.int32)
    bulk = np.where(npast >= n_min)[0]
    if len(bulk) == 0:
        return None
    if max_bulk is not None and len(bulk) > max_bulk:
        bulk = bulk[np.linspace(0, len(bulk) - 1, max_bulk, dtype=int)]

    # Compute interval cardinalities in column batches to cap peak RAM
    n_b = len(bulk)
    R_vals = np.empty(n_b, dtype=np.float64)
    f4_lut = _F4_LUT
    n_cut = _N_CUT
    eps = _EPS
    b_ch = 512
    for b0 in range(0, n_b, b_ch):
        b1 = min(b0 + b_ch, n_b)
        b_idx = bulk[b0:b1]
        C_sub = C[:, b_idx]
        C2 = C @ C_sub
        cnt = np.rint(C2).astype(np.int32)
        valid = (C_sub > 0.5) & (cnt <= n_cut)
        vals = np.where(valid, f4_lut[np.where(valid, cnt, 0)], 0.0)
        R_vals[b0:b1] = pref * (1.0 - eps * vals.sum(axis=0))

    npast_b = npast[bulk]
    rt_b = true_ricci_scalar(t[bulk], spacetime, _F_PARAM)
    out = {}
    for thr in thresholds:
        m = npast_b >= thr
        if m.sum() == 0:
            out[thr] = (np.nan, np.nan, 0)
        else:
            out[thr] = (float(R_vals[m].mean()), float(rt_b[m].mean()), int(m.sum()))
    return out


def run_one_triplet(args):
    N, seed, thresholds, max_bulk = args
    rng = np.random.default_rng(seed)
    u_t = rng.random(N)
    u_r = rng.random(N)
    cos_th = rng.uniform(-1.0, 1.0, N)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)

    res = {}
    for st in ("mink", "rad", "mat"):
        t, x, y, z, vp = sample_diamond_from_u(u_t, u_r, cos_th, phi, st)
        res[st] = eval_full_bulk_diamond(t, x, y, z, vp, st, thresholds, max_bulk)
    return seed, res


def summarize_stats(mink, rad, mat, rt):
    valid = np.isfinite(mink) & np.isfinite(rad) & np.isfinite(mat) & np.isfinite(rt)
    mink, rad, mat, rt = mink[valid], rad[valid], mat[valid], rt[valid]
    M = len(mink)
    if M < 3:
        return {"M": M}
    dm = mat - mink
    dr = rad - mink
    t_mat_p, p_mat_p = stats.ttest_rel(mat, mink)
    t_rad_p, p_rad_p = stats.ttest_rel(rad, mink)
    t_mat_w, p_mat_w = stats.ttest_ind(mat, mink, equal_var=False)
    t_rad_w, p_rad_w = stats.ttest_ind(rad, mink, equal_var=False)
    rt_mean = float(rt.mean())
    dm_mean = float(dm.mean())
    dm_se = float(dm.std(ddof=1) / math.sqrt(M))
    dr_mean = float(dr.mean())
    dr_se = float(dr.std(ddof=1) / math.sqrt(M))
    return {
        "M": int(M),
        "R_mink_mean": float(mink.mean()),
        "R_mink_se": float(mink.std(ddof=1) / math.sqrt(M)),
        "R_rad_mean": float(rad.mean()),
        "R_rad_se": float(rad.std(ddof=1) / math.sqrt(M)),
        "R_mat_mean": float(mat.mean()),
        "R_mat_se": float(mat.std(ddof=1) / math.sqrt(M)),
        "R_true_mean": rt_mean,
        "R_corr_mat": dm_mean,
        "R_corr_mat_se": dm_se,
        "ratio_mat": dm_mean / rt_mean,
        "ratio_mat_se": dm_se / rt_mean,
        "t_mat_paired": float(t_mat_p),
        "p_mat_paired": float(p_mat_p),
        "t_mat_welch": float(t_mat_w),
        "p_mat_welch": float(p_mat_w),
        "R_corr_rad": dr_mean,
        "R_corr_rad_se": dr_se,
        "t_rad_paired": float(t_rad_p),
        "p_rad_paired": float(p_rad_p),
        "t_rad_welch": float(t_rad_w),
        "p_rad_welch": float(p_rad_w),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--eps", type=float, default=0.025)
    parser.add_argument("--f", type=float, default=0.75)
    parser.add_argument("--n-cut", type=int, default=800)
    parser.add_argument("--max-bulk", type=int, default=1600)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed-base", type=int, default=200800)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    thresholds = (600, 800, 1000)
    _init_worker(args.eps, args.f, args.n_cut)

    raw = {str(thr): {"mink": [], "rad": [], "mat": [], "rt_mat": [], "n_bulk_mat": []} for thr in thresholds}
    t0 = time.time()
    print(f"=== Full-Bulk BD4: N={args.N}, M={args.M}, max_bulk={args.max_bulk}, eps={args.eps}, f={args.f}, workers={args.workers} ===", flush=True)

    tasks = [(args.N, args.seed_base + args.N + m, thresholds, args.max_bulk) for m in range(args.M)]
    done = 0

    def _record(res):
        nonlocal done
        done += 1
        if any(res[st] is None for st in ("mink", "rad", "mat")):
            return
        for thr in thresholds:
            raw[str(thr)]["mink"].append(res["mink"][thr][0])
            raw[str(thr)]["rad"].append(res["rad"][thr][0])
            raw[str(thr)]["mat"].append(res["mat"][thr][0])
            raw[str(thr)]["rt_mat"].append(res["mat"][thr][1])
            raw[str(thr)]["n_bulk_mat"].append(res["mat"][thr][2])
        if done % 2 == 0 or done == args.M:
            el = time.time() - t0
            print(f"  [N={args.N}] {done}/{args.M} triplets ({el:.1f}s, {el/done:.2f}s/triplet)", flush=True)

    if args.workers <= 1:
        for task in tasks:
            _, res = run_one_triplet(task)
            _record(res)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.eps, args.f, args.n_cut),
        ) as ex:
            for _, res in ex.map(run_one_triplet, tasks):
                _record(res)

    summary = {}
    for thr in thresholds:
        d = raw[str(thr)]
        s = summarize_stats(
            np.array(d["mink"], dtype=np.float64),
            np.array(d["rad"], dtype=np.float64),
            np.array(d["mat"], dtype=np.float64),
            np.array(d["rt_mat"], dtype=np.float64),
        )
        s["mean_n_bulk_mat"] = float(np.mean(d["n_bulk_mat"])) if d["n_bulk_mat"] else 0.0
        summary[str(thr)] = s
        if "t_mat_paired" in s:
            print(
                f"  N={args.N:5d}, n_past>={thr:4d} (M={s['M']:2d}, <n_bulk>={s['mean_n_bulk_mat']:.0f}) | "
                f"Mat-Mink: t_P={s['t_mat_paired']:+.3f} (p={s['p_mat_paired']:.3e}), "
                f"t_W={s['t_mat_welch']:+.3f} (p={s['p_mat_welch']:.3e}) | "
                f"Rad-Mink: t_P={s['t_rad_paired']:+.3f} (p={s['p_rad_paired']:.3f}), "
                f"t_W={s['t_rad_welch']:+.3f} (p={s['p_rad_welch']:.3f}) | "
                f"R_corr/R_true={s['ratio_mat']:.3f}+/-{s['ratio_mat_se']:.3f}",
                flush=True,
            )

    payload = {
        "config": vars(args),
        "raw": raw,
        "summary": summary,
        "runtime_sec": time.time() - t0,
    }
    with open(args.out_json, "w") as fp:
        json.dump(payload, fp, indent=2)
    print(f"Saved {args.out_json} in {payload['runtime_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
