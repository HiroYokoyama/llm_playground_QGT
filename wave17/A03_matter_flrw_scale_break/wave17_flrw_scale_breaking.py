"""
Wave 17 Agent 3: Scale-Invariance-Breaking High-N Matter-FLRW Optimal-Epsilon
4D Dowker-Glaser Benincasa-Dowker (BD) Curvature Study.

Pure local Python (numpy/scipy) using vectorized float32 BLAS `C @ C` and exact
4D Dowker-Glaser smeared weights f_4(n, eps) for eps in {0.015, 0.025, 0.040}.

Breaks Matter-FLRW t0-scale invariance by increasing fractional conformal
diamond half-width f in {0.65, 0.75} (keeping eta_min > 0 safely away from the
Big Bang) and increasing sprinkling size N = 6000 (and N = 8000).
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import stats


T0 = 0.17
EPS_LIST = (0.015, 0.025, 0.040)
THRESHOLDS = (50, 100, 200, 300, 400, 600, 800, 1000)


def get_geometry(f_matter: float, t0: float = T0):
    """Return proper-time-matched diamond boundaries for Matter, Radiation, Minkowski."""
    eta0_mat = 3.0 * t0
    eta_min_mat = eta0_mat * (1.0 - f_matter)
    eta_max_mat = eta0_mat * (1.0 + f_matter)
    tau = (eta_max_mat ** 3 - eta_min_mat ** 3) / (27.0 * t0 ** 2)

    # Proper-time-matched Radiation-FLRW: a(eta) = eta / eta0_rad, tau = 2 * deta_rad exact.
    # For f_matter >= 0.60, naive eta0_rad = 2*t0 gives eta_min_rad < 0.
    # Match fractional half-width f_rad = f_matter so eta_min_rad > 0 safely away from Big Bang.
    deta_rad = 0.5 * tau
    eta0_rad = deta_rad / f_matter
    eta_min_rad = eta0_rad - deta_rad
    eta_max_rad = eta0_rad + deta_rad

    # Proper-time-matched Minkowski: a(eta) = 1
    eta_min_mink = -0.5 * tau
    eta_max_mink = 0.5 * tau

    return {
        "t0": t0,
        "f": f_matter,
        "tau": tau,
        "matter": (eta_min_mat, eta_max_mat, eta0_mat),
        "radiation": (eta_min_rad, eta_max_rad, eta0_rad),
        "minkowski": (eta_min_mink, eta_max_mink, 1.0),
    }


def bd_weights_4d(max_n: int, eps: float) -> np.ndarray:
    """Exact 4D Dowker-Glaser smeared weight table f_4(n, eps) for n=0..max_n."""
    n = np.arange(max_n + 1, dtype=np.float64)
    q = 1.0 - eps
    r = eps / q
    poly = (
        1.0
        - 9.0 * r * n
        + 8.0 * (r ** 2) * n * (n - 1.0)
        - (4.0 / 3.0) * (r ** 3) * n * (n - 1.0) * (n - 2.0)
    )
    return (q ** n) * poly


def sprinkle_conformal_diamond(N: int, eta_min: float, eta_max: float, eta0: float, mode: str, rng: np.random.Generator):
    """Sprinkle N points uniformly in volume dV = a(eta)^4 d(eta) d^3x inside causal diamond."""
    grid = np.linspace(eta_min, eta_max, 8192)
    r_max = np.minimum(grid - eta_min, eta_max - grid)
    if mode == "matter":
        a_vals = (grid / eta0) ** 2
    elif mode == "radiation":
        a_vals = grid / eta0
    elif mode == "minkowski":
        a_vals = np.ones_like(grid)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    pdf = (a_vals ** 4) * (r_max ** 3)
    cdf = np.zeros_like(grid)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))
    V4 = float((4.0 * np.pi / 3.0) * cdf[-1])
    cdf /= cdf[-1]

    u = rng.random(N)
    eta = np.interp(u, cdf, grid)

    rmax_pts = np.minimum(eta - eta_min, eta_max - eta)
    r = rmax_pts * (rng.random(N) ** (1.0 / 3.0))
    cos_theta = 2.0 * rng.random(N) - 1.0
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
    phi = 2.0 * np.pi * rng.random(N)

    x = r * sin_theta * np.cos(phi)
    y = r * sin_theta * np.sin(phi)
    z = r * cos_theta

    order = np.argsort(eta)
    coords = np.column_stack((eta[order], x[order], y[order], z[order]))
    return coords, V4


def build_causal_matrix_fast(coords: np.ndarray) -> np.ndarray:
    """Fast BLAS float32 strictly-upper-triangular causal matrix."""
    tc = (coords[:, 0] - coords[:, 0].mean()).astype(np.float32)
    xc = coords[:, 1:].astype(np.float32)
    s2 = tc * tc - np.sum(xc * xc, axis=1)
    G = xc @ xc.T
    G *= 2.0
    G -= 2.0 * np.outer(tc, tc)
    G += s2[:, None]
    G += s2[None, :]
    C = (G > 0.0).astype(np.float32)
    del G
    C[np.tril_indices(C.shape[0])] = 0.0
    return C


def run_single(N: int, geom: dict, mode: str, seed):
    rng = np.random.default_rng(seed)
    eta_min, eta_max, eta0 = geom[mode]
    coords, V4 = sprinkle_conformal_diamond(N, eta_min, eta_max, eta0, mode, rng)
    rho = N / V4

    C = build_causal_matrix_fast(coords)
    I_mat = C @ C  # vectorized float32 BLAS SGEMM

    past_count = C.sum(axis=0).astype(np.int32)
    rows, cols = np.nonzero(C)
    n_vals = np.rint(I_mat[rows, cols]).astype(np.int32)
    del C, I_mat
    max_n = int(n_vals.max()) if n_vals.size > 0 else 0

    eta_f64 = coords[:, 0]
    if mode == "matter":
        R_true = (4.0 / (3.0 * geom["t0"] ** 2)) * ((eta0 / eta_f64) ** 6)
    else:
        R_true = np.zeros(N, dtype=np.float64)

    R_bd_by_eps = {}
    for eps in EPS_LIST:
        wtab = bd_weights_4d(max_n, eps)
        s_j = np.bincount(cols, weights=wtab[n_vals], minlength=N)
        prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(eps * rho)
        R_bd_by_eps[eps] = prefactor * (1.0 - eps * s_j)

    out_R_bd = np.full((len(EPS_LIST), len(THRESHOLDS)), np.nan, dtype=np.float64)
    out_R_true = np.full(len(THRESHOLDS), np.nan, dtype=np.float64)
    out_n_bulk = np.zeros(len(THRESHOLDS), dtype=np.int32)

    for ti, th in enumerate(THRESHOLDS):
        mask = past_count >= th
        nb = int(mask.sum())
        out_n_bulk[ti] = nb
        if nb > 0:
            out_R_true[ti] = float(R_true[mask].mean())
            for ei, eps in enumerate(EPS_LIST):
                out_R_bd[ei, ti] = float(R_bd_by_eps[eps][mask].mean())

    return out_R_bd, out_R_true, out_n_bulk, V4


def run_ensemble(N: int, f_matter: float, mode: str, M: int, base_seed: int):
    geom = get_geometry(f_matter)
    ss = np.random.SeedSequence(base_seed)
    seeds = ss.spawn(M)
    t_start = time.time()
    bd_list, rt_list, nb_list = [], [], []
    V4 = None
    for idx, s in enumerate(seeds, 1):
        bd, rt, nb, v4 = run_single(N, geom, mode, s)
        bd_list.append(bd)
        rt_list.append(rt)
        nb_list.append(nb)
        V4 = v4
        if idx % 10 == 0 or idx == M or idx == 1:
            dt = time.time() - t_start
            print(f"  [N={N} f={f_matter:.2f} {mode}] {idx}/{M} done ({dt:.1f}s, {dt/idx:.2f}s/real)", flush=True)

    R_bd = np.stack(bd_list, axis=0)
    R_true = np.stack(rt_list, axis=0)
    n_bulk = np.stack(nb_list, axis=0)
    elapsed = time.time() - t_start
    fname = f"wave17_N{N}_f{int(round(f_matter*100))}_{mode}.npz"
    np.savez(
        fname,
        R_bd=R_bd,
        R_true=R_true,
        n_bulk=n_bulk,
        V4=V4,
        elapsed=elapsed,
        N=N,
        f_matter=f_matter,
        tau=geom["tau"],
        eta_min=geom[mode][0],
        eta_max=geom[mode][1],
        eta0=geom[mode][2],
    )
    print(f"Saved {fname} | M={M}, N={N}, V4={V4:.6f}, rho={N/V4:.1f}, ell={(N/V4)**-0.25:.5f}, elapsed={elapsed:.1f}s", flush=True)


def welch_test(a: np.ndarray, b: np.ndarray):
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    ma, mb = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    na, nb = len(a), len(b)
    diff = ma - mb
    se = float(np.sqrt(va / na + vb / nb))
    t_stat = diff / se if se > 0 else np.nan
    denom = ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    df = (va / na + vb / nb) ** 2 / denom if denom > 0 else np.nan
    p_t = float(2.0 * stats.t.sf(abs(t_stat), df)) if not np.isnan(df) else np.nan
    p_z = float(2.0 * stats.norm.sf(abs(t_stat))) if not np.isnan(t_stat) else np.nan
    return {
        "mean_a": ma,
        "se_a": float(np.sqrt(va / na)),
        "sd_a": float(np.sqrt(va)),
        "n_a": na,
        "mean_b": mb,
        "se_b": float(np.sqrt(vb / nb)),
        "sd_b": float(np.sqrt(vb)),
        "n_b": nb,
        "diff": diff,
        "se_diff": se,
        "t_stat": float(t_stat),
        "df": float(df),
        "p_welch": p_t,
        "z_stat": float(t_stat),
        "p_z": p_z,
    }


def analyze(N: int, f_matter: float):
    tag = f"N{N}_f{int(round(f_matter*100))}"
    mat = np.load(f"wave17_{tag}_matter.npz")
    rad = np.load(f"wave17_{tag}_radiation.npz")
    mink = np.load(f"wave17_{tag}_minkowski.npz")

    mat_bd, mat_true, mat_nb, V4_mat = mat["R_bd"], mat["R_true"], mat["n_bulk"], float(mat["V4"])
    rad_bd, rad_nb, V4_rad = rad["R_bd"], rad["n_bulk"], float(rad["V4"])
    mink_bd, mink_nb, V4_mink = mink["R_bd"], mink["n_bulk"], float(mink["V4"])

    geom = get_geometry(f_matter)
    print(f"\n=== Wave 17 Agent 3 Summary: N={N}, f={f_matter:.2f} ===")
    print(f"M_matter={len(mat_bd)}, M_rad={len(rad_bd)}, M_mink={len(mink_bd)}")
    print(f"Matter:    eta=[{geom['matter'][0]:.4f}, {geom['matter'][1]:.4f}], tau={geom['tau']:.5f}, V4={V4_mat:.6f}, rho={N/V4_mat:.1f}, ell={(N/V4_mat)**-0.25:.5f}")
    print(f"Radiation: eta=[{geom['radiation'][0]:.4f}, {geom['radiation'][1]:.4f}], tau={geom['tau']:.5f}, V4={V4_rad:.6f}, rho={N/V4_rad:.1f}, ell={(N/V4_rad)**-0.25:.5f}")
    print(f"Minkowski: eta=[{geom['minkowski'][0]:.4f}, {geom['minkowski'][1]:.4f}], tau={geom['tau']:.5f}, V4={V4_mink:.6f}, rho={N/V4_mink:.1f}, ell={(N/V4_mink)**-0.25:.5f}")

    summary = {
        "params": {
            "N": N,
            "f_matter": f_matter,
            "t0": T0,
            "tau": geom["tau"],
            "M_matter": int(len(mat_bd)),
            "M_radiation": int(len(rad_bd)),
            "M_minkowski": int(len(mink_bd)),
            "eta_matter": [geom["matter"][0], geom["matter"][1]],
            "eta_radiation": [geom["radiation"][0], geom["radiation"][1]],
            "eta_minkowski": [geom["minkowski"][0], geom["minkowski"][1]],
            "V4_matter": V4_mat,
            "V4_radiation": V4_rad,
            "V4_minkowski": V4_mink,
            "eps_list": list(EPS_LIST),
            "thresholds": list(THRESHOLDS),
        },
        "by_eps_threshold": {},
    }

    for ei, eps in enumerate(EPS_LIST):
        summary["by_eps_threshold"][f"{eps:.3f}"] = {}
        print(f"\n--- N={N}, f={f_matter:.2f}, eps={eps:.3f} ---")
        print(
            f"{'th':>4} | {'n_mat':>6} {'n_rad':>6} {'n_mk':>6} {'<R_t>':>6} | "
            f"{'Mat <R_BD>±SE':>14} {'rec':>6} | {'Rad <R_BD>±SE':>14} | {'Mink <R_BD>±SE':>14} | "
            f"{'M-Mk t(p)':>16} | {'R-Mk t(p)':>16}"
        )
        for ti, th in enumerate(THRESHOLDS):
            r_t = float(np.nanmean(mat_true[:, ti]))
            nb_m = float(np.mean(mat_nb[:, ti]))
            nb_r = float(np.mean(rad_nb[:, ti]))
            nb_k = float(np.mean(mink_nb[:, ti]))
            w_m_mk = welch_test(mat_bd[:, ei, ti], mink_bd[:, ei, ti])
            w_m_r = welch_test(mat_bd[:, ei, ti], rad_bd[:, ei, ti])
            w_r_mk = welch_test(rad_bd[:, ei, ti], mink_bd[:, ei, ti])
            recov = w_m_mk["mean_a"] / r_t if r_t != 0 else np.nan
            recov_diff = w_m_mk["diff"] / r_t if r_t != 0 else np.nan

            print(
                f"{th:>4} | {nb_m:>6.1f} {nb_r:>6.1f} {nb_k:>6.1f} {r_t:>6.3f} | "
                f"{w_m_mk['mean_a']:>6.2f}±{w_m_mk['se_a']:<5.2f} {recov:>6.3f} | "
                f"{w_r_mk['mean_a']:>6.2f}±{w_r_mk['se_a']:<5.2f} | "
                f"{w_m_mk['mean_b']:>6.2f}±{w_m_mk['se_b']:<5.2f} | "
                f"{w_m_mk['t_stat']:>+5.2f}({w_m_mk['p_welch']:.4g}) | "
                f"{w_r_mk['t_stat']:>+5.2f}({w_r_mk['p_welch']:.4g})"
            )

            summary["by_eps_threshold"][f"{eps:.3f}"][str(th)] = {
                "n_bulk_matter_mean": nb_m,
                "n_bulk_radiation_mean": nb_r,
                "n_bulk_minkowski_mean": nb_k,
                "R_true_bulk_matter": r_t,
                "recovery_ratio_raw": recov,
                "recovery_ratio_minus_mink": recov_diff,
                "matter_vs_minkowski": w_m_mk,
                "matter_vs_radiation": w_m_r,
                "radiation_vs_minkowski": w_r_mk,
            }

    out_json = f"wave17_{tag}_summary.json"
    with open(out_json, "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"Saved {out_json}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=6000)
    parser.add_argument("--f", type=float, default=0.75)
    parser.add_argument("--M", type=int, default=40)
    parser.add_argument("--mode", choices=["matter", "radiation", "minkowski", "analyze", "all"], default="all")
    parser.add_argument("--seed-base", type=int, default=20261700)
    args = parser.parse_args()

    f_tag = int(round(args.f * 100))
    seed_offset = args.N + f_tag * 10
    if args.mode in ("matter", "all"):
        run_ensemble(args.N, args.f, "matter", args.M, args.seed_base + seed_offset + 1)
    if args.mode in ("radiation", "all"):
        run_ensemble(args.N, args.f, "radiation", args.M, args.seed_base + seed_offset + 2)
    if args.mode in ("minkowski", "all"):
        run_ensemble(args.N, args.f, "minkowski", args.M, args.seed_base + seed_offset + 3)
    if args.mode in ("analyze", "all"):
        analyze(args.N, args.f)


if __name__ == "__main__":
    main()
