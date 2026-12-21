"""
Wave 16 Agent 2: High-Curvature Matter-FLRW & High-Power Radiation-FLRW
Optimal-Epsilon 4D Dowker-Glaser Benincasa-Dowker (BD) Curvature Study.

Uses vectorized float32 BLAS `C @ C` and exact 4D Dowker-Glaser smeared
weights f_4(n, eps) at eps in {0.040, 0.060}, N=4000.

Supports `--mode matter | radiation | minkowski | analyze | all` with
checkpointing to wave16_<mode>.npz so every ensemble is saved immediately.
"""
import argparse
import json
import time

import numpy as np
from scipy import stats


# --- Simulation Parameters ---
N_PTS = 4000
M_MATTER = 50
M_RAD = 60
M_MINK = 60
EPS_LIST = (0.040, 0.060)
THRESHOLDS = (50, 100, 200, 300, 400, 600, 800)
PRIMARY_THRESHOLD = 200

# High-curvature matter-FLRW epoch: t0 = 0.17, fractional conformal half-width f = 0.50
# Calibrated so bulk-core <R_true>_bulk ~ 10.9 at th=200 (squarely inside [8.0, 14.0])
T0 = 0.17
F_MATTER = 0.50
ETA0_MATTER = 3.0 * T0
ETA_MIN_MATTER = ETA0_MATTER * (1.0 - F_MATTER)
ETA_MAX_MATTER = ETA0_MATTER * (1.0 + F_MATTER)
TAU = (ETA_MAX_MATTER ** 3 - ETA_MIN_MATTER ** 3) / (27.0 * T0 ** 2)

# Proper-time-matched radiation-FLRW: a(eta) = eta / eta0, tau = 2 * deta exactly
ETA0_RAD = 2.0 * T0
DETA_RAD = 0.5 * TAU
ETA_MIN_RAD = ETA0_RAD - DETA_RAD
ETA_MAX_RAD = ETA0_RAD + DETA_RAD

# Proper-time-matched Minkowski: a(eta) = 1
ETA_MIN_MINK = -0.5 * TAU
ETA_MAX_MINK = 0.5 * TAU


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


def sprinkle_conformal_diamond(N: int, eta_min: float, eta_max: float, mode: str, rng: np.random.Generator):
    """Sprinkle N points uniformly in volume dV = a(eta)^4 d(eta) d^3x inside causal diamond."""
    grid = np.linspace(eta_min, eta_max, 8192)
    r_max = np.minimum(grid - eta_min, eta_max - grid)
    if mode == "matter":
        a_vals = (grid / ETA0_MATTER) ** 2
    elif mode == "radiation":
        a_vals = grid / ETA0_RAD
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
    """Fast BLAS float32 strictly-upper-triangular causal matrix (0 mismatch vs exact diffs)."""
    # Center eta to maximize float32 precision
    tc = (coords[:, 0] - coords[:, 0].mean()).astype(np.float32)
    xc = coords[:, 1:].astype(np.float32)
    # Minkowski interval: s^2_i + s^2_j - 2(t_i t_j - x_i . x_j)
    # = s^2_i + s^2_j + 2 x_i . x_j - 2 t_i t_j
    s2 = tc * tc - np.sum(xc * xc, axis=1)
    G = xc @ xc.T
    G *= 2.0
    G -= 2.0 * np.outer(tc, tc)
    G += s2[:, None]
    G += s2[None, :]
    C = (G > 0.0).astype(np.float32)
    # Zero lower triangle and diagonal in-place (points are sorted ascending in eta)
    C[np.tril_indices(C.shape[0])] = 0.0
    return C


def run_single(mode: str, seed):
    """Run one causal set realization and return bulk-core means across eps and thresholds."""
    rng = np.random.default_rng(seed)

    if mode == "matter":
        coords, V4 = sprinkle_conformal_diamond(N_PTS, ETA_MIN_MATTER, ETA_MAX_MATTER, mode, rng)
    elif mode == "radiation":
        coords, V4 = sprinkle_conformal_diamond(N_PTS, ETA_MIN_RAD, ETA_MAX_RAD, mode, rng)
    elif mode == "minkowski":
        coords, V4 = sprinkle_conformal_diamond(N_PTS, ETA_MIN_MINK, ETA_MAX_MINK, mode, rng)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    rho = N_PTS / V4
    C = build_causal_matrix_fast(coords)
    I_mat = C @ C  # vectorized float32 BLAS SGEMM

    past_count = C.sum(axis=0).astype(np.int32)
    rows, cols = np.nonzero(C)
    n_vals = np.rint(I_mat[rows, cols]).astype(np.int32)
    max_n = int(n_vals.max()) if n_vals.size > 0 else 0

    eta_f64 = coords[:, 0]
    if mode == "matter":
        R_true = (4.0 / (3.0 * T0 ** 2)) * ((ETA0_MATTER / eta_f64) ** 6)
    else:
        R_true = np.zeros(N_PTS, dtype=np.float64)

    R_bd_by_eps = {}
    for eps in EPS_LIST:
        wtab = bd_weights_4d(max_n, eps)
        s_j = np.bincount(cols, weights=wtab[n_vals], minlength=N_PTS)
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


def run_ensemble(mode: str, M: int, base_seed: int):
    ss = np.random.SeedSequence(base_seed)
    seeds = ss.spawn(M)
    t_start = time.time()
    bd_list, rt_list, nb_list = [], [], []
    V4 = None
    for idx, s in enumerate(seeds, 1):
        bd, rt, nb, v4 = run_single(mode, s)
        bd_list.append(bd)
        rt_list.append(rt)
        nb_list.append(nb)
        V4 = v4
        if idx % 10 == 0 or idx == M:
            dt = time.time() - t_start
            print(f"  [{mode}] {idx}/{M} done ({dt:.1f}s, {dt/idx:.2f}s/real)", flush=True)

    R_bd = np.stack(bd_list, axis=0)
    R_true = np.stack(rt_list, axis=0)
    n_bulk = np.stack(nb_list, axis=0)
    elapsed = time.time() - t_start
    fname = f"wave16_{mode}.npz"
    np.savez(fname, R_bd=R_bd, R_true=R_true, n_bulk=n_bulk, V4=V4, elapsed=elapsed)
    print(f"Saved {fname} | M={M}, N={N_PTS}, V4={V4:.6f}, rho={N_PTS/V4:.1f}, ell={(N_PTS/V4)**-0.25:.5f}, elapsed={elapsed:.1f}s", flush=True)


def welch_test(a: np.ndarray, b: np.ndarray):
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    ma, mb = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    na, nb = len(a), len(b)
    diff = ma - mb
    se = float(np.sqrt(va / na + vb / nb))
    t_stat = diff / se if se > 0 else np.nan
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    p_t = float(2.0 * stats.t.sf(abs(t_stat), df))
    p_z = float(2.0 * stats.norm.sf(abs(t_stat)))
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


def analyze():
    mat = np.load("wave16_matter.npz")
    rad = np.load("wave16_radiation.npz")
    mink = np.load("wave16_minkowski.npz")

    mat_bd, mat_true, mat_nb, V4_mat = mat["R_bd"], mat["R_true"], mat["n_bulk"], float(mat["V4"])
    rad_bd, rad_nb, V4_rad = rad["R_bd"], rad["n_bulk"], float(rad["V4"])
    mink_bd, mink_nb, V4_mink = mink["R_bd"], mink["n_bulk"], float(mink["V4"])

    print("\n=== Wave 16 Agent 2: Final Summary ===")
    print(f"N={N_PTS}, M_matter={len(mat_bd)}, M_rad={len(rad_bd)}, M_mink={len(mink_bd)}")
    print(f"Matter:    t0={T0}, f={F_MATTER}, eta=[{ETA_MIN_MATTER:.4f}, {ETA_MAX_MATTER:.4f}], tau={TAU:.5f}, V4={V4_mat:.6f}, rho={N_PTS/V4_mat:.1f}, ell={(N_PTS/V4_mat)**-0.25:.5f}")
    print(f"Radiation: t0={T0}, eta=[{ETA_MIN_RAD:.4f}, {ETA_MAX_RAD:.4f}], tau={TAU:.5f}, V4={V4_rad:.6f}, rho={N_PTS/V4_rad:.1f}, ell={(N_PTS/V4_rad)**-0.25:.5f}, R_00(t0)={3.0/(4.0*T0**2):.3f}")
    print(f"Minkowski: eta=[{ETA_MIN_MINK:.4f}, {ETA_MAX_MINK:.4f}], tau={TAU:.5f}, V4={V4_mink:.6f}, rho={N_PTS/V4_mink:.1f}, ell={(N_PTS/V4_mink)**-0.25:.5f}")

    summary = {
        "params": {
            "N": N_PTS,
            "M_matter": int(len(mat_bd)),
            "M_radiation": int(len(rad_bd)),
            "M_minkowski": int(len(mink_bd)),
            "t0": T0,
            "f_matter": F_MATTER,
            "tau": TAU,
            "eta_matter": [ETA_MIN_MATTER, ETA_MAX_MATTER],
            "eta_radiation": [ETA_MIN_RAD, ETA_MAX_RAD],
            "eta_minkowski": [ETA_MIN_MINK, ETA_MAX_MINK],
            "V4_matter": V4_mat,
            "V4_radiation": V4_rad,
            "V4_minkowski": V4_mink,
            "R_00_rad_t0": float(3.0 / (4.0 * T0 ** 2)),
            "eps_list": list(EPS_LIST),
            "thresholds": list(THRESHOLDS),
            "primary_threshold": PRIMARY_THRESHOLD,
        },
        "by_eps_threshold": {},
    }

    for ei, eps in enumerate(EPS_LIST):
        summary["by_eps_threshold"][f"{eps:.3f}"] = {}
        print(f"\n--- eps = {eps:.3f} ---")
        print(
            f"{'th':>4} | {'n_mat':>6} {'n_rad':>6} {'n_mk':>6} {'<R_t>':>6} | "
            f"{'Mat <R_BD>±SE':>14} {'rec':>6} | {'Rad <R_BD>±SE':>14} | {'Mink <R_BD>±SE':>14} | "
            f"{'M-Mk t(p)':>16} | {'M-R t(p)':>16} | {'R-Mk t(p)':>16}"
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
                f"{w_m_r['t_stat']:>+5.2f}({w_m_r['p_welch']:.4g}) | "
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

    with open("wave16_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved wave16_summary.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["matter", "radiation", "minkowski", "analyze", "all"], default="all")
    args = parser.parse_args()

    if args.mode in ("matter", "all"):
        run_ensemble("matter", M_MATTER, 20261601)
    if args.mode in ("radiation", "all"):
        run_ensemble("radiation", M_RAD, 20261602)
    if args.mode in ("minkowski", "all"):
        run_ensemble("minkowski", M_MINK, 20261603)
    if args.mode in ("analyze", "all"):
        analyze()


if __name__ == "__main__":
    main()
