"""
Wave 13 Agent 4: High-Power Bridge 2 Pure Ricci vs Weyl & Slab-Artifact-Free Kasner Causal-Set Benchmark.

Implements:
1. Exact proper-time-matched 4D causal diamonds I^+(p) cap I^-(q) for:
   - Minkowski (R=0, K=0, C^2=0)
   - dS_4 (H=1, R=12, K=24, C^2=0)
   - Ricci-flat Kasner p=(2/3, 2/3, -1/3) (R=0, K=C^2=64/(27 t^4) > 0)
   using exact support-function null geodesic boundaries for Kasner.
2. High-power Rao-Blackwellized ThinSplit Bridge 2 benchmark:
   N=4000, M=30 sprinklings per geometry, K=15 ThinSplit partitions (eps=0.15)
   plus exact K->inf analytical Dowker-Glaser smeared BD cross-check,
   using fast float32 BLAS C @ C.
3. Artifact-free Myrheim-Meyer ordering-fraction r(tau) = 2*N_rel/(N*(N-1))
   O(tau^4 K) Weyl scaling test across 4 Kasner curvature regimes spanning >50x in K(t_c)
   and >200x in <K>_D.
"""

import json
import time
import numpy as np
from scipy import integrate, stats

# ---------------------------------------------------------------------------
# 1. Exact Diamond Geometry & Uniform Sprinkling
# ---------------------------------------------------------------------------

def f4_kernel(n_max: int, eps: float) -> np.ndarray:
    """Dowker-Glaser (2013) 4D smeared BD kernel f_4(n, eps)."""
    n = np.arange(n_max + 1, dtype=np.float64)
    q = 1.0 - eps
    r = eps / q
    poly = (
        1.0
        - 9.0 * r * n
        + 8.0 * (r ** 2) * n * (n - 1.0)
        - (4.0 / 3.0) * (r ** 3) * n * (n - 1.0) * (n - 2.0)
    )
    return (q ** n) * poly


def sprinkle_minkowski_diamond(rng: np.random.Generator, N: int, tau: float = 1.0):
    half = tau / 2.0
    u = rng.random(N)
    t = np.where(
        u < 0.5,
        -half * (1.0 - (2.0 * u) ** 0.25),
        half * (1.0 - (2.0 * (1.0 - u)) ** 0.25),
    )
    r_max = half - np.abs(t)
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = r_max * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * radii[:, None]
    order = np.argsort(t)
    return t[order].astype(np.float32), xyz[order].astype(np.float32)


def ds4_diamond_setup(tau: float = 1.0, H: float = 1.0, n_grid: int = 20001):
    eta_p = -np.exp(H * tau / 2.0) / H
    eta_q = -np.exp(-H * tau / 2.0) / H
    eta_0 = 0.5 * (eta_p + eta_q)
    d_eta = 0.5 * (eta_q - eta_p)
    eta = np.linspace(eta_p, eta_q, n_grid)
    r = np.maximum(d_eta - np.abs(eta - eta_0), 0.0)
    pdf = (4.0 * np.pi / 3.0) * (r ** 3) / ((H * eta) ** 4)
    cdf = integrate.cumulative_trapezoid(pdf, eta, initial=0.0)
    V = float(cdf[-1])
    cdf /= V
    return {"eta_grid": eta, "cdf": cdf, "eta_0": eta_0, "d_eta": d_eta, "V": V, "H": H}


def sprinkle_ds4_diamond(rng: np.random.Generator, N: int, ds: dict):
    u = rng.random(N)
    eta = np.interp(u, ds["cdf"], ds["eta_grid"])
    r_max = np.maximum(ds["d_eta"] - np.abs(eta - ds["eta_0"]), 0.0)
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = r_max * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * radii[:, None]
    order = np.argsort(eta)
    eta_s = eta[order]
    t_proper = -np.log(-ds["H"] * eta_s) / ds["H"]
    return eta_s.astype(np.float32), xyz[order].astype(np.float32), t_proper.astype(np.float32)


def kasner_diamond_setup(t_p: float, t_q: float, n_t: int = 2001, n_theta: int = 24, n_z: int = 96):
    """Exact axisymmetric Kasner p=(2/3, 2/3, -1/3) diamond via support functions."""
    t_grid = np.linspace(t_p, t_q, n_t)
    thetas = np.linspace(0.0, np.pi / 2.0, n_theta)
    sin_t = np.sin(thetas)
    cos_t = np.cos(thetas)
    # H[m, i] = int_{t_p}^{t_grid[i]} sqrt(s^{-4/3} sin^2(th_m) + s^{2/3} cos^2(th_m)) ds
    H = np.empty((n_theta, n_t), dtype=np.float64)
    s_m43 = t_grid ** (-4.0 / 3.0)
    s_p23 = t_grid ** (2.0 / 3.0)
    for m in range(n_theta):
        integrand = np.sqrt(s_m43 * (sin_t[m] ** 2) + s_p23 * (cos_t[m] ** 2))
        H[m] = integrate.cumulative_trapezoid(integrand, t_grid, initial=0.0)

    # Exact cross-sectional 3-volume A(t) = 2*pi * int_0^{z_max} rho(z)^2 dz
    areas = np.zeros(n_t, dtype=np.float64)
    sin_pos = sin_t[1:]
    cos_pos = cos_t[1:]
    for i in range(1, n_t - 1):
        h = np.minimum(H[:, i], H[:, -1] - H[:, i])
        z_max = h[0]
        if z_max <= 0:
            continue
        z = np.linspace(0.0, z_max, n_z)
        rho = np.min((h[1:, None] - z[None, :] * cos_pos[:, None]) / sin_pos[:, None], axis=0)
        rho = np.maximum(rho, 0.0)
        areas[i] = 2.0 * np.pi * np.trapezoid(rho * rho, z)

    # sqrt(-g) = t (for t_0 = 1)
    dV_dt = areas * t_grid
    cdf = integrate.cumulative_trapezoid(dV_dt, t_grid, initial=0.0)
    V = float(cdf[-1])
    cdf /= V
    K_grid = (64.0 / 27.0) * (t_grid ** (-4.0))
    K_avg = float(np.trapezoid(K_grid * dV_dt, t_grid) / V)
    t_c = 0.5 * (t_p + t_q)
    K_tc = float((64.0 / 27.0) * (t_c ** (-4.0)))
    return {
        "t_p": t_p,
        "t_q": t_q,
        "t_c": t_c,
        "t_grid": t_grid,
        "thetas": thetas,
        "sin_t": sin_t.astype(np.float32),
        "cos_t": cos_t.astype(np.float32),
        "H": H,
        "cdf": cdf,
        "V": V,
        "K_avg": K_avg,
        "K_tc": K_tc,
    }


def sprinkle_kasner_diamond(rng: np.random.Generator, N: int, ks: dict):
    """Exact uniform sprinkling (sqrt(-g) d^4x) inside the Kasner diamond I^+(p) cap I^-(q)."""
    t_grid = ks["t_grid"]
    H = ks["H"]
    sin_pos = ks["sin_t"][1:].astype(np.float64)
    cos_pos = ks["cos_t"][1:].astype(np.float64)
    n_theta = len(ks["thetas"])

    # Sample t from exact marginal CDF
    u = rng.random(N)
    t_vals = np.interp(u, ks["cdf"], t_grid)
    t_vals.sort()

    # Interpolate support functions h_i(theta) at each sampled t_i
    h_full = np.empty((N, n_theta), dtype=np.float64)
    for m in range(n_theta):
        Hm = np.interp(t_vals, t_grid, H[m])
        h_full[:, m] = np.minimum(Hm, H[m, -1] - Hm)

    # Rejection sampling inside bounding cylinder (rho <= h(pi/2), |z| <= h(0))
    # For an axisymmetric convex diamond, acceptance efficiency is ~0.55-0.65 (very fast!)
    xyz = np.empty((N, 3), dtype=np.float32)
    remaining = np.arange(N)
    while remaining.size > 0:
        nr = remaining.size
        h_r = h_full[remaining]
        z_max = h_r[:, 0]
        rho_max = h_r[:, -1]
        z_cand = (2.0 * rng.random(nr) - 1.0) * z_max
        rho_cand = rho_max * np.sqrt(rng.random(nr))
        # Check exact support inequalities for all interior angles
        lhs = rho_cand[:, None] * sin_pos[None, :] + np.abs(z_cand)[:, None] * cos_pos[None, :]
        ok = np.all(lhs <= h_r[:, 1:] + 1e-12, axis=1)
        if np.any(ok):
            idx = remaining[ok]
            phi = 2.0 * np.pi * rng.random(idx.size)
            rc = rho_cand[ok]
            xyz[idx, 0] = (rc * np.cos(phi)).astype(np.float32)
            xyz[idx, 1] = (rc * np.sin(phi)).astype(np.float32)
            xyz[idx, 2] = z_cand[ok].astype(np.float32)
            remaining = remaining[~ok]

    H_pts = np.empty((N, n_theta), dtype=np.float32)
    for m in range(n_theta):
        H_pts[:, m] = np.interp(t_vals, t_grid, H[m]).astype(np.float32)

    return t_vals.astype(np.float32), xyz, H_pts


# ---------------------------------------------------------------------------
# 2. Fast float32 Causal Matrix Construction
# ---------------------------------------------------------------------------

def causal_matrix_flat_fast(t: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Strictly upper triangular float32 causal matrix for flat/conformally flat coords (t sorted asc)."""
    N = t.shape[0]
    r2 = np.sum(xyz * xyz, axis=1, dtype=np.float32)
    d2 = r2[:, None] + r2[None, :] - np.float32(2.0) * (xyz @ xyz.T)
    dt = t[None, :] - t[:, None]
    # Strictly upper triangular: j > i guarantees dt >= 0; require dt > 0 and dt^2 >= d2
    C = (dt > 0.0) & (dt * dt >= d2)
    return np.triu(C, k=1).astype(np.float32)


def causal_matrix_kasner_fast(
    xyz: np.ndarray, H_pts: np.ndarray, sin_t: np.ndarray, cos_t: np.ndarray, block: int = 250
) -> np.ndarray:
    """Exact strictly upper triangular float32 causal matrix for axisymmetric Kasner via support functions."""
    N = xyz.shape[0]
    n_theta = sin_t.shape[0]
    xy = xyz[:, :2]
    z = xyz[:, 2]
    xy2 = np.sum(xy * xy, axis=1, dtype=np.float32)
    C = np.zeros((N, N), dtype=np.float32)
    tol = np.float32(1e-6)
    for i0 in range(0, N, block):
        i1 = min(i0 + block, N)
        # Only need j >= i0 + 1
        j0 = i0
        xy_dot = xy[i0:i1] @ xy[j0:].T
        rho2 = xy2[i0:i1, None] + xy2[None, j0:] - np.float32(2.0) * xy_dot
        np.maximum(rho2, 0.0, out=rho2)
        rho = np.sqrt(rho2)
        dz = np.abs(z[None, j0:] - z[i0:i1, None])
        # Start with theta=0 (z bound) and theta=pi/2 (rho bound)
        ok = (dz <= (H_pts[None, j0:, 0] - H_pts[i0:i1, None, 0]) + tol) & (
            rho <= (H_pts[None, j0:, -1] - H_pts[i0:i1, None, -1]) + tol
        )
        # Enforce strictly upper triangular within block
        rows = np.arange(i1 - i0)[:, None] + i0
        cols = np.arange(N - j0)[None, :] + j0
        ok &= cols > rows
        if np.any(ok):
            rr, cc = np.nonzero(ok)
            r_sub = rho[rr, cc]
            z_sub = dz[rr, cc]
            H_i = H_pts[i0 + rr]
            H_j = H_pts[j0 + cc]
            for m in range(1, n_theta - 1):
                lhs = r_sub * sin_t[m] + z_sub * cos_t[m]
                rhs = (H_j[:, m] - H_i[:, m]) + tol
                keep = lhs <= rhs
                if not np.any(keep):
                    rr = rr[:0]
                    break
                if not np.all(keep):
                    rr = rr[keep]
                    cc = cc[keep]
                    r_sub = r_sub[keep]
                    z_sub = z_sub[keep]
                    H_i = H_i[keep]
                    H_j = H_j[keep]
            if rr.size > 0:
                C[i0 + rr, j0 + cc] = 1.0
    return C


# ---------------------------------------------------------------------------
# 3. Bridge 2 BD Estimators: K-partition ThinSplit & K->inf Rao-Blackwell
# ---------------------------------------------------------------------------

def bd_rao_blackwell_inf(C: np.ndarray, rho: float, eps: float, eval_idx: np.ndarray, ker: np.ndarray) -> float:
    """
    Exact K->infinity Rao-Blackwellized Dowker-Glaser (2013) 4D scalar curvature estimator:
      R_hat(x) = (8 / sqrt(6)) * sqrt(rho * eps) * (eps * sum_k f_4(k, eps) N_k(x) - 1)
    Sign convention: E[R_hat] = +R (Minkowski = 0, dS_4(H=1) = +12, Kasner = 0).
    Uses exact rectangular float32 BLAS C @ C[:, eval_idx] (10x faster than full C @ C).
    """
    I_eval = (C @ C[:, eval_idx]).astype(np.int32)
    prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(rho * eps)
    ker_len = len(ker)
    s_total = 0.0
    for m, x in enumerate(eval_idx):
        p_idx = np.flatnonzero(C[:, x])
        if p_idx.size == 0:
            s_total += -1.0
        else:
            k = I_eval[p_idx, m]
            np.clip(k, 0, ker_len - 1, out=k)
            s_total += eps * float(np.sum(ker[k])) - 1.0
    return prefactor * (s_total / len(eval_idx))


def bd_thinsplit_K(
    rng: np.random.Generator,
    C: np.ndarray,
    rho: float,
    eps: float,
    eval_mask: np.ndarray,
    K: int = 15,
) -> float:
    """
    Explicit K-partition Rao-Blackwellized ThinSplit using fast float32 BLAS C_sub @ C_sub[:, sub_eval].
    Each partition keeps elements independently with probability eps (sub-density rho_sub = eps * rho)
    and evaluates the un-smeared 4D BD estimator (c0=1, c1=-9, c2=16, c3=-8):
      R_hat_sub(x) = (8 / sqrt(6)) * sqrt(rho * eps) * (N0 - 9*N1 + 16*N2 - 8*N3 - 1)
    """
    N = C.shape[0]
    prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(rho * eps)
    total = 0.0
    used = 0
    for _ in range(K):
        keep = rng.random(N) < eps
        sub_idx = np.flatnonzero(keep)
        if sub_idx.size < 10:
            continue
        sub_eval = np.flatnonzero(eval_mask[sub_idx])
        if sub_eval.size == 0:
            continue
        C_sub = C[np.ix_(sub_idx, sub_idx)]
        I_sub = (C_sub @ C_sub[:, sub_eval]).astype(np.int32)
        sub_sum = 0.0
        for m, x in enumerate(sub_eval):
            p = np.flatnonzero(C_sub[:, x])
            if p.size == 0:
                sub_sum += -1.0
                continue
            k = I_sub[p, m]
            n0 = np.count_nonzero(k == 0)
            n1 = np.count_nonzero(k == 1)
            n2 = np.count_nonzero(k == 2)
            n3 = np.count_nonzero(k == 3)
            sub_sum += (n0 - 9 * n1 + 16 * n2 - 8 * n3 - 1.0)
        total += prefactor * (sub_sum / sub_eval.size)
        used += 1
    return total / max(used, 1)


def summarize_pair(name_a: str, a: np.ndarray, name_b: str, b: np.ndarray) -> dict:
    diff = float(a.mean() - b.mean())
    se_a = float(a.std(ddof=1) / np.sqrt(len(a)))
    se_b = float(b.std(ddof=1) / np.sqrt(len(b)))
    se_diff = float(np.sqrt(se_a ** 2 + se_b ** 2))
    t_res = stats.ttest_ind(a, b, equal_var=False)
    u_res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "pair": f"{name_a} vs {name_b}",
        "diff": diff,
        "se_diff": se_diff,
        "welch_t": float(t_res.statistic),
        "welch_df": float(t_res.df),
        "welch_p": float(t_res.pvalue),
        "mwu_u": float(u_res.statistic),
        "mwu_p": float(u_res.pvalue),
    }


def main():
    t_start = time.time()
    rng = np.random.default_rng(20261221)

    # =======================================================================
    # EXPERIMENT 1: High-Power Bridge 2 Pure Ricci vs Weyl Benchmark
    # =======================================================================
    N = 4000
    M = 30
    K_split = 15
    eps = 0.15
    tau = 1.0
    H_ds = 1.0
    t_c_kasner = 0.70  # t in [0.20, 1.20], K(t_c)=9.87, <K>_D ~ 19.6 (comparable to dS_4 K=24)

    V_mink = float(np.pi * (tau ** 4) / 24.0)
    ds = ds4_diamond_setup(tau=tau, H=H_ds)
    ks_b2 = kasner_diamond_setup(t_c_kasner - tau / 2.0, t_c_kasner + tau / 2.0, n_t=2001, n_theta=24, n_z=96)

    rho_mink = N / V_mink
    rho_ds = N / ds["V"]
    rho_ks = N / ks_b2["V"]

    ker = f4_kernel(N, eps)

    # Thick past buffer: evaluate BD on upper region tau_from_p in [0.60, 0.95] (i.e. t - t_c in [0.10, 0.45])
    ev_lo_rel = 0.10
    ev_hi_rel = 0.45

    print("=== EXPERIMENT 1: Bridge 2 Pure Ricci vs Weyl (Exact Proper-Time-Matched Diamonds) ===")
    print(f"Params: N={N}, M={M}, K={K_split}, eps={eps}, tau={tau}, eval_rel=[{ev_lo_rel}, {ev_hi_rel}] (past depth >= 0.60*tau)")
    print(f"Volumes: V_Mink={V_mink:.6f}, V_dS4={ds['V']:.6f} ({ds['V']/V_mink:.4f}x), V_Kasner={ks_b2['V']:.6f} ({ks_b2['V']/V_mink:.4f}x)")
    print(f"Kasner t_c={t_c_kasner:.2f} [{ks_b2['t_p']:.2f}, {ks_b2['t_q']:.2f}]: R=0, K(t_c)={ks_b2['K_tc']:.3f}, <K>_D={ks_b2['K_avg']:.3f}")
    print(f"dS_4 H={H_ds:.2f}: R=12.000, K=24.000, C^2=0.000")
    print()

    res = {
        g: {"ts_K": np.empty(M), "rb_inf": np.empty(M), "r_ord": np.empty(M), "n_eval": np.empty(M)}
        for g in ["Minkowski", "dS_4", "Kasner"]
    }

    t_e1 = time.time()
    for i in range(M):
        # 1. Minkowski
        tM, xyzM = sprinkle_minkowski_diamond(rng, N, tau)
        CM = causal_matrix_flat_fast(tM, xyzM)
        maskM = (tM >= ev_lo_rel) & (tM <= ev_hi_rel)
        idxM = np.flatnonzero(maskM)
        res["Minkowski"]["r_ord"][i] = 2.0 * float(CM.sum()) / (N * (N - 1))
        res["Minkowski"]["n_eval"][i] = idxM.size
        res["Minkowski"]["rb_inf"][i] = bd_rao_blackwell_inf(CM, rho_mink, eps, idxM, ker)
        res["Minkowski"]["ts_K"][i] = bd_thinsplit_K(rng, CM, rho_mink, eps, maskM, K=K_split)

        # 2. dS_4
        eta_d, xyz_d, t_d = sprinkle_ds4_diamond(rng, N, ds)
        Cd = causal_matrix_flat_fast(eta_d, xyz_d)
        mask_d = (t_d >= ev_lo_rel) & (t_d <= ev_hi_rel)
        idx_d = np.flatnonzero(mask_d)
        res["dS_4"]["r_ord"][i] = 2.0 * float(Cd.sum()) / (N * (N - 1))
        res["dS_4"]["n_eval"][i] = idx_d.size
        res["dS_4"]["rb_inf"][i] = bd_rao_blackwell_inf(Cd, rho_ds, eps, idx_d, ker)
        res["dS_4"]["ts_K"][i] = bd_thinsplit_K(rng, Cd, rho_ds, eps, mask_d, K=K_split)

        # 3. Kasner
        tK, xyzK, H_pts = sprinkle_kasner_diamond(rng, N, ks_b2)
        CK = causal_matrix_kasner_fast(xyzK, H_pts, ks_b2["sin_t"], ks_b2["cos_t"])
        maskK = (tK >= t_c_kasner + ev_lo_rel) & (tK <= t_c_kasner + ev_hi_rel)
        idxK = np.flatnonzero(maskK)
        res["Kasner"]["r_ord"][i] = 2.0 * float(CK.sum()) / (N * (N - 1))
        res["Kasner"]["n_eval"][i] = idxK.size
        res["Kasner"]["rb_inf"][i] = bd_rao_blackwell_inf(CK, rho_ks, eps, idxK, ker)
        res["Kasner"]["ts_K"][i] = bd_thinsplit_K(rng, CK, rho_ks, eps, maskK, K=K_split)

        if (i + 1) % 5 == 0 or i == 0:
            elapsed = time.time() - t_e1
            print(f"  Completed {i+1}/{M} sprinklings ({elapsed:.1f}s elapsed, {elapsed/(i+1):.2f}s/set)", flush=True)

    e1_summary = {"ts_K": {}, "rb_inf": {}, "r_ord": {}, "pairs_ts_K": [], "pairs_rb_inf": []}
    for est_key, label in [("ts_K", f"ThinSplit K={K_split}"), ("rb_inf", "Rao-Blackwell K->inf (DG exact)")]:
        print(f"\n--- Results: {label} (eps={eps}) ---")
        for g in ["Minkowski", "dS_4", "Kasner"]:
            arr = res[g][est_key]
            mean = float(arr.mean())
            se = float(arr.std(ddof=1) / np.sqrt(M))
            target = 12.0 if g == "dS_4" else 0.0
            t1, p1 = stats.ttest_1samp(arr, target)
            e1_summary[est_key][g] = {
                "mean": mean,
                "se": se,
                "std": float(arr.std(ddof=1)),
                "n_eval_mean": float(res[g]["n_eval"].mean()),
                "target": target,
                "t_vs_target": float(t1),
                "p_vs_target": float(p1),
            }
            print(f"  {g:10s}: R_hat = {mean:+7.3f} +/- {se:5.3f} (target {target:+5.1f}, t={t1:+6.2f}, p={p1:.4g}, <n_eval>={res[g]['n_eval'].mean():.1f})")

        pairs = [
            summarize_pair("dS_4", res["dS_4"][est_key], "Minkowski", res["Minkowski"][est_key]),
            summarize_pair("dS_4", res["dS_4"][est_key], "Kasner", res["Kasner"][est_key]),
            summarize_pair("Kasner", res["Kasner"][est_key], "Minkowski", res["Minkowski"][est_key]),
        ]
        e1_summary[f"pairs_{est_key}"] = pairs
        for pr in pairs:
            print(
                f"  {pr['pair']:22s}: diff={pr['diff']:+7.3f} +/- {pr['se_diff']:5.3f} | "
                f"Welch t={pr['welch_t']:+6.2f} (df={pr['welch_df']:.1f}, p={pr['welch_p']:.4g}) | "
                f"MWU p={pr['mwu_p']:.4g}"
            )

    print("\n--- Ordering fractions r(tau) in Experiment 1 diamonds (N=4000, M=30) ---")
    for g in ["Minkowski", "dS_4", "Kasner"]:
        arr = res[g]["r_ord"]
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / np.sqrt(M))
        e1_summary["r_ord"][g] = {"mean": mean, "se": se}
        print(f"  {g:10s}: r = {mean:.6f} +/- {se:.6f} (shift vs 0.100000 = {mean-0.1:+.6f})")

    # =======================================================================
    # EXPERIMENT 2: Artifact-Free Myrheim-Meyer O(tau^4 K) Weyl Scaling Test
    # =======================================================================
    print("\n=== EXPERIMENT 2: Artifact-Free Myrheim-Meyer O(tau^4 K) Weyl Scaling Test ===")
    N_mm = 2000
    M_mm = 20
    t_centers = [1.50, 1.00, 0.70, 0.55]
    mm_results = []
    # Also compute exact Minkowski baseline at N_mm=2000, M_mm=20 for apples-to-apples
    r_mink_mm = np.empty(M_mm)
    for i in range(M_mm):
        tM, xyzM = sprinkle_minkowski_diamond(rng, N_mm, tau)
        CM = causal_matrix_flat_fast(tM, xyzM)
        r_mink_mm[i] = 2.0 * float(CM.sum()) / (N_mm * (N_mm - 1))
    print(f"  Minkowski ctrl (N={N_mm}, M={M_mm}): r={r_mink_mm.mean():.6f} +/- {r_mink_mm.std(ddof=1)/np.sqrt(M_mm):.6f} (exact theory 0.100000)")

    for tc in t_centers:
        ks = kasner_diamond_setup(tc - tau / 2.0, tc + tau / 2.0, n_t=2001, n_theta=24, n_z=96)
        r_arr = np.empty(M_mm)
        for i in range(M_mm):
            tK, xyzK, H_pts = sprinkle_kasner_diamond(rng, N_mm, ks)
            CK = causal_matrix_kasner_fast(xyzK, H_pts, ks["sin_t"], ks["cos_t"])
            r_arr[i] = 2.0 * float(CK.sum()) / (N_mm * (N_mm - 1))
        mean = float(r_arr.mean())
        se = float(r_arr.std(ddof=1) / np.sqrt(M_mm))
        rel_shift = (mean - 0.1) / 0.1
        rel_se = se / 0.1
        t_stat, p_val = stats.ttest_1samp(r_arr, 0.1)
        mm_results.append({
            "t_c": tc,
            "t_p": ks["t_p"],
            "t_q": ks["t_q"],
            "V_ratio": ks["V"] / V_mink,
            "K_tc": ks["K_tc"],
            "K_avg": ks["K_avg"],
            "r_mean": mean,
            "r_se": se,
            "dr": mean - 0.1,
            "dr_over_rM": rel_shift,
            "se_over_rM": rel_se,
            "t_vs_rM": float(t_stat),
            "p_vs_rM": float(p_val),
        })
        print(
            f"  t_c={tc:.2f} [{ks['t_p']:.2f},{ks['t_q']:.2f}] K(t_c)={ks['K_tc']:6.3f} <K>_D={ks['K_avg']:7.3f} "
            f"| r={mean:.6f} +/- {se:.6f} | dr/rM={rel_shift:+.4f} +/- {rel_se:.4f} (t={t_stat:+.2f}, p={p_val:.4g})",
            flush=True,
        )

    # Fit WLS linear scaling: dr/rM = a + c4 * (tau^4 * K) and zero-intercept dr/rM = c4 * (tau^4 * K)
    y = np.array([d["dr_over_rM"] for d in mm_results])
    sy = np.array([d["se_over_rM"] for d in mm_results])
    w = 1.0 / (sy ** 2)
    reg_fits = {}
    for x_key in ["K_tc", "K_avg"]:
        x = np.array([d[x_key] for d in mm_results])
        # Zero-intercept WLS
        denom = np.sum(w * x * x)
        c4_0 = float(np.sum(w * x * y) / denom)
        se_c4_0 = float(np.sqrt(1.0 / denom))
        chi2_0 = float(np.sum(w * ((y - c4_0 * x) ** 2)))
        t_c4_0 = c4_0 / se_c4_0
        p_c4_0 = float(2.0 * (1.0 - stats.norm.cdf(abs(t_c4_0))))
        ub95_c4_0 = float(abs(c4_0) + 1.96 * se_c4_0)

        # With intercept WLS
        W = np.sum(w)
        Wx = np.sum(w * x)
        Wy = np.sum(w * y)
        Wxx = np.sum(w * x * x)
        Wxy = np.sum(w * x * y)
        det = W * Wxx - Wx * Wx
        a_1 = float((Wxx * Wy - Wx * Wxy) / det)
        c4_1 = float((W * Wxy - Wx * Wy) / det)
        se_a_1 = float(np.sqrt(Wxx / det))
        se_c4_1 = float(np.sqrt(W / det))
        chi2_1 = float(np.sum(w * ((y - a_1 - c4_1 * x) ** 2)))
        t_c4_1 = c4_1 / se_c4_1
        p_c4_1 = float(2.0 * (1.0 - stats.norm.cdf(abs(t_c4_1))))
        reg_fits[x_key] = {
            "zero_int": {"c4": c4_0, "se": se_c4_0, "z": t_c4_0, "p": p_c4_0, "chi2_dof3": chi2_0, "abs_ub95": ub95_c4_0},
            "with_int": {"a": a_1, "se_a": se_a_1, "c4": c4_1, "se_c4": se_c4_1, "z_c4": t_c4_1, "p_c4": p_c4_1, "chi2_dof2": chi2_1},
        }
        print(f"\n  WLS Fit vs tau^4*{x_key}:")
        print(f"    Zero-intercept: c4 = {c4_0:+.3e} +/- {se_c4_0:.3e} (z={t_c4_0:+.2f}, p={p_c4_0:.4g}, chi2={chi2_0:.2f}/3, 95% CL |c4| <= {ub95_c4_0:.3e})")
        print(f"    With-intercept: a = {a_1:+.4f} +/- {se_a_1:.4f}, c4 = {c4_1:+.3e} +/- {se_c4_1:.3e} (z={t_c4_1:+.2f}, p={p_c4_1:.4g}, chi2={chi2_1:.2f}/2)")

    total_time = time.time() - t_start
    print(f"\nTotal runtime: {total_time:.1f}s")

    out = {
        "params": {"N": N, "M": M, "K_split": K_split, "eps": eps, "tau": tau, "H_ds": H_ds, "t_c_kasner": t_c_kasner},
        "volumes": {"V_mink": V_mink, "V_ds4": ds["V"], "V_kasner": ks_b2["V"]},
        "kasner_b2": {"K_tc": ks_b2["K_tc"], "K_avg": ks_b2["K_avg"], "t_p": ks_b2["t_p"], "t_q": ks_b2["t_q"]},
        "experiment1": e1_summary,
        "experiment2": {
            "N_mm": N_mm,
            "M_mm": M_mm,
            "minkowski_ctrl": {"mean": float(r_mink_mm.mean()), "se": float(r_mink_mm.std(ddof=1) / np.sqrt(M_mm))},
            "regimes": mm_results,
            "fits": reg_fits,
        },
        "total_runtime_s": total_time,
    }
    with open("wave13_agent4_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved wave13_agent4_results.json")


if __name__ == "__main__":
    main()
