"""Wave 15 Agent 3: Non-Vacuum FLRW & Schwarzschild Optimal-Epsilon 4D BD Study.

Proper-time-matched 4D causal diamonds (tau = 1.0) across four geometries:
  (a) Flat Minkowski (R = 0, R_ab = 0, K = 0)
  (b) Matter-dominated 4D FLRW: a(t) = (t/t0)^(2/3), R(t) = 4/(3 t^2) > 0, Weyl = 0
  (c) Radiation-dominated 4D FLRW: a(t) = (t/t0)^(1/2), R(t) = 0, R_ab != 0, Weyl = 0
  (d) Weak-field 4D Schwarzschild (isotropic coordinates): R = 0, R_ab = 0, K = 48 M^2 / r^6

Evaluates Dowker-Glaser 4D BD Ricci scalar estimator R_hat(x) at eps = 0.040 and eps = 0.060
on bulk-core elements using float32 BLAS C @ C interval counting and exact f_4 LUT.
"""

import json
import time
import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Fast BLAS interval counting & exact Dowker-Glaser 4D BD estimator
# ---------------------------------------------------------------------------

def compute_interval_counts_blas(C_bool):
    """Return integer matrix I[i, j] = |{k : j < k < i}| using float32 BLAS C @ C."""
    C_f32 = C_bool.astype(np.float32, copy=False)
    I_f32 = C_f32 @ C_f32
    return np.rint(I_f32).astype(np.int32)


def make_dg4_lut(max_n, eps):
    """Precompute exact Dowker-Glaser 4D smearing kernel f_4(n, eps) lookup table."""
    n = np.arange(max_n + 1, dtype=np.float64)
    q = 1.0 - eps
    d = eps / q
    x = n * d
    poly = 1.0 - 9.0 * x + 8.0 * x * (x - d) - (4.0 / 3.0) * x * (x - d) * (x - 2.0 * d)
    # Prevent underflow warnings for large n
    with np.errstate(under="ignore"):
        lut = np.power(q, n) * poly
    return lut


def dg4_curvature_bulk(C_bool, I_int, rho, lut, eps, bulk_mask):
    """Evaluate 4D Dowker-Glaser BD Ricci scalar estimator R_hat(x) on bulk_mask.

    GR sign convention (dS_4 has R = +12 H^2 > 0):
        R_hat(x) = (8 / sqrt(6)) * sqrt(rho * eps) * (1 - eps * sum_{y < x} f_4(n(x, y), eps))
    """
    prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(rho * eps)
    C_sub = C_bool[bulk_mask]
    I_sub = I_int[bulk_mask]
    rows, cols = np.nonzero(C_sub)
    n_vals = I_sub[rows, cols]
    f_vals = lut[n_vals]
    sums = np.zeros(C_sub.shape[0], dtype=np.float64)
    np.add.at(sums, rows, f_vals)
    return prefactor * (1.0 - eps * sums)


def causal_matrix_conformally_flat(eta, xyz):
    """Exact causal matrix C[i, j] = 1 iff j < i in conformally flat coordinates."""
    N = len(eta)
    e = eta.astype(np.float32)
    x = xyz[:, 0].astype(np.float32)
    y = xyz[:, 1].astype(np.float32)
    z = xyz[:, 2].astype(np.float32)
    C = np.zeros((N, N), dtype=bool)
    chunk = 250
    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        # Since sorted by eta, only j < i1 can satisfy e[j] < e[i]
        de = e[i0:i1, None] - e[None, :i1]
        dx = x[i0:i1, None] - x[None, :i1]
        dy = y[i0:i1, None] - y[None, :i1]
        dz = z[i0:i1, None] - z[None, :i1]
        C[i0:i1, :i1] = (de > 0.0) & (de * de > dx * dx + dy * dy + dz * dz)
    return C


def ordering_fraction(C_bool):
    """Fraction of unordered pairs that are causally related: r = |C| / (N(N-1)/2)."""
    N = C_bool.shape[0]
    return float(C_bool.sum()) / (0.5 * N * (N - 1))


# ---------------------------------------------------------------------------
# Four proper-time-matched 4D causal diamond samplers (tau = 1.0)
# ---------------------------------------------------------------------------

def sample_minkowski(N, tau=1.0, rng=None):
    half = 0.5 * tau
    s = rng.choice([-1.0, 1.0], size=N)
    v = rng.random(N) ** 0.25
    t = s * half * (1.0 - v)
    R_t = half - np.abs(t)
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = R_t * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * radii[:, None]
    order = np.argsort(t)
    t, xyz = t[order], xyz[order]
    vol = (np.pi / 24.0) * (tau ** 4)
    rho = N / vol
    return t, xyz, t, rho, vol


def sample_flrw_matter(N, t0=0.60, tau=1.0, rng=None):
    """Matter-dominated 4D FLRW: a(t) = (t/t0)^(2/3), exact conformal flatness.

    Conformal time: eta = 3 t0^(2/3) t^(1/3), t = eta^3 / (27 t0^2), a(eta) = (eta / (3 t0))^2.
    Ricci scalar: R(t) = 4 / (3 t^2). Weyl = 0.
    """
    t_min = t0 - 0.5 * tau
    t_max = t0 + 0.5 * tau
    eta_min = 3.0 * (t0 ** (2.0 / 3.0)) * (t_min ** (1.0 / 3.0))
    eta_max = 3.0 * (t0 ** (2.0 / 3.0)) * (t_max ** (1.0 / 3.0))
    grid = np.linspace(eta_min, eta_max, 25001)
    r_grid = np.minimum(grid - eta_min, eta_max - grid)
    a_grid = (grid / (3.0 * t0)) ** 2
    pdf = (a_grid ** 4) * (r_grid ** 3)
    vol = (4.0 * np.pi / 3.0) * np.trapezoid(pdf, grid)
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    eta = np.interp(rng.random(N), cdf, grid)
    R_e = np.minimum(eta - eta_min, eta_max - eta)
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = R_e * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * radii[:, None]
    order = np.argsort(eta)
    eta, xyz = eta[order], xyz[order]
    t_cosmic = (eta ** 3) / (27.0 * (t0 ** 2))
    rho = N / vol
    return eta, xyz, t_cosmic, rho, vol


def sample_flrw_radiation(N, t0=0.60, tau=1.0, rng=None):
    """Radiation-dominated 4D FLRW: a(t) = (t/t0)^(1/2), exact conformal flatness.

    Conformal time: eta = 2 sqrt(t0 t), t = eta^2 / (4 t0), a(eta) = eta / (2 t0).
    Ricci scalar: R(t) = 0 identically. R_00 = 3 / (4 t^2) != 0. Weyl = 0.
    """
    t_min = t0 - 0.5 * tau
    t_max = t0 + 0.5 * tau
    eta_min = 2.0 * np.sqrt(t0 * t_min)
    eta_max = 2.0 * np.sqrt(t0 * t_max)
    grid = np.linspace(eta_min, eta_max, 25001)
    r_grid = np.minimum(grid - eta_min, eta_max - grid)
    a_grid = grid / (2.0 * t0)
    pdf = (a_grid ** 4) * (r_grid ** 3)
    vol = (4.0 * np.pi / 3.0) * np.trapezoid(pdf, grid)
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    eta = np.interp(rng.random(N), cdf, grid)
    R_e = np.minimum(eta - eta_min, eta_max - eta)
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = R_e * (rng.random(N) ** (1.0 / 3.0))
    xyz = dirs * radii[:, None]
    order = np.argsort(eta)
    eta, xyz = eta[order], xyz[order]
    t_cosmic = (eta ** 2) / (4.0 * t0)
    rho = N / vol
    return eta, xyz, t_cosmic, rho, vol


def schw_slowness(r_iso, M):
    """Exact isotropic Schwarzschild coordinate light-travel slowness n(r) = dt/d|x|."""
    u = M / (2.0 * r_iso)
    return ((1.0 + u) ** 3) / (1.0 - u)


def schw_sqrt_neg_g(r_iso, M):
    """Exact isotropic Schwarzschild proper 4-volume density sqrt(-g)."""
    u = M / (2.0 * r_iso)
    return (1.0 - u) * ((1.0 + u) ** 5)


def schw_light_time_1d(p1, p2, M):
    """3-point Simpson Shapiro light-travel time between points p1, p2 (shape (..., 3))."""
    d = np.linalg.norm(p2 - p1, axis=-1)
    r1 = np.linalg.norm(p1, axis=-1)
    r2 = np.linalg.norm(p2, axis=-1)
    rm = np.linalg.norm(0.5 * (p1 + p2), axis=-1)
    n_avg = (schw_slowness(r1, M) + 4.0 * schw_slowness(rm, M) + schw_slowness(r2, M)) / 6.0
    return d * n_avg


def sample_schwarzschild_diamond(N, r0=2.0, M=0.10, tau=1.0, rng=None):
    """Exact-vacuum weak-field 4D Schwarzschild causal diamond in isotropic coordinates.

    Centered at (t=0, x=r0, y=0, z=0), proper time tau along static worldline x=r0.
    Exact vacuum: R = 0, R_ab = 0 identically. Non-zero Weyl: K = 48 M^2 / r^6.
    """
    u0 = M / (2.0 * r0)
    lapse0 = (1.0 - u0) / (1.0 + u0)
    half_t = (0.5 * tau) / lapse0
    center = np.array([r0, 0.0, 0.0], dtype=np.float64)
    # Bounding box for spatial offset dx, dy, dz inside diamond
    n0 = schw_slowness(r0, M)
    R_box = (half_t / n0) * 1.15  # generous margin for weaker field at larger r
    # Compute max sqrt(-g) in bounding sphere (smallest r = r0 - R_box)
    r_min_bound = r0 - R_box
    w_max = schw_sqrt_neg_g(r_min_bound, M)
    box_vol = (2.0 * half_t) * ((2.0 * R_box) ** 3)

    t_acc = []
    xyz_acc = []
    n_total_tried = 0
    n_accepted = 0
    batch = max(4 * N, 16000)

    while n_accepted < N:
        tb = rng.uniform(-half_t, half_t, size=batch)
        dxyz = rng.uniform(-R_box, R_box, size=(batch, 3))
        pos = center[None, :] + dxyz
        # Causal diamond membership: T(p_-, x) < t - (-half_t) and T(x, p_+) < half_t - t
        T_p = schw_light_time_1d(center[None, :], pos, M)
        in_diam = (T_p < (tb + half_t)) & (T_p < (half_t - tb))
        n_total_tried += batch
        if np.any(in_diam):
            tb_in = tb[in_diam]
            pos_in = pos[in_diam]
            r_in = np.linalg.norm(pos_in, axis=1)
            w = schw_sqrt_neg_g(r_in, M) / w_max
            keep = rng.random(len(w)) < w
            if np.any(keep):
                t_acc.append(tb_in[keep])
                xyz_acc.append(pos_in[keep])
                n_accepted += int(keep.sum())

    # Estimate exact proper 4-volume via Monte Carlo integration from the exact same trials
    vol = box_vol * w_max * (n_accepted / n_total_tried)
    t_all = np.concatenate(t_acc)[:N]
    xyz_all = np.concatenate(xyz_acc, axis=0)[:N]
    order = np.argsort(t_all)
    t_all, xyz_all = t_all[order], xyz_all[order]
    rho = N / vol
    return t_all, xyz_all, t_all, rho, vol


def causal_matrix_schwarzschild(t, xyz, M):
    """Exact Shapiro-delay causal matrix (float32 3-point Simpson) for Schwarzschild."""
    N = len(t)
    t32 = t.astype(np.float32)
    x = xyz[:, 0].astype(np.float32)
    y = xyz[:, 1].astype(np.float32)
    z = xyz[:, 2].astype(np.float32)
    M32 = np.float32(M)
    half_M = np.float32(0.5 * M)

    # Precompute n(r_i)
    r = np.sqrt(x * x + y * y + z * z)
    u = half_M / r
    n_i = ((np.float32(1.0) + u) ** 3) / (np.float32(1.0) - u)

    C = np.zeros((N, N), dtype=bool)
    chunk = 250
    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        dt_c = t32[i0:i1, None] - t32[None, :i1]
        dx = x[i0:i1, None] - x[None, :i1]
        dy = y[i0:i1, None] - y[None, :i1]
        dz = z[i0:i1, None] - z[None, :i1]
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)
        mx = np.float32(0.5) * (x[i0:i1, None] + x[None, :i1])
        my = np.float32(0.5) * (y[i0:i1, None] + y[None, :i1])
        mz = np.float32(0.5) * (z[i0:i1, None] + z[None, :i1])
        rm = np.sqrt(mx * mx + my * my + mz * mz)
        um = half_M / rm
        nm = ((np.float32(1.0) + um) ** 3) / (np.float32(1.0) - um)
        n_avg = (n_i[i0:i1, None] + np.float32(4.0) * nm + n_i[None, :i1]) / np.float32(6.0)
        C[i0:i1, :i1] = (dt_c > 0.0) & (dt_c > dist * n_avg)
    return C


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def welch_test(a, b):
    """Return Welch t-statistic, two-sided p-value, and difference of means."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    res = stats.ttest_ind(a, b, equal_var=False)
    return float(a.mean() - b.mean()), float(res.statistic), float(res.pvalue)


def one_sample_t(a, mu0=0.0):
    a = np.asarray(a, dtype=np.float64)
    res = stats.ttest_1samp(a, mu0)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a))), float(res.statistic), float(res.pvalue)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    N = 3000
    M = 35
    tau = 1.0
    eps_list = [0.040, 0.060]
    bulk_past_frac = 0.08  # past_count >= 320 at N=4000 => (1-0.04)^320 ~ 2e-6
    t0_flrw = 0.60
    r0_schw = 2.0
    M_schw = 0.10

    # Exact Schwarzschild Kretschmann at r0 (convert isotropic r0 -> areal r)
    r_areal0 = r0_schw * (1.0 + M_schw / (2.0 * r0_schw)) ** 2
    K_schw0 = 48.0 * (M_schw ** 2) / (r_areal0 ** 6)

    # Exact continuum volume-weighted <R(t)> for matter-FLRW diamond
    t_min, t_max = t0_flrw - 0.5 * tau, t0_flrw + 0.5 * tau
    e_min = 3.0 * (t0_flrw ** (2.0 / 3.0)) * (t_min ** (1.0 / 3.0))
    e_max = 3.0 * (t0_flrw ** (2.0 / 3.0)) * (t_max ** (1.0 / 3.0))
    eg = np.linspace(e_min, e_max, 40001)
    rg = np.minimum(eg - e_min, e_max - eg)
    ag = (eg / (3.0 * t0_flrw)) ** 2
    tg = (eg ** 3) / (27.0 * (t0_flrw ** 2))
    wg = (ag ** 4) * (rg ** 3)
    R_matter_vol_avg = float(np.trapezoid(wg * (4.0 / (3.0 * tg ** 2)), eg) / np.trapezoid(wg, eg))

    print("=" * 78)
    print("WAVE 15 AGENT 3: 4D NON-VACUUM FLRW & SCHWARZSCHILD OPTIMAL-EPSILON BD")
    print("=" * 78)
    print(f"Params: N={N}, M={M}, tau={tau}, eps={eps_list}, bulk_past_frac={bulk_past_frac} (min_past={int(bulk_past_frac*N)})")
    print(f"FLRW: t0={t0_flrw}, t in [{t_min:.2f}, {t_max:.2f}]")
    print(f"  Matter-FLRW R(t0) = {4.0/(3.0*t0_flrw**2):.4f}, vol-avg <R(t)>_diamond = {R_matter_vol_avg:.4f}")
    print(f"  Rad-FLRW    R(t)  = 0.0000 identically, R_00(t0) = {3.0/(4.0*t0_flrw**2):.4f}, R_00(t_min) = {3.0/(4.0*t_min**2):.4f}")
    print(f"Schwarzschild: r_iso0={r0_schw}, M={M_schw} (M/r0={M_schw/r0_schw:.3f}), r_areal0={r_areal0:.4f}, K(r0)={K_schw0:.6f}, sqrt(K)={np.sqrt(K_schw0):.4f}")
    print("=" * 78)

    luts = {eps: make_dg4_lut(N, eps) for eps in eps_list}
    geometries = ["minkowski", "flrw_matter", "flrw_radiation", "schwarzschild"]

    results = {
        g: {
            "r_ord": [],
            "vol": [],
            "n_bulk": [],
            "R_true_bulk": [],
            "R_hat": {eps: [] for eps in eps_list},
            "sd_elem": {eps: [] for eps in eps_list},
        }
        for g in geometries
    }

    rng = np.random.default_rng(20261221)
    t_start = time.time()

    for g in geometries:
        tg0 = time.time()
        for m in range(M):
            if g == "minkowski":
                coord, xyz, t_phys, rho, vol = sample_minkowski(N, tau, rng)
                C = causal_matrix_conformally_flat(coord, xyz)
            elif g == "flrw_matter":
                coord, xyz, t_phys, rho, vol = sample_flrw_matter(N, t0_flrw, tau, rng)
                C = causal_matrix_conformally_flat(coord, xyz)
            elif g == "flrw_radiation":
                coord, xyz, t_phys, rho, vol = sample_flrw_radiation(N, t0_flrw, tau, rng)
                C = causal_matrix_conformally_flat(coord, xyz)
            elif g == "schwarzschild":
                coord, xyz, t_phys, rho, vol = sample_schwarzschild_diamond(N, r0_schw, M_schw, tau, rng)
                C = causal_matrix_schwarzschild(coord, xyz, M_schw)

            r_val = ordering_fraction(C)
            I = compute_interval_counts_blas(C)
            bulk = C.sum(axis=1) >= int(bulk_past_frac * N)

            results[g]["r_ord"].append(r_val)
            results[g]["vol"].append(vol)
            results[g]["n_bulk"].append(int(bulk.sum()))
            if g == "flrw_matter":
                results[g]["R_true_bulk"].append(float((4.0 / (3.0 * (t_phys[bulk] ** 2))).mean()))
            else:
                results[g]["R_true_bulk"].append(0.0)

            for eps in eps_list:
                r_hat = dg4_curvature_bulk(C, I, rho, luts[eps], eps, bulk)
                results[g]["R_hat"][eps].append(float(r_hat.mean()))
                results[g]["sd_elem"][eps].append(float(r_hat.std(ddof=1)))

        dt_g = time.time() - tg0
        print(f"Completed {g:15s}: M={M} realizations in {dt_g:.2f}s "
              f"(mean vol={np.mean(results[g]['vol']):.5f}, "
              f"mean r={np.mean(results[g]['r_ord']):.5f}, "
              f"mean n_bulk={np.mean(results[g]['n_bulk']):.1f})", flush=True)

    print(f"\nTotal runtime: {time.time() - t_start:.2f}s\n")

    # Summary statistics & tests
    summary = {
        "params": {
            "N": N, "M": M, "tau": tau, "eps_list": eps_list,
            "bulk_past_frac": bulk_past_frac, "t0_flrw": t0_flrw,
            "r0_schw": r0_schw, "M_schw": M_schw, "r_areal0": r_areal0,
            "K_schw0": K_schw0, "R_matter_vol_avg": R_matter_vol_avg,
        },
        "geometries": {},
        "comparisons": {},
    }

    print("--- ORDERING FRACTION r(tau=1.0) ---")
    for g in geometries:
        arr = np.array(results[g]["r_ord"])
        se = arr.std(ddof=1) / np.sqrt(M)
        print(f"  {g:15s}: mean r = {arr.mean():.6f} +/- {se:.6f} (SD={arr.std(ddof=1):.6f})")
        summary["geometries"][g] = {
            "r_ord_mean": float(arr.mean()),
            "r_ord_se": float(se),
            "vol_mean": float(np.mean(results[g]["vol"])),
            "n_bulk_mean": float(np.mean(results[g]["n_bulk"])),
            "R_true_bulk_mean": float(np.mean(results[g]["R_true_bulk"])),
            "eps": {},
        }

    for eps in eps_list:
        print(f"\n" + "-" * 78)
        print(f"RESULTS AT EPSILON = {eps:.3f}")
        print("-" * 78)
        print(f"{'Geometry':15s} | {'<R_true>_bulk':>13s} | {'<R_hat>_BD':>10s} | {'SE':>7s} | {'SD':>7s} | {'t vs 0':>7s} | {'p vs 0':>9s}")
        for g in geometries:
            arr = np.array(results[g]["R_hat"][eps])
            m_val, se_val, t0_stat, p0_val = one_sample_t(arr, 0.0)
            r_tb = float(np.mean(results[g]["R_true_bulk"]))
            print(f"{g:15s} | {r_tb:13.4f} | {m_val:+10.4f} | {se_val:7.4f} | {arr.std(ddof=1):7.4f} | {t0_stat:+7.3f} | {p0_val:9.4e}")
            summary["geometries"][g]["eps"][f"{eps:.3f}"] = {
                "mean": m_val, "se": se_val, "sd": float(arr.std(ddof=1)),
                "t_vs_0": t0_stat, "p_vs_0": p0_val,
                "mean_sd_elem": float(np.mean(results[g]["sd_elem"][eps])),
            }

        print(f"\nPairwise Welch t-tests (eps = {eps:.3f}):")
        pairs = [
            ("flrw_matter", "minkowski"),
            ("flrw_matter", "flrw_radiation"),
            ("flrw_matter", "schwarzschild"),
            ("flrw_radiation", "minkowski"),
            ("schwarzschild", "minkowski"),
            ("flrw_radiation", "schwarzschild"),
        ]
        comp_key = f"{eps:.3f}"
        summary["comparisons"][comp_key] = {}
        for g1, g2 in pairs:
            diff, t_stat, p_val = welch_test(results[g1]["R_hat"][eps], results[g2]["R_hat"][eps])
            print(f"  {g1:14s} - {g2:14s}: diff = {diff:+9.4f}, Welch t = {t_stat:+7.3f}, p = {p_val:.4e}")
            summary["comparisons"][comp_key][f"{g1}_vs_{g2}"] = {
                "diff": diff, "welch_t": t_stat, "p_value": p_val,
            }

        # Recovery accuracy for matter-FLRW
        r_m = float(np.mean(results["flrw_matter"]["R_hat"][eps]))
        r_0 = float(np.mean(results["minkowski"]["R_hat"][eps]))
        r_true_b = float(np.mean(results["flrw_matter"]["R_true_bulk"]))
        print(f"\nMatter-FLRW recovery (eps = {eps:.3f}):")
        print(f"  <R_true>_bulk = {r_true_b:.4f}, <R_true>_diamond = {R_matter_vol_avg:.4f}")
        print(f"  raw <R_hat> / <R_true>_bulk = {r_m / r_true_b:.3f}")
        print(f"  bias-subtracted (<R_hat>_m - <R_hat>_M) / <R_true>_bulk = {(r_m - r_0) / r_true_b:.3f}")

    # Save raw results and summary
    out_json = "/working_dir/c_f42a7d514a146065/wave15_results.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary JSON to {out_json}")


if __name__ == "__main__":
    main()
