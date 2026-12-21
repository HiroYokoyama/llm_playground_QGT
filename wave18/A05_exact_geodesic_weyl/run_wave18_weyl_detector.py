"""
Wave 18 Agent 5: Exact Null Ray-Tracing 4D Schwarzschild Causal-Set Weyl Detector.

Eliminates the Wave 17 1-mode Fermat approximation error by using the exact
isotropic-coordinate optical travel time ratio lookup table (36x36x36,
cubic spline interpolation verified to max rel error 2.7e-5 across the diamond).

Runs matched ensembles (N=3000, M=40 realizations per tau) for:
  - tau in {1.50, 1.80, 2.00, 2.20, 2.40}
  - M/rho0 = 0.40, rho0 = 1.0 (isotropic coordinates; rho_H = 0.20, rho_ph = 0.7464)
  - Exact-geodesic Schwarzschild vs 1-mode Fermat Schwarzschild vs Flat Minkowski

Computes for every realization:
  - n_links (Hasse diagram edge count)
  - r_global (causal ordering fraction)
  - a_mid (uncapped intrinsic mid-cut link count)
  - spec_sym_l1_l3  = log(lambda_1 / lambda_3) of symmetrized causal link operator (L + L^T)
  - spec_past_l1_l3 = log(lambda_1 / lambda_3) of past-overlap link operator (L^T L)
  - Raw Welch t-stat and p-value (Schwarzschild vs Minkowski)
  - Jointly residualized (OLS on [1, n_links, r_global, a_mid]) Welch t-stat and p-value
  - Direct pair-level comparison: max/mean Fermat travel-time error and causal-relation flip rate
"""

import json
import time
import numpy as np
from scipy import integrate, stats
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates, spline_filter
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh


class FastExactSchwarzschild:
    def __init__(self, table_path="schwarzschild_exact_table.npz"):
        data = np.load(table_path)
        self.M = float(data["M"])
        self.rho0 = float(data["rho0"])
        self.r_grid = data["r_grid"]
        self.th_grid = data["th_grid"]
        self.ratio = data["ratio"]
        self.ratio_coeffs = spline_filter(self.ratio, order=3, mode="nearest")
        self.rho_H = self.M / 2.0
        self.rho_ph = (2.0 + np.sqrt(3.0)) * self.M / 2.0
        self.r_s0 = self.rho0 * (1.0 + self.M / (2.0 * self.rho0)) ** 2
        self.sqrt_K0 = 4.0 * np.sqrt(3.0) * self.M / (self.r_s0 ** 3)
        self.lapse0 = self.lapse(self.rho0)

        # Precompute 1D mapping arrays for fast non-uniform th_grid interpolation
        self.r_min = float(self.r_grid[0])
        self.r_max = float(self.r_grid[-1])
        self.n_r = len(self.r_grid)
        self.dr = (self.r_max - self.r_min) / (self.n_r - 1)
        self.n_th = len(self.th_grid)

        # Precompute Gauss-Legendre 8-node rule for fast vectorized Fermat-1 quadrature
        s, w = np.polynomial.legendre.leggauss(8)
        self.gl_s = 0.5 * (s + 1.0)
        self.gl_w = 0.5 * w

        # Precompute exact cubic spline interpolator for single-point / small-batch boundary checks
        self._interp_cub = RegularGridInterpolator(
            (self.r_grid, self.r_grid, self.th_grid),
            self.ratio,
            method="cubic",
            bounds_error=False,
            fill_value=None,
        )

    def n_idx(self, rho):
        u = self.M / (2.0 * rho)
        return (1.0 + u) ** 3 / (1.0 - u)

    def lapse(self, rho):
        u = self.M / (2.0 * rho)
        return (1.0 - u) / (1.0 + u)

    def sqrt_neg_g(self, rho):
        u = self.M / (2.0 * rho)
        return (1.0 - u) * (1.0 + u) ** 5

    def _th_to_idx(self, th):
        # th_grid = pi * (0.25 * u + 0.75 * u^2), u in [0, 1]
        # Solve 0.75 u^2 + 0.25 u - th/pi = 0
        c = np.clip(th / np.pi, 0.0, 1.0)
        u = (-0.25 + np.sqrt(0.0625 + 3.0 * c)) / 1.5
        return u * (self.n_th - 1)

    def eval_ratio_fast(self, r1, r2, th):
        i1 = np.clip((r1 - self.r_min) / self.dr, 0.0, self.n_r - 1.0)
        i2 = np.clip((r2 - self.r_min) / self.dr, 0.0, self.n_r - 1.0)
        k = np.clip(self._th_to_idx(th), 0.0, self.n_th - 1.0)
        coords = np.vstack([i1, i2, k])
        val = map_coordinates(self.ratio_coeffs, coords, order=3, mode="nearest", prefilter=False)
        return np.clip(val, 0.5, 1.0)

    def fermat1_batch(self, r1, r2, ct):
        L2 = r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * ct
        L = np.sqrt(np.maximum(L2, 0.0))
        acc = np.zeros_like(L)
        r1sq = r1 * r1
        r2sq = r2 * r2
        r1r2ct = 2.0 * r1 * r2 * ct
        half_M = 0.5 * self.M
        rho_min_sq = (self.rho_H + 1e-6) ** 2
        for si, wi in zip(self.gl_s, self.gl_w):
            oms = 1.0 - si
            rs2 = oms * oms * r1sq + si * si * r2sq + si * oms * r1r2ct
            rs = np.sqrt(np.maximum(rs2, rho_min_sq))
            u = half_M / rs
            acc += wi * (1.0 + u) ** 3 / (1.0 - u)
        return L * acc

    def travel_times_batch(self, x1, y1, z1, r1, x2, y2, z2, r2, need_exact=True):
        """Return (T_fermat1, T_exact) for arrays of pairs."""
        dot = x1 * x2 + y1 * y2 + z1 * z2
        ct = np.clip(dot / np.maximum(r1 * r2, 1e-30), -1.0, 1.0)
        t_f1 = self.fermat1_batch(r1, r2, ct)
        if not need_exact:
            return t_f1, None
        th = np.arccos(ct)
        rat = self.eval_ratio_fast(r1, r2, th)
        return t_f1, t_f1 * rat

    def radial_opt_time(self, r1, r2):
        val, _ = integrate.quad(self.n_idx, min(r1, r2), max(r1, r2), epsabs=1e-11, epsrel=1e-11)
        return val

    def diamond_bounds(self, tau):
        T_prop = tau / 2.0
        dt_half = T_prop / self.lapse0
        # Solve radial optical time from rho0 = dt_half
        from scipy import optimize
        rho_min = optimize.brentq(lambda r: self.radial_opt_time(r, self.rho0) - dt_half, self.rho_H + 1e-5, self.rho0)
        rho_max = optimize.brentq(lambda r: self.radial_opt_time(self.rho0, r) - dt_half, self.rho0, 8.0)
        # Max transverse extent y, z in diamond: approx dt_half / n(rho_min_eff)
        # Safe bounding box for rejection sampling:
        max_yz = dt_half / self.n_idx(self.rho0) * 1.15
        return dt_half, rho_min, rho_max, max_yz

    def sample_schwarzschild_diamond(self, tau, N, rng):
        """
        Sample exactly N points uniformly w.r.t. exact 4D Schwarzschild volume
        sqrt(-g) dt dx dy dz inside the exact causal diamond D(p, q).
        """
        dt_half, rho_min, rho_max, max_yz = self.diamond_bounds(tau)
        # Tips at (t = +/- dt_half, x = rho0, y = 0, z = 0)
        max_vol = float(self.sqrt_neg_g(rho_max))  # strictly increasing with rho!

        pts = []
        n_acc = 0
        # Use larger batches for efficiency
        batch_size = max(4 * N, 12000)
        while n_acc < N:
            t = rng.uniform(-dt_half, dt_half, size=batch_size)
            # Tighter radial bounding cone using min possible n(rho_max)
            n_lo = self.n_idx(rho_max)
            rem_t = dt_half - np.abs(t)
            # Sample in box around tip
            x = rng.uniform(rho_min, rho_max, size=batch_size)
            y = rng.uniform(-max_yz, max_yz, size=batch_size)
            z = rng.uniform(-max_yz, max_yz, size=batch_size)
            r = np.sqrt(x * x + y * y + z * z)
            # Quick spatial filter
            valid = (r >= rho_min) & (r <= rho_max)
            # Distance from tip (rho0, 0, 0)
            L_tip = np.sqrt((x - self.rho0) ** 2 + y * y + z * z)
            valid &= (n_lo * L_tip <= rem_t)
            # Volume rejection
            u_rej = rng.uniform(0.0, max_vol, size=batch_size)
            valid &= (u_rej <= self.sqrt_neg_g(np.maximum(r, self.rho_H + 1e-4)))

            idx = np.nonzero(valid)[0]
            if len(idx) == 0:
                continue
            x_c, y_c, z_c, r_c, t_c = x[idx], y[idx], z[idx], r[idx], t[idx]
            rem_c = dt_half - np.abs(t_c)
            # Exact causal membership from p and q: T_exact(x, tip) <= dt_half - |t|
            ct_c = np.clip(x_c / r_c, -1.0, 1.0)
            th_c = np.arccos(ct_c)
            t_f1 = self.fermat1_batch(r_c, np.full_like(r_c, self.rho0), ct_c)
            rat = self.eval_ratio_fast(r_c, np.full_like(r_c, self.rho0), th_c)
            t_ex = t_f1 * rat
            in_diam = t_ex <= rem_c
            if np.any(in_diam):
                arr = np.column_stack([t_c[in_diam], x_c[in_diam], y_c[in_diam], z_c[in_diam], r_c[in_diam]])
                pts.append(arr)
                n_acc += arr.shape[0]

        pts = np.vstack(pts)[:N]
        # Sort by coordinate time ascending
        order = np.argsort(pts[:, 0])
        return pts[order]

    def build_causal_matrices(self, pts):
        """
        Build BOTH exact-geodesic and 1-mode Fermat causal adjacency matrices
        (strictly upper triangular, uint8) on the SAME point cloud `pts`.
        Also return pair-level Fermat error stats (mean, max, flip_count).
        """
        N = pts.shape[0]
        t = pts[:, 0]
        x, y, z, r = pts[:, 1], pts[:, 2], pts[:, 3], pts[:, 4]
        n_r = self.n_idx(r)

        C_ex = np.zeros((N, N), dtype=np.uint8)
        C_f1 = np.zeros((N, N), dtype=np.uint8)

        # Compute exact upper/lower bounds to skip ~80-90% of pairs cleanly
        # Process row by row in vectorized fashion over j > i
        max_err = 0.0
        sum_err = 0.0
        cnt_err = 0
        flips = 0

        for i in range(N - 1):
            dt = t[i + 1:] - t[i]
            dx = x[i + 1:] - x[i]
            dy = y[i + 1:] - y[i]
            dz = z[i + 1:] - z[i]
            L = np.sqrt(dx * dx + dy * dy + dz * dz)

            r_lo = np.minimum(r[i], r[i + 1:])
            r_hi = np.maximum(r[i], r[i + 1:])
            n_lo = np.minimum(n_r[i], n_r[i + 1:])
            n_hi = np.maximum(n_r[i], n_r[i + 1:])

            # Exact lower bound: T_exact >= n_lo * L
            # Exact upper bound: T_fermat1 <= n_hi * L  =>  T_exact <= n_hi * L
            def_tl = dt >= (n_hi * L)
            def_sl = dt < (n_lo * L)
            amb = ~(def_tl | def_sl)

            row_ex = np.zeros(N - i - 1, dtype=np.uint8)
            row_f1 = np.zeros(N - i - 1, dtype=np.uint8)
            row_ex[def_tl] = 1
            row_f1[def_tl] = 1

            if np.any(amb):
                jj = np.nonzero(amb)[0] + (i + 1)
                t_f1, t_ex = self.travel_times_batch(
                    np.full(len(jj), x[i]), np.full(len(jj), y[i]),
                    np.full(len(jj), z[i]), np.full(len(jj), r[i]),
                    x[jj], y[jj], z[jj], r[jj], need_exact=True
                )
                dt_a = dt[amb]
                c_e = (dt_a >= t_ex).astype(np.uint8)
                c_f = (dt_a >= t_f1).astype(np.uint8)
                row_ex[amb] = c_e
                row_f1[amb] = c_f

                rel_err = np.abs(t_f1 - t_ex) / np.maximum(t_ex, 1e-12)
                if rel_err.size > 0:
                    me = float(rel_err.max())
                    if me > max_err:
                        max_err = me
                    sum_err += float(rel_err.sum())
                    cnt_err += rel_err.size
                    flips += int(np.sum(c_e != c_f))

            C_ex[i, i + 1:] = row_ex
            C_f1[i, i + 1:] = row_f1

        mean_err = sum_err / max(cnt_err, 1)
        return C_ex, C_f1, {"mean_fermat_err": mean_err, "max_fermat_err": max_err, "flips": flips, "amb_pairs": cnt_err}


def sample_minkowski_diamond(tau, N, rng):
    """Exact uniform Poisson sprinkling into a 4D Minkowski causal diamond of height tau."""
    T = tau / 2.0
    pts = []
    n_acc = 0
    batch_size = max(5 * N, 15000)
    while n_acc < N:
        t = rng.uniform(-T, T, size=batch_size)
        rad_max = T - np.abs(t)
        x = rng.uniform(-T, T, size=batch_size)
        y = rng.uniform(-T, T, size=batch_size)
        z = rng.uniform(-T, T, size=batch_size)
        r = np.sqrt(x * x + y * y + z * z)
        ok = r <= rad_max
        if np.any(ok):
            arr = np.column_stack([t[ok], x[ok], y[ok], z[ok]])
            pts.append(arr)
            n_acc += arr.shape[0]
    pts = np.vstack(pts)[:N]
    return pts[np.argsort(pts[:, 0])]


def build_minkowski_causal_matrix(pts):
    N = pts.shape[0]
    t, x, y, z = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    C = np.zeros((N, N), dtype=np.uint8)
    for i in range(N - 1):
        dt = t[i + 1:] - t[i]
        dx = x[i + 1:] - x[i]
        dy = y[i + 1:] - y[i]
        dz = z[i + 1:] - z[i]
        C[i, i + 1:] = (dt * dt >= dx * dx + dy * dy + dz * dz).astype(np.uint8)
    return C


def compute_observables(C):
    """
    Compute pure intrinsic causal-set observables from strictly upper-triangular C:
      - n_links: total Hasse links
      - r_global: ordering fraction 2 * R / (N*(N-1))
      - a_mid: uncapped intrinsic mid-cut link count (links from v- <= v+ to v- > v+)
      - spec_sym_l1_l3: log(lambda_1 / lambda_3) of L + L^T
      - spec_past_l1_l3: log(lambda_1 / lambda_3) of L^T L
    """
    N = C.shape[0]
    Cf = C.astype(np.float32)
    r_total = float(Cf.sum())
    r_global = 2.0 * r_total / (N * (N - 1))

    # Hasse links: C_2 = C @ C, link iff C=1 and C_2=0
    C2 = Cf @ Cf
    L_bin = ((C > 0) & (C2 == 0)).astype(np.float32)
    n_links = float(L_bin.sum())

    # Intrinsic past/future volumes
    v_past = C.sum(axis=0)
    v_fut = C.sum(axis=1)
    is_past_half = (v_past <= v_fut)
    # Mid-cut link count (links crossing balanced-volume surface)
    a_mid = float(L_bin[np.ix_(is_past_half, ~is_past_half)].sum())

    # Sparse spectral ratios
    L_sp = csr_matrix(L_bin)
    A_sym = L_sp + L_sp.T
    # Compute top 4 algebraic eigenvalues of symmetric matrix A_sym
    evals_sym = eigsh(A_sym, k=4, which="LA", return_eigenvectors=False, tol=1e-3)
    evals_sym = np.sort(evals_sym)[::-1]
    spec_sym_l1_l3 = float(np.log(max(evals_sym[0], 1e-9) / max(evals_sym[2], 1e-9)))

    # Past-overlap operator A_past = L^T L (symmetric positive semidefinite)
    A_past = L_sp.T @ L_sp
    evals_past = eigsh(A_past, k=4, which="LA", return_eigenvectors=False, tol=1e-3)
    evals_past = np.sort(evals_past)[::-1]
    spec_past_l1_l3 = float(np.log(max(evals_past[0], 1e-9) / max(evals_past[2], 1e-9)))

    return {
        "n_links": n_links,
        "r_global": r_global,
        "a_mid": a_mid,
        "spec_sym_l1_l3": spec_sym_l1_l3,
        "spec_past_l1_l3": spec_past_l1_l3,
    }


def welch_test(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    return float(t_stat), float(p_val), float(a.mean() - b.mean())


def joint_residualize_welch(y_curved, y_flat, X_curved, X_flat):
    """
    Jointly residualize y on [1, n_links, r_global, a_mid] by fitting OLS on the
    pooled (or flat+curved centered) covariates to test whether the metric signal
    survives controlling for n_links + r_global + a_mid simultaneously.
    """
    y = np.concatenate([y_curved, y_flat])
    X = np.vstack([X_curved, X_flat])
    # Standardize covariates for numerical stability
    X_std = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
    design = np.column_stack([np.ones(len(y)), X_std])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    nc = len(y_curved)
    return welch_test(resid[:nc], resid[nc:])


def run_benchmark(selected_taus=None, M=40, N=3000):
    solver = FastExactSchwarzschild("schwarzschild_exact_table.npz")
    taus = selected_taus if selected_taus is not None else [1.50, 1.80, 2.00, 2.20, 2.40]

    print(f"Wave 18 Agent 5: Exact Null Ray-Tracing 4D Schwarzschild Causal-Set Weyl Detector")
    print(f"M/rho0={solver.M/solver.rho0:.2f}, rho0={solver.rho0:.2f}, r_s0={solver.r_s0:.4f}, sqrt(K0)={solver.sqrt_K0:.4f}")
    print(f"N={N}, M={M} realizations per tau, taus={taus}\n", flush=True)

    all_results = {}
    t_start_all = time.time()

    for tau in taus:
        t0 = time.time()
        sk_t2 = solver.sqrt_K0 * tau * tau
        dt_h, r_lo, r_hi, _ = solver.diamond_bounds(tau)
        rng = np.random.default_rng(20261800 + int(round(tau * 100)))

        obs_ex = []
        obs_f1 = []
        obs_mk = []
        err_stats = []

        for m in range(M):
            pts_s = solver.sample_schwarzschild_diamond(tau, N, rng)
            C_ex, C_f1, es = solver.build_causal_matrices(pts_s)
            obs_ex.append(compute_observables(C_ex))
            obs_f1.append(compute_observables(C_f1))
            err_stats.append(es)

            pts_m = sample_minkowski_diamond(tau, N, rng)
            C_m = build_minkowski_causal_matrix(pts_m)
            obs_mk.append(compute_observables(C_m))

        def col(lst, k):
            return np.array([d[k] for d in lst], dtype=np.float64)

        def cov(lst):
            return np.column_stack([col(lst, "n_links"), col(lst, "r_global"), col(lst, "a_mid")])

        # Compute raw and jointly residualized Welch t / p for both spec observables
        res = {
            "tau": tau,
            "sqrtK_tau2": float(sk_t2),
            "rho_min": float(r_lo),
            "rho_max": float(r_hi),
            "N": N,
            "M": M,
            "elapsed_s": float(time.time() - t0),
            "fermat_mean_err": float(np.mean([e["mean_fermat_err"] for e in err_stats])),
            "fermat_max_err": float(np.max([e["max_fermat_err"] for e in err_stats])),
            "fermat_mean_flips": float(np.mean([e["flips"] for e in err_stats])),
            "fermat_mean_amb": float(np.mean([e["amb_pairs"] for e in err_stats])),
        }

        for tag, obs_s in [("exact", obs_ex), ("fermat1", obs_f1)]:
            tag_res = {}
            for k in ["n_links", "r_global", "a_mid", "spec_sym_l1_l3", "spec_past_l1_l3"]:
                tag_res[f"{k}_mean"] = float(col(obs_s, k).mean())
                tag_res[f"{k}_std"] = float(col(obs_s, k).std(ddof=1))
            for k in ["spec_sym_l1_l3", "spec_past_l1_l3"]:
                t_raw, p_raw, d_raw = welch_test(col(obs_s, k), col(obs_mk, k))
                t_j, p_j, d_j = joint_residualize_welch(
                    col(obs_s, k), col(obs_mk, k), cov(obs_s), cov(obs_mk)
                )
                tag_res[f"{k}_raw_t"] = t_raw
                tag_res[f"{k}_raw_p"] = p_raw
                tag_res[f"{k}_joint_t"] = t_j
                tag_res[f"{k}_joint_p"] = p_j
            res[tag] = tag_res

        res["minkowski"] = {
            f"{k}_mean": float(col(obs_mk, k).mean())
            for k in ["n_links", "r_global", "a_mid", "spec_sym_l1_l3", "spec_past_l1_l3"]
        }
        res["minkowski"].update({
            f"{k}_std": float(col(obs_mk, k).std(ddof=1))
            for k in ["n_links", "r_global", "a_mid", "spec_sym_l1_l3", "spec_past_l1_l3"]
        })

        all_results[f"tau_{tau:.2f}"] = res
        per_path = f"/working_dir/c_725c76a84f76eae8/wave18_tau_{tau:.2f}.json"
        with open(per_path, "w") as f:
            json.dump(res, f, indent=2)
        print(
            f"tau={tau:.2f} (sqrt(K)*tau^2={sk_t2:.2f}, rho=[{r_lo:.3f},{r_hi:.3f}]) "
            f"done in {res['elapsed_s']:.1f}s | "
            f"Fermat max_err={100*res['fermat_max_err']:.2f}% mean_flips={res['fermat_mean_flips']:.0f} | "
            f"a_mid(ex)={res['exact']['a_mid_mean']:.1f} | "
            f"sym_joint_t: ex={res['exact']['spec_sym_l1_l3_joint_t']:+.2f} (p={res['exact']['spec_sym_l1_l3_joint_p']:.2e}) vs "
            f"f1={res['fermat1']['spec_sym_l1_l3_joint_t']:+.2f} (p={res['fermat1']['spec_sym_l1_l3_joint_p']:.2e}) | "
            f"past_joint_t: ex={res['exact']['spec_past_l1_l3_joint_t']:+.2f} vs f1={res['fermat1']['spec_past_l1_l3_joint_t']:+.2f}",
            flush=True,
        )

    if len(taus) > 1:
        out_path = "/working_dir/c_725c76a84f76eae8/wave18_results.json"
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved all results to {out_path} (total time {time.time() - t_start_all:.1f}s)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--taus", type=float, nargs="+", default=None)
    ap.add_argument("--M", type=int, default=40)
    ap.add_argument("--N", type=int, default=3000)
    args = ap.parse_args()
    run_benchmark(selected_taus=args.taus, M=args.M, N=args.N)
