"""
Wave 19 Agent 5: High-N=5000 Exact Null-Geodesic 4D Schwarzschild Causal-Set Weyl Detector.

Reuses the verified Wave 18 36x36x36 cubic B-spline exact Schwarzschild isotropic-coordinate
null-geodesic lookup table (M/rho0 = 0.40, rho0 = 1.0, max rel error 0.0027% across the diamond).

Optimizations vs Wave 18:
  - Skips building/evaluating the 1-mode Fermat causal matrix C_f1.
  - Uses float32 BLAS for Hasse link reduction (C2 = Cf @ Cf; exact for integers <= 2^24).
  - Uses scipy.sparse.linalg.LinearOperator for A_past = L^T L in Lanczos eigsh
    (zero fill-in, lower peak memory, faster matvec at N=5000).
  - Immediately frees dense intermediates (C2, Cf) between steps.
  - Stores per-realization observable arrays in JSON for full post-hoc diagnostics.
"""

import argparse
import json
import os
import time
import numpy as np
from scipy import integrate, optimize, stats
from scipy.ndimage import map_coordinates, spline_filter
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh


class FastExactSchwarzschild:
    def __init__(self, table_path="/working_dir/c_f49a150c5937693e/schwarzschild_exact_table.npz"):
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
        self.lapse0 = float(self.lapse(self.rho0))

        self.r_min = float(self.r_grid[0])
        self.r_max = float(self.r_grid[-1])
        self.n_r = len(self.r_grid)
        self.dr = (self.r_max - self.r_min) / (self.n_r - 1)
        self.n_th = len(self.th_grid)

        # Gauss-Legendre 8-node quadrature for vectorized Fermat-1 baseline factor
        s, w = np.polynomial.legendre.leggauss(8)
        self.gl_s = 0.5 * (s + 1.0)
        self.gl_w = 0.5 * w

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

    def exact_time_batch(self, x1, y1, z1, r1, x2, y2, z2, r2):
        dot = x1 * x2 + y1 * y2 + z1 * z2
        ct = np.clip(dot / np.maximum(r1 * r2, 1e-30), -1.0, 1.0)
        t_f1 = self.fermat1_batch(r1, r2, ct)
        th = np.arccos(ct)
        rat = self.eval_ratio_fast(r1, r2, th)
        return t_f1 * rat

    def radial_opt_time(self, r1, r2):
        val, _ = integrate.quad(self.n_idx, min(r1, r2), max(r1, r2), epsabs=1e-11, epsrel=1e-11)
        return val

    def diamond_bounds(self, tau):
        T_prop = tau / 2.0
        dt_half = T_prop / self.lapse0
        rho_min = optimize.brentq(lambda r: self.radial_opt_time(r, self.rho0) - dt_half, self.rho_H + 1e-5, self.rho0)
        rho_max = optimize.brentq(lambda r: self.radial_opt_time(self.rho0, r) - dt_half, self.rho0, 8.0)
        max_yz = dt_half / self.n_idx(self.rho0) * 1.15
        return dt_half, rho_min, rho_max, max_yz

    def sample_schwarzschild_diamond(self, tau, N, rng, bounds=None):
        dt_half, rho_min, rho_max, max_yz = bounds if bounds is not None else self.diamond_bounds(tau)
        max_vol = float(self.sqrt_neg_g(rho_max))
        n_lo = self.n_idx(rho_max)

        pts = []
        n_acc = 0
        batch_size = max(4 * N, 20000)
        while n_acc < N:
            t = rng.uniform(-dt_half, dt_half, size=batch_size)
            rem_t = dt_half - np.abs(t)
            x = rng.uniform(rho_min, rho_max, size=batch_size)
            y = rng.uniform(-max_yz, max_yz, size=batch_size)
            z = rng.uniform(-max_yz, max_yz, size=batch_size)
            r = np.sqrt(x * x + y * y + z * z)
            valid = (r >= rho_min) & (r <= rho_max)
            L_tip = np.sqrt((x - self.rho0) ** 2 + y * y + z * z)
            valid &= (n_lo * L_tip <= rem_t)
            u_rej = rng.uniform(0.0, max_vol, size=batch_size)
            valid &= (u_rej <= self.sqrt_neg_g(np.maximum(r, self.rho_H + 1e-4)))

            idx = np.nonzero(valid)[0]
            if len(idx) == 0:
                continue
            x_c, y_c, z_c, r_c, t_c = x[idx], y[idx], z[idx], r[idx], t[idx]
            rem_c = dt_half - np.abs(t_c)
            ct_c = np.clip(x_c / r_c, -1.0, 1.0)
            th_c = np.arccos(ct_c)
            t_f1 = self.fermat1_batch(r_c, np.full_like(r_c, self.rho0), ct_c)
            rat = self.eval_ratio_fast(r_c, np.full_like(r_c, self.rho0), th_c)
            in_diam = (t_f1 * rat) <= rem_c
            if np.any(in_diam):
                arr = np.column_stack([t_c[in_diam], x_c[in_diam], y_c[in_diam], z_c[in_diam], r_c[in_diam]])
                pts.append(arr)
                n_acc += arr.shape[0]

        pts = np.vstack(pts)[:N]
        order = np.argsort(pts[:, 0])
        return pts[order]

    def build_exact_causal_matrix(self, pts):
        """Build strictly upper-triangular exact-geodesic causal matrix C (uint8)."""
        N = pts.shape[0]
        t = pts[:, 0]
        x, y, z, r = pts[:, 1], pts[:, 2], pts[:, 3], pts[:, 4]
        n_r = self.n_idx(r)
        C_ex = np.zeros((N, N), dtype=np.uint8)

        for i in range(N - 1):
            dt = t[i + 1:] - t[i]
            dx = x[i + 1:] - x[i]
            dy = y[i + 1:] - y[i]
            dz = z[i + 1:] - z[i]
            L = np.sqrt(dx * dx + dy * dy + dz * dz)

            n_lo = np.minimum(n_r[i], n_r[i + 1:])
            n_hi = np.maximum(n_r[i], n_r[i + 1:])

            def_tl = dt >= (n_hi * L)
            def_sl = dt < (n_lo * L)
            amb = ~(def_tl | def_sl)

            row_ex = np.zeros(N - i - 1, dtype=np.uint8)
            row_ex[def_tl] = 1

            if np.any(amb):
                jj = np.nonzero(amb)[0] + (i + 1)
                t_ex = self.exact_time_batch(
                    np.full(len(jj), x[i]), np.full(len(jj), y[i]),
                    np.full(len(jj), z[i]), np.full(len(jj), r[i]),
                    x[jj], y[jj], z[jj], r[jj]
                )
                row_ex[amb] = (dt[amb] >= t_ex).astype(np.uint8)

            C_ex[i, i + 1:] = row_ex

        return C_ex


def sample_minkowski_diamond(tau, N, rng):
    T = tau / 2.0
    pts = []
    n_acc = 0
    batch_size = max(5 * N, 20000)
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


def compute_observables(C, use_linop=True):
    """
    Pure intrinsic causal-set observables from strictly upper-triangular C (uint8):
      - n_links, r_global, a_mid
      - spec_sym_l1_l3  = log(lambda_1 / lambda_3) of L + L^T
      - spec_past_l1_l3 = log(lambda_1 / lambda_3) of L^T L
    """
    N = C.shape[0]
    # Compute global ordering counts and mid-cut partition before float32 cast
    v_past = C.sum(axis=0)
    v_fut = C.sum(axis=1)
    r_total = float(v_fut.sum())
    r_global = 2.0 * r_total / (N * (N - 1))
    is_past_half = (v_past <= v_fut)

    Cf = C.astype(np.float32)
    C2 = Cf @ Cf
    del Cf
    # Binary Hasse link mask
    L_bin = (C > 0) & (C2 == 0)
    del C2

    n_links = float(L_bin.sum())
    a_mid = float(L_bin[np.ix_(is_past_half, ~is_past_half)].sum())

    # Sparse CSR representation of L (float32 for fast SpMV, or float64 for eigsh compat)
    L_sp = csr_matrix(L_bin, dtype=np.float64)
    del L_bin

    A_sym = L_sp + L_sp.T
    evals_sym = eigsh(A_sym, k=4, which="LA", return_eigenvectors=False, tol=1e-3)
    evals_sym = np.sort(evals_sym)[::-1]
    spec_sym_l1_l3 = float(np.log(max(evals_sym[0], 1e-9) / max(evals_sym[2], 1e-9)))
    del A_sym

    if use_linop:
        L_T = L_sp.T.tocsr()
        def matvec(v):
            return L_T @ (L_sp @ v)
        A_past = LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    else:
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
    y = np.concatenate([y_curved, y_flat])
    X = np.vstack([X_curved, X_flat])
    X_std = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
    design = np.column_stack([np.ones(len(y)), X_std])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    nc = len(y_curved)
    return welch_test(resid[:nc], resid[nc:])


def summarize_tau(tau, N, M, obs_ex, obs_mk, solver, bounds, elapsed_s):
    def col(lst, k):
        return np.array([d[k] for d in lst], dtype=np.float64)

    def cov(lst):
        return np.column_stack([col(lst, "n_links"), col(lst, "r_global"), col(lst, "a_mid")])

    _, r_lo, r_hi, _ = bounds
    sk_t2 = solver.sqrt_K0 * tau * tau
    res = {
        "tau": tau,
        "sqrtK_tau2": float(sk_t2),
        "rho_min": float(r_lo),
        "rho_max": float(r_hi),
        "N": N,
        "M": M,
        "elapsed_s": float(elapsed_s),
        "exact": {},
        "minkowski": {},
        "raw_records_exact": {k: col(obs_ex, k).tolist() for k in ["n_links", "r_global", "a_mid", "spec_sym_l1_l3", "spec_past_l1_l3"]},
        "raw_records_minkowski": {k: col(obs_mk, k).tolist() for k in ["n_links", "r_global", "a_mid", "spec_sym_l1_l3", "spec_past_l1_l3"]},
    }
    for k in ["n_links", "r_global", "a_mid", "spec_sym_l1_l3", "spec_past_l1_l3"]:
        res["exact"][f"{k}_mean"] = float(col(obs_ex, k).mean())
        res["exact"][f"{k}_std"] = float(col(obs_ex, k).std(ddof=1))
        res["minkowski"][f"{k}_mean"] = float(col(obs_mk, k).mean())
        res["minkowski"][f"{k}_std"] = float(col(obs_mk, k).std(ddof=1))
    for k in ["spec_sym_l1_l3", "spec_past_l1_l3"]:
        t_raw, p_raw, d_raw = welch_test(col(obs_ex, k), col(obs_mk, k))
        t_j, p_j, d_j = joint_residualize_welch(col(obs_ex, k), col(obs_mk, k), cov(obs_ex), cov(obs_mk))
        res["exact"][f"{k}_raw_t"] = t_raw
        res["exact"][f"{k}_raw_p"] = p_raw
        res["exact"][f"{k}_raw_diff"] = d_raw
        res["exact"][f"{k}_joint_t"] = t_j
        res["exact"][f"{k}_joint_p"] = p_j
        res["exact"][f"{k}_joint_diff"] = d_j
    return res


def run_bench(tau=2.40, N=5000):
    solver = FastExactSchwarzschild()
    rng = np.random.default_rng(12345)
    bounds = solver.diamond_bounds(tau)

    t0 = time.time()
    pts_s = solver.sample_schwarzschild_diamond(tau, N, rng, bounds=bounds)
    t1 = time.time()
    C_ex = solver.build_exact_causal_matrix(pts_s)
    t2 = time.time()
    obs_linop = compute_observables(C_ex, use_linop=True)
    t3 = time.time()
    obs_expl = compute_observables(C_ex, use_linop=False)
    t4 = time.time()

    pts_m = sample_minkowski_diamond(tau, N, rng)
    t5 = time.time()
    C_m = build_minkowski_causal_matrix(pts_m)
    t6 = time.time()
    obs_mk = compute_observables(C_m, use_linop=True)
    t7 = time.time()

    print(f"BENCHMARK N={N}, tau={tau:.2f}")
    print(f"  Schw sample: {t1-t0:.2f}s | build C_ex: {t2-t1:.2f}s | obs(linop): {t3-t2:.2f}s | obs(expl): {t4-t3:.2f}s")
    print(f"  Mink sample: {t5-t4:.2f}s | build C_m:  {t6-t5:.2f}s | obs(linop): {t7-t6:.2f}s")
    print(f"  Total per pair (linop): {(t3-t0)+(t7-t4):.2f}s | est M=40 single-core: {40*((t3-t0)+(t7-t4))/60:.1f} min")
    print(f"  Agreement check (linop vs explicit):")
    for k in obs_linop:
        print(f"    {k}: linop={obs_linop[k]:.8f} | expl={obs_expl[k]:.8f} | diff={abs(obs_linop[k]-obs_expl[k]):.2e}")


def run_single_tau(tau, N=5000, M=40, out_dir="/working_dir/c_f49a150c5937693e", seed_offset=0, m_start=0, m_end=None):
    os.makedirs(out_dir, exist_ok=True)
    solver = FastExactSchwarzschild()
    bounds = solver.diamond_bounds(tau)
    if m_end is None:
        m_end = M

    ckpt_path = os.path.join(out_dir, f"wave19_tau_{tau:.2f}_ckpt.jsonl")
    done = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[int(rec["m"])] = rec

    t0 = time.time()
    n_ran = 0
    print(f"START tau={tau:.2f}, N={N}, M={M}, range=[{m_start},{m_end}), already_done={len(done)}, sqrtK*tau^2={solver.sqrt_K0*tau*tau:.4f}", flush=True)
    with open(ckpt_path, "a") as ckpt_f:
        for m in range(m_start, m_end):
            if m in done:
                continue
            # Deterministic per-realization seed so chunks are reproducible & independent
            rng = np.random.default_rng(20261900 + int(round(tau * 100)) * 1000 + m + seed_offset)
            pts_s = solver.sample_schwarzschild_diamond(tau, N, rng, bounds=bounds)
            C_ex = solver.build_exact_causal_matrix(pts_s)
            o_ex = compute_observables(C_ex, use_linop=True)
            del C_ex, pts_s

            pts_m = sample_minkowski_diamond(tau, N, rng)
            C_m = build_minkowski_causal_matrix(pts_m)
            o_mk = compute_observables(C_m, use_linop=True)
            del C_m, pts_m

            rec = {"m": m, "exact": o_ex, "minkowski": o_mk}
            done[m] = rec
            ckpt_f.write(json.dumps(rec) + "\n")
            ckpt_f.flush()
            n_ran += 1

            if n_ran % 5 == 0 or m == m_end - 1:
                el = time.time() - t0
                rate = el / max(n_ran, 1)
                rem = sum(1 for k in range(m + 1, m_end) if k not in done)
                print(f"  [tau={tau:.2f}] m={m+1}/{m_end} (ran {n_ran}, {el:.1f}s, {rate:.2f}s/pair, ETA {rate*rem:.1f}s)", flush=True)

    # Assemble summary if we have all 0..M-1
    have_all = all(k in done for k in range(M))
    keys = sorted(done.keys())
    obs_ex = [done[k]["exact"] for k in keys]
    obs_mk = [done[k]["minkowski"] for k in keys]
    res = summarize_tau(tau, N, len(keys), obs_ex, obs_mk, solver, bounds, time.time() - t0)
    per_path = os.path.join(out_dir, f"wave19_tau_{tau:.2f}.json")
    with open(per_path, "w") as f:
        json.dump(res, f, indent=2)
    ex = res["exact"]
    status = "COMPLETE" if have_all else f"PARTIAL({len(keys)}/{M})"
    print(
        f"{status} tau={tau:.2f} ({len(keys)} pairs) | "
        f"sym raw_t={ex['spec_sym_l1_l3_raw_t']:+.3f} (p={ex['spec_sym_l1_l3_raw_p']:.2e}) "
        f"joint_t={ex['spec_sym_l1_l3_joint_t']:+.3f} (p={ex['spec_sym_l1_l3_joint_p']:.2e}) | "
        f"past raw_t={ex['spec_past_l1_l3_raw_t']:+.3f} (p={ex['spec_past_l1_l3_raw_p']:.2e}) "
        f"joint_t={ex['spec_past_l1_l3_joint_t']:+.3f} (p={ex['spec_past_l1_l3_joint_p']:.2e})",
        flush=True,
    )
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--taus", type=float, nargs="+", default=[2.00, 2.20, 2.40])
    ap.add_argument("--M", type=int, default=40)
    ap.add_argument("--N", type=int, default=5000)
    ap.add_argument("--m-start", type=int, default=0)
    ap.add_argument("--m-end", type=int, default=None)
    ap.add_argument("--seed-offset", type=int, default=0)
    args = ap.parse_args()
    if args.bench:
        run_bench(tau=args.taus[0], N=args.N)
    else:
        for tau in args.taus:
            run_single_tau(tau, N=args.N, M=args.M, seed_offset=args.seed_offset, m_start=args.m_start, m_end=args.m_end)
