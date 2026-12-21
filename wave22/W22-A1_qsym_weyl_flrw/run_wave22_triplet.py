"""
Wave 22 Agent 1: Quadrupolar Triplet Weyl Detector
  Q_24  = log(lambda_2 / lambda_4)
  Q_34  = log(lambda_3 / lambda_4)
  Q_sym = 0.5 * log((lambda_2 * lambda_3) / lambda_4^2) = 0.5 * (Q_24 + Q_34)

Tests exact Weyl-only detection on Schwarzschild (M/rho_0=0.40, tau=2.40) and
zero-leakage rejection on ALL conformally flat (C=0) geometries:
  (a) Minkowski
  (b) dS4 (H=0.35)
  (c) Radiation-FLRW (w=1/3, H_0=0.35)
  (d) Matter-FLRW (w=0, H_0=0.35)
  (e) Schwarzschild (M/rho_0=0.40, tau=2.40)

Pure local Python/NumPy/SciPy. Reuses Wave 19/21 exact Schwarzschild table:
  /working_dir/c_f49a150c5937693e/schwarzschild_exact_table.npz
"""

import argparse
import json
import os
import sys
import time
import numpy as np
from scipy import integrate, optimize, stats
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

sys.path.insert(0, "/working_dir/c_f49a150c5937693e")
from run_wave19_weyl_detector import FastExactSchwarzschild


class FLRWConformalDiamond:
    """
    Exact conformally flat 4D FLRW causal diamond:
      ds^2 = a(eta)^2 (-deta^2 + dx^2 + dy^2 + dz^2)
    with diamond |eta| + r <= T_eta centered at eta=0 (a(0)=1, H(0)=H0).
    Proper time between past and future tips along r=0 equals tau.
    """

    def __init__(self, kind, tau=2.40, H0=0.35):
        self.kind = kind
        self.tau = float(tau)
        self.H0 = float(H0)
        self.T_eta = self._solve_T_eta()

        # Precompute high-resolution exact marginal CDF of eta on [-T_eta, T_eta]
        # p(eta) propto a(eta)^4 * (T_eta - |eta|)^3
        self.eta_grid = np.linspace(-self.T_eta, self.T_eta, 4097)
        a_vals = self.a(self.eta_grid)
        pdf = (a_vals ** 4) * np.maximum(self.T_eta - np.abs(self.eta_grid), 0.0) ** 3
        # Trapezoidal cumulative integral
        cdf = np.zeros_like(pdf)
        d_eta = self.eta_grid[1] - self.eta_grid[0]
        cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * d_eta)
        cdf /= cdf[-1]
        self.cdf_grid = cdf

    def a(self, eta):
        eta = np.asarray(eta, dtype=np.float64)
        if self.kind == "minkowski":
            return np.ones_like(eta)
        elif self.kind == "ds4":
            # a(t) = exp(H t), eta = (1 - exp(-H t))/H => a(eta) = 1/(1 - H*eta)
            return 1.0 / (1.0 - self.H0 * eta)
        elif self.kind == "rad_flrw":
            # w=1/3: a(eta) = 1 + H0*eta
            return 1.0 + self.H0 * eta
        elif self.kind == "mat_flrw":
            # w=0: a(eta) = (1 + 0.5*H0*eta)^2
            return (1.0 + 0.5 * self.H0 * eta) ** 2
        else:
            raise ValueError(f"Unknown FLRW kind: {self.kind}")

    def _proper_height(self, T_eta):
        if self.kind == "minkowski":
            return 2.0 * T_eta
        elif self.kind == "ds4":
            return (1.0 / self.H0) * np.log((1.0 + self.H0 * T_eta) / (1.0 - self.H0 * T_eta))
        elif self.kind == "rad_flrw":
            return 2.0 * T_eta
        elif self.kind == "mat_flrw":
            return 2.0 * T_eta + (self.H0 ** 2 / 6.0) * (T_eta ** 3)
        else:
            raise ValueError(f"Unknown FLRW kind: {self.kind}")

    def _solve_T_eta(self):
        if self.kind in ("minkowski", "rad_flrw"):
            return self.tau / 2.0
        elif self.kind == "ds4":
            return np.tanh(0.5 * self.H0 * self.tau) / self.H0
        elif self.kind == "mat_flrw":
            return optimize.brentq(
                lambda T: self._proper_height(T) - self.tau,
                0.0,
                self.tau / 2.0,
                xtol=1e-13,
            )
        else:
            raise ValueError(f"Unknown FLRW kind: {self.kind}")

    def sample_diamond(self, N, rng):
        u = rng.uniform(0.0, 1.0, size=N)
        eta = np.interp(u, self.cdf_grid, self.eta_grid)
        rad_max = np.maximum(self.T_eta - np.abs(eta), 0.0)
        # Uniform in 3-ball of radius rad_max
        r = rad_max * (rng.uniform(0.0, 1.0, size=N) ** (1.0 / 3.0))
        cos_th = rng.uniform(-1.0, 1.0, size=N)
        sin_th = np.sqrt(np.maximum(1.0 - cos_th * cos_th, 0.0))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
        x = r * sin_th * np.cos(phi)
        y = r * sin_th * np.sin(phi)
        z = r * cos_th
        pts = np.column_stack([eta, x, y, z])
        return pts[np.argsort(pts[:, 0])]

    @staticmethod
    def build_causal_matrix(pts):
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


def compute_triplet_observables(C, k_eig=6, tol=1e-6):
    """
    Pure intrinsic causal-set observables from strictly upper-triangular C (uint8):
      - Covariates: n_links, r_global, a_mid
      - Top-4 eigenvalues of L + L^T: l1 >= l2 >= l3 >= l4
      - Ratios: spec_sym_l1_l3, Q_24, Q_34, Q_sym, Q_23
    """
    N = C.shape[0]
    v_past = C.sum(axis=0)
    v_fut = C.sum(axis=1)
    r_total = float(v_fut.sum())
    r_global = 2.0 * r_total / (N * (N - 1))
    is_past_half = (v_past <= v_fut)

    Cf = C.astype(np.float32)
    C2 = Cf @ Cf
    del Cf
    L_bin = (C > 0) & (C2 == 0)
    del C2

    n_links = float(L_bin.sum())
    a_mid = float(L_bin[np.ix_(is_past_half, ~is_past_half)].sum())

    L_sp = csr_matrix(L_bin, dtype=np.float64)
    del L_bin

    A_sym = L_sp + L_sp.T
    evals = eigsh(A_sym, k=k_eig, which="LA", return_eigenvectors=False, tol=tol)
    evals = np.sort(evals)[::-1]
    l1, l2, l3, l4 = [float(max(v, 1e-12)) for v in evals[:4]]
    l5 = float(max(evals[4], 1e-12)) if len(evals) > 4 else np.nan
    l6 = float(max(evals[5], 1e-12)) if len(evals) > 5 else np.nan
    del A_sym, L_sp

    return {
        "n_links": n_links,
        "r_global": r_global,
        "a_mid": a_mid,
        "l1": l1,
        "l2": l2,
        "l3": l3,
        "l4": l4,
        "l5": l5,
        "l6": l6,
        "spec_sym_l1_l3": float(np.log(l1 / l3)),
        "Q_24": float(np.log(l2 / l4)),
        "Q_34": float(np.log(l3 / l4)),
        "Q_sym": float(0.5 * np.log((l2 * l3) / (l4 * l4))),
        "Q_23": float(np.log(l2 / l3)),
    }


def welch_test(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    return float(t_stat), float(p_val), float(a.mean() - b.mean())


def joint_residualize_welch(y_test, y_ref, X_test, X_ref):
    y = np.concatenate([y_test, y_ref])
    X = np.vstack([X_test, X_ref])
    X_std = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
    design = np.column_stack([np.ones(len(y)), X_std])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    nt = len(y_test)
    return welch_test(resid[:nt], resid[nt:])


GEOM_SEED_BASE = {
    "minkowski": 22000000,
    "ds4": 22100000,
    "rad_flrw": 22200000,
    "mat_flrw": 22300000,
    "schwarzschild": 22400000,
}

OBS_KEYS = ["spec_sym_l1_l3", "Q_24", "Q_34", "Q_sym", "Q_23"]
EIG_KEYS = ["l1", "l2", "l3", "l4"]


def run_geometry(geom, N, M, out_dir, tau=2.40, H0=0.35, k_eig=6, tol=1e-6, m_start=0, m_end=None):
    os.makedirs(out_dir, exist_ok=True)
    if m_end is None:
        m_end = M
    ckpt_path = os.path.join(out_dir, f"ckpt_{geom}_N{N}.jsonl")
    done = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[int(rec["m"])] = rec

    if geom == "schwarzschild":
        solver = FastExactSchwarzschild()
        bounds = solver.diamond_bounds(tau)
        flrw = None
        print(f"INIT {geom} N={N} M={M} tau={tau:.2f} M/rho0={solver.M/solver.rho0:.2f} already_done={len(done)}", flush=True)
    else:
        flrw = FLRWConformalDiamond(geom, tau=tau, H0=H0)
        solver = None
        bounds = None
        a_lo = float(flrw.a(-flrw.T_eta))
        a_hi = float(flrw.a(+flrw.T_eta))
        print(
            f"INIT {geom} N={N} M={M} tau={tau:.2f} H0={H0:.2f} T_eta={flrw.T_eta:.4f} "
            f"a_range=[{a_lo:.4f},{a_hi:.4f}] vol_ratio={(a_hi/a_lo)**4:.2f} already_done={len(done)}",
            flush=True,
        )

    seed_base = GEOM_SEED_BASE[geom] + N * 10
    t0 = time.time()
    n_ran = 0
    with open(ckpt_path, "a") as ckpt_f:
        for m in range(m_start, m_end):
            if m in done:
                continue
            rng = np.random.default_rng(seed_base + m)
            if geom == "schwarzschild":
                pts = solver.sample_schwarzschild_diamond(tau, N, rng, bounds=bounds)
                C = solver.build_exact_causal_matrix(pts)
            else:
                pts = flrw.sample_diamond(N, rng)
                C = flrw.build_causal_matrix(pts)
            obs = compute_triplet_observables(C, k_eig=k_eig, tol=tol)
            del C, pts

            rec = {"m": m, "geom": geom, "N": N, **obs}
            done[m] = rec
            ckpt_f.write(json.dumps(rec) + "\n")
            ckpt_f.flush()
            n_ran += 1

            if n_ran % 10 == 0 or m == m_end - 1:
                el = time.time() - t0
                rate = el / max(n_ran, 1)
                rem = sum(1 for k in range(m + 1, m_end) if k not in done)
                print(
                    f"  [{geom} N={N}] m={m+1}/{m_end} (ran {n_ran}, {el:.1f}s, {rate:.2f}s/real, ETA {rate*rem:.1f}s)",
                    flush=True,
                )

    print(f"DONE {geom} N={N}: {len(done)} realizations in {ckpt_path}", flush=True)


def load_ckpt(out_dir, geom, N):
    ckpt_path = os.path.join(out_dir, f"ckpt_{geom}_N{N}.jsonl")
    if not os.path.exists(ckpt_path):
        return []
    done = {}
    with open(ckpt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done[int(rec["m"])] = rec
    return [done[k] for k in sorted(done.keys())]


def analyze_suite(out_dir, N, geoms, ref_geom="minkowski"):
    data = {g: load_ckpt(out_dir, g, N) for g in geoms}
    missing = [g for g in geoms if len(data[g]) == 0]
    if missing:
        print(f"MISSING data for N={N}: {missing}")
        return None

    def col(g, k):
        return np.array([d[k] for d in data[g]], dtype=np.float64)

    def cov(g):
        return np.column_stack([col(g, "n_links"), col(g, "r_global"), col(g, "a_mid")])

    print(f"\n==================== N={N} ANALYSIS (vs {ref_geom}) ====================")
    print("Covariate summary (mean +/- std):")
    for g in geoms:
        print(
            f"  {g:14s} (M={len(data[g]):2d}): "
            f"n_links={col(g,'n_links').mean():.1f}+/-{col(g,'n_links').std(ddof=1):.1f}  "
            f"r_glob={col(g,'r_global').mean():.5f}+/-{col(g,'r_global').std(ddof=1):.5f}  "
            f"a_mid={col(g,'a_mid').mean():.1f}+/-{col(g,'a_mid').std(ddof=1):.1f}"
        )

    print("\nTop-4 eigenvalues of L+L^T (mean +/- std, % shift vs Minkowski):")
    ref_eigs = {k: col(ref_geom, k).mean() for k in EIG_KEYS}
    for g in geoms:
        parts = []
        for k in EIG_KEYS:
            v = col(g, k)
            pct = 100.0 * (v.mean() / ref_eigs[k] - 1.0)
            if g == ref_geom:
                parts.append(f"{k}={v.mean():.3f}+/-{v.std(ddof=1):.3f}")
            else:
                t_e, _, _ = welch_test(v, col(ref_geom, k))
                parts.append(f"{k}={v.mean():.3f} ({pct:+.2f}%, t={t_e:+.2f})")
        print(f"  {g:14s}: " + " | ".join(parts))

    summary = {"N": N, "ref": ref_geom, "geoms": {}, "comparisons": {}}
    for g in geoms:
        summary["geoms"][g] = {
            "M": len(data[g]),
            **{f"{k}_mean": float(col(g, k).mean()) for k in ["n_links", "r_global", "a_mid"] + EIG_KEYS + OBS_KEYS},
            **{f"{k}_std": float(col(g, k).std(ddof=1)) for k in ["n_links", "r_global", "a_mid"] + EIG_KEYS + OBS_KEYS},
        }

    print("\nObservable Welch t-tests vs Minkowski (RAW and JOINT RESIDUALIZED against [n_links, r_global, a_mid]):")
    print(f"  {'Observable':15s} | {'Geometry':13s} | {'raw_diff':>10s} | {'raw_t':>7s} | {'raw_p':>9s} | {'jnt_diff':>10s} | {'jnt_t':>7s} | {'jnt_p':>9s}")
    print("  " + "-" * 96)
    for obs_k in OBS_KEYS:
        summary["comparisons"][obs_k] = {}
        for g in geoms:
            if g == ref_geom:
                continue
            t_r, p_r, d_r = welch_test(col(g, obs_k), col(ref_geom, obs_k))
            t_j, p_j, d_j = joint_residualize_welch(col(g, obs_k), col(ref_geom, obs_k), cov(g), cov(ref_geom))
            summary["comparisons"][obs_k][g] = {
                "raw_diff": d_r, "raw_t": t_r, "raw_p": p_r,
                "joint_diff": d_j, "joint_t": t_j, "joint_p": p_j,
            }
            print(f"  {obs_k:15s} | {g:13s} | {d_r:+10.5f} | {t_r:+7.2f} | {p_r:9.2e} | {d_j:+10.5f} | {t_j:+7.2f} | {p_j:9.2e}")
        print("  " + "-" * 96)

    out_json = os.path.join(out_dir, f"wave22_summary_N{N}.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {out_json}")
    return summary


def run_bench():
    for N in [3000, 5000]:
        t0 = time.time()
        rng = np.random.default_rng(42)
        flrw = FLRWConformalDiamond("mat_flrw", tau=2.40, H0=0.35)
        pts = flrw.sample_diamond(N, rng)
        t1 = time.time()
        C = flrw.build_causal_matrix(pts)
        t2 = time.time()
        obs = compute_triplet_observables(C, k_eig=6, tol=1e-6)
        t3 = time.time()
        print(
            f"BENCH mat_flrw N={N}: sample={t1-t0:.2f}s buildC={t2-t1:.2f}s obs={t3-t2:.2f}s total={t3-t0:.2f}s | "
            f"l1..l4=({obs['l1']:.3f},{obs['l2']:.3f},{obs['l3']:.3f},{obs['l4']:.3f}) "
            f"Q_24={obs['Q_24']:.4f} Q_34={obs['Q_34']:.4f} Q_sym={obs['Q_sym']:.4f}"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/working_dir/c_88a3853206309dcd")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--geoms", nargs="+", default=["minkowski", "ds4", "rad_flrw", "mat_flrw", "schwarzschild"])
    ap.add_argument("--N", type=int, default=3000)
    ap.add_argument("--M", type=int, default=40)
    ap.add_argument("--m-start", type=int, default=0)
    ap.add_argument("--m-end", type=int, default=None)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    if args.bench:
        run_bench()
    elif args.analyze_only:
        analyze_suite(args.out_dir, args.N, args.geoms)
    else:
        for g in args.geoms:
            run_geometry(g, N=args.N, M=args.M, out_dir=args.out_dir, m_start=args.m_start, m_end=args.m_end)
