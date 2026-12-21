"""
Wave 21 Agent 4 - Part 2: Bridge 2 Ricci-vs-Weyl Sign Unification.

Computes BOTH BD4 discrete scalar curvature AND spectral Weyl observables
(spec_sym_l1_l3, spec_past_l1_l3, plus top-4 eigenvalues) on the EXACT SAME
4D causal diamonds across:
  (a)  Minkowski (R = 0, C = 0)
  (b1) Pure-Ricci dS4, H = 0.25 (R = +12 H^2 = +0.750, C = 0)
  (b2) Pure-Ricci dS4, H = 0.35 (R = +12 H^2 = +1.470, C = 0)
  (b3) Pure-Ricci Matter-FLRW (w=0, a ~ eta^2), H0 = 0.35 (R0 = +3 H0^2 = +0.3675, C = 0)
  (c)  Pure-Weyl Schwarzschild, M/rho0 = 0.40 exact null geodesics (R = 0, sqrt(K0)*tau^2 = 5.346)

For conformally flat dS4 and Matter-FLRW, causal relations are EXACT:
  (eta_2 - eta_1) >= |x_2 - x_1|
and sampling uses exact rejection with sqrt(-g) = a(eta)^4.
"""

import argparse
import json
import sys
import time
import numpy as np
from scipy import integrate, stats
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, "/working_dir/c_f49a150c5937693e")
from run_wave19_weyl_detector import (
    FastExactSchwarzschild,
    sample_minkowski_diamond,
    build_minkowski_causal_matrix,
    welch_test,
    joint_residualize_welch,
)


def compute_all_obs(C):
    N = C.shape[0]
    v_past = C.sum(axis=0)
    v_fut = C.sum(axis=1)
    r_total = float(v_fut.sum())
    r_global = 2.0 * r_total / (N * (N - 1))
    is_past_half = (v_past <= v_fut)

    Cf = C.astype(np.float32)
    C2 = Cf @ Cf
    del Cf

    is_causal = C > 0
    L_bin = is_causal & (C2 == 0)
    n_1 = float(L_bin.sum())
    n_2 = float((is_causal & (C2 == 1)).sum())
    n_3 = float((is_causal & (C2 == 2)).sum())
    n_4 = float((is_causal & (C2 == 3)).sum())
    del C2, is_causal

    s_bd4 = (N - n_1 + 9.0 * n_2 - 16.0 * n_3 + 8.0 * n_4) / N
    a_mid = float(L_bin[np.ix_(is_past_half, ~is_past_half)].sum())

    L_sp = csr_matrix(L_bin, dtype=np.float64)
    del L_bin

    A_sym = L_sp + L_sp.T
    evals_sym = eigsh(A_sym, k=4, which="LA", return_eigenvectors=False, tol=1e-3)
    evals_sym = np.sort(evals_sym)[::-1]
    spec_sym_l1_l3 = float(np.log(max(evals_sym[0], 1e-9) / max(evals_sym[2], 1e-9)))
    del A_sym

    L_T = L_sp.T.tocsr()
    A_past = LinearOperator((N, N), matvec=lambda v: L_T @ (L_sp @ v), dtype=np.float64)
    evals_past = eigsh(A_past, k=4, which="LA", return_eigenvectors=False, tol=1e-3)
    evals_past = np.sort(evals_past)[::-1]
    spec_past_l1_l3 = float(np.log(max(evals_past[0], 1e-9) / max(evals_past[2], 1e-9)))

    return {
        "n_links": n_1,
        "r_global": r_global,
        "a_mid": a_mid,
        "n_1": n_1,
        "n_2": n_2,
        "n_3": n_3,
        "n_4": n_4,
        "s_bd4": float(s_bd4),
        "spec_sym_l1_l3": spec_sym_l1_l3,
        "spec_past_l1_l3": spec_past_l1_l3,
        "sym_l1": float(evals_sym[0]),
        "sym_l2": float(evals_sym[1]),
        "sym_l3": float(evals_sym[2]),
        "sym_l4": float(evals_sym[3]),
        "past_l1": float(evals_past[0]),
        "past_l2": float(evals_past[1]),
        "past_l3": float(evals_past[2]),
        "past_l4": float(evals_past[3]),
    }


def sample_ds4_diamond(tau, H, N, rng):
    """Exact sprinkling into a proper-time tau causal diamond in 4D de Sitter (Poincare patch)."""
    eta0 = -1.0 / H
    eta_min = eta0 * np.exp(+0.5 * H * tau)  # more negative (past tip)
    eta_max = eta0 * np.exp(-0.5 * H * tau)  # less negative (future tip)
    eta_mid = 0.5 * (eta_min + eta_max)
    d_half = 0.5 * (eta_max - eta_min)
    max_w = (1.0 / (H * eta_max)) ** 4  # peak of sqrt(-g) at future tip (smallest |eta|)

    pts = []
    n_acc = 0
    batch_size = max(10 * N, 50000)
    while n_acc < N:
        eta = rng.uniform(eta_min, eta_max, size=batch_size)
        rad_max = d_half - np.abs(eta - eta_mid)
        x = rng.uniform(-d_half, d_half, size=batch_size)
        y = rng.uniform(-d_half, d_half, size=batch_size)
        z = rng.uniform(-d_half, d_half, size=batch_size)
        r = np.sqrt(x * x + y * y + z * z)
        ok = r <= rad_max
        if not np.any(ok):
            continue
        eta_c, x_c, y_c, z_c = eta[ok], x[ok], y[ok], z[ok]
        w = (1.0 / (H * eta_c)) ** 4
        acc = rng.uniform(0.0, max_w, size=len(eta_c)) <= w
        if np.any(acc):
            arr = np.column_stack([eta_c[acc], x_c[acc], y_c[acc], z_c[acc]])
            pts.append(arr)
            n_acc += arr.shape[0]
    pts = np.vstack(pts)[:N]
    return pts[np.argsort(pts[:, 0])]


def ds4_diamond_volume(tau, H):
    eta0 = -1.0 / H
    eta_min = eta0 * np.exp(+0.5 * H * tau)
    eta_max = eta0 * np.exp(-0.5 * H * tau)
    eta_mid = 0.5 * (eta_min + eta_max)
    d_half = 0.5 * (eta_max - eta_min)
    integrand = lambda e: (4.0 * np.pi / 3.0) * (d_half - abs(e - eta_mid)) ** 3 / (H * e) ** 4
    val, _ = integrate.quad(integrand, eta_min, eta_max, points=[eta_mid], epsabs=1e-10, epsrel=1e-10)
    return float(val)


def sample_flrw_matter_diamond(tau, H0, N, rng):
    """Exact sprinkling into a proper-time tau causal diamond in 4D matter FLRW (w=0, a ~ eta^2)."""
    eta0 = 2.0 / H0
    t0 = eta0 / 3.0
    t_min = t0 - 0.5 * tau
    t_max = t0 + 0.5 * tau
    assert t_min > 0.0, f"t_min must be > 0, got {t_min}"
    eta_min = (3.0 * eta0 * eta0 * t_min) ** (1.0 / 3.0)
    eta_max = (3.0 * eta0 * eta0 * t_max) ** (1.0 / 3.0)
    eta_mid = 0.5 * (eta_min + eta_max)
    d_half = 0.5 * (eta_max - eta_min)
    max_w = (eta_max / eta0) ** 8  # sqrt(-g) = a^4 = (eta/eta0)^8

    pts = []
    n_acc = 0
    batch_size = max(10 * N, 50000)
    while n_acc < N:
        eta = rng.uniform(eta_min, eta_max, size=batch_size)
        rad_max = d_half - np.abs(eta - eta_mid)
        x = rng.uniform(-d_half, d_half, size=batch_size)
        y = rng.uniform(-d_half, d_half, size=batch_size)
        z = rng.uniform(-d_half, d_half, size=batch_size)
        r = np.sqrt(x * x + y * y + z * z)
        ok = r <= rad_max
        if not np.any(ok):
            continue
        eta_c, x_c, y_c, z_c = eta[ok], x[ok], y[ok], z[ok]
        w = (eta_c / eta0) ** 8
        acc = rng.uniform(0.0, max_w, size=len(eta_c)) <= w
        if np.any(acc):
            arr = np.column_stack([eta_c[acc], x_c[acc], y_c[acc], z_c[acc]])
            pts.append(arr)
            n_acc += arr.shape[0]
    pts = np.vstack(pts)[:N]
    return pts[np.argsort(pts[:, 0])]


def flrw_matter_volume(tau, H0):
    eta0 = 2.0 / H0
    t0 = eta0 / 3.0
    eta_min = (3.0 * eta0 * eta0 * (t0 - 0.5 * tau)) ** (1.0 / 3.0)
    eta_max = (3.0 * eta0 * eta0 * (t0 + 0.5 * tau)) ** (1.0 / 3.0)
    eta_mid = 0.5 * (eta_min + eta_max)
    d_half = 0.5 * (eta_max - eta_min)
    integrand = lambda e: (4.0 * np.pi / 3.0) * (d_half - abs(e - eta_mid)) ** 3 * (e / eta0) ** 8
    val, _ = integrate.quad(integrand, eta_min, eta_max, points=[eta_mid], epsabs=1e-10, epsrel=1e-10)
    return float(val)


def summarize(name, records, mink_records, vol, R_true, sqrtK_true, tau, N):
    def col(lst, k):
        return np.array([d[k] for d in lst], dtype=np.float64)

    def cov(lst):
        return np.column_stack([col(lst, "n_links"), col(lst, "r_global"), col(lst, "a_mid")])

    rho = N / vol
    s_bd4 = col(records, "s_bd4")
    s_bd4_m = col(mink_records, "s_bd4")
    t_bd4, p_bd4, d_bd4 = welch_test(s_bd4, s_bd4_m)
    # R_hat = (8/sqrt(6)) * sqrt(rho) * (s_bd4 - s_bd4_mink)
    R_hat_mean = float((8.0 / np.sqrt(6.0)) * np.sqrt(rho) * d_bd4)

    out = {
        "name": name,
        "N": N,
        "M": len(records),
        "tau": tau,
        "volume": float(vol),
        "rho": float(rho),
        "R_true": float(R_true),
        "sqrtK_true": float(sqrtK_true),
        "R_true_tau2": float(R_true * tau * tau),
        "sqrtK_tau2": float(sqrtK_true * tau * tau),
        "n_links_mean": float(col(records, "n_links").mean()),
        "r_global_mean": float(col(records, "r_global").mean()),
        "a_mid_mean": float(col(records, "a_mid").mean()),
        "s_bd4_mean": float(s_bd4.mean()),
        "s_bd4_std": float(s_bd4.std(ddof=1)),
        "s_bd4_diff": float(d_bd4),
        "s_bd4_t": float(t_bd4),
        "s_bd4_p": float(p_bd4),
        "R_hat_mean": R_hat_mean,
    }
    for obs in ["spec_sym_l1_l3", "spec_past_l1_l3"]:
        yc, ym = col(records, obs), col(mink_records, obs)
        t_r, p_r, d_r = welch_test(yc, ym)
        t_j, p_j, d_j = joint_residualize_welch(yc, ym, cov(records), cov(mink_records))
        out[obs] = {
            "mean": float(yc.mean()),
            "std": float(yc.std(ddof=1)),
            "raw_diff": float(d_r),
            "raw_t": float(t_r),
            "raw_p": float(p_r),
            "joint_diff": float(d_j),
            "joint_t": float(t_j),
            "joint_p": float(p_j),
        }
    for pref in ["sym", "past"]:
        for idx in [1, 2, 3, 4]:
            k = f"{pref}_l{idx}"
            yc, ym = col(records, k), col(mink_records, k)
            out[f"{k}_mean"] = float(yc.mean())
            out[f"dlog_{k}"] = float(np.log(yc.mean() / ym.mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=2.40)
    ap.add_argument("--N", type=int, default=2000)
    ap.add_argument("--M", type=int, default=30)
    ap.add_argument("--out", type=str, default="/working_dir/c_9c83cc5bb0a3a38b/wave21_bridge2_results.json")
    args = ap.parse_args()

    t0 = time.time()
    solver = FastExactSchwarzschild()
    bounds = solver.diamond_bounds(args.tau)
    V_mink = (np.pi / 24.0) * (args.tau ** 4)
    V_ds25 = ds4_diamond_volume(args.tau, 0.25)
    V_ds35 = ds4_diamond_volume(args.tau, 0.35)
    V_flrw = flrw_matter_volume(args.tau, 0.35)
    # Approximate Schwarzschild diamond volume from V_mink (exact BD4 uses s_bd4 directly)
    V_schw = V_mink

    ensembles = {
        "Minkowski": [],
        "dS4_H0.25": [],
        "dS4_H0.35": [],
        "FLRW_matter_H0.35": [],
        "Schwarzschild_exact": [],
    }

    print(f"START Bridge2 N={args.N}, M={args.M}, tau={args.tau:.2f}", flush=True)
    for m in range(args.M):
        rng = np.random.default_rng(20262100 + m * 100)

        pm = sample_minkowski_diamond(args.tau, args.N, rng)
        ensembles["Minkowski"].append(compute_all_obs(build_minkowski_causal_matrix(pm)))

        pd25 = sample_ds4_diamond(args.tau, 0.25, args.N, rng)
        ensembles["dS4_H0.25"].append(compute_all_obs(build_minkowski_causal_matrix(pd25)))

        pd35 = sample_ds4_diamond(args.tau, 0.35, args.N, rng)
        ensembles["dS4_H0.35"].append(compute_all_obs(build_minkowski_causal_matrix(pd35)))

        pf = sample_flrw_matter_diamond(args.tau, 0.35, args.N, rng)
        ensembles["FLRW_matter_H0.35"].append(compute_all_obs(build_minkowski_causal_matrix(pf)))

        ps = solver.sample_schwarzschild_diamond(args.tau, args.N, rng, bounds=bounds)
        ensembles["Schwarzschild_exact"].append(compute_all_obs(solver.build_exact_causal_matrix(ps)))

        if (m + 1) % 5 == 0 or m == args.M - 1:
            el = time.time() - t0
            print(f"  done {m+1}/{args.M} ({el:.1f}s, {el/(m+1):.2f}s/round)", flush=True)

    meta = [
        ("Minkowski", V_mink, 0.0, 0.0),
        ("dS4_H0.25", V_ds25, 12.0 * 0.25**2, 0.0),
        ("dS4_H0.35", V_ds35, 12.0 * 0.35**2, 0.0),
        ("FLRW_matter_H0.35", V_flrw, 3.0 * 0.35**2, 0.0),
        ("Schwarzschild_exact", V_schw, 0.0, solver.sqrt_K0),
    ]
    summaries = {}
    print("\n=== BRIDGE 2 RICCI-vs-WEYL SUMMARY ===")
    for name, vol, R_tr, sk_tr in meta:
        s = summarize(name, ensembles[name], ensembles["Minkowski"], vol, R_tr, sk_tr, args.tau, args.N)
        summaries[name] = s
        print(
            f"{name:20s} | R*t2={s['R_true_tau2']:6.3f} sqrtK*t2={s['sqrtK_tau2']:5.3f} | "
            f"s_bd4={s['s_bd4_mean']:+.3f} (t={s['s_bd4_t']:+6.2f}) | "
            f"sym_j_t={s['spec_sym_l1_l3']['joint_t']:+6.2f} (d={s['spec_sym_l1_l3']['joint_diff']:+.4f}) | "
            f"past_j_t={s['spec_past_l1_l3']['joint_t']:+6.2f} (d={s['spec_past_l1_l3']['joint_diff']:+.4f}) | "
            f"dlog(l1/l3)_sym={s['dlog_sym_l1']-s['dlog_sym_l3']:+.4f} "
            f"(dl1={s['dlog_sym_l1']:+.4f}, dl3={s['dlog_sym_l3']:+.4f})",
            flush=True,
        )

    out_payload = {
        "N": args.N,
        "M": args.M,
        "tau": args.tau,
        "elapsed_s": time.time() - t0,
        "summaries": summaries,
    }
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
