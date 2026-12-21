import json
import time
import numpy as np
from scipy import integrate, stats

def bd_weights(th, eps):
    n = np.arange(th + 1, dtype=np.float64)
    om = 1.0 - eps
    t = eps / om
    return (om ** n) * (
        1.0
        - 9.0 * t * n
        + 8.0 * (t ** 2) * (n * (n - 1.0))
        - (4.0 / 3.0) * (t ** 3) * (n * (n - 1.0) * (n - 2.0))
    )

def make_eta_cdf(f, power, n_grid=20001):
    eta = np.linspace(1.0 - f, 1.0 + f, n_grid)
    R = f - np.abs(eta - 1.0)
    w = (eta ** power) * (R ** 3)
    cdf = integrate.cumulative_trapezoid(w, eta, initial=0.0)
    V_phys = (4.0 * np.pi / 3.0) * cdf[-1]
    cdf /= cdf[-1]
    return eta, cdf, V_phys

def sample_diamond_from_uniforms(u_eta, u_r, z_dir, phi, f, eta_g, cdf_g):
    eta = np.interp(u_eta, cdf_g, eta_g)
    R = f - np.abs(eta - 1.0)
    r = R * (u_r ** (1.0 / 3.0))
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - z_dir * z_dir))
    x = r * sin_t * np.cos(phi)
    y = r * sin_t * np.sin(phi)
    z = r * z_dir
    order = np.argsort(eta)
    return eta[order], x[order], y[order], z[order]

def build_causal_matrix_fast(eta, x, y, z):
    N = len(eta)
    eta32 = eta.astype(np.float32)
    pos = np.column_stack([x, y, z]).astype(np.float32)
    r2 = np.sum(pos * pos, axis=1)
    C = pos @ (-2.0 * pos.T)
    C += r2[:, None]
    C += r2[None, :]
    bs = 1024
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        dt = eta32[None, :] - eta32[i0:i1, None]
        # Strictly upper triangular: dt > 0 AND dt^2 >= dr^2
        np.greater_equal(dt * dt, C[i0:i1, :], out=C[i0:i1, :], where=(dt > 0.0))
        C[i0:i1, :][dt <= 0.0] = 0.0
    return C

def compute_bd_metrics(eta, x, y, z, V_phys, eps, th, weights, power, min_npast=None):
    """Returns dict of bulk BD summaries for one causal set."""
    if min_npast is None:
        min_npast = th
    N = len(eta)
    C = build_causal_matrix_fast(eta, x, y, z)
    n_past = C.sum(axis=0).astype(np.int32)
    bulk_idx = np.flatnonzero(n_past >= min_npast)
    n_bulk = len(bulk_idx)
    if n_bulk == 0:
        return None

    C_bulk = C[:, bulk_idx]
    L_bulk = C @ C_bulk

    S = np.zeros(n_bulk, dtype=np.float64)
    bs = 512
    for b0 in range(0, n_bulk, bs):
        b1 = min(b0 + bs, n_bulk)
        c_b = C_bulk[:, b0:b1] > 0.5
        l_b = L_bulk[:, b0:b1]
        in_rng = c_b & (l_b < th + 0.5)
        rows, cols = np.nonzero(in_rng)
        if len(cols) > 0:
            vals = np.rint(l_b[rows, cols]).astype(np.int32)
            S[b0:b1] = np.bincount(cols, weights=weights[vals], minlength=(b1 - b0))

    rho = N / V_phys
    prefactor = (8.0 / np.sqrt(6.0)) * np.sqrt(eps) * np.sqrt(rho)
    R_bd = prefactor * (1.0 - eps * S)
    eta_b = eta[bulk_idx]
    np_b = n_past[bulk_idx].astype(np.float64)

    # Weightings:
    # 1. Uniform bulk average
    r_unif = float(np.mean(R_bd))
    # 2. Depth-weighted (n_past^0.5) to favor deeper interior elements
    w_d = np_b ** 0.5
    w_d /= np.sum(w_d)
    r_depth = float(np.sum(w_d * R_bd))
    # 3. Deeper bulk cut (n_past >= 2 * th)
    deep_m = np_b >= (2 * th)
    r_deep = float(np.mean(R_bd[deep_m])) if np.any(deep_m) else np.nan

    if power == 8:
        rt = 12.0 / (eta_b ** 6)
        rt_unif = float(np.mean(rt))
        rt_depth = float(np.sum(w_d * rt))
        rt_deep = float(np.mean(rt[deep_m])) if np.any(deep_m) else np.nan
    else:
        rt_unif = 0.0
        rt_depth = 0.0
        rt_deep = 0.0

    return {
        "r_unif": r_unif,
        "r_depth": r_depth,
        "r_deep": r_deep,
        "rt_unif": rt_unif,
        "rt_depth": rt_depth,
        "rt_deep": rt_deep,
        "n_bulk": n_bulk,
        "n_deep": int(np.sum(deep_m)),
    }

def run_config(N, M, f, eps=0.025, th=400, seed=1000, use_antithetic_crn=True):
    assert M % 2 == 0, "M must be even for antithetic pairing"
    weights = bd_weights(th, eps)
    models = [("Mink", 0), ("Rad", 4), ("Mat", 8)]
    grids = {name: make_eta_cdf(f, pwr) for name, pwr in models}
    rng = np.random.default_rng(seed)

    data = {
        name: {k: [] for k in ["r_unif", "r_depth", "r_deep", "rt_unif", "rt_depth", "rt_deep", "n_bulk", "n_deep"]}
        for name, _ in models
    }
    t0 = time.perf_counter()
    n_pairs = M // 2
    for p in range(n_pairs):
        u_eta_base = rng.random(N)
        u_r_base = rng.random(N)
        z_dir_base = rng.uniform(-1.0, 1.0, N)
        phi_base = rng.uniform(0.0, 2.0 * np.pi, N)
        pair_draws = [
            (u_eta_base, u_r_base, z_dir_base, phi_base),
            (1.0 - u_eta_base, 1.0 - u_r_base, -z_dir_base, (phi_base + np.pi) % (2.0 * np.pi)),
        ]
        for u_eta, u_r, z_dir, phi in pair_draws:
            for name, pwr in models:
                eta_g, cdf_g, V_phys = grids[name]
                if not use_antithetic_crn:
                    u_eta = rng.random(N)
                    u_r = rng.random(N)
                    z_dir = rng.uniform(-1.0, 1.0, N)
                    phi = rng.uniform(0.0, 2.0 * np.pi, N)
                eta, x, y, z = sample_diamond_from_uniforms(u_eta, u_r, z_dir, phi, f, eta_g, cdf_g)
                res = compute_bd_metrics(eta, x, y, z, V_phys, eps, th, weights, pwr, min_npast=th)
                for k, v in res.items():
                    data[name][k].append(v)

    elapsed = time.perf_counter() - t0
    arrays = {name: {k: np.array(v, dtype=np.float64) for k, v in d.items()} for name, d in data.items()}
    summary = summarize(arrays, N, M, f, eps, th, elapsed)
    return summary, arrays

def summarize(arrays, N, M, f, eps, th, elapsed):
    out = {"N": N, "M": M, "f": f, "eps": eps, "th": th, "elapsed_s": elapsed}
    print(f"\n==================================================================")
    print(f"N={N}, M={M}, f={f}, eps={eps}, th={th} | elapsed={elapsed:.1f}s ({elapsed/(3*M):.2f}s/real)")
    print(f"==================================================================")
    for key, rt_key, label in [
        ("r_unif", "rt_unif", "UNIFORM BULK (n_past >= th)"),
        ("r_depth", "rt_depth", "DEPTH-WEIGHTED (n_past^0.5)"),
        ("r_deep", "rt_deep", "DEEP BULK (n_past >= 2*th)"),
    ]:
        mk = arrays["Mink"][key]
        rd = arrays["Rad"][key]
        mt = arrays["Mat"][key]
        valid = np.isfinite(mk) & np.isfinite(rd) & np.isfinite(mt)
        mk, rd, mt = mk[valid], rd[valid], mt[valid]
        rt = float(np.nanmean(arrays["Mat"][rt_key][valid]))
        n_eff = len(mt)
        if n_eff < 4:
            continue

        # Means & SEs
        m_mk, se_mk = float(np.mean(mk)), float(np.std(mk, ddof=1) / np.sqrt(n_eff))
        m_rd, se_rd = float(np.mean(rd)), float(np.std(rd, ddof=1) / np.sqrt(n_eff))
        m_mt, se_mt = float(np.mean(mt)), float(np.std(mt, ddof=1) / np.sqrt(n_eff))

        # Bias-subtracted estimator R_corr = Mat - Mink
        r_corr = m_mt - m_mk
        se_corr_unp = float(np.sqrt(se_mt**2 + se_mk**2))
        ratio_raw = m_mt / rt if rt > 0 else np.nan
        ratio_corr = r_corr / rt if rt > 0 else np.nan
        se_ratio_corr = se_corr_unp / rt if rt > 0 else np.nan

        # Antithetic pair-mean variance reduction factor
        n_p = n_eff // 2
        if n_p >= 2:
            diff_all = mt - mk
            pair_means = 0.5 * (diff_all[0:2*n_p:2] + diff_all[1:2*n_p:2])
            var_unpaired_pair = np.var(diff_all[:2*n_p], ddof=1) / 2.0
            var_anti_pair = np.var(pair_means, ddof=1)
            anti_vrf = float(var_unpaired_pair / var_anti_pair) if var_anti_pair > 0 else np.nan
            t_anti_mmk, p_anti_mmk = stats.ttest_1samp(pair_means, 0.0)
        else:
            anti_vrf, t_anti_mmk, p_anti_mmk = np.nan, np.nan, np.nan

        # Welch two-sample t-tests
        tw_mmk, pw_mmk = stats.ttest_ind(mt, mk, equal_var=False)
        tw_mr, pw_mr = stats.ttest_ind(mt, rd, equal_var=False)
        tw_rmk, pw_rmk = stats.ttest_ind(rd, mk, equal_var=False)

        # Paired CRN t-tests
        tp_mmk, pp_mmk = stats.ttest_rel(mt, mk)
        tp_mr, pp_mr = stats.ttest_rel(mt, rd)
        tp_rmk, pp_rmk = stats.ttest_rel(rd, mk)
        corr_mmk = float(np.corrcoef(mt, mk)[0, 1])
        corr_mr = float(np.corrcoef(mt, rd)[0, 1])

        # Required M for 5-sigma at this N (using Welch t and Paired t)
        M_req_5sig_welch = float(n_eff * (5.0 / tw_mmk) ** 2) if tw_mmk > 0 else np.inf
        M_req_5sig_paired = float(n_eff * (5.0 / tp_mmk) ** 2) if tp_mmk > 0 else np.inf

        print(f"\n--- {label} (M_eff={n_eff}, <n_bulk> Mat={arrays['Mat']['n_bulk'].mean():.0f}) ---")
        print(f"  Mink: {m_mk:+.3f} ± {se_mk:.3f} | Rad: {m_rd:+.3f} ± {se_rd:.3f} | Mat: {m_mt:+.3f} ± {se_mt:.3f} | <R_true>={rt:.3f}")
        print(f"  Raw ratio Mat/R_true:  {ratio_raw:+.3f} ± {se_mt/rt:.3f}")
        print(f"  R_corr (Mat - Mink):   {r_corr:+.3f} ± {se_corr_unp:.3f} | Ratio: {ratio_corr:+.3f} ± {se_ratio_corr:.3f}")
        print(f"  Welch:   M-Mk t={tw_mmk:+.3f} (p={pw_mmk:.4g}) | M-R t={tw_mr:+.3f} (p={pw_mr:.4g}) | R-Mk t={tw_rmk:+.3f} (p={pw_rmk:.4g})")
        print(f"  Paired:  M-Mk t={tp_mmk:+.3f} (p={pp_mmk:.4g}, r={corr_mmk:+.3f}) | M-R t={tp_mr:+.3f} (p={pp_mr:.4g}, r={corr_mr:+.3f}) | R-Mk t={tp_rmk:+.3f} (p={pp_rmk:.4g})")
        print(f"  Anti VRF (pair var):   {anti_vrf:.3f}x | Anti-paired 1samp t={t_anti_mmk:+.3f} (p={p_anti_mmk:.4g})")
        print(f"  5-sigma M_req (at N={N}): Welch={M_req_5sig_welch:.1f}, Paired={M_req_5sig_paired:.1f}")

        out[key] = {
            "m_mk": m_mk, "se_mk": se_mk,
            "m_rd": m_rd, "se_rd": se_rd,
            "m_mt": m_mt, "se_mt": se_mt,
            "rt": rt,
            "r_corr": r_corr, "se_corr_unp": se_corr_unp,
            "ratio_raw": ratio_raw, "ratio_corr": ratio_corr, "se_ratio_corr": se_ratio_corr,
            "tw_mmk": float(tw_mmk), "pw_mmk": float(pw_mmk),
            "tw_mr": float(tw_mr), "pw_mr": float(pw_mr),
            "tw_rmk": float(tw_rmk), "pw_rmk": float(pw_rmk),
            "tp_mmk": float(tp_mmk), "pp_mmk": float(pp_mmk),
            "tp_mr": float(tp_mr), "pp_mr": float(pp_mr),
            "tp_rmk": float(tp_rmk), "pp_rmk": float(pp_rmk),
            "corr_mmk": corr_mmk, "corr_mr": corr_mr,
            "anti_vrf": anti_vrf, "t_anti_mmk": float(t_anti_mmk), "p_anti_mmk": float(p_anti_mmk),
            "M_req_5sig_welch": M_req_5sig_welch, "M_req_5sig_paired": M_req_5sig_paired,
            "n_bulk_mat": float(arrays["Mat"]["n_bulk"].mean()),
        }
    return out

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=6000)
    ap.add_argument("--M", type=int, default=40)
    ap.add_argument("--f", type=float, default=0.75)
    ap.add_argument("--eps", type=float, default=0.025)
    ap.add_argument("--th", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1801)
    ap.add_argument("--tag", type=str, default="run")
    args = ap.parse_args()

    summary, arrays = run_config(args.N, args.M, args.f, args.eps, args.th, seed=args.seed)
    with open(f"wave18_{args.tag}.json", "w") as fp:
        json.dump(summary, fp, indent=2)
    np.savez(
        f"wave18_{args.tag}.npz",
        **{f"{nm}_{k}": v for nm, d in arrays.items() for k, v in d.items()}
    )
    print(f"\nSaved wave18_{args.tag}.json and wave18_{args.tag}.npz")
