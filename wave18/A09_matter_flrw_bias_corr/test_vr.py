import time
import numpy as np
from scipy import stats
from bd_fast import bd_weights, make_eta_cdf, sample_diamond_from_uniforms, build_causal_matrix, compute_bd_bulk_fast

def time_stages(N=8000):
    eps, th, f = 0.025, 400, 0.75
    weights = bd_weights(th, eps)
    eta_g, cdf_g, V_phys = make_eta_cdf(f, 8)
    rng = np.random.default_rng(1)
    eta, x, y, z = sample_diamond_from_uniforms(rng.random(N), rng.random(N), rng.uniform(-1,1,N), rng.uniform(0,2*np.pi,N), f, eta_g, cdf_g)
    t0 = time.perf_counter()
    C = build_causal_matrix(eta, x, y, z)
    t1 = time.perf_counter()
    n_past = C.sum(axis=0).astype(np.int32)
    bulk_idx = np.flatnonzero(n_past >= th)
    L_bulk = C @ C[:, bulk_idx]
    t2 = time.perf_counter()
    C_bulk = C[:, bulk_idx]
    n_bulk = len(bulk_idx)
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
    t3 = time.perf_counter()
    print(f"N={N} stages: build_C={t1-t0:.2f}s, matmul={t2-t1:.2f}s, bincount={t3-t2:.2f}s, total={t3-t0:.2f}s (n_bulk={n_bulk})")

def compare_variance_reduction(N=4000, M=32, f=0.75, eps=0.025, th=400):
    """Compare Independent vs CRN vs Antithetic (u -> 1-u on radial/angle) vs Depth-stratified weighting."""
    weights = bd_weights(th, eps)
    models = [("Mink", 0), ("Rad", 4), ("Mat", 8)]
    grids = {name: make_eta_cdf(f, pwr) for name, pwr in models}

    # Check if we should also store per-element depth (eta) for stratified weighting
    print(f"\n=== Variance Reduction Test: N={N}, M={M}, f={f}, eps={eps}, th={th} ===")
    for mode in ["IND", "CRN"]:
        res = {name: [] for name, _ in models}
        res_strat = {name: [] for name, _ in models}
        rtrue_mat = []
        rtrue_mat_strat = []
        t0 = time.perf_counter()
        rng = np.random.default_rng(2026)
        for m in range(M):
            if mode == "CRN":
                u_eta_0 = rng.random(N)
                u_r_0 = rng.random(N)
                z_dir_0 = rng.uniform(-1.0, 1.0, N)
                phi_0 = rng.uniform(0.0, 2.0 * np.pi, N)
            for name, pwr in models:
                eta_g, cdf_g, V_phys = grids[name]
                if mode == "CRN":
                    u_eta, u_r, z_dir, phi = u_eta_0, u_r_0, z_dir_0, phi_0
                else:
                    u_eta = rng.random(N)
                    u_r = rng.random(N)
                    z_dir = rng.uniform(-1.0, 1.0, N)
                    phi = rng.uniform(0.0, 2.0 * np.pi, N)
                eta, x, y, z = sample_diamond_from_uniforms(u_eta, u_r, z_dir, phi, f, eta_g, cdf_g)
                R_bd, eta_b, np_b = compute_bd_bulk_fast(eta, x, y, z, V_phys, eps, th, weights, min_npast=th)
                if len(R_bd) == 0:
                    continue
                res[name].append(float(np.mean(R_bd)))
                # Depth-weighted: inverse-variance proxy w_i ~ sqrt(n_past_i - th + 1) or proportional to n_past
                w_d = np_b.astype(np.float64) ** 0.5
                w_d /= np.sum(w_d)
                res_strat[name].append(float(np.sum(w_d * R_bd)))
                if name == "Mat":
                    rt_b = 12.0 / (eta_b ** 6)
                    rtrue_mat.append(float(np.mean(rt_b)))
                    rtrue_mat_strat.append(float(np.sum(w_d * rt_b)))
        dt = time.perf_counter() - t0
        a_mk, a_r, a_m = np.array(res["Mink"]), np.array(res["Rad"]), np.array(res["Mat"])
        rt = np.mean(rtrue_mat)
        # Welch t (unpaired) and Paired t (for CRN)
        t_mmk, p_mmk = stats.ttest_ind(a_m, a_mk, equal_var=False)
        t_mr, p_mr = stats.ttest_ind(a_m, a_r, equal_var=False)
        t_rmk, p_rmk = stats.ttest_ind(a_r, a_mk, equal_var=False)
        corr = a_m.mean() - a_mk.mean()
        print(f"[{mode}] ({dt:.1f}s) Mink={a_mk.mean():+.3f}±{a_mk.std(ddof=1)/np.sqrt(M):.3f}, "
              f"Rad={a_r.mean():+.3f}±{a_r.std(ddof=1)/np.sqrt(M):.3f}, "
              f"Mat={a_m.mean():+.3f}±{a_m.std(ddof=1)/np.sqrt(M):.3f} | "
              f"R_true={rt:.3f} | R_corr={corr:+.3f} (ratio={corr/rt:.3f})")
        print(f"   Welch: M-Mk t={t_mmk:+.3f} (p={p_mmk:.4g}), M-R t={t_mr:+.3f} (p={p_mr:.4g}), R-Mk t={t_rmk:+.3f} (p={p_rmk:.4g})")
        if mode == "CRN":
            r_corr_pair = np.corrcoef(a_m, a_mk)[0, 1]
            tp_mmk, pp_mmk = stats.ttest_rel(a_m, a_mk)
            tp_mr, pp_mr = stats.ttest_rel(a_m, a_r)
            tp_rmk, pp_rmk = stats.ttest_rel(a_r, a_mk)
            print(f"   CRN corr(Mat,Mink)={r_corr_pair:+.3f} | Paired: M-Mk t={tp_mmk:+.3f} (p={pp_mmk:.4g}), M-R t={tp_mr:+.3f} (p={pp_mr:.4g}), R-Mk t={tp_rmk:+.3f} (p={pp_rmk:.4g})")
        # Stratified-depth weighted
        s_mk, s_r, s_m = np.array(res_strat["Mink"]), np.array(res_strat["Rad"]), np.array(res_strat["Mat"])
        rts = np.mean(rtrue_mat_strat)
        ts_mmk, ps_mmk = stats.ttest_ind(s_m, s_mk, equal_var=False)
        print(f"   [Depth-Weighted] R_corr={s_m.mean()-s_mk.mean():+.3f} (ratio={(s_m.mean()-s_mk.mean())/rts:.3f}), M-Mk t={ts_mmk:+.3f} (p={ps_mmk:.4g})")

if __name__ == "__main__":
    time_stages(8000)
    compare_variance_reduction(N=4000, M=32, f=0.75, eps=0.025, th=400)
