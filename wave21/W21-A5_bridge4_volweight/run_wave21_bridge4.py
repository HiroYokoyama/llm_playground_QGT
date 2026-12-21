import ctypes
import json
import math
import time
import numpy as np
from scipy import stats

lib = ctypes.CDLL("./libhtn_wave21.so")
lib.run_batch_full.argtypes = [
    ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
]

COSMOS = [("Mink", 0.0), ("Rad", 4.0), ("Mat", 8.0)]
BONF_W20 = 1.67e-3
FIVE_SIGMA = 5.7e-7

def run_cosmo(seed, M, N, eta0, eta1, p, do_rewire=1):
    def iarr(): return np.zeros(M, dtype=np.int32)
    def farr(): return np.zeros(M, dtype=np.float64)
    d = dict(
        links=iarr(), rels=iarr(),
        mc_T=iarr(), mc_S=iarr(), mc_G=iarr(),
        mc_T_rw=iarr(), mc_G_rw=iarr(),
        deg_var=farr(), deg_max=iarr(),
        int0=iarr(), int1=iarr(), int2=iarr(), int3=iarr(),
        mean_eta=farr(), std_eta=farr(), mean_rnorm=farr(),
    )
    lib.run_batch_full(
        int(seed), int(M), int(N), float(eta0), float(eta1), float(p), int(do_rewire),
        d["links"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["rels"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["mc_T"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["mc_S"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["mc_G"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["mc_T_rw"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["mc_G_rw"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["deg_var"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d["deg_max"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["int0"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["int1"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["int2"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["int3"].ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        d["mean_eta"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d["std_eta"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d["mean_rnorm"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return d

def exact_bin_match(raw_dict, rng, max_per_cosmo=None):
    names = ["Mink", "Rad", "Mat"]
    cnts = {}
    for k in names:
        vals, c = np.unique(raw_dict[k]["links"], return_counts=True)
        cnts[k] = dict(zip(vals.tolist(), c.tolist()))
    common = sorted(set(cnts["Mink"]) & set(cnts["Rad"]) & set(cnts["Mat"]))
    # Compute bin-matched pool
    bin_pools = {k: [] for k in names}
    bin_weights = []
    for b in common:
        m = min(cnts["Mink"][b], cnts["Rad"][b], cnts["Mat"][b])
        if m <= 0:
            continue
        bin_weights.append((b, m))
        for k in names:
            idxs = np.where(raw_dict[k]["links"] == b)[0]
            chosen = rng.choice(idxs, size=m, replace=False)
            bin_pools[k].extend(chosen.tolist())

    total_m = len(bin_pools["Mink"])
    if max_per_cosmo is not None and total_m > max_per_cosmo:
        # Stratified-equivalent random permutation of matched indices preserving exact bin identity across cosmos
        perm = rng.choice(total_m, size=max_per_cosmo, replace=False)
        for k in names:
            bin_pools[k] = np.array(bin_pools[k], dtype=int)[perm]
    else:
        for k in names:
            bin_pools[k] = np.array(bin_pools[k], dtype=int)

    # Sanity check: exact integer bin distributions are identical
    assert np.array_equal(
        np.sort(raw_dict["Mink"]["links"][bin_pools["Mink"]]),
        np.sort(raw_dict["Rad"]["links"][bin_pools["Rad"]]),
    )
    assert np.array_equal(
        np.sort(raw_dict["Mink"]["links"][bin_pools["Mink"]]),
        np.sort(raw_dict["Mat"]["links"][bin_pools["Mat"]]),
    )

    out = {}
    for k in names:
        out[k] = {f: raw_dict[k][f][bin_pools[k]] for f in raw_dict[k]}
    return out, total_m, len(common)

def welch_stats(a, b):
    t, p = stats.ttest_ind(a, b, equal_var=False)
    na, nb = len(a), len(b)
    sa, sb = np.var(a, ddof=1), np.var(b, ddof=1)
    sp = math.sqrt(((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2))
    d = (np.mean(a) - np.mean(b)) / sp if sp > 0 else 0.0
    return dict(
        mean_a=float(np.mean(a)), mean_b=float(np.mean(b)),
        diff=float(np.mean(a) - np.mean(b)),
        t=float(t), p=float(p), d=float(d),
        pass_bonf=bool(p < BONF_W20),
        pass_5sig=bool(p < FIVE_SIGMA),
    )

def fit_power_law(Ns, ys):
    xs = np.log(np.array(Ns, dtype=float))
    ly = np.log(np.maximum(np.abs(np.array(ys, dtype=float)), 1e-12))
    slope, intercept, r, p, se = stats.linregress(xs, ly)
    return dict(exponent=float(slope), r2=float(r*r), se=float(se), p=float(p))

def ols_r2(X, y):
    Xd = np.column_stack([np.ones(len(y)), X])
    beta, _, _, _ = np.linalg.lstsq(Xd, y, rcond=None)
    yhat = Xd @ beta
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0, beta

def main():
    t0 = time.time()
    rng = np.random.default_rng(20261221)
    N_list = [16, 24, 32, 48]
    M_pool = 3000
    M_fixed = 600
    eta0, eta1 = 0.0, 1.0

    results = {"scaling_fixed_M600": {}, "scaling_max_matched": {}, "window_sweep_N32": {}, "variance_decomp": {}}

    print("=" * 100)
    print(f"WAVE 21 AGENT 5: Bridge 4 Exact-Bin Link-Matched HTN-FLRW Scaling (eta in [{eta0}, {eta1}])")
    print(f"Pool: M_pool={M_pool}/cosmo | Fixed matched sample: M={M_fixed}/cosmo | Thresholds: Bonf={BONF_W20:.2e}, 5sig={FIVE_SIGMA:.2e}")
    print("=" * 100)

    for N in N_list:
        raw = {}
        for i, (name, p) in enumerate(COSMOS):
            seed = 100000 * N + 10000 * (i + 1) + 77
            raw[name] = run_cosmo(seed, M_pool, N, eta0, eta1, p, do_rewire=1)

        md_full, total_m, n_bins = exact_bin_match(raw, rng, max_per_cosmo=None)
        md_600, _, _ = exact_bin_match(raw, rng, max_per_cosmo=M_fixed)
        assert len(md_600["Mink"]["links"]) == M_fixed

        print(f"\n--- N_sub = {N} (raw L_mean: Mink={raw['Mink']['links'].mean():.2f}, Rad={raw['Rad']['links'].mean():.2f}, Mat={raw['Mat']['links'].mean():.2f} | "
              f"common bins={n_bins}, M_max_match={total_m}, M_fixed={M_fixed}, L_matched_mean={md_600['Mink']['links'].mean():.2f}) ---")

        entry_fixed = {"M": M_fixed, "L_matched_mean": float(md_600["Mink"]["links"].mean()),
                       "L_raw": {k: float(raw[k]["links"].mean()) for k, _ in COSMOS},
                       "common_bins": n_bins, "M_max_match": total_m}
        entry_full = {"M": total_m, "L_matched_mean": float(md_full["Mink"]["links"].mean())}

        for metric in ["mc_T", "mc_T_rw", "mc_S", "mc_G", "mc_G_rw"]:
            mm = md_600["Mink"][metric]; mr = md_600["Rad"][metric]; ma = md_600["Mat"][metric]
            s_rm = welch_stats(mr, mm)  # Rad - Mink
            s_am = welch_stats(ma, mm)  # Mat - Mink
            s_ar = welch_stats(ma, mr)  # Mat - Rad
            entry_fixed[metric] = {
                "means": {"Mink": float(mm.mean()), "Rad": float(mr.mean()), "Mat": float(ma.mean())},
                "Rad_minus_Mink": s_rm,
                "Mat_minus_Mink": s_am,
                "Mat_minus_Rad": s_ar,
            }
            print(
                f"  [M={M_fixed}] {metric:7s}: Mink={mm.mean():.3f} Rad={mr.mean():.3f} Mat={ma.mean():.3f} | "
                f"R-M t={s_rm['t']:+6.2f} p={s_rm['p']:.2e} d={s_rm['d']:+5.2f} | "
                f"Mat-M t={s_am['t']:+6.2f} p={s_am['p']:.2e} d={s_am['d']:+5.2f} | "
                f"Mat-R t={s_ar['t']:+6.2f} p={s_ar['p']:.2e} d={s_ar['d']:+5.2f}"
            )

            # Max-matched
            mmf = md_full["Mink"][metric]; mrf = md_full["Rad"][metric]; maf = md_full["Mat"][metric]
            entry_full[metric] = {
                "means": {"Mink": float(mmf.mean()), "Rad": float(mrf.mean()), "Mat": float(maf.mean())},
                "Rad_minus_Mink": welch_stats(mrf, mmf),
                "Mat_minus_Mink": welch_stats(maf, mmf),
                "Mat_minus_Rad": welch_stats(maf, mrf),
            }

        # Topology stats on fixed matched sample
        topo = {}
        for k, _ in COSMOS:
            d = md_600[k]
            denom = N * (N - 1) / 2.0
            topo[k] = {
                "ord_frac": float(d["rels"].mean() / denom),
                "deg_var": float(d["deg_var"].mean()),
                "deg_max": float(d["deg_max"].mean()),
                "int1_frac": float(d["int1"].sum() / max(d["rels"].sum(), 1)),
                "int2_frac": float(d["int2"].sum() / max(d["rels"].sum(), 1)),
                "mean_eta": float(d["mean_eta"].mean()),
                "std_eta": float(d["std_eta"].mean()),
                "mean_rnorm": float(d["mean_rnorm"].mean()),
            }
        entry_fixed["topology"] = topo
        results["scaling_fixed_M600"][str(N)] = entry_fixed
        results["scaling_max_matched"][str(N)] = entry_full

        # Variance decomposition for Mink vs Rad at this N on exact-bin matched sample
        y_T = np.concatenate([md_600["Mink"]["mc_T"], md_600["Rad"]["mc_T"]]).astype(float)
        y_S = np.concatenate([md_600["Mink"]["mc_S"], md_600["Rad"]["mc_S"]]).astype(float)
        cos_ind = np.concatenate([np.zeros(M_fixed), np.ones(M_fixed)]).reshape(-1, 1)
        X_topo = np.column_stack([
            np.concatenate([md_600["Mink"]["rels"], md_600["Rad"]["rels"]]),
            np.concatenate([md_600["Mink"]["deg_var"], md_600["Rad"]["deg_var"]]),
            np.concatenate([md_600["Mink"]["deg_max"], md_600["Rad"]["deg_max"]]),
            np.concatenate([md_600["Mink"]["int1"], md_600["Rad"]["int1"]]),
            np.concatenate([md_600["Mink"]["int2"], md_600["Rad"]["int2"]]),
        ]).astype(float)
        X_conf = np.column_stack([
            np.concatenate([md_600["Mink"]["mean_eta"], md_600["Rad"]["mean_eta"]]),
            np.concatenate([md_600["Mink"]["std_eta"], md_600["Rad"]["std_eta"]]),
            np.concatenate([md_600["Mink"]["mean_rnorm"], md_600["Rad"]["mean_rnorm"]]),
        ]).astype(float)
        r2_cos_T, _ = ols_r2(cos_ind, y_T)
        r2_topo_T, _ = ols_r2(X_topo, y_T)
        r2_conf_T, _ = ols_r2(X_conf, y_T)
        r2_all_T, _ = ols_r2(np.hstack([cos_ind, X_topo, X_conf]), y_T)
        r2_topocos_T, _ = ols_r2(np.hstack([cos_ind, X_topo]), y_T)
        r2_confcos_T, _ = ols_r2(np.hstack([cos_ind, X_conf]), y_T)
        results["variance_decomp"][str(N)] = {
            "mc_T_Mink_vs_Rad": {
                "R2_cosmo_only": r2_cos_T,
                "R2_topo_only": r2_topo_T,
                "R2_conformal_only": r2_conf_T,
                "R2_topo_plus_cosmo": r2_topocos_T,
                "R2_conf_plus_cosmo": r2_confcos_T,
                "R2_all": r2_all_T,
                "unique_cosmo_given_topo": r2_topocos_T - r2_topo_T,
                "unique_cosmo_given_conf": r2_confcos_T - r2_conf_T,
            }
        }

    # Scaling exponent fits at fixed M=600
    print("\n" + "=" * 100)
    print("POWER-LAW SCALING FITS |t(N_sub)| ~ N_sub^beta  and  |d(N_sub)| ~ N_sub^gamma  (fixed M=600/cosmo)")
    print("=" * 100)
    scaling_fits = {}
    for metric in ["mc_T", "mc_T_rw", "mc_S", "mc_G", "mc_G_rw"]:
        scaling_fits[metric] = {}
        for pair in ["Rad_minus_Mink", "Mat_minus_Mink", "Mat_minus_Rad"]:
            ts = [results["scaling_fixed_M600"][str(N)][metric][pair]["t"] for N in N_list]
            ds = [results["scaling_fixed_M600"][str(N)][metric][pair]["d"] for N in N_list]
            ft = fit_power_law(N_list, ts)
            fd = fit_power_law(N_list, ds)
            scaling_fits[metric][pair] = {"t_fit": ft, "d_fit": fd, "t_vals": ts, "d_vals": ds}
            print(f"  {metric:7s} {pair:14s}: beta(|t|)={ft['exponent']:+.3f} (R2={ft['r2']:.3f}), gamma(|d|)={fd['exponent']:+.3f} (R2={fd['r2']:.3f})")
    results["scaling_fits_M600"] = scaling_fits

    # Window-flattening sweep at N_sub = 32 (test conformal-factor volume weighting vs topology)
    print("\n" + "=" * 100)
    print("CONFORMAL WINDOW-FLATTENING SWEEP at N_sub = 32 (eta in [eta0, eta0+1], M_fixed=600/cosmo)")
    print("=" * 100)
    N_sw = 32
    for e0 in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0]:
        e1 = e0 + 1.0
        raw = {}
        for i, (name, p) in enumerate(COSMOS):
            seed = int(900000 + e0 * 10000 + 100 * (i + 1))
            raw[name] = run_cosmo(seed, 2000, N_sw, e0, e1, p, do_rewire=1)
        md, total_m, _ = exact_bin_match(raw, rng, max_per_cosmo=600)
        s_rm_T = welch_stats(md["Rad"]["mc_T"], md["Mink"]["mc_T"])
        s_am_T = welch_stats(md["Mat"]["mc_T"], md["Mink"]["mc_T"])
        s_ar_T = welch_stats(md["Mat"]["mc_T"], md["Rad"]["mc_T"])
        s_rm_G = welch_stats(md["Rad"]["mc_G"], md["Mink"]["mc_G"])
        s_rm_Trw = welch_stats(md["Rad"]["mc_T_rw"], md["Mink"]["mc_T_rw"])
        rad_ratio = (e1 / max(e0, 0.05)) ** 4
        results["window_sweep_N32"][str(e0)] = {
            "eta_range": [e0, e1],
            "rad_vol_ratio_approx": float(rad_ratio) if e0 > 0 else float("inf"),
            "mc_T_R_minus_M": s_rm_T,
            "mc_T_Mat_minus_M": s_am_T,
            "mc_T_Mat_minus_R": s_ar_T,
            "mc_G_R_minus_M": s_rm_G,
            "mc_T_rw_R_minus_M": s_rm_Trw,
        }
        print(
            f"  eta in [{e0:.1f},{e1:.1f}] | "
            f"mc_T R-M t={s_rm_T['t']:+6.2f} (d={s_rm_T['d']:+5.2f}) | "
            f"Mat-M t={s_am_T['t']:+6.2f} | "
            f"Mat-R t={s_ar_T['t']:+6.2f} | "
            f"mc_T_rw R-M t={s_rm_Trw['t']:+6.2f} | "
            f"mc_G R-M t={s_rm_G['t']:+6.2f}"
        )

    # Print variance decomposition summary
    print("\n" + "=" * 100)
    print("VARIANCE DECOMPOSITION (Mink vs Rad, exact-bin matched, mc_T, M=600/cosmo)")
    print("=" * 100)
    for N in N_list:
        vd = results["variance_decomp"][str(N)]["mc_T_Mink_vs_Rad"]
        print(
            f"  N={N:2d}: R2_cosmo={vd['R2_cosmo_only']:.3f} | R2_topo={vd['R2_topo_only']:.3f} | "
            f"R2_conf={vd['R2_conformal_only']:.3f} | R2_all={vd['R2_all']:.3f} | "
            f"dR2(cosmo|topo)={vd['unique_cosmo_given_topo']:.3f} | dR2(cosmo|conf)={vd['unique_cosmo_given_conf']:.3f}"
        )

    with open("wave21_bridge4_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved wave21_bridge4_results.json in {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
