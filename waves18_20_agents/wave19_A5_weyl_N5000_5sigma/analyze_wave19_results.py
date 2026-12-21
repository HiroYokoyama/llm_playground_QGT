"""
Wave 19 Agent 5: Analysis, N-scaling Exponent, and Combined Summary
Compares exact-geodesic N=3000 (Wave 18) vs N=5000 (Wave 19) for tau in {2.00, 2.20, 2.40}.
"""

import json
import numpy as np
from scipy import stats


def n_scaling_exp(t3, t5, n3=3000.0, n5=5000.0):
    if abs(t3) <= 0 or abs(t5) <= 0:
        return np.nan
    return float(np.log(abs(t5) / abs(t3)) / np.log(n5 / n3))


def cohens_d(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    pooled_sd = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
    return float((a.mean() - b.mean()) / max(pooled_sd, 1e-12))


def joint_resid_values(y_curved, y_flat, X_curved, X_flat):
    y = np.concatenate([y_curved, y_flat])
    X = np.vstack([X_curved, X_flat])
    X_std = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
    design = np.column_stack([np.ones(len(y)), X_std])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    nc = len(y_curved)
    return resid[:nc], resid[nc:], beta


def main():
    with open("/working_dir/c_725c76a84f76eae8/wave18_results.json") as f:
        w18 = json.load(f)

    taus = ["2.00", "2.20", "2.40"]
    w19 = {}
    for t in taus:
        with open(f"/working_dir/c_f49a150c5937693e/wave19_tau_{t}.json") as f:
            w19[t] = json.load(f)

    print("=== WAVE 19 (N=5000, M=40) EXACT-GEODESIC RESULTS ===")
    print(f"{'tau':>5} {'sqrtK*t2':>9} {'Obs':>16} {'Mean(S)':>10} {'Mean(M)':>10} {'raw_t':>8} {'raw_p':>10} {'joint_t':>8} {'joint_p':>10} {'d_raw':>7} {'d_jnt':>7}")
    summary = {"by_tau": {}, "scaling_3000_to_5000": {}, "meta_across_taus": {}}

    for t in taus:
        d19 = w19[t]
        d18 = w18[f"tau_{t}"]
        ex = d19["exact"]
        mk = d19["minkowski"]
        r_ex = d19["raw_records_exact"]
        r_mk = d19["raw_records_minkowski"]

        X_ex = np.column_stack([r_ex["n_links"], r_ex["r_global"], r_ex["a_mid"]])
        X_mk = np.column_stack([r_mk["n_links"], r_mk["r_global"], r_mk["a_mid"]])

        tau_summary = {
            "tau": float(t),
            "sqrtK_tau2": d19["sqrtK_tau2"],
            "rho_min": d19["rho_min"],
            "rho_max": d19["rho_max"],
            "N": d19["N"],
            "M": d19["M"],
            "covariates": {},
            "observables": {},
        }
        for cov_k in ["n_links", "r_global", "a_mid"]:
            t_c, p_c = stats.ttest_ind(r_ex[cov_k], r_mk[cov_k], equal_var=False)
            tau_summary["covariates"][cov_k] = {
                "exact_mean": ex[f"{cov_k}_mean"],
                "exact_std": ex[f"{cov_k}_std"],
                "mink_mean": mk[f"{cov_k}_mean"],
                "mink_std": mk[f"{cov_k}_std"],
                "welch_t": float(t_c),
                "welch_p": float(p_c),
            }

        for obs_k in ["spec_sym_l1_l3", "spec_past_l1_l3"]:
            yc = np.array(r_ex[obs_k], dtype=np.float64)
            yf = np.array(r_mk[obs_k], dtype=np.float64)
            rc, rf, beta = joint_resid_values(yc, yf, X_ex, X_mk)
            d_raw = cohens_d(yc, yf)
            d_jnt = cohens_d(rc, rf)
            # Bootstrap 95% CI on joint Welch t (2000 resamples)
            rng = np.random.default_rng(42)
            t_boot = np.empty(2000)
            nc, nf = len(yc), len(yf)
            for b in range(2000):
                ic = rng.integers(0, nc, size=nc)
                jf = rng.integers(0, nf, size=nf)
                rc_b, rf_b, _ = joint_resid_values(yc[ic], yf[jf], X_ex[ic], X_mk[jf])
                t_boot[b] = stats.ttest_ind(rc_b, rf_b, equal_var=False).statistic
            ci_lo, ci_hi = np.percentile(t_boot, [2.5, 97.5])

            t3_raw = d18["exact"][f"{obs_k}_raw_t"]
            p3_raw = d18["exact"][f"{obs_k}_raw_p"]
            t3_jnt = d18["exact"][f"{obs_k}_joint_t"]
            p3_jnt = d18["exact"][f"{obs_k}_joint_p"]
            t5_raw = ex[f"{obs_k}_raw_t"]
            p5_raw = ex[f"{obs_k}_raw_p"]
            t5_jnt = ex[f"{obs_k}_joint_t"]
            p5_jnt = ex[f"{obs_k}_joint_p"]

            alpha_raw = n_scaling_exp(t3_raw, t5_raw)
            alpha_jnt = n_scaling_exp(t3_jnt, t5_jnt)

            print(
                f"{float(t):5.2f} {d19['sqrtK_tau2']:9.4f} {obs_k:>16} "
                f"{ex[f'{obs_k}_mean']:10.5f} {mk[f'{obs_k}_mean']:10.5f} "
                f"{t5_raw:+8.3f} {p5_raw:10.2e} {t5_jnt:+8.3f} {p5_jnt:10.2e} "
                f"{d_raw:+7.2f} {d_jnt:+7.2f}"
            )
            tau_summary["observables"][obs_k] = {
                "N5000": {
                    "exact_mean": ex[f"{obs_k}_mean"],
                    "exact_std": ex[f"{obs_k}_std"],
                    "mink_mean": mk[f"{obs_k}_mean"],
                    "mink_std": mk[f"{obs_k}_std"],
                    "raw_t": t5_raw,
                    "raw_p": p5_raw,
                    "joint_t": t5_jnt,
                    "joint_p": p5_jnt,
                    "cohens_d_raw": d_raw,
                    "cohens_d_joint": d_jnt,
                    "joint_t_boot95_ci": [float(ci_lo), float(ci_hi)],
                    "ols_beta_std": [float(x) for x in beta],
                },
                "N3000": {
                    "raw_t": t3_raw,
                    "raw_p": p3_raw,
                    "joint_t": t3_jnt,
                    "joint_p": p3_jnt,
                },
                "alpha_raw_3k_to_5k": alpha_raw,
                "alpha_joint_3k_to_5k": alpha_jnt,
            }

        summary["by_tau"][f"tau_{t}"] = tau_summary

    print("\n=== N-SCALING EXPONENT alpha (|t(N)| ~ N^alpha, N=3000 -> N=5000) ===")
    print(f"{'tau':>5} {'Obs':>16} {'t3_raw':>8} {'t5_raw':>8} {'a_raw':>7} {'t3_jnt':>8} {'t5_jnt':>8} {'a_jnt':>7} {'boot95(t5_jnt)':>18}")
    for t in taus:
        for obs_k in ["spec_sym_l1_l3", "spec_past_l1_l3"]:
            o = summary["by_tau"][f"tau_{t}"]["observables"][obs_k]
            ci = o["N5000"]["joint_t_boot95_ci"]
            print(
                f"{float(t):5.2f} {obs_k:>16} "
                f"{o['N3000']['raw_t']:+8.3f} {o['N5000']['raw_t']:+8.3f} {o['alpha_raw_3k_to_5k']:+7.3f} "
                f"{o['N3000']['joint_t']:+8.3f} {o['N5000']['joint_t']:+8.3f} {o['alpha_joint_3k_to_5k']:+7.3f} "
                f"[{ci[0]:+6.2f}, {ci[1]:+6.2f}]"
            )

    print("\n=== META-ANALYSIS ACROSS tau in {2.00, 2.20, 2.40} AT N=5000 (M=120 total pairs) ===")
    for obs_k in ["spec_sym_l1_l3", "spec_past_l1_l3"]:
        p_raws = [summary["by_tau"][f"tau_{t}"]["observables"][obs_k]["N5000"]["raw_p"] for t in taus]
        p_jnts = [summary["by_tau"][f"tau_{t}"]["observables"][obs_k]["N5000"]["joint_p"] for t in taus]
        t_raws = [summary["by_tau"][f"tau_{t}"]["observables"][obs_k]["N5000"]["raw_t"] for t in taus]
        t_jnts = [summary["by_tau"][f"tau_{t}"]["observables"][obs_k]["N5000"]["joint_t"] for t in taus]
        # Fisher's combined test
        _, fp_raw = stats.combine_pvalues(p_raws, method="fisher")
        _, fp_jnt = stats.combine_pvalues(p_jnts, method="fisher")
        # Two-sided Stouffer Z using signed t-stats (df=78 approx -> exact normal z from one-sided p)
        z_raw = sum(stats.norm.isf(p / 2.0) * (-1 if t < 0 else 1) for t, p in zip(t_raws, p_raws)) / np.sqrt(len(taus))
        z_jnt = sum(stats.norm.isf(p / 2.0) * (-1 if t < 0 else 1) for t, p in zip(t_jnts, p_jnts)) / np.sqrt(len(taus))
        summary["meta_across_taus"][obs_k] = {
            "fisher_raw_p": float(fp_raw),
            "fisher_joint_p": float(fp_jnt),
            "stouffer_raw_z": float(z_raw),
            "stouffer_joint_z": float(z_jnt),
        }
        print(
            f"  {obs_k:>16}: Stouffer raw Z={z_raw:+.3f} (Fisher p={fp_raw:.2e}) | "
            f"Stouffer joint Z={z_jnt:+.3f} (Fisher p={fp_jnt:.2e})"
        )

    out_path = "/working_dir/c_f49a150c5937693e/wave19_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved combined analysis to {out_path}")


if __name__ == "__main__":
    main()
