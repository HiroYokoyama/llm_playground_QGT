"""
Wave 21 Agent 4: Complete Statistical Analysis for Part 1 (M=80 N=5000 tau=2.40)
and Part 2 (Bridge 2 Ricci-vs-Weyl Sign Unification & Orthogonality).
"""

import json
import os
import sys
import numpy as np
from scipy import stats

sys.path.insert(0, "/working_dir/c_f49a150c5937693e")
from run_wave19_weyl_detector import welch_test, joint_residualize_welch


def load_jsonl(path):
    rows = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows[int(r["m"])] = r
    return rows


def analyze_slice(label, obs_ex, obs_mk):
    def col(lst, k):
        return np.array([d[k] for d in lst], dtype=np.float64)

    def cov(lst):
        return np.column_stack([col(lst, "n_links"), col(lst, "r_global"), col(lst, "a_mid")])

    M = len(obs_ex)
    Xc, Xm = cov(obs_ex), cov(obs_mk)
    out = {"label": label, "M": M}

    print(f"\n--- {label} (M={M} pairs, N=5000, tau=2.40) ---")
    for k in ["n_links", "r_global", "a_mid"]:
        ec, mc = col(obs_ex, k), col(obs_mk, k)
        t_v, p_v, d_v = welch_test(ec, mc)
        out[k] = {
            "ex_mean": float(ec.mean()), "ex_std": float(ec.std(ddof=1)),
            "mk_mean": float(mc.mean()), "mk_std": float(mc.std(ddof=1)),
            "diff": d_v, "welch_t": t_v, "welch_p": p_v,
        }
        print(f"  {k:10s}: Schw={ec.mean():11.4f}±{ec.std(ddof=1):8.4f} | Mink={mc.mean():11.4f}±{mc.std(ddof=1):8.4f} | t={t_v:+7.3f} (p={p_v:.2e})")

    for k in ["spec_sym_l1_l3", "spec_past_l1_l3"]:
        ec, mc = col(obs_ex, k), col(obs_mk, k)
        t_r, p_r, d_r = welch_test(ec, mc)
        t_j, p_j, d_j = joint_residualize_welch(ec, mc, Xc, Xm)
        # Normal-equivalent two-sided Z magnitude
        z_j = float(np.sign(t_j) * stats.norm.isf(max(p_j / 2.0, 1e-300)))
        z_r = float(np.sign(t_r) * stats.norm.isf(max(p_r / 2.0, 1e-300)))
        # Paired t-test (raw)
        tp, pp = stats.ttest_rel(ec, mc)
        out[k] = {
            "ex_mean": float(ec.mean()), "ex_std": float(ec.std(ddof=1)),
            "mk_mean": float(mc.mean()), "mk_std": float(mc.std(ddof=1)),
            "raw_diff": d_r, "raw_t": t_r, "raw_p": p_r, "raw_z": z_r,
            "joint_diff": d_j, "joint_t": t_j, "joint_p": p_j, "joint_z": z_j,
            "paired_raw_t": float(tp), "paired_raw_p": float(pp),
            "five_sigma_joint": bool(abs(t_j) >= 5.0),
        }
        print(
            f"  {k:16s}: Schw={ec.mean():.6f}±{ec.std(ddof=1):.6f} | Mink={mc.mean():.6f}±{mc.std(ddof=1):.6f}\n"
            f"    raw   Welch t={t_r:+7.3f} (p={p_r:.3e}, Z={z_r:+6.3f}, diff={d_r:+.6f}) | paired t={tp:+7.3f} (p={pp:.3e})\n"
            f"    joint Welch t={t_j:+7.3f} (p={p_j:.3e}, Z={z_j:+6.3f}, diff={d_j:+.6f}) | >=5sig? {abs(t_j)>=5.0}"
        )
    return out


def main():
    w19_path = "/working_dir/c_f49a150c5937693e/wave19_tau_2.40_ckpt.jsonl"
    p1_path = "/working_dir/c_9c83cc5bb0a3a38b/wave21_tau_2.40_part1.jsonl"
    p2_path = "/working_dir/c_9c83cc5bb0a3a38b/wave21_tau_2.40_part2.jsonl"

    w19 = load_jsonl(w19_path)
    p1 = load_jsonl(p1_path)
    p2 = load_jsonl(p2_path)
    fresh = {**p1, **p2}
    combined = {**w19, **fresh}

    assert len(w19) == 40, f"Expected 40 in w19, got {len(w19)}"
    assert len(fresh) == 40, f"Expected 40 in fresh, got {len(fresh)}"
    assert set(w19.keys()).isdisjoint(set(fresh.keys())), "Seed/index overlap!"
    assert len(combined) == 80, f"Expected 80 combined, got {len(combined)}"

    # Verify W19 json matches W19 ckpt
    with open("/working_dir/c_f49a150c5937693e/wave19_tau_2.40.json") as f:
        w19_json = json.load(f)

    k19 = sorted(w19.keys())
    kf = sorted(fresh.keys())
    kc = sorted(combined.keys())

    res = {
        "wave19_m40": analyze_slice("Wave 19 (m=0..39)", [w19[k]["exact"] for k in k19], [w19[k]["minkowski"] for k in k19]),
        "wave21_fresh_m40": analyze_slice("Wave 21 Fresh (m=40..79)", [fresh[k]["exact"] for k in kf], [fresh[k]["minkowski"] for k in kf]),
        "combined_m80": analyze_slice("Combined M=80 (m=0..79)", [combined[k]["exact"] for k in kc], [combined[k]["minkowski"] for k in kc]),
    }

    # Check exact consistency with wave19_tau_2.40.json
    diff_sym_jt = abs(res["wave19_m40"]["spec_sym_l1_l3"]["joint_t"] - w19_json["exact"]["spec_sym_l1_l3_joint_t"])
    diff_past_jt = abs(res["wave19_m40"]["spec_past_l1_l3"]["joint_t"] - w19_json["exact"]["spec_past_l1_l3_joint_t"])
    print(f"\n[Consistency check vs wave19_tau_2.40.json] |dt_sym|={diff_sym_jt:.2e}, |dt_past|={diff_past_jt:.2e}")

    # Fresh M=40 BD4 & Eigenvalue-Splitting Diagnostics at N=5000, tau=2.40
    print("\n--- Fresh M=40 (N=5000, tau=2.40) BD4 & Eigenvalue Decomposition ---")
    ex_f = [fresh[k]["exact"] for k in kf]
    mk_f = [fresh[k]["minkowski"] for k in kf]

    s_bd4_ex = np.array([d["s_bd4"] for d in ex_f])
    s_bd4_mk = np.array([d["s_bd4"] for d in mk_f])
    t_bd4, p_bd4, d_bd4 = welch_test(s_bd4_ex, s_bd4_mk)
    V_mink = (np.pi / 24.0) * (2.40 ** 4)
    rho = 5000.0 / V_mink
    R_hat = float((8.0 / np.sqrt(6.0)) * np.sqrt(rho) * d_bd4)
    print(f"  s_bd4 (global): Schw={s_bd4_ex.mean():+.4f}±{s_bd4_ex.std(ddof=1):.4f} | Mink={s_bd4_mk.mean():+.4f}±{s_bd4_mk.std(ddof=1):.4f} | diff={d_bd4:+.4f}, t={t_bd4:+.3f}, p={p_bd4:.3e}, R_hat={R_hat:+.3f}")

    for k in ["n_1", "n_2", "n_3", "n_4"]:
        a = np.array([d[k] for d in ex_f])
        b = np.array([d[k] for d in mk_f])
        t_v, p_v, d_v = welch_test(a, b)
        print(f"  {k}: Schw={a.mean():10.1f} | Mink={b.mean():10.1f} | diff={d_v:+9.1f} ({100*d_v/b.mean():+.3f}%) | t={t_v:+6.2f}")

    # Eigenvalue decomposition at N=5000
    evals_diag = {}
    for op, key in [("sym (L+L^T)", "evals_sym"), ("past (L^T L)", "evals_past")]:
        ea = np.array([d[key] for d in ex_f])
        eb = np.array([d[key] for d in mk_f])
        print(f"  {op}:")
        evals_diag[op] = {}
        for j in range(4):
            dlog = float(np.log(ea[:, j].mean() / eb[:, j].mean()))
            t_v, p_v, _ = welch_test(np.log(ea[:, j]), np.log(eb[:, j]))
            evals_diag[op][f"l{j+1}"] = {"ex_mean": float(ea[:, j].mean()), "mk_mean": float(eb[:, j].mean()), "dlog": dlog, "t": t_v, "p": p_v}
            print(f"    lambda_{j+1}: Schw={ea[:, j].mean():9.3f} | Mink={eb[:, j].mean():9.3f} | dlog={dlog:+.5f} | t={t_v:+6.2f}")

    # Correlation / Orthogonality check between BD4 (Ricci) and Weyl spectral observables on N=5000
    print("\n--- Pearson r between s_bd4 (Ricci) and Spectral Weyl observables (N=5000, M=40) ---")
    corr_out = {}
    for grp_name, lst in [("Schwarzschild_only", ex_f), ("Minkowski_only", mk_f), ("Pooled_80_diamonds", ex_f + mk_f)]:
        sb = np.array([d["s_bd4"] for d in lst])
        sy = np.array([d["spec_sym_l1_l3"] for d in lst])
        sp = np.array([d["spec_past_l1_l3"] for d in lst])
        ry, py = stats.pearsonr(sb, sy)
        rp, pp = stats.pearsonr(sb, sp)
        corr_out[grp_name] = {"sym_r": float(ry), "sym_p": float(py), "past_r": float(rp), "past_p": float(pp)}
        print(f"  {grp_name:20s}: r(s_bd4, sym)={ry:+.4f} (p={py:.3f}) | r(s_bd4, past)={rp:+.4f} (p={pp:.3f})")

    res["fresh_bd4_n5000"] = {
        "ex_mean": float(s_bd4_ex.mean()), "ex_std": float(s_bd4_ex.std(ddof=1)),
        "mk_mean": float(s_bd4_mk.mean()), "mk_std": float(s_bd4_mk.std(ddof=1)),
        "diff": d_bd4, "t": t_bd4, "p": p_bd4, "R_hat": R_hat,
        "rho": float(rho), "V_mink": float(V_mink),
    }
    res["fresh_evals_n5000"] = evals_diag
    res["orthogonality_corr_n5000"] = corr_out

    out_path = "/working_dir/c_9c83cc5bb0a3a38b/wave21_m80_summary.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved full summary to {out_path}")


if __name__ == "__main__":
    main()
