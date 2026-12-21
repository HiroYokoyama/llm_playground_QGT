import csv
import json
import math
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CUTS = ["frac12", "frac125", "frac15"]

FILES = {
    8000: ["wave25_N8000_M600.csv"],
    12000: [
        "wave25_N12000_part1_M120.csv",
        "wave25_N12000_part2_M120.csv",
        "wave25_N12000_part3_M120.csv",
        "wave25_N12000_part4_M120.csv",
    ],
}

def paired_stats(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    m = len(x)
    if m < 2:
        return dict(M=m, mean=float("nan"), sd=float("nan"), sem=float("nan"), t=float("nan"), p=float("nan"))
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    sem = sd / math.sqrt(m)
    t = mean / sem if sem > 0 else float("nan")
    p = float(2.0 * stats.t.sf(abs(t), df=m - 1)) if np.isfinite(t) else float("nan")
    return dict(M=m, mean=mean, sd=sd, sem=sem, t=t, p=p)

def load_all():
    data = defaultdict(list)  # (N, eps, cut) -> list of dicts
    for N, fnames in FILES.items():
        for fn in fnames:
            with open(fn) as f:
                for r in csv.DictReader(f):
                    cut = r["cut"]
                    if cut not in CUTS:
                        continue
                    eps = round(float(r["eps"]), 5)
                    data[(N, eps, cut)].append({
                        "R_mink": float(r["R_mink"]),
                        "R_rad": float(r["R_rad"]),
                        "R_mat": float(r["R_mat"]),
                        "R_true_mat": float(r["R_true_mat"]),
                        "cnt_mink": int(r["cnt_mink"]),
                        "cnt_rad": int(r["cnt_rad"]),
                        "cnt_mat": int(r["cnt_mat"]),
                    })
    return data

def main():
    data = load_all()
    results = {}
    csv_rows = []

    print("Wave 25 Agent 1 — BD4 Continuum Calibration Closure (Disjoint High-M Ensembles)")
    print("=" * 132)

    for N in [8000, 12000]:
        eps_list = sorted({e for (nn, e, c) in data.keys() if nn == N})
        results[str(N)] = {}
        for c in CUTS:
            print(f"\n--- N={N}, cut={c} ---")
            print(f"{'eps':>7s} {'M':>3s} {'R_true':>6s} {'R_mink':>7s} {'R_rad':>7s} {'R_mat':>7s} | "
                  f"{'Mat-Rad':>8s} {'SD_MR':>6s} {'SEM_MR':>6s} {'R_cal':>13s} {'t_MR':>7s} | "
                  f"{'Rad-Mink':>8s} {'SD_RM':>6s} {'t_RM':>7s} | {'A':1s} {'B':1s} {'C':1s} {'ALL':4s}")
            print("-" * 132)
            for eps in eps_list:
                rs = data[(N, eps, c)]
                rm = np.array([r["R_mink"] for r in rs])
                rr = np.array([r["R_rad"] for r in rs])
                rmt = np.array([r["R_mat"] for r in rs])
                rt = float(np.nanmean([r["R_true_mat"] for r in rs]))
                smr = paired_stats(rmt - rr)
                srm = paired_stats(rr - rm)
                rcal = smr["mean"] / rt
                rsem = smr["sem"] / rt
                gateA = bool(abs(srm["t"]) < 1.5)
                gateB = bool(smr["t"] >= 5.0)
                gateC = bool((0.85 <= rcal <= 1.15) and (rsem <= 0.15))
                all_pass = gateA and gateB and gateC

                ek = f"{eps:.5f}"
                results[str(N)].setdefault(ek, {})[c] = {
                    "M": smr["M"],
                    "cnt_mink_mean": float(np.mean([r["cnt_mink"] for r in rs])),
                    "cnt_rad_mean": float(np.mean([r["cnt_rad"] for r in rs])),
                    "cnt_mat_mean": float(np.mean([r["cnt_mat"] for r in rs])),
                    "R_true_mat": rt,
                    "R_mink_mean": float(np.mean(rm)),
                    "R_rad_mean": float(np.mean(rr)),
                    "R_mat_mean": float(np.mean(rmt)),
                    "Mat_minus_Rad": smr,
                    "Rad_minus_Mink": srm,
                    "R_cal": rcal,
                    "R_cal_sem": rsem,
                    "gateA_null_purity": gateA,
                    "gateB_ricci_5sigma": gateB,
                    "gateC_calib_sem015": gateC,
                    "all_gates_pass": all_pass,
                }
                csv_rows.append({
                    "N": N, "eps": ek, "cut": c, "M": smr["M"],
                    "R_true_mat": f"{rt:.6f}",
                    "R_mink_mean": f"{np.mean(rm):.6f}",
                    "R_rad_mean": f"{np.mean(rr):.6f}",
                    "R_mat_mean": f"{np.mean(rmt):.6f}",
                    "Mat_minus_Rad_mean": f"{smr['mean']:.6f}",
                    "Mat_minus_Rad_sd": f"{smr['sd']:.6f}",
                    "Mat_minus_Rad_sem": f"{smr['sem']:.6f}",
                    "t_Mat_Rad": f"{smr['t']:.4f}",
                    "p_Mat_Rad": f"{smr['p']:.4e}",
                    "R_cal": f"{rcal:.6f}",
                    "R_cal_sem": f"{rsem:.6f}",
                    "Rad_minus_Mink_mean": f"{srm['mean']:.6f}",
                    "Rad_minus_Mink_sd": f"{srm['sd']:.6f}",
                    "Rad_minus_Mink_sem": f"{srm['sem']:.6f}",
                    "t_Rad_Mink": f"{srm['t']:.4f}",
                    "p_Rad_Mink": f"{srm['p']:.4e}",
                    "gateA": gateA, "gateB": gateB, "gateC": gateC, "all_pass": all_pass,
                })
                rstr = f"{rcal:5.3f}±{rsem:.3f}"
                print(f"{eps:7.5f} {smr['M']:3d} {rt:6.3f} {np.mean(rm):+7.3f} {np.mean(rr):+7.3f} {np.mean(rmt):+7.3f} | "
                      f"{smr['mean']:+8.3f} {smr['sd']:6.3f} {smr['sem']:6.3f} {rstr:>13s} {smr['t']:+7.2f} | "
                      f"{srm['mean']:+8.3f} {srm['sd']:6.3f} {srm['t']:+7.2f} | "
                      f"{'Y' if gateA else 'N'} {'Y' if gateB else 'N'} {'Y' if gateC else 'N'} {'PASS' if all_pass else 'FAIL'}")

    # Empirical log-log fit: SD(Mat-Rad) ~ C * eps^alpha * N^beta
    print("\n================ EMPIRICAL NOISE SCALING: SD(Mat-Rad) ~ eps^alpha * N^beta ================")
    noise_fits = {}
    for c in CUTS:
        xs, ys = [], []
        for N in [8000, 12000]:
            for ek, cd in results[str(N)].items():
                xs.append([1.0, math.log(float(ek)), math.log(float(N))])
                ys.append(math.log(cd[c]["Mat_minus_Rad"]["sd"]))
        X = np.array(xs)
        y = np.array(ys)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ beta
        resid = y - pred
        s2 = float(np.sum(resid ** 2) / (len(y) - 3))
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        r2 = 1.0 - float(np.sum(resid ** 2) / np.sum((y - np.mean(y)) ** 2))
        noise_fits[c] = {
            "log_C": float(beta[0]),
            "alpha_eps": float(beta[1]), "alpha_se": float(se[1]),
            "beta_N": float(beta[2]), "beta_se": float(se[2]),
            "R2": r2,
        }
        print(f"  {c:8s}: alpha(eps)={beta[1]:+.3f}±{se[1]:.3f}, beta(N)={beta[2]:+.3f}±{se[2]:.3f}, R2={r2:.5f}")

    # Scaling law comparison summary (N=8k -> N=12k)
    print("\n================ SCALING LAW COMPARISON (N=8k -> N=12k, frac12) ================")
    pairs = [
        ("W24: N^(-1/4), c0->(0.03000->0.02711)", (8000, "0.03000"), (12000, "0.02711")),
        ("W25: N^(-1/2), anchor 0.028 (0.02800->0.02286)", (8000, "0.02800"), (12000, "0.02286")),
        ("W25: N^(-1/2), anchor 0.025 (0.02500->0.02041)", (8000, "0.02500"), (12000, "0.02041")),
        ("W25: N^(-1/2), anchor 0.022 (0.02200->0.01796)", (8000, "0.02200"), (12000, "0.01796")),
        ("Fixed eps*=0.01500", (8000, "0.01500"), (12000, "0.01500")),
        ("Fixed eps*=0.02500", (8000, "0.02500"), (12000, "0.02500")),
        ("Fixed eps*=0.02800", (8000, "0.02800"), (12000, "0.02800")),
    ]
    scaling_comparison = []
    for label, (n1, e1), (n2, e2) in pairs:
        d1 = results[str(n1)][e1]["frac12"]
        d2 = results[str(n2)][e2]["frac12"]
        sd_ratio = d2["Mat_minus_Rad"]["sd"] / d1["Mat_minus_Rad"]["sd"]
        print(f"  {label:46s} | SD: {d1['Mat_minus_Rad']['sd']:.3f} -> {d2['Mat_minus_Rad']['sd']:.3f} (x{sd_ratio:.2f}) | "
              f"R_cal: {d1['R_cal']:.3f}±{d1['R_cal_sem']:.3f} -> {d2['R_cal']:.3f}±{d2['R_cal_sem']:.3f} | "
              f"t_MR: {d1['Mat_minus_Rad']['t']:+.2f} -> {d2['Mat_minus_Rad']['t']:+.2f} | "
              f"t_RM: {d1['Rad_minus_Mink']['t']:+.2f} -> {d2['Rad_minus_Mink']['t']:+.2f}")
        scaling_comparison.append({
            "label": label,
            "N8k": {"eps": e1, "SD_MR": d1["Mat_minus_Rad"]["sd"], "R_cal": d1["R_cal"], "R_cal_sem": d1["R_cal_sem"],
                    "t_MR": d1["Mat_minus_Rad"]["t"], "t_RM": d1["Rad_minus_Mink"]["t"], "all_pass": d1["all_gates_pass"]},
            "N12k": {"eps": e2, "SD_MR": d2["Mat_minus_Rad"]["sd"], "R_cal": d2["R_cal"], "R_cal_sem": d2["R_cal_sem"],
                     "t_MR": d2["Mat_minus_Rad"]["t"], "t_RM": d2["Rad_minus_Mink"]["t"], "all_pass": d2["all_gates_pass"]},
            "sd_ratio_12k_over_8k": sd_ratio,
        })

    # Write CSV & JSON
    with open("wave25_metrics_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    summary = {
        "meta": {
            "description": "Wave 25 Agent 1 (Bridge 2) BD4 Continuum Calibration Closure",
            "eta_c": 1.30,
            "h": 1.0,
            "tol_bd4_weights": 1e-5,
            "seeds": {
                "N8000_M600": 2508000001,
                "N12000_part1_M120": 2512000001,
                "N12000_part2_M120": 2512100001,
                "N12000_part3_M120": 2512200001,
                "N12000_part4_M120": 2512300001,
            },
            "gates": {
                "Gate_A_null_purity": "|t(Rad-Mink)| < 1.5",
                "Gate_B_ricci_detection": "t(Mat-Rad) >= +5.0 sigma",
                "Gate_C_continuum_calibration": "R_cal in [0.85, 1.15] AND SEM(R_cal) <= 0.15",
            },
        },
        "ensembles": results,
        "noise_scaling_fits": noise_fits,
        "scaling_comparison_frac12": scaling_comparison,
    }
    with open("wave25_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved wave25_metrics_table.csv and wave25_summary.json")

    # 4-panel publication-grade plot
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    styles = [
        (8000, "frac12", "#1f77b4", "o", "-",  "N=8k (M=600) frac12"),
        (8000, "frac15", "#1f77b4", "s", "--", "N=8k (M=600) frac15"),
        (12000, "frac12", "#d62728", "o", "-",  "N=12k (M=480) frac12"),
        (12000, "frac15", "#d62728", "s", "--", "N=12k (M=480) frac15"),
    ]

    # Panel 1: R_cal vs eps
    ax = axes[0, 0]
    ax.axhspan(0.85, 1.15, color="#2ca02c", alpha=0.14, label="Gate C: [0.85, 1.15]")
    ax.axhline(1.0, color="#2ca02c", ls="--", lw=1.1)
    for N, c, col, mk, ls, lab in styles:
        es = sorted(results[str(N)].keys(), key=float)
        ex = np.array([float(e) for e in es])
        ry = np.array([results[str(N)][e][c]["R_cal"] for e in es])
        rse = np.array([results[str(N)][e][c]["R_cal_sem"] for e in es])
        ax.errorbar(ex, ry, yerr=rse, color=col, marker=mk, ls=ls, capsize=3, ms=5.5, lw=1.5, label=lab)
    ax.set_title("Gate C: Continuum Calibration Ratio $R_{\\mathrm{cal}}(\\epsilon)$", fontsize=11)
    ax.set_xlabel("Smearing parameter $\\epsilon$")
    ax.set_ylabel("$R_{\\mathrm{cal}} = \\langle\\mathrm{Mat}-\\mathrm{Rad}\\rangle / \\langle R_{\\mathrm{true}}\\rangle$")
    ax.set_ylim(0.65, 1.45)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel 2: t(Mat - Rad) vs eps
    ax = axes[0, 1]
    ax.axhline(5.0, color="#2ca02c", ls="--", lw=1.3, label="Gate B: $+5.0\\sigma$")
    for N, c, col, mk, ls, lab in styles:
        es = sorted(results[str(N)].keys(), key=float)
        ex = np.array([float(e) for e in es])
        ty = np.array([results[str(N)][e][c]["Mat_minus_Rad"]["t"] for e in es])
        ax.plot(ex, ty, color=col, marker=mk, ls=ls, ms=5.5, lw=1.5, label=lab)
    ax.set_title("Gate B: Ricci Detection Significance $t(\\mathrm{Mat}-\\mathrm{Rad})$", fontsize=11)
    ax.set_xlabel("Smearing parameter $\\epsilon$")
    ax.set_ylabel("Paired $t$-statistic ($\\sigma$)")
    ax.set_ylim(0, 22)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel 3: t(Rad - Mink) vs eps
    ax = axes[1, 0]
    ax.axhspan(-1.5, 1.5, color="#2ca02c", alpha=0.14, label="Gate A: $|t|<1.5$")
    ax.axhline(0.0, color="#555555", lw=0.9)
    for N, c, col, mk, ls, lab in styles:
        es = sorted(results[str(N)].keys(), key=float)
        ex = np.array([float(e) for e in es])
        ty = np.array([results[str(N)][e][c]["Rad_minus_Mink"]["t"] for e in es])
        ax.plot(ex, ty, color=col, marker=mk, ls=ls, ms=5.5, lw=1.5, label=lab)
    ax.set_title("Gate A: Null Purity $t(\\mathrm{Rad}-\\mathrm{Mink})$ (EXPOSES $-0.3$ BIAS)", fontsize=11)
    ax.set_xlabel("Smearing parameter $\\epsilon$")
    ax.set_ylabel("Paired $t$-statistic ($\\sigma$)")
    ax.set_ylim(-8.5, 2.2)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right")

    # Panel 4: SD(Mat - Rad) vs eps (log-log)
    ax = axes[1, 1]
    for N, c, col, mk, ls, lab in styles:
        es = sorted(results[str(N)].keys(), key=float)
        ex = np.array([float(e) for e in es])
        sy = np.array([results[str(N)][e][c]["Mat_minus_Rad"]["sd"] for e in es])
        ax.loglog(ex, sy, color=col, marker=mk, ls=ls, ms=5.5, lw=1.5, label=lab)
    nf = noise_fits["frac12"]
    ax.set_title(f"Noise Scaling: $\\mathrm{{SD}}(\\mathrm{{Mat}}-\\mathrm{{Rad}}) \\propto \\epsilon^{{{nf['alpha_eps']:.2f}}} N^{{{nf['beta_N']:.2f}}}$", fontsize=11)
    ax.set_xlabel("Smearing parameter $\\epsilon$ (log scale)")
    ax.set_ylabel("SD(Mat $-$ Rad) per triplet (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.suptitle("Wave 25 Agent 1 (Bridge 2): BD4 Continuum Calibration Closure ($N=8\\mathrm{k}\\,M=600$, $N=12\\mathrm{k}\\,M=480$)", fontsize=13.5, y=0.995)
    plt.tight_layout()
    plt.savefig("wave25_bd4_calibration.png", bbox_inches="tight")
    print("Saved wave25_bd4_calibration.png")

if __name__ == "__main__":
    main()
