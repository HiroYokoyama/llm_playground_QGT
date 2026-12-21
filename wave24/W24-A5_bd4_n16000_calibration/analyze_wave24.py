import csv
import json
import math
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CUTS = ["frac12", "frac125", "frac15", "frac18", "frac20", "np1000"]

# Anchor: eps*(8000) = 0.030 => c0 = 0.030 * 8000^(1/4)
C0 = 0.030 * (8000.0 ** 0.25)

DATASETS = [
    (4000,  0.03568, "eps_star", ["wave24_N4000_M200.csv"]),
    (4000,  0.03000, "eps_fix",  ["wave24_N4000_M200.csv"]),
    (8000,  0.03000, "eps_star", [
        "/working_dir/c_0b73ea093a7a8248/pilot_eps03_M40.csv",
        "/working_dir/c_0b73ea093a7a8248/wave23_N8000_M250_eps03.csv",
    ]),
    (12000, 0.02711, "eps_star", ["wave24_N12000_M120.csv"]),
    (12000, 0.03000, "eps_fix",  ["wave24_N12000_M120.csv"]),
    (16000, 0.02523, "eps_star", [
        "wave24_N16000_part1_M60.csv",
        "wave24_N16000_part2_M30.csv",
        "wave24_N16000_part3_M30.csv",
    ]),
    (16000, 0.03000, "eps_fix", [
        "wave24_N16000_part1_M60.csv",
        "wave24_N16000_part2_M30.csv",
        "wave24_N16000_part3_M30.csv",
    ]),
]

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

def load_dataset(fnames, eps_target, tol=2e-4):
    rows = defaultdict(list)
    for fn in fnames:
        with open(fn) as f:
            for r in csv.DictReader(f):
                try:
                    ep = float(r["eps"])
                except (KeyError, ValueError):
                    continue
                if abs(ep - eps_target) > tol:
                    continue
                cut = r["cut"]
                if cut not in CUTS:
                    continue
                rows[cut].append({
                    "R_mink": float(r["R_mink"]),
                    "R_rad": float(r["R_rad"]),
                    "R_mat": float(r["R_mat"]),
                    "R_true_mat": float(r["R_true_mat"]),
                    "cnt_mink": int(r["cnt_mink"]),
                    "cnt_rad": int(r["cnt_rad"]),
                    "cnt_mat": int(r["cnt_mat"]),
                    "npmean_rad": float(r["npmean_rad"]),
                    "npmean_mat": float(r["npmean_mat"]),
                })
    return rows

def wls_fit(N_arr, y, se, power=None):
    """Fit y = R_inf (power=None) or y = R_inf + A * N^power using WLS."""
    N_arr = np.asarray(N_arr, dtype=float)
    y = np.asarray(y, dtype=float)
    se = np.asarray(se, dtype=float)
    w = 1.0 / (se ** 2)
    if power is None:
        r_inf = float(np.sum(w * y) / np.sum(w))
        r_se = float(1.0 / math.sqrt(np.sum(w)))
        chi2 = float(np.sum(w * (y - r_inf) ** 2))
        dof = len(y) - 1
        p = float(stats.chi2.sf(chi2, dof)) if dof > 0 else float("nan")
        return {"model": "constant", "R_inf": r_inf, "R_inf_se": r_se,
                "A": 0.0, "A_se": 0.0, "chi2": chi2, "dof": dof, "p_gof": p}
    x = N_arr ** power
    X = np.column_stack([np.ones_like(x), x])
    XtW = X.T * w
    cov = np.linalg.inv(XtW @ X)
    beta = cov @ (XtW @ y)
    r_inf, A = float(beta[0]), float(beta[1])
    r_se, A_se = float(math.sqrt(cov[0, 0])), float(math.sqrt(cov[1, 1]))
    resid = y - (r_inf + A * x)
    chi2 = float(np.sum(w * resid ** 2))
    dof = len(y) - 2
    p = float(stats.chi2.sf(chi2, dof)) if dof > 0 else float("nan")
    return {"model": f"R_inf + A*N^({power:.2f})", "R_inf": r_inf, "R_inf_se": r_se,
            "A": A, "A_se": A_se, "chi2": chi2, "dof": dof, "p_gof": p}

def main():
    results = {}
    print(f"Wave 24 BD4 Continuum Calibration Analysis | c0={C0:.6f}")
    print("=" * 124)

    for N, eps, tag, fnames in DATASETS:
        rows = load_dataset(fnames, eps)
        key = f"N{N}_{tag}"
        results[key] = {"N": N, "eps": eps, "tag": tag, "cuts": {}}
        print(f"\n--- {key} (eps={eps:.5f}) ---")
        print(f"{'cut':8s} {'M':>3s} {'c_M':>4s} {'c_R':>4s} {'c_T':>4s} {'R_true':>6s} | "
              f"{'Mat-Rad':>8s} {'SEM':>6s} {'SD':>6s} {'t_MR':>6s} {'p_MR':>9s} {'R_cal':>12s} | "
              f"{'t_RM':>6s} {'p_RM':>6s} | {'A':>1s} {'B':>1s} {'C15':>3s} {'C1s':>3s} {'ALL':>4s}")
        print("-" * 124)
        for c in CUTS:
            rs = rows.get(c, [])
            if not rs:
                continue
            rm = np.array([r["R_mink"] for r in rs])
            rr = np.array([r["R_rad"] for r in rs])
            rmt = np.array([r["R_mat"] for r in rs])
            rt = float(np.nanmean([r["R_true_mat"] for r in rs]))
            smr = paired_stats(rmt - rr)
            srm = paired_stats(rr - rm)
            smm = paired_stats(rmt - rm)
            rcal = smr["mean"] / rt if (np.isfinite(rt) and rt > 0) else float("nan")
            rsem = smr["sem"] / rt if (np.isfinite(rt) and rt > 0) else float("nan")
            cm = float(np.mean([r["cnt_mink"] for r in rs]))
            cr = float(np.mean([r["cnt_rad"] for r in rs]))
            ct = float(np.mean([r["cnt_mat"] for r in rs]))

            gateA = bool(np.isfinite(srm["t"]) and abs(srm["t"]) < 1.5)
            gateB = bool(np.isfinite(smr["t"]) and smr["t"] >= 5.0)
            gateC_point = bool(np.isfinite(rcal) and 0.85 <= rcal <= 1.15)
            gateC_1sig = bool(np.isfinite(rcal) and abs(rcal - 1.0) <= rsem and rsem <= 0.15)
            gateC_w23 = bool(np.isfinite(rcal) and 0.80 <= rcal <= 1.20)
            all_pass = gateA and gateB and (gateC_point or gateC_1sig)

            results[key]["cuts"][c] = {
                "M": smr["M"],
                "cnt_mink": cm, "cnt_rad": cr, "cnt_mat": ct,
                "R_true_mat": rt,
                "R_mink_mean": float(np.nanmean(rm)),
                "R_rad_mean": float(np.nanmean(rr)),
                "R_mat_mean": float(np.nanmean(rmt)),
                "Mat_minus_Rad": smr,
                "Rad_minus_Mink": srm,
                "Mat_minus_Mink": smm,
                "R_cal": rcal, "R_cal_sem": rsem,
                "gateA_null_purity": gateA,
                "gateB_ricci_5sigma": gateB,
                "gateC_point_085_115": gateC_point,
                "gateC_1sig_err015": gateC_1sig,
                "gateC_w23_080_120": gateC_w23,
                "all_gates_pass": all_pass,
            }

            rstr = f"{rcal:5.3f}±{rsem:.3f}"
            print(f"{c:8s} {smr['M']:3d} {cm:4.0f} {cr:4.0f} {ct:4.0f} {rt:6.3f} | "
                  f"{smr['mean']:+8.3f} {smr['sem']:6.3f} {smr['sd']:6.3f} {smr['t']:+6.2f} {smr['p']:9.2e} {rstr:>12s} | "
                  f"{srm['t']:+6.2f} {srm['p']:6.3f} | {'Y' if gateA else 'N':>1s} {'Y' if gateB else 'N':>1s} "
                  f"{'Y' if gateC_point else 'N':>3s} {'Y' if gateC_1sig else 'N':>3s} {'PASS' if all_pass else 'FAIL':>4s}")

    # Finite-size scaling fits across N = {4000, 8000, 12000, 16000}
    Ns = [4000, 8000, 12000, 16000]
    scaling_fits = {}
    print("\n================ FINITE-SIZE SCALING FITS: R_cal(N) ================")
    for mode in ["eps_star", "eps_fix"]:
        scaling_fits[mode] = {}
        print(f"\n--- Scaling series: {mode} ---")
        for c in ["frac12", "frac125", "frac15", "frac18", "frac20"]:
            ys, ses, N_valid = [], [], []
            for N in Ns:
                lookup_mode = "eps_star" if (N == 8000 and mode == "eps_fix") else mode
                d = results[f"N{N}_{lookup_mode}"]["cuts"].get(c)
                if d is not None:
                    N_valid.append(N)
                    ys.append(d["R_cal"])
                    ses.append(d["R_cal_sem"])
            if len(N_valid) < 3:
                continue
            f0 = wls_fit(N_valid, ys, ses, power=None)
            f1 = wls_fit(N_valid, ys, ses, power=-0.25)
            f2 = wls_fit(N_valid, ys, ses, power=-0.50)
            scaling_fits[mode][c] = {"N": N_valid, "R_cal": ys, "R_cal_sem": ses,
                                     "const": f0, "pow_m025": f1, "pow_m050": f2}
            print(f"  {c:8s} (k={len(N_valid)}):")
            print(f"    const   : R_inf={f0['R_inf']:.3f}±{f0['R_inf_se']:.3f}  chi2/dof={f0['chi2']:.2f}/{f0['dof']} (p={f0['p_gof']:.3f})")
            print(f"    N^-1/4  : R_inf={f1['R_inf']:.3f}±{f1['R_inf_se']:.3f}, A={f1['A']:+.2f}±{f1['A_se']:.2f}  chi2/dof={f1['chi2']:.2f}/{f1['dof']} (p={f1['p_gof']:.3f})")
            print(f"    N^-1/2  : R_inf={f2['R_inf']:.3f}±{f2['R_inf_se']:.3f}, A={f2['A']:+.1f}±{f2['A_se']:.1f}  chi2/dof={f2['chi2']:.2f}/{f2['dof']} (p={f2['p_gof']:.3f})")

    # Empirical noise scaling SD(Mat-Rad) vs N for eps_star
    sd_scaling = {}
    print("\n================ EMPIRICAL NOISE SCALING: SD(Mat-Rad) vs N (eps_star) ================")
    for c in ["frac12", "frac15"]:
        Nv, sdv = [], []
        for N in Ns:
            d = results[f"N{N}_eps_star"]["cuts"].get(c)
            if d:
                Nv.append(N)
                sdv.append(d["Mat_minus_Rad"]["sd"])
        slope, intercept, rval, pval, stderr = stats.linregress(np.log(Nv), np.log(sdv))
        sd_scaling[c] = {"N": Nv, "SD": sdv, "log_log_slope": float(slope), "slope_se": float(stderr)}
        print(f"  {c:8s}: SD={ [round(x,3) for x in sdv] } | power-law exponent = {slope:+.3f} ± {stderr:.3f}")

    # Save JSON
    out_json = {
        "meta": {
            "description": "Wave 24 Agent 5 (Bridge 2) AVX-512 C/OpenMP BD4 continuum calibration closure",
            "eta_c": 1.30,
            "h": 1.0,
            "c0_eps_star": C0,
            "tol_bd4_weights": 1e-5,
            "gates": {
                "Gate_A_null_purity": "|t(Rad-Mink)| < 1.5",
                "Gate_B_ricci_detection": "t(Mat-Rad) >= +5.0 sigma",
                "Gate_C_continuum_calibration": "R_cal in [0.85, 1.15] (or |R_cal-1| <= SEM and SEM <= 0.15)",
            },
        },
        "ensembles": results,
        "scaling_fits": scaling_fits,
        "sd_scaling_eps_star": sd_scaling,
    }
    with open("wave24_summary.json", "w") as f:
        json.dump(out_json, f, indent=2)
    print("\nSaved wave24_summary.json")

    # Generate clean 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    N_grid = np.linspace(3500, 18000, 200)

    # Panel 1: R_cal(N) for frac12 and frac15 (eps_star)
    ax = axes[0]
    ax.axhspan(0.85, 1.15, color="#2ca02c", alpha=0.14, label="Gate C: [0.85, 1.15]")
    ax.axhline(1.0, color="#2ca02c", ls="--", lw=1.2)
    for c, col, mk, lab, dx in [("frac12", "#1f77b4", "o", "frac12 (core)", -220),
                                 ("frac15", "#d62728", "s", "frac15 (deep core)", 220)]:
        sf = scaling_fits["eps_star"][c]
        nv = np.array(sf["N"]) + dx
        ax.errorbar(nv, sf["R_cal"], yerr=sf["R_cal_sem"], fmt=mk, color=col, capsize=4, ms=6.5, lw=1.6, label=f"{lab} ($\\epsilon^*(N)$)")
        f1 = sf["pow_m025"]
        ax.plot(N_grid, f1["R_inf"] + f1["A"] * N_grid ** (-0.25), color=col, ls=":", lw=1.4,
                label=f"  WLS $N^{{-1/4}}$: $R_\\infty={f1['R_inf']:.2f}\\pm{f1['R_inf_se']:.2f}$")
    ax.set_title("BD4 Calibration Ratio $R_{\\mathrm{cal}}(N)$ ($\\epsilon^*(N)=c_0 N^{-1/4}$)", fontsize=11)
    ax.set_xlabel("Causal set size $N$")
    ax.set_ylabel("$R_{\\mathrm{cal}} = \\langle S_{\\mathrm{BD4}}(\\mathrm{Mat}-\\mathrm{Rad})\\rangle / \\langle R_{\\mathrm{true}}\\rangle$")
    ax.set_xticks(Ns)
    ax.set_ylim(0.3, 2.2)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel 2: t(Mat - Rad) vs N
    ax = axes[1]
    ax.axhline(5.0, color="#2ca02c", ls="--", lw=1.3, label="Gate B: $+5.0\\sigma$")
    for c, col, mk, lab in [("frac12", "#1f77b4", "o", "frac12 ($\\epsilon^*$)"),
                            ("frac15", "#d62728", "s", "frac15 ($\\epsilon^*$)"),
                            ("frac12", "#1f77b4", "^", "frac12 ($\\epsilon=0.030$)")]:
        mode = "eps_fix" if "0.030" in lab else "eps_star"
        ls = "--" if mode == "eps_fix" else "-"
        ts = [results[f"N{N}_{'eps_star' if (N == 8000 and mode == 'eps_fix') else mode}"]["cuts"][c]["Mat_minus_Rad"]["t"] for N in Ns]
        ax.plot(Ns, ts, marker=mk, color=col, ls=ls, lw=1.6, ms=6.5, label=lab)
    ax.set_title("Ricci Detection Significance $t(\\mathrm{Mat}-\\mathrm{Rad})$", fontsize=11)
    ax.set_xlabel("Causal set size $N$")
    ax.set_ylabel("Paired $t$-statistic ($\\sigma$)")
    ax.set_xticks(Ns)
    ax.set_ylim(0, 9.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    # Panel 3: t(Rad - Mink) null purity vs N
    ax = axes[2]
    ax.axhspan(-1.5, 1.5, color="#2ca02c", alpha=0.14, label="Gate A: $|t|<1.5$")
    ax.axhline(0.0, color="#555555", ls="-", lw=0.9)
    for c, col, mk, lab in [("frac12", "#1f77b4", "o", "frac12 ($\\epsilon^*$)"),
                            ("frac15", "#d62728", "s", "frac15 ($\\epsilon^*$)"),
                            ("frac12", "#1f77b4", "^", "frac12 ($\\epsilon=0.030$)")]:
        mode = "eps_fix" if "0.030" in lab else "eps_star"
        ls = "--" if mode == "eps_fix" else "-"
        ts = [results[f"N{N}_{'eps_star' if (N == 8000 and mode == 'eps_fix') else mode}"]["cuts"][c]["Rad_minus_Mink"]["t"] for N in Ns]
        ax.plot(Ns, ts, marker=mk, color=col, ls=ls, lw=1.6, ms=6.5, label=lab)
    ax.set_title("Null Purity $t(\\mathrm{Rad}-\\mathrm{Mink})$ ($R_{\\mathrm{Rad}}=R_{\\mathrm{Mink}}=0$)", fontsize=11)
    ax.set_xlabel("Causal set size $N$")
    ax.set_ylabel("Paired $t$-statistic ($\\sigma$)")
    ax.set_xticks(Ns)
    ax.set_ylim(-3.0, 2.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    fig.suptitle("Wave 24 Bridge 2: AVX-512 C/OpenMP 4D Benincasa–Dowker Continuum Calibration ($N=4\\mathrm{k}\\text{--}16\\mathrm{k}$)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig("wave24_bd4_scaling.png", bbox_inches="tight")
    print("Saved wave24_bd4_scaling.png")

if __name__ == "__main__":
    main()
