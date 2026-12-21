import csv
import json
import math
from collections import defaultdict
import numpy as np
from scipy import stats

CUTS = [
    "np600", "np800", "np1000",
    "frac12", "frac15", "frac20",
    "ub_15_55", "ub_20_60",
    "ub_15_55_f12", "ub_15_55_f15",
    "ub_20_60_f12", "ub_20_60_f15",
]

def paired_stats(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    m = len(x)
    if m == 0:
        return dict(M=0, mean=float("nan"), sd=float("nan"), sem=float("nan"), t=float("nan"), p=float("nan"))
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if m > 1 else float("nan")
    sem = sd / math.sqrt(m) if m > 1 else float("nan")
    t = mean / sem if (sem and sem > 0) else float("nan")
    p = float(2.0 * stats.t.sf(abs(t), df=m - 1)) if m > 1 and np.isfinite(t) else float("nan")
    return dict(M=m, mean=mean, sd=sd, sem=sem, t=t, p=p)

def load_files(fnames):
    rows = defaultdict(list)
    for fname in fnames:
        with open(fname) as f:
            for r in csv.DictReader(f):
                rows[r["cut"]].append({
                    "R_mink": float(r["R_mink"]),
                    "R_rad": float(r["R_rad"]),
                    "R_mat": float(r["R_mat"]),
                    "R_true_mat": float(r["R_true_mat"]),
                    "cnt_mink": int(r["cnt_mink"]),
                    "cnt_rad": int(r["cnt_rad"]),
                    "cnt_mat": int(r["cnt_mat"]),
                    "npmean_mink": float(r["npmean_mink"]),
                    "npmean_rad": float(r["npmean_rad"]),
                    "npmean_mat": float(r["npmean_mat"]),
                })
    return rows

def summarize(rows, label):
    out = {}
    print(f"\n================ {label} ================")
    hdr = (f"{'cut':12s} {'c_M':>4s} {'c_R':>4s} {'c_T':>4s} {'np_R':>5s} {'np_T':>5s} {'R_true':>6s} | "
           f"{'Mat-Rad':>8s} {'SEM':>6s} {'t_MR':>6s} {'p_MR':>9s} {'ratio':>11s} | "
           f"{'Rad-Mink':>8s} {'SEM':>6s} {'t_RM':>6s} {'p_RM':>7s} | "
           f"{'Mat-Mink':>8s} {'t_MM':>6s} | {'C1':>2s} {'C2':>2s} {'C3':>2s} {'ALL':>4s}")
    print(hdr)
    print("-" * len(hdr))

    for c in CUTS:
        rs = rows[c]
        rm = np.array([r["R_mink"] for r in rs])
        rr = np.array([r["R_rad"] for r in rs])
        rmt = np.array([r["R_mat"] for r in rs])
        rt_arr = np.array([r["R_true_mat"] for r in rs])
        rt = float(np.nanmean(rt_arr)) if np.any(np.isfinite(rt_arr)) else float("nan")
        cm = float(np.mean([r["cnt_mink"] for r in rs]))
        cr = float(np.mean([r["cnt_rad"] for r in rs]))
        ct = float(np.mean([r["cnt_mat"] for r in rs]))
        npr = float(np.nanmean([r["npmean_rad"] for r in rs])) if np.any(np.isfinite([r["npmean_rad"] for r in rs])) else float("nan")
        npt = float(np.nanmean([r["npmean_mat"] for r in rs])) if np.any(np.isfinite([r["npmean_mat"] for r in rs])) else float("nan")

        s_mr = paired_stats(rmt - rr)
        s_rm = paired_stats(rr - rm)
        s_mm = paired_stats(rmt - rm)
        ratio = s_mr["mean"] / rt if (np.isfinite(rt) and rt > 0) else float("nan")
        ratio_sem = s_mr["sem"] / rt if (np.isfinite(rt) and rt > 0) else float("nan")

        c1 = bool(np.isfinite(s_rm["t"]) and abs(s_rm["t"]) < 1.5 and s_rm["p"] > 0.10)
        c2 = bool(np.isfinite(s_mr["t"]) and s_mr["t"] >= 5.0)
        c3 = bool(np.isfinite(ratio) and 0.80 <= ratio <= 1.20)
        all_ok = c1 and c2 and c3

        out[c] = {
            "M": len(rs),
            "cnt_mink": cm, "cnt_rad": cr, "cnt_mat": ct,
            "npmean_rad": npr, "npmean_mat": npt, "R_true_mat": rt,
            "R_mink": float(np.nanmean(rm)), "R_rad": float(np.nanmean(rr)), "R_mat": float(np.nanmean(rmt)),
            "Mat_minus_Rad": s_mr,
            "Rad_minus_Mink": s_rm,
            "Mat_minus_Mink": s_mm,
            "ratio": ratio, "ratio_sem": ratio_sem,
            "pass_C1_null_purity": c1,
            "pass_C2_5sigma_MR": c2,
            "pass_C3_calib_080_120": c3,
            "pass_ALL": all_ok,
        }

        if s_mr["M"] == 0:
            print(f"{c:12s} {cm:4.0f} {cr:4.0f} {ct:4.0f} {npr:5.0f} {'nan':>5s} {'nan':>6s} | "
                  f"{'nan':>8s} {'nan':>6s} {'nan':>6s} {'nan':>9s} {'nan':>11s} | "
                  f"{s_rm['mean']:8.3f} {s_rm['sem']:6.3f} {s_rm['t']:+6.2f} {s_rm['p']:7.3f} | "
                  f"{'nan':>8s} {'nan':>6s} | {'Y' if c1 else 'N':>2s} {'N':>2s} {'N':>2s} {'FAIL':>4s}")
            continue

        rstr = f"{ratio:5.2f}±{ratio_sem:.2f}"
        print(f"{c:12s} {cm:4.0f} {cr:4.0f} {ct:4.0f} {npr:5.0f} {npt:5.0f} {rt:6.3f} | "
              f"{s_mr['mean']:8.3f} {s_mr['sem']:6.3f} {s_mr['t']:+6.2f} {s_mr['p']:9.2e} {rstr:>11s} | "
              f"{s_rm['mean']:8.3f} {s_rm['sem']:6.3f} {s_rm['t']:+6.2f} {s_rm['p']:7.3f} | "
              f"{s_mm['mean']:8.3f} {s_mm['t']:+6.2f} | {'Y' if c1 else 'N':>2s} {'Y' if c2 else 'N':>2s} {'Y' if c3 else 'N':>2s} {'PASS' if all_ok else 'FAIL':>4s}")
    return out

if __name__ == "__main__":
    s_main = summarize(load_files(["wave23_N8000_M250_eps03.csv"]), "MAIN RUN: N=8000, M=250, eta_c=1.30, eps*=0.030 (seed=20262301)")
    s_pool = summarize(load_files(["pilot_eps03_M40.csv", "wave23_N8000_M250_eps03.csv"]), "POOLED INDEPENDENT: N=8000, M=290, eta_c=1.30, eps*=0.030 (seeds 90000001 + 20262301)")
    with open("wave23_summary.json", "w") as f:
        json.dump({"main_M250": s_main, "pooled_M290": s_pool}, f, indent=2)
    print("\nSaved wave23_summary.json")
