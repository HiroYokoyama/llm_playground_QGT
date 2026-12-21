import csv
import math
from collections import defaultdict
import numpy as np
from scipy import stats

CUTS = [
    "np600", "np800", "np1000",
    "frac12", "frac15", "frac20",
    "ub_15_55", "ub_20_60",
    "ub_15_55_f12", "ub_15_55_f15",
    "ub_20_60_f12", "ub_20_60_f15"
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

def analyze_file(fname, label):
    rows = defaultdict(list)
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
    print(f"\n================ {label} ({fname}) ================")
    hdr = (f"{'cut':12s} {'c_M':>4s} {'c_R':>4s} {'c_T':>4s} {'np_R':>5s} {'np_T':>5s} {'R_true':>6s} | "
           f"{'Mat-Rad':>8s} {'SEM':>6s} {'t_MR':>6s} {'ratio':>11s} | "
           f"{'Rad-Mink':>8s} {'SEM':>6s} {'t_RM':>6s} {'p_RM':>8s} | {'t_MM':>6s}")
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

        if s_mr["M"] == 0 and s_rm["M"] == 0:
            print(f"{c:12s} {cm:4.0f} {cr:4.0f} {ct:4.0f}  EMPTY")
            continue
        rstr = f"{ratio:5.2f}±{ratio_sem:.2f}" if np.isfinite(ratio) else "    nan    "
        t_mr_s = f"{s_mr['t']:+6.2f}" if np.isfinite(s_mr["t"]) else "   nan"
        t_rm_s = f"{s_rm['t']:+6.2f}" if np.isfinite(s_rm["t"]) else "   nan"
        p_rm_s = f"{s_rm['p']:8.3f}" if np.isfinite(s_rm["p"]) else "     nan"
        t_mm_s = f"{s_mm['t']:+6.2f}" if np.isfinite(s_mm["t"]) else "   nan"
        print(f"{c:12s} {cm:4.0f} {cr:4.0f} {ct:4.0f} {npr:5.0f} {npt:5.0f} {rt:6.3f} | "
              f"{s_mr['mean']:8.3f} {s_mr['sem']:6.3f} {t_mr_s} {rstr:>11s} | "
              f"{s_rm['mean']:8.3f} {s_rm['sem']:6.3f} {t_rm_s} {p_rm_s} | {t_mm_s}")

if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]:
        analyze_file(f, f)
