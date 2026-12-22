import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

def f_mm(d):
    return math.gamma(d + 1.0) * math.gamma(d / 2.0) / (2.0 * math.gamma(1.5 * d))

def invert_mm(f_obs):
    # f(d) is strictly decreasing in d
    if f_obs >= f_mm(0.5):
        return 0.5
    if f_obs <= f_mm(12.0):
        return 12.0
    lo, hi = 0.5, 12.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f_mm(mid) > f_obs:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return None, None, None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx == 0:
        return None, None, None
    b = sxy / sxx
    a = my - b * mx
    if n > 2:
        rss = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
        se = math.sqrt(rss / ((n - 2) * sxx))
    else:
        se = 0.0
    return b, se, a

def load_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) if k not in ("N", "mode", "n_samp") else int(v) for k, v in r.items()})
    return rows

def interp_u4(rows, beta_q):
    if beta_q <= rows[0]["beta"]:
        return rows[0]["U4_S"]
    if beta_q >= rows[-1]["beta"]:
        return rows[-1]["U4_S"]
    for i in range(len(rows) - 1):
        b0, b1 = rows[i]["beta"], rows[i + 1]["beta"]
        if b0 <= beta_q <= b1:
            t = (beta_q - b0) / (b1 - b0)
            return rows[i]["U4_S"] * (1 - t) + rows[i + 1]["U4_S"] * t
    return None

def find_u4_crossings(series_by_N):
    Ns = sorted(series_by_N.keys())
    crossings = []
    for i in range(len(Ns) - 1):
        N1, N2 = Ns[i], Ns[i + 1]
        r1, r2 = series_by_N[N1], series_by_N[N2]
        bmin = max(r1[0]["beta"], r2[0]["beta"])
        bmax = min(r1[-1]["beta"], r2[-1]["beta"])
        if bmax <= bmin:
            continue
        # Scan grid of 200 points
        steps = 200
        prev_b = bmin
        prev_d = interp_u4(r1, prev_b) - interp_u4(r2, prev_b)
        for s in range(1, steps + 1):
            b = bmin + (bmax - bmin) * s / steps
            d = interp_u4(r1, b) - interp_u4(r2, b)
            if prev_d == 0 or (prev_d < 0 and d > 0) or (prev_d > 0 and d < 0):
                # Linear refine
                t = abs(prev_d) / (abs(prev_d) + abs(d)) if (abs(prev_d) + abs(d)) > 0 else 0.5
                bc = prev_b + t * (b - prev_b)
                u4c = 0.5 * (interp_u4(r1, bc) + interp_u4(r2, bc))
                # Keep only positive/meaningful crossings
                crossings.append({"pair": f"{N1}-{N2}", "beta_cross": round(bc, 4), "U4_cross": round(u4c, 4)})
            prev_b, prev_d = b, d
    return crossings

def summarize_group(prefix, label, param_regex):
    groups = defaultdict(dict)
    for path in sorted(glob.glob(f"data/{prefix}_*.csv")):
        m = re.search(param_regex, os.path.basename(path))
        if not m:
            continue
        param = float(m.group(1))
        N = int(m.group(2))
        groups[param][N] = load_csv(path)

    out = {}
    print(f"\n==================== {label} ====================")
    print(f"{'param':>6} {'Ns':<16} {'g/nu(all)':>14} {'g/nu(>=36)':>14} {'g/nu(>=48)':>14} {'chi_peak(N)':<38} {'BC_max':>7} {'U4_max':>7} {'dMM(bc)':>7} {'lfrac(bc)':>9} {'H(bc)':>6}")
    for param in sorted(groups.keys()):
        by_N = groups[param]
        Ns = sorted(by_N.keys())
        peaks = {}
        for N in Ns:
            rows = by_N[N]
            pk = max(rows, key=lambda r: r["chi_S"])
            d_mm = invert_mm(pk["ord_frac"])
            peaks[N] = {
                "beta_c": pk["beta"],
                "chi_S_max": pk["chi_S"],
                "chi_Seff_max": pk["chi_Seff"],
                "U4_S_at_peak": pk["U4_S"],
                "U4_S_max": max(r["U4_S"] for r in rows),
                "BC_S_at_peak": pk["BC_S"],
                "BC_S_max": max(r["BC_S"] for r in rows),
                "ord_frac": pk["ord_frac"],
                "d_MM": d_mm,
                "link_frac": pk["link_frac"],
                "mean_H": pk["mean_H"],
                "mean_Rloc2": pk["mean_Rloc2"],
                "mean_degvar": pk["mean_degvar"],
                "acc_rate": pk["acc_rate"],
                "min_swap": min(r["swap_rate"] for r in rows[:-1]) if len(rows) > 1 else 0.0,
            }

        def fit_gnu(minN):
            sub = [N for N in Ns if N >= minN and peaks[N]["chi_S_max"] > 0]
            if len(sub) < 2:
                return None, None
            b, se, _ = ols_slope([math.log(N) for N in sub], [math.log(peaks[N]["chi_S_max"]) for N in sub])
            return b, se

        g_all, se_all = fit_gnu(24)
        g_36, se_36 = fit_gnu(36)
        g_48, se_48 = fit_gnu(48)
        cross = find_u4_crossings(by_N)

        N_max = Ns[-1]
        pk_str = " ".join(f"{peaks[N]['chi_S_max']:.3f}" for N in Ns)
        def fmt(g, se):
            return f"{g:+.3f}+/-{se:.3f}" if g is not None else "n/a"

        print(f"{param:6.2f} {str(Ns):<16} {fmt(g_all,se_all):>14} {fmt(g_36,se_36):>14} {fmt(g_48,se_48):>14} {pk_str:<38} "
              f"{peaks[N_max]['BC_S_max']:7.3f} {peaks[N_max]['U4_S_max']:7.3f} {peaks[N_max]['d_MM']:7.3f} {peaks[N_max]['link_frac']:9.3f} {peaks[N_max]['mean_H']:6.2f}")

        # Flag if peak is on boundary
        bflags = []
        for N in Ns:
            rows = by_N[N]
            if peaks[N]["beta_c"] == rows[0]["beta"] or peaks[N]["beta_c"] == rows[-1]["beta"]:
                bflags.append(f"N={N}@edge({peaks[N]['beta_c']:.2f})")
        if bflags:
            print(f"   [EDGE WARNING] {', '.join(bflags)}")

        out[f"{param:.2f}"] = {
            "Ns": Ns,
            "gamma_over_nu_all": g_all,
            "gamma_over_nu_all_se": se_all,
            "gamma_over_nu_ge36": g_36,
            "gamma_over_nu_ge36_se": se_36,
            "gamma_over_nu_ge48": g_48,
            "gamma_over_nu_ge48_se": se_48,
            "peaks": {str(k): v for k, v in peaks.items()},
            "u4_crossings": cross,
            "edge_warnings": bflags,
        }
    return out

if __name__ == "__main__":
    summary = {
        "part1_local_R2": summarize_group("p1_m3", "Part 1: S_BD + lam * sum R_loc^2 (mode=3, eps=0.20)", r"lam([0-9.]+)_N([0-9]+)"),
        "part2a_degvar": summarize_group("p2a_m1", "Part 2A: S_BD + gamma_A * sum (deg_link - <deg>)^2 (mode=1, eps=0.20)", r"gA([0-9.]+)_N([0-9]+)"),
        "part2b_nlinks": summarize_group("p2b_m2", "Part 2B: S_BD + gamma_2 * N_links / N (mode=2, eps=0.20)", r"g2([0-9.]+)_N([0-9]+)"),
    }
    with open("summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved summary.json")
