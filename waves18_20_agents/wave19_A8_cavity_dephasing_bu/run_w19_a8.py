"""
Parallel runner for Wave 19 Agent 8 full sweep (2 CPU workers, incremental JSON save).
Modes:
  python3 -u run_w19_a8.py chi2   -> chi=2, N=12 (dim=4,096), 16 seeds all configs
  python3 -u run_w19_a8.py chi4   -> chi=4, N=8  (dim=65,536), 16 seeds pure / 6 seeds x 3 branches mixed
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from w19_a8_full_sweep import simulate_seed, estimate_page_time


def _worker(args):
    chi, N, eta, tau, p_d, seed, n_branches = args
    return simulate_seed(
        chi=chi, N=N, eta_back=eta, tau_cav=tau, p_deph=p_d,
        seed=seed, n_branches=n_branches,
    )


def run_config_parallel(executor, chi, N, eta_back, tau_cav, p_deph,
                        n_seeds, base_seed, n_branches=3):
    t0 = time.time()
    tasks = [
        (
            chi, N, eta_back, tau_cav, p_deph,
            base_seed + s * 97 + int(eta_back * 1000) * 13 + tau_cav * 7 + int(p_deph * 10) * 3,
            n_branches,
        )
        for s in range(n_seeds)
    ]
    all_res = list(executor.map(_worker, tasks))
    min_len = min(len(r["page_S"]) for r in all_res)

    mean_page_S = np.mean([r["page_S"][:min_len] for r in all_res], axis=0)
    std_page_S = np.std([r["page_S"][:min_len] for r in all_res], axis=0)
    mean_petz_r = np.mean([r["petz_r"][:min_len] for r in all_res], axis=0)
    std_petz_r = np.std([r["petz_r"][:min_len] for r in all_res], axis=0)
    mean_petz_rc = np.mean([r["petz_rc"][:min_len] for r in all_res], axis=0)
    med_sa = np.median([r["super_add"][:min_len] for r in all_res], axis=0)
    mean_cav = np.mean([r["cav_size"][:min_len] for r in all_res], axis=0)
    bek_viols = sum(r["bek_viols"] for r in all_res)
    bek_checks = sum(r["bek_checks"] for r in all_res)

    t_page = estimate_page_time(mean_page_S)
    t_eval_idx = min_len // 2
    elapsed = time.time() - t0
    eff_K = n_branches if (p_deph > 0.0 and tau_cav > 0 and eta_back > 0.0) else 1

    return {
        "chi": chi,
        "N": N,
        "dim": chi ** N,
        "eta_back": eta_back,
        "tau_cav": tau_cav,
        "p_deph": p_deph,
        "n_seeds": n_seeds,
        "n_branches": eff_K,
        "n_trajectories": n_seeds * eff_K,
        "elapsed_s": round(elapsed, 2),
        "t_page": float(t_page),
        "page_S_peak": float(np.max(mean_page_S)),
        "mean_page_S": [float(x) for x in mean_page_S],
        "std_page_S": [float(x) for x in std_page_S],
        "mean_petz_r": [float(x) for x in mean_petz_r],
        "std_petz_r": [float(x) for x in std_petz_r],
        "mean_petz_rc": [float(x) for x in mean_petz_rc],
        "median_super_add": [float(x) for x in med_sa],
        "mean_cav_size": [float(x) for x in mean_cav],
        "petz_r_mid": float(mean_petz_r[t_eval_idx]),
        "petz_r_mid_std": float(std_petz_r[t_eval_idx]),
        "petz_rc_mid": float(mean_petz_rc[t_eval_idx]),
        "petz_r_post": float(mean_petz_r[min(t_eval_idx + 1, min_len - 1)]),
        "petz_rc_post": float(mean_petz_rc[min(t_eval_idx + 1, min_len - 1)]),
        "super_add_mid": float(med_sa[t_eval_idx]),
        "super_add_post": float(med_sa[min(t_eval_idx + 1, min_len - 1)]),
        "bek_viols": bek_viols,
        "bek_checks": bek_checks,
        "t_eval_step": t_eval_idx + 1,
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "chi2"
    out_file = f"w19_a8_{mode}.json"
    results = []
    t_all = time.time()

    with ProcessPoolExecutor(max_workers=2) as ex:
        if mode == "chi2":
            chi, N, base_seed = 2, 12, 2000
            print(f"=== {mode}: chi={chi}, N={N} (dim={chi**N}) ===", flush=True)
            base = run_config_parallel(ex, chi, N, 0.0, 0, 0.0, n_seeds=16, base_seed=base_seed, n_branches=3)
            results.append(base)
            print(f"[eta=0.00 tau=0 p=0.0] t_page={base['t_page']:.3f} peakS={base['page_S_peak']:.3f} "
                  f"F_R={base['petz_r_mid']:.4f} bek={base['bek_viols']}/{base['bek_checks']} ({base['elapsed_s']}s)", flush=True)
            for eta in [0.15, 0.30]:
                for tau in [0, 1, 2, 4]:
                    p_list = [0.0] if tau == 0 else [0.0, 0.5, 1.0]
                    for p_d in p_list:
                        n_s = 16 if (p_d == 0.0 or tau == 0) else 12
                        res = run_config_parallel(ex, chi, N, eta, tau, p_d, n_seeds=n_s, base_seed=base_seed, n_branches=3)
                        results.append(res)
                        dtp = res["t_page"] - base["t_page"]
                        print(f"[eta={eta:.2f} tau={tau} p={p_d:.1f} n={n_s}x{res['n_branches']}] "
                              f"dt_page={dtp:+.3f} F_R={res['petz_r_mid']:.4f} F_RC={res['petz_rc_mid']:.4f} "
                              f"SA_post={res['super_add_post']:.1f} bek={res['bek_viols']}/{res['bek_checks']} "
                              f"({res['elapsed_s']}s)", flush=True)
        elif mode == "chi4":
            chi, N, base_seed = 4, 8, 4000
            print(f"=== {mode}: chi={chi}, N={N} (dim={chi**N}) ===", flush=True)
            base = run_config_parallel(ex, chi, N, 0.0, 0, 0.0, n_seeds=16, base_seed=base_seed, n_branches=3)
            results.append(base)
            print(f"[eta=0.00 tau=0 p=0.0] t_page={base['t_page']:.3f} peakS={base['page_S_peak']:.3f} "
                  f"F_R={base['petz_r_mid']:.4f} bek={base['bek_viols']}/{base['bek_checks']} ({base['elapsed_s']}s)", flush=True)
            for eta in [0.15, 0.30]:
                for tau in [0, 1, 2, 4]:
                    p_list = [0.0] if tau == 0 else [0.0, 0.5, 1.0]
                    for p_d in p_list:
                        n_s = 16 if (p_d == 0.0 or tau == 0) else 6
                        res = run_config_parallel(ex, chi, N, eta, tau, p_d, n_seeds=n_s, base_seed=base_seed, n_branches=3)
                        results.append(res)
                        dtp = res["t_page"] - base["t_page"]
                        print(f"[eta={eta:.2f} tau={tau} p={p_d:.1f} n={n_s}x{res['n_branches']}] "
                              f"dt_page={dtp:+.3f} F_R={res['petz_r_mid']:.4f} F_RC={res['petz_rc_mid']:.4f} "
                              f"SA_post={res['super_add_post']:.1f} bek={res['bek_viols']}/{res['bek_checks']} "
                              f"({res['elapsed_s']}s)", flush=True)
                        # Incremental save
                        with open(out_file, "w") as f:
                            json.dump(results, f, indent=2)

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_file} ({len(results)} configs). Total elapsed: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
