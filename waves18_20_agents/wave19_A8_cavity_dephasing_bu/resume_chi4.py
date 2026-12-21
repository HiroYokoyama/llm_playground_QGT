"""
Resumes chi=4, N=8 sweep from w19_a8_chi4.json checkpoint for a specified eta_back.
Usage: python3 -u resume_chi4.py 0.15
       python3 -u resume_chi4.py 0.30
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from run_w19_a8 import run_config_parallel


def main():
    target_eta = float(sys.argv[1])
    out_file = "w19_a8_chi4.json"
    results = json.load(open(out_file))
    done = {(round(r["eta_back"], 2), int(r["tau_cav"]), round(r["p_deph"], 1)) for r in results}
    base = next(r for r in results if r["eta_back"] == 0.0)

    chi, N, base_seed = 4, 8, 4000
    t_all = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        for tau in [0, 1, 2, 4]:
            p_list = [0.0] if tau == 0 else [0.0, 0.5, 1.0]
            for p_d in p_list:
                key = (round(target_eta, 2), int(tau), round(p_d, 1))
                if key in done:
                    continue
                n_s = 12 if (p_d == 0.0 or tau == 0) else 6
                res = run_config_parallel(ex, chi, N, target_eta, tau, p_d, n_seeds=n_s, base_seed=base_seed, n_branches=3)
                results.append(res)
                dtp = res["t_page"] - base["t_page"]
                print(f"[eta={target_eta:.2f} tau={tau} p={p_d:.1f} n={n_s}x{res['n_branches']}] "
                      f"dt_page={dtp:+.3f} F_R={res['petz_r_mid']:.4f} F_RC={res['petz_rc_mid']:.4f} "
                      f"SA_post={res['super_add_post']:.1f} bek={res['bek_viols']}/{res['bek_checks']} "
                      f"({res['elapsed_s']}s)", flush=True)
                with open(out_file, "w") as f:
                    json.dump(results, f, indent=2)
    print(f"Finished eta={target_eta:.2f}. Total configs in {out_file}: {len(results)}. Elapsed: {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
