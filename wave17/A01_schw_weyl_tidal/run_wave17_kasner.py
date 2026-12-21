"""Wave 17 Agent 1 (Part B): Kasner Uncapped A_mid Finite-Size Scaling (t_c=0.60, N in {1500, 3000, 5000}).

Uses uncapped order-theoretic middle antichain A_mid and M=30 realizations per condition.
Note: Minkowski N=3000 M=50 is reused from wave17_schwarzschild.csv.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import time
from multiprocessing import Pool
import numpy as np

from weyl_wave17 import (
    sample_minkowski_diamond,
    sample_kasner_diamond,
    compute_observables_uncapped,
)


def _worker(task):
    spacetime, tc, N, rep, seed = task
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    if spacetime == "minkowski":
        _, C = sample_minkowski_diamond(N, rng, tau=1.0)
        K_val = 0.0
    elif spacetime == "kasner":
        _, C = sample_kasner_diamond(N, rng, tc=tc, tau=1.0)
        K_val = 64.0 / (27.0 * (tc ** 4))
    else:
        raise ValueError(spacetime)
    obs = compute_observables_uncapped(C)
    elapsed = time.perf_counter() - t0
    row = {
        "spacetime": spacetime,
        "M_over_r0": float(tc),
        "tau": 1.0,
        "N": int(N),
        "rep": int(rep),
        "seed": int(seed),
        "K": float(K_val),
        "sqrt_K": float(np.sqrt(K_val)),
        "sqrt_K_tau2": float(np.sqrt(K_val)),
        "elapsed_s": round(elapsed, 3),
    }
    row.update(obs)
    return row


def main():
    t_start = time.perf_counter()
    tasks = []
    base_seed = 171000
    idx = 0
    M_reps = 30
    # N=1500: Mink M=30, Kasner M=30
    for rep in range(M_reps):
        tasks.append(("minkowski", 0.0, 1500, rep, base_seed + idx))
        idx += 1
    for rep in range(M_reps):
        tasks.append(("kasner", 0.60, 1500, rep, base_seed + idx))
        idx += 1
    # N=3000: Kasner M=30 (Minkowski N=3000 M=50 reused from Part A)
    for rep in range(M_reps):
        tasks.append(("kasner", 0.60, 3000, rep, base_seed + idx))
        idx += 1
    # N=5000: Mink M=30, Kasner M=30
    for rep in range(M_reps):
        tasks.append(("minkowski", 0.0, 5000, rep, base_seed + idx))
        idx += 1
    for rep in range(M_reps):
        tasks.append(("kasner", 0.60, 5000, rep, base_seed + idx))
        idx += 1

    print(f"[Wave 17 Part B] Running {len(tasks)} realizations (Kasner uncapped A_mid, N=1500,3000,5000) on 2 workers...", flush=True)
    rows = []
    with Pool(processes=2) as pool:
        for i, res in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), 1):
            rows.append(res)
            if i % 30 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done ({time.perf_counter() - t_start:.1f}s)", flush=True)

    rows.sort(key=lambda r: (r["spacetime"], r["N"], r["rep"]))
    out_csv = "wave17_kasner.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Wave 17 Part B] Saved {out_csv} ({len(rows)} rows) in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
