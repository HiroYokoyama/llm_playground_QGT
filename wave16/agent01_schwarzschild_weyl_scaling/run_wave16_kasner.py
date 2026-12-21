"""Wave 16 Agent 1 (Part B): Kasner Finite-Size Scaling (tc=0.60, K=18.290, N in {1500, 3000, 5000})."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import time
from multiprocessing import Pool
import numpy as np

from weyl_wave16 import (
    sample_minkowski_diamond,
    sample_kasner_diamond,
    compute_observables,
)


def _worker(task):
    spacetime, param, N, rep, seed = task
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    if spacetime == "minkowski":
        _, C = sample_minkowski_diamond(N, rng, tau=1.0)
        K_val = 0.0
    elif spacetime == "kasner":
        _, C = sample_kasner_diamond(N, rng, tc=param, tau=1.0)
        K_val = 64.0 / (27.0 * (param ** 4))
    else:
        raise ValueError(spacetime)
    obs = compute_observables(C)
    elapsed = time.perf_counter() - t0
    row = {
        "spacetime": spacetime,
        "param": float(param),
        "N": int(N),
        "rep": int(rep),
        "seed": int(seed),
        "K": float(K_val),
        "sqrt_K": float(np.sqrt(K_val)),
        "elapsed_s": round(elapsed, 3),
    }
    row.update(obs)
    return row


def main():
    t_start = time.perf_counter()
    tasks = []
    base_seed = 161000
    idx = 0
    # N=1500: Mink M=30, Kasner M=30
    for rep in range(30):
        tasks.append(("minkowski", 0.0, 1500, rep, base_seed + idx)); idx += 1
    for rep in range(30):
        tasks.append(("kasner", 0.60, 1500, rep, base_seed + idx)); idx += 1
    # N=3000: Kasner M=30 (Minkowski N=3000 M=40 reused from Part A)
    for rep in range(30):
        tasks.append(("kasner", 0.60, 3000, rep, base_seed + idx)); idx += 1
    # N=5000: Mink M=30, Kasner M=30
    for rep in range(30):
        tasks.append(("minkowski", 0.0, 5000, rep, base_seed + idx)); idx += 1
    for rep in range(30):
        tasks.append(("kasner", 0.60, 5000, rep, base_seed + idx)); idx += 1

    print(f"[Part B] Running {len(tasks)} realizations (Kasner scaling N=1500,3000,5000) on 2 workers...")
    rows = []
    with Pool(processes=2) as pool:
        for i, res in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), 1):
            rows.append(res)
            if i % 30 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done ({time.perf_counter() - t_start:.1f}s)")

    rows.sort(key=lambda r: (r["spacetime"], r["N"], r["param"], r["rep"]))
    with open("wave16_kasner.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Part B] Saved wave16_kasner.csv ({len(rows)} rows) in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
