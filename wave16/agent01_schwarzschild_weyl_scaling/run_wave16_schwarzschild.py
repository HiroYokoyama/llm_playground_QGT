"""Wave 16 Agent 1 (Part A): Zero-Shear Schwarzschild Tidal Diamonds (N=3000, M=40 each)."""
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
    sample_schwarzschild_diamond,
    compute_observables,
)


def _worker(task):
    spacetime, param, N, rep, seed = task
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    if spacetime == "minkowski":
        _, C = sample_minkowski_diamond(N, rng, tau=1.0)
        K_val = 0.0
    elif spacetime == "schwarzschild":
        r0 = 1.0
        M = param * r0
        _, C = sample_schwarzschild_diamond(N, rng, M_over_r0=param, r0=r0, tau=1.0)
        r_areal = r0 * (1.0 + M / (2.0 * r0)) ** 2
        K_val = 48.0 * M * M / (r_areal ** 6)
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
    base_seed = 160000
    idx = 0
    for rep in range(40):
        tasks.append(("minkowski", 0.0, 3000, rep, base_seed + idx)); idx += 1
    for mr in [0.05, 0.10, 0.15, 0.20]:
        for rep in range(40):
            tasks.append(("schwarzschild", mr, 3000, rep, base_seed + idx)); idx += 1

    print(f"[Part A] Running {len(tasks)} realizations (N=3000, M=40 each) on 2 workers...")
    rows = []
    with Pool(processes=2) as pool:
        for i, res in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), 1):
            rows.append(res)
            if i % 40 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done ({time.perf_counter() - t_start:.1f}s)")

    rows.sort(key=lambda r: (r["spacetime"], r["N"], r["param"], r["rep"]))
    with open("wave16_schwarzschild.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Part A] Saved wave16_schwarzschild.csv ({len(rows)} rows) in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
