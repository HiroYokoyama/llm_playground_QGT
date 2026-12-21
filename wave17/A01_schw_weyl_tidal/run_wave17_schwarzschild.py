"""Wave 17 Agent 1 (Part A): Strong-Tidal Zero-Shear Schwarzschild Diamonds (N=3000, M=50 each).

Parameter family: M/r0 = 0.40 (r0 = 1.0, peaks sqrt(K) at fixed r0), tau in {1.30, 1.60, 1.90, 2.20}
giving sqrt(K)*tau^2 in {1.568, 2.376, 3.350, 4.492} (matching Kasner's sqrt(K)*tau^2 = 4.277!).
All diamonds strictly outside isotropic horizon r_h = M/2 = 0.20 (r_min/r_h in [2.32x, 3.14x]).
Uses uncapped order-theoretic middle antichain A_mid.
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
    sample_schwarzschild_diamond,
    compute_observables_uncapped,
)


def _worker(task):
    spacetime, mr, tau, N, rep, seed = task
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    if spacetime == "minkowski":
        _, C = sample_minkowski_diamond(N, rng, tau=1.0)
        K_val = 0.0
        skt2 = 0.0
    elif spacetime == "schwarzschild":
        r0 = 1.0
        M = mr * r0
        _, C = sample_schwarzschild_diamond(N, rng, M_over_r0=mr, r0=r0, tau=tau)
        r_areal = r0 * (1.0 + M / (2.0 * r0)) ** 2
        K_val = 48.0 * M * M / (r_areal ** 6)
        skt2 = float(np.sqrt(K_val) * (tau ** 2))
    else:
        raise ValueError(spacetime)
    obs = compute_observables_uncapped(C)
    elapsed = time.perf_counter() - t0
    row = {
        "spacetime": spacetime,
        "M_over_r0": float(mr),
        "tau": float(tau),
        "N": int(N),
        "rep": int(rep),
        "seed": int(seed),
        "K": float(K_val),
        "sqrt_K": float(np.sqrt(K_val)),
        "sqrt_K_tau2": skt2,
        "elapsed_s": round(elapsed, 3),
    }
    row.update(obs)
    return row


def main():
    t_start = time.perf_counter()
    tasks = []
    base_seed = 170000
    idx = 0
    M_reps = 50
    for rep in range(M_reps):
        tasks.append(("minkowski", 0.0, 1.0, 3000, rep, base_seed + idx))
        idx += 1
    for tau in [1.30, 1.60, 1.90, 2.20]:
        for rep in range(M_reps):
            tasks.append(("schwarzschild", 0.40, tau, 3000, rep, base_seed + idx))
            idx += 1

    print(f"[Wave 17 Part A] Running {len(tasks)} realizations (N=3000, M={M_reps} each, uncapped A_mid) on 2 workers...", flush=True)
    rows = []
    with Pool(processes=2) as pool:
        for i, res in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), 1):
            rows.append(res)
            if i % 50 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done ({time.perf_counter() - t_start:.1f}s)", flush=True)

    rows.sort(key=lambda r: (r["spacetime"], r["N"], r["tau"], r["rep"]))
    out_csv = "wave17_schwarzschild.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Wave 17 Part A] Saved {out_csv} ({len(rows)} rows) in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
