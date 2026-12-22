import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.makedirs("data", exist_ok=True)

SWEEPS = {
    24: (400, 1600, 2),
    36: (350, 1400, 2),
    48: (300, 1200, 2),
    64: (250, 1000, 2),
    80: (200, 800, 2),
}

jobs = []

# Part 1: mode=3 (S_BD + lam * sum_i R_loc(i)^2), eps=0.20
p1_configs = [
    (0.00, 2.0, 4.0, [24, 36, 48, 64, 80]),
    (0.35, 2.6, 5.4, [24, 36, 48, 64]),
    (0.55, 3.2, 6.8, [24, 36, 48, 64, 80]),
    (0.65, 3.4, 7.2, [24, 36, 48, 64, 80]),
    (0.75, 3.6, 7.8, [24, 36, 48, 64, 80]),
    (0.85, 3.8, 8.4, [24, 36, 48, 64, 80]),
]
for lam, bmin, bmax, Ns in p1_configs:
    for N in Ns:
        therm, meas, every = SWEEPS[N]
        out = f"data/p1_m3_lam{lam:.2f}_N{N}.csv"
        jobs.append(("p1_m3", 3, lam, N, bmin, bmax, 16, therm, meas, every, out, 1000 + int(lam*100)*31 + N))

# Part 2A: mode=1 (S_BD + gamma_A * sum_i (deg_link(i) - <deg>)^2), eps=0.20
P2_SWEEPS = {
    24: (250, 800, 2),
    36: (200, 600, 2),
    48: (150, 500, 2),
    64: (120, 400, 2),
}
p2a_configs = [
    (0.05, 2.0, 6.0, [24, 36, 48, 64]),
    (0.10, 2.0, 6.5, [24, 36, 48, 64]),
    (0.15, 2.0, 7.0, [24, 36, 48, 64]),
    (0.25, 2.0, 8.0, [24, 36, 48, 64]),
]
for gA, bmin, bmax, Ns in p2a_configs:
    for N in Ns:
        therm, meas, every = P2_SWEEPS[N]
        out = f"data/p2a_m1_gA{gA:.2f}_N{N}.csv"
        jobs.append(("p2a_m1", 1, gA, N, bmin, bmax, 12, therm, meas, every, out, 2000 + int(gA*100)*37 + N))

# Part 2B: mode=2 (S_BD + gamma_2 * N_links / N), eps=0.20
p2b_configs = [
    (1.00, 2.5, 6.0, [24, 36, 48, 64]),
    (2.00, 3.0, 7.5, [24, 36, 48, 64]),
    (3.00, 4.0, 9.0, [24, 36, 48, 64]),
    (4.00, 4.5, 10.5, [24, 36, 48, 64]),
]
for g2, bmin, bmax, Ns in p2b_configs:
    for N in Ns:
        therm, meas, every = P2_SWEEPS[N]
        out = f"data/p2b_m2_g2{g2:.2f}_N{N}.csv"
        jobs.append(("p2b_m2", 2, g2, N, bmin, bmax, 12, therm, meas, every, out, 3000 + int(g2*100)*41 + N))

def run_job(job):
    tag, mode, param, N, bmin, bmax, M, therm, meas, every, out, seed = job
    if os.path.exists(out) and os.path.getsize(out) > 200:
        return (out, 0.0, "skipped")
    t0 = time.time()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    cmd = [
        "./pt_2d_order",
        "--N", str(N),
        "--eps", "0.20",
        "--mode", str(mode),
        "--param", f"{param:.4f}",
        "--bmin", f"{bmin:.4f}",
        "--bmax", f"{bmax:.4f}",
        "--M", str(M),
        "--therm", str(therm),
        "--meas", str(meas),
        "--every", str(every),
        "--seed", str(seed),
        "--out", out,
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if res.returncode != 0:
        return (out, dt, f"ERROR: {res.stderr}")
    return (out, dt, "ok")

if __name__ == "__main__":
    print(f"Total jobs: {len(jobs)}", flush=True)
    t_start = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for fut in as_completed(futs):
            out, dt, status = fut.result()
            done += 1
            if done % 10 == 0 or done == len(jobs) or status != "ok":
                print(f"[{done:02d}/{len(jobs)}] {out} -> {status} ({dt:.1f}s) elapsed={time.time()-t_start:.1f}s", flush=True)
    print(f"ALL DONE in {time.time()-t_start:.1f}s", flush=True)
