"""
Wave 17 Agent 3: Analytical scale-invariance check & N=6000/8000 timing benchmark.
"""
import time
import numpy as np
from scipy.integrate import quad

T0 = 0.17

def matter_stats(f, t0=T0):
    eta0 = 3.0 * t0
    eta_min = eta0 * (1.0 - f)
    eta_max = eta0 * (1.0 + f)
    tau = (eta_max**3 - eta_min**3) / (27.0 * t0**2)
    a_fn = lambda e: (e / eta0) ** 2
    R_fn = lambda e: (4.0 / (3.0 * t0**2)) * (eta0 / e) ** 6

    den = lambda e: (a_fn(e) ** 4) * (min(e - eta_min, eta_max - e) ** 3)
    num = lambda e: den(e) * R_fn(e)
    d_val = quad(den, eta_min, eta_max, epsabs=1e-12, epsrel=1e-10)[0]
    n_val = quad(num, eta_min, eta_max, epsabs=1e-12, epsrel=1e-10)[0]
    V4 = (4.0 * np.pi / 3.0) * d_val
    R_vol = n_val / d_val
    V4_mink = (np.pi / 24.0) * (tau ** 4)
    # Dimensionless signal invariant under t0 scaling
    dim_sig_vol = R_vol * np.sqrt(V4)
    return {
        "f": f,
        "t0": t0,
        "eta_min": eta_min,
        "eta_max": eta_max,
        "tau": tau,
        "V4": V4,
        "V4_mink": V4_mink,
        "ratio_V4": V4 / V4_mink,
        "R_vol": R_vol,
        "R_t0": 4.0 / (3.0 * t0**2),
        "R_min": R_fn(eta_max),
        "R_max": R_fn(eta_min),
        "dim_sig_vol": dim_sig_vol,
        "rad_eta0_if_2t0_min": 2.0 * t0 - 0.5 * tau,
    }

print("=== Scale-Invariance-Breaking Scan: Matter-FLRW a(eta)=(eta/eta0)^2 ===")
print(f"{'f':>5} | {'eta_min':>7} {'eta_max':>7} {'tau':>7} | {'V4':>9} {'V4/Mk':>6} | {'<R>_vol':>8} {'R(t0)':>7} | {'<R>*sqrt(V4)':>12} | {'Rad eta_min (2t0)':>17}")
for f in [0.50, 0.60, 0.65, 0.70, 0.75, 0.80]:
    s = matter_stats(f)
    print(f"{s['f']:>5.2f} | {s['eta_min']:>7.4f} {s['eta_max']:>7.4f} {s['tau']:>7.4f} | "
          f"{s['V4']:>9.6f} {s['ratio_V4']:>6.2f} | {s['R_vol']:>8.3f} {s['R_t0']:>7.2f} | "
          f"{s['dim_sig_vol']:>12.4f} | {s['rad_eta0_if_2t0_min']:>17.4f}")

# Check independence of t0 at f=0.75
print("\n=== Verify t0-invariance at fixed f=0.75 ===")
for t0 in [0.10, 0.17, 0.50, 1.00]:
    s = matter_stats(0.75, t0=t0)
    print(f"t0={t0:.2f}: V4={s['V4']:.6e}, <R>_vol={s['R_vol']:.4f}, <R>_vol*sqrt(V4)={s['dim_sig_vol']:.6f}")

# Timing benchmark for float32 C @ C on N=4000, 6000, 8000
print("\n=== Timing & RAM Benchmark for float32 BLAS C @ C ===")
rng = np.random.default_rng(123)
for N in [4000, 6000, 8000]:
    t0 = time.time()
    coords = np.sort(rng.uniform(0, 1, N))
    xyz = rng.normal(0, 0.2, (N, 3))
    tc = (coords - coords.mean()).astype(np.float32)
    xc = xyz.astype(np.float32)
    s2 = tc * tc - np.sum(xc * xc, axis=1)
    G = xc @ xc.T
    G *= 2.0
    G -= 2.0 * np.outer(tc, tc)
    G += s2[:, None]
    G += s2[None, :]
    C = (G > 0.0).astype(np.float32)
    del G
    C[np.tril_indices(N)] = 0.0
    t_build = time.time() - t0
    t1 = time.time()
    I_mat = C @ C
    t_gemm = time.time() - t1
    ram_mb = (C.nbytes + I_mat.nbytes) / (1024**2)
    del C, I_mat
    print(f"N={N}: build={t_build:.2f}s, C@C={t_gemm:.2f}s, total={t_build+t_gemm:.2f}s, C+I RAM={ram_mb:.1f} MB")
