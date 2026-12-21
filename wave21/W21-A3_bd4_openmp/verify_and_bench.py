import ctypes
import time
import numpy as np
from scipy.integrate import cumulative_trapezoid

# Load C library
lib = ctypes.CDLL("/working_dir/c_3f1e2775fd71a30b/libbd4.so")

lib.build_causal_matrices.argtypes = [
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
]

lib.compute_bd4_all.argtypes = [
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
]

lib.run_single_bd4.argtypes = [
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
]


def make_cdf(eta_min, eta_max, p, n_grid=20001):
    """Exact physical 4-volume CDF for a(eta) = (eta/eta_c)^p in diamond [eta_min, eta_max]."""
    eta_c = 0.5 * (eta_min + eta_max)
    H = 0.5 * (eta_max - eta_min)
    etas = np.linspace(eta_min, eta_max, n_grid)
    a = (etas / eta_c) ** p
    r_max = np.maximum(0.0, H - np.abs(etas - eta_c))
    dV = (a ** 4) * (4.0 * np.pi / 3.0) * (r_max ** 3)
    cum = cumulative_trapezoid(dV, etas, initial=0.0)
    V_tot = cum[-1]
    cdf = cum / V_tot
    return etas, cdf, V_tot, eta_c, H


def sample_from_crn(u, w, nx, ny, nz, etas, cdf, eta_c, H):
    eta = np.interp(u, cdf, etas)
    r_max = np.maximum(0.0, H - np.abs(eta - eta_c))
    r = r_max * (w ** (1.0 / 3.0))
    x = r * nx
    y = r * ny
    z = r * nz
    order = np.argsort(eta)
    return (
        np.ascontiguousarray(eta[order], dtype=np.float64),
        np.ascontiguousarray(x[order], dtype=np.float64),
        np.ascontiguousarray(y[order], dtype=np.float64),
        np.ascontiguousarray(z[order], dtype=np.float64),
    )


def f4_py(n, eps):
    om = 1.0 - eps
    r = eps / om
    return (om ** n) * (
        1.0
        - 9.0 * n * r
        + 8.0 * n * (n - 1) * (r ** 2)
        - (4.0 / 3.0) * n * (n - 1) * (n - 2) * (r ** 3)
    )


def python_bd4_ref(eta, x, y, z, rho, eps, n_cut=None):
    N = len(eta)
    # Build causal matrix
    C = np.zeros((N, N), dtype=bool)
    for i in range(N):
        dt = eta[i] - eta[:i]
        dx = x[i] - x[:i]
        dy = y[i] - y[:i]
        dz = z[i] - z[:i]
        C[:i, i] = (dt * dt) >= (dx * dx + dy * dy + dz * dz)
    n_past = C.sum(axis=0)
    pref = (8.0 / np.sqrt(6.0)) * np.sqrt(eps * rho)
    R_hat = np.full(N, np.nan)
    for i in range(N):
        past = np.nonzero(C[:, i])[0]
        s = 0.0
        for j in past:
            # strictly between j and i: C[j, k] & C[k, i]
            cnt = int(np.count_nonzero(C[j, :] & C[:, i]))
            if n_cut is not None and cnt > n_cut:
                continue
            s += f4_py(cnt, eps)
        R_hat[i] = pref * (1.0 - eps * s)
    return n_past, R_hat


def main():
    eps = 0.025
    eta_min, eta_max = 1.0, 3.0
    etas_m, cdf_m, V_m, eta_c, H = make_cdf(eta_min, eta_max, p=0)

    # 1. Exact parity test on N = 500 diamond
    N_test = 500
    rng = np.random.default_rng(42)
    u = rng.random(N_test)
    w = rng.random(N_test)
    cos_t = rng.uniform(-1.0, 1.0, N_test)
    sin_t = np.sqrt(1.0 - cos_t * cos_t)
    phi = rng.uniform(0.0, 2.0 * np.pi, N_test)
    eta, x, y, z = sample_from_crn(u, w, sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t, etas_m, cdf_m, eta_c, H)
    rho = N_test / V_m

    n_past_py, R_py_exact = python_bd4_ref(eta, x, y, z, rho, eps, n_cut=None)
    _, R_py_cut = python_bd4_ref(eta, x, y, z, rho, eps, n_cut=800)

    W = (N_test + 63) // 64
    P = np.zeros(N_test * W, dtype=np.uint64)
    F = np.zeros(N_test * W, dtype=np.uint64)
    n_past_c = np.zeros(N_test, dtype=np.int32)
    R_c_exact = np.zeros(N_test, dtype=np.float64)
    R_c_cut = np.zeros(N_test, dtype=np.float64)
    ev = np.zeros(N_test, dtype=np.uint8)

    lib.build_causal_matrices(N_test, eta, x, y, z, P, F, n_past_c)
    lib.compute_bd4_all(N_test, P, F, n_past_c, rho, eps, 800, 0, 0, R_c_exact, ev)
    lib.compute_bd4_all(N_test, P, F, n_past_c, rho, eps, 800, 0, 1, R_c_cut, ev)

    max_npast_diff = int(np.max(np.abs(n_past_py - n_past_c)))
    max_diff_exact = float(np.max(np.abs(R_py_exact - R_c_exact)))
    max_diff_cut = float(np.max(np.abs(R_py_cut - R_c_cut)))
    rel_diff_exact = float(np.max(np.abs(R_py_exact - R_c_exact) / (np.abs(R_py_exact) + 1e-12)))

    print("=== PARITY TEST (N=500, eps=0.025) ===")
    print(f"max |n_past_py - n_past_c|          = {max_npast_diff}")
    print(f"max |R_py_exact - R_c_exact|        = {max_diff_exact:.3e} (rel: {rel_diff_exact:.3e})")
    print(f"max |R_py_cut800 - R_c_cut800|      = {max_diff_cut:.3e}")
    print(f"max |R_c_exact - R_c_cut800|        = {float(np.max(np.abs(R_c_exact - R_c_cut))):.3e}")
    print(f"max n_past                          = {int(n_past_c.max())}")

    # 2. Timing benchmark at N = 8000 and N = 12000
    etas_0, cdf_0, V_0, eta_c, H = make_cdf(eta_min, eta_max, p=0)
    etas_1, cdf_1, V_1, _, _ = make_cdf(eta_min, eta_max, p=1)
    etas_2, cdf_2, V_2, _, _ = make_cdf(eta_min, eta_max, p=2)

    for N in (8000, 12000):
        W = (N + 63) // 64
        P = np.zeros(N * W, dtype=np.uint64)
        F = np.zeros(N * W, dtype=np.uint64)
        n_past = np.zeros(N, dtype=np.int32)
        R_hat = np.zeros(N, dtype=np.float64)

        u = rng.random(N)
        w = rng.random(N)
        cos_t = rng.uniform(-1.0, 1.0, N)
        sin_t = np.sqrt(1.0 - cos_t * cos_t)
        phi = rng.uniform(0.0, 2.0 * np.pi, N)
        nx, ny, nz = sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t

        t0 = time.perf_counter()
        counts = []
        means = []
        for etas, cdf, V in [(etas_0, cdf_0, V_0), (etas_1, cdf_1, V_1), (etas_2, cdf_2, V_2)]:
            e, xx, yy, zz = sample_from_crn(u, w, nx, ny, nz, etas, cdf, eta_c, H)
            lib.run_single_bd4(N, e, xx, yy, zz, N / V, eps, 800, 600, P, F, n_past, R_hat)
            m800 = n_past >= 800
            counts.append(int(m800.sum()))
            means.append(float(np.mean(R_hat[m800])))
        dt = time.perf_counter() - t0
        print(f"\n=== BENCHMARK N={N} (1 CRN triplet, min_n_past=600, n_cut=800) ===")
        print(f"Wall time: {dt:.3f} s/triplet")
        print(f"n_past>=800 counts (Mink/Rad/Mat): {counts}")
        print(f"Mean R_hat(n_past>=800) Mink={means[0]:+.4f}, Rad={means[1]:+.4f}, Mat={means[2]:+.4f}")


if __name__ == "__main__":
    main()
