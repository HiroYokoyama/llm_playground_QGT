import time
import numpy as np

# 1. Verify exact 4D de Sitter diamond geometry with V4 = 2*pi/3
V4_TARGET = 2.0 * np.pi / 3.0
H = 1.0  # R = 12 H^2 = 12

def ds_diamond_volume(a):
    """
    Volume of a 4D de Sitter (H=1) causal diamond in Poincare patch
    with eta in [-a, -1], so eta_c = -(a+1)/2, r_max = (a-1)/2.
    """
    eta_c = -0.5 * (a + 1.0)
    r_max = 0.5 * (a - 1.0)
    # Use high-precision Gauss-Legendre on the two halves [-a, eta_c] and [eta_c, -1]
    x, w = np.polynomial.legendre.leggauss(64)
    # Left half: [-a, eta_c]
    eta1 = 0.5 * (-a + eta_c) + 0.5 * (eta_c + a) * x
    r1 = eta1 + a
    vol1 = np.sum(w * (4.0 * np.pi / 3.0) * (r1**3) / (eta1**4)) * 0.5 * (eta_c + a)
    # Right half: [eta_c, -1]
    eta2 = 0.5 * (eta_c - 1.0) + 0.5 * (-1.0 - eta_c) * x
    r2 = -1.0 - eta2
    vol2 = np.sum(w * (4.0 * np.pi / 3.0) * (r2**3) / (eta2**4)) * 0.5 * (-1.0 - eta_c)
    return vol1 + vol2

# Bisect for a such that V4 = 2*pi/3
lo, hi = 1.01, 20.0
for _ in range(100):
    mid = 0.5 * (lo + hi)
    if ds_diamond_volume(mid) < V4_TARGET:
        lo = mid
    else:
        hi = mid
a_ds = 0.5 * (lo + hi)
tau_ds = np.log(a_ds) / H
print(f"V4_target = {V4_TARGET:.10f}")
print(f"dS4: a = {a_ds:.10f}, eta in [{-a_ds:.6f}, -1.0], tau = {tau_ds:.6f}, V4 = {ds_diamond_volume(a_ds):.10f}")

# Compare with Minkowski diamond height T=2
print(f"Minkowski: T = 2.0, t in [-1, 1], V4 = {np.pi / 24.0 * (2.0**4):.10f}")

# 2. Check float32 BLAS C @ C exactness and timing at N=5000
def sample_minkowski(N, rng):
    # Exact inverse CDF for p(t) ~ (1 - |t|)^3 on [-1, 1]
    u = rng.random(N)
    t = np.where(u < 0.5, (2.0 * u)**0.25 - 1.0, 1.0 - (2.0 * (1.0 - u))**0.25)
    r_max = 1.0 - np.abs(t)
    r = r_max * (rng.random(N)**(1.0 / 3.0))
    # Isotropic unit vector on S^2
    z = rng.uniform(-1.0, 1.0, N)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)
    sin_theta = np.sqrt(1.0 - z * z)
    x = r * sin_theta * np.cos(phi)
    y = r * sin_theta * np.sin(phi)
    z = r * z
    order = np.argsort(t)
    return np.column_stack((t[order], x[order], y[order], z[order])).astype(np.float32)

def causal_matrix_and_intervals(pts):
    t = pts[:, 0]
    x = pts[:, 1]
    y = pts[:, 2]
    z = pts[:, 3]
    dt = t[None, :] - t[:, None]
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    dz = z[None, :] - z[:, None]
    C = ((dt > 0) & (dt * dt > dx * dx + dy * dy + dz * dz)).astype(np.float32)
    L = C @ C
    return C, L

rng = np.random.default_rng(42)
t0 = time.time()
pts = sample_minkowski(5000, rng)
t1 = time.time()
C, L = causal_matrix_and_intervals(pts)
t2 = time.time()

# Verify float32 exactness on a random subset of rows against int64 matmul
C_i64 = C[:500, :].astype(np.int64)
L_i64 = C_i64 @ C.astype(np.int64)
max_err = np.max(np.abs(L[:500, :] - L_i64.astype(np.float32)))
max_val = np.max(L)
print(f"N=5000: sample={t1-t0:.3f}s, C+C@C={t2-t1:.3f}s, max_L={max_val:.0f}, max_err_vs_int64={max_err:.0f}")
