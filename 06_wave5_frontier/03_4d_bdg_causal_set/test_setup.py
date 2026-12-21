import time
import numpy as np
from scipy import integrate, optimize, special

# --- Constants ---
V4_TARGET = np.pi / 24.0 * (2.0 ** 4)  # Minkowski diamond with tau = 2
ALPHA4 = -4.0 / np.sqrt(6.0)
ZETA4 = 4.0 / np.sqrt(6.0)  # -alpha_4
C4 = np.array([1.0, -9.0, 16.0, -8.0])  # C_1, C_2, C_3, C_4

def ds_volume(delta, H):
    eta0 = -1.0 / H
    def integrand(eta):
        r_max = delta - abs(eta - eta0)
        return (4.0 * np.pi / 3.0) * (r_max ** 3) / ((H * eta) ** 4)
    val1, _ = integrate.quad(integrand, eta0 - delta, eta0, epsabs=1e-12, epsrel=1e-12)
    val2, _ = integrate.quad(integrand, eta0, eta0 + delta, epsabs=1e-12, epsrel=1e-12)
    return val1 + val2

def solve_delta(H, v_target=V4_TARGET):
    f = lambda d: ds_volume(d, H) - v_target
    return optimize.brentq(f, 1e-6, (1.0 / H) * (1.0 - 1e-6), xtol=1e-12)

print(f"Minkowski (tau=2): V4 = {V4_TARGET:.6f}, Joint A_J = {np.pi * 4.0:.6f}, S_EH = 0.0000")
for H in [0.5, 1.0]:
    d = solve_delta(H)
    tau_ds = (1.0 / H) * np.log((1.0 + H * d) / (1.0 - H * d))
    R = 12.0 * H ** 2
    S_EH = 0.5 * R * V4_TARGET
    A_J = 4.0 * np.pi * d ** 2  # since a(eta0) = 1
    print(f"de Sitter (H={H}, R={R:.1f}): delta={d:.6f}, tau_dS={tau_ds:.6f}, "
          f"eta in [{-1/H - d:.4f}, {-1/H + d:.4f}], V4={ds_volume(d, H):.6f}, "
          f"A_J={A_J:.6f}, S_EH={S_EH:.6f}, S_EH+A_J={S_EH+A_J:.6f}")

# Check flat-space exact formula (Buck-Dowker-Jubb-Surya Eq. 66)
def bdg_flat_exact(N, V4=V4_TARGET):
    gamma_em = np.euler_gamma
    # Gamma(0, N) = exp1(N)
    term1 = (3.0 * (2.0 * N - 1.0) / (2.0 * np.sqrt(N))) * np.sqrt(np.pi) * special.erf(np.sqrt(N))
    term2 = -3.0 * (gamma_em - np.exp(-N) + special.exp1(N) + np.log(N))
    l2 = np.sqrt(V4 / N)
    return ZETA4 * l2 * (term1 + term2)

for N in [800, 1000, 1200, 1500, 2000]:
    print(f"BDG flat exact (N={N}): {bdg_flat_exact(N):.6f} (asymp joint A_J = {np.pi*4.0:.6f})")

# Benchmark causal matrix & C@C at N=1000, 1200
rng = np.random.default_rng(42)
for N in [1000, 1200]:
    t0 = time.perf_counter()
    t = rng.uniform(-1, 1, size=N)
    t.sort()
    x = rng.normal(size=(N, 3))
    dt = t[None, :] - t[:, None]
    dx = x[None, :, :] - x[:, None, :]
    r2 = np.sum(dx * dx, axis=-1)
    C = ((dt > 0) & (dt * dt >= r2)).astype(np.float32)
    t1 = time.perf_counter()
    C2 = C @ C
    t2 = time.perf_counter()
    print(f"Benchmark N={N}: causal_mat={t1-t0:.3f}s, C@C={t2-t1:.3f}s, total={t2-t0:.3f}s")
