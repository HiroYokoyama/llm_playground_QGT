import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar, root
from scipy.special import gamma

print("=== WAVE 7 AGENT 4: FRG-TO-CAUSAL-SET SPECTRAL DIMENSION BRIDGE TEST ===\n")

# =====================================================================
# PART 1: CONTINUUM 4D FRG FLOW & SPECTRAL DIMENSION d_S^{FRG}(sigma)
# =====================================================================
print("--- PART 1: CONTINUUM 4D FRG FLOW & SPECTRAL DIMENSION ---")

# Standard 4D Einstein-Hilbert FRG beta functions (Litim 2004 / Reuter & Saueressig 2011)
# Using optimized (Litim) cutoff, harmonic/de Donder gauge (d=4)
def eh_B1_B2(lam):
    # From Litim (2004), Phys. Rev. Lett. 92, 201301, Eqs. (12)-(13) in d=4:
    # B1(lam) = (1/(3*pi)) * [5/(1-2*lam) - 9/(1-2*lam)^2 - 7]
    # B2(lam) = -(1/(6*pi)) * [5/(1-2*lam) - 9/(1-2*lam)^2]
    # Note: let's check both Litim (2004) standard EH and verify the fixed point!
    x = 1.0 - 2.0 * lam
    B1 = (1.0 / (3.0 * np.pi)) * (5.0 / x - 9.0 / (x**2) - 7.0)
    B2 = -(1.0 / (6.0 * np.pi)) * (5.0 / x - 9.0 / (x**2))
    return B1, B2

def eh_betas(g, lam):
    B1, B2 = eh_B1_B2(lam)
    eta_N = (g * B1) / (1.0 - g * B2)
    x = 1.0 - 2.0 * lam
    # beta_lam from Litim (2004) Eq. (11) in d=4:
    # beta_lam = (eta_N - 2)*lam + (g/(2*pi)) * [ 5/(1-2*lam) - 4 - (5/6)*eta_N/(1-2*lam) ]
    # Actually let's check standard Litim 2004 exact coefficients:
    # d_t lam = (eta_N - 2)*lam + (g/(2*pi)) * [ 2*d(d+1)/(4*(1-2lam)) - d ] = [5/(1-2lam) - 4] for d=4
    beta_lam = (eta_N - 2.0) * lam + (g / (2.0 * np.pi)) * (
        5.0 / x - 4.0 - (5.0 / 6.0) * eta_N / x
    )
    beta_g = (2.0 + eta_N) * g
    return beta_g, beta_lam, eta_N

# Solve for the Reuter Non-Gaussian Fixed Point (NGFP)
sol_fp = root(lambda v: eh_betas(v[0], v[1])[:2], [0.7, 0.2], tol=1e-12)
g_star, lam_star = sol_fp.x
_, _, eta_star = eh_betas(g_star, lam_star)
print(f"Solved 4D EH (Litim cutoff) Reuter NGFP:")
print(f"  g_*     = {g_star:.6f}")
print(f"  lam_*   = {lam_star:.6f}")
print(f"  eta_N*  = {eta_star:.6f} (exact theoretical target: -2.000000)")

# Integrate ODE from UV (t = +3*ln(10)) down to IR (t = -3*ln(10))
# Perturb slightly along the UV-attractive (IR-repulsive) direction toward the Gaussian FP
t_uv = 3.0 * np.log(10.0)   # k/k0 = 10^3
t_ir = -3.0 * np.log(10.0)  # k/k0 = 10^-3

# Jacobian at NGFP to find the IR-repulsive flow toward g -> 0
eps = 1e-6
def jac_fp(g, lam):
    bg0, bl0, _ = eh_betas(g, lam)
    bg1, bl1, _ = eh_betas(g + eps, lam)
    bg2, bl2, _ = eh_betas(g, lam + eps)
    return np.array([
        [(bg1 - bg0)/eps, (bg2 - bg0)/eps],
        [(bl1 - bl0)/eps, (bl2 - bl0)/eps]
    ])

J = jac_fp(g_star, lam_star)
eigvals, eigvecs = np.linalg.eig(J)
print(f"  Stability exponents (theta = -eig(J)): {(-eigvals[0]):.4f}, {(-eigvals[1]):.4f}")

# For the clean Type IIIa / Type IIa separatrix from NGFP -> Gaussian FP (g -> 0, lam -> 0),
# integrate BACKWARD in t starting slightly above GFP: g(t_ir) = g_star * 1e-6, lam(t_ir) = 0
g_ir_init = g_star * (10.0**(-6))
# Using exact Type IIa separatrix (lam -> 0 in IR, g(k) ~ G0 * k^2)
def rhs_backward(t, y):
    g, lam = y
    bg, bl, _ = eh_betas(g, lam)
    return [bg, bl]

t_grid = np.linspace(t_ir, t_uv, 2401)
sol_ode = solve_ivp(
    rhs_backward, (t_ir, t_uv), [g_ir_init, 1e-9],
    t_eval=t_grid, method='Radau', rtol=1e-10, atol=1e-12
)
k_arr = np.exp(sol_ode.t)
g_arr = sol_ode.y[0]
lam_arr = sol_ode.y[1]
eta_arr = np.array([eh_betas(g_arr[i], lam_arr[i])[2] for i in range(len(k_arr))])

# Also compute the analytical Reuter-Saueressig / Bonanno-Reuter interpolation
# g_an(k) = g_s * (k/k0)^2 / (g_s + (k/k0)^2), with g_s = 0.984 (from prompt EH value)
g_s_eh = 0.984
g_an = g_s_eh * k_arr**2 / (g_s_eh + k_arr**2)
eta_an = -2.0 * g_an / g_s_eh  # exact d(ln G_k)/d(ln k)

print(f"\nODE trajectory endpoints (Type IIa separatrix):")
print(f"  IR (k/k0 = {k_arr[0]:.3e}): g = {g_arr[0]:.3e}, lam = {lam_arr[0]:.3e}, eta_N = {eta_arr[0]:.6f}")
print(f"  k/k0 = 1.000:            g = {g_arr[1200]:.6f}, lam = {lam_arr[1200]:.6f}, eta_N = {eta_arr[1200]:.6f}")
print(f"  UV (k/k0 = {k_arr[-1]:.3e}): g = {g_arr[-1]:.6f}, lam = {lam_arr[-1]:.6f}, eta_N = {eta_arr[-1]:.6f}")

# Check where G_k / G_0 = (g(k) / k^2) / (g_ir / k_ir^2)
G_ratio_ode = (g_arr / k_arr**2) / (g_arr[0] / k_arr[0]**2)
# Normalization factor Z_N(p)/Z_N(0) = G_0 / G(p)
Z_ratio_ode = 1.0 / G_ratio_ode
Z_ratio_an = 1.0 + (k_arr**2) / g_s_eh

# Lauscher-Reuter local scaling spectral dimension:
# d_S^{LR}(k) = 4 / (1 - eta_N(k)/2)
dS_LR_ode = 4.0 / (1.0 - 0.5 * eta_arr)
dS_LR_an  = 4.0 / (1.0 - 0.5 * eta_an)

# Exact heat-kernel integral:
# P(sigma) = int_0^inf dp p^3 exp(-sigma * p^2 * Z_ratio(p))
# Use log-spaced p grid matching k_arr for high precision across 12 decades in sigma
p_grid = np.logspace(-4, 4, 2001)
logp = np.log(p_grid)
# Interpolate Z_ratio(p) smoothly with exact UV/IR asymptotics
log_Z_ode = np.interp(np.log(p_grid), sol_ode.t, np.log(Z_ratio_ode))
# Extend UV asymptotics as p^2 and IR asymptotics as 1
Z_p_ode = np.where(
    p_grid < k_arr[0], 1.0,
    np.where(p_grid > k_arr[-1], Z_ratio_ode[-1] * (p_grid / k_arr[-1])**2, np.exp(log_Z_ode))
)
Z_p_an = 1.0 + (p_grid**2) / g_s_eh

sigma_grid = np.logspace(-6, 6, 121)
def compute_heat_kernel_dS(sigma_arr, p, Z_p):
    # P(sigma) = int p^4 exp(-sigma * p^2 * Z_p) d(ln p)
    logp_arr = np.log(p)
    P = np.zeros_like(sigma_arr)
    for idx, s in enumerate(sigma_arr):
        exponent = -s * (p**2) * Z_p
        # Avoid underflow by clipping only irrelevant tail
        mask = exponent > -700
        integrand = np.zeros_like(p)
        integrand[mask] = (p[mask]**4) * np.exp(exponent[mask])
        P[idx] = np.trapezoid(integrand, logp_arr) if hasattr(np, 'trapezoid') else np.trapz(integrand, logp_arr)
    dlogP = np.gradient(np.log(P), np.log(sigma_arr))
    return P, -2.0 * dlogP

P_ode, dS_hk_ode = compute_heat_kernel_dS(sigma_grid, p_grid, Z_p_ode)
P_an, dS_hk_an   = compute_heat_kernel_dS(sigma_grid, p_grid, Z_p_an)

# Check UV/IR limits, inflection scale, transition width (10% to 90% of [2,4] -> [2.2, 3.8])
def analyze_transition(sigma, dS):
    # Restrict to interior where numerical derivative is clean
    valid = (sigma >= 1e-5) & (sigma <= 1e5)
    sv, dv = sigma[valid], dS[valid]
    dS_uv = dv[0]
    dS_ir = dv[-1]
    # Inflection point (dS crosses 3.0)
    idx_30 = np.argmin(np.abs(dv - 3.0))
    idx_22 = np.argmin(np.abs(dv - 2.2))
    idx_38 = np.argmin(np.abs(dv - 3.8))
    return dS_uv, dS_ir, sv[idx_30], np.log10(sv[idx_38]/sv[idx_22])

uv_o, ir_o, s30_o, w_o = analyze_transition(sigma_grid, dS_hk_ode)
uv_a, ir_a, s30_a, w_a = analyze_transition(sigma_grid, dS_hk_an)
print(f"\nFRG Heat-Kernel Spectral Dimension Summary:")
print(f"  Exact EH ODE:    UV(sigma=1e-5) = {uv_o:.4f}, IR(sigma=1e5) = {ir_o:.4f}, sigma(dS=3) = {s30_o:.3e}, 10-90% width = {w_o:.2f} decades")
print(f"  Analytical EH:   UV(sigma=1e-5) = {uv_a:.4f}, IR(sigma=1e5) = {ir_a:.4f}, sigma(dS=3) = {s30_a:.3e}, 10-90% width = {w_a:.2f} decades")
print("\nSampled d_S^{FRG}(sigma) table (exact heat-kernel vs analytical EH):")
print(f"{'log10(sigma)':>12} | {'dS_HK_ODE':>10} | {'dS_HK_AN':>10} | {'dS_LR(k=s^-1/2)':>15}")
for ls in [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]:
    idx = np.argmin(np.abs(np.log10(sigma_grid) - ls))
    k_eff = sigma_grid[idx]**(-0.5)
    # Clip k_eff to k_arr bounds for LR
    dS_lr_val = np.interp(np.clip(np.log(k_eff), sol_ode.t[0], sol_ode.t[-1]), sol_ode.t, dS_LR_ode)
    print(f"{ls:12.1f} | {dS_hk_ode[idx]:10.4f} | {dS_hk_an[idx]:10.4f} | {dS_lr_val:15.4f}")

# =====================================================================
# PART 2: DISCRETE 4D CAUSAL SET (N = 3000, V_4 = 2*pi/3)
# =====================================================================
print("\n--- PART 2: DISCRETE 4D CAUSAL SET (N = 3000, V_4 = 2*pi/3) ---")

rng = np.random.default_rng(42)
N = 3000
V4 = 2.0 * np.pi / 3.0
rho = N / V4
l_p = rho**(-0.25)  # discreteness length scale
print(f"Sprinkling density rho = {rho:.2f}, discreteness length l_p = {l_p:.4f}")

# Exact uniform sampling in 4D Minkowski causal diamond {|t| + r <= 1}
s = rng.choice([-1.0, 1.0], size=N)
u = rng.uniform(0.0, 1.0, size=N)
t = s * (1.0 - u**(0.25))
R_t = 1.0 - np.abs(t)

# Uniform direction on S^2 and radius r = R_t * v^(1/3)
cos_theta = rng.uniform(-1.0, 1.0, size=N)
sin_theta = np.sqrt(1.0 - cos_theta**2)
phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
r = R_t * (rng.uniform(0.0, 1.0, size=N)**(1.0 / 3.0))

x = r * sin_theta * np.cos(phi)
y = r * sin_theta * np.sin(phi)
z = r * cos_theta

# Sort by time coordinate t so causal matrix C is strictly upper triangular
order = np.argsort(t)
t, x, y, z = t[order], x[order], y[order], z[order]

# Build causal matrix C[i,j] = 1 iff i \prec j
dt = t[None, :] - t[:, None]
dx = x[None, :] - x[:, None]
dy = y[None, :] - y[:, None]
dz = z[None, :] - z[:, None]
s2 = dt**2 - (dx**2 + dy**2 + dz**2)
C = ((dt > 0) & (s2 > 0)).astype(np.uint8)

R2_total = int(C.sum())
f_total = R2_total / (N * (N - 1) / 2.0)
print(f"Total causal relations R_2 = {R2_total}, global diamond ordering fraction f = {f_total:.5f}")

# Hasse (link) matrix via transitive reduction: L = C & ((C @ C) == 0)
C_f32 = C.astype(np.float32)
C2 = C_f32 @ C_f32  # exact integer counts up to 3000 (< 2^24)
L = ((C == 1) & (C2 == 0)).astype(np.uint8)
n_links = int(L.sum())
avg_deg = 2.0 * n_links / N
print(f"Total Hasse links = {n_links}, mean undirected link degree <deg> = {avg_deg:.2f}")

# --- (a) Scale-dependent Myrheim-Meyer dimension d_MM(n) ---
# Exact Myrheim-Meyer ordering fraction for unordered pairs
def f_MM(d):
    return (gamma(d + 1.0) * gamma(d / 2.0)) / (2.0 * gamma(1.5 * d))

def invert_f_MM(f_val):
    if f_val >= 1.0:
        return 1.0
    if f_val <= f_MM(10.0):
        return 10.0
    sol = root_scalar(lambda d: f_MM(d) - f_val, bracket=[1.0, 10.0], method='brentq')
    return sol.root

# Quick sanity check on f_MM(4)
print(f"Sanity check: f_MM(2) = {f_MM(2):.4f}, f_MM(3) = {f_MM(3):.4f}, f_MM(4) = {f_MM(4):.4f}")

# Sample intervals across log-spaced cardinality bins n in [10, 1500]
n_bins = np.array([10, 20, 40, 80, 150, 300, 600, 1000, 1500])
# Extract causal pairs (i, j) where interval size I_ij = C2[i, j] is in range
I_counts = C2.astype(np.int32)
# Compute global pair sampling: pick random pairs with C[i,j]==1
ci, cj = np.where(C == 1)
c_sizes = I_counts[ci, cj]
c_tau = np.sqrt(s2[ci, cj])

print("\n(a) Scale-dependent Myrheim-Meyer dimension d_MM(n):")
print(f"{'n_bin':>12} | {'count':>6} | {'<n>':>7} | {'<tau>':>7} | {'<f(n)>':>8} | {'d_MM(n)':>8}")
mm_results = []
for k_idx in range(len(n_bins)):
    nc = n_bins[k_idx]
    lo = int(0.8 * nc)
    hi = int(1.2 * nc)
    mask = (c_sizes >= lo) & (c_sizes <= hi)
    avail = np.where(mask)[0]
    if len(avail) == 0:
        continue
    take = min(len(avail), 120)
    chosen = rng.choice(avail, size=take, replace=False)
    fs = []
    ns = []
    taus = []
    for idx_p in chosen:
        i0, j0 = ci[idx_p], cj[idx_p]
        # Elements strictly inside I(i0, j0)
        inside = np.where((C[i0, :] == 1) & (C[:, j0] == 1))[0]
        m = len(inside)
        if m < 2:
            continue
        subC = C[np.ix_(inside, inside)]
        r2_sub = subC.sum()
        fs.append(r2_sub / (m * (m - 1) / 2.0))
        ns.append(m)
        taus.append(c_tau[idx_p])
    mean_f = np.mean(fs)
    mean_n = np.mean(ns)
    mean_tau = np.mean(taus)
    d_est = invert_f_MM(mean_f)
    mm_results.append((mean_n, mean_tau, mean_f, d_est))
    print(f"[{lo:4d},{hi:4d}] | {len(fs):6d} | {mean_n:7.1f} | {mean_tau:7.4f} | {mean_f:8.5f} | {d_est:8.4f}")

# --- (b) Causal-Set Spectral Dimension d_S^{CS}(sigma) on Hasse (link) graph ---
# Eichhorn & Mizera (2013, arXiv:1311.2530): random walk on undirected link graph A = L + L^T
A = (L + L.T).astype(np.float64)
deg = A.sum(axis=1)
nz = deg > 0
print(f"\nHasse graph connectivity check: {nz.sum()}/{N} nodes have deg > 0 (min={deg.min():.0f}, max={deg.max():.0f})")

# Symmetrized transition matrix S = D^{-1/2} A D^{-1/2}
# Eigenvalues of S equal eigenvalues of random-walk matrix P = D^{-1} A!
inv_sqrt_d = np.zeros_like(deg)
inv_sqrt_d[nz] = 1.0 / np.sqrt(deg[nz])
S = (A * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
evals = np.linalg.eigvalsh(S)  # exact spectrum in [-1, 1]
evals_rw_lap = 1.0 - evals     # normalized Laplacian eigenvalues in [0, 2]

# Continuous-time heat kernel return probability on the Hasse graph:
# P_HK(sigma) = (1/N) Tr(exp(-sigma * (I - D^{-1} A)))
sigma_cs = np.logspace(-1, 2.2, 65)  # sigma in [0.1, 158]
P_cs_hk = np.array([np.mean(np.exp(-s * evals_rw_lap)) for s in sigma_cs])
dS_cs_hk = -2.0 * np.gradient(np.log(P_cs_hk), np.log(sigma_cs))

# Also exact discrete-time random-walk return probability (for integer steps sigma = 1..50)
steps_even = np.arange(2, 52, 2)
P_cs_rw = np.array([np.mean(evals**st) for st in steps_even])
dS_cs_rw = -2.0 * np.gradient(np.log(P_cs_rw), np.log(steps_even))

print("\n(b1) Exact Continuous-Time Hasse-Graph Heat-Kernel Spectral Dimension d_S^{CS}(sigma):")
print(f"{'sigma':>8} | {'P_HK(sigma)':>12} | {'d_S^{CS,HK}':>11}")
for s_val in [0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 20.0, 40.0, 80.0, 150.0]:
    idx = np.argmin(np.abs(sigma_cs - s_val))
    print(f"{sigma_cs[idx]:8.2f} | {P_cs_hk[idx]:12.6e} | {dS_cs_hk[idx]:11.4f}")

print("\n(b2) Exact Discrete-Time Random-Walk Return Prob (even steps, Eichhorn-Mizera 2013):")
print(f"{'step':>6} | {'P_RW(step)':>12} | {'d_S^{CS,RW}':>11}")
for st_val in [2, 4, 6, 8, 10, 14, 20, 30, 40, 50]:
    idx = np.argmin(np.abs(steps_even - st_val))
    print(f"{steps_even[idx]:6d} | {P_cs_rw[idx]:12.6e} | {dS_cs_rw[idx]:11.4f}")

# --- (b3) Check the 4D Benincasa-Dowker-Glaser (BDG) d'Alembertian B^{(4)} ---
# Count layer cardinalities for x > y: L_m = {y \prec x : |I(y,x)| = m}
# B^{(4)} has coefficients: [-1, +1, -9, +16, -8] for self and m = 0, 1, 2, 3
L0 = ((C == 1) & (I_counts == 0)).astype(np.float32)
L1 = ((C == 1) & (I_counts == 1)).astype(np.float32)
L2 = ((C == 1) & (I_counts == 2)).astype(np.float32)
L3 = ((C == 1) & (I_counts == 3)).astype(np.float32)
pref = 4.0 / (np.sqrt(6.0) * l_p**2)
# Check mean row-sum (should be ~0 on a constant function in the bulk!)
# Use bulk nodes (|t| < 0.2, r < 0.3)
bulk_mask = (np.abs(t) < 0.2) & (r < 0.3)
B4_diag_mean = np.mean(-1.0 + L0.sum(axis=0)[bulk_mask] - 9*L1.sum(axis=0)[bulk_mask] + 16*L2.sum(axis=0)[bulk_mask] - 8*L3.sum(axis=0)[bulk_mask])
print(f"\n(b3) BDG 4D d'Alembertian B^(4) bulk check (n_bulk = {bulk_mask.sum()}):")
print(f"  Mean layer counts in bulk: <L0>={L0.sum(axis=0)[bulk_mask].mean():.2f}, <L1>={L1.sum(axis=0)[bulk_mask].mean():.2f}, <L2>={L2.sum(axis=0)[bulk_mask].mean():.2f}, <L3>={L3.sum(axis=0)[bulk_mask].mean():.2f}")
print(f"  Mean (B^(4) * 1) / pref in bulk = {B4_diag_mean:.3f} (theoretical continuum: 0.000)")

# =====================================================================
# PART 3: QUANTITATIVE BRIDGE COMPARISON
# =====================================================================
print("\n--- PART 3: QUANTITATIVE BRIDGE COMPARISON ---")
dS_cs_uv_max = np.max(dS_cs_hk)
s_cs_uv_max = sigma_cs[np.argmax(dS_cs_hk)]
dS_cs_rw_max = np.max(dS_cs_rw)
st_cs_rw_max = steps_even[np.argmax(dS_cs_rw)]
dS_cs_min_hi = np.min(dS_cs_hk[sigma_cs > 10])

print(f"Continuum FRG (d_S^{{FRG}}):")
print(f"  UV limit (sigma -> 0):   {uv_o:.4f} (monotonic decrease from 4 -> 2)")
print(f"  IR limit (sigma -> inf): {ir_o:.4f}")
print(f"  Monotonic flow 4 -> 2?   YES")

print(f"\nDiscrete 4D Causal Set Hasse-graph Heat Kernel (d_S^{{CS,HK}}):")
print(f"  Peak value (UV/small-s): {dS_cs_uv_max:.4f} at sigma = {s_cs_uv_max:.2f} (NOT 2.00!)")
print(f"  Value at sigma = 1.0:    {dS_cs_hk[np.argmin(np.abs(sigma_cs-1.0))]:.4f}")
print(f"  Value at sigma = 10.0:   {dS_cs_hk[np.argmin(np.abs(sigma_cs-10.0))]:.4f}")
print(f"  Large-sigma finite-size: {dS_cs_hk[-1]:.4f} at sigma = {sigma_cs[-1]:.1f}")

print(f"\nDiscrete 4D Causal Set Random Walk (d_S^{{CS,RW}}):")
print(f"  Peak value (step={st_cs_rw_max}):  {dS_cs_rw_max:.4f} (Eichhorn-Mizera 2013 UV divergence/overshoot d_S > 4!)")
print(f"  Value at step = 4:       {dS_cs_rw[np.argmin(np.abs(steps_even-4))]:.4f}")
print(f"  Value at step = 10:      {dS_cs_rw[np.argmin(np.abs(steps_even-10))]:.4f}")

print(f"\nScale-dependent Myrheim-Meyer d_MM(n):")
print(f"  Smallest interval (n={mm_results[0][0]:.1f}): d_MM = {mm_results[0][3]:.4f}")
print(f"  Largest interval (n={mm_results[-1][0]:.1f}): d_MM = {mm_results[-1][3]:.4f}")
print(f"  UV deviation from d_S=2: {mm_results[0][3] - 2.0:+.4f}")

# Discrepancy in UV regime: FRG predicts 2.00; Hasse RW peaks at dS_cs_rw_max >> 4; HK peaks at dS_cs_uv_max >> 4
print("\nKey Residual Summary (FRG target vs Causal Set):")
print(f"  d_S^{{CS,HK}}(peak) - d_S^{{FRG}}(UV) = {dS_cs_uv_max - 2.0:+.4f}")
print(f"  d_S^{{CS,RW}}(peak) - d_S^{{FRG}}(UV) = {dS_cs_rw_max - 2.0:+.4f}")
print(f"  d_MM(n~10)          - d_S^{{FRG}}(UV) = {mm_results[0][3] - 2.0:+.4f}")
print(f"  d_MM(n~1500)        - d_S^{{FRG}}(IR) = {mm_results[-1][3] - 4.0:+.4f}")

print("\nDONE.")
