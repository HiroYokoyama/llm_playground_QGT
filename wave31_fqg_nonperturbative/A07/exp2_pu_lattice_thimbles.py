import json
import numpy as np
from scipy.optimize import root

# ==============================================================================
# EXPERIMENT 2: Finite-N Lattice 0+1D Pais-Uhlenbeck (4th-Order) Path Integral
# Continuum Euclidean action (standard bounded potential lambda = -g >= 0):
#   S_E[q] = int_0^beta dtau [ (gamma/2) ( (q'')^2 + (w1^2 + w2^2)(q')^2 + w1^2 w2^2 q^2 ) + lambda q^4 ]
# with gamma = 1 / (w2^2 - w1^2) > 0 (so graviton residue = +1, fakeon residue = -1).
#
# In the prompt's Lagrangian L = ... + g q^4, g = -lambda > 0 gives -g q^4 in S_E (inverted potential).
# ==============================================================================

w1 = 1.0
w2 = 2.0
gamma = 1.0 / (w2**2 - w1**2)  # 1/3
beta = 4.0

def build_lattice_matrices(N, beta, w1, w2):
    dt = beta / N
    gamma = 1.0 / (w2**2 - w1**2)
    # First derivative D1 (forward diff, periodic)
    D1 = np.zeros((N, N))
    # Second derivative D2 (central diff, periodic)
    D2 = np.zeros((N, N))
    for j in range(N):
        D1[j, j] = -1.0 / dt
        D1[j, (j + 1) % N] = 1.0 / dt
        D2[j, (j - 1) % N] = 1.0 / dt**2
        D2[j, j] = -2.0 / dt**2
        D2[j, (j + 1) % N] = 1.0 / dt**2

    # Euclidean kinetic matrix K_E such that S_E^quad = (1/2) q^T K_E q
    # S_E^quad = dt * (gamma/2) * [ q^T D2^T D2 q + (w1^2+w2^2) q^T D1^T D1 q + w1^2 w2^2 q^T q ]
    K_E = dt * gamma * (D2.T @ D2 + (w1**2 + w2**2) * (D1.T @ D1) + (w1**2 * w2**2) * np.eye(N))

    # Lorentzian kinetic matrix K_L such that S_L^quad = (1/2) q^T K_L q
    # L = (gamma/2) [ -qddot^2 + (w1^2+w2^2) qdot^2 - w1^2 w2^2 q^2 ]
    K_L = dt * gamma * (-D2.T @ D2 + (w1**2 + w2**2) * (D1.T @ D1) - (w1**2 * w2**2) * np.eye(N))

    return K_E, K_L, dt, gamma

def Z_continuum_free(beta, w1, w2):
    # Exact free PU / PT-symmetric partition function (positive energies w1, w2)
    return 1.0 / (4.0 * np.sinh(0.5 * beta * w1) * np.sinh(0.5 * beta * w2))

def G_E_continuum_free(tau, beta, w1, w2):
    # Exact periodic Euclidean propagator:
    # G_E(tau) = 1/(w2^2 - w1^2) * [ cosh(w1(beta/2 - tau))/(2 w1 sinh(beta w1 / 2))
    #                              - cosh(w2(beta/2 - tau))/(2 w2 sinh(beta w2 / 2)) ]
    t1 = np.cosh(w1 * (0.5 * beta - tau)) / (2.0 * w1 * np.sinh(0.5 * beta * w1))
    t2 = np.cosh(w2 * (0.5 * beta - tau)) / (2.0 * w2 * np.sinh(0.5 * beta * w2))
    return t1 - t2

# ------------------------------------------------------------------------------
# 2A. Eigenvalue Spectrum & Continuum Limit for N = 4, 6, 8, 12, 16
# ------------------------------------------------------------------------------
N_list = [4, 6, 8, 12, 16]
print("Experiment 2A: Lattice Kinetic Spectra (Euclidean vs Lorentzian), beta=4.0, w1=1, w2=2")
results_2a = []
Z_cont = Z_continuum_free(beta, w1, w2)
for N in N_list:
    K_E, K_L, dt, _ = build_lattice_matrices(N, beta, w1, w2)
    evals_E = np.linalg.eigvalsh(K_E)
    evals_L = np.linalg.eigvalsh(K_L)
    n_pos_E = int(np.sum(evals_E > 0))
    n_neg_E = int(np.sum(evals_E < 0))
    n_pos_L = int(np.sum(evals_L > 0))
    n_neg_L = int(np.sum(evals_L < 0))
    # Note: lattice PU ratio Z(w1, w2) / Z_free is normalized using the exact 1D harmonic factor:
    # Free 1D harmonic lattice gives Z_HO = det(K_HO)^{-1/2} * (2 pi dt)^{-N/2}...
    # For 4th-order PU, exact path integral measure has the same N-dependent prefactor as two HO's.
    # Here we check the EXACT ratio G_E(0) = <q^2>_0 vs continuum G_E_continuum_free(0)!
    G_E_mat = np.linalg.inv(K_E)
    q2_lat = float(G_E_mat[0, 0])
    q2_cont = float(G_E_continuum_free(0.0, beta, w1, w2))
    rel_err_q2 = abs(q2_lat - q2_cont) / q2_cont

    # Check reflection positivity on the half-circle tau_k = dt * k for k = 1..N//2 - 1
    # A necessary condition for OS reflection positivity of G_E(tau) is that the Hankel matrix
    # H_{ij} = G_E(tau_i + tau_j) is positive semidefinite!
    m_half = max(2, N // 4)
    H_os = np.zeros((m_half, m_half))
    for i in range(m_half):
        for j in range(m_half):
            # shift by 1 lattice step to avoid tau=0
            idx = (i + j + 1) % N
            H_os[i, j] = G_E_mat[0, idx]
    os_evals = np.linalg.eigvalsh(H_os)
    min_os_eval = float(np.min(os_evals))

    # Also check discrete log-convexity / slope at tau=0+: G_E(dt) - G_E(0) vs d^2 G_E
    # For positive spectral weight rho(w) >= 0, G_E'(0^+) = -(1/2) int rho(w) dw < 0
    # and G_E''(tau) > 0 everywhere!
    g0 = G_E_mat[0, 0]
    g1 = G_E_mat[0, 1]
    g2 = G_E_mat[0, 2]
    d2_at_1 = float((g2 - 2 * g1 + g0) / dt**2)

    row = {
        "N": N,
        "dt": dt,
        "n_pos_E": n_pos_E,
        "n_neg_E": n_neg_E,
        "min_eval_E": float(np.min(evals_E)),
        "max_eval_E": float(np.max(evals_E)),
        "n_pos_L": n_pos_L,
        "n_neg_L": n_neg_L,
        "min_eval_L": float(np.min(evals_L)),
        "max_eval_L": float(np.max(evals_L)),
        "q2_lattice_free": q2_lat,
        "q2_continuum_free": q2_cont,
        "rel_err_q2": rel_err_q2,
        "OS_hankel_min_eval": min_os_eval,
        "OS_reflection_positive": bool(min_os_eval >= -1e-12),
        "G_E_second_deriv_near_0": d2_at_1
    }
    results_2a.append(row)
    print(f"N={N:2d} E:(+{n_pos_E}/-{n_neg_E}) L:(+{n_pos_L}/-{n_neg_L}) "
          f"<q^2>={q2_lat:.5f} (cont={q2_cont:.5f}, err={rel_err_q2:.4f}) "
          f"OS_min_eval={min_os_eval:+.5e} d2G(dt)={d2_at_1:+.4f}")

# ------------------------------------------------------------------------------
# 2B. Exact Non-Perturbative Saddles & Hessian Morse Indices (N = 4, 6, 8, 12, 16)
# For inverted potential S_E = (1/2) q^T K_E q - g dt sum q_j^4 (g = 0.5 > 0)
# ------------------------------------------------------------------------------
print("\nExperiment 2B: Exact Real Non-Perturbative Bounce Saddles (g = +0.5 inverted, S_E = quad - g*dt*sum q^4)")
g_inv = 0.5
results_2b = []
for N in N_list:
    K_E, _, dt, gamma_val = build_lattice_matrices(N, beta, w1, w2)
    def S_inv(q):
        return 0.5 * q @ (K_E @ q) - g_inv * dt * np.sum(q**4)
    def grad_inv(q):
        return K_E @ q - 4.0 * g_inv * dt * (q**3)
    def hess_inv(q):
        return K_E - np.diag(12.0 * g_inv * dt * (q**2))

    # 1. Trivial saddle q = 0
    q0 = np.zeros(N)
    h0 = np.linalg.eigvalsh(hess_inv(q0))
    morse_0 = int(np.sum(h0 < 0))

    # 2. Uniform (constant) bounce saddle: q_j = q_c = sqrt(gamma * w1^2 * w2^2 / (4 g_inv))
    q_c_val = np.sqrt(gamma_val * w1**2 * w2**2 / (4.0 * g_inv))
    q_unif = np.full(N, q_c_val)
    S_unif = float(S_inv(q_unif))
    h_unif = np.linalg.eigvalsh(hess_inv(q_unif))
    morse_unif = int(np.sum(h_unif < 0))
    grad_norm_unif = float(np.linalg.norm(grad_inv(q_unif)))

    # 3. Search for non-uniform periodic bounce/instanton saddles via multi-start Newton
    rng = np.random.default_rng(42 + N)
    non_unif_saddles = []
    # Seed with localized Gaussian bumps + cosine modes
    seeds = []
    t_arr = np.arange(N) * dt
    for amp in [0.5, 1.0, 1.5]:
        seeds.append(amp * q_c_val * np.exp(-0.5 * ((t_arr - beta/2) / 0.6)**2))
        seeds.append(amp * q_c_val * np.cos(2 * np.pi * t_arr / beta))
        seeds.append(amp * q_c_val * np.cos(4 * np.pi * t_arr / beta))
    for _ in range(15):
        seeds.append(rng.normal(0, 0.8 * q_c_val, size=N))

    for s in seeds:
        sol = root(grad_inv, s, jac=hess_inv, method='hybr', tol=1e-11)
        if sol.success and np.linalg.norm(sol.fun) < 1e-9:
            q_s = sol.x
            if np.linalg.norm(q_s) < 1e-4:
                continue
            # Check if distinct from uniform (up to sign and cyclic shift)
            is_unif = np.std(q_s) < 1e-4
            if is_unif:
                continue
            s_val = float(S_inv(q_s))
            if s_val <= 0 or s_val > 50:
                continue
            # Deduplicate by action + max|q|
            dup = False
            for ex in non_unif_saddles:
                if abs(ex["S_E"] - s_val) < 1e-5 and abs(ex["max_abs_q"] - float(np.max(np.abs(q_s)))) < 1e-4:
                    dup = True
                    break
            if not dup:
                h_s = np.linalg.eigvalsh(hess_inv(q_s))
                non_unif_saddles.append({
                    "S_E": s_val,
                    "max_abs_q": float(np.max(np.abs(q_s))),
                    "morse_index_neg_modes": int(np.sum(h_s < -1e-9)),
                    "n_zero_modes": int(np.sum(np.abs(h_s) < 1e-7)),
                    "min_hess_eval": float(np.min(h_s))
                })

    non_unif_saddles.sort(key=lambda d: d["S_E"])
    row = {
        "N": N,
        "S_trivial": 0.0,
        "morse_trivial": morse_0,
        "q_unif_bounce": float(q_c_val),
        "S_unif_bounce": S_unif,
        "morse_unif_bounce": morse_unif,
        "grad_norm_unif": grad_norm_unif,
        "n_distinct_nonunif_saddles": len(non_unif_saddles),
        "lowest_nonunif_saddles": non_unif_saddles[:3]
    }
    results_2b.append(row)
    low_str = f"lowest S_nonunif={non_unif_saddles[0]['S_E']:.4f} (neg={non_unif_saddles[0]['morse_index_neg_modes']})" if non_unif_saddles else "none"
    print(f"N={N:2d} S_unif={S_unif:.5f} (morse={morse_unif}) distinct_nonunif={len(non_unif_saddles)} {low_str}")

# ------------------------------------------------------------------------------
# 2C. Exact Interacting Euclidean Monte Carlo (N = 16, beta = 4.0)
# Standard bounded Euclidean potential: S_E = (1/2) q^T K_E q + lambda * dt * sum q_j^4
# Measure <q^2>, G_E(tau), and OS reflection positivity across lambda = 0..2.0
# ------------------------------------------------------------------------------
print("\nExperiment 2C: Interacting Euclidean Lattice PU Monte Carlo (N=16, beta=4.0, w1=1, w2=2)")
N_mc = 16
K_E, _, dt, _ = build_lattice_matrices(N_mc, beta, w1, w2)
# Use Cholesky factor of K_E^{-1} for exact Gaussian independent proposals (RWM/IMH hybrid -> fast mixing!)
cov0 = np.linalg.inv(K_E)
L_cov = np.linalg.cholesky(cov0)

def run_mc_pu(lam, n_therm=4000, n_samples=40000, step_scale=0.6, seed=123):
    rng = np.random.default_rng(seed)
    q = np.zeros(N_mc)
    def S_E(x):
        return 0.5 * x @ (K_E @ x) + lam * dt * np.sum(x**4)
    # Preconditioned Crank-Nicolson (pCN) proposal! Exact invariance of Gaussian measure exp(-1/2 q^T K_E q)!
    # Proposal: q' = sqrt(1 - s^2) q + s * xi, where xi ~ N(0, K_E^{-1})
    # Acceptance prob = min(1, exp(-(V(q') - V(q)))) where V(q) = lam * dt * sum q^4!
    # This gives ~50-80% acceptance and near-zero autocorrelation even for stiff 4th-order K_E!
    V_cur = lam * dt * np.sum(q**4)
    acc = 0
    corr_sum = np.zeros(N_mc)
    q2_samples = np.empty(n_samples)
    s = step_scale
    c = np.sqrt(1.0 - s**2)

    for step in range(n_therm + n_samples):
        xi = L_cov @ rng.standard_normal(N_mc)
        q_prop = c * q + s * xi
        V_prop = lam * dt * np.sum(q_prop**4)
        if np.log(rng.random()) < -(V_prop - V_cur):
            q = q_prop
            V_cur = V_prop
            if step >= n_therm:
                acc += 1
        if step >= n_therm:
            idx = step - n_therm
            q2_samples[idx] = np.mean(q**2)
            # Translation-averaged correlator via FFT
            fq = np.fft.rfft(q)
            corr_sum += np.fft.irfft(fq * np.conj(fq), n=N_mc) / N_mc

    G_E = corr_sum / n_samples
    # Block-average error on <q^2>
    n_blocks = 20
    blk = q2_samples.reshape(n_blocks, -1).mean(axis=1)
    q2_mean = float(np.mean(blk))
    q2_err = float(np.std(blk, ddof=1) / np.sqrt(n_blocks))

    # OS reflection positivity test on 4x4 Hankel matrix H_{ij} = G_E((i+j+1) dt)
    H_os = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            H_os[i, j] = G_E[i + j + 1]
    os_evals = np.linalg.eigvalsh(H_os)
    min_os = float(np.min(os_evals))
    d2G_1 = float((G_E[2] - 2 * G_E[1] + G_E[0]) / dt**2)

    return {
        "lambda": lam,
        "accept_rate": acc / n_samples,
        "q2_mean": q2_mean,
        "q2_stderr": q2_err,
        "G_E_0_1_2_3_4": [float(G_E[k]) for k in range(5)],
        "G_E_half_beta": float(G_E[N_mc // 2]),
        "d2G_at_tau1": d2G_1,
        "OS_hankel_min_eval": min_os,
        "OS_reflection_positive": bool(min_os >= -3.0 * q2_err)
    }

results_2c = []
for lam, sc in [(0.0, 0.99), (0.1, 0.85), (0.5, 0.70), (1.0, 0.60), (2.0, 0.50)]:
    r = run_mc_pu(lam, n_therm=4000, n_samples=50000, step_scale=sc, seed=100 + int(lam*10))
    results_2c.append(r)
    print(f"lam={lam:3.1f} acc={r['accept_rate']:.3f} <q^2>={r['q2_mean']:.5f}+/-{r['q2_stderr']:.5f} "
          f"G(0)={r['G_E_0_1_2_3_4'][0]:.5f} G(dt)={r['G_E_0_1_2_3_4'][1]:.5f} "
          f"d2G(dt)={r['d2G_at_tau1']:+.4f} OS_min={r['OS_hankel_min_eval']:+.5e}")

summary = {
    "experiment": "exp2_pu_lattice_thimbles",
    "params": {"w1": w1, "w2": w2, "gamma": gamma, "beta": beta},
    "Z_continuum_free_PT": Z_cont,
    "exp2a_spectra_and_OS_free": results_2a,
    "exp2b_inverted_bounce_saddles": results_2b,
    "exp2c_interacting_euclidean_MC": results_2c
}

with open("exp2_results.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved exp2_results.json successfully.")
