#!/usr/bin/env python3
"""
Wave 17 Agent 7: Closed Global S^3 dS_4 Doubly-Matched Dynamical Haar RTN
Pure local Python (numpy / scipy).

Tests whether intrinsic positive spatial curvature S^3 (k=+1) in closed global
dS_4 produces a >3 sigma pure graph-wiring topology signature under STRICT
EXACT DOUBLE GATE-COUNT MATCHING:
  - exact identical n1(k) = m1 at every 1-step transition k = 0..T-2
  - exact identical n2(k) = m2 at every 2-step transition k = 0..T-3
plus full OLS double-residualization verification against (n1(0..4), n2(0..3)).

Geometries compared (T=6 slices, N in {8, 10}, chi=2, M >= 100):
  1. Closed global dS_4 on S^3 (k=+1): ds^2 = -dt^2 + H^-2 cosh^2(Ht) dOmega_3^2
     Exact geodesic angular causal condition: arccos(u1 . u2) <= eta(t2) - eta(t1)
     Constant conformal time foliation eta in [-1.55, +1.55] subset (-pi/2, pi/2)
  2. Static closed Einstein S^3 (R x S^3, k=+1 wide-angle stress test, d_eta=0.95)
  3. Flat Minkowski on T^3 (k=0)
  4. Vacuum 4D Kasner on T^3 (k=0, Weyl != 0, p = (-1/3, 2/3, 2/3))
  5. Random Erdos-Renyi null control (ER_matched, exact same (m1, m2), no causal geometry)
"""

import time
import json
import numpy as np
from scipy.stats import ttest_ind

# ---------------------------------------------------------------------------
# Fast Haar random unitary generator (Mezzadri QR)
# ---------------------------------------------------------------------------
def haar_unitary(d, rng):
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.where(np.abs(diag) > 1e-15, np.abs(diag), 1.0)
    return q * ph[None, :]

# ---------------------------------------------------------------------------
# Apply a 2-site gate U (chi^2 x chi^2) to sites (i, j) of batch psi (chi^N, K)
# ---------------------------------------------------------------------------
def apply_2site_gate(psi, U, i, j, N, chi):
    if i == j:
        return psi
    if i > j:
        i, j = j, i
    K = psi.shape[1]
    tensor = psi.reshape((chi,) * N + (K,))
    perm = [i, j] + [a for a in range(N) if a != i and a != j] + [N]
    inv_perm = np.argsort(perm)
    t_perm = np.transpose(tensor, perm).reshape(chi * chi, -1)
    t_out = U @ t_perm
    t_out = t_out.reshape((chi,) * N + (K,))
    return np.transpose(t_out, inv_perm).reshape(chi**N, K)

# ---------------------------------------------------------------------------
# Quantum information observables (matching Wave 16 Agent 3 exactly)
# ---------------------------------------------------------------------------
def vn_entropy_pure(state, subsystem, N, chi):
    sub = list(subsystem)
    env = [a for a in range(N) if a not in sub]
    if len(sub) == 0 or len(env) == 0:
        return 0.0
    tensor = state.reshape((chi,) * N)
    mat = np.transpose(tensor, sub + env).reshape(chi**len(sub), chi**len(env))
    s = np.linalg.svd(mat, compute_uv=False)
    p = s * s
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)))

def tripartite_mutual_info(state, A, B, C, N, chi):
    S_A = vn_entropy_pure(state, A, N, chi)
    S_B = vn_entropy_pure(state, B, N, chi)
    S_C = vn_entropy_pure(state, C, N, chi)
    S_AB = vn_entropy_pure(state, A + B, N, chi)
    S_AC = vn_entropy_pure(state, A + C, N, chi)
    S_BC = vn_entropy_pure(state, B + C, N, chi)
    S_ABC = vn_entropy_pure(state, A + B + C, N, chi)
    return S_A + S_B + S_C - S_AB - S_AC - S_BC + S_ABC

def petz_fidelity(V_states, d_bulk, N, chi):
    nA = N // 2
    nE = N - nA
    dimA = chi**nA
    dimE = chi**nE
    K = V_states.reshape(dimA, dimE, d_bulk)
    K_flat = K.reshape(dimA, dimE * d_bulk)
    rho_A = (K_flat @ K_flat.conj().T) / d_bulk
    rho_A = 0.5 * (rho_A + rho_A.conj().T)
    evals, evecs = np.linalg.eigh(rho_A)
    inv_sqrt = np.where(evals > 1e-12, 1.0 / np.sqrt(np.maximum(evals, 1e-15)), 0.0)
    rho_inv_sqrt = (evecs * inv_sqrt[None, :]) @ evecs.conj().T
    Y = (rho_inv_sqrt @ K_flat).reshape(dimA, dimE, d_bulk)
    X_mat = np.transpose(K, (0, 2, 1)).reshape(dimA * d_bulk, dimE)
    Y_mat = np.transpose(Y, (0, 2, 1)).reshape(dimA * d_bulk, dimE)
    G = X_mat.conj().T @ Y_mat
    F = float(np.sum(np.abs(G)**2) / (d_bulk**3))
    return min(max(F, 0.0), 1.0)

# ---------------------------------------------------------------------------
# Graph-theoretic metrics on the matched gate graph
# ---------------------------------------------------------------------------
def gate_graph_metrics(nn_edges, skip_edges, N, T):
    """
    Compute pure wiring-topology metrics of the matched gate circuit:
      - tri_frac_matched: fraction of selected 2-step edges (i,j) in k->k+2
        that close a causal triangle with selected 1-step edges i->l->j
      - clustering: global transitivity (3 * triangles / connected triples)
        of the flattened undirected simple gate graph
      - spectral_gap: Fiedler eigenvalue lambda_2 of normalized Laplacian
        of the flattened undirected simple gate graph
      - deg_var: variance of node degrees in the flattened gate graph
    """
    n_tri_matched = 0
    n_skip_total = 0
    for k in range(T - 2):
        a1 = np.zeros((N, N), dtype=int)
        a2 = np.zeros((N, N), dtype=int)
        for (i, j) in nn_edges[k]:
            a1[i, j] = 1
        for (i, j) in nn_edges[k + 1]:
            a2[i, j] = 1
        paths = a1 @ a2
        for (i, j) in skip_edges[k]:
            n_skip_total += 1
            if paths[i, j] >= 1:
                n_tri_matched += 1
    tri_frac_matched = n_tri_matched / max(n_skip_total, 1)

    # Flattened undirected simple adjacency matrix (self-loops removed)
    adj = np.zeros((N, N), dtype=float)
    for edges in nn_edges:
        for (i, j) in edges:
            if i != j:
                adj[i, j] = 1.0
                adj[j, i] = 1.0
    for edges in skip_edges:
        for (i, j) in edges:
            if i != j:
                adj[i, j] = 1.0
                adj[j, i] = 1.0

    deg = adj.sum(axis=1)
    deg_var = float(np.var(deg))
    # Transitivity = trace(A^3) / sum(d_i (d_i - 1))
    tri_3 = float(np.trace(adj @ adj @ adj))
    triples = float(np.sum(deg * (deg - 1.0)))
    clustering = tri_3 / triples if triples > 0 else 0.0

    # Normalized Laplacian L_norm = I - D^{-1/2} A D^{-1/2}
    inv_sqrt_d = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
    S = (inv_sqrt_d[:, None] * adj) * inv_sqrt_d[None, :]
    L_norm = np.eye(N) - S
    L_norm = 0.5 * (L_norm + L_norm.T)
    evals = np.linalg.eigvalsh(L_norm)
    spectral_gap = float(evals[1]) if N >= 2 else 0.0

    return {
        'tri_frac_matched': tri_frac_matched,
        'clustering': clustering,
        'spectral_gap': spectral_gap,
        'deg_var': deg_var,
    }

# ---------------------------------------------------------------------------
# Exact 4D causal-set samplers
# ---------------------------------------------------------------------------
def sample_causal_matrix(geom, N, T, rng, d_eta=0.62, L=0.88, dt=0.20, t0=1.0):
    if geom in ('ds4_s3_exact', 's3_einstein'):
        # Uniform on unit 3-sphere S^3 embedded in R^4
        pts = rng.normal(size=(T, N, 4))
        pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
        C = np.zeros((T, T, N, N), dtype=bool)
        for k1 in range(T):
            for k2 in range(k1 + 1, T):
                dots = np.clip(pts[k1] @ pts[k2].T, -1.0, 1.0)
                C[k1, k2] = (np.arccos(dots) <= (k2 - k1) * d_eta)
        return C
    elif geom == 'minkowski':
        coords = rng.uniform(0.0, L, size=(T, N, 3))
        C = np.zeros((T, T, N, N), dtype=bool)
        for k1 in range(T):
            for k2 in range(k1 + 1, T):
                dx = np.abs(coords[k1, :, None, :] - coords[k2, None, :, :])
                dx = np.minimum(dx, L - dx)
                C[k1, k2] = (np.sqrt(np.sum(dx**2, axis=-1)) <= (k2 - k1) * dt)
        return C
    elif geom == 'kasner':
        t = t0 + np.arange(T) * dt
        coords = rng.uniform(0.0, L, size=(T, N, 3))
        p = np.array([-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0])
        C = np.zeros((T, T, N, N), dtype=bool)
        for k1 in range(T):
            for k2 in range(k1 + 1, T):
                dx = np.abs(coords[k1, :, None, :] - coords[k2, None, :, :])
                dx = np.minimum(dx, L - dx)
                rx = (t[k2]**(1.0 - p) - t[k1]**(1.0 - p)) / (1.0 - p)
                C[k1, k2] = (np.sum((dx / rx[None, None, :])**2, axis=-1) <= 1.0)
        return C
    elif geom == 'er_matched':
        return np.ones((T, T, N, N), dtype=bool)
    else:
        raise ValueError(geom)

def sample_strict_doubly_matched_circuit(geom, N, T, m1, m2, rng, mode='uniform', **kw):
    """
    Rejection-sample causal sets until EVERY 1-step layer k has >= m1 edges
    AND EVERY 2-step layer k has >= m2 edges. Then select EXACTLY m1 edges
    at every k=0..T-2 and EXACTLY m2 edges at every k=0..T-3.
    """
    attempts = 0
    while True:
        attempts += 1
        if attempts > 5000:
            raise RuntimeError(f"Rejection sampling failed for {geom} N={N} m1={m1} m2={m2}")
        C = sample_causal_matrix(geom, N, T, rng, **kw)
        ok = True
        for k in range(T - 1):
            if int(C[k, k + 1].sum()) < m1:
                ok = False
                break
        if not ok:
            continue
        for k in range(T - 2):
            if int(C[k, k + 2].sum()) < m2:
                ok = False
                break
        if ok:
            break

    # Exact subsampling
    nn_edges = []
    skip_edges = []
    raw_c1 = np.zeros(T - 1, dtype=int)
    raw_c2 = np.zeros(T - 2, dtype=int)
    raw_tri = np.zeros(T - 2, dtype=int)
    raw_dia = np.zeros(T - 2, dtype=int)

    for k in range(T - 1):
        idx = np.argwhere(C[k, k + 1])
        raw_c1[k] = len(idx)
        sel = rng.choice(len(idx), size=m1, replace=False)
        nn_edges.append([(int(idx[s, 0]), int(idx[s, 1])) for s in sel])

    for k in range(T - 2):
        paths = C[k, k + 1].astype(int) @ C[k + 1, k + 2].astype(int)
        c2 = C[k, k + 2]
        raw_c2[k] = int(c2.sum())
        raw_tri[k] = int((c2 & (paths >= 1)).sum())
        raw_dia[k] = int((c2 & (paths >= 2)).sum())

        if mode == 'uniform':
            idx = np.argwhere(c2)
            sel = rng.choice(len(idx), size=m2, replace=False)
            skip_edges.append([(int(idx[s, 0]), int(idx[s, 1])) for s in sel])
        elif mode == 'triangle_pref':
            # Prefer causal triangle edges (paths>=1) first, fill remainder from other c2 edges
            tri_idx = np.argwhere(c2 & (paths >= 1))
            non_idx = np.argwhere(c2 & (paths == 0))
            chosen = []
            if len(tri_idx) >= m2:
                sel = rng.choice(len(tri_idx), size=m2, replace=False)
                chosen = [(int(tri_idx[s, 0]), int(tri_idx[s, 1])) for s in sel]
            else:
                chosen = [(int(i), int(j)) for i, j in tri_idx]
                rem = m2 - len(chosen)
                sel = rng.choice(len(non_idx), size=rem, replace=False)
                chosen += [(int(non_idx[s, 0]), int(non_idx[s, 1])) for s in sel]
            skip_edges.append(chosen)
        else:
            raise ValueError(mode)

    g_metrics = gate_graph_metrics(nn_edges, skip_edges, N, T)
    g_metrics['raw_tri_frac'] = float(raw_tri.sum() / max(raw_c2.sum(), 1))
    g_metrics['raw_dia_frac'] = float(raw_dia.sum() / max(raw_c2.sum(), 1))
    g_metrics['attempts'] = attempts
    return nn_edges, skip_edges, g_metrics

# ---------------------------------------------------------------------------
# Run ensemble for one geometry
# ---------------------------------------------------------------------------
def run_ensemble(chi, N, T, geom, M, m1, m2, mode='uniform', seed=42, **kw):
    rng = np.random.default_rng(seed)
    half = list(range(N // 2))
    if N == 8:
        A, B, C_reg = [0, 1], [2, 3], [4, 5]
    elif N == 10:
        A, B, C_reg = [0, 1, 2], [3, 4], [5, 6]
    else:
        raise ValueError(N)

    dim = chi**N
    psi0_all = np.zeros((dim, 3), dtype=np.complex128)
    psi0_all[0, 0] = 1.0
    psi0_all[chi**(N - 1), 1] = 1.0
    psi0_all[chi**(N - 2), 2] = 1.0

    S_half = np.zeros((M, T - 1))
    I3 = np.zeros((M, T - 1))
    F2 = np.zeros((M, T - 1))
    F3 = np.zeros((M, T - 1))
    vE = np.zeros(M)

    n1_mat = np.zeros((M, T - 1), dtype=int)
    n2_mat = np.zeros((M, T - 2), dtype=int)
    tri_frac_matched = np.zeros(M)
    clustering = np.zeros(M)
    spectral_gap = np.zeros(M)
    deg_var = np.zeros(M)
    raw_tri_frac = np.zeros(M)
    raw_dia_frac = np.zeros(M)
    total_attempts = 0

    for m in range(M):
        nn_edges, skip_edges, gm = sample_strict_doubly_matched_circuit(
            geom, N, T, m1, m2, rng, mode=mode, **kw
        )
        total_attempts += gm['attempts']
        n1_mat[m] = [len(e) for e in nn_edges]
        n2_mat[m] = [len(e) for e in skip_edges]
        tri_frac_matched[m] = gm['tri_frac_matched']
        clustering[m] = gm['clustering']
        spectral_gap[m] = gm['spectral_gap']
        deg_var[m] = gm['deg_var']
        raw_tri_frac[m] = gm['raw_tri_frac']
        raw_dia_frac[m] = gm['raw_dia_frac']

        psi = psi0_all.copy()
        for k in range(T - 1):
            for (i, j) in nn_edges[k]:
                if i != j:
                    psi = apply_2site_gate(psi, haar_unitary(chi * chi, rng), i, j, N, chi)
            if k >= 1:
                for (i, j) in skip_edges[k - 1]:
                    if i != j:
                        psi = apply_2site_gate(psi, haar_unitary(chi * chi, rng), i, j, N, chi)
            st0 = psi[:, 0]
            S_half[m, k] = vn_entropy_pure(st0, half, N, chi)
            I3[m, k] = tripartite_mutual_info(st0, A, B, C_reg, N, chi)
            F2[m, k] = petz_fidelity(psi[:, :2], 2, N, chi)
            F3[m, k] = petz_fidelity(psi[:, :3], 3, N, chi)
        vE[m] = S_half[m, 1] / (2.0 * np.log(chi))

    # Assert STRICT exact double matching
    assert np.all(n1_mat == m1), "Strict n1 matching violated!"
    assert np.all(n2_mat == m2), "Strict n2 matching violated!"

    return {
        'S_half': S_half,
        'I3': I3,
        'F2': F2,
        'F3': F3,
        'vE': vE,
        'n1': n1_mat,
        'n2': n2_mat,
        'tri_frac_matched': tri_frac_matched,
        'clustering': clustering,
        'spectral_gap': spectral_gap,
        'deg_var': deg_var,
        'raw_tri_frac': raw_tri_frac,
        'raw_dia_frac': raw_dia_frac,
        'accept_rate': M / total_attempts,
    }

def residualize(y, X):
    A = np.column_stack([np.ones(len(y)), X])
    beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta

def welch_z(a, b):
    t_stat, p_val = ttest_ind(a, b, equal_var=False)
    return float(t_stat), float(p_val)

def run_suite(label, N, M, m1, m2, s3_geom, s3_d_eta, mink_L, kasner_L, mode='uniform', base_seed=1000):
    T = 6
    chi = 2
    specs = [
        (s3_geom,      dict(geom=s3_geom,     d_eta=s3_d_eta)),
        ('Minkowski',  dict(geom='minkowski', L=mink_L)),
        ('Kasner',     dict(geom='kasner',    L=kasner_L)),
        ('ER_matched', dict(geom='er_matched')),
    ]
    res = {}
    for gi, (name, kw) in enumerate(specs):
        res[name] = run_ensemble(chi, N, T, M=M, m1=m1, m2=m2, mode=mode, seed=base_seed + gi * 137, **kw)

    names = [s[0] for s in specs]
    n1_all = np.vstack([res[g]['n1'] for g in names])
    n2_all = np.vstack([res[g]['n2'] for g in names])
    X_double = np.hstack([n1_all, n2_all])

    print(f"\n{'='*112}")
    print(f"SUITE: {label} | chi={chi}, N={N}, T={T}, M={M} | STRICT m1={m1}/layer, m2={m2}/layer | mode={mode}")
    print(f"{'='*112}")
    print(f"{'Geometry':14s} | {'acc':5s} | {'raw_tri':7s} | {'m_tri':7s} | {'clust':7s} | {'specGap':7s} | {'degVar':6s} | {'vE':7s} | {'S_h(2)':7s} | {'S_h(3)':7s} | {'I3(3)':7s} | {'F2(3)':7s} | {'F3(3)':7s}")
    for g in names:
        r = res[g]
        print(
            f"{g:14s} | {r['accept_rate']:5.2f} | {r['raw_tri_frac'].mean():7.4f} | "
            f"{r['tri_frac_matched'].mean():7.4f} | {r['clustering'].mean():7.4f} | "
            f"{r['spectral_gap'].mean():7.4f} | {r['deg_var'].mean():6.3f} | "
            f"{r['vE'].mean():7.4f} | {r['S_half'][:,1].mean():7.4f} | {r['S_half'][:,2].mean():7.4f} | "
            f"{r['I3'][:,2].mean():7.4f} | {r['F2'][:,2].mean():7.4f} | {r['F3'][:,2].mean():7.4f}"
        )

    # Full OLS double-residualization check (verify zero change because n1, n2 are constant!)
    metrics = [
        ('raw_tri_frac',     'raw_tri_frac',     None),
        ('tri_frac_matched', 'tri_frac_matched', None),
        ('clustering',       'clustering',       None),
        ('spectral_gap',     'spectral_gap',     None),
        ('deg_var',          'deg_var',          None),
        ('vE',               'vE',               None),
        ('S_half_1',         'S_half',           0),
        ('S_half_2',         'S_half',           1),
        ('S_half_3',         'S_half',           2),
        ('S_half_4',         'S_half',           3),
        ('S_half_5',         'S_half',           4),
        ('I3_2',             'I3',               1),
        ('I3_3',             'I3',               2),
        ('I3_5',             'I3',               4),
        ('F2_2',             'F2',               1),
        ('F2_3',             'F2',               2),
        ('F3_2',             'F3',               1),
        ('F3_3',             'F3',               2),
    ]

    print(f"\n--- Welch t (sigma) & p-values [STRICTLY MATCHED (n1,n2) + OLS DOUBLE-RESIDUALIZED CHECK] ---")
    print(f"{'Metric':17s} | {'S3 vs Mink':21s} | {'S3 vs Kasner':21s} | {'S3 vs ER':21s} | {'Kasner vs Mink':21s} | {'OLS_diff':8s}")
    out_summary = {
        'label': label, 'N': N, 'M': M, 'm1': m1, 'm2': m2, 'mode': mode,
        'accept_rates': {g: float(res[g]['accept_rate']) for g in names},
        'means': {},
        'stds': {},
        'tests': {},
    }
    for mlabel, key, col in metrics:
        raw_vals = [res[g][key][:, col] if col is not None else res[g][key] for g in names]
        y_all = np.concatenate(raw_vals)
        y_res = residualize(y_all, X_double)
        # Check max difference between raw centered and OLS double-residualized
        y_ctr = y_all - y_all.mean()
        ols_diff = float(np.max(np.abs(y_res - y_ctr)))

        groups = {names[i]: y_res[i * M : (i + 1) * M] for i in range(len(names))}
        t_sm, p_sm = welch_z(groups[s3_geom], groups['Minkowski'])
        t_sk, p_sk = welch_z(groups[s3_geom], groups['Kasner'])
        t_se, p_se = welch_z(groups[s3_geom], groups['ER_matched'])
        t_km, p_km = welch_z(groups['Kasner'], groups['Minkowski'])
        flag = " ***" if max(abs(t_sm), abs(t_sk)) >= 3.0 else ""
        print(
            f"{mlabel:17s} | {t_sm:+6.2f}s (p={p_sm:.2e}) | "
            f"{t_sk:+6.2f}s (p={p_sk:.2e}) | "
            f"{t_se:+6.2f}s (p={p_se:.2e}) | "
            f"{t_km:+6.2f}s (p={p_km:.2e}) | {ols_diff:8.1e}{flag}"
        )
        out_summary['means'][mlabel] = {names[i]: float(raw_vals[i].mean()) for i in range(len(names))}
        out_summary['stds'][mlabel] = {names[i]: float(raw_vals[i].std(ddof=1)) for i in range(len(names))}
        out_summary['tests'][mlabel] = {
            'S3_vs_Mink': [t_sm, p_sm],
            'S3_vs_Kasner': [t_sk, p_sk],
            'S3_vs_ER': [t_se, p_se],
            'Kasner_vs_Mink': [t_km, p_km],
            'ols_diff': ols_diff,
        }
    return out_summary

def main():
    t0 = time.time()
    all_res = {}

    # Suite A: Exact closed global S^3 dS_4 (eta in [-1.55, +1.55]), N=8, M=150, uniform matching
    all_res['A_N8_dS4_S3_uniform'] = run_suite(
        'A: Exact Global S^3 dS_4 (d_eta=0.62) vs Mink/Kasner/ER [Uniform]',
        N=8, M=150, m1=2, m2=4, s3_geom='ds4_s3_exact', s3_d_eta=0.62,
        mink_L=0.88, kasner_L=0.80, mode='uniform', base_seed=1000
    )

    # Suite B: Exact closed global S^3 dS_4, N=10, M=100, uniform matching
    all_res['B_N10_dS4_S3_uniform'] = run_suite(
        'B: Exact Global S^3 dS_4 (d_eta=0.62) vs Mink/Kasner/ER [Uniform, N=10]',
        N=10, M=100, m1=2, m2=6, s3_geom='ds4_s3_exact', s3_d_eta=0.62,
        mink_L=0.88, kasner_L=0.80, mode='uniform', base_seed=2000
    )

    # Suite C: Static closed Einstein S^3 (R x S^3, d_eta=0.95) wide-angle stress test, N=8, M=150
    all_res['C_N8_S3_Einstein_uniform'] = run_suite(
        'C: Wide-Angle S^3 Einstein (d_eta=0.95) vs Mink/Kasner/ER [Uniform]',
        N=8, M=150, m1=3, m2=6, s3_geom='s3_einstein', s3_d_eta=0.95,
        mink_L=0.65, kasner_L=0.60, mode='uniform', base_seed=3000
    )

    # Suite D: Exact closed global S^3 dS_4, N=8, M=150, triangle-preferential selection
    all_res['D_N8_dS4_S3_tri_pref'] = run_suite(
        'D: Exact Global S^3 dS_4 (d_eta=0.62) vs Mink/Kasner/ER [Triangle-Pref]',
        N=8, M=150, m1=2, m2=4, s3_geom='ds4_s3_exact', s3_d_eta=0.62,
        mink_L=0.88, kasner_L=0.80, mode='triangle_pref', base_seed=4000
    )

    with open('wave17_s3_results.json', 'w') as f:
        json.dump(all_res, f, indent=2)

    print(f"\nCompleted all 4 suites in {time.time() - t0:.1f}s. Saved wave17_s3_results.json")

if __name__ == '__main__':
    main()
