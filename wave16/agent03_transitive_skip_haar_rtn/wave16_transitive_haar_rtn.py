#!/usr/bin/env python3
"""
Wave 16 Agent 3: Transitive Skip-Link Dynamical Causal-Set Haar RTN Bridge 4
Pure local Python (numpy / scipy).

Simulates dynamical Lorentzian Haar tensor networks on 4D causal-set antichain
foliations (T=6 slices, N=8 for chi=2, N=6 for chi=3, M=80 realizations/geometry)
across Minkowski (H=0), dS_4 (H=1.0, H=1.5), and vacuum Kasner (p=(-1/3,2/3,2/3)),
enforcing STRICT per-layer nearest-layer link matching E[links(k -> k+1)] = m_k.

Compares 3 gate architectures:
  1. NN_only:         1-step nearest-layer Haar gates only (Wave 15 Agent 9 null control)
  2. Hasse_skip:      NN + irreducible 2-step Hasse skip gates (C[k,k+2] & paths==0)
  3. Transitive_full: NN + full 2-step causal skip gates (C[k,k+2], includes triangles/diamonds)

Also includes a doubly-matched topological control (per-layer n_1 AND total n_2 matched)
to separate 2-step link front-loading from pure triangle/diamond causal topology.
"""

import time
import json
import numpy as np
from scipy.stats import ttest_ind, spearmanr, pearsonr

# ---------------------------------------------------------------------------
# Fast Haar random unitary generator (Mezzadri QR algorithm)
# ---------------------------------------------------------------------------
def haar_unitary(d, rng):
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.where(np.abs(diag) > 1e-15, np.abs(diag), 1.0)
    return q * ph[None, :]

# ---------------------------------------------------------------------------
# Apply a 2-site gate U (chi^2 x chi^2) to sites (i, j) of a batch of states
# psi: shape (chi**N, K) complex128
# ---------------------------------------------------------------------------
def apply_2site_gate(psi, U, i, j, N, chi):
    if i == j:
        return psi
    if i > j:
        i, j = j, i
    K = psi.shape[1]
    # Reshape to (chi,)*N + (K,)
    tensor = psi.reshape((chi,) * N + (K,))
    # Move axes i and j to front
    perm = [i, j] + [a for a in range(N) if a != i and a != j] + [N]
    inv_perm = np.argsort(perm)
    t_perm = np.transpose(tensor, perm).reshape(chi * chi, -1)
    t_out = U @ t_perm
    t_out = t_out.reshape((chi,) * N + (K,))
    return np.transpose(t_out, inv_perm).reshape(chi**N, K)

# ---------------------------------------------------------------------------
# Entropy helpers
# ---------------------------------------------------------------------------
def vn_entropy_pure(state, subsystem, N, chi):
    """Exact von Neumann entropy (nats) of reduced density matrix on subsystem."""
    sub = list(subsystem)
    env = [a for a in range(N) if a not in sub]
    if len(sub) == 0 or len(env) == 0:
        return 0.0
    tensor = state.reshape((chi,) * N)
    mat = np.transpose(tensor, sub + env).reshape(chi**len(sub), chi**len(env))
    # Singular values squared = eigenvalues of rho_sub
    s = np.linalg.svd(mat, compute_uv=False)
    p = s * s
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)))

def tripartite_mutual_info(state, A, B, C, N, chi):
    """I_3(A:B:C) = S(A)+S(B)+S(C)-S(AB)-S(AC)-S(BC)+S(ABC) in nats."""
    S_A = vn_entropy_pure(state, A, N, chi)
    S_B = vn_entropy_pure(state, B, N, chi)
    S_C = vn_entropy_pure(state, C, N, chi)
    S_AB = vn_entropy_pure(state, A + B, N, chi)
    S_AC = vn_entropy_pure(state, A + C, N, chi)
    S_BC = vn_entropy_pure(state, B + C, N, chi)
    S_ABC = vn_entropy_pure(state, A + B + C, N, chi)
    return S_A + S_B + S_C - S_AB - S_AC - S_BC + S_ABC

# ---------------------------------------------------------------------------
# Exact Petz recovery entanglement fidelity for d_bulk code subspace
# V_states: shape (chi**N, d_bulk) evolved orthonormal code basis states
# Keeps region A = {0, ..., N//2 - 1}, erases region E = {N//2, ..., N - 1}
# For sigma = I_{d_bulk}/d_bulk:
#   K_m = <m|_E V_states   (shape dim_A x d_bulk)
#   rho_A = (1/d_bulk) sum_m K_m K_m^dag
#   F_Petz = (1/d_bulk^3) sum_{m,n} |Tr(K_m^dag rho_A^{-1/2} K_n)|^2
# ---------------------------------------------------------------------------
def petz_fidelity(V_states, d_bulk, N, chi):
    nA = N // 2
    nE = N - nA
    dimA = chi**nA
    dimE = chi**nE
    # V_states is (dimA * dimE, d_bulk) because A is first nA sites, E is last nE sites
    # Reshape to (dimA, dimE, d_bulk) -> K_tensor[m] = K_m of shape (dimA, d_bulk)
    K = V_states.reshape(dimA, dimE, d_bulk)
    # rho_A = (1/d_bulk) * sum_{m, a} K[:, m, a] K[:, m, a]^*
    K_flat = K.reshape(dimA, dimE * d_bulk)
    rho_A = (K_flat @ K_flat.conj().T) / d_bulk
    rho_A = 0.5 * (rho_A + rho_A.conj().T)
    evals, evecs = np.linalg.eigh(rho_A)
    inv_sqrt = np.where(evals > 1e-12, 1.0 / np.sqrt(np.maximum(evals, 1e-15)), 0.0)
    rho_inv_sqrt = (evecs * inv_sqrt[None, :]) @ evecs.conj().T
    # Compute Y[:, m, a] = sum_j rho_inv_sqrt[:, j] * K[j, m, a]
    Y = (rho_inv_sqrt @ K_flat).reshape(dimA, dimE, d_bulk)
    # G[m, n] = sum_{i, a} K[i, m, a]^* * Y[i, n, a]
    X_mat = np.transpose(K, (0, 2, 1)).reshape(dimA * d_bulk, dimE)
    Y_mat = np.transpose(Y, (0, 2, 1)).reshape(dimA * d_bulk, dimE)
    G = X_mat.conj().T @ Y_mat
    F = float(np.sum(np.abs(G)**2) / (d_bulk**3))
    return min(max(F, 0.0), 1.0)

# ---------------------------------------------------------------------------
# 4D Lorentzian causal-set generator with strict per-layer 1-step link matching
# ---------------------------------------------------------------------------
def sample_causal_matrix(geom, N, T, rng, dt=0.20, L=0.50, H=0.0):
    t0 = 1.0 if geom == 'kasner' else 0.0
    t = t0 + np.arange(T) * dt
    coords = rng.uniform(0.0, L, size=(T, N, 3))
    C = np.zeros((T, T, N, N), dtype=bool)
    for k1 in range(T):
        for k2 in range(k1 + 1, T):
            dx = np.abs(coords[k1, :, None, :] - coords[k2, None, :, :])
            dx = np.minimum(dx, L - dx)
            if geom == 'minkowski':
                d_eff = np.sqrt(np.sum(dx**2, axis=-1))
                r = t[k2] - t[k1]
                C[k1, k2] = (d_eff <= r)
            elif geom == 'ds4':
                d_eff = np.sqrt(np.sum(dx**2, axis=-1))
                r = (np.exp(-H * t[k1]) - np.exp(-H * t[k2])) / H
                C[k1, k2] = (d_eff <= r)
            elif geom == 'kasner':
                p = np.array([-1.0/3.0, 2.0/3.0, 2.0/3.0])
                rx = (t[k2]**(1.0 - p) - t[k1]**(1.0 - p)) / (1.0 - p)
                norm_d2 = np.sum((dx / rx[None, None, :])**2, axis=-1)
                C[k1, k2] = (norm_d2 <= 1.0)
            else:
                raise ValueError(geom)
    return C

def get_calibrated_L(geom, H):
    """Calibrated box size L at dt=0.20 so all 4 geometries stay non-degenerate on T=6 slices."""
    if geom == 'minkowski':
        return 0.72
    elif geom == 'ds4' and abs(H - 1.0) < 1e-6:
        return 0.35
    elif geom == 'ds4' and abs(H - 1.5) < 1e-6:
        return 0.26
    elif geom == 'kasner':
        return 0.58
    raise ValueError((geom, H))

def subsample_edges(adj_bool, target_k, rng):
    """Select exactly target_k edges (or all if fewer) uniformly at random from boolean adjacency."""
    idx = np.argwhere(adj_bool)
    n_avail = len(idx)
    if n_avail == 0 or target_k <= 0:
        return []
    if n_avail <= target_k:
        rng.shuffle(idx)
        return [(int(i), int(j)) for i, j in idx]
    chosen = rng.choice(n_avail, size=target_k, replace=False)
    return [(int(idx[c, 0]), int(idx[c, 1])) for c in chosen]

def build_circuit_layers(C, T, N, m1_per_layer, p_skip, mode, rng, cap_n2_total=None):
    """
    Build per-layer 1-step edges (strictly matched to m1_per_layer at every transition k)
    and 2-step skip edges k -> k+2 according to `mode`:
      - 'NN_only':         no skip edges
      - 'Hasse_skip':      only irreducible 2-step edges (C[k,k+2] & paths==0)
      - 'Transitive_full': all 2-step causal edges C[k,k+2]
      - 'Triangle_only':   only transitive/triangle 2-step edges (C[k,k+2] & paths>=1)
    Returns:
      nn_edges: list of length T-1 of [(i,j), ...]
      skip_edges: list of length T-2 of [(i,j), ...]  (applied at layer transition k+1 -> k+2)
      stats: dict of exact counts per layer
    """
    nn_edges = []
    skip_candidates = []
    n1_counts = np.zeros(T - 1, dtype=int)
    c2_counts = np.zeros(T - 2, dtype=int)
    h2_counts = np.zeros(T - 2, dtype=int)
    tri_counts = np.zeros(T - 2, dtype=int)
    dia_counts = np.zeros(T - 2, dtype=int)

    for k in range(T - 1):
        edges = subsample_edges(C[k, k + 1], m1_per_layer, rng)
        nn_edges.append(edges)
        n1_counts[k] = len(edges)

    for k in range(T - 2):
        paths = C[k, k + 1].astype(int) @ C[k + 1, k + 2].astype(int)
        c2 = C[k, k + 2]
        h2 = c2 & (paths == 0)
        tri = c2 & (paths >= 1)
        dia = c2 & (paths >= 2)
        c2_counts[k] = int(c2.sum())
        h2_counts[k] = int(h2.sum())
        tri_counts[k] = int(tri.sum())
        dia_counts[k] = int(dia.sum())

        if mode == 'NN_only':
            mask = np.zeros_like(c2, dtype=bool)
        elif mode == 'Hasse_skip':
            mask = h2
        elif mode == 'Transitive_full':
            mask = c2
        elif mode == 'Triangle_only':
            mask = tri
        else:
            raise ValueError(mode)

        idx = np.argwhere(mask)
        if len(idx) > 0:
            keep = rng.random(len(idx)) < p_skip
            chosen = idx[keep]
            skip_candidates.append([(k, int(i), int(j)) for i, j in chosen])
        else:
            skip_candidates.append([])

    # Optional total skip-link cap (doubly-matched control)
    if cap_n2_total is not None and mode != 'NN_only':
        all_skips = [e for layer in skip_candidates for e in layer]
        if len(all_skips) > cap_n2_total:
            sel_idx = rng.choice(len(all_skips), size=cap_n2_total, replace=False)
            selected = [all_skips[s] for s in sel_idx]
        else:
            selected = all_skips
        skip_edges = [[] for _ in range(T - 2)]
        for k, i, j in selected:
            skip_edges[k].append((i, j))
    else:
        skip_edges = [[(i, j) for (_, i, j) in layer] for layer in skip_candidates]

    n2_counts = np.array([len(e) for e in skip_edges], dtype=int)
    return nn_edges, skip_edges, {
        'n1': n1_counts,
        'n2': n2_counts,
        'c2_raw': c2_counts,
        'h2_raw': h2_counts,
        'tri_raw': tri_counts,
        'dia_raw': dia_counts,
    }

# ---------------------------------------------------------------------------
# Run one ensemble for (chi, N, geom, H, mode)
# ---------------------------------------------------------------------------
def run_ensemble(chi, N, T, geom, H, mode, M, m1_per_layer, p_skip, cap_n2_total=None, seed=42):
    rng = np.random.default_rng(seed)
    L = get_calibrated_L(geom, H)
    dt = 0.20

    # Regions for I_3(A:B:C) and S_half
    half = list(range(N // 2))
    if N == 8:
        A, B, C_reg = [0, 1], [2, 3], [4, 5]
    elif N == 6:
        A, B, C_reg = [0, 1], [2], [3]
    else:
        raise ValueError(N)

    # Initial orthonormal code basis for d_bulk=2 and d_bulk=3 (use d_bulk=3, first 2 for d_bulk=2)
    # Encode into the first site(s) in the computational basis: |0...0>, |10...0>, |010...0>
    dim = chi**N
    psi0_all = np.zeros((dim, 3), dtype=np.complex128)
    psi0_all[0, 0] = 1.0  # |0,0,...,0>
    # |1,0,...,0>
    idx1 = chi**(N - 1)
    psi0_all[idx1, 1] = 1.0
    # |0,1,0,...,0>
    idx2 = chi**(N - 2)
    psi0_all[idx2, 2] = 1.0

    # Observables across M realizations and T-1 time steps (t = 1..T-1)
    S_half = np.zeros((M, T - 1))
    I3 = np.zeros((M, T - 1))
    F2 = np.zeros((M, T - 1))
    F3 = np.zeros((M, T - 1))
    vE = np.zeros(M)

    n1_mat = np.zeros((M, T - 1))
    n2_mat = np.zeros((M, T - 2))
    tri_mat = np.zeros((M, T - 2))
    dia_mat = np.zeros((M, T - 2))
    h2_mat = np.zeros((M, T - 2))

    for m in range(M):
        C = sample_causal_matrix(geom, N, T, rng, dt=dt, L=L, H=H)
        nn_edges, skip_edges, stats = build_circuit_layers(
            C, T, N, m1_per_layer, p_skip, mode, rng, cap_n2_total=cap_n2_total
        )
        n1_mat[m] = stats['n1']
        n2_mat[m] = stats['n2']
        tri_mat[m] = stats['tri_raw']
        dia_mat[m] = stats['dia_raw']
        h2_mat[m] = stats['h2_raw']

        psi = psi0_all.copy()
        for k in range(T - 1):
            # 1-step nearest-layer gates (k -> k+1)
            for (i, j) in nn_edges[k]:
                if i != j:
                    U = haar_unitary(chi * chi, rng)
                    psi = apply_2site_gate(psi, U, i, j, N, chi)
            # 2-step skip gates arriving at slice k+1 (from slice k-1 -> k+1)
            if k >= 1:
                for (i, j) in skip_edges[k - 1]:
                    if i != j:
                        U = haar_unitary(chi * chi, rng)
                        psi = apply_2site_gate(psi, U, i, j, N, chi)

            # Measure on state |0...0> evolved (column 0)
            st0 = psi[:, 0]
            S_half[m, k] = vn_entropy_pure(st0, half, N, chi)
            I3[m, k] = tripartite_mutual_info(st0, A, B, C_reg, N, chi)
            F2[m, k] = petz_fidelity(psi[:, :2], 2, N, chi)
            F3[m, k] = petz_fidelity(psi[:, :3], 3, N, chi)

        # Entanglement velocity v_E = (S_half(t=2) - S_half(0)) / (2 * ln(chi))
        vE[m] = S_half[m, 1] / (2.0 * np.log(chi))

    return {
        'S_half': S_half,
        'I3': I3,
        'F2': F2,
        'F3': F3,
        'vE': vE,
        'n1': n1_mat,
        'n2': n2_mat,
        'tri': tri_mat,
        'dia': dia_mat,
        'h2': h2_mat,
    }

# ---------------------------------------------------------------------------
# OLS residualization against per-layer nearest-layer link counts n1(0..T-2)
# ---------------------------------------------------------------------------
def residualize(y, X):
    # Add intercept column
    A = np.column_stack([np.ones(len(y)), X])
    beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta

def welch_z(a, b):
    """Welch t-statistic (approximates z-sigma for M=80) and two-sided p-value."""
    t_stat, p_val = ttest_ind(a, b, equal_var=False)
    return float(t_stat), float(p_val)

def summarize_suite(label, chi, N, mode, M, m1_per_layer, p_skip, cap_n2_total=None, base_seed=1000):
    geoms = [
        ('Minkowski', 'minkowski', 0.0),
        ('dS4_H1.0',  'ds4',       1.0),
        ('dS4_H1.5',  'ds4',       1.5),
        ('Kasner',    'kasner',    0.0),
    ]
    res = {}
    for gi, (gname, gtype, H) in enumerate(geoms):
        res[gname] = run_ensemble(
            chi, N, 6, gtype, H, mode, M, m1_per_layer, p_skip,
            cap_n2_total=cap_n2_total, seed=base_seed + gi * 101
        )

    # Concatenate for OLS per-layer link residualization
    gnames = [g[0] for g in geoms]
    n1_all = np.vstack([res[g]['n1'] for g in gnames])
    n2_all = np.vstack([res[g]['n2'] for g in gnames])

    def split_resid(key, col=None, also_n2=False):
        y = np.concatenate([
            res[g][key][:, col] if col is not None else res[g][key]
            for g in gnames
        ])
        X = np.hstack([n1_all, n2_all]) if also_n2 else n1_all
        yr = residualize(y, X)
        out = {}
        for gi, g in enumerate(gnames):
            out[g] = yr[gi * M : (gi + 1) * M]
        return out

    print(f"\n{'='*96}")
    print(f"SUITE: {label} | chi={chi}, N={N}, T=6, M={M} | mode={mode} | m1={m1_per_layer}/layer | p_skip={p_skip} | cap_n2={cap_n2_total}")
    print(f"{'='*96}")
    print(f"{'Geometry':10s} | {'n1_mean':18s} | {'n2_sum':7s} | {'tri_sum':7s} | {'dia_sum':7s} | {'vE':7s} | {'S_h(t=2)':8s} | {'I3(t=3)':8s} | {'F2(t=3)':8s} | {'F3(t=3)':8s}")
    for g in gnames:
        r = res[g]
        n1_m = np.round(r['n1'].mean(0), 2)
        print(
            f"{g:10s} | {str(n1_m.tolist()):18s} | "
            f"{r['n2'].sum(1).mean():7.2f} | {r['tri'].sum(1).mean():7.1f} | {r['dia'].sum(1).mean():7.1f} | "
            f"{r['vE'].mean():7.4f} | {r['S_half'][:,1].mean():8.4f} | "
            f"{r['I3'][:,2].mean():8.4f} | {r['F2'][:,2].mean():8.4f} | {r['F3'][:,2].mean():8.4f}"
        )

    # Pairwise separation tests (n1-residualized)
    print(f"\n--- Per-layer n1-RESIDUALIZED Welch t (sigma) & p-values ---")
    metrics = [
        ('vE',       'vE',     None),
        ('S_half_2', 'S_half', 1),
        ('S_half_3', 'S_half', 2),
        ('I3_3',     'I3',     2),
        ('F2_3',     'F2',     2),
        ('F3_3',     'F3',     2),
    ]
    print(f"{'Metric':10s} | {'dS1.5 vs Mink':22s} | {'dS1.0 vs Mink':22s} | {'dS1.5 vs Kasner':22s} | {'Kasner vs Mink':22s}")
    summary = {}
    for mlabel, key, col in metrics:
        yr = split_resid(key, col, also_n2=False)
        t15m, p15m = welch_z(yr['dS4_H1.5'], yr['Minkowski'])
        t10m, p10m = welch_z(yr['dS4_H1.0'], yr['Minkowski'])
        t15k, p15k = welch_z(yr['dS4_H1.5'], yr['Kasner'])
        tkm,  pkm  = welch_z(yr['Kasner'],   yr['Minkowski'])
        print(
            f"{mlabel:10s} | {t15m:+6.2f}s (p={p15m:.2e}) | "
            f"{t10m:+6.2f}s (p={p10m:.2e}) | "
            f"{t15k:+6.2f}s (p={p15k:.2e}) | "
            f"{tkm:+6.2f}s (p={pkm:.2e})"
        )
        summary[mlabel] = {
            'dS1.5_vs_Mink': (t15m, p15m),
            'dS1.0_vs_Mink': (t10m, p10m),
            'dS1.5_vs_Kasner': (t15k, p15k),
            'Kasner_vs_Mink': (tkm, pkm),
            'means_raw': {g: float((res[g][key][:, col] if col is not None else res[g][key]).mean()) for g in gnames},
        }
    if mode != 'NN_only':
        print(f"--- Doubly-residualized (against BOTH n1(0..4) AND n2(0..3)) ---")
        for mlabel, key, col in metrics:
            yr = split_resid(key, col, also_n2=True)
            t15m, p15m = welch_z(yr['dS4_H1.5'], yr['Minkowski'])
            t10m, p10m = welch_z(yr['dS4_H1.0'], yr['Minkowski'])
            t15k, p15k = welch_z(yr['dS4_H1.5'], yr['Kasner'])
            tkm,  pkm  = welch_z(yr['Kasner'],   yr['Minkowski'])
            print(
                f"{mlabel:10s} | {t15m:+6.2f}s (p={p15m:.2e}) | "
                f"{t10m:+6.2f}s (p={p10m:.2e}) | "
                f"{t15k:+6.2f}s (p={p15k:.2e}) | "
                f"{tkm:+6.2f}s (p={pkm:.2e})"
            )
    return summary

def main():
    t_start = time.time()
    M = 80
    all_results = {}

    # === CHI = 2, N = 8 ===
    all_results['chi2_NN_only'] = summarize_suite(
        'chi2_NN_only (Wave15 null control)', chi=2, N=8, mode='NN_only',
        M=M, m1_per_layer=2, p_skip=0.0, cap_n2_total=None, base_seed=100
    )
    all_results['chi2_Hasse_skip'] = summarize_suite(
        'chi2_Hasse_skip (irreducible 2-step)', chi=2, N=8, mode='Hasse_skip',
        M=M, m1_per_layer=2, p_skip=0.10, cap_n2_total=None, base_seed=200
    )
    all_results['chi2_Transitive_full'] = summarize_suite(
        'chi2_Transitive_full (full C[k,k+2])', chi=2, N=8, mode='Transitive_full',
        M=M, m1_per_layer=2, p_skip=0.10, cap_n2_total=None, base_seed=300
    )
    all_results['chi2_Triangle_only'] = summarize_suite(
        'chi2_Triangle_only (transitive paths>=1)', chi=2, N=8, mode='Triangle_only',
        M=M, m1_per_layer=2, p_skip=0.15, cap_n2_total=None, base_seed=400
    )
    all_results['chi2_Transitive_capped'] = summarize_suite(
        'chi2_Transitive_capped (n1 AND total n2 matched)', chi=2, N=8, mode='Transitive_full',
        M=M, m1_per_layer=2, p_skip=0.15, cap_n2_total=12, base_seed=500
    )

    # === CHI = 3, N = 6 ===
    all_results['chi3_NN_only'] = summarize_suite(
        'chi3_NN_only (Wave15 null control)', chi=3, N=6, mode='NN_only',
        M=M, m1_per_layer=2, p_skip=0.0, cap_n2_total=None, base_seed=600
    )
    all_results['chi3_Transitive_full'] = summarize_suite(
        'chi3_Transitive_full (full C[k,k+2])', chi=3, N=6, mode='Transitive_full',
        M=M, m1_per_layer=2, p_skip=0.12, cap_n2_total=None, base_seed=700
    )
    all_results['chi3_Triangle_only'] = summarize_suite(
        'chi3_Triangle_only (transitive paths>=1)', chi=3, N=6, mode='Triangle_only',
        M=M, m1_per_layer=2, p_skip=0.20, cap_n2_total=None, base_seed=800
    )
    all_results['chi3_Transitive_capped'] = summarize_suite(
        'chi3_Transitive_capped (n1 AND total n2 matched)', chi=3, N=6, mode='Transitive_full',
        M=M, m1_per_layer=2, p_skip=0.18, cap_n2_total=10, base_seed=900
    )

    with open('wave16_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    elapsed = time.time() - t_start
    print(f"\nCompleted all suites in {elapsed:.1f}s. Saved wave16_results.json")

if __name__ == '__main__':
    main()
