"""
Wave 15 Agent 9: Dynamical Lorentzian Causal-Set x Haar RTN Bridge 4
Calibrates spatial box sizes so that mean causal link count between
successive antichain layers is matched across:
  - Minkowski (H = 0)
  - de Sitter dS_4 (H = 1.0)
  - de Sitter dS_4 (H = 1.5)
  - Anisotropic Kasner (p = -1/3, 2/3, 2/3)
and runs exact Haar-random unitary circuit evolution for chi=2 (N=8)
and chi=3 (N=6).
"""

import json
import time
import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# 1. Causal-Set Layered Antichain Generator
# ---------------------------------------------------------------------------

def causal_links_between_layers(coords1, t1, coords2, t2, geom, H=0.0):
    """
    Return boolean adjacency matrix L[i, j] indicating whether event i at t1
    is causally connected to event j at t2 (t2 > t1).
    coords1, coords2: shape (N, 3) with (x, y, z).
    """
    dt = t2 - t1
    diff = coords1[:, None, :] - coords2[None, :, :]  # (N, N, 3)

    if geom == "minkowski":
        dist2 = np.sum(diff ** 2, axis=-1)
        return dist2 <= (dt ** 2)

    elif geom == "ds4":
        # Flat slicing ds^2 = -dt^2 + exp(2Ht) dx^2
        # Conformal time difference: int_{t1}^{t2} exp(-Ht) dt
        deta = (np.exp(-H * t1) - np.exp(-H * t2)) / H
        dist2 = np.sum(diff ** 2, axis=-1)
        return dist2 <= (deta ** 2)

    elif geom == "kasner":
        # Vacuum 4D Kasner: p = (-1/3, 2/3, 2/3)
        # Principal-axis exact conformal-like distances: int_{t1}^{t2} t^{-p_i} dt
        p = np.array([-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0])
        deta = (t2 ** (1.0 - p) - t1 ** (1.0 - p)) / (1.0 - p)  # shape (3,)
        scaled = diff / deta[None, None, :]
        return np.sum(scaled ** 2, axis=-1) <= 1.0

    else:
        raise ValueError(f"Unknown geometry: {geom}")


def sample_layered_causal_set(N, T, dt, box_L, geom, H=0.0, t0=0.5, rng=None):
    """
    Sample T+1 antichain layers of N events each in [-box_L/2, box_L/2]^3,
    sorted by primary coordinate x so spatial regions are contiguous.
    Returns times (T+1,), coords list, adj_list of length T (each N x N bool).
    """
    if rng is None:
        rng = np.random.default_rng()
    times = t0 + np.arange(T + 1) * dt
    coords = []
    for k in range(T + 1):
        c = rng.uniform(-box_L / 2.0, box_L / 2.0, size=(N, 3))
        # Sort by x-coordinate to preserve 1D projection locality
        order = np.argsort(c[:, 0])
        coords.append(c[order])

    adj_list = []
    for k in range(T):
        L = causal_links_between_layers(
            coords[k], times[k], coords[k + 1], times[k + 1], geom, H=H
        )
        adj_list.append(L)
    return times, coords, adj_list


def calibrate_box_L(N, T, dt, target_links, geom, H=0.0, t0=0.5, n_trials=40, seed=42):
    """
    Binary search on box_L so that expected total causal links across all T
    transitions matches target_links.
    """
    rng = np.random.default_rng(seed)
    lo, hi = 0.05, 8.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        totals = []
        for _ in range(n_trials):
            _, _, adj_list = sample_layered_causal_set(
                N, T, dt, mid, geom, H=H, t0=t0, rng=rng
            )
            totals.append(sum(int(L.sum()) for L in adj_list))
        mean_links = float(np.mean(totals))
        if mean_links > target_links:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 2. Haar-Random Unitaries & Fast Tensor-State Evolution
# ---------------------------------------------------------------------------

def haar_unitary(d, rng):
    """Sample a d x d Haar-random unitary via Mezzadri QR decomposition."""
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.abs(diag)
    return q * ph[None, :]


def apply_two_site_gate(psi_tensor, U, i, j):
    """
    Apply a (d^2, d^2) unitary gate U to sites (i, j) of a pure state tensor
    psi_tensor with shape (d, d, ..., d) (possibly with an extra leading R axis).
    When i == j (timelike self-link between layers), apply a 1-site unitary U
    of shape (d, d) to site i.
    """
    shape = psi_tensor.shape
    ndim = len(shape)
    d = shape[i]
    if i == j:
        rest = [k for k in range(ndim) if k != i]
        perm = [i] + rest
        tmp = np.transpose(psi_tensor, perm).reshape(d, -1)
        out = (U @ tmp).reshape([d] + [shape[k] for k in rest])
        inv_perm = np.argsort(perm)
        return np.transpose(out, inv_perm)
    rest = [k for k in range(ndim) if k != i and k != j]
    perm = [i, j] + rest
    tmp = np.transpose(psi_tensor, perm).reshape(d * d, -1)
    out = (U @ tmp).reshape([d, d] + [shape[k] for k in rest])
    inv_perm = np.argsort(perm)
    return np.transpose(out, inv_perm)


def von_neumann_entropy_bits(psi_tensor, subsystem):
    """
    Exact von Neumann entropy S(rho_subsystem) in bits (log2) from pure state
    tensor via SVD of bipartition matrix.
    """
    ndim = psi_tensor.ndim
    sub = list(subsystem)
    comp = [k for k in range(ndim) if k not in sub]
    if len(sub) == 0 or len(comp) == 0:
        return 0.0
    perm = sub + comp
    dim_sub = int(np.prod([psi_tensor.shape[k] for k in sub]))
    dim_comp = int(np.prod([psi_tensor.shape[k] for k in comp]))
    mat = np.transpose(psi_tensor, perm).reshape(dim_sub, dim_comp)
    s = np.linalg.svd(mat, compute_uv=False)
    p = s ** 2
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))


def mutual_information(psi_tensor, regA, regB):
    """I(A:B) = S(A) + S(B) - S(AB) in bits."""
    SA = von_neumann_entropy_bits(psi_tensor, regA)
    SB = von_neumann_entropy_bits(psi_tensor, regB)
    SAB = von_neumann_entropy_bits(psi_tensor, list(regA) + list(regB))
    return SA + SB - SAB


def tripartite_mutual_info(psi_tensor, regA, regB, regC):
    """I_3(A:B:C) = S_A + S_B + S_C - S_AB - S_BC - S_AC + S_ABC in bits."""
    SA = von_neumann_entropy_bits(psi_tensor, regA)
    SB = von_neumann_entropy_bits(psi_tensor, regB)
    SC = von_neumann_entropy_bits(psi_tensor, regC)
    SAB = von_neumann_entropy_bits(psi_tensor, list(regA) + list(regB))
    SBC = von_neumann_entropy_bits(psi_tensor, list(regB) + list(regC))
    SAC = von_neumann_entropy_bits(psi_tensor, list(regA) + list(regC))
    SABC = von_neumann_entropy_bits(
        psi_tensor, list(regA) + list(regB) + list(regC)
    )
    return SA + SB + SC - SAB - SBC - SAC + SABC


# ---------------------------------------------------------------------------
# 3. Exact Petz Recovery Map Fidelity (d_bulk = 2 and d_bulk = 3)
# ---------------------------------------------------------------------------

def matrix_inv_sqrt_psd(M, tol=1e-10):
    """Moore-Penrose inverse square root for Hermitian PSD matrix."""
    vals, vecs = np.linalg.eigh(M)
    inv_sqrt = np.where(vals > tol, 1.0 / np.sqrt(np.maximum(vals, tol)), 0.0)
    return (vecs * inv_sqrt[None, :]) @ vecs.conj().T


def petz_recovery_fidelity(psi_R_sys, keep_axes, d_bulk):
    """
    Given pure state tensor psi_R_sys of shape (d_bulk, chi, ..., chi) where
    axis 0 is the reference R maximally entangled with the injected bulk qudit,
    and keep_axes are the boundary axes retained (1-indexed in psi_R_sys),
    compute the exact entanglement fidelity of the Petz recovery map
    for reference state sigma = I / d_bulk:

      F_Petz = <Phi_RQ| (I_R x R_Petz)(rho_RA) |Phi_RQ>

    Using the Choi-Jamiolkowski representation of N(sigma) = Tr_E(V sigma V^dagger):
    Notice that psi_R_sys is literally (I_R x V)|Phi_RQ>, so
      rho_RA = Tr_E(|psi_R_sys><psi_R_sys|)
      rho_A  = Tr_R(rho_RA) = N(I/d_bulk)
    Let M = rho_A^{-1/2}.
    Then the Petz map applied to rho_RA gives:
      F_Petz = (1 / d_bulk) * Tr[ rho_RA (I_R x M) rho_RA (I_R x M) ] ...
    Wait—let's derive it cleanly with exact indices!
    Let rho_RA have shape (d_R, d_A, d_R, d_A) where rho_RA[r,a,r',a'] = <r,a|rho_RA|r',a'>.
    Then N(|q><q'|) = d_bulk * rho_RA[q, :, q', :] (since |Phi> = d^{-1/2} sum_q |q,q>).
    For sigma = I/d_bulk: N(sigma) = rho_A = sum_q rho_RA[q, :, q, :].
    The Petz map on any operator X_A is:
      R(X_A) = (1/d_bulk) * N^dagger( rho_A^{-1/2} X_A rho_A^{-1/2} )
    Its (q, q') matrix element is:
      <q| R(X_A) |q'> = (1/d_bulk) * Tr[ N(|q'><q|) rho_A^{-1/2} X_A rho_A^{-1/2} ]
                      = Tr[ rho_RA[q', :, q, :] M X_A M ]
    where M = rho_A^{-1/2}.
    Therefore, the fidelity <Phi_RQ| (I_R x R)(rho_RA) |Phi_RQ> is:
      F = (1/d_bulk) * sum_{r, q} <q| R( rho_RA[r, :, q, :] ) |r>
        = (1/d_bulk) * sum_{r, q} Tr[ rho_RA[r, :, q, :] M rho_RA[r, :, q, :]^T ... ]
    Even cleaner, using index contraction without guessing transposes:
      <q| R(X_A) |r> = Tr[ rho_RA[r, :, q, :] M X_A M ]
      and we take X_A = rho_RA[r, :, q, :]? Wait:
      <Phi_RQ| (I_R x R)(rho_RA) |Phi_RQ>
        = (1/d_bulk) sum_{r,q} <r,r| (I_R x R)( |r><q| x rho_RA[r, :, q, :] ) |q,q>
        = (1/d_bulk) sum_{r,q} <r| R( rho_RA[r, :, q, :] ) |q>.
      And <r| N^dagger(Y) |q> = Tr[ N(|q><r|) Y ] = d_bulk * Tr[ rho_RA[q, :, r, :] Y ].
      Wait: verify Hermiticity!
      If Y = rho_A^{-1/2} X_A rho_A^{-1/2} with X_A = rho_RA[r, :, q, :], then:
      <r| R(X_A) |q> = Tr[ rho_RA[q, :, r, :] M rho_RA[r, :, q, :] M ].
      Let A_{rq} = M^{1/2}? Even simpler: let B_{rq} = M @ rho_RA[r, :, q, :].
      Since rho_RA is Hermitian, rho_RA[q, :, r, :] = rho_RA[r, :, q, :]^dagger!
      So Tr[ rho_RA[q, :, r, :] M rho_RA[r, :, q, :] M ]
        = Tr[ rho_RA[r, :, q, :]^dagger M rho_RA[r, :, q, :] M ]
        = || M^{1/2} rho_RA[r, :, q, :] M^{1/2} ||_F^2 >= 0!
      That is manifestly real, non-negative, and exact!
      Let's double check on a noiseless channel (rho_RA = |Phi><Phi|):
      Then rho_RA[r,:,q,:] = (1/d) |r><q|, rho_A = (1/d) I_d, M = sqrt(d) I_d.
      Tr[ (1/d)|q><r| sqrt(d) (1/d)|r><q| sqrt(d) ] = 1/d.
      Sum over r,q (d^2 terms) divided by d = (d^2 * (1/d)) / d = 1.0! EXACT!
      Double check on a completely depolarizing channel (rho_RA = (I/d) x (I/d_A)):
      rho_RA[r,:,q,:] = delta_{rq} (1/d) (I/d_A), rho_A = I/d_A, M = sqrt(d_A) I.
      Only r=q terms survive (d terms): Tr[ (1/d^2) d_A I/d_A^2 ] = 1/(d^2).
      Sum over d terms divided by d = 1/d^2! EXACT (equals <Phi|I/d^2|Phi> = 1/d^2)!
    """
    ndim = psi_R_sys.ndim
    keep = list(keep_axes)
    erase = [k for k in range(1, ndim) if k not in keep]
    perm = [0] + keep + erase
    dA = int(np.prod([psi_R_sys.shape[k] for k in keep]))
    dE = int(np.prod([psi_R_sys.shape[k] for k in erase])) if erase else 1

    # psi_mat shape: (d_bulk * dA, dE)
    psi_mat = np.transpose(psi_R_sys, perm).reshape(d_bulk * dA, dE)
    rho_RA = (psi_mat @ psi_mat.conj().T).reshape(d_bulk, dA, d_bulk, dA)

    # rho_A = Tr_R(rho_RA)
    rho_A = np.einsum("rarb->ab", rho_RA)
    # Build M = rho_A^{-1/2}
    vals, vecs = np.linalg.eigh(rho_A)
    tol = 1e-10
    inv_sqrt = np.where(vals > tol, 1.0 / np.sqrt(np.maximum(vals, tol)), 0.0)
    M = (vecs * inv_sqrt[None, :]) @ vecs.conj().T

    # Compute (1/d_bulk) * sum_{r,q} Tr( rho_RA[q,:,r,:] M rho_RA[r,:,q,:] M )
    F_val = 0.0
    for r in range(d_bulk):
        for q in range(d_bulk):
            X = rho_RA[r, :, q, :]  # (dA, dA)
            MX = M @ X
            F_val += np.real(np.trace(X.conj().T @ MX @ M))
    return float(F_val / d_bulk)


# ---------------------------------------------------------------------------
# 4. Run Ensemble for a Single (chi, N, T, geometry)
# ---------------------------------------------------------------------------

def run_single_realization(N, T, dt, box_L, chi, geom, H, t0, rng):
    times, coords, adj_list = sample_layered_causal_set(
        N, T, dt, box_L, geom, H=H, t0=t0, rng=rng
    )
    layer_links = [int(L.sum()) for L in adj_list]
    total_links = sum(layer_links)

    # Mean spatial span of causal links per layer (physical diagnostic)
    layer_dx = []
    for k, L in enumerate(adj_list):
        ii, jj = np.where(L)
        if len(ii) > 0:
            dx = np.abs(coords[k][ii, 0] - coords[k + 1][jj, 0])
            layer_dx.append(float(np.mean(dx)))
        else:
            layer_dx.append(0.0)

    # Pre-sample Haar unitaries for every causal link so all probes share the
    # same Lorentzian random circuit realization!
    layer_gates = []
    for k, L in enumerate(adj_list):
        ii, jj = np.where(L)
        edges = list(zip(ii.tolist(), jj.tolist()))
        rng.shuffle(edges)
        gates = [
            (i, j, haar_unitary(chi, rng) if i == j else haar_unitary(chi * chi, rng))
            for (i, j) in edges
        ]
        layer_gates.append(gates)

    # --- (a1) Half-chain entanglement velocity from product state |0>^N ---
    psi = np.zeros((chi,) * N, dtype=np.complex128)
    psi[(0,) * N] = 1.0
    half = N // 2
    S_half = [0.0]
    for k in range(T):
        for (i, j, U) in layer_gates[k]:
            psi = apply_two_site_gate(psi, U, i, j)
        S_half.append(von_neumann_entropy_bits(psi, range(half)))

    # --- (a2) Light-cone spread: entangle ref R with site 0 at t=0 ---
    psi_lc = np.zeros((chi,) * (N + 1), dtype=np.complex128)
    for a in range(chi):
        idx = [0] * (N + 1)
        idx[0] = a
        idx[1] = a  # site 0 is axis 1
        psi_lc[tuple(idx)] = 1.0 / np.sqrt(chi)

    lc_spread = [0.0]
    for k in range(T):
        for (i, j, U) in layer_gates[k]:
            psi_lc = apply_two_site_gate(psi_lc, U, i + 1, j + 1)
        # Mutual information I(R : site j) for j = 0..N-1
        mis = np.array([mutual_information(psi_lc, [0], [j + 1]) for j in range(N)])
        tot_mi = np.sum(mis)
        if tot_mi > 1e-12:
            dists = np.abs(np.arange(N) - 0.0)
            lc_spread.append(float(np.sum(mis * dists) / tot_mi))
        else:
            lc_spread.append(0.0)

    # --- (b) Tripartite mutual information I_3(A:B:C; t) ---
    # Partition N sites into 4 regions A, B, C, D (non-empty D for nontrivial I_3)
    if N == 8:
        regA, regB, regC = [0, 1], [2, 3], [4, 5]
    elif N == 6:
        regA, regB, regC = [0], [1, 2], [3]
    else:
        raise ValueError(f"Unsupported N={N}")

    # Start from initial local Bell pairs across A-D to have rich correlations
    # OR pure product state (0->entangles via gates, so I_3 starts at 0 and goes negative!)
    # Actually starting from |0>^N gives I_3(0)=0 and tracks pure scrambling onset!
    psi_i3 = np.zeros((chi,) * N, dtype=np.complex128)
    psi_i3[(0,) * N] = 1.0
    I3_traj = [0.0]
    for k in range(T):
        for (i, j, U) in layer_gates[k]:
            psi_i3 = apply_two_site_gate(psi_i3, U, i, j)
        I3_traj.append(tripartite_mutual_info(psi_i3, regA, regB, regC))

    # --- (c) Petz recovery fidelity for d_bulk = 2 and d_bulk = 3 ---
    # Early injection: t_inj = 0; Late injection: t_inj = T // 2
    # Keep region A = first N - 2 sites (2-site erasure on boundary)
    keep_axes = list(range(1, N - 1))  # 1-indexed (axis 0 is ref R), keeps N-2 sites
    t_late = T // 2
    petz_results = {}

    for label, d_bulk in [("d2", 2), ("d3", 3)]:
        if d_bulk <= chi:
            # Direct single-site bulk injection at site center = N // 2
            inj_sites = [N // 2]
            for inj_name, t_inj in [("early", 0), ("late", t_late)]:
                psi_p = np.zeros((d_bulk,) + (chi,) * N, dtype=np.complex128)
                for a in range(d_bulk):
                    idx = [0] * (N + 1)
                    idx[0] = a
                    idx[1 + inj_sites[0]] = a
                    psi_p[tuple(idx)] = 1.0 / np.sqrt(d_bulk)
                traj = [None] * t_inj
                traj.append(petz_recovery_fidelity(psi_p, keep_axes, d_bulk))
                for k in range(t_inj, T):
                    for (i, j, U) in layer_gates[k]:
                        psi_p = apply_two_site_gate(psi_p, U, i + 1, j + 1)
                    traj.append(petz_recovery_fidelity(psi_p, keep_axes, d_bulk))
                petz_results[f"{label}_{inj_name}"] = traj
        else:
            # d_bulk=3 on chi=2 qubits: encode qutrit in 2-qubit subspace (sites N//2-1, N//2)
            s1, s2 = N // 2 - 1, N // 2
            basis = [(0, 0), (0, 1), (1, 0)]
            for inj_name, t_inj in [("early", 0), ("late", t_late)]:
                psi_p = np.zeros((d_bulk,) + (chi,) * N, dtype=np.complex128)
                for a, (b1, b2) in enumerate(basis):
                    idx = [0] * (N + 1)
                    idx[0] = a
                    idx[1 + s1] = b1
                    idx[1 + s2] = b2
                    psi_p[tuple(idx)] = 1.0 / np.sqrt(d_bulk)
                traj = [None] * t_inj
                traj.append(petz_recovery_fidelity(psi_p, keep_axes, d_bulk))
                for k in range(t_inj, T):
                    for (i, j, U) in layer_gates[k]:
                        psi_p = apply_two_site_gate(psi_p, U, i + 1, j + 1)
                    traj.append(petz_recovery_fidelity(psi_p, keep_axes, d_bulk))
                petz_results[f"{label}_{inj_name}"] = traj

    return {
        "total_links": total_links,
        "layer_links": layer_links,
        "layer_dx": layer_dx,
        "S_half": S_half,
        "lc_spread": lc_spread,
        "I3": I3_traj,
        "petz": petz_results,
    }


def residualize(y, x):
    """Return OLS residuals of y regressed on x (with intercept)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if np.std(x) < 1e-12:
        return y - np.mean(y)
    slope, intercept = np.polyfit(x, y, 1)
    return y - (intercept + slope * x)


def summarize_metrics(records, chi, dt, T):
    """Extract scalar dynamical observables per realization."""
    max_S = (N := (len(records[0]["S_half"]) and 8 if chi == 2 else 6)) // 2 * np.log2(chi)
    out = []
    for r in records:
        Sh = np.array(r["S_half"], dtype=float)
        lc = np.array(r["lc_spread"], dtype=float)
        i3 = np.array(r["I3"], dtype=float)

        # Effective entanglement velocity: early growth slope (t=0..2) normalized by log2(chi)
        v_E_early = (Sh[2] - Sh[0]) / (2.0 * dt * np.log2(chi))
        # Mid-window growth slope (t=0..4)
        v_E_mid = (Sh[min(4, T)] - Sh[0]) / (min(4, T) * dt * np.log2(chi))
        # Light-cone spread velocity (slope over t=0..3)
        v_LC = (lc[min(3, T)] - lc[0]) / (min(3, T) * dt)
        # Final entanglement entropy
        S_final = Sh[-1]

        # Onset of holographic monogamy (first layer with I_3 < -1e-4)
        neg_idx = np.where(i3 < -1e-4)[0]
        t_mono = float(neg_idx[0] * dt) if len(neg_idx) > 0 else float((T + 1) * dt)
        i3_min = float(np.min(i3))
        i3_mid = float(i3[min(3, T)])
        i3_final = float(i3[-1])
        # Scrambling rate: max negative drop per unit time across consecutive steps
        di3 = np.diff(i3) / dt
        scram_rate = float(-np.min(di3))

        # Early-vs-late layer link ratio (captures expanding dS_4 horizon contraction!)
        ll = np.array(r["layer_links"], dtype=float)
        link_ratio = float(np.mean(ll[: T // 2]) / (np.mean(ll[T // 2 :]) + 1e-9))

        row = {
            "total_links": float(r["total_links"]),
            "link_ratio": link_ratio,
            "v_E_early": float(v_E_early),
            "v_E_mid": float(v_E_mid),
            "v_LC": float(v_LC),
            "S_final": float(S_final),
            "t_mono": t_mono,
            "I3_mid": i3_mid,
            "I3_min": i3_min,
            "I3_final": i3_final,
            "scram_rate": scram_rate,
            "F_d2_early_end": float(r["petz"]["d2_early"][-1]),
            "F_d2_late_end": float(r["petz"]["d2_late"][-1]),
            "F_d3_early_end": float(r["petz"]["d3_early"][-1]),
            "F_d3_late_end": float(r["petz"]["d3_late"][-1]),
        }
        out.append(row)
    return out


def run_suite(chi, N, T, dt, target_links, n_ens, t0=0.5, seed=2026):
    geoms = [
        ("Minkowski", "minkowski", 0.0),
        ("dS4_H1.0", "ds4", 1.0),
        ("dS4_H1.5", "ds4", 1.5),
        ("Kasner", "kasner", 0.0),
    ]
    print(f"\n=== Running chi={chi}, N={N}, T={T}, dt={dt}, target_links={target_links}, n_ens={n_ens} ===")
    t_start = time.time()
    all_raw = {}
    all_rows = {}
    boxes = {}

    for g_idx, (label, geom, H) in enumerate(geoms):
        box_L = calibrate_box_L(
            N, T, dt, target_links, geom, H=H, t0=t0, n_trials=40, seed=seed + g_idx * 100
        )
        boxes[label] = box_L
        rng = np.random.default_rng(seed + 1000 + g_idx * 1000)
        recs = []
        for m in range(n_ens):
            recs.append(run_single_realization(N, T, dt, box_L, chi, geom, H, t0, rng))
        all_raw[label] = recs
        all_rows[label] = summarize_metrics(recs, chi, dt, T)
        mean_l = np.mean([r["total_links"] for r in recs])
        std_l = np.std([r["total_links"] for r in recs])
        print(f"  {label:10s}: box_L={box_L:.4f}, links={mean_l:.2f}+/-{std_l:.2f}")

    elapsed = time.time() - t_start
    print(f"  Completed in {elapsed:.1f}s")

    # Compute link-residualized pairwise t-tests and Hubble monotonicity
    metrics = [
        "v_E_early", "v_E_mid", "v_LC", "S_final",
        "t_mono", "I3_mid", "I3_min", "I3_final", "scram_rate",
        "F_d2_early_end", "F_d2_late_end", "F_d3_early_end", "F_d3_late_end",
        "link_ratio",
    ]
    pooled_links = []
    pooled_labels = []
    for label, _, _ in geoms:
        for row in all_rows[label]:
            pooled_links.append(row["total_links"])
            pooled_labels.append(label)
    pooled_links = np.array(pooled_links)
    pooled_labels = np.array(pooled_labels)

    stats_summary = {}
    pairs = [
        ("Minkowski", "dS4_H1.0"),
        ("Minkowski", "dS4_H1.5"),
        ("dS4_H1.0", "dS4_H1.5"),
        ("Minkowski", "Kasner"),
        ("dS4_H1.0", "Kasner"),
        ("dS4_H1.5", "Kasner"),
    ]
    for met in metrics:
        y = np.array([row[met] for label, _, _ in geoms for row in all_rows[label]])
        y_res = residualize(y, pooled_links)
        pair_res = {}
        for g1, g2 in pairs:
            v1 = y_res[pooled_labels == g1]
            v2 = y_res[pooled_labels == g2]
            t_stat, p_val = stats.ttest_ind(v1, v2, equal_var=False)
            pair_res[f"{g1}_vs_{g2}"] = {
                "diff": float(np.mean(v1) - np.mean(v2)),
                "t": float(t_stat),
                "p": float(p_val),
            }
        # Hubble monotonicity across H in {0, 1.0, 1.5}
        h_mask = np.isin(pooled_labels, ["Minkowski", "dS4_H1.0", "dS4_H1.5"])
        H_vals = np.where(
            pooled_labels[h_mask] == "Minkowski", 0.0,
            np.where(pooled_labels[h_mask] == "dS4_H1.0", 1.0, 1.5),
        )
        rho_s, p_rho = stats.spearmanr(H_vals, y_res[h_mask])
        r_p, p_r = stats.pearsonr(H_vals, y_res[h_mask])
        stats_summary[met] = {
            "pairs": pair_res,
            "spearman_H": float(rho_s),
            "spearman_p": float(p_rho),
            "pearson_H": float(r_p),
            "pearson_p": float(p_r),
        }

    # Layer-averaged trajectories for plotting/tables
    trajectories = {}
    for label, _, _ in geoms:
        recs = all_raw[label]
        trajectories[label] = {
            "layer_links_mean": np.mean([r["layer_links"] for r in recs], axis=0).tolist(),
            "layer_dx_mean": np.mean([r["layer_dx"] for r in recs], axis=0).tolist(),
            "S_half_mean": np.mean([r["S_half"] for r in recs], axis=0).tolist(),
            "S_half_std": np.std([r["S_half"] for r in recs], axis=0).tolist(),
            "lc_spread_mean": np.mean([r["lc_spread"] for r in recs], axis=0).tolist(),
            "I3_mean": np.mean([r["I3"] for r in recs], axis=0).tolist(),
            "I3_std": np.std([r["I3"] for r in recs], axis=0).tolist(),
            "petz_mean": {
                k: [
                    float(np.mean([r["petz"][k][t] for r in recs]))
                    if recs[0]["petz"][k][t] is not None else None
                    for t in range(T + 1)
                ]
                for k in recs[0]["petz"].keys()
            },
        }

    # Mean & SD of scalar metrics per geometry
    means_table = {}
    for label, _, _ in geoms:
        means_table[label] = {
            met: {
                "mean": float(np.mean([r[met] for r in all_rows[label]])),
                "std": float(np.std([r[met] for r in all_rows[label]])),
            }
            for met in ["total_links"] + metrics
        }

    return {
        "config": {"chi": chi, "N": N, "T": T, "dt": dt, "t0": t0, "target_links": target_links, "n_ens": n_ens},
        "boxes": boxes,
        "means": means_table,
        "trajectories": trajectories,
        "stats": stats_summary,
    }


def main():
    results = {}
    # chi = 2, N = 8 qubits, T = 6 layers (dt = 0.25 -> t in [0.5, 2.0])
    # target total causal links ~ 24 across 6 transitions (~4.0 links/layer)
    results["chi2_N8"] = run_suite(
        chi=2, N=8, T=6, dt=0.25, target_links=24.0, n_ens=80, t0=0.5, seed=2026
    )
    # chi = 3, N = 6 qutrits, T = 6 layers (dt = 0.25 -> t in [0.5, 2.0])
    # target total causal links ~ 20 across 6 transitions (~3.33 links/layer)
    results["chi3_N6"] = run_suite(
        chi=3, N=6, T=6, dt=0.25, target_links=20.0, n_ens=60, t0=0.5, seed=3026
    )

    out_path = "/working_dir/c_07847170e527ffbe/wave15_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
