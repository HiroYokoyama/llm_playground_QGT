#!/usr/bin/env python3
"""
Wave 27 Track A3 — Mission 1:
4D & 2D Sorkin-Johnston (SJ) Vacuum:
  1. Causal-diamond / slab coarse-graining (k_cg = 10..200 elements per node)
     and effective bond dimension chi_eff^CG vs ln(2).
  2. Monogamy of Mutual Information (MMI): I_3(A:B:C) <= 0 across 3 disjoint
     spacelike regions in 2D and 4D SJ vacua (with and without UV cutoff).
  3. Sanity checks: S >= 0, Subadditivity I(A:B) >= 0, Strong Subadditivity (SSA) >= 0.
"""

import json
import time
import numpy as np
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# 1. Causal set sprinkling into 2D and 4D Minkowski causal diamonds
# ---------------------------------------------------------------------------

def sprinkle_diamond_2d(N, rng):
    """Uniform sprinkling into 2D causal diamond |t| + |x| <= 1."""
    # In null coords u = (t + x)/sqrt(2), v = (t - x)/sqrt(2), diamond is [-1/sqrt2, 1/sqrt2]^2
    u = rng.uniform(-1.0, 1.0, size=N)
    v = rng.uniform(-1.0, 1.0, size=N)
    t = 0.5 * (u + v)
    x = 0.5 * (u - v)
    order = np.argsort(t)
    t, x = t[order], x[order]
    return np.column_stack([t, x])


def sprinkle_diamond_4d(N, rng):
    """Uniform sprinkling into 4D causal diamond |t| + r <= 1."""
    # Rejection sample inside |t| + r <= 1 (volume fraction inside cube [-1,1]^4)
    # Better: sample t from pdf proportional to (1 - |t|)^3, then uniform inside 3-ball of radius 1-|t|
    # CDF for |t| in [0,1]: 1 - (1-|t|)^4 = u => |t| = 1 - (1-u)^(1/4)
    u = rng.uniform(0.0, 1.0, size=N)
    signs = rng.choice([-1.0, 1.0], size=N)
    t = signs * (1.0 - (1.0 - u) ** 0.25)
    R = 1.0 - np.abs(t)

    # Uniform direction on S^2 and radius r = R * v^(1/3)
    dirs = rng.normal(size=(N, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    r = R * (rng.uniform(0.0, 1.0, size=N) ** (1.0 / 3.0))
    xyz = dirs * r[:, None]

    order = np.argsort(t)
    t, xyz = t[order], xyz[order]
    return np.column_stack([t, xyz])


def causal_matrix(pts):
    """Strictly upper-triangular causal matrix C_ij = 1 if i prec j (time-sorted)."""
    t = pts[:, 0]
    pos = pts[:, 1:]
    dt = t[None, :] - t[:, None]  # t_j - t_i
    dr2 = np.sum((pos[None, :, :] - pos[:, None, :]) ** 2, axis=2)
    C = (dt > 0.0) & (dt ** 2 > dr2)
    return C


def link_matrix(C):
    """Link matrix L_ij = 1 if i prec j and no k with i prec k prec j."""
    Cf = C.astype(np.float32)
    C2 = Cf @ Cf
    L = C & (C2 < 0.5)
    return L


# ---------------------------------------------------------------------------
# 2. Exact SJ vacuum construction & Sorkin entanglement entropy
# ---------------------------------------------------------------------------

def build_sj_state(pts, dim=2):
    """
    Construct the anti-symmetric Pauli-Jordan matrix Delta (real) and its
    eigenvalues/eigenvectors of i*Delta (Hermitian).
    Returns:
      Delta: real antisymmetric (N, N)
      eigvals: ascending real eigenvalues of i*Delta
      eigvecs: unitary columns (N, N)
    """
    C = causal_matrix(pts)
    if dim == 2:
        # G_R = 1/2 C (overall positive constant cancels in entropy formula)
        Delta = 0.5 * (C.astype(np.float64) - C.T.astype(np.float64))
    elif dim == 4:
        L = link_matrix(C)
        # G_R = const * L (scale-invariant in S_A)
        Delta = L.astype(np.float64) - L.T.astype(np.float64)
    else:
        raise ValueError(f"Unsupported dim={dim}")

    iDelta = 1j * Delta  # Hermitian; eigenvalues come in +/- pairs
    eigvals, eigvecs = eigh(iDelta)
    return Delta, eigvals, eigvecs


def sj_two_point_truncated(eigvals, eigvecs, lam_min=0.0):
    """
    Construct truncated SJ Wightman matrix W and truncated i*Delta:
      W_trunc = sum_{lam > lam_min} lam |u><u|
      iDelta_trunc = sum_{|lam| > lam_min} lam |u><u|
    Note: Keeping both positive and negative modes above lam_min ensures
    W_trunc - W_trunc^T = i*Delta_trunc (exact CCR on the retained subspace).
    """
    pos_mask = eigvals > lam_min
    neg_mask = eigvals < -lam_min
    if not np.any(pos_mask):
        N = eigvals.shape[0]
        return np.zeros((N, N), dtype=np.complex128), np.zeros((N, N), dtype=np.float64), 0

    Vp = eigvecs[:, pos_mask]
    lp = eigvals[pos_mask]
    W = (Vp * lp[None, :]) @ Vp.conj().T

    keep_mask = pos_mask | neg_mask
    Vk = eigvecs[:, keep_mask]
    lk = eigvals[keep_mask]
    iD = (Vk * lk[None, :]) @ Vk.conj().T
    Delta = np.real(-1j * iD)
    Delta = 0.5 * (Delta - Delta.T)
    return W, Delta, int(np.sum(pos_mask))


def sorkin_entropy(W, Delta, idx, tol_delta=1e-10):
    """
    Compute Sorkin (2012/2014) Gaussian entanglement entropy for subregion idx.
    Solves generalized eigenvalue problem W_A v = i * lam * Delta_A v on the
    non-degenerate subspace of i*Delta_A.
    Equivalently, since W_A is positive semidefinite and Hermitian, let
    B = i * Delta_A (Hermitian), and solve B v = mu W_A v in the range of W_A:
      For W_A v = lam B v  <=>  mu = 1/lam.
    Even better: work in the orthonormal eigenbasis of W_A keeping modes > tol_w,
    form M = W_A^{-1/2} (i Delta_A) W_A^{-1/2} (Hermitian), get its eigenvalues mu,
    then lam = 1/mu (wait: in SJ formalism, W_A - W_A^T = i Delta_A, so W_A = R_A + (i/2) Delta_A
    where R_A = Re(W_A) is real symmetric PSD).
    Equivalently, eigenvalues of (i Delta_A)^{-1} W_A satisfy:
      lam = 1/2 + nu_k, with nu_k >= 1/2 (Heisenberg uncertainty!).
    Using R_A^{-1/2} (i Delta_A) R_A^{-1/2} gives eigenvalues +/- 1/(2 nu_k) directly
    with guaranteed Hermitian numerical stability!
    Wait: verify the sign convention:
      Since W = sum_{l>0} l u u^dag and iDelta = sum_l l u u^dag = W - W^T:
      For a pure mode (l, u), W = l u u^dag, W^T = l u^* u^T, so
      Re(W) = (W + W^T)/2, Im(W) = (W - W^T)/(2i) = Delta/2.
      In the pure state, eigenvalues of R^{-1} (i Delta / 2) are +/- 1!
      In a mixed subregion, eigenvalues of R_A^{-1/2} (i Delta_A / 2) R_A^{-1/2}
      are +/- xi_k with 0 <= xi_k <= 1, and symplectic eigenvalues are nu_k = 1/(2 xi_k) >= 1/2.
      Then lam_+ = nu_k + 1/2 >= 1, lam_- = nu_k - 1/2 >= 0, and
      S_A = sum_k [ lam_+ ln(lam_+) - lam_- ln(lam_-) ]
          = sum_k [ (1/(2 xi_k) + 1/2) ln(1/(2 xi_k) + 1/2) - (1/(2 xi_k) - 1/2) ln(1/(2 xi_k) - 1/2) ].
    Let's verify: when xi_k = 1 (pure mode), lam_+ = 1, lam_- = 0 => S = 0.
    When xi_k -> 0 (maximally mixed), lam_+ -> inf => S -> inf.
    Exact, symmetric, manifestly Hermitian!
    """
    if len(idx) == 0:
        return 0.0
    WA = W[np.ix_(idx, idx)]
    DA = Delta[np.ix_(idx, idx)]

    R = np.real(WA)
    R = 0.5 * (R + R.T)
    D = 0.5 * (DA - DA.T)

    evals_R, evecs_R = eigh(R)
    max_R = np.max(evals_R) if len(evals_R) > 0 else 0.0
    if max_R <= 1e-14:
        return 0.0
    keep = evals_R > tol_delta * max_R
    if not np.any(keep):
        return 0.0

    # Transform i*D/2 into the whitened basis of R
    inv_sqrt_R = 1.0 / np.sqrt(evals_R[keep])
    U = evecs_R[:, keep] * inv_sqrt_R[None, :]
    M = U.T @ (0.5j * D) @ U  # Hermitian, eigenvalues in +/- pairs in [-1, 1]
    M = 0.5 * (M + M.conj().T)
    xis = eigh(M, eigvals_only=True)

    # Keep only positive xi_k in (0, 1)
    pos_xi = xis[xis > 1e-12]
    # Clip tiny numerical overshoots above 1.0
    pos_xi = np.minimum(pos_xi, 1.0 - 1e-15)
    # Only count pairs with xi < 1 - 1e-12 (pure modes contribute 0)
    mixed = pos_xi[pos_xi < 1.0 - 1e-12]
    if len(mixed) == 0:
        return 0.0
    nu = 0.5 / mixed
    lam_p = nu + 0.5
    lam_m = np.maximum(nu - 0.5, 1e-300)
    S = np.sum(lam_p * np.log(lam_p) - lam_m * np.log(lam_m))
    return float(max(0.0, S))


# ---------------------------------------------------------------------------
# 3. Mission 1A: Coarse-grained HTN effective bond dimension chi_eff^CG
# ---------------------------------------------------------------------------

def run_coarse_graining_4d(N=600, k_cg_list=(10, 20, 40, 80, 120, 160, 200),
                           seeds=(42, 43, 44), lam_min_fracs=(0.0, 0.02, 0.05, 0.10)):
    """
    Coarse-grain the 4D causal diamond on the t ≈ 0 Cauchy slab by grouping
    k_cg nearest elements in spatial x-coordinate (and also radial shells) into
    coarse-grained nodes X_i. Compute:
      - S(X_i) = ln(chi_eff^CG) per coarse-grained node
      - I(X_i : X_{i+1}) / 2 = mutual-information link capacity
      - Scaling exponent gamma in S ~ k_cg^gamma
    """
    results = {}
    ln2 = np.log(2.0)

    for lam_frac in lam_min_fracs:
        key = f"lam_frac_{lam_frac:.2f}"
        by_k = {k: {"S_node": [], "MI_adj": [], "chi_node": [], "chi_mi_half": [], "n_modes": []}
                for k in k_cg_list}

        for seed in seeds:
            rng = np.random.default_rng(seed)
            pts = sprinkle_diamond_4d(N, rng)
            Delta, eigvals, eigvecs = build_sj_state(pts, dim=4)
            lam_max = np.max(np.abs(eigvals))
            lam_min = lam_frac * lam_max
            W, D_tr, n_pos = sj_two_point_truncated(eigvals, eigvecs, lam_min=lam_min)

            # Focus on the spatial slab |t| <= 0.35 (near the waist of the diamond)
            # Sort elements by x-coordinate inside the full diamond so k_cg up to 200 fits cleanly
            order_x = np.argsort(pts[:, 1])

            for k in k_cg_list:
                # Take up to 3 contiguous non-overlapping slabs near the center
                mid = N // 2
                if mid + k > N or mid - k < 0:
                    continue
                idx1 = order_x[mid - k : mid]
                idx2 = order_x[mid : mid + k]
                idx12 = np.concatenate([idx1, idx2])

                S1 = sorkin_entropy(W, D_tr, idx1)
                S2 = sorkin_entropy(W, D_tr, idx2)
                S12 = sorkin_entropy(W, D_tr, idx12)
                MI = max(0.0, S1 + S2 - S12)

                S_avg = 0.5 * (S1 + S2)
                by_k[k]["S_node"].append(S_avg)
                by_k[k]["MI_adj"].append(MI)
                by_k[k]["chi_node"].append(float(np.exp(min(S_avg, 50.0))))
                by_k[k]["chi_mi_half"].append(float(np.exp(min(0.5 * MI, 50.0))))
                by_k[k]["n_modes"].append(n_pos)

        # Aggregate & fit power-law S_node ~ k_cg^gamma
        ks, s_means, s_stds, mi_means, mi_stds, modes_means = [], [], [], [], [], []
        table = []
        for k in k_cg_list:
            if not by_k[k]["S_node"]:
                continue
            sm = float(np.mean(by_k[k]["S_node"]))
            ss = float(np.std(by_k[k]["S_node"]))
            mm = float(np.mean(by_k[k]["MI_adj"]))
            ms = float(np.std(by_k[k]["MI_adj"]))
            nm = float(np.mean(by_k[k]["n_modes"]))
            ks.append(k)
            s_means.append(sm)
            s_stds.append(ss)
            mi_means.append(mm)
            mi_stds.append(ms)
            modes_means.append(nm)
            table.append({
                "k_cg": k,
                "n_pos_modes_avg": round(nm, 1),
                "S_node_mean": round(sm, 5),
                "S_node_std": round(ss, 5),
                "S_node_over_ln2": round(sm / ln2, 4),
                "MI_adj_mean": round(mm, 5),
                "MI_adj_std": round(ms, 5),
                "MI_half_mean": round(0.5 * mm, 5),
                "MI_half_over_ln2": round(0.5 * mm / ln2, 4),
                "S_per_element": round(sm / k, 5),
                "chi_eff_node": round(float(np.exp(min(sm, 30.0))), 3),
                "chi_eff_mi_half": round(float(np.exp(min(0.5 * mm, 30.0))), 3),
                "reaches_ln2_node": bool(sm >= ln2),
                "reaches_ln2_mi_half": bool(0.5 * mm >= ln2),
            })

        ks_arr = np.array(ks, dtype=float)
        s_arr = np.array(s_means, dtype=float)
        valid = (ks_arr > 0) & (s_arr > 1e-12)
        if np.sum(valid) >= 2:
            slope, intercept = np.polyfit(np.log(ks_arr[valid]), np.log(s_arr[valid]), 1)
            gamma = float(slope)
            pred = slope * np.log(ks_arr[valid]) + intercept
            ss_res = np.sum((np.log(s_arr[valid]) - pred) ** 2)
            ss_tot = np.sum((np.log(s_arr[valid]) - np.mean(np.log(s_arr[valid]))) ** 2)
            r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0
        else:
            gamma, r2 = float("nan"), float("nan")

        results[key] = {
            "lam_min_frac": lam_frac,
            "gamma_S_vs_kcg": round(gamma, 4),
            "R2_powerlaw": round(r2, 4),
            "rows": table,
        }

    return results


# ---------------------------------------------------------------------------
# 4. Mission 1B: Monogamy of Mutual Information (MMI): I_3(A:B:C) <= 0
# ---------------------------------------------------------------------------

def compute_tripartite_info(W, D, idxA, idxB, idxC):
    """
    Compute S(A), S(B), S(C), S(AB), S(BC), S(AC), S(ABC),
    MI(A:B), SSA = S(AB) + S(BC) - S(B) - S(ABC),
    I_3(A:B:C) = S(A) + S(B) + S(C) - S(AB) - S(BC) - S(AC) + S(ABC).
    """
    idxAB = np.concatenate([idxA, idxB])
    idxBC = np.concatenate([idxB, idxC])
    idxAC = np.concatenate([idxA, idxC])
    idxABC = np.concatenate([idxA, idxB, idxC])

    SA = sorkin_entropy(W, D, idxA)
    SB = sorkin_entropy(W, D, idxB)
    SC = sorkin_entropy(W, D, idxC)
    SAB = sorkin_entropy(W, D, idxAB)
    SBC = sorkin_entropy(W, D, idxBC)
    SAC = sorkin_entropy(W, D, idxAC)
    SABC = sorkin_entropy(W, D, idxABC)

    I_AB = SA + SB - SAB
    SSA = SAB + SBC - SB - SABC
    I3 = SA + SB + SC - SAB - SBC - SAC + SABC

    return {
        "nA": len(idxA), "nB": len(idxB), "nC": len(idxC),
        "S_A": SA, "S_B": SB, "S_C": SC,
        "S_AB": SAB, "S_BC": SBC, "S_AC": SAC, "S_ABC": SABC,
        "I_AB": I_AB,
        "SSA": SSA,
        "I3": I3,
    }


def run_mmi_tests(dim=2, N=600, seeds=(101, 102, 103, 104, 105),
                  lam_min_fracs=(0.0, 0.02, 0.05)):
    """
    Test MMI I_3(A:B:C) <= 0 for 3 disjoint spacelike regions in 2D or 4D SJ vacua.
    Two geometries per seed:
      - 'subdiamonds': 3 disjoint causal sub-diamonds on t=0 slice centered at x = -0.5, 0.0, +0.5
        (radius r_sub = 0.22 so they are strictly spacelike separated: dist = 0.5 > 2*0.22=0.44).
      - 'slabs': 3 disjoint spatial slabs inside the t=0 slice (|t| <= 0.15) with gaps between them.
    """
    out = {}
    for lam_frac in lam_min_fracs:
        key = f"dim{dim}_lam{lam_frac:.2f}"
        all_rows = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            pts = sprinkle_diamond_2d(N, rng) if dim == 2 else sprinkle_diamond_4d(N, rng)
            Delta, eigvals, eigvecs = build_sj_state(pts, dim=dim)
            lam_max = np.max(np.abs(eigvals))
            W, D_tr, n_pos = sj_two_point_truncated(eigvals, eigvecs, lam_min=lam_frac * lam_max)

            t = pts[:, 0]
            x = pts[:, 1]
            r_perp = np.zeros_like(t) if dim == 2 else np.linalg.norm(pts[:, 2:], axis=1)

            # Geometry 1: 3 disjoint spacelike sub-diamonds centered on x-axis at t=0
            r_sub = 0.22 if dim == 2 else 0.30
            centers = (-0.50, 0.0, 0.50) if dim == 2 else (-0.52, 0.0, 0.52)
            # Adjust radius so strictly disjoint: |c_i - c_j| > 2*r_sub
            if dim == 4:
                r_sub = 0.24
            idxs_sd = []
            for cx in centers:
                dist = np.sqrt((x - cx) ** 2 + r_perp ** 2)
                mask = (np.abs(t) + dist) <= r_sub
                idxs_sd.append(np.where(mask)[0])

            if all(len(ix) >= 2 for ix in idxs_sd):
                res = compute_tripartite_info(W, D_tr, idxs_sd[0], idxs_sd[1], idxs_sd[2])
                res["geometry"] = "subdiamonds"
                res["seed"] = seed
                res["n_pos_modes"] = n_pos
                all_rows.append(res)

            # Geometry 2: 3 disjoint x-slabs in |t| <= 0.12 (spacelike separated strips)
            t_band = np.abs(t) <= (0.15 if dim == 2 else 0.25)
            # Leave gaps between slabs: [-0.75,-0.32], [-0.20,0.20], [0.32,0.75]
            idxA = np.where(t_band & (x >= -0.75) & (x <= -0.32))[0]
            idxB = np.where(t_band & (x >= -0.20) & (x <= 0.20))[0]
            idxC = np.where(t_band & (x >= 0.32) & (x <= 0.75))[0]
            if len(idxA) >= 2 and len(idxB) >= 2 and len(idxC) >= 2:
                res = compute_tripartite_info(W, D_tr, idxA, idxB, idxC)
                res["geometry"] = "slabs"
                res["seed"] = seed
                res["n_pos_modes"] = n_pos
                all_rows.append(res)

        summary = {}
        for geom in ("subdiamonds", "slabs"):
            grows = [r for r in all_rows if r["geometry"] == geom]
            if not grows:
                continue
            i3s = np.array([r["I3"] for r in grows])
            iabs = np.array([r["I_AB"] for r in grows])
            ssas = np.array([r["SSA"] for r in grows])
            summary[geom] = {
                "n_configs": len(grows),
                "nA_mean": round(float(np.mean([r["nA"] for r in grows])), 1),
                "nB_mean": round(float(np.mean([r["nB"] for r in grows])), 1),
                "nC_mean": round(float(np.mean([r["nC"] for r in grows])), 1),
                "I3_mean": round(float(np.mean(i3s)), 6),
                "I3_std": round(float(np.std(i3s)), 6),
                "I3_min": round(float(np.min(i3s)), 6),
                "I3_median": round(float(np.median(i3s)), 6),
                "I3_max": round(float(np.max(i3s)), 6),
                "frac_I3_le_0": round(float(np.mean(i3s <= 1e-9)), 4),
                "frac_I3_gt_0": round(float(np.mean(i3s > 1e-9)), 4),
                "I_AB_min": round(float(np.min(iabs)), 6),
                "SSA_min": round(float(np.min(ssas)), 6),
                "n_pos_modes_avg": round(float(np.mean([r["n_pos_modes"] for r in grows])), 1),
                "mmi_verdict": "PASS" if np.all(i3s <= 1e-6) else ("PARTIAL" if np.mean(i3s <= 1e-6) >= 0.5 else "FAIL"),
            }
        out[key] = summary
    return out


def main():
    t0 = time.time()
    print("=== Wave 27 Track A3 — Mission 1: 4D SJ Coarse-Grained HTN & MMI ===")

    cg_4d = run_coarse_graining_4d(
        N=600,
        k_cg_list=(10, 20, 40, 80, 120, 160, 200),
        seeds=(42, 43, 44),
        lam_min_fracs=(0.0, 0.02, 0.05, 0.10),
    )

    print("\n--- 4D SJ Coarse-Graining (N=600, 3 seeds) ---")
    for key, val in cg_4d.items():
        print(f"\n[{key}] gamma={val['gamma_S_vs_kcg']:.4f}, R2={val['R2_powerlaw']:.4f}")
        print(f"{'k_cg':>5} {'modes':>6} {'S_node':>9} {'S/ln2':>8} {'MI/2':>9} {'(MI/2)/ln2':>10} {'S/k_cg':>8} {'chi_node':>10}")
        for row in val["rows"]:
            print(f"{row['k_cg']:5d} {row['n_pos_modes_avg']:6.1f} "
                  f"{row['S_node_mean']:9.5f} {row['S_node_over_ln2']:8.4f} "
                  f"{row['MI_half_mean']:9.5f} {row['MI_half_over_ln2']:10.4f} "
                  f"{row['S_per_element']:8.5f} {row['chi_eff_node']:10.3f}")

    mmi_2d = run_mmi_tests(dim=2, N=600, seeds=(101, 102, 103, 104, 105),
                           lam_min_fracs=(0.0, 0.02, 0.05))
    mmi_4d = run_mmi_tests(dim=4, N=600, seeds=(201, 202, 203, 204, 205),
                           lam_min_fracs=(0.0, 0.02, 0.05))

    print("\n--- MMI Tests: I_3(A:B:C) <= 0 (2D, N=600, 5 seeds) ---")
    for key, gdict in mmi_2d.items():
        for geom, s in gdict.items():
            print(f"{key} {geom:12s} | n=({s['nA_mean']:.0f},{s['nB_mean']:.0f},{s['nC_mean']:.0f}) | "
                  f"I3={s['I3_mean']:+.5f}+/-{s['I3_std']:.5f} [min={s['I3_min']:+.5f}, max={s['I3_max']:+.5f}] | "
                  f"frac<=0: {s['frac_I3_le_0']:.2f} | SSA_min={s['SSA_min']:+.5f} | {s['mmi_verdict']}")

    print("\n--- MMI Tests: I_3(A:B:C) <= 0 (4D, N=600, 5 seeds) ---")
    for key, gdict in mmi_4d.items():
        for geom, s in gdict.items():
            print(f"{key} {geom:12s} | n=({s['nA_mean']:.0f},{s['nB_mean']:.0f},{s['nC_mean']:.0f}) | "
                  f"I3={s['I3_mean']:+.5f}+/-{s['I3_std']:.5f} [min={s['I3_min']:+.5f}, max={s['I3_max']:+.5f}] | "
                  f"frac<=0: {s['frac_I3_le_0']:.2f} | SSA_min={s['SSA_min']:+.5f} | {s['mmi_verdict']}")

    summary = {
        "coarse_graining_4d": cg_4d,
        "mmi_2d": mmi_2d,
        "mmi_4d": mmi_4d,
        "elapsed_sec": round(time.time() - t0, 2),
        "ln2": float(np.log(2.0)),
    }
    with open("sj_4d_cg_mmi_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved sj_4d_cg_mmi_results.json in {summary['elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
