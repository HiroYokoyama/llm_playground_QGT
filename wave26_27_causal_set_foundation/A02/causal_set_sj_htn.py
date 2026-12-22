#!/usr/bin/env python3
"""
Wave 26 Agent 2: First-Principles Derivation
Causal Set -> Sorkin-Johnston (SJ) Covariant Vacuum -> Holographic Tensor Network

Computes:
1. Poisson sprinkled causal sets C (causal matrix C_ij, link matrix L_ij) on 2D and 4D
   causal diamonds for N = 200..1200.
2. Exact discrete retarded Green's function G_R = a M (I - a b M)^{-1}
   (M = C in 2D; M = L in 4D per Johnston 2009) and Pauli-Jordan operator iDelta = G_R - G_R^T.
3. Exact SJ covariant vacuum W_SJ = 0.5 * (iDelta + sqrt((iDelta)^2)) via exact
   Hermitian eigendecomposition of iDelta.
4. Exact Gaussian entanglement entropy S_SJ(A) of nested sub-diamonds A subset C via
   the symplectic spectrum of (W_SJ|_A, iDelta|_A) across UV cutoffs (Sorkin-Yazdi
   truncation) and system sizes N.
5. Area-law vs Volume-law fits:
   - 2D: S(A) = c_log * ln(L_A / l_0) + const  vs  beta_vol * N_A + const
   - 4D: S(A) = alpha_area * (A / l_0^2) + c_log * ln(A / l_0^2) + const  vs  beta_vol * N_A + const
6. Emergent holographic tensor-network effective bond dimension:
   ln(chi_eff) = S_SJ(A) / N_links(partial A).
7. Direct Strong Subadditivity (SSA) and Subadditivity (SA) checks on the SJ state.
"""

import json
import math
import os
import time
import numpy as np
from scipy import linalg, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/working_dir/c_fa7fec70f13ada12"


# ---------------------------------------------------------------------------
# 1. Causal Set Sprinkling & Link Matrix
# ---------------------------------------------------------------------------

def sprinkle_2d_diamond(N: int, seed: int = 42, L: float = 1.0):
    """
    Sprinkle N points uniformly into a 2D Minkowski causal diamond in lightcone
    coordinates (u, v) in [0, L]^2, where u=(t+x)/sqrt(2), v=(t-x)/sqrt(2).
    Returns:
      coords: (N, 4) array of (t, x, u, v) sorted by t ascending
      C: (N, N) float64 causal matrix, C[i, j] = 1 if j prec i (t_i > t_j)
      rho: sprinkling density N / V
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, L, size=N)
    v = rng.uniform(0.0, L, size=N)
    t = (u + v) / math.sqrt(2.0) - L / math.sqrt(2.0)
    x = (u - v) / math.sqrt(2.0)
    order = np.argsort(t)
    t, x, u, v = t[order], x[order], u[order], v[order]
    # j prec i iff u_j < u_i and v_j < v_i (strictly lower triangular since sorted by t)
    C = ((u[:, None] > u[None, :]) & (v[:, None] > v[None, :])).astype(np.float64)
    np.fill_diagonal(C, 0.0)
    V = L * L
    rho = N / V
    coords = np.column_stack([t, x, u, v])
    return coords, C, rho


def sprinkle_4d_diamond(N: int, seed: int = 42, T: float = 1.0):
    """
    Sprinkle N points uniformly into a 4D Minkowski causal diamond of height T:
      -T/2 <= t <= T/2,  ||x|| <= T/2 - |t|.
    Exact volume V = (pi / 24) * T^4.
    Returns:
      coords: (N, 4) array of (t, x, y, z) sorted by t ascending
      C: (N, N) float64 causal matrix, C[i, j] = 1 if j prec i (t_i - t_j > ||x_i - x_j||)
      rho: sprinkling density N / V
    """
    rng = np.random.default_rng(seed)
    half_T = T / 2.0
    pts = []
    # Rejection sampling inside the unit-ish cube [-half_T, half_T]^4 is ~1/24 efficiency;
    # exact sampling of |t| and r is 100% efficient:
    # P(|t| in [s, s+ds]) ~ (half_T - s)^3 ds => s = half_T * (1 - u^(1/4))
    u_abs = rng.random(N)
    s = half_T * (1.0 - u_abs ** 0.25)
    signs = rng.choice([-1.0, 1.0], size=N)
    t = signs * s
    r_max = half_T - s
    # Uniform point inside 3-ball of radius r_max
    vec = rng.normal(size=(N, 3))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    xyz = vec * r[:, None]
    order = np.argsort(t)
    t = t[order]
    xyz = xyz[order]
    dt = t[:, None] - t[None, :]
    dx = xyz[:, 0:1] - xyz[None, :, 0]
    dy = xyz[:, 1:2] - xyz[None, :, 1]
    dz = xyz[:, 2:3] - xyz[None, :, 2]
    dr2 = dx * dx + dy * dy + dz * dz
    C = ((dt > 0.0) & (dt * dt > dr2)).astype(np.float64)
    np.fill_diagonal(C, 0.0)
    V = (math.pi / 24.0) * (T ** 4)
    rho = N / V
    coords = np.column_stack([t, xyz])
    return coords, C, rho


def compute_link_matrix(C: np.ndarray) -> np.ndarray:
    """
    Compute the Hasse/link matrix L from causal matrix C:
    L[i, j] = 1 iff C[i, j] = 1 and (C @ C)[i, j] = 0.
    """
    C2 = C @ C
    L = ((C > 0.5) & (C2 < 0.5)).astype(np.float64)
    return L


# ---------------------------------------------------------------------------
# 2. Retarded Green's Function & Exact Sorkin-Johnston Vacuum
# ---------------------------------------------------------------------------

def build_sj_state(M: np.ndarray, a: float, b: float = 0.0, global_eps_rel: float = 0.0):
    """
    Build exact retarded Green's function G_R = a M (I - a b M)^{-1},
    Pauli-Jordan commutator operator iDelta = G_R - G_R^T, and
    SJ vacuum W_SJ = 0.5 * (iDelta + sqrt((iDelta)^2)).

    Returns:
      W_SJ: (N, N) complex128 Hermitian PSD matrix
      iDelta: (N, N) complex128 Hermitian matrix
      evals: (N,) float64 sorted eigenvalues of iDelta (real, symmetric +/- pairs)
    """
    N = M.shape[0]
    if b == 0.0:
        G_R = a * M
    else:
        I_mat = np.eye(N, dtype=np.float64)
        # Solve (I - ab M) X = a M directly (stable, exact)
        G_R = linalg.solve_triangular(I_mat - (a * b) * M, a * M, lower=True, check_finite=False)
    Delta = G_R - G_R.T  # real skew-symmetric
    iDelta = 1j * Delta  # Hermitian
    evals, evecs = np.linalg.eigh(iDelta)
    if global_eps_rel > 0.0:
        max_ev = np.max(np.abs(evals))
        thresh = global_eps_rel * max_ev
        pos_mask = evals > thresh
        keep_mask = np.abs(evals) > thresh
        W_SJ = (evecs[:, pos_mask] * evals[pos_mask]) @ evecs[:, pos_mask].conj().T
        iDelta_trunc = (evecs[:, keep_mask] * evals[keep_mask]) @ evecs[:, keep_mask].conj().T
        return W_SJ, iDelta_trunc, evals
    else:
        pos_mask = evals > 0.0
        W_SJ = (evecs[:, pos_mask] * evals[pos_mask]) @ evecs[:, pos_mask].conj().T
        return W_SJ, iDelta, evals


# ---------------------------------------------------------------------------
# 3. Exact Gaussian Entanglement Entropy (Sorkin 2012 / Sorkin-Yazdi 2017)
# ---------------------------------------------------------------------------

def sj_entropy_region(W_SJ: np.ndarray, iDelta: np.ndarray, idx: np.ndarray,
                      eps_rel: float = 1e-10, return_spectrum: bool = False):
    """
    Compute exact Gaussian entanglement entropy S_SJ(A) for subregion A given by idx.
    Uses Sorkin's covariant formula: solve W|_A v = lambda iDelta|_A v
    in the subspace of iDelta|_A with |sigma_k| > eps_rel * max(|sigma|).

    To guarantee strictly real eigenvalues with high accuracy, transforms via
    H = |D|^{-1/2} W |D|^{-1/2} (Hermitian PSD), R = H^{1/2}, and diagonalizes
    the Hermitian matrix R S R where S = diag(sign(sigma_keep)).
    """
    if len(idx) == 0:
        return (0.0, np.array([]), 0) if return_spectrum else 0.0
    D_A = iDelta[np.ix_(idx, idx)]
    W_A = W_SJ[np.ix_(idx, idx)]

    sigma, V = np.linalg.eigh(D_A)
    sigma_max = np.max(np.abs(sigma))
    if sigma_max == 0.0:
        return (0.0, np.array([]), 0) if return_spectrum else 0.0

    keep = np.abs(sigma) > (eps_rel * sigma_max)
    n_modes = int(np.sum(keep))
    if n_modes == 0:
        return (0.0, np.array([]), 0) if return_spectrum else 0.0

    sig_k = sigma[keep]
    P = V[:, keep]
    inv_sqrt_abs = 1.0 / np.sqrt(np.abs(sig_k))
    sgn = np.sign(sig_k)

    # H = |D|^{-1/2} (P^dag W_A P) |D|^{-1/2}
    W_proj = P.conj().T @ W_A @ P
    H = (inv_sqrt_abs[:, None] * W_proj) * inv_sqrt_abs[None, :]
    H = 0.5 * (H + H.conj().T)  # enforce exact Hermiticity

    # H = U diag(h) U^dag -> R = U diag(sqrt(max(h, 0))) U^dag
    h, U = np.linalg.eigh(H)
    h = np.maximum(h, 0.0)
    sqrt_h = np.sqrt(h)
    R = (U * sqrt_h[None, :]) @ U.conj().T

    # Generalized eigenvalues of (W_proj, D_proj) == eigenvalues of R S R (Hermitian)
    M_herm = (R * sgn[None, :]) @ R
    M_herm = 0.5 * (M_herm + M_herm.conj().T)
    lam = np.linalg.eigvalsh(M_herm)

    # Positive eigenvalues >= 1 contribute; clamp numerical noise inside (0, 1)
    pos = lam[lam > 1.0 + 1e-12]
    if len(pos) == 0:
        S = 0.0
    else:
        S = float(np.sum(pos * np.log(pos) - (pos - 1.0) * np.log(pos - 1.0)))

    if return_spectrum:
        return S, lam, n_modes
    return S


# ---------------------------------------------------------------------------
# 4. Region Selection & Link Counting
# ---------------------------------------------------------------------------

def subdiamond_2d_idx(coords: np.ndarray, frac: float, center_u: float = 0.5, center_v: float = 0.5):
    u, v = coords[:, 2], coords[:, 3]
    half = 0.5 * frac
    mask = (np.abs(u - center_u) <= half) & (np.abs(v - center_v) <= half)
    return np.where(mask)[0]


def subdiamond_4d_idx(coords: np.ndarray, frac: float, center_t: float = 0.0, center_x=(0.0, 0.0, 0.0)):
    t = coords[:, 0] - center_t
    dx = coords[:, 1] - center_x[0]
    dy = coords[:, 2] - center_x[1]
    dz = coords[:, 3] - center_x[2]
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    half_T_A = 0.5 * frac
    mask = (np.abs(t) + r) <= half_T_A
    return np.where(mask)[0]


def count_boundary_links(L: np.ndarray, idx: np.ndarray) -> int:
    """Count undirected nearest-neighbor causal links crossing between A and A^c."""
    N = L.shape[0]
    in_A = np.zeros(N, dtype=bool)
    in_A[idx] = True
    # Since L is strictly lower triangular, (A->Ac) + (Ac->A) counts each crossing link once
    out_links = np.sum(L[np.ix_(in_A, ~in_A)])
    in_links = np.sum(L[np.ix_(~in_A, in_A)])
    return int(round(out_links + in_links))


# ---------------------------------------------------------------------------
# 5. Fitting Utilities
# ---------------------------------------------------------------------------

def fit_models_2d(L_A_over_l0, N_A, S):
    """Compare 2D Log/Area law: c_log * ln(L_A/l_0) + c0 vs Volume law: b * N_A + c0."""
    L_A_over_l0 = np.asarray(L_A_over_l0, dtype=float)
    N_A = np.asarray(N_A, dtype=float)
    S = np.asarray(S, dtype=float)
    n = len(S)
    ss_tot = np.sum((S - np.mean(S)) ** 2)

    # Log law: S = c_log * ln(x) + c0
    lnx = np.log(L_A_over_l0)
    X_log = np.column_stack([lnx, np.ones(n)])
    coef_log, _, _, _ = np.linalg.lstsq(X_log, S, rcond=None)
    pred_log = X_log @ coef_log
    rss_log = np.sum((S - pred_log) ** 2)
    r2_log = 1.0 - rss_log / ss_tot if ss_tot > 0 else 1.0

    # Area + Log (for comparison)
    X_lin = np.column_stack([L_A_over_l0, np.ones(n)])
    coef_lin, _, _, _ = np.linalg.lstsq(X_lin, S, rcond=None)
    pred_lin = X_lin @ coef_lin
    rss_lin = np.sum((S - pred_lin) ** 2)
    r2_lin = 1.0 - rss_lin / ss_tot if ss_tot > 0 else 1.0

    # Volume law: S = beta * N_A + c0
    X_vol = np.column_stack([N_A, np.ones(n)])
    coef_vol, _, _, _ = np.linalg.lstsq(X_vol, S, rcond=None)
    pred_vol = X_vol @ coef_vol
    rss_vol = np.sum((S - pred_vol) ** 2)
    r2_vol = 1.0 - rss_vol / ss_tot if ss_tot > 0 else 1.0

    # Power-law exponent: S ~ N_A^gamma
    valid = (S > 1e-6) & (N_A > 1)
    gamma = float(np.polyfit(np.log(N_A[valid]), np.log(S[valid]), 1)[0]) if np.sum(valid) >= 3 else 0.0

    return {
        "c_log": float(coef_log[0]),
        "const_log": float(coef_log[1]),
        "r2_log": float(r2_log),
        "r2_linear_L": float(r2_lin),
        "beta_vol": float(coef_vol[0]),
        "const_vol": float(coef_vol[1]),
        "r2_vol": float(r2_vol),
        "gamma_power_NA": gamma,
    }


def fit_models_4d(A_over_l02, N_A, S):
    """Compare 4D Area+Log law: alpha*(A/l0^2) + c_log*ln(A/l0^2) + c0 vs pure Area vs Volume law."""
    A = np.asarray(A_over_l02, dtype=float)
    N_A = np.asarray(N_A, dtype=float)
    S = np.asarray(S, dtype=float)
    n = len(S)
    ss_tot = np.sum((S - np.mean(S)) ** 2)

    def aic(rss, k):
        return float(n * math.log(max(rss / n, 1e-18)) + 2 * k)

    # Full Area + Log + const
    X_full = np.column_stack([A, np.log(A), np.ones(n)])
    coef_full, _, _, _ = np.linalg.lstsq(X_full, S, rcond=None)
    rss_full = float(np.sum((S - X_full @ coef_full) ** 2))
    r2_full = 1.0 - rss_full / ss_tot if ss_tot > 0 else 1.0

    # Pure Area + const
    X_area = np.column_stack([A, np.ones(n)])
    coef_area, _, _, _ = np.linalg.lstsq(X_area, S, rcond=None)
    rss_area = float(np.sum((S - X_area @ coef_area) ** 2))
    r2_area = 1.0 - rss_area / ss_tot if ss_tot > 0 else 1.0

    # Pure Volume + const
    X_vol = np.column_stack([N_A, np.ones(n)])
    coef_vol, _, _, _ = np.linalg.lstsq(X_vol, S, rcond=None)
    rss_vol = float(np.sum((S - X_vol @ coef_vol) ** 2))
    r2_vol = 1.0 - rss_vol / ss_tot if ss_tot > 0 else 1.0

    # Power-law exponent: S ~ N_A^gamma  (gamma ~ 0.5 => Area law in 4D; gamma ~ 1.0 => Volume law)
    valid = (S > 1e-6) & (N_A > 1)
    gamma = float(np.polyfit(np.log(N_A[valid]), np.log(S[valid]), 1)[0]) if np.sum(valid) >= 3 else 0.0

    return {
        "alpha_area": float(coef_full[0]),
        "c_log": float(coef_full[1]),
        "const": float(coef_full[2]),
        "r2_area_log": float(r2_full),
        "aic_area_log": aic(rss_full, 3),
        "alpha_area_only": float(coef_area[0]),
        "const_area_only": float(coef_area[1]),
        "r2_area_only": float(r2_area),
        "aic_area_only": aic(rss_area, 2),
        "beta_vol": float(coef_vol[0]),
        "const_vol": float(coef_vol[1]),
        "r2_vol": float(r2_vol),
        "aic_vol": aic(rss_vol, 2),
        "gamma_power_NA": gamma,
    }


# ---------------------------------------------------------------------------
# 6. Strong Subadditivity (SSA) Check
# ---------------------------------------------------------------------------

def check_ssa_2d(coords, W_SJ, iDelta, eps_list=(1e-10, 1e-3, 1e-2, 3e-2)):
    """Check SSA: S(AB) + S(BC) - S(B) - S(ABC) >= 0 on 3 overlapping sub-diamonds along x."""
    u, v = coords[:, 2], coords[:, 3]
    def make_d(cx, r=0.22):
        # center on t=0 => u + v = 1, u - v = sqrt(2)*cx
        cu = 0.5 + cx / math.sqrt(2.0)
        cv = 0.5 - cx / math.sqrt(2.0)
        return np.where((np.abs(u - cu) <= r) & (np.abs(v - cv) <= r))[0]

    A = make_d(-0.18, 0.20)
    B = make_d(0.0, 0.20)
    C = make_d(+0.18, 0.20)
    AB = np.union1d(A, B)
    BC = np.union1d(B, C)
    ABC = np.union1d(AB, C)

    results = []
    for eps in eps_list:
        sA = sj_entropy_region(W_SJ, iDelta, A, eps_rel=eps)
        sB = sj_entropy_region(W_SJ, iDelta, B, eps_rel=eps)
        sC = sj_entropy_region(W_SJ, iDelta, C, eps_rel=eps)
        sAB = sj_entropy_region(W_SJ, iDelta, AB, eps_rel=eps)
        sBC = sj_entropy_region(W_SJ, iDelta, BC, eps_rel=eps)
        sABC = sj_entropy_region(W_SJ, iDelta, ABC, eps_rel=eps)
        ssa = sAB + sBC - sB - sABC
        sa = sA + sB - sAB
        results.append({
            "eps_rel": eps,
            "n_A": len(A), "n_B": len(B), "n_C": len(C),
            "S_A": sA, "S_B": sB, "S_C": sC,
            "S_AB": sAB, "S_BC": sBC, "S_ABC": sABC,
            "SSA_margin": ssa,
            "SSA_pass": bool(ssa >= -1e-9),
            "SA_margin": sa,
            "SA_pass": bool(sa >= -1e-9),
        })
    return results


def check_ssa_4d(coords, W_SJ, iDelta, eps_list=(1e-10, 1e-3, 1e-2, 3e-2)):
    """Check SSA on 3 overlapping 4D causal sub-diamonds along the x-axis."""
    t, x, y, z = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
    def make_d(cx, r=0.28):
        rr = np.sqrt((x - cx) ** 2 + y ** 2 + z ** 2)
        return np.where((np.abs(t) + rr) <= r)[0]

    A = make_d(-0.14, 0.28)
    B = make_d(0.0, 0.28)
    C = make_d(+0.14, 0.28)
    AB = np.union1d(A, B)
    BC = np.union1d(B, C)
    ABC = np.union1d(AB, C)

    results = []
    for eps in eps_list:
        sA = sj_entropy_region(W_SJ, iDelta, A, eps_rel=eps)
        sB = sj_entropy_region(W_SJ, iDelta, B, eps_rel=eps)
        sC = sj_entropy_region(W_SJ, iDelta, C, eps_rel=eps)
        sAB = sj_entropy_region(W_SJ, iDelta, AB, eps_rel=eps)
        sBC = sj_entropy_region(W_SJ, iDelta, BC, eps_rel=eps)
        sABC = sj_entropy_region(W_SJ, iDelta, ABC, eps_rel=eps)
        ssa = sAB + sBC - sB - sABC
        sa = sA + sB - sAB
        results.append({
            "eps_rel": eps,
            "n_A": len(A), "n_B": len(B), "n_C": len(C),
            "S_A": sA, "S_B": sB, "S_C": sC,
            "S_AB": sAB, "S_BC": sBC, "S_ABC": sABC,
            "SSA_margin": ssa,
            "SSA_pass": bool(ssa >= -1e-9),
            "SA_margin": sa,
            "SA_pass": bool(sa >= -1e-9),
        })
    return results


# ---------------------------------------------------------------------------
# 7. Main Experiment Runner
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    out = {"meta": {"timestamp": "2026-12-22", "seed": 42}}

    # ---- 2D EXPERIMENTS ----
    N_list = [200, 400, 800, 1200]
    fracs_2d = [0.18, 0.25, 0.32, 0.40, 0.48, 0.56, 0.64, 0.72, 0.80]
    eps_2d = [1e-10, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2]

    res_2d = {}
    evals_2d_sample = None
    spec_2d_sample = None
    for N in N_list:
        print(f"[2D] N={N} ...", flush=True)
        coords, C, rho = sprinkle_2d_diamond(N, seed=42, L=1.0)
        L_mat = compute_link_matrix(C)
        # Johnston 2009 2D massless: G_R = 0.5 * C (a=0.5, b=0)
        W_SJ, iDelta, evals = build_sj_state(C, a=0.5, b=0.0)
        S_global = sj_entropy_region(W_SJ, iDelta, np.arange(N), eps_rel=1e-10)
        l0 = rho ** (-0.5)
        if N == 800:
            evals_2d_sample = evals
            _, spec_2d_sample, _ = sj_entropy_region(
                W_SJ, iDelta, subdiamond_2d_idx(coords, 0.48), eps_rel=1e-2, return_spectrum=True
            )

        scans = {}
        for eps in eps_2d:
            rows = []
            for f in fracs_2d:
                idx = subdiamond_2d_idx(coords, f)
                n_links = count_boundary_links(L_mat, idx)
                S_val, _, n_modes = sj_entropy_region(W_SJ, iDelta, idx, eps_rel=eps, return_spectrum=True)
                ln_chi = (S_val / n_links) if n_links > 0 else 0.0
                rows.append({
                    "frac": f,
                    "L_A_over_l0": float(f / l0),
                    "N_A": int(len(idx)),
                    "n_modes": int(n_modes),
                    "N_links": int(n_links),
                    "S_SJ": float(S_val),
                    "ln_chi_eff": float(ln_chi),
                    "chi_eff": float(math.exp(ln_chi)) if ln_chi < 50 else float("inf"),
                })
            fit = fit_models_2d(
                [r["L_A_over_l0"] for r in rows],
                [r["N_A"] for r in rows],
                [r["S_SJ"] for r in rows],
            )
            scans[str(eps)] = {"rows": rows, "fit": fit}

        res_2d[str(N)] = {
            "N": N, "rho": float(rho), "l0": float(l0),
            "S_global_purity_check": float(S_global),
            "eval_max": float(np.max(np.abs(evals))),
            "scans": scans,
        }
        if N == 800:
            res_2d[str(N)]["ssa"] = check_ssa_2d(coords, W_SJ, iDelta)

    out["2D"] = res_2d

    # ---- 4D EXPERIMENTS ----
    fracs_4d = [0.38, 0.44, 0.50, 0.56, 0.62, 0.68, 0.74, 0.80, 0.86]
    eps_4d = [1e-10, 1e-3, 1e-2, 3e-2, 6e-2, 1e-1]

    res_4d = {}
    evals_4d_sample = None
    spec_4d_sample = None
    for N in N_list:
        print(f"[4D] N={N} ...", flush=True)
        coords, C, rho = sprinkle_4d_diamond(N, seed=42, T=1.0)
        L_mat = compute_link_matrix(C)
        # Johnston 2009 4D massless: G_R = a * L (a = sqrt(rho) / (2*pi*sqrt(6)), b=0)
        a_4d = math.sqrt(rho) / (2.0 * math.pi * math.sqrt(6.0))
        W_SJ, iDelta, evals = build_sj_state(L_mat, a=a_4d, b=0.0)
        S_global = sj_entropy_region(W_SJ, iDelta, np.arange(N), eps_rel=1e-10)
        l0 = rho ** (-0.25)
        if N == 800:
            evals_4d_sample = evals
            _, spec_4d_sample, _ = sj_entropy_region(
                W_SJ, iDelta, subdiamond_4d_idx(coords, 0.62), eps_rel=3e-2, return_spectrum=True
            )

        scans = {}
        for eps in eps_4d:
            rows = []
            for f in fracs_4d:
                idx = subdiamond_4d_idx(coords, f)
                n_links = count_boundary_links(L_mat, idx)
                # 2-sphere waist area of 4D causal diamond of height T_A = f is A = pi * f^2
                area = math.pi * (f ** 2)
                area_over_l02 = area / (l0 ** 2)
                vol = (math.pi / 24.0) * (f ** 4)
                S_val, _, n_modes = sj_entropy_region(W_SJ, iDelta, idx, eps_rel=eps, return_spectrum=True)
                ln_chi = (S_val / n_links) if n_links > 0 else 0.0
                rows.append({
                    "frac": f,
                    "A_over_l02": float(area_over_l02),
                    "V_over_l04": float(vol / (l0 ** 4)),
                    "N_A": int(len(idx)),
                    "n_modes": int(n_modes),
                    "N_links": int(n_links),
                    "S_SJ": float(S_val),
                    "ln_chi_eff": float(ln_chi),
                    "chi_eff": float(math.exp(ln_chi)) if ln_chi < 50 else float("inf"),
                })
            fit = fit_models_4d(
                [r["A_over_l02"] for r in rows],
                [r["N_A"] for r in rows],
                [r["S_SJ"] for r in rows],
            )
            scans[str(eps)] = {"rows": rows, "fit": fit}

        res_4d[str(N)] = {
            "N": N, "rho": float(rho), "l0": float(l0),
            "a_4d": float(a_4d),
            "S_global_purity_check": float(S_global),
            "eval_max": float(np.max(np.abs(evals))),
            "scans": scans,
        }
        if N == 800:
            res_4d[str(N)]["ssa"] = check_ssa_4d(coords, W_SJ, iDelta)

    out["4D"] = res_4d

    # ---- SAVE MASSIVE 2D CHECK (m=1.0, N=400) ----
    coords_m, C_m, rho_m = sprinkle_2d_diamond(400, seed=42, L=1.0)
    W_m, iD_m, _ = build_sj_state(C_m, a=0.5, b=-1.0 / rho_m)
    m_rows = []
    for f in fracs_2d:
        idx = subdiamond_2d_idx(coords_m, f)
        S_m = sj_entropy_region(W_m, iD_m, idx, eps_rel=1e-2)
        m_rows.append({"frac": f, "N_A": int(len(idx)), "S_SJ": float(S_m)})
    out["2D_massive_check_N400"] = m_rows

    # ---- GLOBAL UV TRUNCATION CHECK (2D & 4D, N=400) ----
    # Truncate global iDelta before forming W_SJ (Sorkin-Yazdi global cutoff)
    global_trunc = {}
    for label, (sp_fn, use_link, N_gt) in [
        ("2D", (sprinkle_2d_diamond, False, 400)),
        ("4D", (sprinkle_4d_diamond, True, 400)),
    ]:
        co, Cg, rhog = sp_fn(N_gt, seed=42)
        Lg = compute_link_matrix(Cg)
        if use_link:
            ag = math.sqrt(rhog) / (2.0 * math.pi * math.sqrt(6.0))
            Mg = Lg
        else:
            ag = 0.5
            Mg = Cg
        l0g = rhog ** (-0.25 if use_link else -0.5)
        global_trunc[label] = {}
        for g_eps in [0.0, 1e-3, 1e-2, 3e-2]:
            Wg, iDg, _ = build_sj_state(Mg, a=ag, b=0.0, global_eps_rel=g_eps)
            fr_list = fracs_4d if use_link else fracs_2d
            rows_g = []
            for f in fr_list:
                idx = subdiamond_4d_idx(co, f) if use_link else subdiamond_2d_idx(co, f)
                nl = count_boundary_links(Lg, idx)
                Sg = sj_entropy_region(Wg, iDg, idx, eps_rel=max(1e-10, g_eps))
                rows_g.append({
                    "frac": f,
                    "N_A": int(len(idx)),
                    "N_links": int(nl),
                    "S_SJ": float(Sg),
                    "ln_chi_eff": float(Sg / nl) if nl > 0 else 0.0,
                })
            global_trunc[label][str(g_eps)] = rows_g
    out["global_uv_truncation_N400"] = global_trunc

    # Save JSON
    json_path = os.path.join(OUT_DIR, "results_2d_4d.json")
    with open(json_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved {json_path} in {time.time() - t0:.1f}s")

    # ---- PLOTTING ----
    make_plots(out, evals_2d_sample, evals_4d_sample, spec_2d_sample, spec_4d_sample)
    print("Plots generated successfully.")


def make_plots(out, evals_2d, evals_4d, spec_2d, spec_4d):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=140)
    fig.suptitle("Causal Set → Sorkin-Johnston Vacuum → Holographic Tensor Network", fontsize=14, fontweight="bold")

    # Panel A: 2D S_SJ vs ln(L_A / l_0) across UV cutoffs (N=800)
    ax = axes[0, 0]
    scans_2d = out["2D"]["800"]["scans"]
    for eps_str, label in [("1e-10", "ε=1e-10 (untrunc.)"), ("0.003", "ε=3e-3"), ("0.01", "ε=1e-2"), ("0.03", "ε=3e-2"), ("0.05", "ε=5e-2")]:
        rows = scans_2d[eps_str]["rows"]
        x = [math.log(r["L_A_over_l0"]) for r in rows]
        y = [r["S_SJ"] for r in rows]
        g = scans_2d[eps_str]["fit"]["gamma_power_NA"]
        ax.plot(x, y, "o-", label=f"{label} (γ={g:.2f})")
    ax.set_xlabel("ln(L_A / l₀)")
    ax.set_ylabel("S_SJ(A)")
    ax.set_title("2D Diamond (N=800): Area/Log vs Volume Law")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: 4D S_SJ vs A / l_0^2 across UV cutoffs (N=800)
    ax = axes[0, 1]
    scans_4d = out["4D"]["800"]["scans"]
    for eps_str, label in [("1e-10", "ε=1e-10 (untrunc.)"), ("0.001", "ε=1e-3"), ("0.01", "ε=1e-2"), ("0.03", "ε=3e-2"), ("0.06", "ε=6e-2"), ("0.1", "ε=1e-1")]:
        rows = scans_4d[eps_str]["rows"]
        x = [r["A_over_l02"] for r in rows]
        y = [r["S_SJ"] for r in rows]
        g = scans_4d[eps_str]["fit"]["gamma_power_NA"]
        ax.plot(x, y, "s-", label=f"{label} (γ={g:.2f})")
    ax.set_xlabel("Boundary Area A / l₀²  (= π T_A² / l₀²)")
    ax.set_ylabel("S_SJ(A)")
    ax.set_title("4D Diamond (N=800): Area vs Volume Law")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Emergent ln(chi_eff) = S_SJ(A) / N_links(∂A) in 2D and 4D (N=800)
    ax = axes[1, 0]
    for eps_str, sty, lbl in [("0.01", "o-", "2D ε=1e-2"), ("0.03", "o--", "2D ε=3e-2")]:
        rows = out["2D"]["800"]["scans"][eps_str]["rows"]
        ax.plot([r["frac"] for r in rows], [r["ln_chi_eff"] for r in rows], sty, label=lbl)
    for eps_str, sty, lbl in [("0.01", "s-", "4D ε=1e-2"), ("0.03", "s--", "4D ε=3e-2"), ("0.06", "s:", "4D ε=6e-2")]:
        rows = out["4D"]["800"]["scans"][eps_str]["rows"]
        ax.plot([r["frac"] for r in rows], [r["ln_chi_eff"] for r in rows], sty, label=lbl)
    ax.set_xlabel("Sub-diamond size fraction f = L_A / L")
    ax.set_ylabel("ln(χ_eff) = S_SJ(A) / N_links(∂A)")
    ax.set_title("Emergent Holographic Bond Dimension ln(χ_eff)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel D: Scaling exponent γ in S_SJ ~ N_A^γ across N and UV cutoff (4D)
    ax = axes[1, 1]
    eps_vals = [1e-10, 1e-3, 1e-2, 3e-2, 6e-2, 1e-1]
    for N_str in ["200", "400", "800", "1200"]:
        gammas = [out["4D"][N_str]["scans"][str(e)]["fit"]["gamma_power_NA"] for e in eps_vals]
        ax.semilogx(eps_vals, gammas, "o-", label=f"4D N={N_str}")
    ax.axhline(0.5, color="green", linestyle="--", linewidth=1.2, label="4D Area Law (γ=0.50)")
    ax.axhline(1.0, color="red", linestyle=":", linewidth=1.2, label="Volume Law (γ=1.00)")
    ax.set_xlabel("Sorkin-Yazdi UV Cutoff ε / σ_max")
    ax.set_ylabel("Exponent γ  (S_SJ ∝ N_A^γ)")
    ax.set_title("4D Volume → Area Law Transition vs UV Cutoff")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUT_DIR, "sj_entropy_2d_4d.png"))
    plt.close(fig)

    # Diagnostic Figure 2: Spectrum of iDelta & SSA margins
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=140)
    ax = axes[0]
    p2 = np.sort(evals_2d[evals_2d > 0])[::-1]
    p4 = np.sort(evals_4d[evals_4d > 0])[::-1]
    ax.loglog(np.arange(1, len(p2) + 1), p2 / p2[0], label="2D iΔ (C-matrix, N=800)")
    ax.loglog(np.arange(1, len(p4) + 1), p4 / p4[0], label="4D iΔ (L-matrix, N=800)")
    ax.set_xlabel("Positive eigenvalue rank k")
    ax.set_ylabel("Normalized eigenvalue λ_k / λ_max")
    ax.set_title("Exact Pauli-Jordan Spectrum (N=800)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=9)

    ax = axes[1]
    ssa2 = out["2D"]["800"]["ssa"]
    ssa4 = out["4D"]["800"]["ssa"]
    x_pos = np.arange(len(ssa2))
    w = 0.35
    ax.bar(x_pos - w / 2, [r["SSA_margin"] for r in ssa2], width=w, label="2D SSA Margin (N=800)")
    ax.bar(x_pos + w / 2, [r["SSA_margin"] for r in ssa4], width=w, label="4D SSA Margin (N=800)")
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"ε={r['eps_rel']:.0e}" for r in ssa2], fontsize=8)
    ax.set_ylabel("I(A:C|B) = S(AB)+S(BC)-S(B)-S(ABC)")
    ax.set_title("Strong Subadditivity (SSA) Verification")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sj_ssa_spectrum.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
