"""
Wave 17 Agent 6:
  1. Global-Haar Deep Equilibration for chi=2, N_tot=12, d = 0..30 (n_seeds = 16):
     - Both N_R=8 (N_B=0, N_hor=3) and N_R=7 (N_B=1, N_hor=3) cuts.
     - Pinpoint exact d_scr(>=0.90), d_scr(>=0.95), d_scr(>=0.99).
     - Compare against exact analytical Page entropy S_Page(64, 64) and 32-seed
       global Haar-random Choi baseline (F_Haar, I_AR_Haar, I3_Haar).
     - Fit exact exponential scrambling decay rates gamma_scr in:
         Delta_F(d) = F_Haar - F_Petz(d) ~ A * exp(-gamma_scr * d)
         Delta_S(d) = S_Haar - S(R=6, d) ~ A_S * exp(-gamma_S * d)
       using both log-linear OLS and nonlinear least squares (scipy.optimize.curve_fit),
       reporting R^2, parameter std errors, and fit-window sensitivity.

  2. Multi-Stage Sequential Baby-Universe Pinch-Off (B_1, B_2, B_3) at chi=4, N_tot=8
     (dim = 4^8 = 65,536, n_seeds = 8, fast vectorized BLAS matmul contractions):
     - 3-stage pure (B1, B2, B3, R_hor(1), R(4)) and 2-stage pure (B1, B2, R_hor(2), R(4))
     - 2-stage Choi (B1, B2, R_hor(1), R(4)) at d_epoch=6 (site 0, site 2) and d_epoch=1 (site 0)
     - 3-stage Choi (B1, B2, B3, R_hor(0), R(4)) at d_epoch=6 (site 0, site 2)
     - Verifies 100% Bekenstein bound S(R_hor) <= S_BH(M_crit) = 2 ln 4 = 4 ln 2 nats,
       machine-precision purity, |F_all - 1|, pairwise I(B_i : B_j),
       super-additivity ratio I(R : B_all) / sum_i I(R : B_i), and sequential Petz recovery
       F_Petz(R), F_Petz(R U B_1), F_Petz(R U B_1 U B_2), F_Petz(R U B_all), F_Petz(all).
"""

import json
import math
import time
import numpy as np
from scipy.optimize import curve_fit


def exact_page_entropy(d_sub, d_comp):
    """Exact average von Neumann entropy (in nats) of a Haar-random pure state."""
    m = min(d_sub, d_comp)
    n = max(d_sub, d_comp)
    # sum_{k=n+1}^{m*n} 1/k - (m - 1) / (2 * n)
    ks = np.arange(n + 1, m * n + 1, dtype=np.float64)
    return float(np.sum(1.0 / ks) - (m - 1.0) / (2.0 * n))


def haar_unitary(d, rng):
    """Exact Haar-random unitary matrix in U(d) via Mezzadri QR phase correction."""
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.abs(diag)
    return q * ph[None, :]


def apply_two_site_gate(psi, U, site, chi, n_sites, has_ref=False):
    """Apply a (chi^2, chi^2) unitary U to adjacent physical qudits (site, site+1)."""
    left_dim = (chi if has_ref else 1) * (chi ** site)
    right_dim = chi ** (n_sites - site - 2)
    mat = psi.reshape((left_dim, chi * chi, right_dim))
    if right_dim == 1:
        out = mat.reshape((left_dim, chi * chi)) @ U.T
        return out.reshape(psi.shape)
    if left_dim == 1:
        out = U @ mat.reshape((chi * chi, right_dim))
        return out.reshape(psi.shape)
    out = np.einsum("ab,lbr->lar", U, mat, optimize=False)
    return out.reshape(psi.shape)


def apply_brickwork_layer_subregion(psi, layer_idx, chi, n_sites, active_start, active_end, rng, has_ref=False):
    """Apply one brickwork layer of Haar-random 2-qudit gates on [active_start, active_end)."""
    n_active = active_end - active_start
    if n_active < 2:
        return psi
    U_dim = chi * chi
    offset = 0 if (layer_idx % 2 == 0) else 1
    out = psi
    for local_site in range(offset, n_active - 1, 2):
        U = haar_unitary(U_dim, rng)
        out = apply_two_site_gate(out, U, active_start + local_site, chi, n_sites, has_ref=has_ref)
    return out


def vn_entropy_from_sv(s):
    """Exact von Neumann entropy in nats from singular values."""
    p = s * s
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)))


def entropy_of_axes(psi, axes):
    """Fast exact von Neumann entropy using smaller-dimension SVD."""
    if not axes:
        return 0.0
    ndim = psi.ndim
    keep = list(axes)
    if len(keep) == ndim:
        return 0.0
    trace = [i for i in range(ndim) if i not in keep]
    d_keep = int(np.prod([psi.shape[i] for i in keep]))
    d_trace = int(np.prod([psi.shape[i] for i in trace]))
    if d_keep <= d_trace:
        t = np.transpose(psi, keep + trace).reshape((d_keep, d_trace))
    else:
        t = np.transpose(psi, trace + keep).reshape((d_trace, d_keep))
    s = np.linalg.svd(t, compute_uv=False)
    return vn_entropy_from_sv(s)


def mutual_info(psi, axes_X, axes_Y):
    """I(X:Y) = S(X) + S(Y) - S(XY) for disjoint axis sets."""
    if not axes_X or not axes_Y:
        return 0.0
    sX = entropy_of_axes(psi, axes_X)
    sY = entropy_of_axes(psi, axes_Y)
    sXY = entropy_of_axes(psi, list(axes_X) + list(axes_Y))
    return sX + sY - sXY


def petz_fidelity_fast(psi_choi, chi, n_bh, keep_bh_axes):
    """
    Exact Hayden-Preskill Petz recovery map entanglement fidelity:
      F_Petz(X) = (1/chi^3) sum_{e,f} | Tr( K_f^dagger rho_X^{-1/2} K_e ) |^2
    psi_choi has shape (chi, chi, ..., chi) with axis 0 = reference A
    and axes 1..n_bh = black hole physical qudits.
    """
    if len(keep_bh_axes) == 0:
        return 1.0 / (chi * chi)
    keep_X = [1 + ax for ax in keep_bh_axes]
    trace_E = [1 + ax for ax in range(n_bh) if ax not in keep_bh_axes]
    d_X = chi ** len(keep_bh_axes)
    d_E = chi ** (n_bh - len(keep_bh_axes))

    if d_E == 1:
        perm = [0] + keep_X
        T = np.transpose(psi_choi, perm).reshape((chi, d_X))
        G = chi * (T @ T.conj().T)
        iso_err = float(np.max(np.abs(G - np.eye(chi))))
        assert iso_err < 1e-10, f"Isometry check failed: {iso_err}"
        return 1.0

    perm = [0] + keep_X + trace_E
    T = np.transpose(psi_choi, perm).reshape((chi, d_X, d_E))
    M = np.transpose(T, (1, 0, 2)).reshape((d_X, chi * d_E))
    _, s, Vh = np.linalg.svd(M, full_matrices=False)
    mask = s > 1e-13
    s_m = s[mask]
    Vh_m = Vh[mask, :]
    r = len(s_m)
    V_3d = Vh_m.reshape((r, chi, d_E))
    A = V_3d.reshape((r * chi, d_E))
    B = np.repeat(np.sqrt(s_m), chi)[:, None] * A
    if d_E <= r * chi:
        G = B.conj().T @ B
    else:
        G = B @ B.conj().T
    return float(np.sum(np.abs(G) ** 2).real / chi)


def haar_random_state(shape, rng):
    dim = int(np.prod(shape))
    v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    v /= np.linalg.norm(v)
    return v.reshape(shape)


def haar_random_choi_baseline(chi, n_bh, n_hor_cap, cuts=(8, 7), n_seeds=32, base_seed=999):
    """High-precision global Haar-random scrambling asymptote for F_Petz and I3."""
    res = {nr: {"F_R": [], "F_Rh": [], "F_RB": [], "I_AR": [], "I3_ARH": []} for nr in cuts}
    sA = math.log(chi)
    d_bh = chi ** n_bh

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 77 * s_idx)
        z = (rng.normal(size=(d_bh, chi)) + 1j * rng.normal(size=(d_bh, chi))) / math.sqrt(2.0)
        q, r = np.linalg.qr(z)
        diag = np.diag(r)
        ph = diag / np.abs(diag)
        V = q * ph[None, :]
        psi_c = (V.T / math.sqrt(chi)).reshape([chi] + [chi] * n_bh)

        for nr in cuts:
            n_rem = n_bh - nr
            n_hor = min(n_rem, n_hor_cap)
            n_baby = n_rem - n_hor
            ax_B = list(range(0, n_baby))
            ax_hor = list(range(n_baby, n_baby + n_hor))
            ax_R = list(range(n_baby + n_hor, n_bh))
            t_B = [1 + x for x in ax_B]
            t_H = [1 + x for x in ax_hor]
            t_R = [1 + x for x in ax_R]
            sR = entropy_of_axes(psi_c, t_R)
            sH = entropy_of_axes(psi_c, t_H)
            sB = entropy_of_axes(psi_c, t_B)
            sAR = entropy_of_axes(psi_c, [0] + t_R)
            sAH = entropy_of_axes(psi_c, [0] + t_H)
            sAB = entropy_of_axes(psi_c, [0] + t_B)
            res[nr]["F_R"].append(petz_fidelity_fast(psi_c, chi, n_bh, ax_R))
            res[nr]["F_Rh"].append(petz_fidelity_fast(psi_c, chi, n_bh, ax_R + ax_hor))
            res[nr]["F_RB"].append(petz_fidelity_fast(psi_c, chi, n_bh, ax_R + ax_B))
            res[nr]["I_AR"].append(sA + sR - sAR)
            res[nr]["I3_ARH"].append(sA + sR + sH + sB - sAR - sAH - sAB)

    n_tot = n_bh + 1
    S_R6_exact = exact_page_entropy(chi ** 6, chi ** (n_tot - 6))
    S_R6_emp = []
    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 500 + 77 * s_idx)
        psi = haar_random_state([chi] * n_tot, rng)
        S_R6_emp.append(entropy_of_axes(psi, list(range(n_tot - 6, n_tot))))

    return {
        "n_seeds": n_seeds,
        "S_R6_page_exact": S_R6_exact,
        "S_R6_emp_mean": float(np.mean(S_R6_emp)),
        "S_R6_emp_std": float(np.std(S_R6_emp, ddof=1)),
        "cuts": {
            str(nr): {
                k: {
                    "mean": float(np.mean(v)),
                    "std": float(np.std(v, ddof=1)),
                    "sem": float(np.std(v, ddof=1) / math.sqrt(len(v))),
                }
                for k, v in d.items()
            }
            for nr, d in res.items()
        },
    }


def fit_exponential_decay(depths, delta_vals, d_min, d_max, floor=1e-6):
    """
    Fit y(d) = A * exp(-gamma * d) on d in [d_min, d_max] where y(d) > floor.
    Returns both log-linear OLS and nonlinear least-squares (curve_fit) estimates.
    """
    d_arr = np.asarray(depths, dtype=np.float64)
    y_arr = np.asarray(delta_vals, dtype=np.float64)
    mask = (d_arr >= d_min) & (d_arr <= d_max) & (y_arr > floor)
    xd = d_arr[mask]
    yd = y_arr[mask]
    if len(xd) < 3:
        return None

    # Log-linear OLS: ln y = ln A - gamma * d
    ly = np.log(yd)
    coeffs, cov = np.polyfit(xd, ly, 1, cov=True)
    slope, intercept = coeffs[0], coeffs[1]
    gamma_ols = float(-slope)
    gamma_ols_se = float(math.sqrt(max(cov[0, 0], 0.0)))
    A_ols = float(math.exp(intercept))
    ly_pred = intercept + slope * xd
    ss_res = float(np.sum((ly - ly_pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2_log = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    # Nonlinear least squares
    def exp_model(x, A, g):
        return A * np.exp(-g * x)

    try:
        popt, pcov = curve_fit(exp_model, xd, yd, p0=[A_ols, max(gamma_ols, 1e-3)], maxfev=10000)
        A_nl, gamma_nl = float(popt[0]), float(popt[1])
        gamma_nl_se = float(math.sqrt(max(pcov[1, 1], 0.0)))
        y_pred = exp_model(xd, *popt)
        ss_r = float(np.sum((yd - y_pred) ** 2))
        ss_t = float(np.sum((yd - np.mean(yd)) ** 2))
        r2_nl = 1.0 - ss_r / ss_t if ss_t > 0 else 1.0
    except Exception:
        A_nl, gamma_nl, gamma_nl_se, r2_nl = None, None, None, None

    return {
        "window": [int(d_min), int(d_max)],
        "n_points": int(len(xd)),
        "gamma_ols": gamma_ols,
        "gamma_ols_se": gamma_ols_se,
        "A_ols": A_ols,
        "r2_log": float(r2_log),
        "gamma_nls": gamma_nl,
        "gamma_nls_se": gamma_nl_se,
        "A_nls": A_nl,
        "r2_nls": r2_nl,
    }


def run_task1_deep_equilibration(chi=2, n_tot=12, n_hor_cap=3, max_depth=30, n_seeds=16, base_seed=42):
    t0 = time.time()
    n_bh = n_tot - 1
    bek_cap = n_hor_cap * math.log(chi)
    depths = list(range(0, max_depth + 1))
    cuts = [n_bh - n_hor_cap, n_bh - n_hor_cap - 1]  # [8, 7]

    # Pure-state evolution: track S(R=6), S(R_hor=3), and Bekenstein bound across all N_R=0..12
    S_R6_seeds = np.zeros((n_seeds, len(depths)))
    S_hor6_seeds = np.zeros((n_seeds, len(depths)))
    max_purity_err = 0.0
    max_I3_pure_err = 0.0
    bek_violations = 0
    total_splits = 0

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 1000 * s_idx + chi * 17)
        psi = np.zeros([chi] * n_tot, dtype=np.complex128)
        psi[(0,) * n_tot] = 1.0
        for d in depths:
            if d > 0:
                psi = apply_brickwork_layer_subregion(psi, d - 1, chi, n_tot, 0, n_tot, rng, has_ref=False)
            max_purity_err = max(max_purity_err, abs(1.0 - float(np.vdot(psi, psi).real)))
            for N_R in range(0, n_tot + 1):
                N_rem = n_tot - N_R
                N_hor = min(N_rem, n_hor_cap)
                N_baby = N_rem - N_hor
                sh = entropy_of_axes(psi, list(range(N_baby, N_baby + N_hor)))
                if sh > bek_cap + 1e-12:
                    bek_violations += 1
                total_splits += 1
                if N_R == 6:
                    sr = entropy_of_axes(psi, list(range(N_baby + N_hor, n_tot)))
                    sb = entropy_of_axes(psi, list(range(0, N_baby)))
                    i3_pure = (sr + sh - sb) + (sr + sb - sh) - 2.0 * sr
                    max_I3_pure_err = max(max_I3_pure_err, abs(i3_pure))
                    S_R6_seeds[s_idx, d] = sr
                    S_hor6_seeds[s_idx, d] = sh

    # Choi-state HP scrambling at N_R=8 (N_B=0) and N_R=7 (N_B=1)
    choi_metrics = {
        nr: {
            "F_R": np.zeros((n_seeds, len(depths))),
            "F_Rh": np.zeros((n_seeds, len(depths))),
            "F_RB": np.zeros((n_seeds, len(depths))),
            "I_AR": np.zeros((n_seeds, len(depths))),
            "I_Ah": np.zeros((n_seeds, len(depths))),
            "I_AB": np.zeros((n_seeds, len(depths))),
            "I3_ARH": np.zeros((n_seeds, len(depths))),
        }
        for nr in cuts
    }
    max_choi_purity_err = 0.0
    max_f_all_err = 0.0
    sA = math.log(chi)

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 5000 + 1000 * s_idx + chi * 31)
        psi_c = np.zeros([chi] + [chi] * n_bh, dtype=np.complex128)
        for i in range(chi):
            psi_c[(i, i) + (0,) * (n_bh - 1)] = 1.0 / math.sqrt(chi)
        for d in depths:
            if d > 0:
                psi_c = apply_brickwork_layer_subregion(psi_c, d - 1, chi, n_bh, 0, n_bh, rng, has_ref=True)
            max_choi_purity_err = max(max_choi_purity_err, abs(1.0 - float(np.vdot(psi_c, psi_c).real)))
            for nr in cuts:
                n_rem = n_bh - nr
                n_hor = min(n_rem, n_hor_cap)
                n_baby = n_rem - n_hor
                ax_B = list(range(0, n_baby))
                ax_hor = list(range(n_baby, n_baby + n_hor))
                ax_R = list(range(n_baby + n_hor, n_bh))

                fr = petz_fidelity_fast(psi_c, chi, n_bh, ax_R)
                frh = petz_fidelity_fast(psi_c, chi, n_bh, ax_R + ax_hor)
                frb = petz_fidelity_fast(psi_c, chi, n_bh, ax_R + ax_B)
                fall = petz_fidelity_fast(psi_c, chi, n_bh, ax_R + ax_hor + ax_B)
                max_f_all_err = max(max_f_all_err, abs(fall - 1.0))

                t_B = [1 + x for x in ax_B]
                t_H = [1 + x for x in ax_hor]
                t_R = [1 + x for x in ax_R]
                sR = entropy_of_axes(psi_c, t_R)
                sH = entropy_of_axes(psi_c, t_H)
                sB = entropy_of_axes(psi_c, t_B)
                sAR = entropy_of_axes(psi_c, [0] + t_R)
                sAH = entropy_of_axes(psi_c, [0] + t_H)
                sAB = entropy_of_axes(psi_c, [0] + t_B)

                m = choi_metrics[nr]
                m["F_R"][s_idx, d] = fr
                m["F_Rh"][s_idx, d] = frh
                m["F_RB"][s_idx, d] = frb
                m["I_AR"][s_idx, d] = sA + sR - sAR
                m["I_Ah"][s_idx, d] = sA + sH - sAH
                m["I_AB"][s_idx, d] = sA + sB - sAB
                m["I3_ARH"][s_idx, d] = sA + sR + sH + sB - sAR - sAH - sAB

    haar_base = haar_random_choi_baseline(chi, n_bh, n_hor_cap, cuts=tuple(cuts), n_seeds=32, base_seed=999)

    def stats(arr):
        return {
            "mean": np.mean(arr, axis=0).tolist(),
            "std": np.std(arr, axis=0, ddof=1).tolist(),
            "sem": (np.std(arr, axis=0, ddof=1) / math.sqrt(arr.shape[0])).tolist(),
        }

    # Exact scrambling depth markers
    d_scr = {}
    for nr in cuts:
        fr_mean = np.mean(choi_metrics[nr]["F_R"], axis=0)
        d_scr[str(nr)] = {
            "d_90": next((int(d) for d in depths if fr_mean[d] >= 0.90), None),
            "d_95": next((int(d) for d in depths if fr_mean[d] >= 0.95), None),
            "d_99": next((int(d) for d in depths if fr_mean[d] >= 0.99), None),
            "F_R_d30": float(fr_mean[-1]),
            "F_R_d30_std": float(np.std(choi_metrics[nr]["F_R"][:, -1], ddof=1)),
            "F_Haar": haar_base["cuts"][str(nr)]["F_R"]["mean"],
            "dF_d30": float(haar_base["cuts"][str(nr)]["F_R"]["mean"] - fr_mean[-1]),
        }

    # Exponential decay fits
    S_Haar = haar_base["S_R6_page_exact"]
    S_R6_mean = np.mean(S_R6_seeds, axis=0)
    delta_S = S_Haar - S_R6_mean

    fits = {
        "Delta_S_R6": {
            "d6_24": fit_exponential_decay(depths, delta_S, 6, 24, floor=1e-4),
            "d8_26": fit_exponential_decay(depths, delta_S, 8, 26, floor=1e-4),
            "d10_30": fit_exponential_decay(depths, delta_S, 10, 30, floor=1e-4),
        }
    }
    for nr in cuts:
        f_haar = haar_base["cuts"][str(nr)]["F_R"]["mean"]
        f_mean = np.mean(choi_metrics[nr]["F_R"], axis=0)
        delta_F = f_haar - f_mean
        # Find where delta_F first drops below 0.002 to pick clean pre-noise tail
        fits[f"Delta_F_NR{nr}"] = {
            "d10_24": fit_exponential_decay(depths, delta_F, 10, 24, floor=1e-4),
            "d12_26": fit_exponential_decay(depths, delta_F, 12, 26, floor=1e-4),
            "d12_30": fit_exponential_decay(depths, delta_F, 12, 30, floor=1e-4),
        }

    elapsed = time.time() - t0
    return {
        "chi": chi,
        "n_tot": n_tot,
        "n_bh": n_bh,
        "n_hor_cap": n_hor_cap,
        "bek_cap": bek_cap,
        "max_depth": max_depth,
        "n_seeds": n_seeds,
        "elapsed_s": elapsed,
        "max_purity_err": max_purity_err,
        "max_choi_purity_err": max_choi_purity_err,
        "max_I3_pure_err": max_I3_pure_err,
        "max_f_all_err": max_f_all_err,
        "bek_violations": bek_violations,
        "total_splits": total_splits,
        "S_R6": stats(S_R6_seeds),
        "S_hor6": stats(S_hor6_seeds),
        "cuts": {str(nr): {k: stats(v) for k, v in m.items()} for nr, m in choi_metrics.items()},
        "d_scr": d_scr,
        "fits": fits,
        "haar_baseline": haar_base,
    }


# ==============================================================================
# TASK 2: Multi-stage sequential baby-universe pinch-off at chi=4, N_tot=8
# ==============================================================================
def run_multipinch_pure(chi, n_tot, n_hor_cap, stages, d_epoch, n_seeds=8, base_seed=4040):
    t0 = time.time()
    bek_cap = n_hor_cap * math.log(chi)
    max_purity_err = 0.0
    bek_violations = 0
    total_splits = 0

    n_stages = len(stages)
    stage_records = [[] for _ in range(n_stages)]

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 1000 * s_idx + 13 * chi + 3 * n_tot)
        psi = np.zeros([chi] * n_tot, dtype=np.complex128)
        psi[(0,) * n_tot] = 1.0

        active_start, active_end = 0, n_tot
        B_regs = []
        R_all = []

        for k, st in enumerate(stages):
            for layer in range(d_epoch):
                psi = apply_brickwork_layer_subregion(
                    psi, layer, chi, n_tot, active_start, active_end, rng, has_ref=False
                )
            max_purity_err = max(max_purity_err, abs(1.0 - float(np.vdot(psi, psi).real)))

            B_regs.append(list(st["pinch_B"]))
            R_all.extend(list(st["emit_R"]))
            active_start, active_end = st["active_after"]
            hor_axes = list(range(active_start, active_end))

            # Check Bekenstein bound across ALL R_hor sub-splits within remaining active block
            rem_len = active_end - active_start
            for extra_R in range(0, rem_len + 1):
                sub_rem = rem_len - extra_R
                sub_hor = min(sub_rem, n_hor_cap)
                sub_hor_axes = list(range(active_start + sub_rem - sub_hor, active_start + sub_rem))
                sh_sub = entropy_of_axes(psi, sub_hor_axes)
                if sh_sub > bek_cap + 1e-12:
                    bek_violations += 1
                total_splits += 1

            B_all = [ax for b in B_regs for ax in b]
            s_R = entropy_of_axes(psi, R_all)
            s_Ball = entropy_of_axes(psi, B_all)
            s_hor = entropy_of_axes(psi, hor_axes)
            s_Bi = [entropy_of_axes(psi, b) for b in B_regs]

            I_BB = {}
            for i in range(len(B_regs)):
                for j in range(i + 1, len(B_regs)):
                    I_BB[f"I(B{i+1}:B{j+1})"] = mutual_info(psi, B_regs[i], B_regs[j])
            I_RB = {f"I(R:B{i+1})": mutual_info(psi, R_all, B_regs[i]) for i in range(len(B_regs))}
            I_R_Ball = mutual_info(psi, R_all, B_all)
            sum_I_RB = sum(I_RB.values())
            superadd_ratio = (I_R_Ball / sum_I_RB) if sum_I_RB > 1e-12 else None

            stage_records[k].append({
                "S_R": s_R,
                "S_Ball": s_Ball,
                "S_hor": s_hor,
                "S_Bi": {f"S(B{i+1})": val for i, val in enumerate(s_Bi)},
                "I_BB": I_BB,
                "I_RB": I_RB,
                "I_R_Ball": I_R_Ball,
                "sum_I_RB": sum_I_RB,
                "superadd_ratio": superadd_ratio,
                "n_R": len(R_all),
                "n_Ball": len(B_all),
                "n_hor": len(hor_axes),
            })

    agg_stages = []
    for k, recs in enumerate(stage_records):
        def mstd(vals):
            return {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        sr_vals = [r["superadd_ratio"] for r in recs if r["superadd_ratio"] is not None]
        agg_stages.append({
            "name": stages[k]["name"],
            "n_R": recs[0]["n_R"],
            "n_Ball": recs[0]["n_Ball"],
            "n_hor": recs[0]["n_hor"],
            "S_R": mstd([r["S_R"] for r in recs]),
            "S_Ball": mstd([r["S_Ball"] for r in recs]),
            "S_hor": mstd([r["S_hor"] for r in recs]),
            "I_R_Ball": mstd([r["I_R_Ball"] for r in recs]),
            "sum_I_RB": mstd([r["sum_I_RB"] for r in recs]),
            "superadd_ratio": mstd(sr_vals) if sr_vals else None,
            "S_Bi": {key: mstd([r["S_Bi"][key] for r in recs]) for key in recs[0]["S_Bi"]},
            "I_BB": {key: mstd([r["I_BB"][key] for r in recs]) for key in recs[0]["I_BB"]},
            "I_RB": {key: mstd([r["I_RB"][key] for r in recs]) for key in recs[0]["I_RB"]},
        })

    return {
        "chi": chi,
        "n_tot": n_tot,
        "dim": chi ** n_tot,
        "n_hor_cap": n_hor_cap,
        "bek_cap": bek_cap,
        "d_epoch": d_epoch,
        "n_seeds": n_seeds,
        "elapsed_s": time.time() - t0,
        "max_purity_err": max_purity_err,
        "bek_violations": bek_violations,
        "total_splits": total_splits,
        "stages": agg_stages,
    }


def run_multipinch_choi(chi, n_bh, n_hor_cap, stages, d_epoch, diary_site=0, n_seeds=8, base_seed=5050):
    t0 = time.time()
    max_purity_err = 0.0
    max_f_all_err = 0.0
    n_stages = len(stages)
    stage_records = [[] for _ in range(n_stages)]

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 1000 * s_idx + 29 * chi + 7 * n_bh + diary_site)
        psi_c = np.zeros([chi] + [chi] * n_bh, dtype=np.complex128)
        for i in range(chi):
            idx = [0] * (n_bh + 1)
            idx[0] = i
            idx[1 + diary_site] = i
            psi_c[tuple(idx)] = 1.0 / math.sqrt(chi)

        active_start, active_end = 0, n_bh
        B_regs = []
        R_all = []

        for k, st in enumerate(stages):
            for layer in range(d_epoch):
                psi_c = apply_brickwork_layer_subregion(
                    psi_c, layer, chi, n_bh, active_start, active_end, rng, has_ref=True
                )
            max_purity_err = max(max_purity_err, abs(1.0 - float(np.vdot(psi_c, psi_c).real)))

            B_regs.append(list(st["pinch_B"]))
            R_all.extend(list(st["emit_R"]))
            active_start, active_end = st["active_after"]
            hor_axes = list(range(active_start, active_end))
            B_all = [ax for b in B_regs for ax in b]

            f_dict = {"F(R)": petz_fidelity_fast(psi_c, chi, n_bh, R_all)}
            cum_B = []
            for i, b in enumerate(B_regs):
                cum_B.extend(b)
                label = "F(R+B_all)" if (i == len(B_regs) - 1) else f"F(R+B1..{i+1})"
                f_dict[label] = petz_fidelity_fast(psi_c, chi, n_bh, R_all + cum_B)
            f_dict["F(R+Rh)"] = petz_fidelity_fast(psi_c, chi, n_bh, R_all + hor_axes)
            f_all = petz_fidelity_fast(psi_c, chi, n_bh, R_all + B_all + hor_axes)
            f_dict["F(all)"] = f_all
            max_f_all_err = max(max_f_all_err, abs(f_all - 1.0))

            i_dict = {
                "I(A:R)": mutual_info(psi_c, [0], [1 + x for x in R_all]),
                "I(A:Rh)": mutual_info(psi_c, [0], [1 + x for x in hor_axes]),
                "I(A:B_all)": mutual_info(psi_c, [0], [1 + x for x in B_all]),
            }
            for i, b in enumerate(B_regs):
                i_dict[f"I(A:B{i+1})"] = mutual_info(psi_c, [0], [1 + x for x in b])

            stage_records[k].append({
                "F": f_dict,
                "I": i_dict,
                "n_R": len(R_all),
                "n_Ball": len(B_all),
                "n_hor": len(hor_axes),
            })

    agg_stages = []
    for k, recs in enumerate(stage_records):
        def mstd(vals):
            return {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        agg_stages.append({
            "name": stages[k]["name"],
            "n_R": recs[0]["n_R"],
            "n_Ball": recs[0]["n_Ball"],
            "n_hor": recs[0]["n_hor"],
            "F": {key: mstd([r["F"][key] for r in recs]) for key in recs[0]["F"]},
            "I": {key: mstd([r["I"][key] for r in recs]) for key in recs[0]["I"]},
        })

    return {
        "chi": chi,
        "n_bh": n_bh,
        "dim": chi ** (n_bh + 1),
        "n_hor_cap": n_hor_cap,
        "d_epoch": d_epoch,
        "diary_site": diary_site,
        "n_seeds": n_seeds,
        "elapsed_s": time.time() - t0,
        "max_purity_err": max_purity_err,
        "max_f_all_err": max_f_all_err,
        "stages": agg_stages,
    }


def main():
    t_start = time.time()
    print("=" * 98)
    print("WAVE 17 AGENT 6: Global-Haar Deep Equilibration (d=0..30) & chi=4 Multi-Stage Pinch-Off TN")
    print("=" * 98)

    # ------------------------------------------------------------------
    # TASK 1: chi=2, N_tot=12, d=0..30, n_seeds=16
    # ------------------------------------------------------------------
    print("\n>>> Running Task 1: chi=2, N_tot=12, d=0..30, n_seeds=16 ...")
    t1 = run_task1_deep_equilibration(chi=2, n_tot=12, n_hor_cap=3, max_depth=30, n_seeds=16, base_seed=42)
    hb = t1["haar_baseline"]
    print(
        f"Done in {t1['elapsed_s']:.2f}s | Pure purity err: {t1['max_purity_err']:.2e} | "
        f"Choi purity err: {t1['max_choi_purity_err']:.2e} | max|I3_pure|: {t1['max_I3_pure_err']:.2e} | "
        f"max|F_all-1|: {t1['max_f_all_err']:.2e} | Bek viol: {t1['bek_violations']}/{t1['total_splits']}"
    )
    print(
        f"Haar Baselines (n_seeds={hb['n_seeds']}): "
        f"S_Page(R=6)={hb['S_R6_page_exact']:.6f} (emp={hb['S_R6_emp_mean']:.6f}±{hb['S_R6_emp_std']:.6f})"
    )
    for nr in ["8", "7"]:
        hc = hb["cuts"][nr]
        print(
            f"  NR={nr}: F_Haar(R)={hc['F_R']['mean']:.6f}±{hc['F_R']['sem']:.6f} (sem), "
            f"F_Haar(R+Rh)={hc['F_Rh']['mean']:.6f}, F_Haar(R+B)={hc['F_RB']['mean']:.6f}, "
            f"I_AR={hc['I_AR']['mean']:.4f}, I3_ARH={hc['I3_ARH']['mean']:.4f}"
        )

    print("\n[T1-A] Deep Equilibration Table (selected depths 0..30): chi=2, N_tot=12")
    c8, c7 = t1["cuts"]["8"], t1["cuts"]["7"]
    f8h = hb["cuts"]["8"]["F_R"]["mean"]
    f7h = hb["cuts"]["7"]["F_R"]["mean"]
    sh6 = hb["S_R6_page_exact"]
    print(
        f"{'d':>2} | {'S(R=6)':>8} {'dS_Page':>8} | {'F8(R)':>9} {'dF8':>9} | "
        f"{'F7(R)':>9} {'dF7':>9} | {'I3_8':>8} {'I3_7':>8}"
    )
    print("-" * 92)
    for d in [0, 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24, 26, 28, 30]:
        sr = t1["S_R6"]["mean"][d]
        f8 = c8["F_R"]["mean"][d]
        f7 = c7["F_R"]["mean"][d]
        print(
            f"{d:2d} | {sr:8.5f} {sh6 - sr:8.5f} | {f8:9.5f} {f8h - f8:9.5f} | "
            f"{f7:9.5f} {f7h - f7:9.5f} | {c8['I3_ARH']['mean'][d]:8.4f} {c7['I3_ARH']['mean'][d]:8.4f}"
        )

    print("\n[T1-B] Scrambling Depth Markers:")
    for nr, mk in t1["d_scr"].items():
        print(
            f"  N_R={nr}: d_scr(>=0.90)={mk['d_90']}, d_scr(>=0.95)={mk['d_95']}, "
            f"d_scr(>=0.99)={mk['d_99']}, F_R(d=30)={mk['F_R_d30']:.5f}±{mk['F_R_d30_std']:.5f}, "
            f"dF(d=30)={mk['dF_d30']:.5f}"
        )

    print("\n[T1-C] Exponential Scrambling Decay Fits:")
    for name, win_dict in t1["fits"].items():
        print(f"  {name}:")
        for wlabel, fit in win_dict.items():
            if fit is None:
                print(f"    [{wlabel}] insufficient points above floor")
            else:
                nl_str = (
                    f"gamma_NLS={fit['gamma_nls']:.4f}±{fit['gamma_nls_se']:.4f} (R^2={fit['r2_nls']:.4f})"
                    if fit["gamma_nls"] is not None else "NLS failed"
                )
                print(
                    f"    [{wlabel}] n={fit['n_points']:2d} | "
                    f"gamma_OLS={fit['gamma_ols']:.4f}±{fit['gamma_ols_se']:.4f} (A={fit['A_ols']:.3f}, R^2_log={fit['r2_log']:.4f}) | "
                    f"{nl_str}"
                )

    # ------------------------------------------------------------------
    # TASK 2: chi=4, N_tot=8 (dim=65,536), n_seeds=8
    # ------------------------------------------------------------------
    print("\n" + "=" * 98)
    print(">>> Running Task 2: chi=4, N_tot=8 (dim=65,536) Multi-Stage Baby-Universe Pinch-Off (n_seeds=8)")
    print("=" * 98)

    stages_chi4_pure_3 = [
        {"name": "Epoch 1 (pinch B1, emit R1)", "pinch_B": [0], "emit_R": [6, 7], "active_after": (1, 6)},
        {"name": "Epoch 2 (pinch B2, emit R2)", "pinch_B": [1], "emit_R": [4, 5], "active_after": (2, 4)},
        {"name": "Epoch 3 (pinch B3)",          "pinch_B": [2], "emit_R": [],     "active_after": (3, 4)},
    ]
    stages_chi4_pure_2 = [
        {"name": "Epoch 1 (pinch B1, emit R1)", "pinch_B": [0], "emit_R": [6, 7], "active_after": (1, 6)},
        {"name": "Epoch 2 (pinch B2, emit R2)", "pinch_B": [1], "emit_R": [4, 5], "active_after": (2, 4)},
    ]
    stages_chi4_choi_2 = [
        {"name": "Epoch 1 (pinch B1, emit R1)", "pinch_B": [0], "emit_R": [5, 6], "active_after": (1, 5)},
        {"name": "Epoch 2 (pinch B2, emit R2)", "pinch_B": [1], "emit_R": [3, 4], "active_after": (2, 3)},
    ]
    stages_chi4_choi_3 = [
        {"name": "Epoch 1 (pinch B1, emit R1)", "pinch_B": [0], "emit_R": [5, 6], "active_after": (1, 5)},
        {"name": "Epoch 2 (pinch B2, emit R2)", "pinch_B": [1], "emit_R": [3, 4], "active_after": (2, 3)},
        {"name": "Epoch 3 (pinch B3)",          "pinch_B": [2], "emit_R": [],     "active_after": (3, 3)},
    ]

    p3 = run_multipinch_pure(chi=4, n_tot=8, n_hor_cap=2, stages=stages_chi4_pure_3, d_epoch=6, n_seeds=8)
    p2 = run_multipinch_pure(chi=4, n_tot=8, n_hor_cap=2, stages=stages_chi4_pure_2, d_epoch=6, n_seeds=8)
    c2_d1_s0 = run_multipinch_choi(chi=4, n_bh=7, n_hor_cap=2, stages=stages_chi4_choi_2, d_epoch=1, diary_site=0, n_seeds=8)
    c2_d6_s0 = run_multipinch_choi(chi=4, n_bh=7, n_hor_cap=2, stages=stages_chi4_choi_2, d_epoch=6, diary_site=0, n_seeds=8)
    c2_d6_s2 = run_multipinch_choi(chi=4, n_bh=7, n_hor_cap=2, stages=stages_chi4_choi_2, d_epoch=6, diary_site=2, n_seeds=8)
    c3_d6_s0 = run_multipinch_choi(chi=4, n_bh=7, n_hor_cap=2, stages=stages_chi4_choi_3, d_epoch=6, diary_site=0, n_seeds=8)
    c3_d6_s2 = run_multipinch_choi(chi=4, n_bh=7, n_hor_cap=2, stages=stages_chi4_choi_3, d_epoch=6, diary_site=2, n_seeds=8)

    def print_pure(title, r):
        print(
            f"\n[{title}] chi={r['chi']}, N_tot={r['n_tot']} (dim={r['dim']:,}), "
            f"S_BH_cap={r['bek_cap']:.4f}, d_epoch={r['d_epoch']}, seeds={r['n_seeds']}, time={r['elapsed_s']:.2f}s"
        )
        print(f"  Purity err: {r['max_purity_err']:.2e} | Bekenstein viol: {r['bek_violations']}/{r['total_splits']}")
        for st in r["stages"]:
            sa = f"{st['superadd_ratio']['mean']:.4f}±{st['superadd_ratio']['std']:.4f}" if st["superadd_ratio"] else "N/A"
            print(
                f"  {st['name']:28s} | n_R={st['n_R']} n_B={st['n_Ball']} n_h={st['n_hor']} | "
                f"S(R)={st['S_R']['mean']:.4f} S(B_all)={st['S_Ball']['mean']:.4f} S(Rh)={st['S_hor']['mean']:.4f} | "
                f"I(R:B_all)={st['I_R_Ball']['mean']:.4f} (ratio={sa})"
            )
            rb = ", ".join(f"{k}={v['mean']:.4f}" for k, v in st["I_RB"].items())
            bb = ", ".join(f"{k}={v['mean']:.4f}" for k, v in st["I_BB"].items())
            print(f"     {rb}" + (f" | {bb}" if bb else ""))

    def print_choi(title, r):
        print(
            f"\n[{title}] chi={r['chi']}, n_bh={r['n_bh']} (dim={r['dim']:,}), "
            f"d_epoch={r['d_epoch']}, diary_site={r['diary_site']}, seeds={r['n_seeds']}, time={r['elapsed_s']:.2f}s"
        )
        print(f"  Purity err: {r['max_purity_err']:.2e} | max|F_all-1|: {r['max_f_all_err']:.2e}")
        for st in r["stages"]:
            fs = " | ".join(f"{k}={v['mean']:.5f}" for k, v in st["F"].items())
            ins = ", ".join(f"{k}={v['mean']:.4f}" for k, v in st["I"].items())
            print(f"  {st['name']:28s} (n_R={st['n_R']}, n_B={st['n_Ball']}, n_h={st['n_hor']}): {fs}")
            print(f"     {ins}")

    print_pure("chi4-Pure-3B", p3)
    print_pure("chi4-Pure-2B", p2)
    print_choi("chi4-Choi-2B-d1-site0", c2_d1_s0)
    print_choi("chi4-Choi-2B-d6-site0", c2_d6_s0)
    print_choi("chi4-Choi-2B-d6-site2", c2_d6_s2)
    print_choi("chi4-Choi-3B-d6-site0", c3_d6_s0)
    print_choi("chi4-Choi-3B-d6-site2", c3_d6_s2)

    all_out = {
        "task1_chi2_deep_d30": t1,
        "task2_chi4_multipinch": {
            "pure_3B_d6": p3,
            "pure_2B_d6": p2,
            "choi_2B_d1_site0": c2_d1_s0,
            "choi_2B_d6_site0": c2_d6_s0,
            "choi_2B_d6_site2": c2_d6_s2,
            "choi_3B_d6_site0": c3_d6_s0,
            "choi_3B_d6_site2": c3_d6_s2,
        },
        "total_runtime_s": time.time() - t_start,
    }
    out_path = "/working_dir/c_bb0fa04914ccc2cc/wave17_agent6_results.json"
    with open(out_path, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nTotal runtime: {all_out['total_runtime_s']:.2f}s | Saved results to {out_path}")


if __name__ == "__main__":
    main()
