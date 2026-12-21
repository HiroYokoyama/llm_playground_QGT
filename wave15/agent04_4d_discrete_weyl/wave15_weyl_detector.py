#!/usr/bin/env python3
"""
Wave 15 Agent 4: 4D Discrete Weyl Curvature Detector
Strictly coordinate-free (order-theoretic) observables computed solely from causal matrix C.

Ensembles:
  - 4D Minkowski causal diamond (tau=1.0, K=0)
  - 4D Vacuum Kasner p=(-1/3, 2/3, 2/3), R=0, R_ab=0, K=64/(27 t^4)
    at t_center in {1.50, 1.00, 0.70, 0.60}

All observables are computed strictly from the boolean causal matrix C.
"""

import argparse
import csv
import multiprocessing as mp
import time
import numpy as np
from scipy.special import gamma
from scipy.stats import skew, kurtosis, ttest_ind, mannwhitneyu


# ---------------------------------------------------------------------------
# Precomputed Myrheim-Meyer inversion table for d in [2.0, 6.5]
# ---------------------------------------------------------------------------
_MM_D_GRID = np.linspace(2.0, 6.5, 901)
_MM_R_GRID = gamma(_MM_D_GRID + 1.0) * gamma(0.5 * _MM_D_GRID) / (2.0 * gamma(1.5 * _MM_D_GRID))
# _MM_R_GRID is strictly decreasing; reverse for np.interp
_MM_R_REV = _MM_R_GRID[::-1]
_MM_D_REV = _MM_D_GRID[::-1]


def invert_mm_r(r_arr):
    """Invert Myrheim-Meyer ordering fraction r -> d."""
    return np.interp(r_arr, _MM_R_REV, _MM_D_REV)


# ---------------------------------------------------------------------------
# Kasner exact support-function table
# ---------------------------------------------------------------------------
def build_kasner_table(t_max, n_angles=19, n_s=4001):
    """
    For Kasner p=(-1/3, 2/3, 2/3):
      ds^2 = -dt^2 + t^(-2/3) dx^2 + t^(4/3) (dy^2 + dz^2)
    Support function integral:
      h(t1, t2; theta) = F(t2; theta) - F(t1; theta)
      F(t; theta) = int_0^(t^(1/3)) 3 * sqrt(s^6 cos^2(theta) + sin^2(theta)) ds
    """
    thetas = np.linspace(0.0, np.pi / 2.0, n_angles + 2)[1:-1]
    ct = np.cos(thetas)
    st = np.sin(thetas)
    s_grid = np.linspace(0.0, t_max ** (1.0 / 3.0), n_s)
    integrand = 3.0 * np.sqrt((s_grid ** 6)[:, None] * (ct ** 2)[None, :] + (st ** 2)[None, :])
    ds = s_grid[1] - s_grid[0]
    F_grid = np.zeros_like(integrand)
    F_grid[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * ds, axis=0)
    return thetas, ct, st, s_grid, F_grid


def eval_F_table(t, s_grid, F_grid):
    s = np.cbrt(t)
    out = np.empty((len(t), F_grid.shape[1]), dtype=np.float64)
    for m in range(F_grid.shape[1]):
        out[:, m] = np.interp(s, s_grid, F_grid[:, m])
    return out


# ---------------------------------------------------------------------------
# Exact causal diamond sprinkling
# ---------------------------------------------------------------------------
def sample_minkowski_diamond(N, tau, rng):
    """Exact uniform sprinkling in 4D Minkowski causal diamond of proper time tau."""
    half = 0.5 * tau
    # Marginal density of t in [-half, half] is proportional to (half - |t|)^3
    # Inverse CDF for u = half - |t|:
    u = rng.random(N)
    sign = np.where(rng.random(N) < 0.5, -1.0, 1.0)
    # P(t_dist <= d) = 1 - (1 - d/half)^4  => d = half * (1 - (1 - u)^(1/4))
    r_max = half * (rng.random(N) ** 0.25)  # radius from tip in time
    ts = sign * (half - r_max)
    # Uniformly in 3-ball of radius r_max
    rad = r_max * (rng.random(N) ** (1.0 / 3.0))
    cos_t = 2.0 * rng.random(N) - 1.0
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    phi = 2.0 * np.pi * rng.random(N)
    xs = rad * sin_t * np.cos(phi)
    ys = rad * sin_t * np.sin(phi)
    zs = rad * cos_t

    order = np.argsort(ts)
    ts = ts[order]; xs = xs[order]; ys = ys[order]; zs = zs[order]

    # Build exact causal matrix C (strictly upper triangular)
    C = np.zeros((N, N), dtype=bool)
    for i in range(N - 1):
        dt = ts[i + 1:] - ts[i]
        dx = xs[i + 1:] - xs[i]
        dy = ys[i + 1:] - ys[i]
        dz = zs[i + 1:] - zs[i]
        C[i, i + 1:] = (dx * dx + dy * dy + dz * dz) <= (dt * dt)
    return C


def sample_kasner_diamond(N, tau, t_c, rng, table_cache=None):
    """Exact uniform sprinkling (wrt sqrt(-g) = t) in 4D Kasner causal diamond."""
    t_p = t_c - 0.5 * tau
    t_q = t_c + 0.5 * tau
    if table_cache is None:
        table_cache = build_kasner_table(t_q + 0.05)
    thetas, ct, st, s_grid, F_grid = table_cache

    tg = np.linspace(t_p, t_q, 501)
    hx = np.minimum(0.75 * (tg ** (4.0 / 3.0) - t_p ** (4.0 / 3.0)),
                    0.75 * (t_q ** (4.0 / 3.0) - tg ** (4.0 / 3.0)))
    hr = np.minimum(3.0 * (tg ** (1.0 / 3.0) - t_p ** (1.0 / 3.0)),
                    3.0 * (t_q ** (1.0 / 3.0) - tg ** (1.0 / 3.0)))
    w = tg * (2.0 * hx) * (np.pi * hr * hr)
    cdf = np.zeros_like(tg)
    cdf[1:] = np.cumsum(0.5 * (w[:-1] + w[1:]) * (tg[1] - tg[0]))
    cdf /= cdf[-1]

    Fp = eval_F_table(np.array([t_p]), s_grid, F_grid)[0]
    Fq = eval_F_table(np.array([t_q]), s_grid, F_grid)[0]

    ts_list, xs_list, ys_list, zs_list = [], [], [], []
    n_got = 0
    while n_got < N:
        batch = int(max(1.8 * (N - n_got), 600))
        tb = np.interp(rng.random(batch), cdf, tg)
        Xb = np.minimum(0.75 * (tb ** (4.0 / 3.0) - t_p ** (4.0 / 3.0)),
                        0.75 * (t_q ** (4.0 / 3.0) - tb ** (4.0 / 3.0)))
        Rb = np.minimum(3.0 * (tb ** (1.0 / 3.0) - t_p ** (1.0 / 3.0)),
                        3.0 * (t_q ** (1.0 / 3.0) - tb ** (1.0 / 3.0)))
        xb = (2.0 * rng.random(batch) - 1.0) * Xb
        rad = Rb * np.sqrt(rng.random(batch))
        phi = 2.0 * np.pi * rng.random(batch)
        yb = rad * np.cos(phi)
        zb = rad * np.sin(phi)
        ax = np.abs(xb)

        Fb = eval_F_table(tb, s_grid, F_grid)
        lhs = ax[:, None] * ct[None, :] + rad[:, None] * st[None, :]
        ok = (np.all(lhs <= (Fb - Fp[None, :]) + 1e-12, axis=1) &
              np.all(lhs <= (Fq[None, :] - Fb) + 1e-12, axis=1))
        idx = np.nonzero(ok)[0]
        if len(idx) > 0:
            take = idx[:N - n_got]
            ts_list.append(tb[take])
            xs_list.append(xb[take])
            ys_list.append(yb[take])
            zs_list.append(zb[take])
            n_got += len(take)

    ts = np.concatenate(ts_list)
    xs = np.concatenate(xs_list)
    ys = np.concatenate(ys_list)
    zs = np.concatenate(zs_list)

    order = np.argsort(ts)
    ts = ts[order]; xs = xs[order]; ys = ys[order]; zs = zs[order]

    hx_pts = 0.75 * (ts ** (4.0 / 3.0))
    hr_pts = 3.0 * (ts ** (1.0 / 3.0))
    F_pts = eval_F_table(ts, s_grid, F_grid)

    C = np.zeros((N, N), dtype=bool)
    for i in range(N - 1):
        dt_hx = hx_pts[i + 1:] - hx_pts[i]
        dt_hr = hr_pts[i + 1:] - hr_pts[i]
        dx = np.abs(xs[i + 1:] - xs[i])
        dy = ys[i + 1:] - ys[i]
        dz = zs[i + 1:] - zs[i]
        r2 = dy * dy + dz * dz
        cand = (dx <= dt_hx) & (r2 <= dt_hr * dt_hr)
        if not np.any(cand):
            continue
        cidx = np.nonzero(cand)[0]
        dx_c = dx[cidx]
        r2_c = r2[cidx]
        hx_c = dt_hx[cidx]
        hr_c = dt_hr[cidx]
        ell = (dx_c / hx_c) ** 2 + r2_c / (hr_c * hr_c)
        sure = ell <= 1.0
        if np.any(sure):
            C[i, i + 1 + cidx[sure]] = True
        amb = ~sure
        if np.any(amb):
            aidx = cidx[amb]
            r_a = np.sqrt(r2_c[amb])
            lhs = dx_c[amb][:, None] * ct[None, :] + r_a[:, None] * st[None, :]
            rhs = F_pts[i + 1 + aidx] - F_pts[i][None, :]
            ok = np.all(lhs <= rhs + 1e-12, axis=1)
            if np.any(ok):
                C[i, i + 1 + aidx[ok]] = True
    return C


# ---------------------------------------------------------------------------
# Purely order-theoretic (coordinate-free) observable extraction from C
# ---------------------------------------------------------------------------
def _safe_skew(x):
    if len(x) < 4 or np.std(x) < 1e-12:
        return 0.0
    return float(skew(x, bias=False))


def _safe_kurt(x):
    if len(x) < 5 or np.std(x) < 1e-12:
        return 0.0
    return float(kurtosis(x, fisher=True, bias=False))


def compute_observables(C, rng):
    """
    Compute suite (a)-(d) + controls strictly from boolean strictly-upper-triangular
    causal matrix C (already topologically sorted).
    """
    N = C.shape[0]
    obs = {}

    # A2 = C^2 gives exact Alexandrov interval cardinality k = |I(i,j)| for C[i,j]=1
    Cf = C.astype(np.float32)
    A2 = Cf @ Cf
    A2_int = np.rint(A2).astype(np.int32)

    # Extract all causal pairs and their interval cardinalities
    ci, cj = np.nonzero(C)
    k_vals = A2_int[ci, cj]
    n_rel = len(k_vals)
    r_global = n_rel / (0.5 * N * (N - 1))
    obs["n_rel"] = float(n_rel)
    obs["r_global"] = float(r_global)

    # (a) Global interval abundances N_k and ratios N_k / N_0
    max_k_count = 6
    Nk = np.bincount(k_vals[k_vals < max_k_count], minlength=max_k_count).astype(np.float64)
    N0 = max(Nk[0], 1.0)
    obs["n_links"] = float(Nk[0])
    obs["link_frac"] = float(Nk[0] / max(n_rel, 1))
    for k in range(1, 5):
        obs[f"N{k}_N0"] = float(Nk[k] / N0)
    obs["N2_N1"] = float(Nk[2] / max(Nk[1], 1.0))
    obs["N3_N2"] = float(Nk[3] / max(Nk[2], 1.0))
    obs["N4_N3"] = float(Nk[4] / max(Nk[3], 1.0))

    # 4D Benincasa-Dowker action (scalar curvature sanity check)
    # B^(4) = (4/sqrt(6)) * (N - N0 + 9*N1 - 16*N2 + 8*N3), normalized by sqrt(N)
    bd_raw = (4.0 / np.sqrt(6.0)) * (N - Nk[0] + 9.0 * Nk[1] - 16.0 * Nk[2] + 8.0 * Nk[3])
    obs["bd_action_norm"] = float(bd_raw / np.sqrt(N))

    # Motif split of N_2 intervals: 4-chain (a<b) vs 2-antichain/diamond (a||b)
    mask_k2 = (k_vals == 2)
    i2 = ci[mask_k2]
    j2 = cj[mask_k2]
    if len(i2) > 4000:
        sel = rng.choice(len(i2), size=4000, replace=False)
        i2 = i2[sel]; j2 = j2[sel]
    n2_chain = 0
    for u, v in zip(i2, j2):
        # intervening elements: C[u, :] & C[:, v]
        mid = np.nonzero(C[u] & C[:, v])[0]
        if len(mid) == 2:
            a, b = mid[0], mid[1]
            if C[a, b] or C[b, a]:
                n2_chain += 1
    obs["f2_chain"] = float(n2_chain / max(len(i2), 1))

    # (c) Link-degree distribution higher cumulants
    L = C & (A2_int == 0)
    d_in = L.sum(axis=0).astype(np.float64)   # past link degree
    d_out = L.sum(axis=1).astype(np.float64)  # future link degree
    d_tot = d_in + d_out
    d_asym = d_out - d_in

    obs["d_in_mean"] = float(np.mean(d_in))
    obs["d_in_std"] = float(np.std(d_in))
    obs["d_in_skew"] = _safe_skew(d_in)
    obs["d_in_kurt"] = _safe_kurt(d_in)
    obs["d_out_mean"] = float(np.mean(d_out))
    obs["d_out_std"] = float(np.std(d_out))
    obs["d_out_skew"] = _safe_skew(d_out)
    obs["d_out_kurt"] = _safe_kurt(d_out)
    obs["d_tot_std"] = float(np.std(d_tot))
    obs["d_tot_skew"] = _safe_skew(d_tot)
    obs["d_tot_kurt"] = _safe_kurt(d_tot)
    obs["d_asym_std"] = float(np.std(d_asym))
    obs["d_asym_skew"] = _safe_skew(d_asym)
    obs["d_asym_kurt"] = _safe_kurt(d_asym)
    obs["d_inout_corr"] = float(np.corrcoef(d_in, d_out)[0, 1])

    # Interior (bulk) link degrees: exclude bottom 10% and top 10% by causal volume
    past_vol = C.sum(axis=0).astype(np.float64)
    fut_vol = C.sum(axis=1).astype(np.float64)
    bulk = (past_vol >= 0.05 * N) & (fut_vol >= 0.05 * N)
    if bulk.sum() >= 50:
        d_in_b = d_in[bulk]; d_out_b = d_out[bulk]; d_tot_b = d_tot[bulk]; d_as_b = d_asym[bulk]
        obs["d_bulk_tot_mean"] = float(np.mean(d_tot_b))
        obs["d_bulk_tot_std"] = float(np.std(d_tot_b))
        obs["d_bulk_tot_skew"] = _safe_skew(d_tot_b)
        obs["d_bulk_tot_kurt"] = _safe_kurt(d_tot_b)
        obs["d_bulk_asym_std"] = float(np.std(d_as_b))
        obs["d_bulk_asym_skew"] = _safe_skew(d_as_b)
        obs["d_bulk_inout_corr"] = float(np.corrcoef(d_in_b, d_out_b)[0, 1])
    else:
        for k in ["d_bulk_tot_mean", "d_bulk_tot_std", "d_bulk_tot_skew",
                  "d_bulk_tot_kurt", "d_bulk_asym_std", "d_bulk_asym_skew", "d_bulk_inout_corr"]:
            obs[k] = 0.0

    # (b) Longest chains, layer heights, multiplicity, middle-layer antichain & overlap anisotropy
    # DP in topological order for longest path length and log-multiplicity
    h_past = np.ones(N, dtype=np.int32)
    logc_past = np.zeros(N, dtype=np.float64)  # log(# longest chains ending at j)
    for j in range(1, N):
        preds = np.nonzero(C[:j, j])[0]
        if len(preds) > 0:
            hp = h_past[preds]
            m = hp.max()
            h_past[j] = m + 1
            best = preds[hp == m]
            if len(best) == 1:
                logc_past[j] = logc_past[best[0]]
            else:
                lc = logc_past[best]
                mx = lc.max()
                logc_past[j] = mx + np.log(np.sum(np.exp(lc - mx)))

    h_fut = np.ones(N, dtype=np.int32)
    logc_fut = np.zeros(N, dtype=np.float64)
    for i in range(N - 2, -1, -1):
        succs = np.nonzero(C[i, i + 1:])[0] + (i + 1)
        if len(succs) > 0:
            hf = h_fut[succs]
            m = hf.max()
            h_fut[i] = m + 1
            best = succs[hf == m]
            if len(best) == 1:
                logc_fut[i] = logc_fut[best[0]]
            else:
                lc = logc_fut[best]
                mx = lc.max()
                logc_fut[i] = mx + np.log(np.sum(np.exp(lc - mx)))

    L_max = int(h_past.max())
    h_tot = h_past + h_fut - 1
    logc_tot = logc_past + logc_fut

    obs["L_max"] = float(L_max)
    obs["h_tot_mean"] = float(np.mean(h_tot))
    obs["h_tot_std"] = float(np.std(h_tot))
    obs["h_tot_skew"] = _safe_skew(h_tot)
    obs["h_tot_kurt"] = _safe_kurt(h_tot)

    # Longest-chain multiplicity across elements achieving L_max (and overall)
    on_longest = (h_tot == L_max)
    if on_longest.sum() > 0:
        lc_long = logc_tot[on_longest]
        # Total number of longest chains = logsumexp over maximal elements achieving L_max
        max_els = np.nonzero(h_past == L_max)[0]
        lcp_m = logc_past[max_els]
        mx = lcp_m.max()
        obs["log_num_longest_chains"] = float(mx + np.log(np.sum(np.exp(lcp_m - mx))))
        obs["n_on_longest"] = float(on_longest.sum())
    else:
        obs["log_num_longest_chains"] = 0.0
        obs["n_on_longest"] = 0.0
    obs["logc_past_std"] = float(np.std(logc_past))
    obs["logc_fut_std"] = float(np.std(logc_fut))
    obs["logc_diff_std"] = float(np.std(logc_past - logc_fut))
    obs["logc_diff_skew"] = _safe_skew(logc_past - logc_fut)

    # Maximal antichain by past height (fixed h_past = mid_layer)
    layer_counts = np.bincount(h_past)
    max_width = int(layer_counts.max())
    obs["max_layer_width"] = float(max_width)
    obs["max_layer_height_frac"] = float(np.argmax(layer_counts) / max(L_max, 1))

    # Extract middle antichain A_mid: elements with h_past == L_max // 2
    mid_h = L_max // 2
    A_mid = np.nonzero(h_past == mid_h)[0]
    obs["mid_ac_size"] = float(len(A_mid))
    if len(A_mid) >= 20:
        hf_mid = h_fut[A_mid].astype(np.float64)
        obs["mid_ac_hfut_std"] = float(np.std(hf_mid))
        obs["mid_ac_hfut_skew"] = _safe_skew(hf_mid)
        obs["mid_ac_hfut_kurt"] = _safe_kurt(hf_mid)
        pv_mid = past_vol[A_mid]
        fv_mid = fut_vol[A_mid]
        obs["mid_ac_past_vol_cv"] = float(np.std(pv_mid) / max(np.mean(pv_mid), 1.0))
        obs["mid_ac_fut_vol_cv"] = float(np.std(fv_mid) / max(np.mean(fv_mid), 1.0))
        obs["mid_ac_vol_asym_std"] = float(np.std(fv_mid - pv_mid) / N)
        obs["mid_ac_d_tot_std"] = float(np.std(d_tot[A_mid]))
        obs["mid_ac_d_tot_kurt"] = _safe_kurt(d_tot[A_mid])

        # Purely order-theoretic past/future Jaccard overlap & spectral anisotropy on A_mid
        if len(A_mid) > 250:
            sub_mid = rng.choice(A_mid, size=250, replace=False)
        else:
            sub_mid = A_mid
        m = len(sub_mid)
        P_sub = C[:, sub_mid].astype(np.float32)  # (N, m)
        F_sub = C[sub_mid, :].astype(np.float32)  # (m, N)
        I_past = P_sub.T @ P_sub  # (m, m) common past sizes
        I_fut = F_sub @ F_sub.T   # (m, m) common future sizes
        vp = np.diag(I_past)
        vf = np.diag(I_fut)
        U_past = vp[:, None] + vp[None, :] - I_past
        U_fut = vf[:, None] + vf[None, :] - I_fut
        J_past = np.where(U_past > 0, I_past / np.maximum(U_past, 1.0), 0.0)
        J_fut = np.where(U_fut > 0, I_fut / np.maximum(U_fut, 1.0), 0.0)

        iu = np.triu_indices(m, k=1)
        jp = J_past[iu]
        jf = J_fut[iu]
        obs["mid_Jpast_mean"] = float(np.mean(jp))
        obs["mid_Jpast_std"] = float(np.std(jp))
        obs["mid_Jpast_skew"] = _safe_skew(jp)
        obs["mid_Jpast_kurt"] = _safe_kurt(jp)
        obs["mid_Jfut_mean"] = float(np.mean(jf))
        obs["mid_Jfut_std"] = float(np.std(jf))
        obs["mid_Jdiff_std"] = float(np.std(jp - jf))
        obs["mid_Jdiff_skew"] = _safe_skew(jp - jf)
        obs["mid_Jdiff_kurt"] = _safe_kurt(jp - jf)
        if np.std(jp) > 1e-12 and np.std(jf) > 1e-12:
            obs["mid_J_pf_corr"] = float(np.corrcoef(jp, jf)[0, 1])
        else:
            obs["mid_J_pf_corr"] = 0.0

        # Spectral anisotropy of centered past/future overlap matrices (purely order-theoretic!)
        # Leading non-trivial eigenvalues of J_past and J_fut capture 3D spatial quadrupole deformation
        Jp_c = J_past - np.mean(J_past, axis=0, keepdims=True) - np.mean(J_past, axis=1, keepdims=True) + np.mean(J_past)
        Jf_c = J_fut - np.mean(J_fut, axis=0, keepdims=True) - np.mean(J_fut, axis=1, keepdims=True) + np.mean(J_fut)
        ep = np.sort(np.linalg.eigvalsh(Jp_c))[::-1][:6]
        ef = np.sort(np.linalg.eigvalsh(Jf_c))[::-1][:6]
        # Top-3 spatial axis eigenvalues ratio (measures quadrupole anisotropy in 3D space!)
        obs["spec_past_l1_l3"] = float(ep[0] / max(ep[2], 1e-6))
        obs["spec_past_l1_mean23"] = float(ep[0] / max(0.5 * (ep[1] + ep[2]), 1e-6))
        obs["spec_past_top3_cv"] = float(np.std(ep[:3]) / max(np.mean(ep[:3]), 1e-6))
        obs["spec_fut_l1_l3"] = float(ef[0] / max(ef[2], 1e-6))
        obs["spec_fut_l1_mean23"] = float(ef[0] / max(0.5 * (ef[1] + ef[2]), 1e-6))
        obs["spec_fut_top3_cv"] = float(np.std(ef[:3]) / max(np.mean(ef[:3]), 1e-6))
        obs["spec_pf_diff_l1_l3"] = float(obs["spec_past_l1_l3"] - obs["spec_fut_l1_l3"])
    else:
        for k in ["mid_ac_hfut_std", "mid_ac_hfut_skew", "mid_ac_hfut_kurt",
                  "mid_ac_past_vol_cv", "mid_ac_fut_vol_cv", "mid_ac_vol_asym_std",
                  "mid_ac_d_tot_std", "mid_ac_d_tot_kurt",
                  "mid_Jpast_mean", "mid_Jpast_std", "mid_Jpast_skew", "mid_Jpast_kurt",
                  "mid_Jfut_mean", "mid_Jfut_std", "mid_Jdiff_std", "mid_Jdiff_skew", "mid_Jdiff_kurt",
                  "mid_J_pf_corr", "spec_past_l1_l3", "spec_past_l1_mean23", "spec_past_top3_cv",
                  "spec_fut_l1_l3", "spec_fut_l1_mean23", "spec_fut_top3_cv", "spec_pf_diff_l1_l3"]:
            obs[k] = 0.0

    # Also compute greedy maximal antichain on symmetric middle slice (h_past == h_fut)
    sym_idx = np.nonzero(np.abs(h_past - h_fut) <= 1)[0]
    if len(sym_idx) >= 20:
        obs["sym_slice_h_std"] = float(np.std(h_past[sym_idx]))
        obs["sym_slice_vol_asym_std"] = float(np.std(fut_vol[sym_idx] - past_vol[sym_idx]) / N)
        obs["sym_slice_logc_diff_std"] = float(np.std(logc_past[sym_idx] - logc_fut[sym_idx]))
    else:
        obs["sym_slice_h_std"] = 0.0
        obs["sym_slice_vol_asym_std"] = 0.0
        obs["sym_slice_logc_diff_std"] = 0.0

    # (d) Sub-diamond Myrheim-Meyer dimension variance & (a) sub-diamond N_k/N_0 variance/skewness
    # Fixed-cardinality window: k in [120, 220] (large enough for low shot noise, plentiful in N=3000)
    sub_mask = (k_vals >= 120) & (k_vals <= 220)
    sub_indices = np.nonzero(sub_mask)[0]
    n_sub_target = 250
    if len(sub_indices) > n_sub_target:
        chosen = rng.choice(sub_indices, size=n_sub_target, replace=False)
    else:
        chosen = sub_indices

    sub_r = []
    sub_dmm = []
    sub_k = []
    sub_n1n0 = []
    sub_n2n0 = []
    sub_n3n0 = []
    sub_n4n0 = []
    sub_lfrac = []
    sub_bd = []

    for idx in chosen:
        u = ci[idx]
        v = cj[idx]
        els = np.nonzero(C[u] & C[:, v])[0]
        k = len(els)
        if k < 100:
            continue
        Cs = C[np.ix_(els, els)]
        n_rel_s = int(Cs.sum())
        r_s = n_rel_s / (0.5 * k * (k - 1))
        d_s = float(invert_mm_r(np.array([r_s]))[0])
        Csf = Cs.astype(np.float32)
        A2s = np.rint(Csf @ Csf).astype(np.int32)
        ks = A2s[Cs]
        Nks = np.bincount(ks[ks < 5], minlength=5).astype(np.float64)
        n0s = max(Nks[0], 1.0)

        sub_k.append(k)
        sub_r.append(r_s)
        sub_dmm.append(d_s)
        sub_n1n0.append(Nks[1] / n0s)
        sub_n2n0.append(Nks[2] / n0s)
        sub_n3n0.append(Nks[3] / n0s)
        sub_n4n0.append(Nks[4] / n0s)
        sub_lfrac.append(Nks[0] / max(n_rel_s, 1))
        bd_s = (4.0 / np.sqrt(6.0)) * (k - Nks[0] + 9.0 * Nks[1] - 16.0 * Nks[2] + 8.0 * Nks[3]) / np.sqrt(k)
        sub_bd.append(bd_s)

    sub_k = np.array(sub_k, dtype=np.float64)
    sub_r = np.array(sub_r, dtype=np.float64)
    sub_dmm = np.array(sub_dmm, dtype=np.float64)
    sub_n1n0 = np.array(sub_n1n0, dtype=np.float64)
    sub_n2n0 = np.array(sub_n2n0, dtype=np.float64)
    sub_n3n0 = np.array(sub_n3n0, dtype=np.float64)
    sub_n4n0 = np.array(sub_n4n0, dtype=np.float64)
    sub_lfrac = np.array(sub_lfrac, dtype=np.float64)
    sub_bd = np.array(sub_bd, dtype=np.float64)

    if len(sub_dmm) >= 30:
        # Linearly residualize sub_dmm and sub_r against sub_k within this diamond
        ck = sub_k - np.mean(sub_k)
        denom = np.sum(ck * ck) + 1e-12
        dmm_res = sub_dmm - (np.mean(sub_dmm) + (np.sum(ck * (sub_dmm - np.mean(sub_dmm))) / denom) * ck)
        r_res = sub_r - (np.mean(sub_r) + (np.sum(ck * (sub_r - np.mean(sub_r))) / denom) * ck)

        obs["sub_dmm_mean"] = float(np.mean(sub_dmm))
        obs["sub_dmm_var"] = float(np.var(sub_dmm))
        obs["sub_dmm_res_var"] = float(np.var(dmm_res))
        obs["sub_dmm_skew"] = _safe_skew(dmm_res)
        obs["sub_dmm_kurt"] = _safe_kurt(dmm_res)
        obs["sub_r_var"] = float(np.var(r_res))
        obs["sub_r_skew"] = _safe_skew(r_res)

        obs["sub_lfrac_var"] = float(np.var(sub_lfrac))
        obs["sub_bd_var"] = float(np.var(sub_bd))
        obs["sub_n1n0_var"] = float(np.var(sub_n1n0))
        obs["sub_n1n0_skew"] = _safe_skew(sub_n1n0)
        obs["sub_n2n0_var"] = float(np.var(sub_n2n0))
        obs["sub_n2n0_skew"] = _safe_skew(sub_n2n0)
        obs["sub_n3n0_var"] = float(np.var(sub_n3n0))
        obs["sub_n3n0_skew"] = _safe_skew(sub_n3n0)
        obs["sub_n4n0_var"] = float(np.var(sub_n4n0))
        obs["sub_n4n0_skew"] = _safe_skew(sub_n4n0)
    else:
        for k in ["sub_dmm_mean", "sub_dmm_var", "sub_dmm_res_var", "sub_dmm_skew", "sub_dmm_kurt",
                  "sub_r_var", "sub_r_skew", "sub_lfrac_var", "sub_bd_var",
                  "sub_n1n0_var", "sub_n1n0_skew", "sub_n2n0_var", "sub_n2n0_skew",
                  "sub_n3n0_var", "sub_n3n0_skew", "sub_n4n0_var", "sub_n4n0_skew"]:
            obs[k] = 0.0

    # Also compute a second global Myrheim-Meyer dimension estimate from r_global
    obs["d_mm_global"] = float(invert_mm_r(np.array([r_global]))[0])

    return obs


# ---------------------------------------------------------------------------
# Worker for multiprocessing
# ---------------------------------------------------------------------------
_WORKER_TABLES = {}


def _run_one(args):
    ensemble_name, t_c, N, tau, seed = args
    rng = np.random.default_rng(seed)
    if t_c is None:
        C = sample_minkowski_diamond(N, tau, rng)
    else:
        if t_c not in _WORKER_TABLES:
            _WORKER_TABLES[t_c] = build_kasner_table(t_c + 0.5 * tau + 0.05)
        C = sample_kasner_diamond(N, tau, t_c, rng, table_cache=_WORKER_TABLES[t_c])
    obs = compute_observables(C, rng)
    obs["ensemble"] = ensemble_name
    obs["t_c"] = -1.0 if t_c is None else float(t_c)
    obs["K"] = 0.0 if t_c is None else float(64.0 / (27.0 * t_c ** 4))
    obs["seed"] = seed
    return obs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=3000)
    parser.add_argument("--M", type=int, default=40)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--procs", type=int, default=2)
    parser.add_argument("--out", type=str, default="wave15_weyl_results.csv")
    args = parser.parse_args()

    ensembles = [
        ("minkowski", None),
        ("kasner_tc1.5", 1.50),
        ("kasner_tc1.0", 1.00),
        ("kasner_tc0.7", 0.70),
        ("kasner_tc0.6", 0.60),
    ]

    jobs = []
    base_seed = 20261221
    for e_idx, (name, tc) in enumerate(ensembles):
        for m in range(args.M):
            jobs.append((name, tc, args.N, args.tau, base_seed + e_idx * 10000 + m))

    print(f"Running Wave 15 Weyl detector: N={args.N}, M={args.M}, tau={args.tau}, "
          f"{len(ensembles)} ensembles, total={len(jobs)} realizations, procs={args.procs}")
    t0 = time.time()
    if args.procs > 1:
        with mp.Pool(processes=args.procs) as pool:
            results = pool.map(_run_one, jobs, chunksize=4)
    else:
        results = [_run_one(j) for j in jobs]
    elapsed = time.time() - t0
    print(f"Completed {len(results)} realizations in {elapsed:.1f}s ({elapsed/len(results):.2f}s/realization)")

    # Save CSV
    meta_cols = ["ensemble", "t_c", "K", "seed"]
    obs_cols = sorted([k for k in results[0].keys() if k not in meta_cols])
    fieldnames = meta_cols + obs_cols
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved results to {args.out} ({len(obs_cols)} observable columns)")


if __name__ == "__main__":
    main()
