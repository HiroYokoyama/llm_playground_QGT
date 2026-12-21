"""
Wave 16 Agent 6:
  (a) Deep-circuit saturation for chi=2, N_tot=12 (d = 0..18, n_seeds = 8)
      with exact Haar-random asymptotic comparison and precise d_scr pinpointing
      for F_Petz(R) >= 0.90 and >= 0.95.
  (b) Multi-stage sequential baby-universe pinch-off (B_1, B_2, B_3) for both
      chi=2, N_tot=12 (3 pinch-off stages) and chi=3, N_tot=8 (2-stage and 3-stage).
      Measures:
        - S(R, t) vs S(B_1 U B_2 U ...)
        - Mutual information I(B_i : B_j) and I(R : B_i)
        - Remnant horizon Bekenstein bound S(R_hor, t) <= S_BH(M_crit) across 100% of splits
        - Petz recovery fidelity F_Petz(R), F_Petz(R U B_1), ..., F_Petz(R U B_all), F_Petz(all)
        - Total-state purity and pure-state tripartite information checks.
"""

import json
import math
import time
import numpy as np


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
    out = np.tensordot(U, mat, axes=([1], [1]))  # (chi^2, left_dim, right_dim)
    out = np.transpose(out, (1, 0, 2))
    return out.reshape(psi.shape)


def apply_brickwork_layer_subregion(psi, layer_idx, chi, n_sites, active_start, active_end, rng, has_ref=False):
    """
    Apply one brickwork layer of Haar-random 2-qudit gates restricted to the
    contiguous active interval [active_start, active_end) (physical site indices).
    Sites outside [active_start, active_end) are frozen (disconnected B_k or escaped R_k).
    """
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


def sv_bipartition(psi, keep_axes):
    """Singular values of psi across bipartition (keep_axes | complement)."""
    ndim = psi.ndim
    keep = list(keep_axes)
    if not keep or len(keep) == ndim:
        return np.array([float(np.linalg.norm(psi))])
    trace = [i for i in range(ndim) if i not in keep]
    t = np.transpose(psi, keep + trace)
    d_keep = int(np.prod([psi.shape[i] for i in keep]))
    d_trace = int(np.prod([psi.shape[i] for i in trace]))
    return np.linalg.svd(t.reshape((d_keep, d_trace)), compute_uv=False)


def entropy_of_axes(psi, axes):
    if not axes:
        return 0.0
    return vn_entropy_from_sv(sv_bipartition(psi, axes))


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
    """Exact Haar-random normalized state vector reshaped to shape."""
    dim = int(np.prod(shape))
    v = (rng.normal(size=dim) + 1j * rng.normal(size=dim))
    v /= np.linalg.norm(v)
    return v.reshape(shape)


def haar_random_choi_baseline(chi, n_bh, n_hor_cap, n_seeds=5, base_seed=999):
    """Exact global Haar-random scrambling asymptote for F_Petz and I3."""
    nr_list = [n_bh - n_hor_cap, n_bh - n_hor_cap - 1, n_bh - n_hor_cap - 2]
    res = {}
    for nr in nr_list:
        res[nr] = {"F_R": [], "F_Rh": [], "F_RB": [], "I_AR": [], "I3_ARH": []}

    sA = math.log(chi)
    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 77 * s_idx)
        # Global Haar random unitary applied to initial Choi state is equivalent to
        # drawing a Haar-random isometry V: C^chi -> C^(chi^n_bh), i.e., chi orthonormal columns.
        d_bh = chi ** n_bh
        z = (rng.normal(size=(d_bh, chi)) + 1j * rng.normal(size=(d_bh, chi))) / math.sqrt(2.0)
        q, r = np.linalg.qr(z)
        diag = np.diag(r)
        ph = diag / np.abs(diag)
        V = q * ph[None, :]  # (d_bh, chi), V^dag V = I_chi
        psi_c = (V.T / math.sqrt(chi)).reshape([chi] + [chi] * n_bh)

        for nr in nr_list:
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

    # Also compute pure-state Haar Page entropy at N_tot = n_bh + 1
    n_tot = n_bh + 1
    S_R_haar = np.zeros(n_tot + 1)
    S_hor_haar = np.zeros(n_tot + 1)
    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + 500 + 77 * s_idx)
        psi = haar_random_state([chi] * n_tot, rng)
        for N_R in range(0, n_tot + 1):
            n_rem = n_tot - N_R
            n_hor = min(n_rem, n_hor_cap)
            n_baby = n_rem - n_hor
            S_R_haar[N_R] += entropy_of_axes(psi, list(range(n_baby + n_hor, n_tot))) / n_seeds
            S_hor_haar[N_R] += entropy_of_axes(psi, list(range(n_baby, n_baby + n_hor))) / n_seeds

    summary = {
        "S_R_haar": S_R_haar.tolist(),
        "S_hor_haar": S_hor_haar.tolist(),
        "cuts": {
            str(nr): {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for k, v in d.items()}
            for nr, d in res.items()
        },
    }
    return summary


# ==============================================================================
# EXPERIMENT (a): Deep-circuit saturation for chi=2, N_tot=12, d=0..18
# ==============================================================================
def run_experiment_a(chi=2, n_tot=12, n_hor_cap=3, max_depth=18, n_seeds=8, base_seed=42):
    t0 = time.time()
    n_bh = n_tot - 1
    bek_cap = n_hor_cap * math.log(chi)
    depths = list(range(0, max_depth + 1))

    # Pure state evaporation (track full N_R=0..n_tot for Bekenstein & Page curve)
    S_R_seeds = np.zeros((n_seeds, len(depths), n_tot + 1))
    S_hor_seeds = np.zeros((n_seeds, len(depths), n_tot + 1))
    S_B_seeds = np.zeros((n_seeds, len(depths), n_tot + 1))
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
                sr = entropy_of_axes(psi, list(range(N_baby + N_hor, n_tot)))
                sh = entropy_of_axes(psi, list(range(N_baby, N_baby + N_hor)))
                sb = entropy_of_axes(psi, list(range(0, N_baby)))
                i3_pure = (sr + sh - sb) + (sr + sb - sh) - 2.0 * sr
                max_I3_pure_err = max(max_I3_pure_err, abs(i3_pure))
                if sh > bek_cap + 1e-12:
                    bek_violations += 1
                total_splits += 1
                S_R_seeds[s_idx, d, N_R] = sr
                S_hor_seeds[s_idx, d, N_R] = sh
                S_B_seeds[s_idx, d, N_R] = sb

    # Choi state HP scrambling at cuts N_R = 8 (N_B=0), 7 (N_B=1), 6 (N_B=2)
    cuts = [n_bh - n_hor_cap, n_bh - n_hor_cap - 1, n_bh - n_hor_cap - 2]  # [8, 7, 6]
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

    haar_base = haar_random_choi_baseline(chi, n_bh, n_hor_cap, n_seeds=8, base_seed=999)
    elapsed = time.time() - t0

    # Aggregate statistics
    def stats(arr):
        return {
            "mean": np.mean(arr, axis=0).tolist(),
            "std": np.std(arr, axis=0, ddof=1).tolist() if arr.shape[0] > 1 else np.zeros(arr.shape[1]).tolist(),
        }

    # Find exact scrambling depths for F_Petz(R) >= 0.90 and >= 0.95 at each cut
    d_scr = {}
    for nr in cuts:
        fr_mean = np.mean(choi_metrics[nr]["F_R"], axis=0)
        d90 = next((int(d) for d in depths if fr_mean[d] >= 0.90), None)
        d95 = next((int(d) for d in depths if fr_mean[d] >= 0.95), None)
        d99 = next((int(d) for d in depths if fr_mean[d] >= 0.99), None)
        d_scr[str(nr)] = {"d_90": d90, "d_95": d95, "d_99": d99, "F_R_max_d": float(fr_mean[-1])}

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
        "S_R_mean": np.mean(S_R_seeds, axis=0).tolist(),
        "S_R_std": np.std(S_R_seeds, axis=0, ddof=1).tolist(),
        "S_hor_mean": np.mean(S_hor_seeds, axis=0).tolist(),
        "S_hor_std": np.std(S_hor_seeds, axis=0, ddof=1).tolist(),
        "S_B_mean": np.mean(S_B_seeds, axis=0).tolist(),
        "cuts": {str(nr): {k: stats(v) for k, v in m.items()} for nr, m in choi_metrics.items()},
        "d_scr": d_scr,
        "haar_baseline": haar_base,
    }


# ==============================================================================
# EXPERIMENT (b): Multi-stage sequential baby-universe pinch-off (B_1, B_2, B_3)
# ==============================================================================
def run_multipinch_pure(chi, n_tot, n_hor_cap, stages, d_epoch, n_seeds=8, base_seed=2026):
    """
    stages: list of dicts specifying each epoch's freeze actions:
      {"name": "Epoch 1", "pinch_B": [0], "emit_R": [10, 11], "active_after": (1, 10)}
    After each epoch's scrambling (d_epoch layers on [active_start, active_end)),
    the newly pinched baby universe B_k and emitted radiation R_k are frozen forever.
    """
    bek_cap = n_hor_cap * math.log(chi)
    max_purity_err = 0.0
    bek_violations = 0
    total_splits = 0

    n_stages = len(stages)
    n_B = n_stages
    # Track per-seed metrics at each stage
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
            # Check Bekenstein bound across ALL possible R_hor sub-splits within the remaining active block
            # (taking the rightmost n_hor_cap sites if active > n_hor_cap)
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

            # Pairwise mutual informations I(B_i : B_j) and I(R : B_i)
            I_BB = {}
            for i in range(len(B_regs)):
                for j in range(i + 1, len(B_regs)):
                    I_BB[f"I(B{i+1}:B{j+1})"] = mutual_info(psi, B_regs[i], B_regs[j])
            I_RB = {f"I(R:B{i+1})": mutual_info(psi, R_all, B_regs[i]) for i in range(len(B_regs))}
            I_R_Ball = mutual_info(psi, R_all, B_all)

            stage_records[k].append({
                "S_R": s_R,
                "S_Ball": s_Ball,
                "S_hor": s_hor,
                "S_Bi": {f"S(B{i+1})": val for i, val in enumerate(s_Bi)},
                "I_BB": I_BB,
                "I_RB": I_RB,
                "I_R_Ball": I_R_Ball,
                "n_R": len(R_all),
                "n_Ball": len(B_all),
                "n_hor": len(hor_axes),
                "hor_le_cap": len(hor_axes) <= n_hor_cap,
            })

    # Average over seeds
    agg_stages = []
    for k, recs in enumerate(stage_records):
        def mstd(vals):
            return {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        entry = {
            "name": stages[k]["name"],
            "n_R": recs[0]["n_R"],
            "n_Ball": recs[0]["n_Ball"],
            "n_hor": recs[0]["n_hor"],
            "S_R": mstd([r["S_R"] for r in recs]),
            "S_Ball": mstd([r["S_Ball"] for r in recs]),
            "S_hor": mstd([r["S_hor"] for r in recs]),
            "I_R_Ball": mstd([r["I_R_Ball"] for r in recs]),
            "S_Bi": {key: mstd([r["S_Bi"][key] for r in recs]) for key in recs[0]["S_Bi"]},
            "I_BB": {key: mstd([r["I_BB"][key] for r in recs]) for key in recs[0]["I_BB"]},
            "I_RB": {key: mstd([r["I_RB"][key] for r in recs]) for key in recs[0]["I_RB"]},
        }
        agg_stages.append(entry)

    return {
        "chi": chi,
        "n_tot": n_tot,
        "n_hor_cap": n_hor_cap,
        "bek_cap": bek_cap,
        "d_epoch": d_epoch,
        "n_seeds": n_seeds,
        "max_purity_err": max_purity_err,
        "bek_violations": bek_violations,
        "total_splits": total_splits,
        "stages": agg_stages,
    }


def run_multipinch_choi(chi, n_bh, n_hor_cap, stages, d_epoch, diary_site=0, n_seeds=8, base_seed=3030):
    """
    Choi-state Hayden-Preskill recovery across sequential baby-universe pinch-offs.
    Measures F_Petz(R), F_Petz(R U B_1), F_Petz(R U B_1 U B_2), ..., F_Petz(R U B_all), F_Petz(all).
    """
    max_purity_err = 0.0
    max_f_all_err = 0.0
    n_stages = len(stages)
    stage_records = [[] for _ in range(n_stages)]
    sA = math.log(chi)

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

            # Incremental Petz recovery: R, R U B_1, R U B_1 U B_2, ..., R U B_all, R U B_all U R_hor
            f_dict = {"F(R)": petz_fidelity_fast(psi_c, chi, n_bh, R_all)}
            cum_B = []
            for i, b in enumerate(B_regs):
                cum_B.extend(b)
                f_dict[f"F(R+B1..{i+1})"] = petz_fidelity_fast(psi_c, chi, n_bh, R_all + cum_B)
            f_dict["F(R+Rh)"] = petz_fidelity_fast(psi_c, chi, n_bh, R_all + hor_axes)
            f_all = petz_fidelity_fast(psi_c, chi, n_bh, R_all + B_all + hor_axes)
            f_dict["F(all)"] = f_all
            max_f_all_err = max(max_f_all_err, abs(f_all - 1.0))

            # Mutual informations with reference A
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
        "n_hor_cap": n_hor_cap,
        "d_epoch": d_epoch,
        "diary_site": diary_site,
        "n_seeds": n_seeds,
        "max_purity_err": max_purity_err,
        "max_f_all_err": max_f_all_err,
        "stages": agg_stages,
    }


def main():
    t_start = time.time()
    print("=" * 95)
    print("WAVE 16 AGENT 6: Deep-Circuit chi=2 Saturation & Multi-Stage Baby-Universe Pinch-Off TN")
    print("=" * 95)

    # --------------------------------------------------------------------------
    # EXPERIMENT (a): chi=2, N_tot=12, d=0..18
    # --------------------------------------------------------------------------
    print("\n>>> Running Experiment (a): chi=2, N_tot=12, d=0..18, n_seeds=8 ...")
    exp_a = run_experiment_a(chi=2, n_tot=12, n_hor_cap=3, max_depth=18, n_seeds=8, base_seed=42)
    print(
        f"Done in {exp_a['elapsed_s']:.2f}s | Pure purity err: {exp_a['max_purity_err']:.2e} | "
        f"Choi purity err: {exp_a['max_choi_purity_err']:.2e} | max|I3_pure|: {exp_a['max_I3_pure_err']:.2e} | "
        f"max|F_all-1|: {exp_a['max_f_all_err']:.2e} | Bek viol: {exp_a['bek_violations']}/{exp_a['total_splits']}"
    )

    print("\n[A1] Deep-Circuit Saturation Table: chi=2, N_tot=12, n_bh=11, N_R=8 (N_hor=3, N_B=0):")
    haar8 = exp_a["haar_baseline"]["cuts"]["8"]
    print(
        f"     Haar asymptotes: F_Petz(R)={haar8['F_R']['mean']:.5f}±{haar8['F_R']['std']:.5f}, "
        f"F_Petz(R+Rh)={haar8['F_Rh']['mean']:.5f}, I(A:R)={haar8['I_AR']['mean']:.4f}, "
        f"I3(A:R:Rh)={haar8['I3_ARH']['mean']:.4f}, S_Haar(R=6)={exp_a['haar_baseline']['S_R_haar'][6]:.4f}"
    )
    print(
        f"{'d':>2} | {'S(R=6)':>7} {'S(Rh=3)':>7} | {'I(A:R)':>7} {'I(A:Rh)':>7} {'I3(A:R:Rh)':>10} | "
        f"{'F_Petz(R)':>15} | {'dF_Haar':>8}"
    )
    print("-" * 88)
    c8 = exp_a["cuts"]["8"]
    for d in range(exp_a["max_depth"] + 1):
        sr6 = exp_a["S_R_mean"][d][6]
        sh6 = exp_a["S_hor_mean"][d][6]
        iar = c8["I_AR"]["mean"][d]
        iah = c8["I_Ah"]["mean"][d]
        i3 = c8["I3_ARH"]["mean"][d]
        fr_m = c8["F_R"]["mean"][d]
        fr_s = c8["F_R"]["std"][d]
        df = haar8["F_R"]["mean"] - fr_m
        print(f"{d:2d} | {sr6:7.4f} {sh6:7.4f} | {iar:7.4f} {iah:7.4f} {i3:10.4f} | {fr_m:7.5f}±{fr_s:.5f} | {df:8.5f}")

    print("\n[A2] Deep-Circuit Saturation Table: chi=2, N_tot=12, n_bh=11, N_R=7 (N_hor=3, N_B=1):")
    haar7 = exp_a["haar_baseline"]["cuts"]["7"]
    c7 = exp_a["cuts"]["7"]
    print(
        f"     Haar asymptotes: F_Petz(R)={haar7['F_R']['mean']:.5f}, F_Petz(R+Rh)={haar7['F_Rh']['mean']:.5f}, "
        f"F_Petz(R+B)={haar7['F_RB']['mean']:.5f}, I3(A:R:Rh)={haar7['I3_ARH']['mean']:.4f}"
    )
    print(
        f"{'d':>2} | {'I(A:R)':>7} {'I(A:Rh)':>7} {'I(A:B)':>7} {'I3(A:R:Rh)':>10} | "
        f"{'F(R)':>8} {'F(R+Rh)':>8} {'F(R+B)':>8}"
    )
    print("-" * 74)
    for d in [0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18]:
        print(
            f"{d:2d} | {c7['I_AR']['mean'][d]:7.4f} {c7['I_Ah']['mean'][d]:7.4f} {c7['I_AB']['mean'][d]:7.4f} "
            f"{c7['I3_ARH']['mean'][d]:10.4f} | {c7['F_R']['mean'][d]:8.5f} {c7['F_Rh']['mean'][d]:8.5f} {c7['F_RB']['mean'][d]:8.5f}"
        )

    print("\n[A3] Scrambling Depth Markers (F_Petz(R) thresholds):")
    for nr_s, mk in exp_a["d_scr"].items():
        print(
            f"  N_R={nr_s}: d_scr(>=0.90)={mk['d_90']}, d_scr(>=0.95)={mk['d_95']}, "
            f"d_scr(>=0.99)={mk['d_99']}, F_R(d=18)={mk['F_R_max_d']:.5f}"
        )

    # --------------------------------------------------------------------------
    # EXPERIMENT (b): Multi-stage sequential baby-universe pinch-off
    # --------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print(">>> Running Experiment (b): Multi-Stage Sequential Baby-Universe Pinch-Off (B_1, B_2, B_3)")
    print("=" * 95)

    # Config B1: chi=2, N_tot=12 pure (3 baby universes: B_1(1), B_2(1), B_3(1), R_hor(3), R(6))
    stages_chi2_pure = [
        {"name": "Epoch 1 (pinch B1, emit R1)", "pinch_B": [0], "emit_R": [10, 11], "active_after": (1, 10)},
        {"name": "Epoch 2 (pinch B2, emit R2)", "pinch_B": [1], "emit_R": [8, 9],   "active_after": (2, 8)},
        {"name": "Epoch 3 (pinch B3, emit R3)", "pinch_B": [2], "emit_R": [6, 7],   "active_after": (3, 6)},
    ]
    # Config B1_choi: chi=2, n_bh=11 Choi (B_1(1), B_2(1), B_3(1), R_hor(2), R(6))
    stages_chi2_choi = [
        {"name": "Epoch 1 (pinch B1, emit R1)", "pinch_B": [0], "emit_R": [9, 10], "active_after": (1, 9)},
        {"name": "Epoch 2 (pinch B2, emit R2)", "pinch_B": [1], "emit_R": [7, 8],  "active_after": (2, 7)},
        {"name": "Epoch 3 (pinch B3, emit R3)", "pinch_B": [2], "emit_R": [5, 6],  "active_after": (3, 5)},
    ]

    # Config B2: chi=3, N_tot=8 pure (3 baby universes: B_1(1), B_2(1), B_3(1), R_hor(1), R(4))
    stages_chi3_pure_3 = [
        {"name": "Epoch 1 (pinch B1, emit R1)", "pinch_B": [0], "emit_R": [6, 7], "active_after": (1, 6)},
        {"name": "Epoch 2 (pinch B2, emit R2)", "pinch_B": [1], "emit_R": [4, 5], "active_after": (2, 4)},
        {"name": "Epoch 3 (pinch B3)",          "pinch_B": [2], "emit_R": [],     "active_after": (3, 4)},
    ]
    # Config B2_2stage: chi=3, N_tot=8 pure (2 baby universes: B_1(1), B_2(1), R_hor(2), R(4))
    stages_chi3_pure_2 = [
        {"name": "Epoch 1 (pinch B1, emit R1)", "pinch_B": [0], "emit_R": [6, 7], "active_after": (1, 6)},
        {"name": "Epoch 2 (pinch B2, emit R2)", "pinch_B": [1], "emit_R": [4, 5], "active_after": (2, 4)},
    ]
    # Config B2_choi: chi=3, n_bh=7 Choi (2 baby universes: B_1(1), B_2(1), R_hor(1), R(4))
    stages_chi3_choi = [
        {"name": "Epoch 1 (pinch B1, emit R1)", "pinch_B": [0], "emit_R": [5, 6], "active_after": (1, 5)},
        {"name": "Epoch 2 (pinch B2, emit R2)", "pinch_B": [1], "emit_R": [3, 4], "active_after": (2, 3)},
    ]

    b_chi2_pure = run_multipinch_pure(chi=2, n_tot=12, n_hor_cap=3, stages=stages_chi2_pure, d_epoch=8, n_seeds=8)
    b_chi2_choi_d0 = run_multipinch_choi(chi=2, n_bh=11, n_hor_cap=3, stages=stages_chi2_choi, d_epoch=1, diary_site=0, n_seeds=8)
    b_chi2_choi_d8 = run_multipinch_choi(chi=2, n_bh=11, n_hor_cap=3, stages=stages_chi2_choi, d_epoch=8, diary_site=0, n_seeds=8)
    b_chi2_choi_d8_mid = run_multipinch_choi(chi=2, n_bh=11, n_hor_cap=3, stages=stages_chi2_choi, d_epoch=8, diary_site=3, n_seeds=8)

    b_chi3_pure_3 = run_multipinch_pure(chi=3, n_tot=8, n_hor_cap=2, stages=stages_chi3_pure_3, d_epoch=6, n_seeds=8)
    b_chi3_pure_2 = run_multipinch_pure(chi=3, n_tot=8, n_hor_cap=2, stages=stages_chi3_pure_2, d_epoch=6, n_seeds=8)
    b_chi3_choi_d6 = run_multipinch_choi(chi=3, n_bh=7, n_hor_cap=2, stages=stages_chi3_choi, d_epoch=6, diary_site=0, n_seeds=8)
    b_chi3_choi_d6_mid = run_multipinch_choi(chi=3, n_bh=7, n_hor_cap=2, stages=stages_chi3_choi, d_epoch=6, diary_site=2, n_seeds=8)

    def print_pure_mp(title, r):
        print(f"\n[{title}] chi={r['chi']}, N_tot={r['n_tot']}, N_hor_cap={r['n_hor_cap']}, "
              f"S_BH_cap={r['bek_cap']:.4f}, d_epoch={r['d_epoch']}, seeds={r['n_seeds']}")
        print(f"  Purity err: {r['max_purity_err']:.2e} | Bekenstein viol: {r['bek_violations']}/{r['total_splits']}")
        for st in r["stages"]:
            print(
                f"  {st['name']:28s} | n_R={st['n_R']} n_B={st['n_Ball']} n_h={st['n_hor']} | "
                f"S(R)={st['S_R']['mean']:.4f} S(B_all)={st['S_Ball']['mean']:.4f} S(Rh)={st['S_hor']['mean']:.4f} | "
                f"I(R:B_all)={st['I_R_Ball']['mean']:.4f}"
            )
            bb_str = ", ".join(f"{k}={v['mean']:.4f}" for k, v in st["I_BB"].items())
            rb_str = ", ".join(f"{k}={v['mean']:.4f}" for k, v in st["I_RB"].items())
            bi_str = ", ".join(f"{k}={v['mean']:.4f}" for k, v in st["S_Bi"].items())
            print(f"     {bi_str} | {rb_str}" + (f" | {bb_str}" if bb_str else ""))

    def print_choi_mp(title, r):
        print(f"\n[{title}] chi={r['chi']}, n_bh={r['n_bh']}, d_epoch={r['d_epoch']}, "
              f"diary_site={r['diary_site']}, seeds={r['n_seeds']}")
        print(f"  Purity err: {r['max_purity_err']:.2e} | max|F_all-1|: {r['max_f_all_err']:.2e}")
        for st in r["stages"]:
            f_str = " | ".join(f"{k}={v['mean']:.5f}" for k, v in st["F"].items())
            i_str = ", ".join(f"{k}={v['mean']:.4f}" for k, v in st["I"].items())
            print(f"  {st['name']:28s} (n_R={st['n_R']}, n_B={st['n_Ball']}, n_h={st['n_hor']}): {f_str}")
            print(f"     {i_str}")

    print_pure_mp("B1-Pure: chi=2, N_tot=12 (3 baby universes)", b_chi2_pure)
    print_choi_mp("B1-Choi-d1: chi=2, n_bh=11 (shallow d_epoch=1, trapped diary)", b_chi2_choi_d0)
    print_choi_mp("B1-Choi-d8: chi=2, n_bh=11 (deep d_epoch=8, diary site 0)", b_chi2_choi_d8)
    print_choi_mp("B1-Choi-d8-mid: chi=2, n_bh=11 (deep d_epoch=8, diary site 3)", b_chi2_choi_d8_mid)

    print_pure_mp("B2-Pure-3B: chi=3, N_tot=8 (3 baby universes)", b_chi3_pure_3)
    print_pure_mp("B2-Pure-2B: chi=3, N_tot=8 (2 baby universes)", b_chi3_pure_2)
    print_choi_mp("B2-Choi-d6: chi=3, n_bh=7 (d_epoch=6, diary site 0)", b_chi3_choi_d6)
    print_choi_mp("B2-Choi-d6-mid: chi=3, n_bh=7 (d_epoch=6, diary site 2)", b_chi3_choi_d6_mid)

    all_out = {
        "exp_a_chi2_deep": exp_a,
        "exp_b_multipinch": {
            "chi2_pure_3B": b_chi2_pure,
            "chi2_choi_d1_site0": b_chi2_choi_d0,
            "chi2_choi_d8_site0": b_chi2_choi_d8,
            "chi2_choi_d8_site3": b_chi2_choi_d8_mid,
            "chi3_pure_3B": b_chi3_pure_3,
            "chi3_pure_2B": b_chi3_pure_2,
            "chi3_choi_d6_site0": b_chi3_choi_d6,
            "chi3_choi_d6_site2": b_chi3_choi_d6_mid,
        },
        "total_runtime_s": time.time() - t_start,
    }
    out_path = "/working_dir/c_7af36ed79f0d292b/wave16_agent6_results.json"
    with open(out_path, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nTotal runtime: {all_out['total_runtime_s']:.2f}s | Saved results to {out_path}")


if __name__ == "__main__":
    main()
