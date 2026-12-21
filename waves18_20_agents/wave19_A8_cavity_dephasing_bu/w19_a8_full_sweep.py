"""
Wave 19 Agent 8 — Fast Exact Sweep:
Photon-Sphere Cavity-Trapped Greybody Channel & Large-Seed chi=4 Baby-Universe TN Boundary

Uses exact purification-Gram trick: for K-branch ensemble rho = (1/K) sum_b |psi_b><psi_b|,
  spec(rho_A) == spec(rho_{Abar, E})
so every eigvalsh / eigh operates strictly on the smaller side (dim <= 512 instead of 65,536).

Runs:
  1. chi=2, N=12 (dim = 4,096), 24 seeds per (eta_back, tau_cav, p_deph)
  2. chi=4, N=8  (dim = 65,536), 16 seeds per (eta_back, tau_cav, p_deph)
"""
import json
import time
import numpy as np


# ---------------------------------------------------------------------------
# Fast exact linear algebra primitives
# ---------------------------------------------------------------------------

def haar_unitary(d, rng):
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) * 0.7071067811865475
    q, r = np.linalg.qr(z)
    diag = np.diagonal(r)
    return q * (diag / np.abs(diag))


def partial_swap_unitary(d, eta_back):
    dim2 = d * d
    I = np.eye(dim2, dtype=np.complex128)
    SWAP = np.zeros((dim2, dim2), dtype=np.complex128)
    for a in range(d):
        for b in range(d):
            SWAP[b * d + a, a * d + b] = 1.0
    return np.sqrt(1.0 - eta_back) * I + 1j * np.sqrt(eta_back) * SWAP


def apply_two_site_gate(psi, gate, i, j, chi):
    ax_i, ax_j = i + 1, j + 1
    N_total = psi.ndim
    other = [a for a in range(N_total) if a not in (ax_i, ax_j)]
    perm = [ax_i, ax_j] + other
    inv_perm = np.argsort(perm)
    rest_dim = psi.size // (chi * chi)
    tmp = np.transpose(psi, perm).reshape(chi * chi, rest_dim)
    tmp = gate @ tmp
    out_shape = [chi, chi] + [psi.shape[a] for a in other]
    return np.transpose(tmp.reshape(out_shape), inv_perm)


def apply_single_site_phase(psi, phase_vec, i):
    ax = i + 1
    shape = [1] * psi.ndim
    shape[ax] = len(phase_vec)
    return psi * phase_vec.reshape(shape)


def vn_entropy_from_evals(evals, eps=1e-13):
    p = evals[evals > eps]
    return float(-np.sum(p * np.log(p)))


def entropy_exact(psi_list, keep_axes, eps=1e-13):
    """
    Exact von Neumann entropy S(rho_A) for rho = (1/K) sum_k |psi_k><psi_k|.
    Uses the exact purification identity spec(rho_A) = spec(rho_{Abar, E})
    so the diagonalized matrix always has the smaller dimension!
    """
    psi0 = psi_list[0]
    K = len(psi_list)
    if not keep_axes:
        return 0.0
    all_axes = list(range(psi0.ndim))
    tr_axes = [a for a in all_axes if a not in keep_axes]
    if not tr_axes:
        if K == 1:
            return 0.0
        # S(rho) = S(E) where E_ab = <psi_a|psi_b>/K
        G = np.empty((K, K), dtype=np.complex128)
        for a in range(K):
            for b in range(a, K):
                v = np.vdot(psi_list[a], psi_list[b]) / K
                G[a, b] = v
                G[b, a] = v.conj()
        return vn_entropy_from_evals(np.linalg.eigvalsh(G), eps=eps)

    dim_A = int(np.prod([psi0.shape[a] for a in keep_axes]))
    dim_B = psi0.size // dim_A

    if K == 1:
        perm = keep_axes + tr_axes
        mat = np.transpose(psi0, perm).reshape(dim_A, dim_B)
        gram = (mat @ mat.conj().T) if dim_A <= dim_B else (mat.conj().T @ mat)
        return vn_entropy_from_evals(np.linalg.eigvalsh(gram), eps=eps)
    else:
        # Purified state |Phi>_{A, B, E} = sum_k |psi_k>/sqrt(K) |k>_E
        # Compare dim_A vs K * dim_B
        if dim_A <= K * dim_B:
            perm = keep_axes + tr_axes
            rho = np.zeros((dim_A, dim_A), dtype=np.complex128)
            for p in psi_list:
                mat = np.transpose(p, perm).reshape(dim_A, dim_B)
                rho += mat @ mat.conj().T
            rho /= K
            return vn_entropy_from_evals(np.linalg.eigvalsh(rho), eps=eps)
        else:
            perm = tr_axes + keep_axes
            mats = [np.transpose(p, perm).reshape(dim_B, dim_A) for p in psi_list]
            M = np.vstack(mats) / np.sqrt(K)  # shape (K*dim_B, dim_A)
            rho_BE = M @ M.conj().T
            return vn_entropy_from_evals(np.linalg.eigvalsh(rho_BE), eps=eps)


def rdm_ensemble(psi_list, keep_axes):
    psi0 = psi_list[0]
    K = len(psi_list)
    all_axes = list(range(psi0.ndim))
    tr_axes = [a for a in all_axes if a not in keep_axes]
    dim_k = int(np.prod([psi0.shape[a] for a in keep_axes]))
    dim_t = psi0.size // dim_k
    perm = keep_axes + tr_axes
    rho = np.zeros((dim_k, dim_k), dtype=np.complex128)
    for p in psi_list:
        mat = np.transpose(p, perm).reshape(dim_k, dim_t)
        rho += mat @ mat.conj().T
    rho /= K
    return rho


def petz_from_rho_qx(rho_qx, dQ=2, eps=1e-12):
    dim_x = rho_qx.shape[0] // dQ
    M = rho_qx.reshape(dQ, dim_x, dQ, dim_x)
    rho_x = np.einsum('iaib->ab', M)
    evals, evecs = np.linalg.eigh(rho_x)
    mask = evals > eps
    inv_q = np.zeros_like(evals)
    inv_q[mask] = evals[mask] ** (-0.25)
    op_x = (evecs * inv_q) @ evecs.conj().T
    A = np.empty_like(rho_qx)
    for i in range(dQ):
        for j in range(dQ):
            block = rho_qx[i * dim_x:(i + 1) * dim_x, j * dim_x:(j + 1) * dim_x]
            A[i * dim_x:(i + 1) * dim_x, j * dim_x:(j + 1) * dim_x] = op_x @ block @ op_x
    return float(np.real(np.sum(A * A.T)) / dQ)


def petz_from_rho_qxbar(rho_qxb, dQ=2, eps=1e-12):
    dim_xbar = rho_qxb.shape[0] // dQ
    evals, evecs = np.linalg.eigh(rho_qxb)
    mask = evals > eps
    sqrt_e = np.zeros_like(evals)
    sqrt_e[mask] = np.sqrt(evals[mask])
    sqrt_rho = (evecs * sqrt_e) @ evecs.conj().T
    M = sqrt_rho.reshape(dQ, dim_xbar, dQ, dim_xbar)
    trQ = np.einsum('iaib->ab', M)
    return float(np.real(np.sum(np.abs(trQ) ** 2)) / dQ)


def petz_fidelity_exact(psi_list, x_axes, dQ=2, eps=1e-12):
    """Exact Petz recovery fidelity F_Petz(Q | X) picking the smaller matrix."""
    psi0 = psi_list[0]
    K = len(psi_list)
    other_axes = [a for a in range(1, psi0.ndim)]
    x_axes = sorted(x_axes)
    xbar_axes = [a for a in other_axes if a not in x_axes]
    if not x_axes:
        return 1.0 / (dQ * dQ)
    if not xbar_axes and K == 1:
        return 1.0

    dim_x = int(np.prod([psi0.shape[a] for a in x_axes]))
    dim_xbar = int(np.prod([psi0.shape[a] for a in xbar_axes])) if xbar_axes else 1

    if K == 1:
        if dim_xbar <= dim_x:
            return petz_from_rho_qxbar(rdm_ensemble(psi_list, [0] + xbar_axes), dQ=dQ, eps=eps)
        else:
            return petz_from_rho_qx(rdm_ensemble(psi_list, [0] + x_axes), dQ=dQ, eps=eps)
    else:
        # Purified environment E of dimension K:
        # Choose between rho_{Q, X} (dim dQ*dim_x) and rho_{Q, Xbar, E} (dim dQ*dim_xbar*K)
        if dim_x <= K * dim_xbar:
            return petz_from_rho_qx(rdm_ensemble(psi_list, [0] + x_axes), dQ=dQ, eps=eps)
        else:
            all_axes = list(range(psi0.ndim))
            keep = [0] + xbar_axes
            tr_axes = [a for a in all_axes if a not in keep]
            dk = dQ * dim_xbar
            dt = psi0.size // dk
            perm = keep + tr_axes
            mats = [np.transpose(p, perm).reshape(dk, dt) for p in psi_list]
            M_all = np.vstack(mats) / np.sqrt(K)
            rho_qxbE = M_all @ M_all.conj().T
            evals, evecs = np.linalg.eigh(rho_qxbE)
            mask = evals > eps
            sqrt_e = np.zeros_like(evals)
            sqrt_e[mask] = np.sqrt(evals[mask])
            sqrt_rho = (evecs * sqrt_e) @ evecs.conj().T
            # Trace out Q (axis 1 of (K, dQ, dim_xbar))
            M = sqrt_rho.reshape(K, dQ, dim_xbar, K, dQ, dim_xbar)
            trQ = np.einsum('aibcjd->acbd', M).reshape(K * dim_xbar, K * dim_xbar)
            return float(np.real(np.sum(np.abs(trQ) ** 2)) / dQ)


# ---------------------------------------------------------------------------
# Dynamical Haar BH + Photon-Sphere Cavity simulation
# ---------------------------------------------------------------------------

def simulate_seed(chi, N, eta_back, tau_cav, p_deph, seed,
                  n_init_layers=2, n_step_layers=2, n_branches=3):
    rng = np.random.default_rng(seed)
    dQ = 2
    shape = (dQ,) + (chi,) * N
    psi0 = np.zeros(shape, dtype=np.complex128)
    psi0[(0, 0) + (0,) * (N - 1)] = 1.0 / np.sqrt(2.0)
    psi0[(1, 1) + (0,) * (N - 1)] = 1.0 / np.sqrt(2.0)

    for _ in range(n_init_layers):
        perm = rng.permutation(N)
        for k in range(0, N - 1, 2):
            u = haar_unitary(chi * chi, rng)
            psi0 = apply_two_site_gate(psi0, u, int(perm[k]), int(perm[k + 1]), chi)

    K = n_branches if (p_deph > 0.0 and tau_cav > 0 and eta_back > 0.0) else 1
    psi_list = [psi0.copy() for _ in range(K)]

    U_gb = partial_swap_unitary(chi, eta_back)
    active_BH = list(range(N))
    emitted_R = []
    R_hor = []
    cavity = []

    page_S = []
    S_hor_list = []
    S_BH_list = []
    bek_viols = 0
    bek_checks = 0
    petz_r = []
    petz_rc = []
    super_add = []
    cav_size = []

    for t in range(1, N):
        still_cav = []
        for q_idx, rel_step in cavity:
            if t >= rel_step:
                active_BH.append(q_idx)
            else:
                still_cav.append((q_idx, rel_step))
        cavity = still_cav

        if len(active_BH) >= 2:
            for _ in range(n_step_layers):
                perm = rng.permutation(active_BH)
                for k in range(0, len(perm) - 1, 2):
                    u = haar_unitary(chi * chi, rng)
                    i_idx, j_idx = int(perm[k]), int(perm[k + 1])
                    psi_list = [apply_two_site_gate(p, u, i_idx, j_idx, chi) for p in psi_list]

        if not active_BH:
            break
        q_emit = active_BH.pop(0)

        if eta_back > 0.0 and len(active_BH) >= 1:
            q_partner = active_BH[0]
            psi_list = [apply_two_site_gate(p, U_gb, q_emit, q_partner, chi) for p in psi_list]
            if tau_cav > 0:
                active_BH.pop(0)
                cavity.append((q_partner, t + tau_cav))

        if K > 1 and cavity:
            for q_idx, _ in cavity:
                for b in range(K):
                    if rng.random() < p_deph:
                        phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=chi))
                        psi_list[b] = apply_single_site_phase(psi_list[b], phases, q_idx)

        emitted_R.extend(R_hor)
        R_hor = [q_emit]

        rad_axes = sorted([i + 1 for i in (emitted_R + R_hor)])
        hor_axes = [i + 1 for i in R_hor]
        cav_axes = sorted([i + 1 for i, _ in cavity])
        rad_cav_axes = sorted(rad_axes + cav_axes)

        S_rad = entropy_exact(psi_list, rad_axes)
        S_hor = entropy_exact(psi_list, hor_axes)
        S_BH_max = (len(active_BH) + len(cavity)) * np.log(chi)

        bek_checks += 1
        if S_hor > S_BH_max + 1e-9:
            bek_viols += 1

        page_S.append(S_rad)
        S_hor_list.append(S_hor)
        S_BH_list.append(S_BH_max)
        cav_size.append(len(cavity))

        fp_r = petz_fidelity_exact(psi_list, rad_axes, dQ=dQ)
        fp_rc = petz_fidelity_exact(psi_list, rad_cav_axes, dQ=dQ)
        petz_r.append(fp_r)
        petz_rc.append(fp_rc)

        # Multipartite super-additivity I(Q : B_all) / sum_i I(Q : B_i)
        all_rad = emitted_R + R_hor
        if len(all_rad) >= 2:
            S_Q = np.log(dQ)
            S_Q_rad = entropy_exact(psi_list, [0] + rad_axes)
            I_all = max(0.0, S_Q + S_rad - S_Q_rad)
            I_sum = 0.0
            for m_idx in all_rad:
                S_m = entropy_exact(psi_list, [m_idx + 1])
                S_Qm = entropy_exact(psi_list, [0, m_idx + 1])
                I_sum += max(0.0, S_Q + S_m - S_Qm)
            super_add.append(I_all / I_sum if I_sum > 1e-8 else 1e6)
        else:
            super_add.append(1.0)

    return {
        "page_S": page_S,
        "S_hor": S_hor_list,
        "S_BH": S_BH_list,
        "bek_viols": bek_viols,
        "bek_checks": bek_checks,
        "petz_r": petz_r,
        "petz_rc": petz_rc,
        "super_add": super_add,
        "cav_size": cav_size,
    }


def estimate_page_time(mean_page_S):
    arr = np.asarray(mean_page_S, dtype=float)
    idx = int(np.argmax(arr))
    t_peak = float(idx + 1)
    if 0 < idx < len(arr) - 1:
        y0, y1, y2 = arr[idx - 1], arr[idx], arr[idx + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            t_peak = float(idx + 1) + delta
    return t_peak


def run_config(chi, N, eta_back, tau_cav, p_deph, n_seeds, base_seed=1000, n_branches=3):
    t0 = time.time()
    all_res = []
    min_len = 999
    for s in range(n_seeds):
        r = simulate_seed(
            chi=chi, N=N, eta_back=eta_back, tau_cav=tau_cav, p_deph=p_deph,
            seed=base_seed + s * 97 + int(eta_back * 1000) * 13 + tau_cav * 7 + int(p_deph * 10) * 3,
            n_branches=n_branches,
        )
        all_res.append(r)
        min_len = min(min_len, len(r["page_S"]))

    mean_page_S = np.mean([r["page_S"][:min_len] for r in all_res], axis=0)
    std_page_S = np.std([r["page_S"][:min_len] for r in all_res], axis=0)
    mean_petz_r = np.mean([r["petz_r"][:min_len] for r in all_res], axis=0)
    std_petz_r = np.std([r["petz_r"][:min_len] for r in all_res], axis=0)
    mean_petz_rc = np.mean([r["petz_rc"][:min_len] for r in all_res], axis=0)
    med_sa = np.median([r["super_add"][:min_len] for r in all_res], axis=0)
    mean_cav = np.mean([r["cav_size"][:min_len] for r in all_res], axis=0)
    bek_viols = sum(r["bek_viols"] for r in all_res)
    bek_checks = sum(r["bek_checks"] for r in all_res)

    t_page = estimate_page_time(mean_page_S)
    t_eval_idx = min_len // 2
    elapsed = time.time() - t0

    return {
        "chi": chi,
        "N": N,
        "dim": chi ** N,
        "eta_back": eta_back,
        "tau_cav": tau_cav,
        "p_deph": p_deph,
        "n_seeds": n_seeds,
        "n_branches": n_branches if (p_deph > 0 and tau_cav > 0 and eta_back > 0) else 1,
        "elapsed_s": round(elapsed, 2),
        "t_page": float(t_page),
        "page_S_peak": float(np.max(mean_page_S)),
        "mean_page_S": [float(x) for x in mean_page_S],
        "std_page_S": [float(x) for x in std_page_S],
        "mean_petz_r": [float(x) for x in mean_petz_r],
        "std_petz_r": [float(x) for x in std_petz_r],
        "mean_petz_rc": [float(x) for x in mean_petz_rc],
        "median_super_add": [float(x) for x in med_sa],
        "mean_cav_size": [float(x) for x in mean_cav],
        "petz_r_mid": float(mean_petz_r[t_eval_idx]),
        "petz_r_mid_std": float(std_petz_r[t_eval_idx]),
        "petz_rc_mid": float(mean_petz_rc[t_eval_idx]),
        "petz_r_post": float(mean_petz_r[min(t_eval_idx + 1, min_len - 1)]),
        "petz_rc_post": float(mean_petz_rc[min(t_eval_idx + 1, min_len - 1)]),
        "super_add_mid": float(med_sa[t_eval_idx]),
        "super_add_post": float(med_sa[min(t_eval_idx + 1, min_len - 1)]),
        "bek_viols": bek_viols,
        "bek_checks": bek_checks,
        "t_eval_step": t_eval_idx + 1,
    }


def main():
    t_start = time.time()
    results = []

    # 1. chi=2, N=12 (dim=4,096), 24 seeds
    print("=== Running chi=2, N=12 (dim=4,096, 24 seeds) ===", flush=True)
    base2 = run_config(2, 12, 0.0, 0, 0.0, n_seeds=24, base_seed=2000, n_branches=3)
    results.append(base2)
    print(f"[eta=0.00 tau=0 p=0.0] t_page={base2['t_page']:.3f} peakS={base2['page_S_peak']:.3f} "
          f"F_R={base2['petz_r_mid']:.4f} bek={base2['bek_viols']}/{base2['bek_checks']} ({base2['elapsed_s']}s)", flush=True)

    for eta in [0.15, 0.30]:
        for tau in [0, 1, 2, 4]:
            p_list = [0.0] if tau == 0 else [0.0, 0.5, 1.0]
            for p_d in p_list:
                res = run_config(2, 12, eta, tau, p_d, n_seeds=24, base_seed=2000, n_branches=3)
                results.append(res)
                dtp = res["t_page"] - base2["t_page"]
                print(f"[eta={eta:.2f} tau={tau} p={p_d:.1f}] dt_page={dtp:+.3f} "
                      f"F_R={res['petz_r_mid']:.4f} F_RC={res['petz_rc_mid']:.4f} "
                      f"SA_post={res['super_add_post']:.1f} bek={res['bek_viols']}/{res['bek_checks']} "
                      f"({res['elapsed_s']}s)", flush=True)

    # Save checkpoint after chi=2
    with open("w19_a8_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # 2. chi=4, N=8 (dim=65,536), 16 seeds
    print("\n=== Running chi=4, N=8 (dim=65,536, 16 seeds) ===", flush=True)
    base4 = run_config(4, 8, 0.0, 0, 0.0, n_seeds=16, base_seed=4000, n_branches=3)
    results.append(base4)
    print(f"[eta=0.00 tau=0 p=0.0] t_page={base4['t_page']:.3f} peakS={base4['page_S_peak']:.3f} "
          f"F_R={base4['petz_r_mid']:.4f} bek={base4['bek_viols']}/{base4['bek_checks']} ({base4['elapsed_s']}s)", flush=True)

    for eta in [0.15, 0.30]:
        for tau in [0, 1, 2, 4]:
            p_list = [0.0] if tau == 0 else [0.0, 0.5, 1.0]
            for p_d in p_list:
                res = run_config(4, 8, eta, tau, p_d, n_seeds=16, base_seed=4000, n_branches=3)
                results.append(res)
                dtp = res["t_page"] - base4["t_page"]
                print(f"[eta={eta:.2f} tau={tau} p={p_d:.1f}] dt_page={dtp:+.3f} "
                      f"F_R={res['petz_r_mid']:.4f} F_RC={res['petz_rc_mid']:.4f} "
                      f"SA_post={res['super_add_post']:.1f} bek={res['bek_viols']}/{res['bek_checks']} "
                      f"({res['elapsed_s']}s)", flush=True)

    with open("w19_a8_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved w19_a8_results.json. Total elapsed: {time.time() - t_start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
