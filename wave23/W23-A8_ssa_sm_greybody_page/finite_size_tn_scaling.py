"""
Wave 23 Agent 8 — Finite-Size Exact Tensor-Network Scaling of p_deph^crit(N, chi)
Generalizes Wave 22's exact Haar-brickwork density-matrix evolution to arbitrary
system size N and local bond dimension chi:
  - (N=4, chi=2, 3, 4)  dim = 16, 81, 256
  - (N=5, chi=2, 3)     dim = 32, 243
  - (N=6, chi=2)        dim = 64
  - (N=5, chi=4)        dim = 1024 (if time/memory allows; exact DM with fewer seeds/steps)

Strictly fixes the Strong Subadditivity (SSA) sign check:
  S(ABC) + S(B) <= S(AB) + S(BC)  =>  violation iff S(ABC) + S(B) - S(AB) - S(BC) > tol
and verifies SSA_v = 0, DPI_v = 0, Bek_v = 0 across all sweeps.
"""

import json
import time
import numpy as np
from scipy.stats import unitary_group


def von_neumann_entropy(rho):
    """Exact von Neumann entropy in nats using Hermitian eigendecomposition."""
    rho_h = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(rho_h)
    evals = evals[evals > 1e-15]
    if len(evals) == 0:
        return 0.0
    evals = evals / np.sum(evals)
    return float(-np.sum(evals * np.log(evals)))


def partial_trace(rho, n_qudits, chi, keep):
    """
    Exact partial trace of an n_qudits-qudit (local dim chi) density matrix.
    keep: tuple/list of site indices in {0, ..., n_qudits-1} to retain (ascending).
    Uses iterative trace-out for optimal memory/speed on arbitrary (N, chi).
    """
    keep_set = set(keep)
    cur = rho.reshape([chi] * (2 * n_qudits))
    cur_n = n_qudits
    # Trace out sites from highest index to lowest so indices don't shift
    for site in range(n_qudits - 1, -1, -1):
        if site not in keep_set:
            cur = np.trace(cur, axis1=site, axis2=site + cur_n)
            cur_n -= 1
    d_out = chi ** len(keep)
    return cur.reshape(d_out, d_out)


def apply_two_qudit_gate(rho, gate, n_qudits, chi, i, j):
    """Apply a chi^2 x chi^2 unitary gate U to qudits (i, j): U rho U^dagger."""
    d2 = chi * chi
    dim = chi ** n_qudits
    rest = dim // d2
    others = [k for k in range(n_qudits) if k not in (i, j)]
    perm = [i, j] + others
    inv_perm = np.argsort(perm)
    full_perm = perm + [k + n_qudits for k in perm]

    rho_t = rho.reshape([chi] * (2 * n_qudits))
    rho_p = np.transpose(rho_t, full_perm).reshape(d2, rest, d2, rest)
    # Ket action: U @ rho_p on axis 0
    rho_p = (gate @ rho_p.reshape(d2, rest * d2 * rest)).reshape(d2, rest, d2, rest)
    # Bra action: U^* @ rho_p on axis 2
    rho_p = np.transpose(rho_p, (2, 0, 1, 3)).reshape(d2, d2 * rest * rest)
    rho_p = (gate.conj() @ rho_p).reshape(d2, d2, rest, rest)
    rho_back = np.transpose(rho_p, (1, 2, 0, 3)).reshape([chi] * (2 * n_qudits))

    full_inv = list(inv_perm) + [int(k) + n_qudits for k in inv_perm]
    return np.transpose(rho_back, full_inv).reshape(dim, dim)


def apply_dephasing_qudit(rho, p_deph, n_qudits, chi, target_qudits):
    """
    Exact CPTP completely-dephasing channel on target_qudits:
      E_p(sigma) = (1 - p) sigma + p sum_k |k><k| sigma |k><k|
    """
    if p_deph <= 0.0:
        return rho
    dim = chi ** n_qudits
    tensor = rho.reshape([chi] * (2 * n_qudits)).copy()
    mask_1d = np.full((chi, chi), 1.0 - p_deph, dtype=np.float64)
    np.fill_diagonal(mask_1d, 1.0)
    for q in target_qudits:
        shape = [1] * (2 * n_qudits)
        shape[q] = chi
        shape[q + n_qudits] = chi
        tensor *= mask_1d.reshape(shape)
    return tensor.reshape(dim, dim)


def exact_petz_bell_fidelity(p_deph, chi):
    """Exact analytic Petz recovery fidelity for d=chi dephasing on maximally mixed ref."""
    one_minus_p2 = (1.0 - p_deph) ** 2
    return float(one_minus_p2 + (1.0 - one_minus_p2) / chi)


def exact_petz_coherent_cavity(p_deph, rho_B_init, n_B, chi):
    """
    Exact matrix Petz recovery map fidelity for interior cavity B (n_B qudits)
    under single-qudit dephasing on the horizon qudit (last index in B, i.e., n_B - 1).
    """
    d_B = chi ** n_B

    def N_chan(X):
        if p_deph <= 0.0:
            return X
        t = X.reshape([chi] * (2 * n_B)).copy()
        mask = np.full((chi, chi), 1.0 - p_deph, dtype=np.float64)
        np.fill_diagonal(mask, 1.0)
        q = n_B - 1
        shape = [1] * (2 * n_B)
        shape[q] = chi
        shape[q + n_B] = chi
        t *= mask.reshape(shape)
        return t.reshape(d_B, d_B)

    sigma = 0.5 * (rho_B_init + rho_B_init.conj().T)
    evals_s, evecs_s = np.linalg.eigh(sigma)
    evals_s = np.clip(evals_s, 0.0, None)
    sqrt_s = evecs_s @ np.diag(np.sqrt(evals_s)) @ evecs_s.conj().T

    N_sig = 0.5 * (N_chan(sigma) + N_chan(sigma).conj().T)
    evals_ns, evecs_ns = np.linalg.eigh(N_sig)
    inv_sqrt_ns_vals = np.where(evals_ns > 1e-12, 1.0 / np.sqrt(np.maximum(evals_ns, 1e-12)), 0.0)
    inv_sqrt_ns = evecs_ns @ np.diag(inv_sqrt_ns_vals) @ evecs_ns.conj().T

    i_max = int(np.argmax(evals_s))
    psi = evecs_s[:, i_max]
    rho_psi = np.outer(psi, psi.conj())
    X_psi = N_chan(rho_psi)
    rec_psi = sqrt_s @ N_chan(inv_sqrt_ns @ X_psi @ inv_sqrt_ns) @ sqrt_s
    return float(np.clip(np.real(np.vdot(psi, rec_psi @ psi)), 0.0, 1.0))


def build_brickwork_bonds(n_qudits):
    """Periodic nearest-neighbor brickwork bond schedule covering all N edges."""
    if n_qudits % 2 == 0:
        even = [(i, i + 1) for i in range(0, n_qudits, 2)]
        odd = [(i, (i + 1) % n_qudits) for i in range(1, n_qudits, 2)]
        return even + odd
    else:
        # Odd N ring: 3-coloring ensures every site participates symmetrically
        even = [(i, i + 1) for i in range(0, n_qudits - 1, 2)]
        odd = [(i, i + 1) for i in range(1, n_qudits - 1, 2)]
        wrap = [(n_qudits - 1, 0)]
        return even + odd + wrap


def interp_crossing(x, y, y_target):
    for i in range(len(y) - 1):
        if (y[i] - y_target) * (y[i + 1] - y_target) <= 0 and y[i] != y[i + 1]:
            frac = (y_target - y[i]) / (y[i + 1] - y[i])
            return float(x[i] + frac * (x[i + 1] - x[i]))
    return None


def run_config(n_qudits, chi, n_seeds=6, n_steps=10, p_grid=None, seed_base=2308, do_ssa=True):
    t0 = time.time()
    if p_grid is None:
        p_grid = [round(0.02 * i, 2) for i in range(16)]  # 0.00 to 0.30 step 0.02

    dim = chi ** n_qudits
    n_B = n_qudits // 2
    B_sites = tuple(range(n_B))
    R_sites = tuple(range(n_B, n_qudits))
    deph_targets = (n_B - 1, n_B)  # horizon/cavity interface pair
    bonds = build_brickwork_bonds(n_qudits)
    S_BH_max = float(n_B * np.log(chi))

    rng = np.random.default_rng(seed_base + 100 * n_qudits + chi)
    gates_per_seed = [
        [[unitary_group.rvs(chi * chi, random_state=rng) for _ in bonds] for _ in range(n_steps)]
        for _ in range(n_seeds)
    ]

    # Initial state: maximally entangled pair between interior 0 and exterior n_B, |0> elsewhere
    psi0 = np.zeros([chi] * n_qudits, dtype=np.complex128)
    for k in range(chi):
        idx = [0] * n_qudits
        idx[0] = k
        idx[n_B] = k
        psi0[tuple(idx)] = 1.0 / np.sqrt(chi)
    psi0_flat = psi0.reshape(dim)
    rho0 = np.outer(psi0_flat, psi0_flat.conj())

    sweep = []
    t_P_base = None

    for p_deph in p_grid:
        SB_all = np.zeros((n_seeds, n_steps + 1))
        SR_all = np.zeros((n_seeds, n_steps + 1))
        SBR_all = np.zeros((n_seeds, n_steps + 1))
        IBR_all = np.zeros((n_seeds, n_steps + 1))
        Fcav_all = np.zeros(n_seeds)
        dpi_viol = 0
        bek_viol = 0
        ssa_viol = 0
        ssa_max_lhs_minus_rhs = -1e9
        t_P_seeds = []

        for s in range(n_seeds):
            rho = rho0.copy()
            s_b0 = von_neumann_entropy(partial_trace(rho, n_qudits, chi, B_sites))
            s_r0 = von_neumann_entropy(partial_trace(rho, n_qudits, chi, R_sites))
            s_br0 = von_neumann_entropy(rho)
            SB_all[s, 0] = s_b0
            SR_all[s, 0] = s_r0
            SBR_all[s, 0] = s_br0
            IBR_all[s, 0] = s_b0 + s_r0 - s_br0
            s_br_pre = s_br0

            for t in range(1, n_steps + 1):
                for gate, (i, j) in zip(gates_per_seed[s][t - 1], bonds):
                    rho = apply_two_qudit_gate(rho, gate, n_qudits, chi, i, j)

                # Pre-dephasing mutual info for DPI check (unitary gates preserve S(BR)!)
                rho_B_pre = partial_trace(rho, n_qudits, chi, B_sites)
                rho_R_pre = partial_trace(rho, n_qudits, chi, R_sites)
                s_b_pre = von_neumann_entropy(rho_B_pre)
                s_r_pre = von_neumann_entropy(rho_R_pre)
                I_pre = s_b_pre + s_r_pre - s_br_pre

                if t == n_steps // 2:
                    Fcav_all[s] = exact_petz_coherent_cavity(p_deph, rho_B_pre, n_B, chi)

                rho = apply_dephasing_qudit(rho, p_deph, n_qudits, chi, deph_targets)

                rho_B = partial_trace(rho, n_qudits, chi, B_sites)
                rho_R = partial_trace(rho, n_qudits, chi, R_sites)
                s_b = von_neumann_entropy(rho_B)
                s_r = von_neumann_entropy(rho_R)
                s_br = von_neumann_entropy(rho)
                s_br_pre = s_br
                i_br = s_b + s_r - s_br

                SB_all[s, t] = s_b
                SR_all[s, t] = s_r
                SBR_all[s, t] = s_br
                IBR_all[s, t] = i_br

                if i_br > I_pre + 1e-10:
                    dpi_viol += 1
                if s_b > S_BH_max + 1e-10:
                    bek_viol += 1

                # STRICTLY FIXED SSA CHECK on contiguous triple (A=0, B=1, C=2):
                #   S(0,1,2) + S(1) <= S(0,1) + S(1,2)
                #   violation iff S(0,1,2) + S(1) - S(0,1) - S(1,2) > 1e-10
                if do_ssa and t in (1, n_steps // 2, n_steps):
                    s_012 = von_neumann_entropy(partial_trace(rho, n_qudits, chi, (0, 1, 2)))
                    s_1 = von_neumann_entropy(partial_trace(rho, n_qudits, chi, (1,)))
                    s_01 = von_neumann_entropy(partial_trace(rho, n_qudits, chi, (0, 1)))
                    s_12 = von_neumann_entropy(partial_trace(rho, n_qudits, chi, (1, 2)))
                    lhs_minus_rhs = s_012 + s_1 - s_01 - s_12
                    if lhs_minus_rhs > ssa_max_lhs_minus_rhs:
                        ssa_max_lhs_minus_rhs = lhs_minus_rhs
                    if lhs_minus_rhs > 1e-10:
                        ssa_viol += 1

            sr_seed = SR_all[s, :]
            sr_plate = np.mean(sr_seed[-3:])
            target = 0.90 * sr_plate
            t_p_val = float(n_steps)
            for t in range(1, n_steps + 1):
                if sr_seed[t] >= target:
                    denom = max(sr_seed[t] - sr_seed[t - 1], 1e-12)
                    t_p_val = (t - 1) + (target - sr_seed[t - 1]) / denom
                    break
            t_P_seeds.append(t_p_val)

        # Late-time window: last min(4, n_steps//2) steps
        late_k = min(4, max(2, n_steps // 2))
        SB_m = float(np.mean(SB_all[:, -late_k:]))
        SR_m = float(np.mean(SR_all[:, -late_k:]))
        SBR_m = float(np.mean(SBR_all[:, -late_k:]))
        IBR_m = float(np.mean(IBR_all[:, -late_k:]))
        tP_m = float(np.mean(t_P_seeds))
        if t_P_base is None:
            t_P_base = tP_m
        dt_P = tP_m - t_P_base

        F_bell = exact_petz_bell_fidelity(p_deph, chi)
        F_cav = float(np.mean(Fcav_all))
        r_c_ent = 1.24 * float(np.sqrt(1.0 + (SBR_m / (2.0 * S_BH_max)) * 0.15))
        r_c_petz = 1.24 * float(1.0 + 0.15 * (1.0 - F_bell))

        sweep.append({
            "p_deph": p_deph,
            "S_B": SB_m,
            "S_R": SR_m,
            "S_BR": SBR_m,
            "S_BR_over_S_BH": SBR_m / S_BH_max,
            "I_BR": IBR_m,
            "dt_P": dt_P,
            "F_petz_bell": F_bell,
            "F_petz_cav": F_cav,
            "r_c_ent": r_c_ent,
            "r_c_petz": r_c_petz,
            "dpi_viol": dpi_viol,
            "bek_viol": bek_viol,
            "ssa_viol": ssa_viol,
            "ssa_max_diff": float(ssa_max_lhs_minus_rhs),
        })

    p_arr = np.array([r["p_deph"] for r in sweep])
    I_arr = np.array([r["I_BR"] for r in sweep])
    F_arr = np.array([r["F_petz_bell"] for r in sweep])
    Fc_arr = np.array([r["F_petz_cav"] for r in sweep])
    rc_ent_arr = np.array([r["r_c_ent"] for r in sweep])
    SBR_frac_arr = np.array([r["S_BR_over_S_BH"] for r in sweep])

    p_crit_I50 = interp_crossing(p_arr, I_arr, 0.50 * I_arr[0])
    p_crit_rc_ent = interp_crossing(p_arr, rc_ent_arr, 1.31)
    p_crit_Fbell = interp_crossing(p_arr, F_arr, 0.85)
    p_crit_Fbell_exact = float(1.0 - np.sqrt(1.0 - 0.15 / (1.0 - 1.0 / chi)))
    p_crit_Fcav = interp_crossing(p_arr, Fc_arr, 0.85)

    # Also record normalized entropy production threshold: S(BR) / S_BH_max = 1.0 (Page saturation loss)
    p_crit_SBR_1 = interp_crossing(p_arr, SBR_frac_arr, 1.0)

    total_dpi = sum(r["dpi_viol"] for r in sweep)
    total_bek = sum(r["bek_viol"] for r in sweep)
    total_ssa = sum(r["ssa_viol"] for r in sweep)
    max_ssa_diff = max(r["ssa_max_diff"] for r in sweep)
    elapsed = time.time() - t0

    print(
        f"N={n_qudits}, chi={chi} (dim={dim:4d}, seeds={n_seeds}, steps={n_steps}, {elapsed:5.1f}s) | "
        f"p_I50={f'{p_crit_I50:.5f}' if p_crit_I50 else '  N/A  '} | "
        f"p_rc_ent={f'{p_crit_rc_ent:.5f}' if p_crit_rc_ent else '  N/A  '} | "
        f"p_Fbell={p_crit_Fbell_exact:.5f} | "
        f"p_Fcav={f'{p_crit_Fcav:.5f}' if p_crit_Fcav else '  N/A  '} | "
        f"DPI={total_dpi} Bek={total_bek} SSA={total_ssa} (max={max_ssa_diff:.2e})"
    )

    return {
        "N": n_qudits,
        "chi": chi,
        "dim": dim,
        "n_B": n_B,
        "S_BH_max": S_BH_max,
        "n_seeds": n_seeds,
        "n_steps": n_steps,
        "elapsed_s": elapsed,
        "p_crit_I50": p_crit_I50,
        "p_crit_rc_ent_1p31": p_crit_rc_ent,
        "p_crit_Fbell_085": p_crit_Fbell,
        "p_crit_Fbell_085_analytic": p_crit_Fbell_exact,
        "p_crit_Fcav_085": p_crit_Fcav,
        "p_crit_SBR_eq_SBH": p_crit_SBR_1,
        "total_dpi_viol": total_dpi,
        "total_bek_viol": total_bek,
        "total_ssa_viol": total_ssa,
        "max_ssa_lhs_minus_rhs": float(max_ssa_diff),
        "sweep": sweep,
    }


def main():
    print("=" * 124)
    print("WAVE 23 AGENT 8 — FINITE-SIZE EXACT TN SCALING OF p_deph^crit(N, chi)  [FIXED SSA SIGN CHECK]")
    print("=" * 124)

    p_grid = [0.00, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.30]
    configs = [
        (4, 2, 10, 10),
        (4, 3, 6, 10),
        (4, 4, 4, 8),
        (5, 2, 10, 10),
        (5, 3, 4, 8),
        (6, 2, 6, 10),
    ]

    results = []
    for N, chi, n_seeds, n_steps in configs:
        res = run_config(N, chi, n_seeds=n_seeds, n_steps=n_steps, p_grid=p_grid)
        results.append(res)

    # Finite-size scaling summary fits
    print("\n--- Finite-Size Scaling Summary ---")
    print(f"{'N':>2} {'chi':>3} {'dim':>5} {'S_BH':>6} | {'p_I50':>8} | {'p_rc_ent':>8} | {'p_Fbell':>8} | {'p_Fcav':>8} | {'p_SBR=SBH':>9} | {'SSA_v':>5}")
    print("-" * 92)
    for r in results:
        fmt = lambda v: f"{v:8.5f}" if v is not None else "    N/A "
        print(
            f"{r['N']:2d} {r['chi']:3d} {r['dim']:5d} {r['S_BH_max']:6.3f} | "
            f"{fmt(r['p_crit_I50'])} | {fmt(r['p_crit_rc_ent_1p31'])} | "
            f"{r['p_crit_Fbell_085_analytic']:8.5f} | {fmt(r['p_crit_Fcav_085'])} | "
            f"{fmt(r['p_crit_SBR_eq_SBH']):>9} | {r['total_ssa_viol']:5d}"
        )

    out_path = "/working_dir/c_423eb8670eaa21fe/finite_size_tn_scaling.json"
    with open(out_path, "w") as f:
        json.dump({"results": results}, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
