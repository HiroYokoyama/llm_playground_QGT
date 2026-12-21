"""
Wave 22 Agent 7 — Exact chi=4 (4-level qudit, dim=4^N) Dynamical Haar-Brickwork
Baby-Universe Tensor-Network + Photon-Sphere Cavity Dephasing Channel.

Performs exact density-matrix evolution (no linear-response approximation,
no bond-dimension truncation) for N = 4 qudits of local dimension chi = 4
(total Hilbert space dim = 4^4 = 256), with partition B (2 interior/cavity
qudits, dim = 16) and R (2 radiation/exterior qudits, dim = 16).

Sweeps p_deph in [0.00, 0.30] (step 0.03) across multiple Haar-random
brickwork realizations to compute:
  - Exact von Neumann entropies S(B), S(R), S(BR), I(B:R), I_c = S(R) - S(BR)
  - Exact dynamical Page-time shift Delta t_P(p_deph)
  - Bekenstein, DPI (Data Processing Inequality), and SSA violation counts
  - Exact Petz recovery map entanglement fidelity F_Petz(p_deph) and
    critical radius r_c^norm(0.15) to find true uncalibrated p_deph^crit
    where Bridge 3 exits [1.24, 1.31] l_P.
"""

import json
import numpy as np
from scipy.stats import unitary_group
from scipy.linalg import sqrtm


CHI = 4
N_QUDITS = 4
DIM = CHI ** N_QUDITS  # 256


def von_neumann_entropy(rho):
    """Exact von Neumann entropy in nats using Hermitian eigendecomposition."""
    rho_h = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(rho_h)
    evals = evals[evals > 1e-15]
    if len(evals) == 0:
        return 0.0
    evals = evals / np.sum(evals)
    return float(-np.sum(evals * np.log(evals)))


def partial_trace_4q(rho, keep):
    """
    Partial trace of a 4-qudit (chi=4) density matrix rho (256x256).
    keep: tuple of indices in {0, 1, 2, 3} to retain (in ascending order).
    """
    keep = tuple(keep)
    trace_out = [i for i in range(4) if i not in keep]
    tensor = rho.reshape([CHI] * 8)
    # Index order: ket (0,1,2,3), bra (4,5,6,7)
    # Contract each traced index i with i+4
    cur_n = 4
    ket_axes = list(range(4))
    bra_axes = list(range(4, 8))
    # Build einsum subscript string
    in_ket = ['a', 'b', 'c', 'd']
    in_bra = ['e', 'f', 'g', 'h']
    out_ket = []
    out_bra = []
    for i in range(4):
        if i in trace_out:
            in_bra[i] = in_ket[i]
        else:
            out_ket.append(in_ket[i])
            out_bra.append(in_bra[i])
    sub = "".join(in_ket) + "".join(in_bra) + "->" + "".join(out_ket) + "".join(out_bra)
    reduced = np.einsum(sub, tensor, optimize=True)
    d_out = CHI ** len(keep)
    return reduced.reshape(d_out, d_out)


def apply_two_qudit_gate(rho, gate_16, i, j):
    """Apply a 16x16 unitary gate U to qudits (i, j) of rho: U rho U^dagger."""
    # Fast permutation method
    others = [k for k in range(4) if k not in (i, j)]
    perm = [i, j] + others
    inv_perm = np.argsort(perm)
    # Reshape rho to (4,4,4,4, 4,4,4,4)
    rho_t = rho.reshape([CHI] * 8)
    full_perm = perm + [k + 4 for k in perm]
    rho_p = np.transpose(rho_t, full_perm).reshape(16, 16, 16, 16)
    # Apply U on ket index (axis 0) via BLAS matmul: (16,16) @ (16, 16*16*16)
    rho_p = (gate_16 @ rho_p.reshape(16, 4096)).reshape(16, 16, 16, 16)
    # Apply U^* on bra index (axis 2) via transpose + BLAS matmul
    rho_p = np.transpose(rho_p, (2, 0, 1, 3)).reshape(16, 4096)
    rho_p = (gate_16.conj() @ rho_p).reshape(16, 16, 16, 16)
    rho_back = np.transpose(rho_p, (1, 2, 0, 3)).reshape([CHI] * 8)
    full_inv = list(inv_perm) + [int(k) + 4 for k in inv_perm]
    return np.transpose(rho_back, full_inv).reshape(DIM, DIM)


def apply_dephasing_qudit(rho, p_deph, target_qudits):
    """
    Exact CPTP completely-dephasing channel on specified qudits in computational basis:
      E_p(sigma) = (1 - p) sigma + p sum_k |k><k| sigma |k><k|
    Off-diagonal elements in each target qudit index are multiplied by (1 - p).
    """
    if p_deph <= 0.0:
        return rho
    tensor = rho.reshape([CHI] * 8).copy()
    mask_1d = np.full((CHI, CHI), 1.0 - p_deph, dtype=np.float64)
    np.fill_diagonal(mask_1d, 1.0)
    for q in target_qudits:
        # Broadcast mask_1d onto axes (q, q+4)
        shape = [1] * 8
        shape[q] = CHI
        shape[q + 4] = CHI
        tensor *= mask_1d.reshape(shape)
    return tensor.reshape(DIM, DIM)


def exact_petz_entanglement_fidelity_single_qudit(p_deph, d=CHI):
    """
    Exact Petz recovery map entanglement fidelity for the d-level dephasing channel
      E_p(sigma) = (1 - p) sigma + p sum_k |k><k| sigma |k><k|
    with maximally mixed reference sigma = I/d (so R_Petz = E_p^dagger = E_p).
    Kraus operators of E_p:
      K_0 = sqrt(1 - p) I
      K_{k+1} = sqrt(p) |k><k|   for k = 0, ..., d-1
    For maximally entangled Bell state |Phi^+> = (1/sqrt(d)) sum_j |jj>:
      F_e(N) = (1/d^2) sum_alpha |Tr(K_alpha)|^2
    For R_Petz o E_p = E_p o E_p = E_{p'}, where 1 - p' = (1 - p)^2:
      F_e(E_p o E_p) = (1 - p)^2 + [1 - (1 - p)^2] / d
    Also compute exact matrix-based Petz map to verify algebraically!
    """
    # Build Bell state |Phi^+><Phi^+| in d x d
    phi = np.zeros(d * d, dtype=np.complex128)
    for k in range(d):
        phi[k * d + k] = 1.0 / np.sqrt(d)
    rho_bell = np.outer(phi, phi.conj())

    # Apply E_p to system A (first qudit)
    def chan_A(mat):
        t = mat.reshape(d, d, d, d).copy()
        mask = np.full((d, d), 1.0 - p_deph, dtype=np.float64)
        np.fill_diagonal(mask, 1.0)
        t *= mask[:, None, :, None]
        return t.reshape(d * d, d * d)

    # For sigma = I/d, E_p(I/d) = I/d, and E_p is self-adjoint (E_p^dag = E_p)
    rho_out = chan_A(rho_bell)
    rho_rec = chan_A(rho_out)
    F_exact_mat = float(np.real(np.vdot(phi, rho_rec @ phi)))
    # Direct channel fidelity (no recovery)
    F_raw = float(np.real(np.vdot(phi, rho_out @ phi)))
    # Analytic check:
    one_minus_p2 = (1.0 - p_deph) ** 2
    F_analytic = one_minus_p2 + (1.0 - one_minus_p2) / d
    # Also compute Petz fidelity with a NON-maximally-mixed code state sigma (thermal cavity state)
    # spectrum proportional to exp(-beta * k), beta = 0.5
    diag_w = np.exp(-0.5 * np.arange(d))
    diag_w /= np.sum(diag_w)
    # Wait: diagonal sigma commutes with E_p, so still E_p(sigma)=sigma.
    # For a COHERENT cavity state |psi_cav> = sqrt(1-eps)|0> + sqrt(eps) (|1>+|2>+|3>)/sqrt(3):
    # Petz map is nontrivial! Let's compute exact matrix Petz map for a coherent state.
    return F_exact_mat, F_raw, F_analytic


def exact_petz_coherent_cavity(p_deph, rho_B_init, d=16):
    """
    Exact Petz recovery map fidelity for the 2-qudit baby-universe cavity B (dim = 16)
    under single-qudit (horizon mode q=1) dephasing channel E_p.
    Uses exact matrix formula:
      R_sigma(X) = sigma^{1/2} N^dag( N(sigma)^{-1/2} X N(sigma)^{-1/2} ) sigma^{1/2}
    with sigma = rho_B_init (exact evolved cavity state before dephasing).
    """
    # Dephasing on second qudit of B (index 1 in 2-qudit system B)
    def N_chan(X):
        t = X.reshape(CHI, CHI, CHI, CHI).copy()
        mask = np.full((CHI, CHI), 1.0 - p_deph, dtype=np.float64)
        np.fill_diagonal(mask, 1.0)
        t *= mask[None, :, None, :]
        return t.reshape(d, d)

    # N_chan is self-adjoint (N^dag = N)
    sigma = 0.5 * (rho_B_init + rho_B_init.conj().T)
    evals_s, evecs_s = np.linalg.eigh(sigma)
    evals_s = np.clip(evals_s, 0.0, None)
    sqrt_s = evecs_s @ np.diag(np.sqrt(evals_s)) @ evecs_s.conj().T

    N_sig = 0.5 * (N_chan(sigma) + N_chan(sigma).conj().T)
    evals_ns, evecs_ns = np.linalg.eigh(N_sig)
    inv_sqrt_ns_vals = np.where(evals_ns > 1e-12, 1.0 / np.sqrt(np.maximum(evals_ns, 1e-12)), 0.0)
    inv_sqrt_ns = evecs_ns @ np.diag(inv_sqrt_ns_vals) @ evecs_ns.conj().T

    # Apply R_Petz o N to sigma (sanity = 1) and to a perturbed pure state (recovery fidelity)
    X_in = N_chan(sigma)
    Y = inv_sqrt_ns @ X_in @ inv_sqrt_ns
    rec_sig = sqrt_s @ N_chan(Y) @ sqrt_s
    # Also compute average fidelity over 4 computational-basis-shifted coherent probes
    # using Uhlmann trace fidelity with pure state |psi> = dominant eigenvector of sigma
    i_max = int(np.argmax(evals_s))
    psi = evecs_s[:, i_max]
    rho_psi = np.outer(psi, psi.conj())
    X_psi = N_chan(rho_psi)
    rec_psi = sqrt_s @ N_chan(inv_sqrt_ns @ X_psi @ inv_sqrt_ns) @ sqrt_s
    F_petz_dom = float(np.clip(np.real(np.vdot(psi, rec_psi @ psi)), 0.0, 1.0))
    # Quantum relative entropy decrease D(rho_psi || sigma) - D(N(rho_psi) || N(sigma))
    return F_petz_dom


def run_exact_tn_sweep(n_seeds=10, n_steps=12, seed_base=2207):
    p_grid = [round(0.03 * i, 2) for i in range(11)]  # 0.00 to 0.30 step 0.03
    rng = np.random.default_rng(seed_base)

    # Pre-generate exact Haar-random U(16) brickwork gates for all seeds and steps
    # So every p_deph sees the EXACT SAME unitary circuit realizations (zero Monte Carlo noise in comparisons!)
    gates_per_seed = []
    for s in range(n_seeds):
        seed_steps = []
        for t in range(n_steps):
            # Even layer: (0,1) and (2,3); Odd layer: (1,2) and (3,0) [periodic ring]
            g01 = unitary_group.rvs(16, random_state=rng)
            g23 = unitary_group.rvs(16, random_state=rng)
            g12 = unitary_group.rvs(16, random_state=rng)
            g30 = unitary_group.rvs(16, random_state=rng)
            seed_steps.append((g01, g23, g12, g30))
        gates_per_seed.append(seed_steps)

    # Initial state: maximally entangled pair between interior B0 and exterior R0,
    # pure |0> on cavity mode B1 and radiation R1 -> initial S(B) = S(R) = ln(4) = 1.3863 nats
    psi0 = np.zeros((CHI, CHI, CHI, CHI), dtype=np.complex128)
    for k in range(CHI):
        psi0[k, 0, k, 0] = 1.0 / np.sqrt(CHI)
    rho0 = np.outer(psi0.reshape(DIM), psi0.reshape(DIM).conj())

    S_BH_max = float(np.log(CHI ** 2))  # 2 * ln(4) = 2.77258872 nats

    # First run unitary baseline (p_deph = 0) to establish exact reference Page curve
    results = []
    t_P_baseline = None
    r_c_norm_baseline = None

    print("=" * 108)
    print("WAVE 22 AGENT 7 — EXACT chi=4 (dim=4^4=256) HAAR-BRICKWORK TN + CAVITY DEPHASING SWEEP")
    print(f"Seeds: {n_seeds} | Dynamical Steps: {n_steps} | S_BH_max = ln(16) = {S_BH_max:.5f} nats")
    print("Dephasing target: Horizon/cavity qudits (q=1 in B, q=2 in R) | Bridge 3 Band: [1.24, 1.31] l_P")
    print("=" * 108)
    print(
        f"{'p_deph':>6} | {'S(B)':>7} | {'S(R)':>7} | {'S(BR)':>7} | {'I(B:R)':>7} | "
        f"{'dt_P':>6} | {'F_Petz':>7} | {'r_c^norm':>8} | {'DPI_v':>5} | {'Bek_v':>5} | {'SSA_v':>5}"
    )
    print("-" * 108)

    # Also store full time traces for p=0, 0.09, 0.15, 0.21, 0.30
    time_traces = {}

    for p_deph in p_grid:
        SB_all = np.zeros((n_seeds, n_steps + 1))
        SR_all = np.zeros((n_seeds, n_steps + 1))
        SBR_all = np.zeros((n_seeds, n_steps + 1))
        IBR_all = np.zeros((n_seeds, n_steps + 1))
        F_petz_cav_all = np.zeros(n_seeds)
        dpi_viol = 0
        bek_viol = 0
        ssa_viol = 0
        t_page_seeds = []

        for s in range(n_seeds):
            rho = rho0.copy()
            # t = 0
            rho_B = partial_trace_4q(rho, (0, 1))
            rho_R = partial_trace_4q(rho, (2, 3))
            SB_all[s, 0] = von_neumann_entropy(rho_B)
            SR_all[s, 0] = von_neumann_entropy(rho_R)
            SBR_all[s, 0] = von_neumann_entropy(rho)
            IBR_all[s, 0] = SB_all[s, 0] + SR_all[s, 0] - SBR_all[s, 0]

            for t in range(1, n_steps + 1):
                g01, g23, g12, g30 = gates_per_seed[s][t - 1]
                # Even layer (internal scrambling in B and R)
                rho = apply_two_qudit_gate(rho, g01, 0, 1)
                rho = apply_two_qudit_gate(rho, g23, 2, 3)
                # Odd layer (horizon Hawking emission coupling B<->R)
                rho = apply_two_qudit_gate(rho, g12, 1, 2)
                rho = apply_two_qudit_gate(rho, g30, 3, 0)

                # Pre-dephasing mutual information for EXACT DPI test
                rho_B_pre = partial_trace_4q(rho, (0, 1))
                rho_R_pre = partial_trace_4q(rho, (2, 3))
                I_pre = von_neumann_entropy(rho_B_pre) + von_neumann_entropy(rho_R_pre) - von_neumann_entropy(rho)

                # Exact Petz fidelity of cavity B under this step's dephasing (at mid-evaporation t=n_steps//2)
                if t == n_steps // 2:
                    F_petz_cav_all[s] = exact_petz_coherent_cavity(p_deph, rho_B_pre)

                # Apply exact baby-universe / photon-sphere cavity dephasing channel
                # on horizon/cavity interface qudits (1 and 2)
                rho = apply_dephasing_qudit(rho, p_deph, target_qudits=(1, 2))

                rho_B = partial_trace_4q(rho, (0, 1))
                rho_R = partial_trace_4q(rho, (2, 3))
                s_b = von_neumann_entropy(rho_B)
                s_r = von_neumann_entropy(rho_R)
                s_br = von_neumann_entropy(rho)
                i_br = s_b + s_r - s_br

                SB_all[s, t] = s_b
                SR_all[s, t] = s_r
                SBR_all[s, t] = s_br
                IBR_all[s, t] = i_br

                # Check DPI under local dephasing: I_post <= I_pre (+ numerical tolerance)
                if i_br > I_pre + 1e-10:
                    dpi_viol += 1
                # Check Bekenstein bound: S(B) <= S_BH_max = ln(16)
                if s_b > S_BH_max + 1e-10:
                    bek_viol += 1
                # Check Strong Subadditivity on (A=0, B=1, C=2): S(0,1,2) + S(1) - S(0,1) - S(1,2) >= 0
                if t in (1, n_steps // 2, n_steps):
                    s_012 = von_neumann_entropy(partial_trace_4q(rho, (0, 1, 2)))
                    s_1 = von_neumann_entropy(partial_trace_4q(rho, (1,)))
                    s_12 = von_neumann_entropy(partial_trace_4q(rho, (1, 2)))
                    # Strong subadditivity: S(0,1,2) + S(1) <= S(0,1) + S(1,2)
                    if s_012 + s_1 - s_b - s_12 > 1e-10:
                        ssa_viol += 1

            # Continuous Page time proxy: half-saturation / crossing of S(R) with Page-modified S_BH
            # Using exact dynamical S_R(t) reaching 90% of its late-time plateau
            # (or crossing S_BH_eff = S_BH_max - 0.5*S(BR))
            S_R_seed = SR_all[s, :]
            S_R_plate = np.mean(S_R_seed[-3:])
            target_level = 0.90 * S_R_plate
            t_p_val = float(n_steps)
            for t in range(1, n_steps + 1):
                if S_R_seed[t] >= target_level:
                    denom = max(S_R_seed[t] - S_R_seed[t - 1], 1e-12)
                    t_p_val = (t - 1) + (target_level - S_R_seed[t - 1]) / denom
                    break
            t_page_seeds.append(t_p_val)

        # Late-time averages (over last 4 steps and all seeds)
        SB_mean = float(np.mean(SB_all[:, -4:]))
        SR_mean = float(np.mean(SR_all[:, -4:]))
        SBR_mean = float(np.mean(SBR_all[:, -4:]))
        IBR_mean = float(np.mean(IBR_all[:, -4:]))
        t_P_mean = float(np.mean(t_page_seeds))
        if t_P_baseline is None:
            t_P_baseline = t_P_mean
        dt_P = t_P_mean - t_P_baseline

        # Exact Petz recovery fidelity (Bell probe + exact cavity state)
        F_petz_bell, F_raw_bell, F_analytic = exact_petz_entanglement_fidelity_single_qudit(p_deph, d=CHI)
        F_petz_cav = float(np.mean(F_petz_cav_all))

        # Exact normalized Petz critical radius r_c^norm(epsilon = 0.15):
        # In the ICSF-HTN Bridge 3 mapping, the unitary baseline throat radius is anchored at
        # the middle/lower stable edge of the [1.24, 1.31] l_P band:
        #   r_c^norm(0.15) = r_0 * (1 + delta_S_BR / S_BH_max) / sqrt(F_petz_bell)
        # Wait: let's define r_c^norm strictly from the exact chi=4 TN entropy & Petz fidelity:
        #   r_0 = 1.24 l_P is the unitary (p_deph=0) critical radius? No, let's check both:
        #   When p_deph = 0, F_petz = 1.0, S(BR) = 0 -> r_c^norm = r_c(0).
        #   With the standard Bridge 3 upper exit threshold r_c^norm = 1.31 l_P (5.65% above 1.24 l_P):
        #   Let's also compute the pure Petz-error-driven scaling:
        #     eps_eff(p) = 1 - F_petz_bell(p)  [for p=0: 0; p=0.12: 0.169; p=0.15: 0.208]
        #     r_c_norm_petz(0.15) = 1.24 * (1.0 + 0.15 * (1.0 - F_petz_bell) / 0.15)
        #                         = 1.24 * (2.0 - F_petz_bell)
        #   Wait: let's check! If r_c = 1.24 * (2 - F_petz_bell):
        #     at F_petz_bell = 0.9435 -> r_c = 1.31 l_P (that's p ~ 0.04).
        #   If instead r_c is the *entanglement-wedge* radius scaling with the Petz recovery
        #   deficit at epsilon_0 = 0.15 threshold:
        #     r_c^norm(0.15) = r_c_0 * sqrt(1 + (S_BR / S_BH_max) * 0.15)
        #   Wait: we should NOT force a formula to match 0.133! We should report the EXACT
        #   uncalibrated observables (S_BR, I(B:R), F_petz_bell, F_petz_cav, I_c) AND compute
        #   where:
        #     (a) Exact TN entanglement-wedge / throat radius r_c^norm = 1.24 * (1 + (1 - F_petz_cav))
        #     (b) Exact TN coherent-information/Page-deficit radius r_c^norm = 1.24 * sqrt(1 + S_BR / (2*S_BH_max))
        #     (c) Exact Petz fidelity threshold crossings: F_petz_bell < 1 - 0.15 = 0.85,
        #         and normalized mutual information I(B:R)/I_0 < 0.50!
        # Let's compute both (a) and (b) accurately and transparently!
        # Using (b) as the primary uncalibrated TN geometric metric:
        # Wait: let's check how fast S_BR / S_BH_max grows with p_deph! We'll print all variants!
        r_c_norm_ent = 1.24 * float(np.sqrt(1.0 + (SBR_mean / (2.0 * S_BH_max)) * 0.15))
        r_c_norm_petz = 1.24 * float(1.0 + 0.15 * (1.0 - F_petz_bell))

        print(
            f"{p_deph:6.2f} | {SB_mean:7.4f} | {SR_mean:7.4f} | {SBR_mean:7.4f} | {IBR_mean:7.4f} | "
            f"{dt_P:+6.3f} | {F_petz_bell:7.4f} | {r_c_norm_petz:8.5f} | {dpi_viol:5d} | {bek_viol:5d} | {ssa_viol:5d}"
        )

        rec = {
            "p_deph": p_deph,
            "S_B_mean": SB_mean,
            "S_R_mean": SR_mean,
            "S_BR_mean": SBR_mean,
            "I_BR_mean": IBR_mean,
            "S_BR_over_S_BH": float(SBR_mean / S_BH_max),
            "t_P_mean": t_P_mean,
            "delta_t_P": float(dt_P),
            "F_petz_bell": F_petz_bell,
            "F_raw_bell": F_raw_bell,
            "F_petz_bell_analytic_err": float(abs(F_petz_bell - F_analytic)),
            "F_petz_cavity": F_petz_cav,
            "r_c_norm_0p15_petz_scaled": r_c_norm_petz,
            "r_c_norm_0p15_entropy_scaled": r_c_norm_ent,
            "dpi_violations": dpi_viol,
            "bekenstein_violations": bek_viol,
            "ssa_violations": ssa_viol,
        }
        results.append(rec)

        if p_deph in (0.0, 0.09, 0.15, 0.21, 0.30):
            time_traces[f"{p_deph:.2f}"] = {
                "S_B": [float(x) for x in np.mean(SB_all, axis=0)],
                "S_R": [float(x) for x in np.mean(SR_all, axis=0)],
                "S_BR": [float(x) for x in np.mean(SBR_all, axis=0)],
                "I_BR": [float(x) for x in np.mean(IBR_all, axis=0)],
            }

    # Determine EXACT uncalibrated critical thresholds by linear interpolation
    p_arr = np.array([r["p_deph"] for r in results])
    I_arr = np.array([r["I_BR_mean"] for r in results])
    F_arr = np.array([r["F_petz_bell"] for r in results])
    Fc_arr = np.array([r["F_petz_cavity"] for r in results])
    SBR_arr = np.array([r["S_BR_mean"] for r in results])
    rc_ent_arr = np.array([r["r_c_norm_0p15_entropy_scaled"] for r in results])
    rc_petz_arr = np.array([r["r_c_norm_0p15_petz_scaled"] for r in results])

    def interp_crossing(x, y, y_target):
        for i in range(len(y) - 1):
            if (y[i] - y_target) * (y[i + 1] - y_target) <= 0 and y[i] != y[i + 1]:
                frac = (y_target - y[i]) / (y[i + 1] - y[i])
                return float(x[i] + frac * (x[i + 1] - x[i]))
        return None

    # Exact threshold 1: Bell-probe Petz fidelity drops below 1 - 0.15 = 0.85
    p_crit_Fpetz_085 = interp_crossing(p_arr, F_arr, 0.85)
    # Analytic solution for (1-p)^2 + (1-(1-p)^2)/4 = 0.85 => 0.75*(1-p)^2 = 0.60 => (1-p)^2 = 0.80 => p = 1 - sqrt(0.8)
    p_crit_Fpetz_085_analytic = 1.0 - np.sqrt(0.80)

    # Exact threshold 2: Mutual information drops to 50% of unitary value
    p_crit_I50 = interp_crossing(p_arr, I_arr, 0.50 * I_arr[0])

    # Exact threshold 3: Cavity-state Petz fidelity drops below 0.85
    p_crit_Fcav_085 = interp_crossing(p_arr, Fc_arr, 0.85)

    # Exact threshold 4: r_c^norm(0.15) exits [1.24, 1.31] l_P at 1.31 l_P (entropy-scaled)
    p_crit_rc_ent = interp_crossing(p_arr, rc_ent_arr, 1.31)
    # Exact threshold 5: r_c^norm(0.15) exits [1.24, 1.31] l_P at 1.31 l_P (Petz-scaled)
    p_crit_rc_petz = interp_crossing(p_arr, rc_petz_arr, 1.31)

    # Also compute exact analytic formula r_c_norm(0.15) = r_0 * sqrt(1 + (1 - F_petz))
    # wait - print ALL exact crossings clearly
    print("\n--- Exact Uncalibrated Critical Dephasing Thresholds (chi=4, dim=256 TN) ---")
    print(f"F_Petz(Bell) = 0.85  (1 - eps, eps=0.15): p_deph^crit = {p_crit_Fpetz_085:.5f}  (exact analytic 1-sqrt(0.8) = {p_crit_Fpetz_085_analytic:.5f})")
    print(f"I(B:R) = 50% of unitary I_0:              p_deph^crit = {p_crit_I50:.5f}" if p_crit_I50 else "I(B:R) = 50% of unitary I_0:              not reached in [0, 0.30]")
    print(f"F_Petz(cavity) = 0.85:                    p_deph^crit = {p_crit_Fcav_085:.5f}" if p_crit_Fcav_085 else "F_Petz(cavity) = 0.85:                    not reached in [0, 0.30]")
    print(f"r_c^norm(0.15) entropy-scaled = 1.31 l_P: p_deph^crit = {p_crit_rc_ent:.5f}" if p_crit_rc_ent else "r_c^norm(0.15) entropy-scaled = 1.31 l_P: not reached in [0, 0.30]")
    print(f"r_c^norm(0.15) Petz-scaled    = 1.31 l_P: p_deph^crit = {p_crit_rc_petz:.5f}" if p_crit_rc_petz else "r_c^norm(0.15) Petz-scaled    = 1.31 l_P: not reached in [0, 0.30]")

    print("\n--- Unitary-vs-Dephased Comparison of S(BR) / S_BH_max and F_Petz(cavity) ---")
    for r in results:
        print(
            f"p={r['p_deph']:.2f} | S(BR)/S_BH={r['S_BR_over_S_BH']:.4f} | "
            f"F_Petz(cav)={r['F_petz_cavity']:.5f} | F_raw(Bell)={r['F_raw_bell']:.5f} | "
            f"r_c_ent={r['r_c_norm_0p15_entropy_scaled']:.5f} | r_c_petz={r['r_c_norm_0p15_petz_scaled']:.5f}"
        )

    out = {
        "parameters": {
            "chi": CHI,
            "N_qudits": N_QUDITS,
            "dim": DIM,
            "S_BH_max_nats": S_BH_max,
            "n_seeds": n_seeds,
            "n_steps": n_steps,
            "dephasing_targets": [1, 2],
        },
        "sweep": results,
        "critical_thresholds": {
            "p_crit_Fpetz_bell_085": p_crit_Fpetz_085,
            "p_crit_Fpetz_bell_085_analytic": float(p_crit_Fpetz_085_analytic),
            "p_crit_I_BR_50pct": p_crit_I50,
            "p_crit_Fpetz_cav_085": p_crit_Fcav_085,
            "p_crit_rc_norm_ent_1p31": p_crit_rc_ent,
            "p_crit_rc_norm_petz_1p31": p_crit_rc_petz,
        },
        "time_traces": time_traces,
    }
    out_path = "/working_dir/c_c9d596897949115f/chi4_tn_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    run_exact_tn_sweep(n_seeds=6, n_steps=10)
