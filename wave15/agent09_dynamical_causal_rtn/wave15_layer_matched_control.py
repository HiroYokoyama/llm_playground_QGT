"""
Wave 15 Agent 9 — Strict Control Experiment:
Per-layer link-density matched causal-set foliation (matching expected links
at EVERY layer k = 0..T-1) to test whether dynamical entanglement separation
between Minkowski, dS_4 (H=1.0, 1.5), and Kasner survives after eliminating
the comoving horizon front-loading confound.
"""
import json
import time
import numpy as np
from scipy import stats

import wave15_causal_set_rtn as w


def calibrate_per_layer_box_L(N, T, dt, target_per_layer, geom, H=0.0, t0=0.5, n_trials=60, seed=42):
    """
    Calibrate box_L[k] independently for each transition k = 0..T-1 so that
    E[links(k)] == target_per_layer at every time slice!
    """
    rng = np.random.default_rng(seed)
    times = t0 + np.arange(T + 1) * dt
    box_Ls = []
    for k in range(T):
        lo, hi = 0.02, 8.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            counts = []
            for _ in range(n_trials):
                c1 = rng.uniform(-mid / 2.0, mid / 2.0, size=(N, 3))
                c2 = rng.uniform(-mid / 2.0, mid / 2.0, size=(N, 3))
                L = w.causal_links_between_layers(c1, times[k], c2, times[k + 1], geom, H=H)
                counts.append(int(L.sum()))
            if np.mean(counts) > target_per_layer:
                lo = mid
            else:
                hi = mid
        box_Ls.append(0.5 * (lo + hi))
    return box_Ls


def sample_layer_matched_causal_set(N, T, dt, box_Ls, geom, H=0.0, t0=0.5, rng=None):
    """
    For each transition k, sample coordinates in physical-matched box [-box_Ls[k]/2, box_Ls[k]/2]^3
    so expected links per layer is constant across all geometries and all times.
    """
    if rng is None:
        rng = np.random.default_rng()
    times = t0 + np.arange(T + 1) * dt
    adj_list = []
    coords_pairs = []
    for k in range(T):
        b = box_Ls[k]
        c1 = rng.uniform(-b / 2.0, b / 2.0, size=(N, 3))
        c2 = rng.uniform(-b / 2.0, b / 2.0, size=(N, 3))
        c1 = c1[np.argsort(c1[:, 0])]
        c2 = c2[np.argsort(c2[:, 0])]
        L = w.causal_links_between_layers(c1, times[k], c2, times[k + 1], geom, H=H)
        adj_list.append(L)
        coords_pairs.append((c1, c2))
    return times, coords_pairs, adj_list


def run_single_lm(N, T, dt, box_Ls, chi, geom, H, t0, rng):
    times, coords_pairs, adj_list = sample_layer_matched_causal_set(
        N, T, dt, box_Ls, geom, H=H, t0=t0, rng=rng
    )
    layer_links = [int(L.sum()) for L in adj_list]
    total_links = sum(layer_links)

    layer_gates = []
    for k, L in enumerate(adj_list):
        ii, jj = np.where(L)
        edges = list(zip(ii.tolist(), jj.tolist()))
        rng.shuffle(edges)
        gates = [
            (i, j, w.haar_unitary(chi, rng) if i == j else w.haar_unitary(chi * chi, rng))
            for (i, j) in edges
        ]
        layer_gates.append(gates)

    # Half-chain entanglement
    psi = np.zeros((chi,) * N, dtype=np.complex128)
    psi[(0,) * N] = 1.0
    half = N // 2
    S_half = [0.0]
    for k in range(T):
        for (i, j, U) in layer_gates[k]:
            psi = w.apply_two_site_gate(psi, U, i, j)
        S_half.append(w.von_neumann_entropy_bits(psi, range(half)))

    # Tripartite mutual information I_3
    if N == 8:
        regA, regB, regC = [0, 1], [2, 3], [4, 5]
    else:
        regA, regB, regC = [0], [1, 2], [3]
    psi_i3 = np.zeros((chi,) * N, dtype=np.complex128)
    psi_i3[(0,) * N] = 1.0
    I3_traj = [0.0]
    for k in range(T):
        for (i, j, U) in layer_gates[k]:
            psi_i3 = w.apply_two_site_gate(psi_i3, U, i, j)
        I3_traj.append(w.tripartite_mutual_info(psi_i3, regA, regB, regC))

    # Petz recovery d_bulk=3 late & early (keep N-2 sites)
    keep_axes = list(range(1, N - 1))
    d_bulk = 3
    t_late = T // 2
    if d_bulk <= chi:
        s1 = N // 2
        psi_e = np.zeros((d_bulk,) + (chi,) * N, dtype=np.complex128)
        for a in range(d_bulk):
            idx = [0] * (N + 1); idx[0] = a; idx[1 + s1] = a
            psi_e[tuple(idx)] = 1.0 / np.sqrt(d_bulk)
        for k in range(T):
            for (i, j, U) in layer_gates[k]:
                psi_e = w.apply_two_site_gate(psi_e, U, i + 1, j + 1)
        F_d3_early = w.petz_recovery_fidelity(psi_e, keep_axes, d_bulk)

        psi_l = np.zeros((d_bulk,) + (chi,) * N, dtype=np.complex128)
        for a in range(d_bulk):
            idx = [0] * (N + 1); idx[0] = a; idx[1 + s1] = a
            psi_l[tuple(idx)] = 1.0 / np.sqrt(d_bulk)
        for k in range(t_late, T):
            for (i, j, U) in layer_gates[k]:
                psi_l = w.apply_two_site_gate(psi_l, U, i + 1, j + 1)
        F_d3_late = w.petz_recovery_fidelity(psi_l, keep_axes, d_bulk)
    else:
        s1, s2 = N // 2 - 1, N // 2
        basis = [(0, 0), (0, 1), (1, 0)]
        psi_e = np.zeros((d_bulk,) + (chi,) * N, dtype=np.complex128)
        for a, (b1, b2) in enumerate(basis):
            idx = [0] * (N + 1); idx[0] = a; idx[1 + s1] = b1; idx[1 + s2] = b2
            psi_e[tuple(idx)] = 1.0 / np.sqrt(d_bulk)
        for k in range(T):
            for (i, j, U) in layer_gates[k]:
                psi_e = w.apply_two_site_gate(psi_e, U, i + 1, j + 1)
        F_d3_early = w.petz_recovery_fidelity(psi_e, keep_axes, d_bulk)

        psi_l = np.zeros((d_bulk,) + (chi,) * N, dtype=np.complex128)
        for a, (b1, b2) in enumerate(basis):
            idx = [0] * (N + 1); idx[0] = a; idx[1 + s1] = b1; idx[1 + s2] = b2
            psi_l[tuple(idx)] = 1.0 / np.sqrt(d_bulk)
        for k in range(t_late, T):
            for (i, j, U) in layer_gates[k]:
                psi_l = w.apply_two_site_gate(psi_l, U, i + 1, j + 1)
        F_d3_late = w.petz_recovery_fidelity(psi_l, keep_axes, d_bulk)

    Sh = np.array(S_half)
    i3 = np.array(I3_traj)
    neg_idx = np.where(i3 < -1e-4)[0]
    t_mono = float(neg_idx[0] * dt) if len(neg_idx) > 0 else float((T + 1) * dt)

    return {
        "total_links": float(total_links),
        "layer_links": layer_links,
        "v_E_early": float((Sh[2] - Sh[0]) / (2.0 * dt * np.log2(chi))),
        "S_final": float(Sh[-1]),
        "t_mono": t_mono,
        "I3_mid": float(i3[min(3, T)]),
        "I3_final": float(i3[-1]),
        "scram_rate": float(-np.min(np.diff(i3) / dt)),
        "F_d3_early": float(F_d3_early),
        "F_d3_late": float(F_d3_late),
    }


def main():
    geoms = [
        ("Minkowski", "minkowski", 0.0),
        ("dS4_H1.0", "ds4", 1.0),
        ("dS4_H1.5", "ds4", 1.5),
        ("Kasner", "kasner", 0.0),
    ]
    N, T, dt, t0 = 8, 6, 0.25, 0.5
    chi, target_per_layer, n_ens = 2, 4.0, 80

    t_start = time.time()
    all_rows = {}
    print(f"=== PER-LAYER LINK-MATCHED CONTROL (chi={chi}, N={N}, T={T}, target/layer={target_per_layer}, n_ens={n_ens}) ===")
    for g_idx, (label, geom, H) in enumerate(geoms):
        box_Ls = calibrate_per_layer_box_L(
            N, T, dt, target_per_layer, geom, H=H, t0=t0, n_trials=60, seed=500 + g_idx * 50
        )
        rng = np.random.default_rng(7000 + g_idx * 1000)
        rows = [run_single_lm(N, T, dt, box_Ls, chi, geom, H, t0, rng) for _ in range(n_ens)]
        all_rows[label] = rows
        ll = np.mean([r["layer_links"] for r in rows], axis=0)
        tot = np.mean([r["total_links"] for r in rows])
        ll_str = " ".join(f"{v:4.2f}" for v in ll)
        print(f"  {label:10s}: total={tot:5.2f}  layers=[{ll_str}]")

    print(f"  Completed in {time.time() - t_start:.1f}s\n")

    mets = ["v_E_early", "S_final", "t_mono", "I3_mid", "I3_final", "scram_rate", "F_d3_early", "F_d3_late"]
    print(f"{'Metric':14s} " + " ".join(f"{g:>15s}" for g, _, _ in geoms))
    for met in mets:
        vals = [f"{np.mean([r[met] for r in all_rows[g]]):6.3f}+/-{np.std([r[met] for r in all_rows[g]]):<5.3f}" for g, _, _ in geoms]
        print(f"{met:14s} " + " ".join(f"{v:>15s}" for v in vals))

    pooled_links = np.array([r["total_links"] for g, _, _ in geoms for r in all_rows[g]])
    pooled_labels = np.array([g for g, _, _ in geoms for r in all_rows[g]])

    print("\n--- Link-Residualized Pairwise t-tests (Per-Layer Matched Control) ---")
    print(f"{'Metric':14s} {'Mink vs dS1.0':>18s} {'Mink vs dS1.5':>18s} {'dS1.0 vs dS1.5':>18s} {'Mink vs Kas':>18s} {'rho_H (p)':>16s}")
    stats_out = {}
    for met in mets:
        y = np.array([r[met] for g, _, _ in geoms for r in all_rows[g]])
        y_res = w.residualize(y, pooled_links)
        def fmt(g1, g2):
            t, p = stats.ttest_ind(y_res[pooled_labels == g1], y_res[pooled_labels == g2], equal_var=False)
            return f"t={t:+5.2f}({p:.1e})", float(t), float(p)
        s1, t1, p1 = fmt("Minkowski", "dS4_H1.0")
        s2, t2, p2 = fmt("Minkowski", "dS4_H1.5")
        s3, t3, p3 = fmt("dS4_H1.0", "dS4_H1.5")
        s4, t4, p4 = fmt("Minkowski", "Kasner")
        h_mask = np.isin(pooled_labels, ["Minkowski", "dS4_H1.0", "dS4_H1.5"])
        H_vals = np.where(pooled_labels[h_mask] == "Minkowski", 0.0, np.where(pooled_labels[h_mask] == "dS4_H1.0", 1.0, 1.5))
        rho, prho = stats.spearmanr(H_vals, y_res[h_mask])
        print(f"{met:14s} {s1:>18s} {s2:>18s} {s3:>18s} {s4:>18s} {rho:+5.2f}({prho:.1e})")
        stats_out[met] = {
            "Mink_vs_dS1.0": {"t": t1, "p": p1},
            "Mink_vs_dS1.5": {"t": t2, "p": p2},
            "dS1.0_vs_dS1.5": {"t": t3, "p": p3},
            "Mink_vs_Kas": {"t": t4, "p": p4},
            "rho_H": float(rho), "p_rho": float(prho),
        }

    with open("/working_dir/c_07847170e527ffbe/wave15_layer_matched_results.json", "w") as f:
        json.dump({"stats": stats_out}, f, indent=2)


if __name__ == "__main__":
    main()
