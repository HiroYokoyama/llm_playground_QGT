"""Wave 19 Agent 1: First-principles stretched-horizon doorway coupling
(kappa_rad, Gamma_abs/Gamma_rad) from exact Kerr l=2, m=2 greybody factors
and chi=4 Haar-brickwork Heidelberg S-matrix (D=256, d=6).

Pure local Python (numpy/scipy). Reads kerr_greybody_results.json from Step 1.
"""

import json
import numpy as np
from scipy.stats import unitary_group


# ---------------------------------------------------------------------------
# 1. chi=4 Haar-Brickwork Unitary Ensemble (D=256, d=6)
# ---------------------------------------------------------------------------
def haar_brickwork_chi4_unitary(D: int = 256, d: int = 6, rng=None) -> np.ndarray:
    """Build a D x D Floquet unitary from d layers of brickwork 2-qudit Haar gates
    with local dimension chi = 4 (D = 4^4 = 256, 4 qudits).

    Each layer applies independent 16x16 Haar-random unitaries on disjoint pairs:
      - even layers: (0,1) and (2,3)
      - odd layers:  (1,2) and (3,0) [periodic boundary condition]
    """
    if rng is None:
        rng = np.random.default_rng(42)
    chi = 4
    n_q = int(round(np.log(D) / np.log(chi)))
    assert chi**n_q == D, f"D={D} must be a power of chi=4"

    U_total = np.eye(D, dtype=np.complex128)
    for layer in range(d):
        if layer % 2 == 0:
            # (0,1) kron (2,3)
            g0 = unitary_group.rvs(chi * chi, random_state=rng)
            g1 = unitary_group.rvs(chi * chi, random_state=rng)
            U_layer = np.kron(g0, g1)
        else:
            # (1,2) and (3,0): shift qudit indices by 1 cyclically
            g0 = unitary_group.rvs(chi * chi, random_state=rng)
            g1 = unitary_group.rvs(chi * chi, random_state=rng)
            U_shift = np.kron(g0, g1).reshape(chi, chi, chi, chi, chi, chi, chi, chi)
            # Transpose from (q1,q2,q3,q0) -> (q0,q1,q2,q3)
            U_layer = np.transpose(U_shift, (3, 0, 1, 2, 7, 4, 5, 6)).reshape(D, D)
        U_total = U_layer @ U_total
    return U_total


def level_spacing_ratio(eigenphases: np.ndarray) -> float:
    """Mean adjacent gap ratio <r> for eigenphases on the unit circle."""
    ph = np.sort(np.mod(eigenphases, 2.0 * np.pi))
    diffs = np.diff(np.concatenate([ph, [ph[0] + 2.0 * np.pi]]))
    r = np.minimum(diffs[:-1], diffs[1:]) / np.maximum(diffs[:-1], diffs[1:])
    # Include wrap-around pair
    r_wrap = min(diffs[-1], diffs[0]) / max(diffs[-1], diffs[0])
    return float(np.mean(np.append(r, r_wrap)))


# ---------------------------------------------------------------------------
# 2. First-Principles Stretched-Horizon Doorway Couplings
# ---------------------------------------------------------------------------
def compute_couplings(row: dict, lambda_L: float, ln_M_over_lP: float = 90.8, alpha_4: float = 4.0 * np.log(4.0)):
    """Derive (kappa_rad, Gamma_abs/Gamma_rad) from exact Kerr greybody T_22(w, a).

    Stretched horizon at proper Planck distance l_P:
      delta_P = kappa_H * l_P^2
      Delta r_* = ln(M / l_P) / kappa_H = ln(M / l_P) / (2 * pi * T_H)
      Delta omega_cav = pi / Delta r_* = 2 * pi^2 * T_H / ln(M / l_P)

    Chi=4 discrete area spectrum:
      Delta E = alpha_4 * T_H / (2 * pi),   alpha_4 = 4 ln 4 = 8 ln 2 = 5.5452
    Scrambling width:
      Gamma_scr = 2 * pi * T_H * lambda_L,  lambda_L in [0.1, 1.0]

    Radiative escape width through Kerr barrier:
      Gamma_rad = (Delta omega_cav / (2 * pi)) * T_22 = (pi * T_H / ln(M/l_P)) * T_22

    Dimensionless single-channel Heidelberg radiative coupling (exact optical inversion):
      T_22 = 4 * kappa_rad / (1 + kappa_rad)^2  =>  kappa_rad = (1 - sqrt(1 - T_22)) / (1 + sqrt(1 - T_22))
    """
    T_H = row["T_H"]
    k = row["k_220"]
    T22 = row["T_22_grav"]
    T22_s0 = row["T_22_scalar"]

    # Optical inversion for single-channel Heidelberg coupling (under-coupled branch <= 1)
    T22_clamped = float(np.clip(T22, 0.0, 1.0))
    sqrt_R = np.sqrt(1.0 - T22_clamped)
    kappa_rad_opt = (1.0 - sqrt_R) / (1.0 + sqrt_R)
    # Also report direct Fermi's Golden Rule coupling kappa_rad_dir = T_22
    kappa_rad_dir = T22_clamped

    # Exact rates (in M=1 units)
    d_omega_cav = 2.0 * (np.pi**2) * T_H / ln_M_over_lP
    Gamma_rad = (d_omega_cav / (2.0 * np.pi)) * T22_clamped
    Delta_E = alpha_4 * T_H / (2.0 * np.pi)
    Gamma_scr = 2.0 * np.pi * T_H * lambda_L

    # KMS detailed-balance factor for absorption at co-rotating frequency k = w - m*Omega_H
    f_kms = float(1.0 - np.exp(-max(k, 0.0) / T_H))

    # Ratio 1: Raw microstate scrambling width / radiative escape width
    #   Gamma_scr / Gamma_rad = 2 * lambda_L * ln(M/l_P) / T_22
    ratio_raw = Gamma_scr / max(Gamma_rad, 1e-30)

    # Ratio 2: KMS-weighted scrambling absorption / radiative escape
    ratio_kms = ratio_raw * f_kms

    # Ratio 3: Doorway-resolved per-bounce (effective absorption parameter in single-channel S-matrix)
    #   When Gamma_scr >> Delta_E, chaotic microstates form a continuum with effective
    #   horizon reflectivity r_H = exp(-Gamma_scr_eff / (2*Delta_E)) or transmission
    #   into the interior bath scaled by (1 - f_kms) vs direct absorption kappa_abs:
    #   In the Heidelberg doorway model, Gamma_abs_eff = (Gamma_abs/Gamma_rad) * Gamma_rad
    #   so the cavity attenuation factor per bounce is eta_abs = exp(-pi * Gamma_abs / d_omega_cav)
    #   and for a single-level Breit-Wigner doorway, kappa_abs / kappa_rad = Gamma_abs / Gamma_rad.
    #
    # Ratio 4: Bare ratio using standard Bekenstein-Mukhanov spacing Delta_E_BM = T_H * ln(4)
    Delta_E_BM = T_H * np.log(4.0)
    finesse_prompt = Gamma_scr / Delta_E
    finesse_BM = Gamma_scr / Delta_E_BM

    # Scalar (s=0) comparison
    T22_s0_c = float(np.clip(T22_s0, 0.0, 1.0))
    kappa_rad_s0_opt = (1.0 - np.sqrt(1.0 - T22_s0_c)) / (1.0 + np.sqrt(1.0 - T22_s0_c))

    return {
        "kappa_rad_opt": float(kappa_rad_opt),
        "kappa_rad_dir": float(kappa_rad_dir),
        "kappa_rad_s0_opt": float(kappa_rad_s0_opt),
        "Gamma_rad": float(Gamma_rad),
        "Gamma_scr": float(Gamma_scr),
        "Delta_E": float(Delta_E),
        "Delta_E_BM": float(Delta_E_BM),
        "finesse_prompt": float(finesse_prompt),
        "finesse_BM": float(finesse_BM),
        "f_kms": float(f_kms),
        "ratio_raw": float(ratio_raw),
        "ratio_kms": float(ratio_kms),
        "d_omega_cav": float(d_omega_cav),
    }


# ---------------------------------------------------------------------------
# 3. Heidelberg S-Matrix Evaluation on chi=4 Haar-Brickwork Spectrum
# ---------------------------------------------------------------------------
def evaluate_heidelberg_smatrix(
    eigenphases: np.ndarray,
    kappa_rad: float,
    gamma_abs_over_rad: float,
    n_omega: int = 400,
    eigvec_sq: np.ndarray = None,
):
    """Evaluate single-channel Heidelberg S-matrix over one full quasienergy period
    using the exact chi=4 Haar-brickwork spectrum (mean spacing d_E = 2*pi/D).
    """
    D = len(eigenphases)
    Delta = 2.0 * np.pi / D
    gamma_rad_mean = 2.0 * kappa_rad * Delta / np.pi
    gamma_abs = gamma_abs_over_rad * gamma_rad_mean

    if eigvec_sq is None:
        rng = np.random.default_rng(12345)
        w = rng.exponential(scale=1.0, size=D)
        eigvec_sq = w * (D / np.sum(w))

    # Sample energy E across [0, 2*pi) on a dense grid avoiding exact poles
    E_grid = np.linspace(0.0, 2.0 * np.pi, n_omega, endpoint=False) + 0.5 * (2.0 * np.pi / n_omega)
    # Periodic (wrapped) cotangent Green's function via single exp:
    #   cot(z) = i * (exp(2iz) + 1) / (exp(2iz) - 1)   for 2z = E - E_n + i*gamma_abs/2
    # Wait: Im(z) > 0 => |exp(2iz)| = exp(-gamma_abs/2) < 1 (numerically stable for ALL gamma_abs >= 0!)
    e2iz = np.exp(1j * (E_grid[:, None] - eigenphases[None, :]) - 0.5 * gamma_abs)
    cot_z = 1j * (1.0 + e2iz) / (e2iz - 1.0)
    g_E = (Delta / (2.0 * np.pi)) * (cot_z @ eigvec_sq)  # mean Re=0, mean Im=-1

    # Exact Heidelberg S-matrix (unitary to 1e-15 when gamma_abs=0)
    S_E = (1.0 - 1j * kappa_rad * g_E) / (1.0 + 1j * kappa_rad * g_E)

    S_mean = np.mean(S_E)
    S_fluc = S_E - S_mean
    R_prompt = float(np.abs(S_mean))
    R_echo_rms = float(np.sqrt(np.mean(np.abs(S_fluc) ** 2)))
    R_total_rms = float(np.sqrt(np.mean(np.abs(S_E) ** 2)))

    unit_S = S_E / np.maximum(np.abs(S_E), 1e-15)
    R_circ_total = float(np.abs(np.mean(unit_S)))
    sigma_phi_total = float(np.sqrt(max(0.0, -2.0 * np.log(max(R_circ_total, 1e-15)))))

    # Small inter-spin shift delta_E = 0.05 * Delta (level-repulsion dephasing)
    dE = 0.05 * Delta
    e2iz2 = e2iz * np.exp(1j * dE)
    cot_z2 = 1j * (1.0 + e2iz2) / (e2iz2 - 1.0)
    g_E2 = (Delta / (2.0 * np.pi)) * (cot_z2 @ eigvec_sq)
    S_E2 = (1.0 - 1j * kappa_rad * g_E2) / (1.0 + 1j * kappa_rad * g_E2)
    S_fluc2 = S_E2 - np.mean(S_E2)
    overlap = np.sum(np.conj(S_fluc) * S_fluc2) / max(
        np.sqrt(np.sum(np.abs(S_fluc) ** 2) * np.sum(np.abs(S_fluc2) ** 2)), 1e-30
    )
    V_BM = float(np.abs(overlap))
    sigma_phi_interspin = float(np.sqrt(max(0.0, -2.0 * np.log(max(V_BM, 1e-15)))))

    return {
        "R_prompt": R_prompt,
        "R_echo_rms": R_echo_rms,
        "R_total_rms": R_total_rms,
        "sigma_phi_total": sigma_phi_total,
        "sigma_phi_interspin": sigma_phi_interspin,
        "V_BM": V_BM,
        "gamma_abs_over_rad": float(gamma_abs_over_rad),
        "kappa_rad": float(kappa_rad),
    }


def main():
    with open("kerr_greybody_results.json", "r") as f:
        gb = json.load(f)

    # ------------------------------------------------------------------
    # Build chi=4 Haar-brickwork ensemble (D=256, d=6) and verify <r>
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261221)
    n_realizations = 4
    r_vals = []
    ensembles = []
    for _ in range(n_realizations):
        U = haar_brickwork_chi4_unitary(D=256, d=6, rng=rng)
        eigvals, eigvecs = np.linalg.eig(U)
        ph = np.angle(eigvals)
        r_vals.append(level_spacing_ratio(ph))
        w = np.abs(eigvecs[0, :]) ** 2 * 256.0
        ensembles.append((ph, w))
    mean_r = float(np.mean(r_vals))
    print(f"=== chi=4 Haar-Brickwork Ensemble (D=256, d=6, n={n_realizations}) ===")
    print(f"  Mean gap ratio <r> = {mean_r:.5f} (CUE benchmark: 0.5996, Poisson: 0.3863)")

    # ------------------------------------------------------------------
    # Step 2: First-principles couplings table
    # ------------------------------------------------------------------
    print("\n=== Step 2: First-Principles Couplings at omega = Re(omega_220^QNM(a)) ===")
    print("  (M = 30 M_sun => ln(M/l_P) = 90.8, alpha_4 = 4 ln 4 = 5.5452)")
    print(
        f"{'a':>5} {'T_22(s=-2)':>10} {'k_rad_opt':>10} {'k_rad_dir':>10} "
        f"{'f_KMS':>7} {'G_scr/G_rad':>12} {'(G_s/G_r)KMS':>13} {'G_s/dE_p':>9}"
    )
    coupling_rows = []
    for row in gb["qnm"]:
        a = row["a"]
        c_l1 = compute_couplings(row, lambda_L=1.0)
        c_l01 = compute_couplings(row, lambda_L=0.1)
        coupling_rows.append({"a": a, "T_22_grav": row["T_22_grav"], "l1": c_l1, "l01": c_l01})
        print(
            f"{a:5.2f} {row['T_22_grav']:10.5f} {c_l1['kappa_rad_opt']:10.5f} {c_l1['kappa_rad_dir']:10.5f} "
            f"{c_l1['f_kms']:7.4f} {c_l1['ratio_raw']:12.2f} {c_l1['ratio_kms']:13.2f} {c_l1['finesse_prompt']:9.3f}"
        )

    print("\n=== Step 2 (lambda_L = 0.1 sub-maximal chaos bound) ===")
    print(
        f"{'a':>5} {'T_22(s=-2)':>10} {'k_rad_opt':>10} {'f_KMS':>7} "
        f"{'G_scr/G_rad':>12} {'(G_s/G_r)KMS':>13} {'G_s/dE_p':>9}"
    )
    for item in coupling_rows:
        c = item["l01"]
        print(
            f"{item['a']:5.2f} {item['T_22_grav']:10.5f} {c['kappa_rad_opt']:10.5f} {c['f_kms']:7.4f} "
            f"{c['ratio_raw']:12.2f} {c['ratio_kms']:13.2f} {c['finesse_prompt']:9.3f}"
        )

    # ------------------------------------------------------------------
    # Step 3: Heidelberg S-matrix predictions across a in [0.60, 0.99]
    # ------------------------------------------------------------------
    FLOOR_UNI = 0.0719
    FLOOR_HIER = 0.0943

    print("\n=== Step 3A: Heidelberg S-Matrix (Optical k_rad_opt, KMS G_abs/G_rad, lambda_L=1.0) ===")
    print(
        f"{'a':>5} {'k_rad':>8} {'G_a/G_r':>9} {'R_prompt':>9} {'R_echo':>9} "
        f"{'sig_phi':>9} {'V_BM':>8} {'vs_0.0719':>10} {'vs_0.0943':>10}"
    )
    res_3a = []
    for row in gb["qnm"]:
        if row["a"] < 0.60:
            continue
        c = compute_couplings(row, lambda_L=1.0)
        outs = [evaluate_heidelberg_smatrix(ph, c["kappa_rad_opt"], c["ratio_kms"], eigvec_sq=w) for ph, w in ensembles]
        agg = {k: float(np.mean([o[k] for o in outs])) for k in outs[0].keys()}
        agg["a"] = row["a"]
        agg["pass_uni"] = agg["R_echo_rms"] >= FLOOR_UNI
        agg["pass_hier"] = agg["R_echo_rms"] >= FLOOR_HIER
        res_3a.append(agg)
        print(
            f"{row['a']:5.2f} {agg['kappa_rad']:8.5f} {agg['gamma_abs_over_rad']:9.2f} "
            f"{agg['R_prompt']:9.5f} {agg['R_echo_rms']:9.5f} {agg['sigma_phi_interspin']:9.5f} "
            f"{agg['V_BM']:8.5f} {'PASS' if agg['pass_uni'] else 'FAIL':>10} {'PASS' if agg['pass_hier'] else 'FAIL':>10}"
        )

    print("\n=== Step 3B: Heidelberg S-Matrix (Optical k_rad_opt, KMS G_abs/G_rad, lambda_L=0.1) ===")
    print(
        f"{'a':>5} {'k_rad':>8} {'G_a/G_r':>9} {'R_prompt':>9} {'R_echo':>9} "
        f"{'sig_phi':>9} {'V_BM':>8} {'vs_0.0719':>10} {'vs_0.0943':>10}"
    )
    res_3b = []
    for row in gb["qnm"]:
        if row["a"] < 0.60:
            continue
        c = compute_couplings(row, lambda_L=0.1)
        outs = [evaluate_heidelberg_smatrix(ph, c["kappa_rad_opt"], c["ratio_kms"], eigvec_sq=w) for ph, w in ensembles]
        agg = {k: float(np.mean([o[k] for o in outs])) for k in outs[0].keys()}
        agg["a"] = row["a"]
        agg["pass_uni"] = agg["R_echo_rms"] >= FLOOR_UNI
        agg["pass_hier"] = agg["R_echo_rms"] >= FLOOR_HIER
        res_3b.append(agg)
        print(
            f"{row['a']:5.2f} {agg['kappa_rad']:8.5f} {agg['gamma_abs_over_rad']:9.2f} "
            f"{agg['R_prompt']:9.5f} {agg['R_echo_rms']:9.5f} {agg['sigma_phi_interspin']:9.5f} "
            f"{agg['V_BM']:8.5f} {'PASS' if agg['pass_uni'] else 'FAIL':>10} {'PASS' if agg['pass_hier'] else 'FAIL':>10}"
        )

    print("\n=== Step 3C: Wave 18 Benchmark Regime (k_rad_opt(a), fixed G_abs/G_rad in {0, 0.5, 1.0, 2.0}) ===")
    print(f"{'a':>5} {'k_rad':>8} {'G_a/G_r':>8} {'R_echo':>9} {'sig_phi':>9} {'V_BM':>8} {'vs_0.0719':>10} {'vs_0.0943':>10}")
    res_3c = []
    for row in gb["qnm"]:
        if row["a"] not in (0.60, 0.70, 0.90, 0.95, 0.99):
            continue
        c = compute_couplings(row, lambda_L=1.0)
        for ratio in [0.0, 0.5, 1.0, 2.0]:
            outs = [evaluate_heidelberg_smatrix(ph, c["kappa_rad_opt"], ratio, eigvec_sq=w) for ph, w in ensembles]
            agg = {k: float(np.mean([o[k] for o in outs])) for k in outs[0].keys()}
            agg["a"] = row["a"]
            res_3c.append(agg)
            print(
                f"{row['a']:5.2f} {agg['kappa_rad']:8.5f} {ratio:8.2f} {agg['R_echo_rms']:9.5f} "
                f"{agg['sigma_phi_interspin']:9.5f} {agg['V_BM']:8.5f} "
                f"{'PASS' if agg['R_echo_rms'] >= FLOOR_UNI else 'FAIL':>10} "
                f"{'PASS' if agg['R_echo_rms'] >= FLOOR_HIER else 'FAIL':>10}"
            )

    with open("wave19_heidelberg_results.json", "w") as f:
        json.dump(
            {
                "mean_r_chi4": mean_r,
                "n_realizations": n_realizations,
                "couplings": coupling_rows,
                "step3a_lambda1_kms": res_3a,
                "step3b_lambda01_kms": res_3b,
                "step3c_fixed_ratios": res_3c,
            },
            f,
            indent=2,
        )
    print("\nSaved wave19_heidelberg_results.json")


if __name__ == "__main__":
    main()
