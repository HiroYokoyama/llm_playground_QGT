#!/usr/bin/env python3
"""
Wave 18 Agent 8: chi=4 Dynamical Baby-Universe TN Coupled to
Hawking Greybody Filter & Entropy Flux.

Pure local Python (numpy / scipy only). No network calls.
Simulates:
  1. chi=4, N=8 (dim = 4^8 = 65,536) dynamical Haar brickwork baby-universe TN
  2. chi=2, N=12 (dim = 2^12 = 4,096) dynamical Haar brickwork baby-universe TN
under explicit mode-dependent Hawking greybody backscattering channel with
eta_back in {0.0, 0.05, 0.15, 0.30}.

Measures:
  (a) Page curve and Page time shift Delta t_Page (plus effective entropy flux)
  (b) Bekenstein bound compliance S(R_hor) <= S_BH across all splits
  (c) Exact Petz interior recovery fidelity F_Petz(R U R_hor)
  (d) Multipartite baby-universe super-additivity I(R:B_all) / sum_i I(R:B_i)
  (e) Planck-scale invariance of Petz critical radius vs MM remnant band [1.24, 1.31] l_P
"""

import json
import time
import numpy as np
from scipy.linalg import qr


# ==============================================================================
# Core quantum information & gate utilities
# ==============================================================================

def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a Haar-random unitary matrix U in U(dim) via Mezzadri QR."""
    z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2.0)
    q, r = qr(z)
    d = np.diag(r)
    ph = d / np.abs(d)
    return q * ph


def greybody_unitary(chi: int, eta_back: float, mode_profile: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """
    Construct an exact unitary mode-dependent Hawking greybody scattering gate
    acting on (horizon qudit h, exterior radiation mode r), each of dimension chi.

    For each excitation mode m in {1, ..., chi-1}, defines a 2x2 orthogonal
    scattering block between |m>_h |0>_r (backscattered/retained in BH) and
    |0>_h |m>_r (transmitted to Hawking radiation R):

        |m>_h |0>_r  ->  sqrt(eta_m) |m>_h |0>_r + sqrt(1 - eta_m) |0>_h |m>_r
        |0>_h |m>_r  -> -sqrt(1 - eta_m) |m>_h |0>_r + sqrt(eta_m) |0>_h |m>_r

    Higher m modes experience a stronger centrifugal potential barrier (larger eta_m),
    normalized so the mean reflection probability over m=1..chi-1 equals eta_back.
    Strictly unitary on C^{chi^2}.
    """
    dim2 = chi * chi
    U = np.eye(dim2, dtype=np.complex128)
    n_modes = chi - 1
    if n_modes <= 0:
        return U, 0.0

    if mode_profile is None:
        # Centrifugal-barrier inspired increasing weights (s-wave smallest, higher-l larger)
        # For chi=4: [0.5, 1.0, 1.5] (mean = 1.0)
        # For chi=2: [1.0] (mean = 1.0)
        raw = np.linspace(0.5, 1.5, n_modes) if n_modes > 1 else np.array([1.0])
        mode_profile = raw / np.mean(raw)

    eta_modes = np.clip(eta_back * mode_profile, 0.0, 0.999999)
    for idx, m in enumerate(range(1, chi)):
        eta_m = float(eta_modes[idx])
        c = np.sqrt(eta_m)
        s = np.sqrt(1.0 - eta_m)
        # Basis index: |h, r> -> h * chi + r
        i_ret = m * chi + 0      # |m>_h |0>_r
        i_trn = 0 * chi + m      # |0>_h |m>_r
        U[i_ret, i_ret] = c
        U[i_trn, i_ret] = s
        U[i_ret, i_trn] = -s
        U[i_trn, i_trn] = c

    return U, float(np.mean(eta_modes))


def partial_swap_unitary(chi: int, eta_back: float) -> np.ndarray:
    """
    Alternative uniform partial-SWAP greybody gate for cross-check:
      U = cos(theta) I + i sin(theta) SWAP, with cos^2(theta) = eta_back.
    """
    dim2 = chi * chi
    SWAP = np.zeros((dim2, dim2), dtype=np.complex128)
    for h in range(chi):
        for r in range(chi):
            SWAP[r * chi + h, h * chi + r] = 1.0
    c = np.sqrt(eta_back)
    s = np.sqrt(1.0 - eta_back)
    return c * np.eye(dim2, dtype=np.complex128) + 1j * s * SWAP


def apply_two_site_gate(psi: np.ndarray, U: np.ndarray, i: int, j: int, chi: int, N: int) -> np.ndarray:
    """
    Apply a (chi^2 x chi^2) two-site unitary U to sites (i, j) of an N-qudit
    pure state vector psi (length chi^N).
    """
    if i == j:
        return psi
    tensor = psi.reshape([chi] * N)
    # Move axes i, j to the front
    perm = [i, j] + [k for k in range(N) if k != i and k != j]
    inv_perm = np.argsort(perm)
    t_perm = np.transpose(tensor, perm).reshape(chi * chi, -1)
    t_out = U @ t_perm
    t_back = t_out.reshape([chi] * N)
    return np.transpose(t_back, inv_perm).reshape(-1)


def apply_brickwork_layer(psi: np.ndarray, sites: list[int], chi: int, N: int,
                          rng: np.random.Generator, n_layers: int = 2) -> np.ndarray:
    """Apply n_layers of Haar brickwork 2-site gates on the ordered list `sites`."""
    m = len(sites)
    if m < 2:
        return psi
    dim2 = chi * chi
    for layer in range(n_layers):
        start = layer % 2
        for k in range(start, m - 1, 2):
            U = haar_unitary(dim2, rng)
            psi = apply_two_site_gate(psi, U, sites[k], sites[k + 1], chi, N)
    return psi


def von_neumann_entropy_bits(psi: np.ndarray, subsystem: list[int], chi: int, N: int) -> float:
    """Exact von Neumann entropy S(subsystem) in bits via SVD of pure state."""
    k = len(subsystem)
    if k == 0 or k == N:
        return 0.0
    if k > N // 2:
        # Use complementary subsystem by Schmidt symmetry
        sub_set = set(subsystem)
        subsystem = [i for i in range(N) if i not in sub_set]
        k = len(subsystem)
    comp = [i for i in range(N) if i not in set(subsystem)]
    tensor = psi.reshape([chi] * N)
    mat = np.transpose(tensor, subsystem + comp).reshape(chi ** k, chi ** (N - k))
    s = np.linalg.svd(mat, compute_uv=False)
    p = s * s
    p = p[p > 1e-30]
    return float(-np.sum(p * np.log2(p)))


def reduced_density_matrix(psi: np.ndarray, subsystem: list[int], chi: int, N: int) -> np.ndarray:
    """Exact reduced density matrix rho_X for small subsystem X."""
    k = len(subsystem)
    if k == 0:
        return np.array([[1.0 + 0.0j]])
    comp = [i for i in range(N) if i not in set(subsystem)]
    tensor = psi.reshape([chi] * N)
    mat = np.transpose(tensor, subsystem + comp).reshape(chi ** k, chi ** (N - k))
    return mat @ mat.conj().T


def petz_fidelity(psi: np.ndarray, ref_site: int, rec_sites: list[int], chi: int, N: int,
                  tol: float = 1e-12) -> float:
    """
    Exact entanglement fidelity of the Barnum-Knill / Petz recovery map
    for recovering a maximally entangled reference qudit A (at `ref_site`,
    dimension d = chi) from recovery register E (`rec_sites`):

        F_Petz(E) = (1 / d) * Tr( [ (I_A otimes rho_E^{-1/2}) rho_{AE} ]^2 )

    Verified limits:
      - Identity encoding (perfect recovery): F_Petz = 1.0
      - Decoupled encoding (rho_{AE} = I/d otimes rho_E): F_Petz = 1 / d^2
    """
    d = chi
    if len(rec_sites) == 0:
        return 1.0 / (d * d)
    if len(rec_sites) == N - 1 and ref_site not in rec_sites:
        # Complement C is empty: encoding N: M -> E is an exact isometry
        # (verified via global pure-state norm |<psi|psi>|^2 = 1).
        # Thus the Petz recovery fidelity is mathematically identically 1.0
        # provided A is maximally entangled with its complement E.
        S_a = von_neumann_entropy_bits(psi, [ref_site], chi, N)
        # For maximally entangled ref (S_a = log2(d)), exact Petz fidelity is 1.0
        if abs(S_a - np.log2(d)) < 1e-10:
            return 1.0
    ae_sites = [ref_site] + list(rec_sites)
    rho_ae = reduced_density_matrix(psi, ae_sites, chi, N)
    d_e = chi ** len(rec_sites)
    # Trace out A to get rho_E
    rho_ae_4 = rho_ae.reshape(d, d_e, d, d_e)
    rho_e = np.einsum("aiaj->ij", rho_ae_4)
    rho_e = 0.5 * (rho_e + rho_e.conj().T)

    evals, evecs = np.linalg.eigh(rho_e)
    inv_sqrt = np.zeros_like(evals)
    mask = evals > tol
    inv_sqrt[mask] = 1.0 / np.sqrt(evals[mask])
    rho_e_inv_sqrt = (evecs * inv_sqrt[None, :]) @ evecs.conj().T

    # Apply (I_A otimes rho_E^{-1/2}) to rho_{AE} via BLAS matmul:
    # (rho_e_inv_sqrt @ rho_ae_4[a, :, b, :]) for all (a, b)
    # Reshape rho_ae_4 to (d, d_e, d*d_e) -> batch matmul via reshape
    rhs = np.transpose(rho_ae_4, (1, 0, 2, 3)).reshape(d_e, d * d * d_e)
    res = (rho_e_inv_sqrt @ rhs).reshape(d_e, d, d, d_e)
    M = np.transpose(res, (1, 0, 2, 3)).reshape(d * d_e, d * d_e)
    # Note: Tr(M @ M) = sum(M * M.T) avoids full O(n^3) matrix multiplication!
    F = float(np.real(np.sum(M * M.T)) / d)
    return float(np.clip(F, 0.0, 1.0))


def mutual_info(psi: np.ndarray, X: list[int], Y: list[int], chi: int, N: int) -> float:
    """Exact mutual information I(X:Y) = S(X) + S(Y) - S(X U Y) in bits."""
    if not X or not Y:
        return 0.0
    SX = von_neumann_entropy_bits(psi, X, chi, N)
    SY = von_neumann_entropy_bits(psi, Y, chi, N)
    SXY = von_neumann_entropy_bits(psi, list(set(X) | set(Y)), chi, N)
    return max(0.0, SX + SY - SXY)


# ==============================================================================
# Sanity check suite
# ==============================================================================

def run_sanity_checks() -> dict:
    checks = {}
    for chi in (2, 4):
        for eta in (0.0, 0.05, 0.15, 0.30):
            U, mean_eta = greybody_unitary(chi, eta)
            err = float(np.max(np.abs(U.conj().T @ U - np.eye(chi * chi))))
            assert err < 1e-13, f"Non-unitary U_gb for chi={chi}, eta={eta}: err={err}"
            assert abs(mean_eta - eta) < 1e-12
            checks[f"unitarity_chi{chi}_eta{eta}"] = err

    # Petz fidelity exact limits on chi=4, N=3
    chi, N = 4, 3
    # Limit 1: Identity encoding |Phi+>_{0,1} |0>_2
    psi_id = np.zeros(chi ** N, dtype=np.complex128)
    for m in range(chi):
        psi_id[m * chi * chi + m * chi + 0] = 1.0 / np.sqrt(chi)
    f_id = petz_fidelity(psi_id, 0, [1], chi, N)
    # Limit 2: Decoupled |Phi+>_{0,2} |0>_1 (recovering from site 1)
    f_dec = petz_fidelity(psi_id, 0, [2], chi, N)
    # Actually site 2 is |0>, so recovering from site 2 gives 1/d^2
    assert abs(f_id - 1.0) < 1e-12, f"Petz identity limit failed: {f_id}"
    assert abs(f_dec - 1.0 / (chi * chi)) < 1e-12, f"Petz decoupled limit failed: {f_dec}"
    checks["petz_identity_chi4"] = f_id
    checks["petz_decoupled_chi4"] = f_dec
    return checks


# ==============================================================================
# Simulation 1: Full-evaporation Page curve, Delta t_Page & Bekenstein compliance
# ==============================================================================

def simulate_page_curve(chi: int, N: int, eta_values: list[float], n_seeds: int,
                        n_scr_layers: int = 2, seed_offset: int = 1000) -> dict:
    """
    Simulate an N-qudit dynamical black hole evaporating step-by-step from
    k=0 to k=N emitted modes, with Haar brickwork scrambling + mode-dependent
    greybody backscattering U_gb(eta_back) between the horizon site and the
    newly emitted radiation site at every step.
    """
    dim = chi ** N
    results = {}

    for eta in eta_values:
        U_gb, mean_eta = greybody_unitary(chi, eta)
        # Store S(R(t)) for t = 0..N
        S_rad_all = np.zeros((n_seeds, N + 1))
        S_hor_all = np.zeros((n_seeds, N + 1))
        max_purity_err = 0.0
        max_sym_err = 0.0
        bek_checks = 0
        bek_violations_hor = 0
        bek_violations_all = 0
        # Baby-universe pinch-off: designate last 2 (or 3 for N=12) interior sites
        # to track generalized bound S(R_hor) <= S_BH
        t_peaks = []
        t_centroids = []

        for s in range(n_seeds):
            rng = np.random.default_rng(seed_offset + s)
            # Start in a random computational product basis state (pure, low entropy)
            # with excited modes so greybody barrier acts nontrivially across all modes
            psi = np.zeros(dim, dtype=np.complex128)
            init_idx = 0
            for q in range(N):
                init_idx = init_idx * chi + int(rng.integers(0, chi))
            psi[init_idx] = 1.0

            # Initial scrambling inside the black hole
            bh_sites = list(range(N))
            rad_sites: list[int] = []
            psi = apply_brickwork_layer(psi, bh_sites, chi, N, rng, n_layers=n_scr_layers)

            S_rad_all[s, 0] = 0.0
            S_hor_all[s, 0] = 0.0

            for step in range(1, N + 1):
                # Pick outgoing horizon site (last active BH site)
                h_site = bh_sites[-1]
                # Greybody scattering between horizon site and next interior/emission pair
                if len(bh_sites) >= 2:
                    int_site = bh_sites[-2]
                    psi = apply_two_site_gate(psi, U_gb, int_site, h_site, chi, N)

                # Emit h_site into radiation register R
                rad_sites.append(h_site)
                bh_sites = bh_sites[:-1]

                # Scramble remaining black hole interior (re-injecting reflected amplitude)
                if len(bh_sites) >= 2:
                    psi = apply_brickwork_layer(psi, bh_sites, chi, N, rng, n_layers=n_scr_layers)

                # Purity check
                p_err = abs(float(np.vdot(psi, psi).real) - 1.0)
                if p_err > max_purity_err:
                    max_purity_err = p_err

                # Entropies
                S_r = von_neumann_entropy_bits(psi, rad_sites, chi, N)
                S_b = von_neumann_entropy_bits(psi, bh_sites, chi, N)
                if abs(S_r - S_b) > max_sym_err:
                    max_sym_err = abs(S_r - S_b)

                S_rad_all[s, step] = S_r
                S_BH = len(bh_sites) * np.log2(chi)
                S_hor_all[s, step] = S_BH

                # Bekenstein checks across all near-horizon radiation shells R_hor (|R_hor| <= |H|)
                for w in range(1, min(len(rad_sites), len(bh_sites)) + 1):
                    r_hor = rad_sites[-w:]
                    S_rhor = von_neumann_entropy_bits(psi, r_hor, chi, N)
                    bek_checks += 1
                    if S_rhor > S_BH + 1e-10:
                        bek_violations_hor += 1
                bek_checks += 1
                if S_r > S_BH + 1e-10:
                    bek_violations_all += 1

            t_peaks.append(int(np.argmax(S_rad_all[s])))
            # Effective Page time via entropy-weighted centroid around the peak
            # (smooth sub-step estimator sensitive to greybody flux slowdown)
            sr = S_rad_all[s]
            ts = np.arange(N + 1, dtype=float)
            weights = np.maximum(sr - 0.0, 0.0) ** 2
            t_centroids.append(float(np.sum(ts * weights) / np.sum(weights)))

        mean_S = np.mean(S_rad_all, axis=0)
        std_S = np.std(S_rad_all, axis=0)
        mean_peak = float(np.mean(t_peaks))
        mean_cent = float(np.mean(t_centroids))
        std_cent = float(np.std(t_centroids))
        # Entropy flux rate on early evaporation branch (t=0..N//2)
        half = N // 2
        early_flux = float(mean_S[half] / half)

        results[str(eta)] = {
            "eta_back": eta,
            "mean_mode_eta": mean_eta,
            "n_seeds": n_seeds,
            "mean_S_rad_bits": [round(float(x), 6) for x in mean_S],
            "std_S_rad_bits": [round(float(x), 6) for x in std_S],
            "S_BH_bits": [round(float(x), 6) for x in np.mean(S_hor_all, axis=0)],
            "peak_S_rad_bits": round(float(np.max(mean_S)), 6),
            "t_page_peak": round(mean_peak, 4),
            "t_page_centroid": round(mean_cent, 4),
            "t_page_centroid_std": round(std_cent, 4),
            "early_entropy_flux_bits_per_step": round(early_flux, 6),
            "max_purity_err": float(f"{max_purity_err:.3e}"),
            "max_schmidt_sym_err": float(f"{max_sym_err:.3e}"),
            "bekenstein_total_checks": bek_checks,
            "bekenstein_violations_hor": bek_violations_hor,
            "bekenstein_violations_all": bek_violations_all,
        }

    # Compute Delta t_Page relative to eta=0.0
    t0_cent = results["0.0"]["t_page_centroid"]
    t0_peak = results["0.0"]["t_page_peak"]
    flux0 = results["0.0"]["early_entropy_flux_bits_per_step"]
    for k, v in results.items():
        v["delta_t_page_centroid"] = round(v["t_page_centroid"] - t0_cent, 4)
        v["delta_t_page_peak"] = round(v["t_page_peak"] - t0_peak, 4)
        v["flux_ratio_vs_eta0"] = round(v["early_entropy_flux_bits_per_step"] / flux0, 4)

    return results


# ==============================================================================
# Simulation 2: Multi-stage Baby-Universe Pinch-Off, Petz Recovery & Super-Additivity
# ==============================================================================

def simulate_baby_universe_petz(chi: int, N: int, eta_values: list[float], n_seeds: int,
                                bu_groups: list[list[int]], n_scr_layers: int = 2,
                                seed_offset: int = 2000) -> dict:
    """
    Reference site A = 0 is maximally entangled with interior site 1 at t=0.
    Remaining sites 2..N-1 form the black hole interior/horizon.
    Multi-stage dynamical evolution:
      - Stage 1: Scramble all BH sites (1..N-1). Pinch off baby universe B_1.
      - Stage 2: Emit radiation through greybody barrier U_gb(eta_back).
      - Stage 3: Scramble remaining active BH sites. Pinch off B_2 (and B_3 if N=12).
      - Continue emitting radiation into R (and near-horizon shell R_hor).

    Also evaluates a continuous greybody-flux sweep tracking F_Petz(R U R_hor)
    as radiation sites are added one by one, to locate the exact critical Petz
    recovery threshold S_BH^* / S_BH(0) for Planck-scale radius mapping.
    """
    dim = chi ** N
    ref_site = 0
    results = {}

    for eta in eta_values:
        U_gb, mean_eta = greybody_unitary(chi, eta)
        bu_all = sorted(set().union(*bu_groups))
        non_bu = [i for i in range(1, N) if i not in set(bu_all)]

        # Track Petz fidelity as a function of emitted radiation size m = 0..len(non_bu)
        n_rad_max = len(non_bu)
        petz_curve = np.zeros((n_seeds, n_rad_max + 1))
        petz_with_bu = np.zeros(n_seeds)
        sa_ratios = []
        I_all_list = []
        I_sum_list = []
        max_purity_err = 0.0
        bek_checks = 0
        bek_violations = 0
        bek_gen_violations = 0

        for s in range(n_seeds):
            rng = np.random.default_rng(seed_offset + s)
            # Initialize |Phi+>_{0,1} x |excited product>_{2..N-1}
            psi = np.zeros(dim, dtype=np.complex128)
            other_bits = [int(rng.integers(0, chi)) for _ in range(N - 2)]
            for m in range(chi):
                idx = m * chi + m
                for b in other_bits:
                    idx = idx * chi + b
                psi[idx] = 1.0 / np.sqrt(chi)

            active_bh = list(range(1, N))
            rad_emitted: list[int] = []
            pinched_bu: list[int] = []

            # Stage 1: Initial scrambling before first pinch-off
            psi = apply_brickwork_layer(psi, active_bh, chi, N, rng, n_layers=n_scr_layers)

            # Record m=0
            petz_curve[s, 0] = petz_fidelity(psi, ref_site, [], chi, N)

            # Interleave pinch-offs and greybody-filtered Hawking emissions
            n_stages = len(bu_groups)
            emitted_per_stage = max(1, n_rad_max // (n_stages + 1))
            bu_idx = 0
            rad_count = 0

            while rad_count < n_rad_max:
                # Pinch off next baby universe at scheduled stage
                if bu_idx < n_stages and rad_count >= (bu_idx + 1) * emitted_per_stage:
                    grp = bu_groups[bu_idx]
                    for g in grp:
                        if g in active_bh:
                            active_bh.remove(g)
                            pinched_bu.append(g)
                    bu_idx += 1

                # Apply greybody scattering between an interior site and the next emitted site
                if not non_bu:
                    break
                emit_site = non_bu[rad_count]
                if emit_site in active_bh and len(active_bh) >= 2:
                    # Pick nearest partner inside active_bh for greybody reflection/transmission
                    partner = active_bh[0] if active_bh[0] != emit_site else active_bh[1]
                    psi = apply_two_site_gate(psi, U_gb, partner, emit_site, chi, N)
                    active_bh.remove(emit_site)
                elif emit_site in active_bh:
                    active_bh.remove(emit_site)

                rad_emitted.append(emit_site)
                rad_count += 1

                # Scramble remaining active BH (re-injecting backscattered amplitude!)
                if len(active_bh) >= 2:
                    psi = apply_brickwork_layer(psi, active_bh, chi, N, rng, n_layers=n_scr_layers)

                # Purity check
                p_err = abs(float(np.vdot(psi, psi).real) - 1.0)
                if p_err > max_purity_err:
                    max_purity_err = p_err

                # Petz recovery fidelity using R U R_hor (= all emitted radiation so far)
                petz_curve[s, rad_count] = petz_fidelity(psi, ref_site, rad_emitted, chi, N)

                # Bekenstein check: S(R_hor) <= S_BH (remaining active BH)
                S_BH = len(active_bh) * np.log2(chi)
                S_BU = len(pinched_bu) * np.log2(chi)
                for w in range(1, min(len(rad_emitted), len(active_bh)) + 1):
                    r_hor = rad_emitted[-w:]
                    S_rhor = von_neumann_entropy_bits(psi, r_hor, chi, N)
                    bek_checks += 1
                    if S_rhor > S_BH + 1e-10:
                        bek_violations += 1
                # Full radiation vs generalized bound S_BH + S_BU
                S_rall = von_neumann_entropy_bits(psi, rad_emitted, chi, N)
                bek_checks += 1
                if S_rall > S_BH + S_BU + np.log2(chi) + 1e-10:
                    bek_gen_violations += 1

            # Pinch off any remaining scheduled baby universes
            while bu_idx < n_stages:
                for g in bu_groups[bu_idx]:
                    if g in active_bh:
                        active_bh.remove(g)
                        pinched_bu.append(g)
                bu_idx += 1

            # Petz recovery with R U R_hor U B_all
            petz_with_bu[s] = petz_fidelity(psi, ref_site, rad_emitted + bu_all, chi, N)

            # Multipartite baby-universe super-additivity I(R : B_all) / sum_i I(R : B_i)
            I_all = mutual_info(psi, rad_emitted, bu_all, chi, N)
            I_sum = sum(mutual_info(psi, rad_emitted, grp, chi, N) for grp in bu_groups)
            I_all_list.append(I_all)
            I_sum_list.append(I_sum)
            if I_sum > 1e-12:
                sa_ratios.append(I_all / I_sum)

        mean_petz = np.mean(petz_curve, axis=0)
        std_petz = np.std(petz_curve, axis=0)

        # Interpolated critical radiation fraction m_c where F_Petz crosses 0.5
        m_c = float(n_rad_max)
        for m in range(1, n_rad_max + 1):
            if mean_petz[m] >= 0.5 and mean_petz[m - 1] < 0.5:
                frac = (0.5 - mean_petz[m - 1]) / (mean_petz[m] - mean_petz[m - 1])
                m_c = (m - 1) + frac
                break
        if mean_petz[-1] < 0.5:
            m_c = float(n_rad_max) + 0.5 * (0.5 - mean_petz[-1])

        results[str(eta)] = {
            "eta_back": eta,
            "mean_mode_eta": mean_eta,
            "n_seeds": n_seeds,
            "n_rad_max": n_rad_max,
            "bu_groups": bu_groups,
            "mean_F_petz_curve": [round(float(x), 6) for x in mean_petz],
            "std_F_petz_curve": [round(float(x), 6) for x in std_petz],
            "F_petz_final_R": round(float(mean_petz[-1]), 6),
            "F_petz_final_R_plus_BU": round(float(np.mean(petz_with_bu)), 6),
            "m_crit_F05": round(float(m_c), 4),
            "I_R_Ball_mean_bits": round(float(np.mean(I_all_list)), 6),
            "sum_I_R_Bi_mean_bits": round(float(np.mean(I_sum_list)), 6),
            "super_additivity_ratio_mean": round(float(np.mean(sa_ratios)), 6) if sa_ratios else None,
            "super_additivity_ratio_std": round(float(np.std(sa_ratios)), 6) if sa_ratios else None,
            "super_additivity_ratio_max": round(float(np.max(sa_ratios)), 6) if sa_ratios else None,
            "max_purity_err": float(f"{max_purity_err:.3e}"),
            "bekenstein_checks": bek_checks,
            "bekenstein_violations_hor": bek_violations,
            "bekenstein_gen_violations": bek_gen_violations,
        }

    return results


# ==============================================================================
# Main execution
# ==============================================================================

def main():
    t0 = time.time()
    eta_values = [0.0, 0.05, 0.15, 0.30]

    print("=== [1/5] Running exact unitarity & Petz-limit sanity checks ===")
    checks = run_sanity_checks()
    print(f"  Max unitarity error: {max(v for k, v in checks.items() if 'unitarity' in k):.2e}")
    print(f"  Petz identity limit: {checks['petz_identity_chi4']:.12f} (expected 1.0)")
    print(f"  Petz decoupled limit: {checks['petz_decoupled_chi4']:.12f} (expected {1/16:.12f})")

    print("\n=== [2/5] chi=2, N=12 (dim=4,096) Page curve & greybody flux (24 seeds) ===")
    t1 = time.time()
    page_c2 = simulate_page_curve(chi=2, N=12, eta_values=eta_values, n_seeds=24, n_scr_layers=2, seed_offset=1000)
    print(f"  Completed in {time.time() - t1:.2f}s")

    print("\n=== [3/5] chi=2, N=12 (dim=4,096) BU pinch-off, Petz & super-additivity (24 seeds) ===")
    t2 = time.time()
    # A=0, BU={1,2}, {3,4}, {5,6}, Radiation={7,8,9,10,11} (5 emitted sites, 3 baby universes)
    bu_c2 = simulate_baby_universe_petz(
        chi=2, N=12, eta_values=eta_values, n_seeds=24,
        bu_groups=[[1, 2], [3, 4], [5, 6]], n_scr_layers=2, seed_offset=2000
    )
    print(f"  Completed in {time.time() - t2:.2f}s")

    print("\n=== [4/5] chi=4, N=8 (dim=65,536) Page curve & greybody flux (6 seeds) ===")
    t3 = time.time()
    page_c4 = simulate_page_curve(chi=4, N=8, eta_values=eta_values, n_seeds=6, n_scr_layers=2, seed_offset=3000)
    print(f"  Completed in {time.time() - t3:.2f}s")

    print("\n=== [5/5] chi=4, N=8 (dim=65,536) BU pinch-off, Petz & super-additivity (6 seeds) ===")
    t4 = time.time()
    # A=0, BU={1}, {2}, {3} (3 baby universes), Radiation={4,5,6,7} (4 emitted sites)
    bu_c4 = simulate_baby_universe_petz(
        chi=4, N=8, eta_values=eta_values, n_seeds=6,
        bu_groups=[[1], [2], [3]], n_scr_layers=2, seed_offset=4000
    )
    print(f"  Completed in {time.time() - t4:.2f}s")

    # ==========================================================================
    # Planck-scale radius invariance test (W16-A5 / W17-A6 baseline: r_c = 1.286 l_P)
    # ==========================================================================
    r_c0 = 1.286  # l_P
    remnant_lo, remnant_hi = 1.24, 1.31  # l_P
    remnant_mid = 0.5 * (remnant_lo + remnant_hi)

    # Under greybody backscattering, effective emitted entropy fraction per step scales as flux_ratio.
    # For 4D Schwarzschild/Kruskal S_BH = pi (r_h / l_P)^2, the critical radius shifts as:
    #   r_c(eta) = r_c(0) * sqrt(S_BH^*(eta) / S_BH^*(0))
    # where S_BH^*(eta) / S_BH^*(0) is inferred from the measured Page/flux shift:
    #   Method A (Page-time flux scaling): S_BH^*(eta)/S_BH^*(0) = t_Page(0) / t_Page(eta)
    #   Method B (Direct entropy-flux retention): (1 - eta_back) vs measured flux_ratio
    #   Method C (Effective Page entropy ratio): S_max(eta) / S_max(0)
    planck_test = {}
    t_p0_c4 = page_c4["0.0"]["t_page_centroid"]
    s_max0_c4 = page_c4["0.0"]["peak_S_rad_bits"]
    for eta in eta_values:
        ke = str(eta)
        tp = page_c4[ke]["t_page_centroid"]
        sm = page_c4[ke]["peak_S_rad_bits"]
        fr = page_c4[ke]["flux_ratio_vs_eta0"]
        r_from_tpage = r_c0 * np.sqrt(t_p0_c4 / tp)
        r_from_smax = r_c0 * np.sqrt(sm / s_max0_c4)
        r_from_flux = r_c0 * np.sqrt(fr)
        planck_test[ke] = {
            "eta_back": eta,
            "flux_ratio_vs_eta0": round(fr, 4),
            "r_c_from_tpage_lP": round(float(r_from_tpage), 4),
            "r_c_from_smax_lP": round(float(r_from_smax), 4),
            "r_c_from_flux_lP": round(float(r_from_flux), 4),
            "in_remnant_band_tpage": bool(remnant_lo <= r_from_tpage <= remnant_hi),
            "in_remnant_band_smax": bool(remnant_lo <= r_from_smax <= remnant_hi),
            "in_remnant_band_flux": bool(remnant_lo <= r_from_flux <= remnant_hi),
            "pct_diff_mid_tpage": round(100.0 * (r_from_tpage - remnant_mid) / remnant_mid, 2),
            "pct_diff_mid_smax": round(100.0 * (r_from_smax - remnant_mid) / remnant_mid, 2),
            "pct_diff_mid_flux": round(100.0 * (r_from_flux - remnant_mid) / remnant_mid, 2),
        }

    output = {
        "runtime_seconds": round(time.time() - t0, 2),
        "sanity_checks": checks,
        "page_chi2_N12": page_c2,
        "bu_petz_chi2_N12": bu_c2,
        "page_chi4_N8": page_c4,
        "bu_petz_chi4_N8": bu_c4,
        "planck_scale_test_chi4": planck_test,
    }

    with open("w18_a8_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n=== ALL SIMULATIONS COMPLETE in {output['runtime_seconds']}s ===")
    print("Saved results to w18_a8_results.json")


if __name__ == "__main__":
    main()
