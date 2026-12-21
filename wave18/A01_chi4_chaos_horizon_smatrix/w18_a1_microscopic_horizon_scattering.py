#!/usr/bin/env python3
"""
Wave 18 Agent 1: Microscopic Quantum Horizon Reflectivity R0
from chi=4 (and chi=2,3) Haar-random brickwork baby-universe TN
+ Bekenstein-Mukhanov area-quantized spectrum via Heidelberg S-matrix formalism.

Pure local Python (numpy / scipy only). No network calls.
"""

import json
import math
import time
import numpy as np
from scipy.stats import unitary_group
from scipy.optimize import curve_fit

SEED = 20261221
RNG = np.random.default_rng(SEED)

# ==============================================================================
# 1. Kerr Black Hole Thermodynamics & QNM Spectrum (Berti-Cardoso-Starinets)
# ==============================================================================
def kerr_thermo(a):
    """Return r_plus, r_minus, kappa, T_H, Omega_H for M=1 Kerr BH."""
    s = np.sqrt(1.0 - a**2)
    r_plus = 1.0 + s
    r_minus = 1.0 - s
    kappa = s / (2.0 * r_plus)
    T_H = kappa / (2.0 * np.pi)
    Omega_H = a / (2.0 * r_plus)
    return r_plus, r_minus, kappa, T_H, Omega_H

def kerr_qnm_220(a):
    """Berti-Cardoso-Starinets (2009) fit for l=2, m=2, n=0 QNM (M=1)."""
    f1, f2, f3 = 1.5251, -1.1568, 0.1292
    q1, q2, q3 = 0.7000, 1.4187, -0.4990
    omega_R = f1 + f2 * (1.0 - a)**f3
    Q = q1 + q2 * (1.0 - a)**q3
    omega_I = -omega_R / (2.0 * Q)
    return omega_R, omega_I, Q

def bm_alpha(chi):
    """Bekenstein-Mukhanov area quantization constant alpha_chi = 4 ln(chi)."""
    return 4.0 * math.log(chi)

def bm_spacing(chi, T_H, convention="prompt"):
    """
    Discrete BM energy spacing:
      - 'prompt': Delta_E = alpha_chi * T_H / (2*pi)
      - 'std_dS': Delta_E = alpha_chi * T_H / 4   (from dA = alpha, dS = alpha/4)
    """
    a_c = bm_alpha(chi)
    if convention == "prompt":
        return a_c * T_H / (2.0 * np.pi)
    elif convention == "std_dS":
        return a_c * T_H / 4.0
    else:
        raise ValueError(f"Unknown convention: {convention}")

# ==============================================================================
# 2. Haar-Random Brickwork Floquet Circuit -> Level Stats, SFF, Couplings
# ==============================================================================
def haar_unitary(d, rng):
    """Fast Haar-random unitary of size d x d via QR (Mezzadri 2007)."""
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.abs(diag)
    return q * ph[np.newaxis, :]

def apply_two_qudit_layer(U_vec, chi, L, parity, rng):
    """
    Apply a layer of independent Haar-random 2-qudit gates (size chi^2 x chi^2)
    on pairs (i, i+1) with periodic boundary conditions.
    U_vec is a full matrix of shape (D, D) where D = chi^L.
    """
    D = chi ** L
    state = U_vec.reshape([chi] * L + [D])
    for i in range(parity, L, 2):
        j = (i + 1) % L
        gate = haar_unitary(chi * chi, rng)
        # Move axes i, j to front
        perm = [i, j] + [k for k in range(L) if k not in (i, j)] + [L]
        inv_perm = np.argsort(perm)
        st = np.transpose(state, perm).reshape(chi * chi, -1)
        st = gate @ st
        state = np.transpose(st.reshape([chi, chi] + [chi] * (L - 2) + [D]), inv_perm)
    return state.reshape(D, D)

def build_brickwork_floquet(chi, L, depth, rng):
    """
    Build a depth-layer 1D brickwork Haar-random unitary circuit U of size D=chi^L.
    Returns U (D x D unitary).
    """
    D = chi ** L
    U = np.eye(D, dtype=np.complex128)
    for t in range(depth):
        parity = t % 2
        U = apply_two_qudit_layer(U, chi, L, parity, rng)
    return U

def spacing_ratio(energies):
    """Mean adjacent gap ratio <r> (Poisson: 0.3863, GOE: 0.5307, GUE/CUE: 0.5996)."""
    e = np.sort(energies)
    diffs = np.diff(e)
    diffs = diffs[diffs > 1e-14]
    if len(diffs) < 3:
        return np.nan
    r = np.minimum(diffs[:-1], diffs[1:]) / np.maximum(diffs[:-1], diffs[1:])
    return float(np.mean(r))

def unfold_phases(thetas):
    """Sort Floquet eigenphases in [-pi, pi) and return unfolded spacings (mean=1)."""
    th = np.sort(np.angle(np.exp(1j * thetas)))
    D = len(th)
    diffs = np.diff(th)
    # Include wrap-around spacing
    wrap = (th[0] + 2.0 * np.pi) - th[-1]
    all_diffs = np.concatenate([diffs, [wrap]])
    return all_diffs * (D / (2.0 * np.pi))

def compute_sff(thetas_list, t_grid):
    """
    Compute averaged Spectral Form Factor K(t) = <|sum_j exp(-i theta_j t)|^2> / D
    (normalized so plateau -> 1 as t -> infinity).
    """
    n_ens = len(thetas_list)
    D = len(thetas_list[0])
    K = np.zeros_like(t_grid, dtype=np.float64)
    for th in thetas_list:
        # Shape: (len(t_grid), D)
        phases = np.exp(-1j * np.outer(t_grid, th))
        z = np.sum(phases, axis=1)
        K += (np.abs(z) ** 2) / D
    return K / n_ens

def analyze_brickwork_ensemble(chi, L, depth, n_ens, rng):
    """
    Build an ensemble of Haar brickwork circuits at local dimension chi.
    Extract level statistics <r>, eigenphase matrix elements (probe coupling),
    and spectral form factor K(t).
    """
    D = chi ** L
    r_vals = []
    thetas_list = []
    # Local boundary probe operator: Z-like diagonal on site 0, normalized
    local_op_diag = np.zeros(D, dtype=np.float64)
    idx = np.arange(D)
    site0 = (idx // (chi ** (L - 1))) % chi
    # Traceless diagonal operator on site 0
    local_op_diag = site0 - np.mean(site0)
    local_op_diag /= np.linalg.norm(local_op_diag) / np.sqrt(D)
    # Reference state |0...0> for local excitation coupling
    w_sq_all = []
    for _ in range(n_ens):
        U = build_brickwork_floquet(chi, L, depth, rng)
        evals, evecs = np.linalg.eig(U)
        th = np.angle(evals)
        order = np.argsort(th)
        th = th[order]
        evecs = evecs[:, order]
        thetas_list.append(th)
        r_vals.append(spacing_ratio(th))
        # Boundary coupling vector: overlap of eigenstate with local boundary operator |psi_probe>
        # Choose a normalized single-site excited state |1,0,...,0> (sum over uniform bulk)
        # |w_j|^2 = |<1,0..0|j>|^2 * D  (mean = 1.0)
        w_j = evecs[chi ** (L - 1), :]  # row corresponding to |1,0,...,0>
        w_sq = D * (np.abs(w_j) ** 2)
        w_sq_all.append(w_sq)

    w_sq_flat = np.concatenate(w_sq_all)
    # Porter-Thomas check: for CUE/GUE, normalized |w_j|^2 ~ Exp(1), so Var = 1, <w^4>/<w^2>^2 = 2
    pt_var = float(np.var(w_sq_flat))
    pt_kurt = float(np.mean(w_sq_flat ** 2) / (np.mean(w_sq_flat) ** 2))
    # SFF on tau = t / D grid (Heisenberg time is tau = 1)
    tau_grid = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    t_grid = tau_grid * D
    K_tau = compute_sff(thetas_list, t_grid)

    # Estimate dip time and plateau ratio
    dip_idx = int(np.argmin(K_tau[:8]))
    tau_dip = float(tau_grid[dip_idx])
    K_dip = float(K_tau[dip_idx])
    K_plateau = float(np.mean(K_tau[tau_grid >= 1.0]))

    # Return mean <r>, std <r>, PT diagnostics, SFF, and one representative spectrum + couplings
    return {
        "chi": chi,
        "L": L,
        "D": D,
        "depth": depth,
        "n_ens": n_ens,
        "r_mean": float(np.mean(r_vals)),
        "r_std": float(np.std(r_vals)),
        "pt_var": pt_var,
        "pt_ratio_w4_w2sq": pt_kurt,
        "tau_grid": tau_grid.tolist(),
        "K_tau": K_tau.tolist(),
        "tau_dip": tau_dip,
        "K_dip": K_dip,
        "K_plateau": K_plateau,
        "thetas_list": thetas_list,
        "w_sq_list": w_sq_all,
    }

# ==============================================================================
# 3. Heidelberg S-Matrix Scattering Model (BM Comb + Brickwork Chaos + Thermal)
# ==============================================================================
def build_heidelberg_horizon(
    chi,
    T_H,
    thetas_sample,
    w_sq_sample,
    eta_chaos,
    gamma_rad_over_dE,
    gamma_abs_over_dE,
    n_shells=9,
    convention="prompt",
    rng=None,
):
    """
    Construct a finite-dimensional effective horizon Hamiltonian H_hor
    spanning BM shells n in [-(n_shells//2), +(n_shells//2)] with spacing Delta_E.

    Each BM shell is populated with sub-levels drawn from the microscopic
    chi-state Haar brickwork eigenphase spectrum (rescaled by eta_chaos * Delta_E),
    providing exact microscopic level repulsion and Porter-Thomas coupling weights.

    Heidelberg S-matrix for external radiation channel (index 0):
        S(w) = 1 - 2*pi*i * W^dag (w - H_hor + i*pi*W W^dag)^{-1} W

    Here we include:
      - 1 external asymptotic radiation channel (coupling strength set by gamma_rad_over_dE)
      - M_abs effective interior/horizon absorption channels (total width gamma_abs_over_dE)
        representing thermal/Hawking dissipation into the black hole interior.
    The reflection amplitude for the external mode is R(w) = S_00(w).

    Thermal Boltzmann factor (KMS detailed balance for absorption vs emission at T_H):
      We compute BOTH:
        (1) Raw microscopic |S_00(w_tilde)| (unitary/absorptive Heidelberg S-matrix)
        (2) Thermalized |R_th(w_tilde)| = |S_00(w_tilde)| * exp(-|w_tilde| / (2*T_H))
            (combining microscopic horizon scattering with Boltzmann occupation).
    """
    if rng is None:
        rng = np.random.default_rng(1234)
    dE = bm_spacing(chi, T_H, convention=convention)
    m_sub = 16  # sub-levels per BM shell from brickwork spectrum
    D_src = len(thetas_sample)
    # Pick a contiguous block of eigenphases (preserves local level repulsion!)
    start_idx = int(rng.integers(0, D_src - m_sub))
    if start_idx + m_sub > D_src:
        start_idx = 0

    half = n_shells // 2
    shell_centers = np.arange(-half, half + 1) * dE

    E_levels = []
    w_rad_sq = []
    for n_i, E_c in enumerate(shell_centers):
        # Contiguous unfolded window inside [-pi, pi) for local repulsion
        s0 = (start_idx + n_i * m_sub) % (D_src - m_sub)
        th_blk = thetas_sample[s0 : s0 + m_sub]
        # Center and scale to span [-eta_chaos * dE / 2, +eta_chaos * dE / 2]
        th_centered = th_blk - np.mean(th_blk)
        span = np.max(np.abs(th_centered))
        if span > 0:
            # Map local window width so rms spread = eta_chaos * dE
            rms = np.std(th_centered)
            sub_E = E_c + (th_centered / rms) * (eta_chaos * dE)
        else:
            sub_E = np.full(m_sub, E_c)
        E_levels.append(sub_E)

        # Microscopic Porter-Thomas coupling weights from brickwork eigenstates
        ws = w_sq_sample[s0 : s0 + m_sub].copy()
        ws /= np.mean(ws)
        w_rad_sq.append(ws)

    E_levels = np.concatenate(E_levels)
    w_rad_sq = np.concatenate(w_rad_sq)
    N = len(E_levels)

    # Mean level spacing inside the active window
    # Normalize radiation coupling W_0 so that sum_j 2*pi*|W_{j,0}|^2 = n_shells * Gamma_rad
    # i.e. average decay width per BM shell into external radiation is Gamma_rad = gamma_rad_over_dE * dE
    Gamma_rad_shell = gamma_rad_over_dE * dE
    # Since each shell has m_sub states, total width per shell = m_sub * <2*pi*|W_{j,0}|^2> = Gamma_rad_shell
    w0_mag = np.sqrt((Gamma_rad_shell / (2.0 * np.pi * m_sub)) * w_rad_sq)
    w0_phase = np.exp(1j * rng.uniform(0, 2.0 * np.pi, size=N))
    W0 = w0_mag * w0_phase  # shape (N,)

    # Effective absorption (interior/horizon thermal bath) width per state:
    # Using optical-model self-energy Gamma_abs_j / 2 on diagonal (equivalent to large M_abs Markovian bath)
    # plus optional explicit random absorption channels.
    Gamma_abs_shell = gamma_abs_over_dE * dE
    gamma_abs_state = (Gamma_abs_shell / m_sub)  # uniform per state (or ETH-fluctuating)

    # For rank-1 external coupling W0 W0^dag, we can use exact Sherman-Morrison formula!
    # Let G_0(w) = diag( 1 / (w - E_j + i * gamma_abs_state / 2) )
    # Then:
    #   S_00(w) = 1 - 2*pi*i * W0^dag (G_0^{-1} + i*pi*W0 W0^dag)^{-1} W0
    # By Sherman-Morrison:
    #   Let F(w) = W0^dag G_0(w) W0 = sum_j |W0_j|^2 / (w - E_j + i * gamma_abs_state / 2)
    #   Then:
    #   S_00(w) = (1 - i*pi*F(w)) / (1 + i*pi*F(w))
    # Let's verify unitarity when gamma_abs_state = 0: F(w) is real, so |S_00| = 1!
    # When gamma_abs_state > 0: Im(F(w)) < 0, so -i*pi*F = -pi*|Im F| - i*pi*Re F, Wait:
    # Let's check sign! G_0 = 1 / (w - E + i*g/2) = ((w-E) - i*g/2) / ((w-E)^2 + g^2/4).
    # So Im(F) = - (g/2) * sum |W0_j|^2 / (...) < 0.
    # Then i*pi*F = i*pi*Re(F) - pi*Im(F)? NO: i*(-i) = +1!
    # So 1 + i*pi*F = (1 + pi*|Im F|) + i*pi*Re(F)  (larger magnitude!)
    # And 1 - i*pi*F = (1 - pi*|Im F|) - i*pi*Re(F)  (smaller magnitude!)
    # Therefore |S_00(w)| <= 1 always! Exact, fast, and numerically rock-solid!
    return E_levels, np.abs(W0) ** 2, gamma_abs_state, dE

def eval_heidelberg_S00(omega_grid, E_levels, W0_sq, gamma_abs_state):
    """Exact Sherman-Morrison evaluation of Heidelberg S_00(omega)."""
    # omega_grid: shape (M,), E_levels: shape (N,)
    diff = omega_grid[:, None] - E_levels[None, :]
    denom = diff + 0.5j * gamma_abs_state
    F = np.sum(W0_sq[None, :] / denom, axis=1)
    S00 = (1.0 - 1j * np.pi * F) / (1.0 + 1j * np.pi * F)
    return S00

def circ_std(phases):
    """Circular standard deviation in radians."""
    R_vec = np.abs(np.mean(np.exp(1j * phases)))
    if R_vec <= 1e-15:
        return float(np.sqrt(np.pi**2 / 3.0))
    return float(np.sqrt(max(0.0, -2.0 * np.log(R_vec))))

def evaluate_model_over_spins(
    chi,
    a_grid,
    thetas_list,
    w_sq_list,
    eta_chaos,
    gamma_rad_over_dE,
    gamma_abs_over_dE,
    convention="prompt",
    n_shells=15,
    n_real=4,
    rng=None,
):
    """
    Evaluate microscopic S_00(w_tilde(a)) across Kerr spins a in [0.6, 0.99].
    Returns summary dict with |R|, R0_eff, sigma_phi, and per-spin records.
    """
    if rng is None:
        rng = np.random.default_rng(999)

    per_spin = []
    mean_abs_S00_list = []
    mean_abs_Rth_list = []
    R0_eff_list = []
    phases_all_spins = []
    comb_vis_list = []

    for a in a_grid:
        _, _, _, T_H, Omega_H = kerr_thermo(a)
        omega_R, omega_I, Q = kerr_qnm_220(a)
        w_tilde = omega_R - 2.0 * Omega_H
        boltz = np.exp(-abs(w_tilde) / (2.0 * T_H))
        dE = bm_spacing(chi, T_H, convention=convention)

        S00_samples = []
        vis_samples = []
        for r_i in range(n_real):
            idx = r_i % len(thetas_list)
            E_lev, W0_sq, g_abs, _ = build_heidelberg_horizon(
                chi=chi,
                T_H=T_H,
                thetas_sample=thetas_list[idx],
                w_sq_sample=w_sq_list[idx],
                eta_chaos=eta_chaos,
                gamma_rad_over_dE=gamma_rad_over_dE,
                gamma_abs_over_dE=gamma_abs_over_dE,
                n_shells=n_shells,
                convention=convention,
                rng=rng,
            )
            # Sample S00 at w_tilde (wrapped into central shell range if |w_tilde| > half*dE)
            # Because the BM comb is periodic in dE, shift E_levels center to w_tilde_mod
            # Actually evaluate across a fine grid over one BM period centered near w_tilde
            # AND at the exact w_tilde modulo dE (preserving exact absolute BM phase!)
            n_q = np.round(w_tilde / dE)
            w_mod = w_tilde - n_q * dE
            s_val = eval_heidelberg_S00(np.array([w_mod]), E_lev, W0_sq, g_abs)[0]
            S00_samples.append(s_val)

            # Also compute comb visibility across 1 BM period [-dE/2, dE/2]
            w_scan = np.linspace(-0.5 * dE, 0.5 * dE, 121)
            s_scan = np.abs(eval_heidelberg_S00(w_scan, E_lev, W0_sq, g_abs))
            v_max, v_min = float(np.max(s_scan)), float(np.min(s_scan))
            vis = (v_max - v_min) / (v_max + v_min + 1e-15)
            vis_samples.append(vis)

        S00_arr = np.array(S00_samples)
        abs_S00 = float(np.mean(np.abs(S00_arr)))
        # Coherent amplitude (reflectivity after ensemble phase averaging)
        coh_S00 = float(np.abs(np.mean(S00_arr)))
        # Phase of ensemble mean (or first realization)
        phi_a = float(np.angle(np.mean(S00_arr)))
        phases_all_spins.append(phi_a)

        R_th_abs = abs_S00 * boltz
        # Effective Boltzmann amplitude: R0_eff = |S00| (since |R_th| = |S00| * exp(-|w_tilde|/(2T_H)))
        # Also track coherent R0_eff_coh = |<S00>|
        mean_abs_S00_list.append(abs_S00)
        mean_abs_Rth_list.append(R_th_abs)
        R0_eff_list.append(abs_S00)
        comb_vis_list.append(float(np.mean(vis_samples)))

        per_spin.append({
            "a": float(a),
            "T_H": float(T_H),
            "Omega_H": float(Omega_H),
            "omega_R": float(omega_R),
            "w_tilde": float(w_tilde),
            "w_tilde_over_TH": float(w_tilde / T_H),
            "dE_BM": float(dE),
            "boltz_factor": float(boltz),
            "abs_S00": abs_S00,
            "coh_S00": coh_S00,
            "abs_R_th": float(R_th_abs),
            "phi_rad": phi_a,
            "comb_visibility": float(np.mean(vis_samples)),
        })

    sigma_phi_interspin = circ_std(np.array(phases_all_spins))
    return {
        "chi": chi,
        "convention": convention,
        "eta_chaos": eta_chaos,
        "gamma_rad_over_dE": gamma_rad_over_dE,
        "gamma_abs_over_dE": gamma_abs_over_dE,
        "R0_eff_mean": float(np.mean(R0_eff_list)),
        "R0_eff_median": float(np.median(R0_eff_list)),
        "R0_eff_min": float(np.min(R0_eff_list)),
        "R0_eff_max": float(np.max(R0_eff_list)),
        "R0_eff_coh_mean": float(np.mean([p["coh_S00"] for p in per_spin])),
        "abs_R_th_mean": float(np.mean(mean_abs_Rth_list)),
        "sigma_phi_rad": sigma_phi_interspin,
        "comb_visibility_mean": float(np.mean(comb_vis_list)),
        "per_spin": per_spin,
    }


def main():
    t0 = time.time()
    print("=== Wave 18 Agent 1: Microscopic Quantum Horizon Reflectivity ===")
    print(f"Seed: {SEED}")

    # ------------------------------------------------------------------
    # PART A: Haar-random Brickwork Ensembles for chi = 2, 3, 4
    # ------------------------------------------------------------------
    print("\n--- PART A: Haar-Random Brickwork Level Stats, SFF & Porter-Thomas ---")
    configs = [
        (2, 8, 6, 8),   # chi=2, L=8, D=256, depth=6, 8 realizations
        (3, 5, 6, 8),   # chi=3, L=5, D=243, depth=6, 8 realizations
        (4, 4, 6, 8),   # chi=4, L=4, D=256, depth=6, 8 realizations
        (4, 4, 2, 8),   # chi=4, L=4, D=256, shallow depth=2 (weak scrambling)
        (4, 4, 1, 8),   # chi=4, L=4, D=256, ultra-shallow depth=1
    ]
    ens_results = {}
    print(f"{'chi':>3} {'L':>2} {'D':>4} {'depth':>5} {'<r>':>7} {'std(r)':>7} {'PT_var':>7} {'<w^4>/<w^2>^2':>13} {'tau_dip':>7} {'K_dip':>7} {'K_plat':>7}")
    for chi, L, depth, n_ens in configs:
        res = analyze_brickwork_ensemble(chi, L, depth, n_ens, RNG)
        key = f"chi{chi}_L{L}_d{depth}"
        ens_results[key] = res
        print(
            f"{chi:>3} {L:>2} {res['D']:>4} {depth:>5} "
            f"{res['r_mean']:>7.4f} {res['r_std']:>7.4f} "
            f"{res['pt_var']:>7.4f} {res['pt_ratio_w4_w2sq']:>13.4f} "
            f"{res['tau_dip']:>7.3f} {res['K_dip']:>7.4f} {res['K_plateau']:>7.4f}"
        )

    # Reference values for spacing ratio <r>:
    print("Reference <r>: Poisson = 0.3863, GOE = 0.5307, GUE/CUE = 0.5996 | PT_var=1.000, <w^4>/<w^2>^2=2.000")

    # ------------------------------------------------------------------
    # PART B: Comb Smoothing vs Preservation Test (chi=4, scan eta_chaos)
    # ------------------------------------------------------------------
    print("\n--- PART B: Chaotic Level Repulsion vs BM Spectral Comb (chi=4, a=0.70) ---")
    # Fix a=0.70 representative remnant Kerr BH (GW150914-like spin a~0.68-0.70)
    a_rep = 0.70
    _, _, _, T_H_rep, Omega_H_rep = kerr_thermo(a_rep)
    omega_R_rep, _, _ = kerr_qnm_220(a_rep)
    dE_rep = bm_spacing(4, T_H_rep, convention="prompt")
    print(f"Rep BH: a={a_rep}, T_H={T_H_rep:.6f}, Omega_H={Omega_H_rep:.6f}, w_R={omega_R_rep:.5f}, dE_BM(chi=4)={dE_rep:.6f}")

    chi4_d6 = ens_results["chi4_L4_d6"]
    eta_grid = [0.00, 0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.75, 1.00]
    comb_scan = []
    # Moderate Hawking coupling regime: Gamma_rad/dE = 0.15, Gamma_abs/dE = 0.10
    print(f"{'eta':>6} {'Vis_mean':>9} {'|S00|_min':>10} {'|S00|_max':>10} {'|S00|_avg':>10} {'Status':>18}")
    for eta in eta_grid:
        vis_vals, smin_vals, smax_vals, savg_vals = [], [], [], []
        for r_i in range(6):
            E_lev, W0_sq, g_abs, _ = build_heidelberg_horizon(
                chi=4,
                T_H=T_H_rep,
                thetas_sample=chi4_d6["thetas_list"][r_i],
                w_sq_sample=chi4_d6["w_sq_list"][r_i],
                eta_chaos=eta,
                gamma_rad_over_dE=0.15,
                gamma_abs_over_dE=0.10,
                n_shells=15,
                convention="prompt",
                rng=RNG,
            )
            w_scan = np.linspace(-0.5 * dE_rep, 0.5 * dE_rep, 201)
            s_abs = np.abs(eval_heidelberg_S00(w_scan, E_lev, W0_sq, g_abs))
            vmax, vmin = float(np.max(s_abs)), float(np.min(s_abs))
            vis_vals.append((vmax - vmin) / (vmax + vmin + 1e-15))
            smin_vals.append(vmin)
            smax_vals.append(vmax)
            savg_vals.append(float(np.mean(s_abs)))
        vm = float(np.mean(vis_vals))
        status = "SHARP_COMB" if vm > 0.5 else ("PARTIAL_COMB" if vm > 0.15 else "SMOOTHED_OUT")
        comb_scan.append({
            "eta_chaos": eta,
            "vis_mean": vm,
            "S00_min": float(np.mean(smin_vals)),
            "S00_max": float(np.mean(smax_vals)),
            "S00_avg": float(np.mean(savg_vals)),
            "status": status,
        })
        print(
            f"{eta:>6.2f} {vm:>9.4f} {np.mean(smin_vals):>10.4f} "
            f"{np.mean(smax_vals):>10.4f} {np.mean(savg_vals):>10.4f} {status:>18}"
        )

    # ------------------------------------------------------------------
    # PART C: Full Spin Sweep a in [0.60, 0.99] & Comparison to W17-A9 Floors
    # ------------------------------------------------------------------
    print("\n--- PART C: Spin Sweep a in [0.60, 0.99] -> R0_eff and sigma_phi ---")
    a_grid = np.array([0.60, 0.65, 0.68, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99])

    # W17-A9 5-yr ET+CE 5-sigma detection floors:
    FLOOR_UNIMODAL = 0.0719
    FLOOR_HIER = 0.0943
    FLOOR_INCOH = 0.1279

    # Test representative physical regimes:
    # (1) Pure BM comb (eta=0), weak absorption (G_rad=0.15, G_abs=0.10)
    # (2) chi=4 brickwork weak intra-shell chaos (eta=0.05, G_rad=0.15, G_abs=0.10)
    # (3) chi=4 brickwork moderate chaos (eta=0.25, G_rad=0.15, G_abs=0.10)
    # (4) chi=4 brickwork strong chaos / smoothed (eta=0.75, G_rad=0.15, G_abs=0.10)
    # (5) chi=4 brickwork Ericson/Hawking-dissipative (eta=0.25, G_rad=0.50, G_abs=0.50)
    # (6) chi=4 brickwork strong absorption (eta=0.25, G_rad=0.15, G_abs=1.50)
    # (7) chi=4 brickwork unitary elastic limit (eta=0.25, G_rad=0.15, G_abs=0.00)
    # Plus scaling chi=2 and chi=3 at eta=0.25, G_rad=0.15, G_abs=0.10
    # Plus standard BM convention dE = alpha_4 T_H / 4 check.
    regimes = [
        ("chi4_pure_BM_eta0.00",     4, "chi4_L4_d6", 0.00, 0.15, 0.10, "prompt"),
        ("chi4_weak_chaos_eta0.05",  4, "chi4_L4_d6", 0.05, 0.15, 0.10, "prompt"),
        ("chi4_mod_chaos_eta0.25",   4, "chi4_L4_d6", 0.25, 0.15, 0.10, "prompt"),
        ("chi4_strong_chaos_eta0.75",4, "chi4_L4_d6", 0.75, 0.15, 0.10, "prompt"),
        ("chi4_ericson_G0.5_0.5",    4, "chi4_L4_d6", 0.25, 0.50, 0.50, "prompt"),
        ("chi4_heavy_abs_G0.15_1.5", 4, "chi4_L4_d6", 0.25, 0.15, 1.50, "prompt"),
        ("chi4_unitary_abs0.00",     4, "chi4_L4_d6", 0.25, 0.15, 0.00, "prompt"),
        ("chi4_mod_chaos_std_dS",    4, "chi4_L4_d6", 0.25, 0.15, 0.10, "std_dS"),
        ("chi2_mod_chaos_eta0.25",   2, "chi2_L8_d6", 0.25, 0.15, 0.10, "prompt"),
        ("chi3_mod_chaos_eta0.25",   3, "chi3_L5_d6", 0.25, 0.15, 0.10, "prompt"),
    ]

    regime_results = {}
    print(f"{'Regime':<27} {'R0_eff':>7} {'R0_coh':>7} {'sig_phi':>8} {'CombVis':>8} {'>Uni':>5} {'>Hier':>5} {'>Inc':>5}")
    for name, chi, ens_key, eta, g_rad, g_abs, conv in regimes:
        ens = ens_results[ens_key]
        res = evaluate_model_over_spins(
            chi=chi,
            a_grid=a_grid,
            thetas_list=ens["thetas_list"],
            w_sq_list=ens["w_sq_list"],
            eta_chaos=eta,
            gamma_rad_over_dE=g_rad,
            gamma_abs_over_dE=g_abs,
            convention=conv,
            n_shells=15,
            n_real=8,
            rng=RNG,
        )
        regime_results[name] = res
        p_u = "YES" if res["R0_eff_mean"] > FLOOR_UNIMODAL else "NO"
        p_h = "YES" if res["R0_eff_mean"] > FLOOR_HIER else "NO"
        p_i = "YES" if res["R0_eff_mean"] > FLOOR_INCOH else "NO"
        print(
            f"{name:<27} {res['R0_eff_mean']:>7.4f} {res['R0_eff_coh_mean']:>7.4f} "
            f"{res['sigma_phi_rad']:>8.4f} {res['comb_visibility_mean']:>8.4f} "
            f"{p_u:>5} {p_h:>5} {p_i:>5}"
        )

    # ------------------------------------------------------------------
    # PART D: Per-spin breakdown for chi=4 moderate chaos (eta=0.25)
    # ------------------------------------------------------------------
    print("\n--- PART D: Per-Spin Breakdown (chi=4, eta=0.25, G_rad=0.15, G_abs=0.10) ---")
    r_ref = regime_results["chi4_mod_chaos_eta0.25"]
    print(f"{'a':>5} {'T_H':>9} {'w_tilde':>9} {'w/T_H':>7} {'Boltz':>8} {'|S00|':>7} {'|R_th|':>8} {'phi(rad)':>9} {'Vis':>7}")
    for p in r_ref["per_spin"]:
        print(
            f"{p['a']:>5.2f} {p['T_H']:>9.6f} {p['w_tilde']:>9.5f} "
            f"{p['w_tilde_over_TH']:>7.2f} {p['boltz_factor']:>8.5f} "
            f"{p['abs_S00']:>7.4f} {p['abs_R_th']:>8.5f} {p['phi_rad']:>9.4f} {p['comb_visibility']:>7.4f}"
        )

    # ------------------------------------------------------------------
    # PART E: Pure-BW / BM Coupling Sweep for R0_eff vs W17-A9 Floors
    # ------------------------------------------------------------------
    print("\n--- PART E: Coupling / Optical-Absorption Sweep (chi=4, eta=0.25, G_rad=0.15) ---")
    g_abs_grid = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    g_abs_sweep = []
    print(f"{'G_abs/dE':>9} {'R0_eff':>8} {'R0_coh':>8} {'sig_phi':>8} {'CombVis':>8} {'>0.0719':>8} {'>0.1279':>8}")
    for g_a in g_abs_grid:
        res = evaluate_model_over_spins(
            chi=4,
            a_grid=a_grid,
            thetas_list=chi4_d6["thetas_list"],
            w_sq_list=chi4_d6["w_sq_list"],
            eta_chaos=0.25,
            gamma_rad_over_dE=0.15,
            gamma_abs_over_dE=g_a,
            convention="prompt",
            n_shells=15,
            n_real=8,
            rng=RNG,
        )
        g_abs_sweep.append({
            "G_abs_over_dE": g_a,
            "R0_eff_mean": res["R0_eff_mean"],
            "R0_eff_coh_mean": res["R0_eff_coh_mean"],
            "sigma_phi_rad": res["sigma_phi_rad"],
            "comb_visibility_mean": res["comb_visibility_mean"],
        })
        print(
            f"{g_a:>9.2f} {res['R0_eff_mean']:>8.4f} {res['R0_eff_coh_mean']:>8.4f} "
            f"{res['sigma_phi_rad']:>8.4f} {res['comb_visibility_mean']:>8.4f} "
            f"{'PASS' if res['R0_eff_mean']>FLOOR_UNIMODAL else 'FAIL':>8} "
            f"{'PASS' if res['R0_eff_mean']>FLOOR_INCOH else 'FAIL':>8}"
        )

    # Save JSON summary (exclude huge raw arrays)
    ens_summary = {}
    for k, v in ens_results.items():
        ens_summary[k] = {kk: vv for kk, vv in v.items() if kk not in ("thetas_list", "w_sq_list")}

    out = {
        "meta": {
            "seed": SEED,
            "elapsed_sec": round(time.time() - t0, 2),
            "W17_A9_floors": {
                "unimodal_5sigma": FLOOR_UNIMODAL,
                "hierarchical_5sigma": FLOOR_HIER,
                "incoherent_5sigma": FLOOR_INCOH,
            },
            "alpha_BM": {
                "chi2": bm_alpha(2),
                "chi3": bm_alpha(3),
                "chi4": bm_alpha(4),
            },
        },
        "brickwork_ensembles": ens_summary,
        "comb_smoothing_scan": comb_scan,
        "regime_results": regime_results,
        "g_abs_sweep": g_abs_sweep,
    }
    with open("w18_a1_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nSaved w18_a1_results.json in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
