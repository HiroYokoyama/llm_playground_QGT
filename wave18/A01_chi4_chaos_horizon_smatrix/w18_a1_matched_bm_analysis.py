#!/usr/bin/env python3
"""
Wave 18 Agent 1 (Part 2): Impedance-Matched Heidelberg Optical Model &
BM Comb Harmonic Survival Test for chi=4 Haar Brickwork Baby-Universe TN.

Fixes doorway vs sub-level absorption scaling and separates:
  (a) Macroscopic BM comb modulation V_BM (1st Fourier harmonic at 1/Delta_E)
  (b) Optical (mean) reflection |<S00>| vs fluctuating (echo) RMS sqrt(<|dS00|^2>)
  (c) Inter-spin phase dispersion sigma_phi across a in [0.60, 0.99]
  (d) Realistic BH absorption limit (Gamma_abs >> Gamma_rad) vs critical coupling
      (Gamma_abs = Gamma_rad) vs weak-absorption quantum-horizon limit.

Pure local Python (numpy / scipy only). No network calls.
"""

import json
import math
import time
import numpy as np

from w18_a1_microscopic_horizon_scattering import (
    kerr_thermo,
    kerr_qnm_220,
    bm_alpha,
    bm_spacing,
    analyze_brickwork_ensemble,
    eval_heidelberg_S00,
    circ_std,
)

SEED = 20261222
RNG = np.random.default_rng(SEED)

FLOOR_UNIMODAL = 0.0719
FLOOR_HIER = 0.0943
FLOOR_INCOH = 0.1279


def build_horizon_normalized(
    chi,
    T_H,
    thetas_sample,
    w_sq_sample,
    eta_chaos,
    kappa_rad,
    gamma_abs_ratio,
    m_sub=16,
    n_shells=15,
    convention="prompt",
    rng=None,
):
    """
    Heidelberg horizon Hamiltonian with exact doorway-normalized coupling:
      - BM shell spacing: dE = alpha_chi * T_H / (2*pi)  [or /4 for std_dS]
      - Sub-level rms spread inside each shell: sigma_ch = eta_chaos * dE
      - Mean radiation width per BM shell:
            Gamma_rad_shell = (2/pi) * kappa_rad * dE
        (so at kappa_rad = 1, the smoothed optical transmission is
         T_opt = 4*kappa / (1 + kappa)^2 = 1.0 -> perfect classical BH absorber
         when gamma_abs_ratio >> 0!)
      - Optical absorption width per microstate:
            gamma_abs_state = gamma_abs_ratio * Gamma_rad_shell
        Wait: if we want the doorway state at eta=0 to have total absorption
        width Gamma_abs_shell = gamma_abs_ratio * Gamma_rad_shell, notice that
        at eta=0 all m_sub states in a shell act as a single coherent doorway state
        whose effective self-energy denominator is simply (w - E_c + i * gamma_abs_state / 2)!
        So setting gamma_abs_state = gamma_abs_ratio * Gamma_rad_shell makes eta=0
        EXACTLY match a single-resonance BM line with radiation width Gamma_rad_shell
        and absorption width Gamma_abs_shell = gamma_abs_ratio * Gamma_rad_shell.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    dE = bm_spacing(chi, T_H, convention=convention)
    D_src = len(thetas_sample)
    half = n_shells // 2
    shell_centers = np.arange(-half, half + 1) * dE

    E_levels = []
    w_rad_sq = []
    start_idx = int(rng.integers(0, D_src - m_sub))
    for n_i, E_c in enumerate(shell_centers):
        s0 = (start_idx + n_i * m_sub) % (D_src - m_sub)
        th_blk = thetas_sample[s0 : s0 + m_sub]
        th_c = th_blk - np.mean(th_blk)
        rms = np.std(th_c)
        if rms > 0 and eta_chaos > 0:
            sub_E = E_c + (th_c / rms) * (eta_chaos * dE)
        else:
            sub_E = np.full(m_sub, E_c)
        E_levels.append(sub_E)

        ws = w_sq_sample[s0 : s0 + m_sub].copy()
        ws /= np.mean(ws)
        w_rad_sq.append(ws)

    E_levels = np.concatenate(E_levels)
    w_rad_sq = np.concatenate(w_rad_sq)

    Gamma_rad_shell = (2.0 / np.pi) * kappa_rad * dE
    # Normalize per shell so sum_{j in shell} 2*pi*|W0_j|^2 = Gamma_rad_shell
    W0_sq = (Gamma_rad_shell / (2.0 * np.pi * m_sub)) * w_rad_sq
    gamma_abs_state = gamma_abs_ratio * Gamma_rad_shell
    return E_levels, W0_sq, gamma_abs_state, dE


def bm_comb_harmonic(w_scan, S_abs, dE):
    """
    Compute the 1st Fourier harmonic amplitude of |S(w)| at the BM comb
    period dE:
        c_0 = mean(|S(w)|)
        c_1 = mean(|S(w)| * exp(-2*pi*i*w/dE))
        V_BM = 2 * |c_1| / c_0    (0 = completely smoothed, ~1 = strong BM comb)
    """
    c0 = float(np.mean(S_abs))
    if c0 <= 1e-15:
        return 0.0
    c1 = np.mean(S_abs * np.exp(-2j * np.pi * w_scan / dE))
    return float(2.0 * np.abs(c1) / c0)


def main():
    t0 = time.time()
    print("=== Wave 18 Agent 1 (Part 2): Impedance-Matched BM Comb & Horizon Absorption ===")

    # Generate fresh chi=4 brickwork ensemble (L=4, D=256, depth=6, 12 realizations)
    chi4_ens = analyze_brickwork_ensemble(4, 4, 6, 12, RNG)
    print(
        f"chi=4 brickwork (L=4, D=256, d=6, N_ens=12): "
        f"<r>={chi4_ens['r_mean']:.4f} +/- {chi4_ens['r_std']:.4f}, "
        f"PT_var={chi4_ens['pt_var']:.4f}, tau_dip={chi4_ens['tau_dip']:.3f}"
    )

    a_rep = 0.70
    _, _, _, T_H_rep, _ = kerr_thermo(a_rep)
    dE_rep = bm_spacing(4, T_H_rep, convention="prompt")
    w_scan = np.linspace(-0.5 * dE_rep, 0.5 * dE_rep, 256, endpoint=False)

    # ------------------------------------------------------------------
    # TEST 1: BM Comb Harmonic Survival vs Chaotic Broadening eta_chaos
    #   Critical coupling (kappa_rad = 1.0, gamma_abs_ratio = 1.0)
    #   vs Weak absorption (kappa_rad = 0.25, gamma_abs_ratio = 1.0)
    # ------------------------------------------------------------------
    print("\n--- TEST 1: BM Comb Harmonic V_BM vs Chaos eta (chi=4, a=0.70, kappa=0.25, G_abs/G_rad=1.0) ---")
    eta_grid = [0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00]
    comb_harmonic_table = []
    print(f"{'eta':>5} {'V_BM':>7} {'Vis_raw':>8} {'|<S00>|':>8} {'<|S00|>':>8} {'RMS(dS)':>8} {'Comb_State':>14}")
    for eta in eta_grid:
        v_bm_list, v_raw_list = [], []
        S_all = []
        for r_i in range(12):
            E_l, W_sq, g_a, dE = build_horizon_normalized(
                4, T_H_rep, chi4_ens["thetas_list"][r_i], chi4_ens["w_sq_list"][r_i],
                eta_chaos=eta, kappa_rad=0.25, gamma_abs_ratio=1.0,
                m_sub=16, n_shells=15, convention="prompt", rng=RNG,
            )
            S_w = eval_heidelberg_S00(w_scan, E_l, W_sq, g_a)
            S_abs = np.abs(S_w)
            S_all.append(S_w)
            v_bm_list.append(bm_comb_harmonic(w_scan, S_abs, dE))
            vmax, vmin = float(np.max(S_abs)), float(np.min(S_abs))
            v_raw_list.append((vmax - vmin) / (vmax + vmin + 1e-15))

        S_arr = np.array(S_all)  # (12, 256)
        mean_abs_S = float(np.mean(np.abs(S_arr)))
        opt_S_arr = np.mean(S_arr, axis=0)
        abs_opt_S = float(np.mean(np.abs(opt_S_arr)))
        rms_dS = float(np.sqrt(np.mean(np.abs(S_arr - opt_S_arr[None, :]) ** 2)))
        # Also compute ensemble-averaged comb harmonic on <|S00(w)|>
        v_bm_ens = bm_comb_harmonic(w_scan, np.mean(np.abs(S_arr), axis=0), dE_rep)
        state = "PRESERVED" if v_bm_ens > 0.20 else ("WEAK_COMB" if v_bm_ens > 0.05 else "SMOOTHED_OUT")
        comb_harmonic_table.append({
            "eta_chaos": eta,
            "V_BM_ens": v_bm_ens,
            "V_BM_single": float(np.mean(v_bm_list)),
            "Vis_raw": float(np.mean(v_raw_list)),
            "abs_opt_S": abs_opt_S,
            "mean_abs_S": mean_abs_S,
            "rms_dS": rms_dS,
            "state": state,
        })
        print(
            f"{eta:>5.2f} {v_bm_ens:>7.4f} {np.mean(v_raw_list):>8.4f} "
            f"{abs_opt_S:>8.4f} {mean_abs_S:>8.4f} {rms_dS:>8.4f} {state:>14}"
        )

    # ------------------------------------------------------------------
    # TEST 2: Critical-Coupling / Absorption-Ratio Scan (Optical vs Fluctuating)
    #   Vary gamma_abs_ratio = Gamma_abs / Gamma_rad from 0 (unitary) to 10 (strong absorber)
    #   at kappa_rad = 1.0 (classical impedance match) and eta_chaos = 0.25 (chi=4 brickwork)
    # ------------------------------------------------------------------
    print("\n--- TEST 2: Absorption Ratio Scan across spins a in [0.60, 0.99] (chi=4, eta=0.25, kappa=1.0) ---")
    a_grid = np.array([0.60, 0.65, 0.68, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99])
    ratios = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
    abs_scan_table = []
    print(f"{'G_abs/G_rad':>11} {'R0_eff':>7} {'R0_opt':>7} {'R0_echo':>8} {'sig_phi':>8} {'V_BM':>7} {'>0.0719':>7} {'>0.0943':>7} {'>0.1279':>7}")
    for g_rat in ratios:
        r0_eff_a, r0_opt_a, r0_echo_a, phi_a_list, v_bm_a = [], [], [], [], []
        for a in a_grid:
            _, _, _, T_H, Omega_H = kerr_thermo(a)
            omega_R, _, _ = kerr_qnm_220(a)
            w_tilde = omega_R - 2.0 * Omega_H
            dE = bm_spacing(4, T_H, convention="prompt")
            w_mod = w_tilde - np.round(w_tilde / dE) * dE
            s_vals = []
            for r_i in range(12):
                E_l, W_sq, g_a, _ = build_horizon_normalized(
                    4, T_H, chi4_ens["thetas_list"][r_i], chi4_ens["w_sq_list"][r_i],
                    eta_chaos=0.25, kappa_rad=1.0, gamma_abs_ratio=g_rat,
                    m_sub=16, n_shells=15, convention="prompt", rng=RNG,
                )
                s_vals.append(eval_heidelberg_S00(np.array([w_mod]), E_l, W_sq, g_a)[0])
            s_arr = np.array(s_vals)
            s_opt = np.mean(s_arr)
            r0_eff_a.append(float(np.mean(np.abs(s_arr))))
            r0_opt_a.append(float(np.abs(s_opt)))
            r0_echo_a.append(float(np.sqrt(np.mean(np.abs(s_arr - s_opt) ** 2))))
            phi_a_list.append(float(np.angle(s_opt)))

            # Comb harmonic at representative spin
            ws_a = np.linspace(-0.5 * dE, 0.5 * dE, 128, endpoint=False)
            E_l, W_sq, g_a, _ = build_horizon_normalized(
                4, T_H, chi4_ens["thetas_list"][0], chi4_ens["w_sq_list"][0],
                eta_chaos=0.25, kappa_rad=1.0, gamma_abs_ratio=g_rat,
                m_sub=16, n_shells=15, convention="prompt", rng=RNG,
            )
            v_bm_a.append(bm_comb_harmonic(ws_a, np.abs(eval_heidelberg_S00(ws_a, E_l, W_sq, g_a)), dE))

        r0_eff = float(np.mean(r0_eff_a))
        r0_opt = float(np.mean(r0_opt_a))
        r0_echo = float(np.mean(r0_echo_a))
        sig_phi = circ_std(np.array(phi_a_list))
        v_bm = float(np.mean(v_bm_a))
        abs_scan_table.append({
            "gamma_abs_ratio": g_rat,
            "R0_eff": r0_eff,
            "R0_opt": r0_opt,
            "R0_echo_rms": r0_echo,
            "sigma_phi_rad": sig_phi,
            "V_BM": v_bm,
            "pass_unimodal": r0_eff > FLOOR_UNIMODAL,
            "pass_hier": r0_eff > FLOOR_HIER,
            "pass_incoh": r0_eff > FLOOR_INCOH,
        })
        print(
            f"{g_rat:>11.2f} {r0_eff:>7.4f} {r0_opt:>7.4f} {r0_echo:>8.4f} "
            f"{sig_phi:>8.4f} {v_bm:>7.4f} "
            f"{'PASS' if r0_eff>FLOOR_UNIMODAL else 'FAIL':>7} "
            f"{'PASS' if r0_eff>FLOOR_HIER else 'FAIL':>7} "
            f"{'PASS' if r0_eff>FLOOR_INCOH else 'FAIL':>7}"
        )

    # ------------------------------------------------------------------
    # TEST 3: Inter-spin Phase Dispersion sigma_phi: Pure BM vs Brickwork Comb
    #   Directly tests whether chaotic level repulsion lowers sigma_phi from 2.55 rad
    # ------------------------------------------------------------------
    print("\n--- TEST 3: Inter-spin Phase Dispersion sigma_phi across eta (kappa=0.25, G_abs/G_rad=1.0) ---")
    phase_table = []
    print(f"{'eta':>5} {'R0_eff':>7} {'R0_opt':>7} {'sig_phi_rad':>12} {'V_BM':>7} {'vs_2.55rad':>11}")
    for eta in [0.00, 0.05, 0.15, 0.25, 0.50, 0.75, 1.00]:
        r0_list, opt_list, phi_list, v_list = [], [], [], []
        for a in a_grid:
            _, _, _, T_H, Omega_H = kerr_thermo(a)
            omega_R, _, _ = kerr_qnm_220(a)
            w_tilde = omega_R - 2.0 * Omega_H
            dE = bm_spacing(4, T_H, convention="prompt")
            w_mod = w_tilde - np.round(w_tilde / dE) * dE
            s_vals = []
            for r_i in range(12):
                E_l, W_sq, g_a, _ = build_horizon_normalized(
                    4, T_H, chi4_ens["thetas_list"][r_i], chi4_ens["w_sq_list"][r_i],
                    eta_chaos=eta, kappa_rad=0.25, gamma_abs_ratio=1.0,
                    m_sub=16, n_shells=15, convention="prompt", rng=RNG,
                )
                s_vals.append(eval_heidelberg_S00(np.array([w_mod]), E_l, W_sq, g_a)[0])
            s_arr = np.array(s_vals)
            s_opt = np.mean(s_arr)
            r0_list.append(float(np.mean(np.abs(s_arr))))
            opt_list.append(float(np.abs(s_opt)))
            phi_list.append(float(np.angle(s_opt)))
            ws_a = np.linspace(-0.5 * dE, 0.5 * dE, 128, endpoint=False)
            E_l, W_sq, g_a, _ = build_horizon_normalized(
                4, T_H, chi4_ens["thetas_list"][0], chi4_ens["w_sq_list"][0],
                eta_chaos=eta, kappa_rad=0.25, gamma_abs_ratio=1.0,
                m_sub=16, n_shells=15, convention="prompt", rng=RNG,
            )
            v_list.append(bm_comb_harmonic(ws_a, np.abs(eval_heidelberg_S00(ws_a, E_l, W_sq, g_a)), dE))
        sig_phi = circ_std(np.array(phi_list))
        delta_pct = (sig_phi - 2.55) / 2.55 * 100.0
        phase_table.append({
            "eta_chaos": eta,
            "R0_eff": float(np.mean(r0_list)),
            "R0_opt": float(np.mean(opt_list)),
            "sigma_phi_rad": sig_phi,
            "V_BM": float(np.mean(v_list)),
            "change_vs_2p55_pct": delta_pct,
        })
        print(
            f"{eta:>5.2f} {np.mean(r0_list):>7.4f} {np.mean(opt_list):>7.4f} "
            f"{sig_phi:>12.4f} {np.mean(v_list):>7.4f} {delta_pct:>+10.1f}%"
        )

    out = {
        "meta": {"seed": SEED, "elapsed_sec": round(time.time() - t0, 2)},
        "chi4_brickwork_summary": {
            k: v for k, v in chi4_ens.items() if k not in ("thetas_list", "w_sq_list")
        },
        "comb_harmonic_vs_eta": comb_harmonic_table,
        "absorption_ratio_scan": abs_scan_table,
        "interspin_phase_vs_eta": phase_table,
    }
    with open("w18_a1_matched_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved w18_a1_matched_results.json in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
