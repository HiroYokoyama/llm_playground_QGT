"""
Wave 17 Agent 9 — Step 3:
Direct Apples-to-Apples Anchor to Wave 15/16 5-yr ET+CE Benchmark
(R_0^pop ideal coherent = 0.0201 hierarchical / 0.0274 unimodal),
plus sensitivity check to (M_f, a_f) posterior correlation rho_corr in {0.0, +0.75}.

Pure local Python (numpy / scipy only). No network calls.
"""

import sys
import numpy as np

W16_DIR = "/working_dir/c_b4fea06c906e51a8"
if W16_DIR not in sys.path:
    sys.path.insert(0, W16_DIR)

from psd_and_echo_waveform import psd_et_plus_ce
from semicoherent_stacking_mc import generate_etce_population, precompute_event_echo_props
from wave17_imr_posteriors import (
    dt_echo_jacobian,
    compute_imr_snr,
    imr_posterior_uncertainties,
    propagate_delay_uncertainty,
)
from wave17_template_bank_mc import (
    event_attenuations,
    analyze_template_bank,
    trials_adjusted_thresholds,
    per_event_marginalized_fstat_floor,
)


def run_anchored(spin_model, target_ideal_R0, n_events=8000, seed=42, rho_corr=0.75):
    M_det, a_f, rho_rd = generate_etce_population(spin_model=spin_model, n_events=n_events, seed=seed)
    props = []
    rho_kept = []
    for M, a, r in zip(M_det, a_f, rho_rd):
        p = precompute_event_echo_props(M, a, psd_et_plus_ce, n_freq=600)
        if p is not None:
            props.append(p)
            rho_kept.append(r)
    M_k = np.array([p["M_det"] for p in props])
    a_k = np.array([p["a_f"] for p in props])
    rho_kept = np.array(rho_kept)
    rho_e1 = np.array([p["ratio_per_R0"] for p in props]) * rho_kept
    f_mean = np.array([p["f_mean"] for p in props])
    f_std = np.array([p["f_std"] for p in props])
    gamma = np.array([p["gamma"] for p in props])
    dt_echo = np.array([p["dt_echo"] for p in props])

    # Scale both rho_RD (and thus rho_IMR) linearly to anchor ideal coherent floor to target_ideal_R0
    R0_raw = 5.0 / np.sqrt(np.sum(rho_e1 ** 2))
    scale = R0_raw / target_ideal_R0
    rho_e1_cal = rho_e1 * scale
    rho_rd_cal = rho_kept * scale

    rho_imr = compute_imr_snr(M_k, rho_rd_cal, observatory="ET+CE")
    sig_lnM, sig_a, rc = imr_posterior_uncertainties(rho_imr, a_k, rho_corr=rho_corr)
    eps_dt_imr, _, _ = propagate_delay_uncertainty(M_k, a_k, sig_lnM, sig_a, rho_corr=rc)
    _, _, _, Lambda = dt_echo_jacobian(M_k, a_k, 0.0)

    coh_att, inc_att, _ = event_attenuations(f_mean, f_std, gamma, dt_echo, eps_dt_imr)
    tb = analyze_template_bank(
        rho_e1_cal, f_mean, f_std, gamma, dt_echo, Lambda, coh_att, inc_att,
        x_min=-5.0, x_max=5.0, mismatch_max=0.10
    )
    thr0 = trials_adjusted_thresholds(tb["N_eff_coh0_rice"], tb["N_eff_inc"], p_global=5.73e-7)
    thr = trials_adjusted_thresholds(tb["N_eff_coh_rice"], tb["N_eff_inc"], p_global=5.73e-7)

    snr_ideal = np.sqrt(np.sum(rho_e1_cal ** 2))
    snr_coh_r = np.sqrt(np.sum((rho_e1_cal * coh_att) ** 2))
    R0_ideal = 5.0 / snr_ideal
    R0_coh0_tr = thr0["Z_thr_coh_davies"] / snr_ideal
    R0_coh_real = thr["Z_thr_coh_davies"] / snr_coh_r if snr_coh_r > 0 else np.inf

    w_inc = (rho_e1_cal ** 2) * inc_att
    B_inc = np.sum(w_inc * (rho_e1_cal ** 2) * inc_att) / (2.0 * np.sqrt(np.sum(w_inc ** 2)))
    R0_blind_f = np.sqrt(5.0 / B_inc)
    R0_bank_f = np.sqrt(thr["Z_thr_inc"] / B_inc)
    R0_marg_f, K_med, K_max = per_event_marginalized_fstat_floor(
        rho_e1_cal, gamma, dt_echo, eps_dt_imr, target_z=thr["Z_thr_inc"]
    )
    best_net = min(R0_coh_real, R0_bank_f, R0_marg_f)

    # Also compute W16 eps_dt=0.01 fixed-error blind F-stat reference on the exact same catalog
    _, inc_01, _ = event_attenuations(f_mean, f_std, gamma, dt_echo, np.full_like(dt_echo, 0.01))
    w_01 = (rho_e1_cal ** 2) * inc_01
    B_01 = np.sum(w_01 * (rho_e1_cal ** 2) * inc_01) / (2.0 * np.sqrt(np.sum(w_01 ** 2)))
    R0_w16_01 = np.sqrt(5.0 / B_01)

    print(f"ET+CE 5yr W15-anchored | {spin_model:<12s} | rho_corr={rho_corr:+.2f} | scale={scale:.3f}")
    print(f"  Ideal={R0_ideal:.5f} | W16(eps=0.01)={R0_w16_01:.5f} | Coh0+Tr={R0_coh0_tr:.5f} ({R0_coh0_tr/R0_ideal:.2f}x)")
    print(f"  CohReal={R0_coh_real:.5f} ({R0_coh_real/R0_ideal:.2f}x) | BlindF={R0_blind_f:.5f} ({R0_blind_f/R0_ideal:.2f}x) | "
          f"BankF={R0_bank_f:.5f} ({R0_bank_f/R0_ideal:.2f}x) | MargF={R0_marg_f:.5f} ({R0_marg_f/R0_ideal:.2f}x)")
    print(f"  BEST NET={best_net:.5f} ({best_net/R0_ideal:.2f}x) | N_eff(C0/Cr/F)={tb['N_eff_coh0_rice']:.1f}/{tb['N_eff_coh_rice']:.1f}/{tb['N_eff_inc']:.1f} | "
          f"Z_coh={thr['Z_thr_coh_davies']:.2f} | Z_F={thr['Z_thr_inc']:.2f} | med_eps_dt={np.median(eps_dt_imr)*100:.3f}%")
    print(f"  eps_dt=0.001 grid: N_grid={tb['N_grid_1e3']}, metric dx_coh0/Lambda={tb['eps_dt_step_coh0']:.5f} (N_grid={tb['N_grid_coh0']})")


def main():
    print("=" * 96)
    print("WAVE 17 AGENT 9: W15/W16-ANCHORED ET+CE 5-YEAR BENCHMARKS (N=8000, global FAP <= 5.73e-7)")
    print("=" * 96)
    for spin_model, target in [("hierarchical", 0.0201), ("unimodal", 0.0274)]:
        for rc in [0.75, 0.0]:
            run_anchored(spin_model, target, n_events=8000, seed=42, rho_corr=rc)
            print("-" * 96)


if __name__ == "__main__":
    main()
