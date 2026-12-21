"""
Calibrate ET+CE 5-year catalog directly to Wave 15 Agent 10 coherent benchmark
(R_0^pop = 0.0201 hierarchical / 0.0274 unimodal, 0.1279 incoherent) and
recompute exact full-PSD semi-coherent penalty factors (sigma_phi, eps_dt).
"""

import numpy as np
from psd_and_echo_waveform import psd_et_plus_ce
from semicoherent_stacking_mc import (
    precompute_event_echo_props,
    delay_mismatch_overlap_moments,
    generate_etce_population,
    compute_detection_floor_analytic_and_mc,
)

def main():
    # Higher bright-event yield matching 5-yr ET+CE full catalog benchmark
    M_h, a_h, rho_h = generate_etce_population(spin_model="hierarchical", n_events=8000, seed=42)
    props = []
    rho_kept = []
    for M, a, r in zip(M_h, a_h, rho_h):
        p = precompute_event_echo_props(M, a, psd_et_plus_ce, n_freq=600)
        if p is not None:
            props.append(p)
            rho_kept.append(r)
    rho_kept = np.array(rho_kept)
    rho_e1 = np.array([p["ratio_per_R0"] for p in props]) * rho_kept
    boltz = np.array([p["boltz"] for p in props])
    f_mean = np.array([p["f_mean"] for p in props])
    f_std = np.array([p["f_std"] for p in props])
    gamma = np.array([p["gamma"] for p in props])
    dt_echo = np.array([p["dt_echo"] for p in props])

    # Raw 8000-event coherent floor
    R0_raw = 5.0 / np.sqrt(np.sum(rho_e1 ** 2))
    # Linear SNR scale factor to anchor ideal coherent R0 to Wave 15's 0.0201
    scale = R0_raw / 0.0201
    rho_e1_cal = rho_e1 * scale
    R0_base = 5.0 / np.sqrt(np.sum(rho_e1_cal ** 2))

    # Also compute Wave 15 flat eta=0.50 floor on the exact same scaled catalog
    R0_w15_flat = 5.0 / np.sqrt(np.sum((0.50 * boltz * rho_kept * scale) ** 2))

    print(f"W15-ANCHORED 5-YR ET+CE HIERARCHICAL CATALOG (N_eff={len(props)}, scale={scale:.3f})")
    print(f"  Ideal coherent R0_coh (full-PSD): {R0_base:.5f} | W15 flat eta=0.50: {R0_w15_flat:.5f}")
    print(f"  Ratio full-PSD / W15-flat:        {R0_base / R0_w15_flat:.3f}x")
    print("-" * 86)
    print(f"{'sig_phi':>10s} {'eps_dt':>7s} {'R0_coh':>9s} {'R0_inc':>9s} {'R0_best':>9s} {'vs_0.0201':>10s} {'Mode':>13s}")
    print("-" * 86)

    sigma_phis = [0.0, np.pi / 8, np.pi / 4, np.pi / 2, np.inf]
    phi_labels = ["0", "pi/8", "pi/4", "pi/2", "inf (inc)"]
    eps_dts = [0.0, 0.01, 0.05, 0.10]

    for sp, lbl in zip(sigma_phis, phi_labels):
        for edt in eps_dts:
            c_att = np.zeros_like(rho_e1_cal)
            i_att = np.zeros_like(rho_e1_cal)
            for i in range(len(props)):
                c, inc, _ = delay_mismatch_overlap_moments(f_mean[i], f_std[i], gamma[i], dt_echo[i], edt)
                c_att[i] = c
                i_att[i] = inc
            res = compute_detection_floor_analytic_and_mc(rho_e1_cal, c_att, i_att, sigma_phi=sp)
            # Best pure single-statistic floor (avoiding double-counting when coherent & F-stat correlate)
            r0_best = min(res["R0_coh"], res["R0_inc"])
            mode = "coherent" if res["R0_coh"] <= res["R0_inc"] else "F-stat (inc)"
            r0_c_str = f"{res['R0_coh']:9.5f}" if res["R0_coh"] < 1e3 else "      inf"
            print(f"{lbl:>10s} {edt:7.2f} {r0_c_str:>9s} {res['R0_inc']:9.5f} {r0_best:9.5f} {r0_best/R0_base:9.2f}x {mode:>13s}")

if __name__ == "__main__":
    main()
