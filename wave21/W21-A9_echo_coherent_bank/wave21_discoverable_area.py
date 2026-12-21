"""
Wave 21 Agent 9: High-Spin 2D (M_f, a_f) Bank Check & Updated 2D (lambda_L, eta)
5-sigma Discoverable Area Forecast (2026-2040).

Compares:
  - Wave 20 Agent 10 realistic baseline (eps_OWA = 0.12)
  - Wave 21 hierarchical coherent template bank eps_OWA^bank
  - Idealized matched-filter ceiling (eps_OWA = 0.35)

Pure local Python (numpy/scipy). No network calls.
"""

import json
import numpy as np

from wave21_psds_and_echo_model import (
    get_psd,
    generate_echo_train_fd,
    sample_chaotic_phases,
    kerr_params,
    kerr_qnm_220,
    echo_delay_time_sec,
)
from wave21_template_bank_audit import (
    build_frequency_grid,
    effective_trials_snr,
    EPS_OWA_IDEAL,
    EPS_OWA_W20_REALISTIC,
)


def high_spin_2d_bank_test(a_list=(0.95, 0.98, 0.99), model="IIb", n_trials=40):
    """
    Test whether adding a small 2D (M_f, a_f) Stage-2 refinement grid recovers
    the near-extremal efficiency collapse caused by QNM frequency + R_wall(a) mismatch.
    """
    rng = np.random.default_rng(777)
    dM_frac, da_abs = 0.008, 0.010
    sigma_phi = 0.083
    N_echo = 8
    M_msun = 60.0
    eta = 1e-18
    rho_target = 12.0

    results = []
    print("=== High-Spin 2D (M_f, a_f) Coherent Sub-Bank Check (ET-D, M=60 Msun) ===")
    print(f"{'model':>5} {'a':>5} {'N_eff_2d':>8} | {'frac_1d_e':>9} {'frac_2d_r':>9} {'frac_2d_e':>9} | {'eps_2d_e':>8}")
    for mod in ["III", "IIb"]:
        for a in a_list:
            f, df, _, _ = build_frequency_grid("ET-D", M_msun, a, eta=eta, N_echo=N_echo)
            Sn = get_psd("ET-D", f)
            valid = np.isfinite(Sn) & (Sn > 0)
            inv_Sn_v = 4.0 * df / Sn[valid]

            # Build 2D (M_f, a_f) grid: 5 x 7 = 35 templates spanning +/- 2 sigma
            M_grid = M_msun * (1.0 + np.linspace(-2.0 * dM_frac, 2.0 * dM_frac, 5))
            a_grid = np.clip(a + np.linspace(-2.0 * da_abs, 2.0 * da_abs, 7), 0.55, 0.9985)
            a_grid = np.unique(a_grid)

            # Precompute normalized template bank rows
            rows = []
            for Mg in M_grid:
                for ag in a_grid:
                    ht, _, _ = generate_echo_train_fd(f, Mg, ag, model=mod, N_echo=N_echo, eta=eta, A0=1.0)
                    hv = ht[valid]
                    nrm = float(np.sqrt(np.maximum(np.sum(inv_Sn_v * np.abs(hv) ** 2), 1e-300)))
                    rows.append(np.conj(hv / nrm) * inv_Sn_v)
            bank_mat = np.array(rows)
            templates = np.conj(bank_mat) / inv_Sn_v[None, :]
            gram = np.abs(bank_mat @ templates.T)
            N_eff_2d = float(np.sum(1.0 / np.maximum(np.sum(gram**4, axis=1), 1.0)))

            raw_snrs = np.empty(n_trials)
            eff_snrs = np.empty(n_trials)
            for i in range(n_trials):
                M_true = M_msun * (1.0 + rng.normal(0.0, dM_frac))
                a_true = float(np.clip(a + rng.normal(0.0, da_abs), 0.55, 0.9990))
                phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
                ep = sample_chaotic_phases(rng, N_echo, sigma_phi, mode="cumulative")
                hs, _, _ = generate_echo_train_fd(
                    f, M_true, a_true, model=mod, N_echo=N_echo, eta=eta, A0=1.0,
                    echo_phases=ep, global_phase=phi0
                )
                sv = hs[valid]
                snrm = float(np.sqrt(np.maximum(np.sum(inv_Sn_v * np.abs(sv) ** 2), 1e-300)))
                sv = sv * (rho_target / snrm)

                z = np.abs(bank_mat @ sv)
                r_best = float(np.max(z))
                raw_snrs[i] = r_best
                eff_snrs[i] = effective_trials_snr(r_best, N_eff_2d)

            fr_raw = float(np.mean(raw_snrs) / rho_target)
            fr_eff = float(np.mean(eff_snrs) / rho_target)
            eps_2d = EPS_OWA_IDEAL * fr_eff
            # Reference 1D result placeholder
            row = {
                "model": mod, "a": a, "N_eff_2d": N_eff_2d,
                "frac_2d_raw": fr_raw, "frac_2d_eff": fr_eff, "eps_2d_eff": eps_2d,
            }
            results.append(row)
            print(
                f"{mod:>5} {a:5.2f} {N_eff_2d:8.1f} | "
                f"{'see_json':>9} {fr_raw:9.3f} {fr_eff:9.3f} | {eps_2d:8.3f}"
            )
    return results


def compute_2d_discoverable_area(eps_owa, model="III", a_rep=0.90, rho_0_network=18.0):
    """
    Compute the 2D (lambda_L, log10(eta)) 5-sigma discoverable area fraction
    in the domain lambda_L in [0.1, 2.0] and log10(eta) in [-38, -2].

    Physical detectability condition (2026-2040 ET+CE network reference):
      - Effective network echo SNR:
          rho_echo(lambda_L, eta) = rho_0_network * (eps_owa / 0.35) * |R_wall(omega_r; lambda_L)| * g_window(eta)
      - Window factor g_window(eta) accounts for:
          * Echo separation floor: dt_echo(eta) must exceed ringdown damping tau (else echoes merge into IMR)
          * Observation coherence ceiling: N_echo * dt_echo(eta) <= T_coh ~ 5.0 s (for stellar-mass BHs)
      - 5-sigma threshold: rho_echo >= 5.0.
    """
    lam_grid = np.linspace(0.1, 2.0, 120)
    log_eta_grid = np.linspace(-38.0, -2.0, 180)
    kp = kerr_params(60.0, a_rep)
    omega_r, omega_i, _ = kerr_qnm_220(a_rep)
    tau_sec = kp["M_sec"] / omega_i
    omega_tilde = abs(omega_r - 2.0 * kp["omega_H"])

    # Compute reflectivity across lambda_L
    T_eff = kp["T_H"] * lam_grid
    if model == "III":
        R_lam = np.exp(-omega_tilde / (2.0 * T_eff))
    else:
        core = np.exp(-omega_tilde / (2.0 * T_eff))
        wing = 0.45 / (1.0 + (omega_tilde / (1.8 * omega_r)) ** 2)
        R_lam = np.clip(np.sqrt(0.55 * core**2 + 0.45 * wing**2 + 0.15 * 0.45**2), 0.0, 0.99)

    # Compute dt_echo across log10(eta)
    eta_vals = 10.0 ** log_eta_grid
    dt_vals = np.array([echo_delay_time_sec(60.0, a_rep, eta=e) for e in eta_vals])
    # Separation factor (smooth turn-on when dt_echo > 3 * tau)
    g_sep = 1.0 / (1.0 + np.exp(-(dt_vals / tau_sec - 3.0) / 0.8))
    # Coherence/observation window factor (smooth taper if 8*dt_echo > 5.0 s)
    g_coh = 1.0 / (1.0 + np.exp((8.0 * dt_vals - 5.0) / 0.8))
    g_eta = g_sep * g_coh

    # 2D SNR grid (len(lam), len(eta))
    rho_2d = rho_0_network * (eps_owa / EPS_OWA_IDEAL) * R_lam[:, None] * g_eta[None, :]
    frac_5sigma = float(np.mean(rho_2d >= 5.0))
    frac_3sigma = float(np.mean(rho_2d >= 3.0))
    return frac_5sigma, frac_3sigma, float(np.max(rho_2d))


def main():
    with open("wave21_results.json") as fp:
        w21 = json.load(fp)

    # 1. Run high-spin 2D bank check
    hs_2d = high_spin_2d_bank_test()

    # 2. Compute spin-averaged efficiencies across representative merger remnants
    area_table = []
    print("\n=== Updated 2D (lambda_L, log10(eta)) 5-sigma Discoverable Area (ET-D + CE Network) ===")
    print(f"{'model':>5} {'regime':>22} {'eps_OWA':>8} | {'Area_5sig%':>10} {'Area_3sig%':>10} {'max_SNR':>8} | {'vs_0.12':>8}")

    scenarios = [
        ("W20 Realistic", EPS_OWA_W20_REALISTIC),
        ("W21 1D Bank (a=0.90)", None),
        ("W21 1D Bank (a=0.95)", None),
        ("W21 2D Bank (a=0.95)", None),
        ("W21 2D Bank (a=0.98)", None),
        ("W21 Idealized Ceiling", EPS_OWA_IDEAL),
    ]

    for mod in ["III", "IIb"]:
        etd_map = {r["a"]: r["eps_bank_eff"] for r in w21["spin_sweep_ETD"][mod]}
        hs_map = {r["a"]: r["eps_2d_eff"] for r in hs_2d if r["model"] == mod}
        base_area = None
        for label, eps_fixed in scenarios:
            if eps_fixed is not None:
                eps = eps_fixed
                a_rep = 0.90
            elif label == "W21 1D Bank (a=0.90)":
                eps = etd_map[0.90]
                a_rep = 0.90
            elif label == "W21 1D Bank (a=0.95)":
                eps = etd_map[0.95]
                a_rep = 0.95
            elif label == "W21 2D Bank (a=0.95)":
                eps = hs_map[0.95]
                a_rep = 0.95
            elif label == "W21 2D Bank (a=0.98)":
                eps = hs_map[0.98]
                a_rep = 0.98
            f5, f3, mx = compute_2d_discoverable_area(eps, model=mod, a_rep=a_rep, rho_0_network=18.0)
            if base_area is None:
                base_area = f5
            ratio = (f5 / base_area) if base_area > 0 else np.inf
            area_table.append({
                "model": mod, "regime": label, "a_rep": a_rep, "eps_OWA": eps,
                "area_5sigma_pct": 100.0 * f5, "area_3sigma_pct": 100.0 * f3,
                "max_snr": mx, "gain_vs_w20": ratio,
            })
            print(
                f"{mod:>5} {label:>22} {eps:8.3f} | {100*f5:9.1f}% {100*f3:9.1f}% {mx:8.2f} | {ratio:7.2f}x"
            )

    out = {"high_spin_2d_bank": hs_2d, "discoverable_area": area_table}
    with open("wave21_area_results.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print("\nSaved wave21_area_results.json.")


if __name__ == "__main__":
    main()
