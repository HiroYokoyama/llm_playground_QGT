"""
Wave 18 Agent 7: Full Pipeline Orchestrator
2+1D Gravitational s=-2 Ringdown & Echo Waveform Mismatch for Rotating F5^PF
in ET-D, CE, and LISA.
Pure local Python (numpy/scipy only).
"""

import json
import numpy as np
from qnm_and_waveforms import (
    KERR_QNM_220,
    M_SUN_SI,
    M_PLANCK_SI,
    T_SUN_S,
    kerr_horizon_params,
    f5_qnm_shifts,
    solve_2p1d_ringdown,
    analytic_qnm_waveform,
    echo_delay_time,
    generate_owa_echo_waveform,
)
from detector_mismatch import (
    compute_mismatch_and_snr_crit,
    compute_pure_qnm_analytic_mismatch,
)

SPINS = [0.00, 0.70, 0.90, 0.99]
R0_LIST = [0.1, 0.3, 1.0]
ET_CE_MASSES = [10.0, 30.0, 60.0, 100.0, 300.0, 1000.0]
LISA_MASSES = [1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8]


def ringdown_freq_hz(wR_dimless, M_solar):
    return wR_dimless / (2.0 * np.pi * M_solar * T_SUN_S)


def main():
    results = {}

    # 1. Verify 2+1D time-domain solver (s=-2, l=2, m=2) on Kerr & F5^PF (98% l_max)
    print("=" * 90)
    print("1. 2+1D (t, r_*, theta) TIME-DOMAIN SOLVER VERIFICATION (n_r=220, n_th=24)")
    print("=" * 90)
    t_verify = np.linspace(-10.0, 200.0, 4201)
    td_checks = []
    for a in SPINS:
        wR_k, wI_k = KERR_QNM_220[a]
        sh = f5_qnm_shifts(a, 0.98)
        wR_f = wR_k * (1.0 + sh["d_re_frac"])
        wI_f = wI_k * (1.0 + sh["d_im_frac"])
        _, ik = solve_2p1d_ringdown(wR_k, wI_k, a, t_verify, n_r=220, n_th=24)
        _, if5 = solve_2p1d_ringdown(wR_f, wI_f, a, t_verify, n_r=220, n_th=24)
        rec = {
            "a": a,
            "l_over_M": sh["l_over_M"],
            "wR_k": wR_k, "wI_k": wI_k,
            "wR_k_2p1d": ik["wR_fit"], "wI_k_2p1d": ik["wI_fit"],
            "wR_f5": wR_f, "wI_f5": wI_f,
            "wR_f5_2p1d": if5["wR_fit"], "wI_f5_2p1d": if5["wI_fit"],
            "d_re_pct": 100.0 * sh["d_re_frac"],
            "d_im_pct": 100.0 * sh["d_im_frac"],
            "d_kap_eik_pct": 100.0 * sh["d_kap_eik_frac"],
        }
        td_checks.append(rec)
        print(f"a={a:.2f} | Kerr target=({wR_k:.5f},{wI_k:.5f}) fit=({ik['wR_fit']:.5f},{ik['wI_fit']:.5f}) "
              f"| F5(98% l_max) dRe={100*sh['d_re_frac']:+.2f}% dIm={100*sh['d_im_frac']:+.2f}% "
              f"(eik dIm={100*sh['d_kap_eik_frac']:+.2f}%)")
    results["td_checks"] = td_checks

    # 2. Pure-QNM Mismatch & SNR_crit (Absorbing Horizon, 98% l_max)
    print("\n" + "=" * 90)
    print("2. PURE-QNM MISMATCH & SNR_CRIT (Absorbing Horizon, 98% l_max)")
    print("   Benchmarks: ET-D (60 Msun), CE (60 Msun), LISA (1e6 Msun)")
    print("=" * 90)
    dt_qnm = 0.05
    t_qnm = np.arange(-10.0, 350.0 + 0.5 * dt_qnm, dt_qnm)
    pure_qnm_table = []
    hdr = f"{'a':>5} {'l/M':>7} {'f_K(60M)':>9} {'M_white':>10} {'M_ETD':>10} {'SNR_ETD':>8} {'M_CE':>10} {'SNR_CE':>8} {'M_LISA':>10} {'SNR_LISA':>8}"
    print(hdr)
    for a in SPINS:
        wR_k, wI_k = KERR_QNM_220[a]
        sh = f5_qnm_shifts(a, 0.98)
        wR_f = wR_k * (1.0 + sh["d_re_frac"])
        wI_f = wI_k * (1.0 + sh["d_im_frac"])

        h_k = analytic_qnm_waveform(wR_k, wI_k, t_qnm)
        h_f = analytic_qnm_waveform(wR_f, wI_f, t_qnm)

        M_white = compute_pure_qnm_analytic_mismatch(wR_k, wI_k, wR_f, wI_f)
        res_et = compute_mismatch_and_snr_crit(h_f, h_k, dt_qnm, 60.0, "ET-D")
        res_ce = compute_mismatch_and_snr_crit(h_f, h_k, dt_qnm, 60.0, "CE")
        res_li = compute_mismatch_and_snr_crit(h_f, h_k, dt_qnm, 1.0e6, "LISA")
        f_k60 = ringdown_freq_hz(wR_k, 60.0)
        f_k1e6 = ringdown_freq_hz(wR_k, 1.0e6)

        row = {
            "a": a,
            "l_over_M": sh["l_over_M"],
            "d_re_pct": 100.0 * sh["d_re_frac"],
            "d_im_pct": 100.0 * sh["d_im_frac"],
            "f_kerr_60Msun_Hz": f_k60,
            "f_kerr_1e6Msun_mHz": f_k1e6 * 1e3,
            "M_white_dt0": M_white,
            "ET-D": res_et,
            "CE": res_ce,
            "LISA": res_li,
        }
        pure_qnm_table.append(row)
        print(f"{a:5.2f} {sh['l_over_M']:7.4f} {f_k60:8.1f}H {M_white:10.4e} "
              f"{res_et['mismatch']:10.4e} {res_et['snr_crit']:8.2f} "
              f"{res_ce['mismatch']:10.4e} {res_ce['snr_crit']:8.2f} "
              f"{res_li['mismatch']:10.4e} {res_li['snr_crit']:8.2f}")
    results["pure_qnm_98lmax"] = pure_qnm_table

    # 3. Planckian Pure-QNM Suppression (l = l_P)
    print("\n" + "=" * 90)
    print("3. PLANCKIAN PURE-QNM SUPPRESSION (l = l_P, linear p=1 & quadratic p=2 scaling)")
    print("=" * 90)
    planck_qnm = []
    for label, M_sol in [("ET-D/CE (60 Msun)", 60.0), ("LISA (1e6 Msun)", 1.0e6)]:
        eps_p = M_PLANCK_SI / (M_sol * M_SUN_SI)
        # Quadratic metric shift (Delta ~ l^2) gives d_omega/omega ~ (l_P/M)^2 = eps_p^2
        # Linear shift (if any) gives d_omega/omega ~ (l_P/M) = eps_p
        M_lin = eps_p**2          # M ~ (d_omega/omega)^2
        M_quad = eps_p**4
        snr_lin = np.sqrt(25.0 / (2.0 * M_lin))
        snr_quad = np.sqrt(25.0 / (2.0 * M_quad))
        rec = {
            "label": label,
            "M_solar": M_sol,
            "l_P_over_M": eps_p,
            "M_linear_scaling": M_lin,
            "SNR_crit_linear": snr_lin,
            "M_quadratic_scaling": M_quad,
            "SNR_crit_quadratic": snr_quad,
            "log10_SNR_crit_quad": float(4.0 * (-np.log10(eps_p)) / 2.0 + np.log10(np.sqrt(12.5))),
            "log10_SNR_crit_lin": float(2.0 * (-np.log10(eps_p)) / 2.0 + np.log10(np.sqrt(12.5))),
        }
        planck_qnm.append(rec)
        print(f"{label:20s} | l_P/M={eps_p:.3e} | "
              f"Linear O(l/M): M~10^{2*np.log10(eps_p):.1f}, SNR_crit~10^{rec['log10_SNR_crit_lin']:.1f} | "
              f"Quadratic O(l^2/M^2): M~10^{4*np.log10(eps_p):.1f}, SNR_crit~10^{rec['log10_SNR_crit_quad']:.1f}")
    results["planck_qnm"] = planck_qnm

    # 4. OWA Boltzmann Reflective Membrane Echo Waveforms & Mismatch
    #    (a) Macroscopic cavity: l/M = 0.05 (dt_echo = 9.0 M at a=0.99, Wave 17 benchmark)
    print("\n" + "=" * 90)
    print("4A. OWA ECHO MISMATCH & SNR_CRIT — MACROSCOPIC CAVITY (l/M=0.05, dt_echo=9.0M @ a=0.99)")
    print("=" * 90)
    dt_e = 0.1
    t_echo = np.arange(-10.0, 450.0 + 0.5 * dt_e, dt_e)
    owa_macro_table = []
    print(f"{'a':>5} {'R0':>4} {'Boltz':>7} {'dt_ec':>6} {'M_ETD':>10} {'SNR_ETD':>9} {'M_CE':>10} {'SNR_CE':>9} {'M_LISA':>10} {'SNR_LISA':>9} {'N_ec':>5}")
    for a in SPINS:
        wR_k, wI_k = KERR_QNM_220[a]
        h_k = analytic_qnm_waveform(wR_k, wI_k, t_echo)
        dt_ec = echo_delay_time(a, l_over_M=0.05, use_planck=False)
        for R0 in R0_LIST:
            h_owa, info = generate_owa_echo_waveform(t_echo, a, R0, dt_ec, n_echoes_cap=8)
            res_et = compute_mismatch_and_snr_crit(h_owa, h_k, dt_e, 60.0, "ET-D")
            res_ce = compute_mismatch_and_snr_crit(h_owa, h_k, dt_e, 60.0, "CE")
            res_li = compute_mismatch_and_snr_crit(h_owa, h_k, dt_e, 1.0e6, "LISA")
            row = {
                "a": a, "R0": R0,
                "boltz_at_qnm": info["boltz_at_qnm"],
                "eff_R_at_qnm": info["eff_R_at_qnm"],
                "dt_echo_M": dt_ec,
                "n_echoes": info["n_echoes"],
                "max_abs_R_loop": info["max_abs_R_loop"],
                "ET-D": res_et, "CE": res_ce, "LISA": res_li,
            }
            owa_macro_table.append(row)
            print(f"{a:5.2f} {R0:4.1f} {info['boltz_at_qnm']:7.4f} {dt_ec:6.2f} "
                  f"{res_et['mismatch']:10.4e} {res_et['snr_crit']:9.2f} "
                  f"{res_ce['mismatch']:10.4e} {res_ce['snr_crit']:9.2f} "
                  f"{res_li['mismatch']:10.4e} {res_li['snr_crit']:9.2f} {info['n_echoes']:5d}")
    results["owa_echo_macro_l005"] = owa_macro_table

    #    (b) Planckian OWA cavity: l = l_P (dt_echo = kappa^-1 * ln(M/M_P), first 3 echoes)
    print("\n" + "=" * 90)
    print("4B. OWA ECHO MISMATCH & SNR_CRIT — PLANCKIAN MEMBRANE (l = l_P, first 3 echoes)")
    print("=" * 90)
    owa_planck_table = []
    print(f"{'a':>5} {'R0':>4} {'dt_60M':>8} {'dt_1e6M':>8} {'M_ETD':>10} {'SNR_ETD':>9} {'M_CE':>10} {'SNR_CE':>9} {'M_LISA':>10} {'SNR_LISA':>9}")
    for a in SPINS:
        wR_k, wI_k = KERR_QNM_220[a]
        dt_p60 = echo_delay_time(a, use_planck=True, M_solar=60.0)
        dt_p1e6 = echo_delay_time(a, use_planck=True, M_solar=1.0e6)
        # Use a time window long enough for 3 clean echoes without overlap
        dt_step = 0.25
        t_end_60 = 3.3 * dt_p60 + 200.0
        t_end_1e6 = 3.3 * dt_p1e6 + 200.0
        t_p60 = np.arange(-10.0, t_end_60, dt_step)
        t_p1e6 = np.arange(-10.0, t_end_1e6, dt_step)
        h_k60 = analytic_qnm_waveform(wR_k, wI_k, t_p60)
        h_k1e6 = analytic_qnm_waveform(wR_k, wI_k, t_p1e6)
        for R0 in R0_LIST:
            h_o60, info60 = generate_owa_echo_waveform(t_p60, a, R0, dt_p60, n_echoes_cap=3)
            h_o1e6, info1e6 = generate_owa_echo_waveform(t_p1e6, a, R0, dt_p1e6, n_echoes_cap=3)
            res_et = compute_mismatch_and_snr_crit(h_o60, h_k60, dt_step, 60.0, "ET-D")
            res_ce = compute_mismatch_and_snr_crit(h_o60, h_k60, dt_step, 60.0, "CE")
            res_li = compute_mismatch_and_snr_crit(h_o1e6, h_k1e6, dt_step, 1.0e6, "LISA")
            row = {
                "a": a, "R0": R0,
                "boltz_at_qnm": info60["boltz_at_qnm"],
                "dt_echo_60Msun_M": dt_p60,
                "dt_echo_60Msun_s": dt_p60 * 60.0 * T_SUN_S,
                "dt_echo_1e6Msun_M": dt_p1e6,
                "dt_echo_1e6Msun_s": dt_p1e6 * 1.0e6 * T_SUN_S,
                "ET-D": res_et, "CE": res_ce, "LISA": res_li,
            }
            owa_planck_table.append(row)
            print(f"{a:5.2f} {R0:4.1f} {dt_p60:7.1f}M {dt_p1e6:7.1f}M "
                  f"{res_et['mismatch']:10.4e} {res_et['snr_crit']:9.2f} "
                  f"{res_ce['mismatch']:10.4e} {res_ce['snr_crit']:9.2f} "
                  f"{res_li['mismatch']:10.4e} {res_li['snr_crit']:9.2f}")
    results["owa_echo_planck"] = owa_planck_table

    # 5. Mass-Range Detectability Sweep at a = 0.99
    print("\n" + "=" * 90)
    print("5. MASS-RANGE DETECTABILITY SWEEP AT a = 0.99 (Pure QNM 98% l_max vs OWA Echo l=0.05)")
    print("=" * 90)
    a_sw = 0.99
    wR_k, wI_k = KERR_QNM_220[a_sw]
    sh99 = f5_qnm_shifts(a_sw, 0.98)
    wR_f, wI_f = wR_k * (1.0 + sh99["d_re_frac"]), wI_k * (1.0 + sh99["d_im_frac"])

    dt_sw = 0.1
    t_sw = np.arange(-10.0, 450.0 + 0.5 * dt_sw, dt_sw)
    h_k_sw = analytic_qnm_waveform(wR_k, wI_k, t_sw)
    h_f_sw = analytic_qnm_waveform(wR_f, wI_f, t_sw)
    dt_ec99 = echo_delay_time(a_sw, l_over_M=0.05, use_planck=False)
    h_e03, _ = generate_owa_echo_waveform(t_sw, a_sw, 0.3, dt_ec99, n_echoes_cap=8)
    h_e10, _ = generate_owa_echo_waveform(t_sw, a_sw, 1.0, dt_ec99, n_echoes_cap=8)

    mass_sweep = {"ET-D": [], "CE": [], "LISA": []}
    for det, masses in [("ET-D", ET_CE_MASSES), ("CE", ET_CE_MASSES), ("LISA", LISA_MASSES)]:
        print(f"\n--- {det} (a=0.99) ---")
        print(f"{'M [Msun]':>10} {'f_K [Hz]':>10} {'SNR_QNM':>10} {'SNR_Ec(0.3)':>12} {'SNR_Ec(1.0)':>12} {'Status':>12}")
        for M_sol in masses:
            fk = ringdown_freq_hz(wR_k, M_sol)
            rq = compute_mismatch_and_snr_crit(h_f_sw, h_k_sw, dt_sw, M_sol, det)
            re03 = compute_mismatch_and_snr_crit(h_e03, h_k_sw, dt_sw, M_sol, det)
            re10 = compute_mismatch_and_snr_crit(h_e10, h_k_sw, dt_sw, M_sol, det)
            status = "IN-BAND" if rq["in_band"] else "OUT-OF-BAND"
            rec = {
                "M_solar": M_sol, "f_kerr_Hz": fk,
                "qnm_98lmax": rq, "echo_R0_0.3": re03, "echo_R0_1.0": re10,
                "status": status,
            }
            mass_sweep[det].append(rec)
            print(f"{M_sol:10.1e} {fk:10.4g} {rq['snr_crit']:10.2f} {re03['snr_crit']:12.2f} {re10['snr_crit']:12.2f} {status:>12}")
    results["mass_sweep_a099"] = mass_sweep

    # Save JSON
    out_path = "/working_dir/c_311a99e698ebea4c/wave18_results.json"
    with open(out_path, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nSaved full numerical results to {out_path}")


if __name__ == "__main__":
    main()
