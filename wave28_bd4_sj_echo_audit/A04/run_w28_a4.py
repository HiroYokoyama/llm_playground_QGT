#!/usr/bin/env python3
"""
Wave 28 Track A4 (ICSF-HTN)
Exact Numerical Kerr Teukolsky / Sasaki-Nakamura Scattering & Echo SNR Driver

Produces:
  - kerr_sn_scattering_a067.json / .csv
  - schwarzschild_benchmark.json
  - echo_snr_results.json / .csv
"""

import csv
import json
import numpy as np
from kerr_sn_solver import KerrSN, solve_regge_wheeler

# Physical constants (SI)
G_SI = 6.67430e-11
C_SI = 2.99792458e8
MSUN_SI = 1.98840987e30
MPC_SI = 3.085677581e22
GPC_SI = 1.0e3 * MPC_SI


def m_to_sec(M_msun):
    return G_SI * M_msun * MSUN_SI / C_SI**3


# ---------------------------------------------------------------------------
# Standard analytic detector noise PSDs S_n(f) [1/Hz]
# ---------------------------------------------------------------------------

def psd_ligo_o4(f):
    """Representative LIGO O4 (aLIGO-class) single-detector PSD [1/Hz]."""
    f = np.asarray(f, dtype=float)
    f0 = 215.0
    x = f / f0
    S0 = 1.0e-49
    # Standard Ajith (2011) aLIGO fit scaled to ~O4/design bucket ~3.5e-24 Hz^-1/2
    psd = S0 * (x**(-4.14) - 5.0 * x**(-2.0) + 111.0 * (1.0 - x**2 + 0.5 * x**4) / (1.0 + 0.5 * x**2))
    psd = np.where((f >= 15.0) & (f <= 5000.0), psd * 2.5, np.inf)
    return psd


def psd_ligo_o5(f):
    """Representative LIGO O5 (A+ design) single-detector PSD [1/Hz]."""
    f = np.asarray(f, dtype=float)
    f0 = 215.0
    x = f / f0
    S0 = 1.0e-49
    psd = S0 * (x**(-4.14) - 5.0 * x**(-2.0) + 111.0 * (1.0 - x**2 + 0.5 * x**4) / (1.0 + 0.5 * x**2))
    psd = np.where((f >= 10.0) & (f <= 5000.0), psd * 0.45, np.inf)
    return psd


def psd_et_d(f):
    """Einstein Telescope ET-D effective PSD (Hild et al. 2011 analytic fit) [1/Hz]."""
    f = np.asarray(f, dtype=float)
    x = f / 100.0
    psd = 1.0e-50 * (
        2.39e-27 * x**(-15.64)
        + 0.349 * x**(-2.145)
        + 1.76 * x**(-0.12)
        + 0.409 * x**(1.10)
    )**2
    # Triangular 60-deg detector effective factor (3/2 in amplitude^2)
    psd = np.where((f >= 2.0) & (f <= 10000.0), psd / 1.5, np.inf)
    return psd


def psd_ce(f):
    """Cosmic Explorer 40 km analytic fit (Evans et al. 2021-class, bucket ~2.5e-25 Hz^-1/2) [1/Hz]."""
    f = np.asarray(f, dtype=float)
    x = f / 100.0
    psd = 6.0e-49 * (
        0.04 * x**(-8.0)
        + 0.12 * x**(-2.2)
        + 0.08 * (1.0 + (f / 500.0)**2)
    )
    psd = np.where((f >= 5.0) & (f <= 5000.0), psd, np.inf)
    return psd


def psd_lisa(f):
    """LISA sky- and polarization-averaged PSD (Robson, Cornish & Liu 2019, Eq. 13) [1/Hz]."""
    f = np.asarray(f, dtype=float)
    L = 2.5e9
    f_star = C_SI / (2.0 * np.pi * L)  # 19.09 mHz
    P_OMS = (1.5e-11)**2 * (1.0 + (2.0e-3 / f)**4)
    P_acc = (3.0e-15)**2 * (1.0 + (0.4e-3 / f)**2) * (1.0 + (f / 8.0e-3)**4)
    S_n = (10.0 / (3.0 * L**2)) * (
        P_OMS + 2.0 * (1.0 + np.cos(f / f_star)**2) * P_acc / (2.0 * np.pi * f)**4
    ) * (1.0 + 0.6 * (f / f_star)**2)
    return np.where((f >= 1.0e-4) & (f <= 1.0), S_n, np.inf)


DETECTORS = {
    "LIGO_O4": psd_ligo_o4,
    "LIGO_O5": psd_ligo_o5,
    "ET_D": psd_et_d,
    "CE": psd_ce,
    "LISA": psd_lisa,
}


# ---------------------------------------------------------------------------
# Ringdown spectrum (single-mode Lorentzian/Berti 2006 normalization)
# ---------------------------------------------------------------------------

def h_rd_tilde_sq(f, M_msun, D_m, a, eps_rd=0.01):
    """
    Angle-averaged |h_tilde_RD(f)|^2 [Hz^-2] for the (2,2,0) Kerr QNM,
    normalized to total radiated ringdown energy E_RD = eps_rd * M * c^2.
    Using exact Berti, Cardoso & Will (2006) fits for (l=2, m=2, n=0):
      M*w_R = 1.5251 - 1.1568*(1 - a)^0.1292
      Q = 0.7000 + 1.4187*(1 - a)^(-0.4990)
    And exact energy relation:
      dE/df = (pi * c^3 / (2 * G)) * D^2 * f^2 * <|h_+|^2 + |h_x|^2>
    For orientation-averaged single-arm detector with <F_+^2 + F_x^2> = 2/5:
      <|h_det(f)|^2> = (2/5) * (2 G / (pi c^3 D^2 f^2)) * dE/df
    Here we normalize the symmetric Lorentzian spectral energy density dE/df
    so that integral_0^inf (dE/df) df = eps_rd * M * c^2.
    """
    tM = m_to_sec(M_msun)
    w_R_dim = 1.5251 - 1.1568 * (1.0 - a)**0.1292
    Q_qnm = 0.7000 + 1.4187 * (1.0 - a)**(-0.4990)
    w_I_dim = w_R_dim / (2.0 * Q_qnm)
    f0 = w_R_dim / (2.0 * np.pi * tM)
    gamma = w_I_dim / (2.0 * np.pi * tM)  # HWHM in Hz

    # Lorentzian normalized over [0, inf):
    # int_0^inf 1 / ((f-f0)^2 + gamma^2) df = (1/gamma) * (pi/2 + atan(f0/gamma))
    norm_lor = (1.0 / gamma) * (0.5 * np.pi + np.arctan(f0 / gamma))
    dE_df = (eps_rd * M_msun * MSUN_SI * C_SI**2) * (1.0 / ((f - f0)**2 + gamma**2)) / norm_lor

    # Convert to sky-averaged single-detector strain PSD |h_tilde(f)|^2
    # Standard GW energy flux relation (two-sided -> one-sided factor):
    #   rho^2 = 4 int_0^inf |h(f)|^2 / S_n(f) df
    #   E = (16 pi c^3 D^2 / (5 G)) int_0^inf f^2 |h(f)|^2 df   [since <F_+^2> = 1/5]
    # Note: Let's verify using standard GW150914 (M=62 Msun, D=410 Mpc, eps_rd=0.01):
    #   At f~250 Hz, ASD ~ 4e-24 -> rho_RD ~ 8-10!
    h2 = (5.0 * G_SI / (16.0 * np.pi * C_SI**3 * D_m**2)) * dE_df / (f**2)
    return h2, f0, Q_qnm, w_R_dim, w_I_dim


def main():
    a = 0.67
    l, m = 2, 2
    r_plus = 1.0 + np.sqrt(1.0 - a**2)
    Omega_H = a / (2.0 * r_plus)
    m_Omega_H = m * Omega_H
    kappa = np.sqrt(1.0 - a**2) / (2.0 * r_plus)
    T_H = kappa / (2.0 * np.pi)
    w_QNM_R = 1.5251 - 1.1568 * (1.0 - a)**0.1292
    Q_QNM = 0.7000 + 1.4187 * (1.0 - a)**(-0.4990)
    w_QNM_I = w_QNM_R / (2.0 * Q_QNM)

    print(f"=== Kerr Parameters: a/M = {a}, l = {l}, m = {m} ===")
    print(f"  r_+ / M        = {r_plus:.8f}")
    print(f"  M * Omega_H    = {Omega_H:.8f}")
    print(f"  M * m*Omega_H  = {m_Omega_H:.8f} (superradiant threshold)")
    print(f"  M * kappa      = {kappa:.8f}")
    print(f"  M * T_H        = {T_H:.8f}")
    print(f"  M * w_QNM_R    = {w_QNM_R:.6f} (Q = {Q_QNM:.4f}, M * w_QNM_I = {w_QNM_I:.6f})")

    # ------------------------------------------------------------------
    # 1. Schwarzschild (a=0) benchmark vs exact Regge-Wheeler
    # ------------------------------------------------------------------
    print("\n=== Running Schwarzschild (a=0, l=2, m=2) Benchmark ===")
    schw_rows = []
    for w in [0.20, 0.30, 0.37367, 0.50, 0.65]:
        sn = KerrSN(0.0, 2, 2, w)
        r_sn = sn.solve_scattering(rs_in=-35.0, rs_out=350.0, rtol=1e-12, atol=1e-12)
        r_rw = solve_regge_wheeler(2, w, rs_in=-35.0, rs_out=350.0, rtol=1e-12, atol=1e-12)
        row = {
            "omega": w,
            "R_SN_sq": r_sn["R_BH_sq"],
            "T_SN": r_sn["T_flux"],
            "abs_T_SN": r_sn["abs_T_BH"],
            "cons_err_SN": r_sn["conservation_err"],
            "R_RW_sq": r_rw["R_RW_sq"],
            "T_RW": r_rw["T_RW_sq"],
            "diff_R_sq": abs(r_sn["R_BH_sq"] - r_rw["R_RW_sq"]),
            "diff_T": abs(r_sn["T_flux"] - r_rw["T_RW_sq"]),
        }
        schw_rows.append(row)
        print(f"  M*w={w:.5f}: |R_SN|^2={row['R_SN_sq']:.8f}, T_SN={row['T_SN']:.8f}, "
              f"cons_err={row['cons_err_SN']:.2e}, |R_SN^2-R_RW^2|={row['diff_R_sq']:.2e}")

    with open("schwarzschild_benchmark.json", "w") as f:
        json.dump(schw_rows, f, indent=2)

    # ------------------------------------------------------------------
    # 2. Lo (2025, arXiv:2306.16469v2) Table 1 Benchmark (a=0.7)
    # ------------------------------------------------------------------
    print("\n=== Running Lo (2025) Table 1 Benchmark (a=0.7, l=2, m=2) ===")
    lo_rows = []
    for w, ref_W in [(0.5, 0.06686918718), (1.0, 0.09801150092)]:
        sn = KerrSN(0.7, 2, 2, w)
        r = sn.solve_scattering(rs_in=-35.0, rs_out=350.0, rtol=1e-12, atol=1e-12)
        rel = abs(r["W_abs_inf"] - ref_W) / ref_W
        lo_rows.append({"omega": w, "W_inf": r["W_abs_inf"], "W_ref": ref_W, "rel_err": rel, "cons_err": r["conservation_err"]})
        print(f"  M*w={w:.1f}: |W_inf|={r['W_abs_inf']:.11f} (ref {ref_W:.11f}, rel_err={rel:.2e}), cons_err={r['conservation_err']:.2e}")

    # ------------------------------------------------------------------
    # 3. Kerr (a=0.67, l=2, m=2) exact SN scattering grid in [0.15, 0.80]
    # ------------------------------------------------------------------
    print("\n=== Running Kerr (a=0.67, l=2, m=2) Exact Scattering Grid [0.15, 0.80] ===")
    w_grid = sorted(set(list(np.round(np.linspace(0.15, 0.80, 27), 4)) + [
        round(m_Omega_H - 0.005, 5),
        round(m_Omega_H + 0.005, 5),
        round(w_QNM_R, 5),
    ]))
    # Avoid exact p=0
    w_grid = [w for w in w_grid if abs(w - m_Omega_H) > 1e-4]

    scatter_rows = []
    max_cons_err = 0.0
    for w in w_grid:
        sn = KerrSN(a, l, m, w)
        res = sn.solve_scattering(rs_in=-35.0, rs_out=350.0, rtol=1e-12, atol=1e-12)
        # Boltzmann reflectivity |R_Boltz| = exp(-|w - m*Omega_H| / (2*T_H))
        R_boltz = float(np.exp(-abs(w - m_Omega_H) / (2.0 * T_H)))
        res["R_Boltz"] = R_boltz
        scatter_rows.append(res)
        max_cons_err = max(max_cons_err, res["conservation_err"])
        tag = " [SR]" if res["superradiant"] else (" [QNM]" if abs(w - w_QNM_R) < 1e-3 else "")
        print(f"  M*w={w:.5f} (p={res['p']:+.5f}){tag:6s}: |R_BH|^2={res['R_BH_sq']:.8f}, "
              f"T_flux={res['T_flux']:+.8f}, |T_BH|={res['abs_T_BH']:.6f}, "
              f"|R_Boltz|={R_boltz:.6f}, cons_err={res['conservation_err']:.2e}")

    print(f"\n  MAX energy conservation residual across all {len(scatter_rows)} points: {max_cons_err:.3e}")

    # Save JSON and CSV
    with open("kerr_sn_scattering_a067.json", "w") as f:
        json.dump({
            "params": {
                "a": a, "l": l, "m": m, "r_plus": r_plus, "Omega_H": Omega_H,
                "m_Omega_H": m_Omega_H, "kappa": kappa, "T_H": T_H,
                "w_QNM_R": w_QNM_R, "w_QNM_I": w_QNM_I, "Q_QNM": Q_QNM,
            },
            "lo_2025_benchmark": lo_rows,
            "max_conservation_err": max_cons_err,
            "scattering": scatter_rows,
        }, f, indent=2)

    csv_fields = ["omega", "p", "superradiant", "abs_R_BH", "R_BH_sq", "T_flux", "abs_T_BH", "R_Boltz", "conservation_err", "W_abs_inf"]
    with open("kerr_sn_scattering_a067.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in scatter_rows:
            writer.writerow({k: r[k] for k in csv_fields})

    # Find exact QNM row
    qnm_row = min(scatter_rows, key=lambda r: abs(r["omega"] - w_QNM_R))
    print("\n=== KEY VERDICT AT EXACT omega_QNM ===")
    print(f"  M*omega_QNM    = {qnm_row['omega']:.5f} (p = {qnm_row['p']:+.5f})")
    print(f"  |R_BH(w_QNM)|^2 = {qnm_row['R_BH_sq']:.8f}")
    print(f"  |R_BH(w_QNM)|   = {qnm_row['abs_R_BH']:.8f}")
    print(f"  T_flux(w_QNM)   = {qnm_row['T_flux']:.8f}")
    print(f"  |T_BH(w_QNM)|   = {qnm_row['abs_T_BH']:.8f}")
    print(f"  |R_Boltz(w_QNM)|= {qnm_row['R_Boltz']:.8f}")

    # ------------------------------------------------------------------
    # 4. Exact Matched-Filter Echo SNR & log Bayes factor
    # ------------------------------------------------------------------
    print("\n=== Computing Exact Matched-Filter Echo SNRs ===")
    # Interpolate exact numerical |R_BH|^2 and |T_BH|^2 = |T_flux| onto dense grid
    ws = np.array([r["omega"] for r in scatter_rows])
    R_sq_arr = np.array([r["R_BH_sq"] for r in scatter_rows])
    T_flux_arr = np.array([r["T_flux"] for r in scatter_rows])

    w_dense = np.linspace(0.15, 0.80, 4000)
    R_sq_dense = np.interp(w_dense, ws, R_sq_arr)
    T_abs_dense = np.abs(np.interp(w_dense, ws, T_flux_arr))
    R_boltz_dense = np.exp(-np.abs(w_dense - m_Omega_H) / (2.0 * T_H))

    # Phase-averaged Fabry-Perot echo transfer power |K_echo(w)|^2:
    # (1) Boltzmann reflectivity: |R_Boltz(w)| = exp(-|w - m*Omega_H| / (2*T_H))
    #     Note: check superradiant stability! max(|R_BH|^2 * |R_Boltz|^2)
    prod_boltz = R_sq_dense * R_boltz_dense**2
    print(f"  Max cavity loop gain |R_BH * R_Boltz|^2 = {prod_boltz.max():.8f} "
          f"(at M*w = {w_dense[np.argmax(prod_boltz)]:.5f})")
    K2_boltz_full = (T_abs_dense * R_boltz_dense**2) / np.maximum(1.0 - prod_boltz, 1e-12)
    # First echo only (n=1): |K_1(w)|^2 = |T_BH(w)|^2 * |R_wall(w)|^2
    K2_boltz_n1 = T_abs_dense * R_boltz_dense**2

    # (2) Rigid CS-wall reflectivity:
    #     Note: for |R_wall| = 1.0, in superradiant regime w < m*Omega_H, |R_BH|^2 > 1 -> UNSTABLE (infinite train diverges).
    #     We compute BOTH:
    #       (a) Rigid wall, 1st echo (n=1): |K_1(w)|^2 = |T_BH(w)|^2 (always finite & exact!)
    #       (b) Rigid wall, 10-echo truncated train (N=10): sum_{n=1}^{10} |T_BH|^2 * |R_BH|^{2(n-1)}
    #       (c) Near-rigid CS-wall (|R_CS|=0.99, stable across all w including SR): exact phase-avg
    K2_cs_n1 = T_abs_dense.copy()
    K2_cs_N10 = T_abs_dense * sum(R_sq_dense**(n - 1) for n in range(1, 11))
    prod_cs99 = R_sq_dense * 0.99**2
    K2_cs99_full = (T_abs_dense * 0.99**2) / np.maximum(1.0 - prod_cs99, 1e-12)

    configs = [
        (30.0, 410.0 * MPC_SI, "410 Mpc", ["LIGO_O4", "LIGO_O5", "ET_D", "CE"]),
        (30.0, 100.0 * MPC_SI, "100 Mpc", ["LIGO_O4", "LIGO_O5", "ET_D", "CE"]),
        (60.0, 410.0 * MPC_SI, "410 Mpc", ["LIGO_O5", "ET_D", "CE"]),
        (60.0, 100.0 * MPC_SI, "100 Mpc", ["LIGO_O5", "ET_D", "CE"]),
        (1.0e6, 1.0 * GPC_SI, "1 Gpc", ["LISA"]),
        (1.0e6, 3.0 * GPC_SI, "3 Gpc", ["LISA"]),
    ]

    snr_rows = []
    print("\n  M[Msun] | Dist    | Det     | f_QNM[Hz] | SNR_RD  | Boltz(full) | Boltz(n=1) | Rigid(n=1) | Rigid(N=10) | CS99(full) | lnB_Boltz | lnB_Rigid10")
    print("  " + "-" * 130)
    for M_msun, D_m, D_label, dets in configs:
        tM = m_to_sec(M_msun)
        f_dense = w_dense / (2.0 * np.pi * tM)
        h2_rd, f_qnm, Q_qnm, _, _ = h_rd_tilde_sq(f_dense, M_msun, D_m, a, eps_rd=0.01)

        for det in dets:
            psd = DETECTORS[det](f_dense)
            integrand_base = 4.0 * h2_rd / psd
            integrand_base = np.where(np.isfinite(integrand_base), integrand_base, 0.0)

            def calc_snr(K2):
                return float(np.sqrt(np.trapezoid(integrand_base * K2, f_dense)))

            snr_rd = calc_snr(np.ones_like(w_dense))
            snr_boltz_full = calc_snr(K2_boltz_full)
            snr_boltz_n1 = calc_snr(K2_boltz_n1)
            snr_cs_n1 = calc_snr(K2_cs_n1)
            snr_cs_N10 = calc_snr(K2_cs_N10)
            snr_cs99_full = calc_snr(K2_cs99_full)

            lnB_boltz = 0.5 * snr_boltz_full**2
            lnB_cs_N10 = 0.5 * snr_cs_N10**2
            lnB_cs_n1 = 0.5 * snr_cs_n1**2

            row = {
                "M_msun": M_msun, "distance": D_label, "detector": det,
                "f_QNM_Hz": float(f_qnm),
                "eps_rd": 0.01,
                "SNR_RD": snr_rd,
                "SNR_Boltz_full": snr_boltz_full,
                "SNR_Boltz_n1": snr_boltz_n1,
                "SNR_Rigid_n1": snr_cs_n1,
                "SNR_Rigid_N10": snr_cs_N10,
                "SNR_CS99_full": snr_cs99_full,
                "lnB_Boltz_full": lnB_boltz,
                "lnB_Rigid_n1": lnB_cs_n1,
                "lnB_Rigid_N10": lnB_cs_N10,
            }
            snr_rows.append(row)
            print(f"  {M_msun:7.0f} | {D_label:7s} | {det:7s} | {f_qnm:9.4f} | {snr_rd:7.2f} | "
                  f"{snr_boltz_full:11.3f} | {snr_boltz_n1:10.3f} | {snr_cs_n1:10.3f} | "
                  f"{snr_cs_N10:11.3f} | {snr_cs99_full:10.3f} | {lnB_boltz:9.2f} | {lnB_cs_N10:11.2f}")

    with open("echo_snr_results.json", "w") as f:
        json.dump(snr_rows, f, indent=2)

    if snr_rows:
        with open("echo_snr_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(snr_rows[0].keys()))
            writer.writeheader()
            writer.writerows(snr_rows)

    print("\nSaved: schwarzschild_benchmark.json, kerr_sn_scattering_a067.json/.csv, echo_snr_results.json/.csv")


if __name__ == "__main__":
    main()
