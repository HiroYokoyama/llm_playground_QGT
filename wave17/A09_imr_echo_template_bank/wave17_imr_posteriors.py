"""
Wave 17 Agent 9 — Step 1:
Realistic IMR Parameter-Estimation Posteriors (sigma_Mf/Mf, sigma_af)
and Exact Propagation into Echo Round-Trip Delay Uncertainty sigma_dt_IMR(M_f, a_f).

Builds directly on Wave 16 Agent 9:
  /working_dir/c_b4fea06c906e51a8/psd_and_echo_waveform.py
  /working_dir/c_b4fea06c906e51a8/semicoherent_stacking_mc.py

Pure local Python (numpy / scipy only). No network calls.
"""

import sys
import numpy as np

W16_DIR = "/working_dir/c_b4fea06c906e51a8"
if W16_DIR not in sys.path:
    sys.path.insert(0, W16_DIR)

from psd_and_echo_waveform import (
    T_SUN,
    M_SUN_SI,
    M_PLANCK_SI,
    psd_et_plus_ce,
    psd_lisa_scird,
    kerr_qnm_220,
)
from semicoherent_stacking_mc import (
    generate_etce_population,
    generate_lisa_population,
    precompute_event_echo_props,
)


# ==============================================================================
# 1. Exact Kerr Tortoise Delay & Analytic Jacobian w.r.t. (M_f, a_f, ln(ell_BH/ell_P))
# ==============================================================================

def dt_echo_exact(M_det_msun, a_f, ln_ell_ratio=0.0):
    """
    Exact Kerr membrane round-trip echo delay time [s] for membrane at
    proper distance ell_BH from the horizon, parameterized by:
        x = ln_ell_ratio = ln(ell_BH / ell_P)  in [-5, +5]

    Follows Wave 16 kerr_qnm_220 convention:
        Lambda(M, x) = ln(M / M_Pl) - x
        dt_echo = 2 * r_+(a) / sqrt(1 - a^2) * Lambda(M, x) * (G M / c^3)
    """
    a = np.clip(a_f, 0.0, 0.998)
    M_sec = M_det_msun * T_SUN
    M_kg = M_det_msun * M_SUN_SI
    Lambda = np.log(M_kg / M_PLANCK_SI) - ln_ell_ratio
    sqrt_term = np.sqrt(1.0 - a**2)
    r_plus_M = 1.0 + sqrt_term
    return 2.0 * (r_plus_M / sqrt_term) * Lambda * M_sec


def dt_echo_jacobian(M_det_msun, a_f, ln_ell_ratio=0.0):
    """
    Analytic logarithmic partial derivatives of dt_echo(M_f, a_f, x):
      - d ln(dt) / d ln(M_f) = 1 + 1 / Lambda
      - d ln(dt) / d a_f     = a_f / ((1 - a_f^2) * (1 + sqrt(1 - a_f^2)))
      - d ln(dt) / d x       = -1 / Lambda
    """
    a = np.clip(a_f, 0.0, 0.998)
    M_kg = M_det_msun * M_SUN_SI
    Lambda = np.log(M_kg / M_PLANCK_SI) - ln_ell_ratio
    sqrt_term = np.sqrt(1.0 - a**2)
    dln_dlnM = 1.0 + 1.0 / Lambda
    dln_da = a / ((1.0 - a**2) * (1.0 + sqrt_term))
    dln_dx = -1.0 / Lambda
    return dln_dlnM, dln_da, dln_dx, Lambda


# ==============================================================================
# 2. Realistic IMR Posterior Scaling vs rho_IMR (ET+CE and LISA)
# ==============================================================================

def compute_imr_snr(M_det_msun, rho_rd, observatory="ET+CE"):
    """
    Map ringdown SNR rho_RD to full inspiral-merger-ringdown SNR rho_IMR.
    Physical scaling: lower-mass BBHs accumulate more inspiral cycles in band,
    whereas heavy mergers are merger-ringdown dominated.

    Calibrated to NR/IMRPhenomXPHM + ET/CE & LISA literature:
      - ET+CE at M_det = 65 M_sun: rho_IMR / rho_RD ~ 4.5 (typical GW150914-like)
      - ET+CE at M_det = 200 M_sun: rho_IMR / rho_RD ~ 2.6
      - ET+CE at M_det = 25 M_sun: rho_IMR / rho_RD ~ 7.0
      - LISA at M_det = 1e6 M_sun: rho_IMR / rho_RD ~ 4.0
    """
    if observatory == "ET+CE":
        ratio = np.clip(4.5 * (65.0 / M_det_msun) ** 0.45, 1.5, 10.0)
    elif observatory == "LISA":
        ratio = np.clip(4.0 * (1.0e6 / M_det_msun) ** 0.35, 1.5, 8.0)
    else:
        raise ValueError(f"Unknown observatory: {observatory}")
    return rho_rd * ratio


def imr_posterior_uncertainties(rho_imr, a_f, c_M=0.40, c_a=0.70, rho_corr=0.75):
    """
    Realistic IMR parameter-estimation posterior 1-sigma uncertainties
    (sigma_Mf / Mf, sigma_af) as functions of full IMR SNR rho_IMR.

    Calibrated to GWTC-3 / ET+CE / LISA Fisher-matrix benchmarks:
      - c_M = 0.40 => at rho_IMR=40, sigma_Mf/Mf = 1.0%; at rho_IMR=200, 0.20%
      - c_a = 0.70 => at rho_IMR=40, sigma_af = 0.0175; at rho_IMR=200, 0.0035
      - rho_corr = +0.75: positive (M_f, a_f) correlation along constant f_220 contour.
    """
    # Small physical floor for systematics/waveform calibration (~0.02% in M, 0.001 in a)
    sig_lnM = np.sqrt((c_M / rho_imr) ** 2 + (2.0e-4) ** 2)
    sig_a = np.sqrt((c_a / rho_imr) ** 2 + (1.0e-3) ** 2)
    # Physical prior cap (cannot exceed uniform prior width)
    sig_lnM = np.minimum(sig_lnM, 0.25)
    sig_a = np.minimum(sig_a, 0.15)
    return sig_lnM, sig_a, np.full_like(rho_imr, rho_corr)


def propagate_delay_uncertainty(M_det_msun, a_f, sig_lnM, sig_a, rho_corr=0.0, ln_ell_ratio=0.0):
    """
    Linear-covariance propagation of (sigma_Mf/Mf, sigma_af, rho_corr) into
    fractional echo-delay uncertainty sigma_dt_IMR / dt_echo.
    """
    dln_dlnM, dln_da, _, _ = dt_echo_jacobian(M_det_msun, a_f, ln_ell_ratio)
    var_M = (dln_dlnM * sig_lnM) ** 2
    var_a = (dln_da * sig_a) ** 2
    cov_Ma = 2.0 * rho_corr * (dln_dlnM * sig_lnM) * (dln_da * sig_a)
    var_tot = np.maximum(0.0, var_M + var_a + cov_Ma)
    return np.sqrt(var_tot), np.sqrt(var_M), np.sqrt(var_a)


def summarize_catalog(obs_name, spin_model, M_det, a_f, rho_rd, corr_val=0.75):
    rho_imr = compute_imr_snr(M_det, rho_rd, observatory=obs_name)
    sig_lnM, sig_a, rho_c = imr_posterior_uncertainties(rho_imr, a_f, rho_corr=corr_val)
    eps_dt_corr, eps_M, eps_a = propagate_delay_uncertainty(M_det, a_f, sig_lnM, sig_a, rho_corr=rho_c)
    eps_dt_uncorr, _, _ = propagate_delay_uncertainty(M_det, a_f, sig_lnM, sig_a, rho_corr=0.0)

    # Check global ln(ell_BH / ell_P) in [-5, +5] fractional span
    _, _, dln_dx, Lambda = dt_echo_jacobian(M_det, a_f, 0.0)
    global_span = 10.0 * np.abs(dln_dx)  # Delta x = 10

    # Carrier phase jitter from IMR delay uncertainty: 2 pi f_R dt_echo eps_dt
    f_R = np.array([kerr_qnm_220(m, a)["f_R"] for m, a in zip(M_det, a_f)])
    dt = dt_echo_exact(M_det, a_f, 0.0)
    sig_phi_imr_corr = 2.0 * np.pi * f_R * dt * eps_dt_corr
    sig_phi_imr_uncorr = 2.0 * np.pi * f_R * dt * eps_dt_uncorr

    print(f"\n[{obs_name} | {spin_model.upper()} | N={len(M_det)}]")
    print(f"  rho_RD  median/p90/max : {np.median(rho_rd):6.1f} / {np.percentile(rho_rd,90):6.1f} / {np.max(rho_rd):6.1f}")
    print(f"  rho_IMR median/p90/max : {np.median(rho_imr):6.1f} / {np.percentile(rho_imr,90):6.1f} / {np.max(rho_imr):6.1f}")
    print(f"  sig_Mf/Mf  med/p10/p90 : {np.median(sig_lnM)*100:6.3f}% / {np.percentile(sig_lnM,10)*100:6.3f}% / {np.percentile(sig_lnM,90)*100:6.3f}%")
    print(f"  sig_af     med/p10/p90 : {np.median(sig_a):6.4f}  / {np.percentile(sig_a,10):6.4f}  / {np.percentile(sig_a,90):6.4f}")
    print(f"  <Lambda = ln(M/M_Pl)>  : {np.mean(Lambda):6.2f}  => global span (x in [-5,+5]): {np.mean(global_span)*100:.2f}%")
    print(f"  eps_dt(M only)  med/p10: {np.median(eps_M)*100:6.3f}% / {np.percentile(eps_M,10)*100:6.3f}%")
    print(f"  eps_dt(a only)  med/p10: {np.median(eps_a)*100:6.3f}% / {np.percentile(eps_a,10)*100:6.3f}%")
    print(f"  eps_dt(uncorr)  med/p10: {np.median(eps_dt_uncorr)*100:6.3f}% / {np.percentile(eps_dt_uncorr,10)*100:6.3f}%")
    print(f"  eps_dt(r=+0.75) med/p10: {np.median(eps_dt_corr)*100:6.3f}% / {np.percentile(eps_dt_corr,10)*100:6.3f}%")
    print(f"  sig_phi_dt(r=+0.75) med: {np.median(sig_phi_imr_corr):6.2f} rad | frac(<1 rad): {np.mean(sig_phi_imr_corr < 1.0)*100:5.1f}% | frac(<0.5 rad): {np.mean(sig_phi_imr_corr < 0.5)*100:5.1f}%")
    print(f"  sig_phi_dt(uncorr)  med: {np.median(sig_phi_imr_uncorr):6.2f} rad | frac(<1 rad): {np.mean(sig_phi_imr_uncorr < 1.0)*100:5.1f}% | frac(<0.5 rad): {np.mean(sig_phi_imr_uncorr < 0.5)*100:5.1f}%")
    print(f"  frac(eps_dt <= 1e-3)   : {np.mean(eps_dt_corr <= 1e-3)*100:5.1f}% (r=+0.75) | {np.mean(eps_dt_uncorr <= 1e-3)*100:5.1f}% (uncorr)")
    print(f"  frac(eps_dt <= 1e-2)   : {np.mean(eps_dt_corr <= 1e-2)*100:5.1f}% (r=+0.75) | {np.mean(eps_dt_uncorr <= 1e-2)*100:5.1f}% (uncorr)")

    # Print top-5 loudest events (which dominate population stacking)
    order = np.argsort(rho_rd)[::-1][:5]
    print("  Top-5 loudest events (rank, M_det, a_f, rho_RD, rho_IMR, eps_dt[corr], sig_phi_dt[rad]):")
    for k, idx in enumerate(order, 1):
        print(f"    #{k}: M={M_det[idx]:8.1f}, a={a_f[idx]:.3f}, rho_RD={rho_rd[idx]:6.1f}, "
              f"rho_IMR={rho_imr[idx]:6.1f}, eps_dt={eps_dt_corr[idx]*100:5.3f}%, "
              f"sig_phi={sig_phi_imr_corr[idx]:5.2f} rad")


def main():
    print("=" * 90)
    print("WAVE 17 AGENT 9: IMR POSTERIORS & ECHO-DELAY UNCERTAINTY PROPAGATION")
    print("=" * 90)

    # Analytical Jacobian table vs spin at M_det = 65 M_sun
    print("\n[1] Kerr Echo-Delay Jacobian at M_det = 65 M_sun (x = ln(ell_BH/ell_P) = 0):")
    print(f"{'a_f':>6s} {'dt[ms]':>8s} {'dln_dt/dlnM':>12s} {'dln_dt/da':>11s} {'2*pi*fR*dt':>12s} {'eps_dt(1 rad)':>14s}")
    print("-" * 70)
    for a in [0.0, 0.3, 0.5, 0.67, 0.69, 0.80, 0.89, 0.92, 0.95, 0.98]:
        dt = dt_echo_exact(65.0, a, 0.0)
        q = kerr_qnm_220(65.0, a)
        dm, da, dx, lam = dt_echo_jacobian(65.0, a, 0.0)
        phase_sens = 2.0 * np.pi * q["f_R"] * dt
        eps_1rad = 1.0 / phase_sens
        print(f"{a:6.2f} {dt*1e3:8.2f} {dm:12.4f} {da:11.4f} {phase_sens:12.1f} {eps_1rad:14.5f}")

    # Population catalogs matching Wave 16
    for spin_model in ["hierarchical", "unimodal"]:
        M_det, a_f, rho_rd = generate_etce_population(spin_model=spin_model, n_events=2500, seed=42)
        summarize_catalog("ET+CE", spin_model, M_det, a_f, rho_rd)

    for spin_model in ["hierarchical", "unimodal"]:
        M_det, a_f, rho_rd = generate_lisa_population(spin_model=spin_model, n_events=60, seed=123)
        summarize_catalog("LISA", spin_model, M_det, a_f, rho_rd)


if __name__ == "__main__":
    main()
