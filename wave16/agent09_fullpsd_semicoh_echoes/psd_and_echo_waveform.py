"""
Wave 16 Agent 9: Analytical Detector Noise PSDs, Kerr QNM Ringdown,
Greybody Transmission T_22(f), and Boltzmann-Damped Echo Transfer Function.

Pure local Python (numpy / scipy only). No network calls.
"""

import numpy as np
from scipy import integrate

# Fundamental physical constants (SI)
G_SI = 6.67430e-11          # m^3 kg^-1 s^-2
C_SI = 2.99792458e8         # m s^-1
M_SUN_SI = 1.98847e30       # kg
T_SUN = G_SI * M_SUN_SI / C_SI**3   # 4.92549095e-6 s
MPC_SI = 3.0856775814913673e22      # m
L_PLANCK_SI = 1.616255e-35  # m
M_PLANCK_SI = 2.176434e-8   # kg


# ==============================================================================
# 1. Analytical Detector Noise PSDs S_n(f) [1/Hz] (one-sided)
# ==============================================================================

def psd_lvk_o5_aplus(f):
    """
    Analytical fit to LVK O5 (A+) design sensitivity one-sided PSD S_n(f) [Hz^-1].
    Calibrated to LIGO-T1800042 (A+ design: sqrt(Sn) ~ 2.0e-24 Hz^-1/2 at ~200 Hz).
    """
    f = np.asarray(f, dtype=float)
    sn = np.full_like(f, np.inf)
    mask = (f >= 10.0) & (f <= 5000.0)
    fm = f[mask]
    x = fm / 215.0
    # Parameterized fit calibrated to A+ (peak ~1.95e-24 Hz^-1/2 around 200-250 Hz)
    s0 = 1.0e-48
    # Seismic + Newtonian + thermal + shot noise components
    sn_val = s0 * (
        1.2e-3 * (fm / 20.0) ** (-14.0)
        + 0.30 * (fm / 50.0) ** (-3.8)
        + 2.1 * x ** (-0.5)
        + 1.3 * (x ** 2)
    )
    # Apply gentle low-freq wall near 10 Hz
    sn[mask] = sn_val
    return sn


def psd_et_d_single(f):
    """
    Einstein Telescope ET-D single-interferometer (10 km, 60-deg) analytical PSD.
    Based on Hild et al. (2011) CQG 28, 094013 fit, calibrated to
    sqrt(Sn) ~ 2.9e-25 Hz^-1/2 around 150-200 Hz.
    """
    f = np.asarray(f, dtype=float)
    sn = np.full_like(f, np.inf)
    mask = (f >= 1.5) & (f <= 10000.0)
    fm = f[mask]
    x = fm / 100.0
    # Smooth multi-power-law fit matching ET-D HF+LF xylophone envelope
    asd = 1.0e-24 * (
        2.39e-27 * x ** (-15.64)
        + 0.349 * x ** (-2.145)
        + 1.76 * x ** (-0.12)
        + 0.409 * x ** (1.10)
    )
    # The classic Hild et al. formula above gives ASD at x=1 around 2.5e-24?
    # Scale accurately to ET-D published curve: ASD(100 Hz) ~ 3.0e-25 Hz^-1/2
    asd_scaled = asd * (3.0e-25 / (1.0e-24 * (0.349 + 1.76 + 0.409)))
    sn[mask] = asd_scaled ** 2
    return sn


def psd_et_d_triangular(f):
    """
    Effective PSD of the full triangular ET-D observatory (3 nested 60-deg IFOs).
    Geometric antenna factor: 3 * sin^2(60 deg) = 9/4 = 2.25.
    """
    return psd_et_d_single(f) / 2.25


def psd_ce_40km(f):
    """
    Cosmic Explorer 40 km analytical PSD (Evans et al. 2021, arXiv:2109.09882).
    Peak sensitivity sqrt(Sn) ~ 1.1e-25 Hz^-1/2 around 100-250 Hz.
    """
    f = np.asarray(f, dtype=float)
    sn = np.full_like(f, np.inf)
    mask = (f >= 5.0) & (f <= 10000.0)
    fm = f[mask]
    x = fm / 100.0
    asd = 1.0e-25 * (
        0.04 * (fm / 10.0) ** (-11.0)
        + 0.35 * x ** (-2.3)
        + 0.72 * x ** (-0.15)
        + 0.25 * x ** (1.15)
    )
    sn[mask] = asd ** 2
    return sn


def psd_et_plus_ce(f):
    """
    Combined coherent network effective PSD for ET-D (triangular) + CE-40km.
    1 / S_eff(f) = 1 / S_ET_tri(f) + 1 / S_CE(f).
    """
    sn_et = psd_et_d_triangular(f)
    sn_ce = psd_ce_40km(f)
    with np.errstate(divide="ignore"):
        inv = np.where(np.isfinite(sn_et), 1.0 / sn_et, 0.0) + np.where(np.isfinite(sn_ce), 1.0 / sn_ce, 0.0)
        sn_comb = np.where(inv > 0, 1.0 / inv, np.inf)
    return sn_comb


def psd_lisa_scird(f, include_confusion=True, t_obs_yr=4.0):
    """
    LISA SciRD sky- and polarization-averaged sensitivity PSD S_n(f) [Hz^-1].
    Robson, Cornish & Liu (2019), CQG 36, 105011, Eqs. (1)-(14).
    """
    f = np.asarray(f, dtype=float)
    sn = np.full_like(f, np.inf)
    mask = (f >= 1.0e-5) & (f <= 1.0)
    fm = f[mask]

    L = 2.5e9  # m
    f_star = C_SI / (2.0 * np.pi * L)  # ~ 0.019085 Hz

    # Optical metrology noise (displacement)
    P_oms = (1.5e-11) ** 2 * (1.0 + (2.0e-3 / fm) ** 4)
    # Single test mass acceleration noise
    P_acc = (3.0e-15) ** 2 * (1.0 + (0.4e-3 / fm) ** 2) * (1.0 + (fm / 8.0e-3) ** 4)

    # Sky-averaged instrument sensitivity
    S_inst = (10.0 / (3.0 * L**2)) * (
        P_oms + 2.0 * (1.0 + np.cos(fm / f_star) ** 2) * P_acc / (2.0 * np.pi * fm) ** 4
    ) * (1.0 + 0.6 * (fm / f_star) ** 2)

    S_c = 0.0
    if include_confusion:
        # 4-year Galactic confusion noise parameters (Robson et al. 2019 Table 1)
        A = 9.0e-45
        if t_obs_yr >= 3.5:
            alpha, beta, kappa, gamma, fk = 0.138, -221.0, 521.0, 1680.0, 0.00113
        else:
            alpha, beta, kappa, gamma, fk = 0.171, 292.0, 1020.0, 1680.0, 0.00215
        S_c = A * fm ** (-7.0 / 3.0) * np.exp(-fm**alpha + beta * fm * np.sin(kappa * fm)) * (
            1.0 + np.tanh(gamma * (fk - fm))
        )

    sn[mask] = S_inst + S_c
    return sn


# ==============================================================================
# 2. Kerr QNM Properties, Boltzmann Reflectivity & Greybody Transmission T_22(f)
# ==============================================================================

def kerr_qnm_220(M_det_msun, a_f):
    """
    Fundamental l=2, m=2, n=0 Kerr QNM parameters (Berti, Cardoso & Will 2006).
    M_det_msun: detector-frame (redshifted) remnant mass M_f * (1 + z) in solar masses.
    a_f: dimensionless spin in [0, 0.998].
    Returns dict with f_R [Hz], gamma [Hz], Q, omega_R_M, omega_I_M,
    omega_H_M (2*Omega_H*M), T_H_M, dt_echo [s], boltz_at_qnm.
    """
    a = np.clip(float(a_f), 0.0, 0.998)
    M_sec = M_det_msun * T_SUN

    # Berti, Cardoso & Will (2006) Table VIII for (l=2, m=2, n=0)
    f1, f2, f3 = 1.5251, -1.1568, 0.1292
    q1, q2, q3 = 0.7000, 1.4187, -0.4990
    omega_R_M = f1 + f2 * (1.0 - a) ** f3
    Q = q1 + q2 * (1.0 - a) ** q3
    omega_I_M = omega_R_M / (2.0 * Q)

    f_R = omega_R_M / (2.0 * np.pi * M_sec)
    gamma = omega_I_M / (2.0 * np.pi * M_sec)  # half-width in Hz (tau = 1/(2*pi*gamma))
    tau = 1.0 / (2.0 * np.pi * gamma)

    # Horizon properties (geometric units G=c=M=1)
    sqrt_term = np.sqrt(1.0 - a**2)
    r_plus_M = 1.0 + sqrt_term
    Omega_H_M = a / (2.0 * r_plus_M)
    m_Omega_H_M = 2.0 * Omega_H_M  # m = 2 superradiant threshold
    T_H_M = sqrt_term / (4.0 * np.pi * r_plus_M)

    # Echo cavity round-trip delay time (Planck-scale membrane)
    # dt_echo = 2 * r_plus * (1 + 1/sqrt(1-a^2)) * ln(M / M_Pl) * (G M / c^3)
    M_kg = M_det_msun * M_SUN_SI
    ln_ratio = np.log(M_kg / M_PLANCK_SI)
    dt_echo = 2.0 * r_plus_M * (1.0 / sqrt_term) * ln_ratio * M_sec

    # Boltzmann damping factor evaluated at QNM peak
    boltz_at_qnm = np.exp(-np.abs(omega_R_M - m_Omega_H_M) / (2.0 * T_H_M))

    return {
        "M_det_msun": M_det_msun,
        "a_f": a,
        "M_sec": M_sec,
        "f_R": f_R,
        "gamma": gamma,
        "tau": tau,
        "Q": Q,
        "omega_R_M": omega_R_M,
        "omega_I_M": omega_I_M,
        "m_Omega_H_M": m_Omega_H_M,
        "T_H_M": T_H_M,
        "r_plus_M": r_plus_M,
        "dt_echo": dt_echo,
        "boltz_at_qnm": boltz_at_qnm,
    }


def kerr_greybody_T22_sq(f, qnm):
    """
    Analytical Kerr l=2, m=2 greybody transmission probability |T_22(f)|^2
    using the Ferrari-Mashhoon (1984) Poschl-Teller barrier model tuned to
    the exact (2,2,0) QNM barrier peak (omega_R) and curvature (2*omega_I).

    At f = f_R: |T_22|^2 = 0.50 (|T_22| = 0.7071).
    At f >> f_R: |T_22|^2 -> 1.0.
    At f << f_R: exponential tunneling suppression (matches Teukolsky barrier).
    """
    f = np.asarray(f, dtype=float)
    omega_M = 2.0 * np.pi * f * qnm["M_sec"]
    # Poschl-Teller formula: 1 / (1 + exp(-2*pi*(omega - omega_R) / (2*omega_I)))
    # = 1 / (1 + exp(-pi*(omega - omega_R) / omega_I))
    arg = -np.pi * (omega_M - qnm["omega_R_M"]) / qnm["omega_I_M"]
    arg = np.clip(arg, -60.0, 60.0)
    T_sq = 1.0 / (1.0 + np.exp(arg))
    return T_sq


def boltzmann_reflectivity(f, qnm, R_0, phi_echo=0.0):
    """
    Boltzmann-damped horizon membrane reflectivity R_Boltz(f; R_0, a_f, M_f, phi_echo).
    R(f) = -R_0 * exp(-|omega - 2*Omega_H| / (2*T_H)) * exp(i * phi_echo).
    """
    f = np.asarray(f, dtype=float)
    omega_M = 2.0 * np.pi * f * qnm["M_sec"]
    boltz = np.exp(-np.abs(omega_M - qnm["m_Omega_H_M"]) / (2.0 * qnm["T_H_M"]))
    return -R_0 * boltz * np.exp(1j * phi_echo)


def echo_transfer_function(f, qnm, R_0, phi_echo=0.0, dt_echo=None, mode="cavity"):
    """
    Frequency-dependent Kerr Boltzmann echo transfer function H_echo(f).

    Mark et al. (2017) cavity form:
        H_echo(f) = T_22(f) * R(f) * e^{i 2 pi f dt} / (1 - R_BH(f) * R(f) * e^{i 2 pi f dt})
    where |T_22(f)|^2 + |R_BH(f)|^2 = 1.

    Parameters
    ----------
    mode : "cavity" (full geometric sum k>=1), "first" (k=1 echo only),
           or "rms_cavity" (phase-averaged RMS magnitude, for fast exact PSD integrals).
    """
    f = np.asarray(f, dtype=float)
    if dt_echo is None:
        dt_echo = qnm["dt_echo"]

    T_sq = kerr_greybody_T22_sq(f, qnm)
    T_amp = np.sqrt(T_sq)
    R_bh_amp = np.sqrt(np.maximum(0.0, 1.0 - T_sq))
    R_mem = boltzmann_reflectivity(f, qnm, R_0, phi_echo)

    phase = np.exp(1j * 2.0 * np.pi * f * dt_echo)
    if mode == "first":
        return T_amp * R_mem * phase
    elif mode == "cavity":
        denom = 1.0 - R_bh_amp * R_mem * phase
        return (T_amp * R_mem * phase) / denom
    elif mode == "rms_cavity":
        # Exact Parseval average over fast cavity phase 2*pi*f*dt_echo:
        # <(1 / |1 - r e^{i theta}|^2)> = 1 / (1 - |r|^2)
        r_abs = R_bh_amp * np.abs(R_mem)
        return (T_amp * np.abs(R_mem)) / np.sqrt(np.maximum(1.0e-12, 1.0 - r_abs**2))
    else:
        raise ValueError(f"Unknown mode: {mode}")


def ringdown_waveform_fd(f, qnm, A_rd=1.0):
    """
    Positive-frequency Lorentzian representation of the l=2, m=2, n=0 QNM ringdown:
        h_RD(f) = A_rd / (gamma + i * (f - f_R))
    """
    f = np.asarray(f, dtype=float)
    return A_rd / (qnm["gamma"] + 1j * (f - qnm["f_R"]))


def compute_echo_snr_ratio(M_det_msun, a_f, R_0, psd_func, f_min=None, f_max=None,
                           n_freq=4000, mode="rms_cavity"):
    """
    Compute exact matched-filter integrals:
        rho_RD^2   = 4 * int df |h_RD(f)|^2 / S_n(f)
        rho_echo^2 = 4 * int df |H_echo(f) * h_RD(f)|^2 / S_n(f)
    Returns dict with rho_echo_over_rho_rd, eta_eff (= (rho_echo/rho_rd)/(R_0 * boltz_at_qnm)),
    rho_echo_over_R0_rho_rd, and QNM parameters.
    """
    qnm = kerr_qnm_220(M_det_msun, a_f)
    f_R = qnm["f_R"]
    gamma = qnm["gamma"]

    if f_min is None:
        f_min = max(1.0e-5 if psd_func is psd_lisa_scird else 1.5, f_R - 8.0 * gamma)
    if f_max is None:
        f_max = min(1.0 if psd_func is psd_lisa_scird else 10000.0, f_R + 8.0 * gamma)

    if f_max <= f_min:
        return {"ratio": 0.0, "eta_eff": 0.0, "ratio_per_R0": 0.0, "qnm": qnm}

    # Dense grid concentrated around f_R (and sufficient for cavity modes if mode="cavity")
    f = np.linspace(f_min, f_max, n_freq)
    sn = psd_func(f)
    valid = np.isfinite(sn) & (sn > 0)
    if np.sum(valid) < 10:
        return {"ratio": 0.0, "eta_eff": 0.0, "ratio_per_R0": 0.0, "qnm": qnm}

    fv = f[valid]
    snv = sn[valid]
    h_rd = ringdown_waveform_fd(fv, qnm, A_rd=1.0)
    H_echo = echo_transfer_function(fv, qnm, R_0=R_0, phi_echo=0.0, mode=mode)

    integrand_rd = 4.0 * (np.abs(h_rd) ** 2) / snv
    integrand_echo = 4.0 * (np.abs(H_echo * h_rd) ** 2) / snv

    rho_rd_sq = np.trapezoid(integrand_rd, fv)
    rho_echo_sq = np.trapezoid(integrand_echo, fv)

    ratio = np.sqrt(rho_echo_sq / rho_rd_sq) if rho_rd_sq > 0 else 0.0
    ratio_per_R0 = ratio / R_0 if R_0 > 0 else 0.0
    eta_eff = ratio_per_R0 / qnm["boltz_at_qnm"] if qnm["boltz_at_qnm"] > 0 else 0.0

    # Also compute first-echo (k=1) only ratio for comparison
    H_first = echo_transfer_function(fv, qnm, R_0=R_0, phi_echo=0.0, mode="first")
    integrand_first = 4.0 * (np.abs(H_first * h_rd) ** 2) / snv
    ratio_first = np.sqrt(np.trapezoid(integrand_first, fv) / rho_rd_sq) if rho_rd_sq > 0 else 0.0
    eta_first = (ratio_first / R_0) / qnm["boltz_at_qnm"] if (R_0 > 0 and qnm["boltz_at_qnm"] > 0) else 0.0

    return {
        "ratio": float(ratio),
        "ratio_per_R0": float(ratio_per_R0),
        "eta_eff": float(eta_eff),
        "ratio_first": float(ratio_first),
        "eta_first": float(eta_first),
        "rho_rd_unit": float(np.sqrt(rho_rd_sq)),
        "qnm": qnm,
    }


def main():
    print("=" * 90)
    print("WAVE 16 AGENT 9: FULL-PSD BOLTZMANN ECHO TRANSFER FUNCTION & BENCHMARKS")
    print("=" * 90)

    # 1. Verify PSD minima
    print("\n[1] Detector Noise PSD Benchmarks (ASD = sqrt(S_n(f)) [Hz^-1/2]):")
    f_gb = np.logspace(0.3, 3.8, 5000)
    for name, fn in [
        ("LVK O5 (A+)", psd_lvk_o5_aplus),
        ("ET-D (single)", psd_et_d_single),
        ("ET-D (triangular)", psd_et_d_triangular),
        ("CE-40km", psd_ce_40km),
        ("ET+CE combined", psd_et_plus_ce),
    ]:
        asd = np.sqrt(fn(f_gb))
        idx = np.argmin(asd)
        print(f"  {name:20s}: min ASD = {asd[idx]:.3e} Hz^-1/2 at f = {f_gb[idx]:6.1f} Hz")

    f_lisa = np.logspace(-4.5, -0.5, 5000)
    asd_lisa = np.sqrt(psd_lisa_scird(f_lisa, include_confusion=True))
    idx = np.argmin(asd_lisa)
    print(f"  {'LISA SciRD (4yr)':20s}: min ASD = {asd_lisa[idx]:.3e} Hz^-1/2 at f = {f_lisa[idx]*1e3:6.2f} mHz")

    # 2. Spin sweep at fiducial M_det = 65 M_sun (GW150914-like) and R_0 = 0.10
    print("\n[2] Exact Full-PSD Echo SNR Ratio vs Spin (M_det = 65 M_sun, R_0 = 0.10, ET+CE):")
    print(f"{'a_f':>6s} {'f_R[Hz]':>8s} {'Q':>6s} {'B(a_f)':>8s} {'dt[ms]':>8s} "
          f"{'rho_e/rho_rd':>13s} {'eta_eff(cav)':>13s} {'eta_eff(k=1)':>13s} {'(LVK O5)':>10s}")
    print("-" * 92)
    spins = [0.0, 0.2, 0.4, 0.6, 0.67, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98]
    R_0_bench = 0.10
    for a in spins:
        res_etce = compute_echo_snr_ratio(65.0, a, R_0_bench, psd_et_plus_ce)
        res_lvk = compute_echo_snr_ratio(65.0, a, R_0_bench, psd_lvk_o5_aplus)
        q = res_etce["qnm"]
        print(f"{a:6.2f} {q['f_R']:8.1f} {q['Q']:6.2f} {q['boltz_at_qnm']:8.4f} {q['dt_echo']*1e3:8.1f} "
              f"{res_etce['ratio']:13.5f} {res_etce['eta_eff']:13.4f} {res_etce['eta_first']:13.4f} {res_lvk['eta_eff']:10.4f}")

    # 3. Mass sweep at a_f = 0.67 (unimodal) and a_f = 0.90 (hierarchical)
    print("\n[3] Full-PSD Echo Efficiency eta_eff(M_det) across Ground-Based (ET+CE) & LISA:")
    print(f"{'Detector':>10s} {'M_det[Msun]':>12s} {'a_f':>5s} {'f_R[Hz]':>10s} {'B(a_f)':>8s} {'eta_eff(cav)':>13s} {'eta_eff(k=1)':>13s}")
    print("-" * 78)
    for M in [30.0, 65.0, 100.0, 200.0, 500.0]:
        for a in [0.67, 0.90]:
            res = compute_echo_snr_ratio(M, a, R_0_bench, psd_et_plus_ce)
            print(f"{'ET+CE':>10s} {M:12.1f} {a:5.2f} {res['qnm']['f_R']:10.2f} {res['qnm']['boltz_at_qnm']:8.4f} "
                  f"{res['eta_eff']:13.4f} {res['eta_first']:13.4f}")
    for M in [1e5, 1e6, 5e6, 1e7]:
        for a in [0.67, 0.90]:
            res = compute_echo_snr_ratio(M, a, R_0_bench, psd_lisa_scird)
            print(f"{'LISA':>10s} {M:12.1e} {a:5.2f} {res['qnm']['f_R']:10.5f} {res['qnm']['boltz_at_qnm']:8.4f} "
                  f"{res['eta_eff']:13.4f} {res['eta_first']:13.4f}")

    # 4. Verify R_0 scaling nonlinearity (cavity resonance enhancement at large R_0)
    print("\n[4] Cavity Nonlinearity Check: eta_eff vs R_0 (M_det = 65 M_sun, a_f = 0.90, ET+CE):")
    print(f"{'R_0':>8s} {'rho_e/rho_rd':>13s} {'eta_eff(cav)':>13s} {'eta_eff(k=1)':>13s} {'cav/first':>10s}")
    print("-" * 60)
    for R0 in [0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 0.80]:
        res = compute_echo_snr_ratio(65.0, 0.90, R0, psd_et_plus_ce)
        cf = res["eta_eff"] / res["eta_first"] if res["eta_first"] > 0 else 0.0
        print(f"{R0:8.3f} {res['ratio']:13.5f} {res['eta_eff']:13.4f} {res['eta_first']:13.4f} {cf:10.3f}")

    print("\n[Calibration vs Wave 15 eta_echo = 0.50]:")
    res_67 = compute_echo_snr_ratio(65.0, 0.67, 0.05, psd_et_plus_ce)
    res_90 = compute_echo_snr_ratio(65.0, 0.90, 0.05, psd_et_plus_ce)
    print(f"  At M=65 Msun, a_f=0.67, R_0=0.05: full-PSD eta_eff = {res_67['eta_eff']:.4f} "
          f"(ratio to W15 0.50: {res_67['eta_eff']/0.50:.3f}x)")
    print(f"  At M=65 Msun, a_f=0.90, R_0=0.05: full-PSD eta_eff = {res_90['eta_eff']:.4f} "
          f"(ratio to W15 0.50: {res_90['eta_eff']/0.50:.3f}x)")


if __name__ == "__main__":
    main()
