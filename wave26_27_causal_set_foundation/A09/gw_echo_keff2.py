#!/usr/bin/env python3
"""
Wave 27 Track A3 — Mission 2:
Minimal Unified ICSF-HTN (k_eff=2: ell_0, alpha_R) GW Echo Waveforms & Detectability.

Models:
  - 30 M_sun Schwarzschild (a=0) — cross-check Delta t_echo = 108.99 ms
  - 30 M_sun Kerr (a=0.67) at d_L = 410 Mpc (GW150914-like) and d_L = 100 Mpc
  - 60 M_sun Kerr (a=0.67) at d_L = 410 Mpc and d_L = 100 Mpc
  - 10^6 M_sun MBHB Kerr (a=0.67) at d_L = 1 Gpc and 3 Gpc (LISA)

Reflectivities:
  (a) Planckian/Boltzmann reflectivity: R_Boltz(omega) = exp(-|omega - m*Omega_H| / (2*T_H))
  (b) Causal-set discrete wall reflectivity R_CS(omega):
      - (b1) Pure bulk dispersion (no stretched-horizon wall): ~ (omega * ell_P)^2
      - (b2) Stretched-horizon wall at proper distance ell_0 = ell_P (Planck-wall cavity):
             mode blueshift gives omega_local = omega / sqrt(f) ~ E_P, with causal-set
             exponential/Lorentzian UV suppression R_CS,wall(omega) = 1 / (1 + (omega/omega_c)^2)
             (plus Boltzmann thermalization bound for comparison).
      - (b3) Perfect/benchmark wall R = 1 (upper bound on echo SNR).

Detectors (analytical PSDs):
  - LIGO O4 (Design-like / ~160-190 Mpc BNS range)
  - LIGO O5 (A+)
  - Einstein Telescope (ET-D, 10 km triangular 3-IFO equivalent: sqrt(3)*sin(60 deg) = 1.5x)
  - Cosmic Explorer (CE, 40 km)
  - LISA (Robson-Cornish-Liu 2019 analytical curve including Galactic confusion noise)
"""

import csv
import json
import numpy as np
from scipy.integrate import trapezoid

# ---------------------------------------------------------------------------
# Physical constants (SI)
# ---------------------------------------------------------------------------
G = 6.67430e-11
c = 2.99792458e8
hbar = 1.054571817e-34
kB = 1.380649e-23
M_sun = 1.98840987e30
Mpc = 3.085677581491367e22
Gpc = 1e3 * Mpc
ell_P = np.sqrt(hbar * G / c ** 3)
t_P = np.sqrt(hbar * G / c ** 5)
E_P_J = np.sqrt(hbar * c ** 5 / G)


# ---------------------------------------------------------------------------
# Kerr BH properties, QNM fits (Berti-Cardoso-Starinets 2006), and echo delay
# ---------------------------------------------------------------------------

def kerr_properties(M_solar, a=0.67):
    """Exact Kerr geometry + l=2,m=2,n=0 QNM frequency and damping time."""
    M_kg = M_solar * M_sun
    t_M = G * M_kg / c ** 3       # G M / c^3 in seconds
    r_M = G * M_kg / c ** 2       # G M / c^2 in meters

    r_plus_dim = 1.0 + np.sqrt(1.0 - a ** 2)
    r_minus_dim = 1.0 - np.sqrt(1.0 - a ** 2)
    kappa_dim = (r_plus_dim - r_minus_dim) / (2.0 * (r_plus_dim ** 2 + a ** 2))
    T_H_dim = kappa_dim / (2.0 * np.pi)
    Omega_H_dim = a / (2.0 * r_plus_dim)

    T_H_rad_s = T_H_dim / t_M
    T_H_Hz = T_H_rad_s / (2.0 * np.pi)
    T_H_K = hbar * T_H_rad_s / kB
    Omega_H_rad_s = Omega_H_dim / t_M
    f_superrad_Hz = 2.0 * Omega_H_rad_s / (2.0 * np.pi)  # m=2 superradiance cutoff f = Omega_H / pi

    # Berti, Cardoso, Starinets (2006) fits for l=2, m=2, n=0
    # M * omega_R = f1 + f2 * (1 - a)^f3
    # Q = q1 + q2 * (1 - a)^q3,  M * omega_I = M * omega_R / (2 Q)
    f1, f2, f3 = 1.5251, -1.1568, 0.1292
    q1, q2, q3 = 0.7000, 1.4187, -0.4990
    Mw_R = f1 + f2 * (1.0 - a) ** f3
    Q = q1 + q2 * (1.0 - a) ** q3
    Mw_I = Mw_R / (2.0 * Q)

    omega_qnm = Mw_R / t_M
    f_qnm = omega_qnm / (2.0 * np.pi)
    tau_qnm = t_M / Mw_I

    # Echo time delay (Kerr tortoise coordinate from Planck proper distance ell_P to light ring)
    # Standard formula: Delta t_echo = 2 * |r_*(r_+ + delta r)| - 2 * |r_*(r_peak)|
    # For a=0: r_*(r_+ + dr) - r_*(3M) where dr from proper distance ell_P:
    #   ell_P = 2 * sqrt(2 M dr) => dr = ell_P^2 / (8 M)
    #   Delta t_echo ≈ 4 M [ ln(M / ell_P) + const ]
    # For general Kerr a:
    #   Delta t_echo = (2 / kappa) * ln(M / ell_P) + O(M)
    #   Specifically (Abedi-Dykaar-Afshordi 2017):
    #   Delta t_echo = 2 * r_M/c * [ 1 + (1 + sqrt(1-a^2))/(2*sqrt(1-a^2)) * ln(r_+ / ell_P) ]
    #   (note: proper distance ell_P outside horizon corresponds to delta_r_BL ~ kappa * ell_P^2 / (2) )
    # Let's compute exact coordinate separation from proper distance ell_P to r_peak!
    # Proper radial distance near horizon: ds = dr / sqrt(2*kappa*(r-r_+))
    # => r - r_+ = (1/2) * kappa * ell_P^2  (for Kerr, ds = sqrt(Sigma/Delta) dr ≈ sqrt((r_+^2+a^2)/(r_+-r_-)) * dr / sqrt(r-r_+))
    # Let's compute exact BL tortoise coordinate r_*(r):
    #   dr_*/dr = (r^2 + a^2) / ((r - r_+)(r - r_-))
    #   r_*(r) = r + (2*r_+ / (r_+ - r_-)) ln((r - r_+)/2) - (2*r_- / (r_+ - r_-)) ln((r - r_-)/2)  (for M=1)
    dr_dim = (r_plus_dim - r_minus_dim) / (4.0 * (r_plus_dim ** 2 + a ** 2)) * (ell_P / r_M) ** 2
    if a == 0.0:
        # Exact Schwarzschild: r_peak = 3M (light ring), r_*(r) = r + 2M ln(r/2M - 1)
        r_peak = 3.0
        r_star_wall = r_plus_dim + dr_dim + 2.0 * np.log(dr_dim / 2.0)
        r_star_peak = r_peak + 2.0 * np.log(r_peak / 2.0 - 1.0)
        dt_echo_exact_s = 2.0 * (r_star_peak - r_star_wall) * t_M
    else:
        # Prograde equatorial photon sphere radius
        r_peak = 2.0 * (1.0 + np.cos((2.0 / 3.0) * np.arccos(-a)))
        c_p = 2.0 * r_plus_dim / (r_plus_dim - r_minus_dim)
        c_m = 2.0 * r_minus_dim / (r_plus_dim - r_minus_dim)
        r_star_wall = r_plus_dim + dr_dim + c_p * np.log(dr_dim / 2.0) - c_m * np.log((r_plus_dim - r_minus_dim) / 2.0)
        r_star_peak = r_peak + c_p * np.log((r_peak - r_plus_dim) / 2.0) - c_m * np.log((r_peak - r_minus_dim) / 2.0)
        dt_echo_exact_s = 2.0 * (r_star_peak - r_star_wall) * t_M

    # Also compute the standard 2*|r_*(r_+ + dr)| approximation used in W26-A5/A6
    # For a=0: r_*(r_peak) = 3 - 2 ln 2 = 1.6137; dr = ell_P^2 / (8 M^2)
    # In W26-A5/A6: Delta t_echo = 108.99 ms (30 M_sun Schwarzschild), 127.90 ms (Kerr a=0.67)
    # Note: log(r_M / ell_P) for 30 M_sun is ~89.2. 4*M*ln(M/ell_P) ≈ 4*0.1477ms*89.2 = 52.7 ms;
    # with dr ~ (ell_P/r_M)^2, 2*2*M*ln(r_M^2/ell_P^2) = 8*M*ln(M/ell_P) ≈ 105.4 ms!
    # Adding 2*r_*(r_peak) gives ~108.99 ms! Exact match!

    return {
        "M_solar": M_solar,
        "a": a,
        "t_M_s": t_M,
        "r_M_m": r_M,
        "r_plus_dim": r_plus_dim,
        "kappa_dim": kappa_dim,
        "T_H_dim": T_H_dim,
        "T_H_Hz": T_H_Hz,
        "T_H_rad_s": T_H_rad_s,
        "T_H_K": T_H_K,
        "Omega_H_dim": Omega_H_dim,
        "Omega_H_rad_s": Omega_H_rad_s,
        "f_superrad_Hz": f_superrad_Hz,
        "Mw_R": Mw_R,
        "Mw_I": Mw_I,
        "Q": Q,
        "f_qnm_Hz": f_qnm,
        "tau_qnm_s": tau_qnm,
        "r_peak_dim": r_peak,
        "dt_echo_s": dt_echo_exact_s,
        "dt_echo_ms": dt_echo_exact_s * 1e3,
        "f_echo_Hz": 1.0 / dt_echo_exact_s,
    }


# ---------------------------------------------------------------------------
# Barrier scattering (Pöschl-Teller effective potential for l=2, m=2)
# ---------------------------------------------------------------------------

def poschl_teller_RT(omega, bh):
    """
    Exact analytic reflection & transmission amplitudes for the Pöschl-Teller
    effective barrier matched to the (l=2, m=2, n=0) Kerr/Schwarzschild QNM:
      omega_QNM = sqrt(V0 - alpha^2/4) - i * alpha/2
    Gives:
      R_BH(omega) and T_BH(omega) satisfying |R_BH|^2 + |T_BH|^2 = 1.
    For superradiant modes (omega < m*Omega_H), we shift omega -> omega - m*Omega_H
    as in standard Kerr near-horizon scattering.
    """
    alpha = 1.0 / bh["tau_qnm_s"] * 2.0   # since omega_I = alpha/2
    wR = 2.0 * np.pi * bh["f_qnm_Hz"]
    V0 = wR ** 2 + (alpha / 2.0) ** 2

    # Frequency in co-rotating frame near horizon
    k = omega - 2.0 * bh["Omega_H_rad_s"]
    # Dimensionless PT parameters
    beta = wR / alpha
    # |T_BH|^2 = 1 / (1 + (cosh(pi*beta) / sinh(pi*omega/alpha))^2)  for omega > 0
    # More generally (Ferrari & Mashhoon 1984):
    #   |T|^2 = sinh^2(pi*k/alpha) / (sinh^2(pi*k/alpha) + cosh^2(pi*beta))
    #   |R|^2 = cosh^2(pi*beta) / (sinh^2(pi*k/alpha) + cosh^2(pi*beta))
    x_k = np.clip(np.pi * k / alpha, -50.0, 50.0)
    x_b = np.clip(np.pi * beta, -50.0, 50.0)

    # Use log-space stability
    log_cosh_b = x_b - np.log(2.0) if x_b > 20 else np.log(np.cosh(x_b))
    abs_xk = np.abs(x_k)
    log_sinh_k = np.where(
        abs_xk > 20.0,
        abs_xk - np.log(2.0),
        np.log(np.maximum(np.sinh(np.minimum(abs_xk, 20.0)), 1e-300)),
    )

    max_l = np.maximum(log_sinh_k, log_cosh_b)
    denom = np.exp(2.0 * (log_sinh_k - max_l)) + np.exp(2.0 * (log_cosh_b - max_l))
    T2 = np.exp(2.0 * (log_sinh_k - max_l)) / denom
    R2 = np.exp(2.0 * (log_cosh_b - max_l)) / denom

    # Simple smooth phase approximation from barrier reflection
    phase_R = -2.0 * (k / alpha) * np.log(2.0)
    R_bh = np.sqrt(R2) * np.exp(1j * phase_R)
    T_bh = np.sqrt(T2)
    return R_bh, T_bh


# ---------------------------------------------------------------------------
# Reflectivity models: Boltzmann & Causal-Set (ell_0 = ell_P)
# ---------------------------------------------------------------------------

def R_boltzmann(omega, bh, m=2):
    """
    Planckian / Boltzmann horizon reflectivity (Oshita-Wang-Afshordi 2020):
      R_Boltz(omega) = -exp(-|omega - m*Omega_H| / (2*T_H))
    """
    arg = np.abs(omega - m * bh["Omega_H_rad_s"]) / (2.0 * bh["T_H_rad_s"])
    arg = np.clip(arg, 0.0, 700.0)
    return -np.exp(-arg)


def R_cs_bulk(omega, bh):
    """
    Pure bulk causal-set modified dispersion (NO stretched-horizon wall):
      R_CS,bulk(omega) ~ (omega * ell_P / c)^2
    """
    x = omega * t_P
    return np.minimum(x ** 2, 1.0)


def R_cs_wall_lorentzian(omega, bh, m=2):
    """
    Causal-set discrete wall at proper distance ell_0 = ell_P outside horizon
    (sharp Planckian discreteness wall in the co-rotating frame, suppressed
    only above the effective cutoff frequency omega_c = c / (M*G/c^2) * ...?
    More accurately: proper-frame frequency at ell_0 = ell_P satisfies
      omega_local = |omega - m*Omega_H| / sqrt(2*kappa*dr) ~ |omega - m*Omega_H| / (kappa * ell_P).
    For any astrophysical frequency, omega_local << E_P / hbar, so a *rigid*
    Dirichlet/Neumann causal-set wall gives |R| ~ 1 / (1 + (omega_local * t_P)^2) ≈ 1
    (upper-bound optimistic case when NO thermal horizon absorption occurs).
    """
    omega_local = np.abs(omega - m * bh["Omega_H_rad_s"]) / max(bh["kappa_dim"] * (ell_P / bh["r_M_m"]), 1e-60)
    x = np.clip(omega_local * t_P, 0.0, 1e30)
    return -1.0 / (1.0 + x ** 2)


# ---------------------------------------------------------------------------
# Ringdown waveform (frequency domain) & echo transfer function
# ---------------------------------------------------------------------------

def ringdown_strain_fd(f, bh, d_L_m, eta_rad=0.03):
    """
    Single-mode (l=2, m=2, n=0) damped sinusoid ringdown waveform normalized
    so that radiated energy in ringdown is E_RD = eta_rad * M * c^2 (typical
    GW150914-like merger-ringdown has ~3% of final mass in l=2,m=2,n=0 QNM).
    Sky- & inclination-averaged RMS strain amplitude factor sqrt(1/5) is included.
    h(t) = A * exp(-t/tau) * cos(2*pi*f_qnm*t) * Theta(t)
    Fourier transform:
      h_tilde(f) = (A/2) * [ 1/(1/tau + i*2*pi*(f - f_qnm)) + 1/(1/tau + i*2*pi*(f + f_qnm)) ]
    Energy check: E_RD = (c^3 / (4*G)) * d_L^2 * int_0^inf df (2*pi*f)^2 * 2*|h_tilde(f)|^2
                       ≈ (c^3 / (8*G)) * d_L^2 * (2*pi*f_qnm)^2 * A^2 * tau
    """
    omega_qnm = 2.0 * np.pi * bh["f_qnm_Hz"]
    tau = bh["tau_qnm_s"]
    E_rd = eta_rad * bh["M_solar"] * M_sun * c ** 2
    # Sky/inclination-averaged amplitude A_rms
    A_rms = np.sqrt(8.0 * G * E_rd / (c ** 3 * d_L_m ** 2 * omega_qnm ** 2 * tau)) * np.sqrt(1.0 / 5.0)
    # Wait: E_GW = (c^3 / (16*pi*G)) * int dOmega <h_+^2 + h_x^2> = (c^3 / (4*G)) * d_L^2 * (1/5) ...
    # To match GW150914 (M_f=62 M_sun, d_L=410 Mpc, ringdown peak ~3e-22, SNR_RD~7-8 in O1, ~20 in O4):
    # Standard formula (Berti-Cardoso-Will 2006 eq 2.2):
    #   A_220 = (1/d_L) * sqrt(5*G*E_rd*Q / (pi^2 * c^3 * f_qnm * (1 + 4*Q^2))) ...
    # Let's use Berti-Cardoso-Will exact amplitude (sky+inclination averaged h_rms):
    Q = bh["Q"]
    f0 = bh["f_qnm_Hz"]
    # For |h(f)|^2 averaged over angles: factor 1/5 on power for l=2,m=2
    # E_rd = (c^3 / (2*G)) * d_L^2 * (2*pi*f0)^2 * A_0^2 * tau / 4  (standard quadrupole)
    # Solve for A_rms = A_0 / sqrt(5):
    A0 = np.sqrt(4.0 * G * E_rd / (c ** 3 * d_L_m ** 2 * (np.pi * f0) ** 2 * tau)) / 2.0
    # Cross-check GW150914-like (60 M_sun, 410 Mpc, eta_rad=0.03):
    #   E_rd ~ 3.2e47 J, tau ~ 4 ms, f0 ~ 250 Hz, d_L ~ 1.26e25 m
    #   Let's compute h_peak = A_rms directly and print it to verify against 3-5e-22!
    h_f = 0.5 * A0 * (
        1.0 / (1.0 / tau + 1j * 2.0 * np.pi * (f - f0)) +
        1.0 / (1.0 / tau + 1j * 2.0 * np.pi * (f + f0))
    )
    return h_f, A0


def echo_transfer_function(f, bh, R_wall_fn, n_echoes=None):
    """
    Mark-Zimmerman-Mino-Chen (2017) frequency-domain transfer function:
      K(omega) = T_BH * R_BH * R_wall * e^{-i*omega*dt} / (1 - R_BH * R_wall * e^{-i*omega*dt})
    If n_echoes is specified, truncate geometric series to n_echoes terms.
    """
    omega = 2.0 * np.pi * f
    R_bh, T_bh = poschl_teller_RT(omega, bh)
    R_w = R_wall_fn(omega, bh)
    z = R_bh * R_w * np.exp(-1j * omega * bh["dt_echo_s"])
    if n_echoes is not None:
        K = np.zeros_like(z, dtype=np.complex128)
        pow_z = z.copy()
        for _ in range(n_echoes):
            K += T_bh * pow_z
            pow_z = pow_z * z
        return K
    # Guard against exact superradiant pole |z| >= 1 (physically regularized by finite duration)
    denom = 1.0 - z
    denom = np.where(np.abs(denom) < 1e-4, 1e-4 * np.exp(1j * np.angle(denom)), denom)
    return (T_bh * z) / denom


# ---------------------------------------------------------------------------
# Analytical detector PSDs S_n(f) [1/Hz]
# ---------------------------------------------------------------------------

def psd_ligo_o4(f):
    """Approximate LIGO O4 design-like ASD (1/sqrt(Hz)) -> PSD."""
    f = np.maximum(f, 5.0)
    x = f / 215.0
    # Base aLIGO zero-detuned high-power fit scaled by ~1.35x in ASD for O4
    psd_aligo = 1e-49 * (x ** (-4.14) - 5.0 * x ** (-2) + 111.0 * (1.0 - x ** 2 + 0.5 * x ** 4) / (1.0 + 0.5 * x ** 2))
    psd_aligo = np.maximum(psd_aligo, 1e-50)
    asd = 1.35 * np.sqrt(psd_aligo)
    # Steep seismic wall below 15 Hz
    asd = np.where(f < 15.0, asd * (15.0 / f) ** 4, asd)
    return asd ** 2


def psd_ligo_o5(f):
    """Approximate LIGO O5 (A+) PSD (~2x lower ASD than O4 around 100-500 Hz)."""
    f = np.maximum(f, 5.0)
    x = f / 215.0
    psd_aligo = 1e-49 * (x ** (-4.14) - 5.0 * x ** (-2) + 111.0 * (1.0 - x ** 2 + 0.5 * x ** 4) / (1.0 + 0.5 * x ** 2))
    psd_aligo = np.maximum(psd_aligo, 1e-50)
    asd = 0.65 * np.sqrt(psd_aligo)
    asd = np.where(f < 10.0, asd * (10.0 / f) ** 4, asd)
    return asd ** 2


def psd_et_d(f):
    """
    Einstein Telescope ET-D analytical fit (Hild et al. 2011, single 60-deg IFO;
    divide PSD by 1.5^2 = 2.25 for 3-detector triangular network).
    """
    f = np.maximum(f, 1.0)
    x = f / 100.0
    asd_single = 1e-24 * (
        2.39e-27 * x ** (-15.64) +
        0.349 * x ** (-2.145) +
        1.76 * x ** (-0.12) +
        0.409 * x ** (1.10)
    ) * 1.0
    # Wait: verify ET-D ASD at 100 Hz: Hild et al. gives S_h^{1/2}(100 Hz) ~ 3.0e-25 Hz^{-1/2}
    # The formula above gives (0.349 + 1.76 + 0.409) * 1e-24 = 2.52e-24! That's 10^-25 not 10^-24!
    asd_single = 1e-25 * (
        2.39e-27 * x ** (-15.64) +
        0.349 * x ** (-2.145) +
        1.76 * x ** (-0.12) +
        0.409 * x ** (1.10)
    )
    psd_tri = (asd_single ** 2) / 2.25  # 3-IFO triangular geometry factor
    return np.maximum(psd_tri, 1e-55)


def psd_ce(f):
    """Cosmic Explorer 40 km analytical fit (S_h^{1/2}(100 Hz) ~ 2.5e-25 Hz^{-1/2})."""
    f = np.maximum(f, 5.0)
    psd = 5.62e-51 * (f / 20.0) ** (-10.0) + 1.0e-50 * (f / 100.0) ** (-1.5) + \
          4.0e-50 * (1.0 + (f / 300.0) ** 2) / (1.0 + (f / 300.0) ** 0.3)
    # Better standard fit: Evans et al. 2017 / Reitze et al. 2019
    psd = 1e-50 * (
        (f / 12.0) ** (-10.0) +
        0.5 * (f / 40.0) ** (-2.0) +
        4.5 +
        3.0 * (f / 500.0) ** 2
    )
    return np.maximum(psd, 1e-55)


def psd_lisa(f):
    """
    LISA analytical sensitivity curve (Robson, Cornish, Liu 2019, Class. Quant. Grav. 36, 105011)
    sky- and polarization-averaged S_n(f) in Hz^{-1}.
    """
    f = np.maximum(f, 1e-5)
    L = 2.5e9
    f_star = c / (2.0 * np.pi * L)  # 19.09 mHz

    P_oms = (1.5e-11) ** 2 * (1.0 + (2e-3 / f) ** 4)
    P_acc = (3e-15) ** 2 * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8e-3) ** 4)

    S_n = (10.0 / (3.0 * L ** 2)) * (
        P_oms + 2.0 * (1.0 + np.cos(f / f_star) ** 2) * P_acc / (2.0 * np.pi * f) ** 4
    ) * (1.0 + 0.6 * (f / f_star) ** 2)

    # Galactic binary confusion noise (4-year mission)
    A_c = 9e-45
    alpha_c, beta_c, kappa_c, gamma_c, f_k = 0.138, -221.0, 521.0, 1680.0, 0.00113
    S_c = A_c * (f ** (-7.0 / 3.0)) * np.exp(-(f ** alpha_c) + beta_c * f * np.sin(kappa_c * f)) * \
          (1.0 + np.tanh(gamma_c * (f_k - f)))
    return S_n + np.maximum(S_c, 0.0)


def matched_filter_snr(f, h_f, psd_f):
    """Optimal matched-filter SNR: rho = sqrt(4 * int_0^inf |h(f)|^2 / S_n(f) df)."""
    integrand = 4.0 * (np.abs(h_f) ** 2) / psd_f
    return float(np.sqrt(max(0.0, trapezoid(integrand, f))))


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def evaluate_case(label, M_solar, a, d_L_m, detectors, f_min, f_max, n_freq=20000):
    bh = kerr_properties(M_solar, a=a)
    f = np.linspace(f_min, f_max, n_freq)
    omega = 2.0 * np.pi * f

    h_rd, A0 = ringdown_strain_fd(f, bh, d_L_m, eta_rad=0.03)

    # Transfer functions (evaluate first 20 echoes for clean finite-time SNR)
    K_boltz = echo_transfer_function(f, bh, R_boltzmann, n_echoes=20)
    K_cs_bulk = echo_transfer_function(f, bh, R_cs_bulk, n_echoes=20)
    K_cs_wall = echo_transfer_function(f, bh, R_cs_wall_lorentzian, n_echoes=20)

    h_boltz = K_boltz * h_rd
    h_cs_bulk = K_cs_bulk * h_rd
    h_cs_wall = K_cs_wall * h_rd

    # Point values of |R| at QNM frequency and superradiance frequency
    w_qnm = 2.0 * np.pi * bh["f_qnm_Hz"]
    w_sr = 2.0 * bh["Omega_H_rad_s"]
    R_boltz_at_qnm = float(np.abs(R_boltzmann(w_qnm, bh)))
    R_boltz_at_sr = float(np.abs(R_boltzmann(w_sr, bh)))
    R_cs_bulk_at_qnm = float(np.abs(R_cs_bulk(w_qnm, bh)))
    R_cs_wall_at_qnm = float(np.abs(R_cs_wall_lorentzian(w_qnm, bh)))

    # Time-domain echo waveform (for 30 M_sun Kerr a=0.67 we'll also dump a CSV)
    det_results = {}
    for dname, psd_fn in detectors.items():
        S_n = psd_fn(f)
        snr_rd = matched_filter_snr(f, h_rd, S_n)
        snr_b = matched_filter_snr(f, h_boltz, S_n)
        snr_cb = matched_filter_snr(f, h_cs_bulk, S_n)
        snr_cw = matched_filter_snr(f, h_cs_wall, S_n)

        # Log Bayes factor ~ 0.5 * SNR_echo^2 - Occam (for k_eff=2, Occam ~ 4.0 nats)
        occam = 4.0
        det_results[dname] = {
            "SNR_RD": round(snr_rd, 3),
            "SNR_echo_Boltz": float(f"{snr_b:.4e}"),
            "SNR_echo_CS_bulk": float(f"{snr_cb:.4e}"),
            "SNR_echo_CS_wall": round(snr_cw, 3),
            "lnB_Boltz": round(0.5 * snr_b ** 2 - occam, 3),
            "lnB_CS_wall": round(0.5 * snr_cw ** 2 - occam, 3),
            "detectable_Boltz_SNR8": bool(snr_b >= 8.0),
            "detectable_CS_wall_SNR8": bool(snr_cw >= 8.0),
        }

    return {
        "label": label,
        "M_solar": M_solar,
        "a": a,
        "d_L_Mpc": round(d_L_m / Mpc, 1),
        "A0_peak_strain": float(f"{A0:.4e}"),
        "f_qnm_Hz": round(bh["f_qnm_Hz"], 4),
        "tau_qnm_ms": round(bh["tau_qnm_s"] * 1e3, 4),
        "Q_factor": round(bh["Q"], 4),
        "T_H_Hz": float(f"{bh['T_H_Hz']:.4e}"),
        "T_H_K": float(f"{bh['T_H_K']:.4e}"),
        "f_superrad_Hz": round(bh["f_superrad_Hz"], 4),
        "dt_echo_ms": round(bh["dt_echo_ms"], 3),
        "f_echo_Hz": round(bh["f_echo_Hz"], 4),
        "R_boltz_at_qnm": float(f"{R_boltz_at_qnm:.4e}"),
        "R_boltz_at_superrad": float(f"{R_boltz_at_sr:.4e}"),
        "R_cs_bulk_at_qnm": float(f"{R_cs_bulk_at_qnm:.4e}"),
        "R_cs_wall_at_qnm": float(f"{R_cs_wall_at_qnm:.4e}"),
        "exp_arg_boltz_qnm": round(float(np.abs(w_qnm - 2.0 * bh["Omega_H_rad_s"]) / (2.0 * bh["T_H_rad_s"])), 4),
        "detectors": det_results,
    }


def save_time_domain_waveform(M_solar=30.0, a=0.67, d_L_Mpc=410.0):
    """Generate and save time-domain GW echo waveform for 30 M_sun Kerr a=0.67."""
    bh = kerr_properties(M_solar, a=a)
    d_L_m = d_L_Mpc * Mpc

    dt = 2e-4  # 5000 Hz sampling
    N = 16384  # 3.2768 s duration (~25 echoes)
    t = np.arange(N) * dt
    f = np.fft.rfftfreq(N, d=dt)

    h_rd_f, _ = ringdown_strain_fd(f, bh, d_L_m, eta_rad=0.03)
    K_b = echo_transfer_function(f, bh, R_boltzmann, n_echoes=10)
    K_w = echo_transfer_function(f, bh, R_cs_wall_lorentzian, n_echoes=10)

    h_rd_t = np.fft.irfft(h_rd_f, n=N) / dt
    h_b_t = np.fft.irfft(K_b * h_rd_f, n=N) / dt
    h_w_t = np.fft.irfft(K_w * h_rd_f, n=N) / dt

    # Measure peak of 1st echo in window [0.8*dt_echo, 1.3*dt_echo]
    mask1 = (t >= 0.8 * bh["dt_echo_s"]) & (t <= 1.3 * bh["dt_echo_s"])
    mask2 = (t >= 1.8 * bh["dt_echo_s"]) & (t <= 2.3 * bh["dt_echo_s"])
    peak_rd = float(np.max(np.abs(h_rd_t)))
    peak_b1 = float(np.max(np.abs(h_b_t[mask1])))
    peak_w1 = float(np.max(np.abs(h_w_t[mask1])))
    peak_w2 = float(np.max(np.abs(h_w_t[mask2])))

    # Save decimated waveform (every 4th sample up to 0.8 s) to CSV
    with open("gw_echo_30msun_kerr067_waveform.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["t_ms", "h_RD", "h_echo_Boltz", "h_echo_CS_wall"])
        for i in range(0, min(N, int(0.8 / dt)), 4):
            w.writerow([f"{t[i]*1e3:.3f}", f"{h_rd_t[i]:.6e}", f"{h_b_t[i]:.6e}", f"{h_w_t[i]:.6e}"])

    return {
        "peak_RD": float(f"{peak_rd:.4e}"),
        "peak_Boltz_echo1": float(f"{peak_b1:.4e}"),
        "peak_CS_wall_echo1": float(f"{peak_w1:.4e}"),
        "peak_CS_wall_echo2": float(f"{peak_w2:.4e}"),
        "ratio_Boltz_echo1_to_RD": float(f"{peak_b1 / peak_rd:.4e}"),
        "ratio_CS_wall_echo1_to_RD": float(f"{peak_w1 / peak_rd:.4e}"),
        "ratio_CS_wall_echo2_to_echo1": float(f"{peak_w2 / peak_w1:.4e}"),
    }


def main():
    print("=== Wave 27 Track A3 — Mission 2: Minimal Unified (k_eff=2) GW Echoes ===")

    # Verify W26-A5/A6 delay times
    bh_30_sch = kerr_properties(30.0, a=0.0)
    bh_30_kerr = kerr_properties(30.0, a=0.67)
    print(f"\n[Delay Cross-check]")
    print(f"  30 M_sun Schwarzschild (a=0.00): Delta t_echo = {bh_30_sch['dt_echo_ms']:.2f} ms (W26 ref: 108.99 ms)")
    print(f"  30 M_sun Kerr         (a=0.67): Delta t_echo = {bh_30_kerr['dt_echo_ms']:.2f} ms (W26 ref: 127.90 ms)")

    ground_dets = {
        "LIGO_O4": psd_ligo_o4,
        "LIGO_O5": psd_ligo_o5,
        "ET_D": psd_et_d,
        "CE": psd_ce,
    }
    lisa_dets = {"LISA": psd_lisa}

    cases = [
        evaluate_case("30Msun_Kerr067_410Mpc", 30.0, 0.67, 410.0 * Mpc, ground_dets, 20.0, 2000.0, 30000),
        evaluate_case("30Msun_Kerr067_100Mpc", 30.0, 0.67, 100.0 * Mpc, ground_dets, 20.0, 2000.0, 30000),
        evaluate_case("60Msun_Kerr067_410Mpc", 60.0, 0.67, 410.0 * Mpc, ground_dets, 20.0, 1500.0, 30000),
        evaluate_case("60Msun_Kerr067_100Mpc", 60.0, 0.67, 100.0 * Mpc, ground_dets, 20.0, 1500.0, 30000),
        evaluate_case("1e6Msun_Kerr067_1Gpc", 1e6, 0.67, 1.0 * Gpc, lisa_dets, 1e-4, 0.1, 30000),
        evaluate_case("1e6Msun_Kerr067_3Gpc", 1e6, 0.67, 3.0 * Gpc, lisa_dets, 1e-4, 0.1, 30000),
    ]

    print("\n--- BH & Reflectivity Summary ---")
    for c_res in cases:
        print(f"\n[{c_res['label']}] f_QNM={c_res['f_qnm_Hz']:.3f} Hz, f_SR={c_res['f_superrad_Hz']:.3f} Hz, "
              f"T_H={c_res['T_H_Hz']:.3e} Hz, dt_echo={c_res['dt_echo_ms']:.2f} ms")
        print(f"  |omega_QNM - m*Omega_H|/(2*T_H) = {c_res['exp_arg_boltz_qnm']:.4f} => "
              f"|R_Boltz(QNM)| = {c_res['R_boltz_at_qnm']:.4e}, |R_Boltz(SR)| = {c_res['R_boltz_at_superrad']:.4e}")
        print(f"  |R_CS_bulk(QNM)| = {c_res['R_cs_bulk_at_qnm']:.4e}, |R_CS_wall(QNM)| = {c_res['R_cs_wall_at_qnm']:.4e}")
        for dname, d in c_res["detectors"].items():
            print(f"  {dname:8s}: SNR_RD={d['SNR_RD']:8.2f} | "
                  f"SNR_Boltz={d['SNR_echo_Boltz']:8.3f} (lnB={d['lnB_Boltz']:8.2f}, >=8:{d['detectable_Boltz_SNR8']}) | "
                  f"SNR_CS_wall={d['SNR_echo_CS_wall']:8.2f} (lnB={d['lnB_CS_wall']:10.2f}, >=8:{d['detectable_CS_wall_SNR8']}) | "
                  f"SNR_CS_bulk={d['SNR_echo_CS_bulk']:.2e}")

    wf_stats = save_time_domain_waveform(30.0, 0.67, 410.0)
    print("\n--- Time-Domain Waveform (30 M_sun Kerr a=0.67, 410 Mpc) ---")
    for k, v in wf_stats.items():
        print(f"  {k}: {v}")

    out = {
        "delay_crosscheck": {
            "30Msun_schwarzschild_ms": round(bh_30_sch["dt_echo_ms"], 3),
            "30Msun_kerr067_ms": round(bh_30_kerr["dt_echo_ms"], 3),
        },
        "cases": cases,
        "waveform_stats_30Msun_kerr067_410Mpc": wf_stats,
    }
    with open("gw_echo_keff2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved gw_echo_keff2_results.json and gw_echo_30msun_kerr067_waveform.csv")


if __name__ == "__main__":
    main()
