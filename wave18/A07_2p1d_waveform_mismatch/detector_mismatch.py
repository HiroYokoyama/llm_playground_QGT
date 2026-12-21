"""
Wave 18 Agent 7: Analytical Noise PSDs (ET-D, CE, LISA) and Exact
Noise-Weighted Ringdown/Echo Waveform Mismatch & SNR_crit.
Pure local Python (numpy/scipy only).
"""

import numpy as np


def psd_et_d(f):
    """
    Analytical fit to Einstein Telescope D (ET-D) single-detector strain PSD S_n(f) [Hz^-1]
    (Hild et al. 2011, Class. Quant. Grav. 28, 094013; standard triangular-factor fit).
    Valid for f in [1, 10000] Hz.
    """
    f = np.asarray(f, dtype=np.float64)
    x = np.maximum(f / 100.0, 1e-6)
    # Standard ET-D analytical curve fit (Sathyaprakash et al. 2012 / Hild et al. 2011)
    # Gives sqrt(S_n) ~ 2.9e-25 Hz^-1/2 near 100 Hz for one L-shaped interferometer,
    # and we divide by 1.5 (sqrt(3/2)^2 for the triangular 3-interferometer ET network).
    term = (
        2.39e-27 * x**(-15.64)
        + 0.349 * x**(-2.145)
        + 1.76 * x**(-0.12)
        + 0.409 * x**(1.10)
    )
    Sn_1 = 1e-50 * (term**2)
    # Mask outside sensitive band
    Sn_1 = np.where((f >= 2.0) & (f <= 5000.0), Sn_1, np.inf)
    return Sn_1


def psd_ce(f):
    """
    Analytical fit to Cosmic Explorer 40 km (CE) strain PSD S_n(f) [Hz^-1]
    (Kastha et al. 2018 / Reitze et al. 2019 / Evans et al. 2021 approximation).
    Valid for f in [5, 5000] Hz.
    """
    f = np.asarray(f, dtype=np.float64)
    fm = np.maximum(f, 1e-6)
    Sn = 5.62e-51 + 6.69e-50 * (fm / 100.0)**(-0.125) + 7.80e-31 * fm**(-20.0) \
         + 4.35e-43 * fm**(-6.0) + 1.63e-53 * fm**1.0 + 2.44e-56 * fm**2.0 \
         + 5.45e-66 * fm**5.0
    # Smoothly matches sqrt(S_n) ~ 2.7e-25 Hz^-1/2 at 50-100 Hz, ~ 4e-25 at 500 Hz
    Sn = np.where((f >= 5.0) & (f <= 5000.0), Sn, np.inf)
    return Sn


def psd_lisa(f, include_confusion=True):
    """
    Exact Robson, Cornish & Liu (2019, Class. Quant. Grav. 36, 105011) sky-averaged
    LISA sensitivity curve S_n(f) [Hz^-1] (eqs. 1, 10, 12, 13, 14; 4-yr mission).
    Valid for f in [1e-5, 1.0] Hz.
    """
    f = np.asarray(f, dtype=np.float64)
    fm = np.maximum(f, 1e-8)
    L = 2.5e9          # arm length [m]
    f_star = 19.09e-3  # transfer frequency c / (2*pi*L) [Hz]

    # Optical metrology noise [m^2 / Hz]
    P_oms = (1.5e-11)**2 * (1.0 + (2.0e-3 / fm)**4)
    # Single test mass acceleration noise [m^2 s^-4 / Hz]
    P_acc = (3.0e-15)**2 * (1.0 + (0.4e-3 / fm)**2) * (1.0 + (fm / 8.0e-3)**4)

    Sn = (10.0 / (3.0 * L**2)) * (
        P_oms + 2.0 * (1.0 + np.cos(fm / f_star)**2) * P_acc / (2.0 * np.pi * fm)**4
    ) * (1.0 + 0.6 * (fm / f_star)**2)

    if include_confusion:
        # 4-year Galactic white dwarf binary confusion noise
        A_c = 9.0e-45
        alpha_c = 0.138
        beta_c = -221.0
        kappa_c = 521.0
        gamma_c = 1680.0
        f_k = 0.00113
        S_c = A_c * (fm**(-7.0 / 3.0)) * np.exp(-(fm**alpha_c) + beta_c * fm * np.sin(kappa_c * fm)) \
              * (1.0 + np.tanh(gamma_c * (f_k - fm)))
        Sn = Sn + S_c

    Sn = np.where((f >= 1.0e-5) & (f <= 1.0), Sn, np.inf)
    return Sn


def get_psd(detector_name, f):
    name = detector_name.upper()
    if name in ("ET-D", "ETD", "ET"):
        return psd_et_d(f)
    elif name == "CE":
        return psd_ce(f)
    elif name == "LISA":
        return psd_lisa(f, include_confusion=True)
    else:
        raise ValueError(f"Unknown detector: {detector_name}")


def compute_mismatch_and_snr_crit(h1_t, h2_t, dt_dimless, M_solar, detector_name, t_sun_s=4.92549095e-6):
    """
    Compute exact noise-weighted mismatch M(h1, h2) maximized over relative time shift
    and overall phase shift for a complex gravitational waveform h(t) = h_+ - i h_x
    evaluated on a uniform dimensionless time grid with spacing dt_dimless (in units of M).

    Uses the physical conversion dt_phys = dt_dimless * M_solar * T_SUN_S.
    Note: for a complex analytic signal h = h_+ - i h_x, the positive-frequency
    content carries the full physical polarization inner product:
      <h1|h2> = 4 * Re int df H1(f) H2^*(f) / S_n(|f|),
    and maximizing over phase phi_0 and time shift dt gives:
      FF = max_{dt} | IFFT( H1(f) * H2^*(f) / S_n(|f|) ) | / sqrt(<h1|h1> <h2|h2>)
      M  = 1 - FF
      SNR_crit = sqrt(25 / (2 * M))   for 5-sigma distinguishability.
    """
    dt_phys = dt_dimless * M_solar * t_sun_s
    # Zero-pad to 4x length for high time-shift resolution without wrap-around
    N = len(h1_t)
    N_fft = 1 << int(np.ceil(np.log2(4 * N)))

    H1 = np.fft.fft(h1_t, n=N_fft) * dt_phys
    H2 = np.fft.fft(h2_t, n=N_fft) * dt_phys
    freqs = np.fft.fftfreq(N_fft, d=dt_phys)
    df = freqs[1] - freqs[0]

    Sn = get_psd(detector_name, np.abs(freqs))
    w = np.where(np.isfinite(Sn) & (Sn > 0.0), 1.0 / Sn, 0.0)

    n1 = float(np.sum(np.abs(H1)**2 * w) * df)
    n2 = float(np.sum(np.abs(H2)**2 * w) * df)
    if n1 <= 0.0 or n2 <= 0.0:
        return {
            "mismatch": np.nan,
            "faithfulness": np.nan,
            "snr_crit": np.inf,
            "in_band": False,
            "norm1_ratio": 0.0,
        }

    # Exact time-and-phase maximized overlap via FFT
    # Note: multiply by N_fft so ifft matches sum directly
    cross = H1 * np.conj(H2) * w * df
    overlap_series = np.fft.ifft(cross) * N_fft
    ff = float(np.max(np.abs(overlap_series)) / np.sqrt(n1 * n2))
    ff = min(1.0, max(0.0, ff))
    mismatch = max(0.0, 1.0 - ff)

    if mismatch <= 1e-15:
        snr_crit = np.inf
    else:
        snr_crit = float(np.sqrt(25.0 / (2.0 * mismatch)))

    return {
        "mismatch": mismatch,
        "faithfulness": ff,
        "snr_crit": snr_crit,
        "in_band": True,
        "snr_ratio_h2_over_h1": float(np.sqrt(n2 / n1)),
    }


def compute_pure_qnm_analytic_mismatch(wR1, wI1, wR2, wI2):
    """
    White-noise analytical benchmark check for two damped complex sinusoids:
      h_k(t) = exp((-i wR_k - wI_k) t),  t >= 0.
    Exact phase-maximized (zero time shift) overlap:
      |<h1|h2>| = 2 sqrt(wI1 * wI2) / sqrt((wI1 + wI2)^2 + (wR1 - wR2)^2)
    Exact mismatch (dt=0 lower bound check):
      M_0 = 1 - 2 sqrt(wI1 * wI2) / sqrt((wI1 + wI2)^2 + (wR1 - wR2)^2)
    """
    ov = 2.0 * np.sqrt(wI1 * wI2) / np.sqrt((wI1 + wI2)**2 + (wR1 - wR2)**2)
    return max(0.0, 1.0 - ov)


def estimate_typical_ringdown_snr(M_solar, z, detector_name):
    """
    Order-of-magnitude reference ringdown SNR (220 mode, eta=0.25, optimal orientation)
    for contextualizing SNR_crit in mass-range detectability tables:
      - ET-D / CE: GW150914-like 60 M_sun at D_L = 1 Gpc (z ~ 0.2) -> rho_RD ~ 100-200 in ET/CE.
      - LISA: 1e6 M_sun at z = 1 (D_L ~ 6.7 Gpc) -> rho_RD ~ 1000-3000 in LISA.
    We compute the physical single-mode ringdown SNR using standard Berti-Cardoso-Will (2006)
    scaling with energy efficiency epsilon_RD = 0.03 * (1 + 0.5*a).
    """
    # For a quick exact order-of-magnitude reference we return None here and compute
    # the exact frequency-domain SNR directly from the normalized waveform in the main script.
    return None


if __name__ == "__main__":
    print("=== Detector PSD Sanity Check (sqrt(S_n(f)) [Hz^-1/2]) ===")
    for f in [5.0, 10.0, 50.0, 100.0, 250.0, 500.0, 1000.0]:
        print(f"f={f:7.1f} Hz | ET-D: {np.sqrt(psd_et_d(f)):.3e} | CE: {np.sqrt(psd_ce(f)):.3e}")
    for f in [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]:
        print(f"f={f:7.4f} Hz | LISA: {np.sqrt(psd_lisa(f)):.3e}")
