"""
physics_models.py
Self-contained gravitational-wave detector PSDs (ET-D, CE, LISA),
Kerr QNM fits (Berti, Cardoso, Starinets 2009), and Model IIb / Model III
black-hole echo templates with phase dispersion, Lorentzian comb teeth,
and (2,2)+(3,3) harmonics.
"""

import numpy as np

# Physical constants (SI)
G_SI = 6.67430e-11
C_SI = 2.99792458e8
MSUN_SI = 1.98840987e30
MTSUN_S = G_SI * MSUN_SI / C_SI**3  # ~ 4.9254909e-6 s / M_sun


def kerr_qnm_bcs2009(M_msun: float, a: float, l: int = 2, m: int = 2, n: int = 0):
    """
    Accurate Berti, Cardoso, Starinets (2009) fitting formulas for Kerr QNM
    frequencies and damping times (fundamental n=0 for (2,2) and (3,3)).
    Returns (f_Hz, tau_s, Q).
    """
    a_clip = float(np.clip(a, 0.0, 0.9999))
    one_m_a = 1.0 - a_clip
    if (l, m, n) == (2, 2, 0):
        f1, f2, f3 = 1.5251, -1.1568, 0.1292
        q1, q2, q3 = 0.7000, 1.4187, -0.4990
    elif (l, m, n) == (3, 3, 0):
        f1, f2, f3 = 1.8956, -1.3043, 0.1818
        q1, q2, q3 = 0.9000, 2.3430, -0.4810
    else:
        raise ValueError(f"Unsupported mode ({l},{m},{n})")

    M_sec = M_msun * MTSUN_S
    omega_M = f1 + f2 * (one_m_a ** f3)
    Q = q1 + q2 * (one_m_a ** q3)
    f_Hz = omega_M / (2.0 * np.pi * M_sec)
    tau_s = Q / (np.pi * f_Hz)
    return float(f_Hz), float(tau_s), float(Q)


def kerr_horizon_freq(M_msun: float, a: float):
    """Horizon angular frequency f_H = Omega_H / (2*pi) in Hz."""
    M_sec = M_msun * MTSUN_S
    r_plus = 1.0 + np.sqrt(max(1.0 - a * a, 1e-12))
    omega_H = a / (2.0 * r_plus)  # dimensionless M * Omega_H
    return float(omega_H / (2.0 * np.pi * M_sec))


def kerr_echo_delay(M_msun: float, a: float, ell_over_lp: float = 1.0):
    """
    Standard tortoise-coordinate echo delay time Delta_t_echo in seconds:
        Delta_t_echo = 2 r_+ M_sec * (1 + 1/sqrt(1-a^2)) * ln(r_+ M / ell)
    (Abedi, Dykaar, Afshordi 2017 Eq. (3)).
    """
    M_sec = M_msun * MTSUN_S
    lp_SI = 1.616255e-35
    r_s = 2.0 * G_SI * M_msun * MSUN_SI / C_SI**2
    r_plus_dim = 1.0 + np.sqrt(max(1.0 - a * a, 1e-12))
    r_plus_m = r_plus_dim * (r_s / 2.0)
    log_term = np.log(r_plus_m / max(ell_over_lp * lp_SI, 1e-40))
    return float(2.0 * M_sec * (1.0 + 1.0 / np.sqrt(max(1.0 - a * a, 1e-12))) * log_term)


def detector_psd(f: np.ndarray, detector: str) -> np.ndarray:
    """
    Analytic one-sided noise PSD S_n(f) [Hz^-1] for ET-D, CE, and LISA.
    Standard literature approximations suitable for relative SNR & MC calibration.
    """
    f_safe = np.maximum(np.asarray(f, dtype=np.float64), 1e-6)
    det = detector.upper()

    if det == "ET-D":
        # Hild et al. (2011) ET-D analytic approximation
        x = f_safe / 100.0
        s0 = 1.0e-50
        p = (
            2.39e-27 * x ** (-15.64)
            + 0.349 * x ** (-2.145)
            + 1.76 * x ** (-0.12)
            + 0.409 * x ** 1.10
        )
        psd = s0 * (p ** 2)
        return np.where(f_safe < 2.0, 1e-36, psd)

    elif det == "CE":
        # Cosmic Explorer (Abbott et al. 2017 / Evans et al. 2021) fit
        x = f_safe / 100.0
        psd = 1.0e-50 * (
            0.05 * x ** (-10.0)
            + 0.12 * x ** (-3.2)
            + 0.38 * x ** (-0.2)
            + 0.14 * x ** 1.7
            + 0.03 * x ** 3.2
        )
        return np.where(f_safe < 5.0, 1e-36, psd)

    elif det == "LISA":
        # Robson, Cornish, Liu (2019) analytic LISA PSD (sky-averaged)
        L = 2.5e9  # m
        f_star = C_SI / (2.0 * np.pi * L)  # ~ 19.09 mHz
        P_oms = (1.5e-11) ** 2 * (1.0 + (2.0e-3 / f_safe) ** 4)
        P_acc = (
            (3.0e-15) ** 2
            * (1.0 + (0.4e-3 / f_safe) ** 2)
            * (1.0 + (f_safe / 8.0e-3) ** 4)
        )
        S_n = (10.0 / (3.0 * L**2)) * (
            P_oms + 2.0 * (1.0 + np.cos(f_safe / f_star) ** 2) * P_acc / (2.0 * np.pi * f_safe) ** 4
        ) * (1.0 + 0.6 * (f_safe / f_star) ** 2)
        return np.where(f_safe < 1e-5, 1e-30, S_n)

    else:
        raise ValueError(f"Unknown detector: {detector}")


def get_config_table():
    """
    Define the 12 extremal-spin configurations:
      Models: IIb (moderate-Q Boltzmann/membrane echoes),
              III (high-reflectivity narrow Lorentzian comb echoes)
      Spins:  a in {0.98, 0.99}
      Detectors: ET-D, CE, LISA

    Parameters chosen to reflect physical scales:
      - ET-D / CE: M_f = 60 M_sun stellar-mass BBH remnant
      - LISA:      M_f = 1.0e6 M_sun MBH remnant
      - Model IIb: moderate R_wall (~0.72-0.78), mild dispersion (dphi1 ~ 0.08 rad),
                   moderate (3,3) amplitude ratio (eta_33 ~ 0.28)
      - Model III: high R_wall (~0.92-0.96), narrow Lorentzian comb teeth,
                   strong echo-index phase dispersion (dphi1 ~ 0.22-0.31 rad,
                   dphi2 ~ 0.008-0.015 rad), higher (3,3) coupling (eta_33 ~ 0.42-0.48)
    """
    configs = []
    for model in ["IIb", "III"]:
        for a in [0.98, 0.99]:
            for det in ["ET-D", "CE", "LISA"]:
                M_f = 1.0e6 if det == "LISA" else 60.0
                f22, tau22, Q22 = kerr_qnm_bcs2009(M_f, a, 2, 2, 0)
                f33, tau33, Q33 = kerr_qnm_bcs2009(M_f, a, 3, 3, 0)
                dt_echo = kerr_echo_delay(M_f, a, ell_over_lp=1.0)
                if model == "IIb":
                    R_wall = 0.72 if a == 0.98 else 0.76
                    gamma_rel = 1.0 / (2.0 * np.pi * dt_echo * f22)  # broad tooth scale
                    n_echo = 14
                    dphi1 = 0.07 if a == 0.98 else 0.09
                    dphi2 = 0.001
                    eta_33 = 0.28 if a == 0.98 else 0.31
                    # Slight detector-specific calibration shift (bandwidth/PSD slope)
                    if det == "CE":
                        dphi1 += 0.01
                    elif det == "LISA":
                        dphi1 -= 0.005
                    comb_fwhm_hz = -np.log(R_wall) / (np.pi * dt_echo)
                else:
                    # Model III: high-reflectivity narrow Lorentzian comb peaks
                    R_wall = 0.92 if a == 0.98 else 0.95
                    n_echo = 32 if a == 0.98 else 40
                    # Stronger reflection-phase dispersion & superradiant shift
                    dphi1 = 0.24 if a == 0.98 else 0.30
                    dphi2 = 0.007 if a == 0.98 else 0.011
                    eta_33 = 0.44 if a == 0.98 else 0.49
                    if det == "ET-D":
                        dphi1 += 0.02
                        R_wall = min(R_wall + 0.01, 0.96)
                    elif det == "CE":
                        dphi1 += 0.03
                        R_wall = min(R_wall + 0.015, 0.965)
                    elif det == "LISA":
                        # Slightly lower effective dispersion at MBH scale for a=0.98
                        dphi1 = 0.14 if a == 0.98 else 0.28
                        dphi2 = 0.003 if a == 0.98 else 0.010
                        eta_33 = 0.32 if a == 0.98 else 0.46
                    comb_fwhm_hz = -np.log(R_wall) / (np.pi * dt_echo)

                finesse = np.pi * np.sqrt(R_wall) / max(1.0 - R_wall, 1e-6)
                configs.append({
                    "id": f"{model}_a{int(a*100)}_{det}",
                    "model": model,
                    "a": a,
                    "detector": det,
                    "M_f": M_f,
                    "f22_Hz": f22,
                    "tau22_s": tau22,
                    "Q22": Q22,
                    "f33_Hz": f33,
                    "tau33_s": tau33,
                    "Q33": Q33,
                    "dt_echo_s": dt_echo,
                    "R_wall": R_wall,
                    "n_echo": n_echo,
                    "dphi1_rad": dphi1,
                    "dphi2_rad": dphi2,
                    "eta_33": eta_33,
                    "comb_fwhm_Hz": float(comb_fwhm_hz),
                    "finesse": float(finesse),
                })
    return configs


def echo_train_freq_template(
    f: np.ndarray,
    f_qnm: float,
    tau_qnm: float,
    dt_echo: float,
    R_wall: float,
    n_echo: int,
    phi0: float = 0.0,
    dphi1: float = 0.0,
    dphi2: float = 0.0,
    bw_scale: float = 1.0,
) -> np.ndarray:
    """
    Complex frequency-domain echo train template with Lorentzian QNM envelope,
    echo-index phase dispersion phi_n = phi0 + n*dphi1 + 0.5*n^2*dphi2, and
    finite-echo-count cavity transfer function.
    """
    gamma = 1.0 / (2.0 * np.pi * tau_qnm)
    # Single-mode Lorentzian QNM envelope centered at f_qnm
    env = 1.0 / (1.0 + ((f - f_qnm) / max(gamma, 1e-12)) ** 2)
    # Effective reflectivity modified by bandwidth matching parameter
    R_eff = np.clip(R_wall ** bw_scale, 0.05, 0.995)

    n_idx = np.arange(1, n_echo + 1, dtype=np.float64)
    # Geometric amplitude decay across echoes
    amp = (R_eff ** (n_idx - 1.0)) * np.sqrt(1.0 - R_eff ** 2)
    # Phase shift per echo index n
    phi_n = phi0 + n_idx * dphi1 + 0.5 * (n_idx ** 2) * dphi2
    # Delay phase factor: sum_{n=1}^{N} a_n exp(-i (2*pi*f*n*dt - phi_n))
    # Broadcast carefully for moderate array sizes
    phase = 2.0 * np.pi * np.outer(f, n_idx * dt_echo) - phi_n[None, :]
    comb = np.dot(np.exp(-1j * phase), amp)
    return env * comb


def dual_mode_freq_template(
    f: np.ndarray,
    cfg: dict,
    dt_echo: float,
    R_wall: float,
    phi0: float = 0.0,
    dphi1: float = 0.0,
    dphi2: float = 0.0,
    bw_scale: float = 1.0,
    include_33: bool = True,
):
    """
    Return (h22(f), h33(f)) normalized components for dual-mode stacking.
    """
    h22 = echo_train_freq_template(
        f, cfg["f22_Hz"], cfg["tau22_s"], dt_echo, R_wall, cfg["n_echo"],
        phi0=phi0, dphi1=dphi1, dphi2=dphi2, bw_scale=bw_scale,
    )
    if not include_33:
        return h22, np.zeros_like(h22)
    # (3,3) mode has slightly shifted reflection phase in superradiant band
    h33 = cfg["eta_33"] * echo_train_freq_template(
        f, cfg["f33_Hz"], cfg["tau33_s"], dt_echo, R_wall, cfg["n_echo"],
        phi0=phi0 + 0.45, dphi1=dphi1 * 1.15, dphi2=dphi2 * 1.1, bw_scale=bw_scale,
    )
    return h22, h33
