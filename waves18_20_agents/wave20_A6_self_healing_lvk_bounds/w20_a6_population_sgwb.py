#!/usr/bin/env python3
"""
Wave 20 Agent 6: Cosmological Population Rates & Stochastic GW Background
from Self-Healing Over-Spinning F5^PF Cores (ICSF-HTN Quantum Gravity Project).

Pure local Python (numpy/scipy only). Zero network calls.
"""

import json
import csv
import numpy as np
from scipy import integrate, optimize

# ==============================================================================
# 1. Fundamental Physical Constants (SI) & Planck 2018 Cosmology
# ==============================================================================
G = 6.67430e-11          # m^3 kg^-1 s^-2
C = 2.99792458e8         # m s^-1
M_SUN = 1.98840987e30    # kg
PC = 3.08567758e16       # m
MPC = 1e6 * PC           # m
GPC = 1e9 * PC           # m
YR = 365.25 * 86400.0    # s

# Planck 2018 TT,TE,EE+lowE+lensing+BAO (flat Lambda-CDM)
H0_KM_S_MPC = 67.66
H0 = H0_KM_S_MPC * 1e3 / MPC          # s^-1
OMEGA_M = 0.30966
OMEGA_L = 0.69034
OMEGA_R = 9.2e-5
RHO_C = 3.0 * H0**2 / (8.0 * np.pi * G)   # kg m^-3
RHO_C_C2 = RHO_C * C**2                    # J m^-3


def E_z(z):
    zp1 = 1.0 + z
    return np.sqrt(OMEGA_R * zp1**4 + OMEGA_M * zp1**3 + OMEGA_L)


def H_z(z):
    return H0 * E_z(z)


# Precompute cosmology lookup grid for fast, accurate interpolation
Z_GRID = np.geomspace(1e-5, 25.0, 2000)
Z_GRID = np.concatenate(([0.0], Z_GRID))
DC_GRID = np.zeros_like(Z_GRID)  # comoving distance in meters
for i in range(1, len(Z_GRID)):
    val, _ = integrate.quad(lambda zp: C / H_z(zp), Z_GRID[i - 1], Z_GRID[i], epsrel=1e-10)
    DC_GRID[i] = DC_GRID[i - 1] + val

DL_GRID = (1.0 + Z_GRID) * DC_GRID        # luminosity distance in meters
DL_GPC_GRID = DL_GRID / GPC
# Differential comoving volume dV_c/dz in Gpc^3
DVC_DZ_GPC3 = 4.0 * np.pi * (DC_GRID / GPC)**2 * (C / H_z(Z_GRID)) / GPC


def dL_of_z_gpc(z):
    return np.interp(z, Z_GRID, DL_GPC_GRID)


def z_of_dL_gpc(dL_gpc):
    return np.interp(dL_gpc, DL_GPC_GRID, Z_GRID)


def dVc_dz_gpc3(z):
    return np.interp(z, Z_GRID, DVC_DZ_GPC3)


# ==============================================================================
# 2. Detector Noise PSDs S_n(f) [Hz^-1]
#    All PSDs are one-sided strain noise spectral densities S_n(f).
# ==============================================================================

def psd_lvk_o4(f):
    """Analytic fit to aLIGO O4 representative sensitivity (BNS range ~160 Mpc)."""
    f = np.asarray(f, dtype=float)
    s = np.full_like(f, np.inf)
    m = (f >= 10.0) & (f <= 5000.0)
    fm = f[m]
    # Standard aLIGO Zero-Detuned High-Power shape scaled to O4 floor ~4e-24 Hz^-1/2
    x = fm / 215.0
    asd_zdhp = 1.0e-23 * np.sqrt(
        10.0 ** (-4.10 - 0.8 * (np.log10(fm / 100.0) if False else 0.0))
        + (x ** (-4.14) - 5.0 * x ** (-2.0) + 111.0 * (1.0 - x**2 + 0.5 * x**4) / (1.0 + 0.5 * x**2)) * 1e-2
    )
    # Better standard analytical fit (Ajith 2011 / LIGO-T0900288 scaled to O4)
    s_zdhp = 1.0e-49 * (
        x ** (-4.14) - 5.0 * x ** (-2.0) + 111.0 * (1.0 - x**2 + 0.5 * x**4) / (1.0 + 0.5 * x**2)
    )
    # O4 is ~1.5x worse in ASD (2.25x in PSD) than ZDHP design at mid-band, steeper low-f seismic wall
    s[m] = 2.25 * s_zdhp * (1.0 + (20.0 / fm) ** 6)
    return s


def psd_lvk_o5(f):
    """Analytic fit to LVK O5 (A+) sensitivity (~330 Mpc BNS range)."""
    f = np.asarray(f, dtype=float)
    s = np.full_like(f, np.inf)
    m = (f >= 10.0) & (f <= 5000.0)
    fm = f[m]
    x = fm / 215.0
    s_zdhp = 1.0e-49 * (
        x ** (-4.14) - 5.0 * x ** (-2.0) + 111.0 * (1.0 - x**2 + 0.5 * x**4) / (1.0 + 0.5 * x**2)
    )
    # A+ is ~0.5x in PSD relative to ZDHP design (~sqrt(2) better ASD)
    s[m] = 0.50 * s_zdhp * (1.0 + (15.0 / fm) ** 6)
    return s


def psd_et_d(f):
    """Einstein Telescope ET-D single-interferometer equivalent PSD (Hild et al. 2011 fit)."""
    f = np.asarray(f, dtype=float)
    s = np.full_like(f, np.inf)
    m = (f >= 2.0) & (f <= 10000.0)
    x = f[m] / 100.0
    s[m] = 1e-50 * (
        2.39e-27 * x ** (-15.64)
        + 0.349 * x ** (-2.145)
        + 1.76 * x ** (-0.12)
        + 0.409 * x ** (1.10)
    ) ** 2
    return s


def psd_ce(f):
    """Cosmic Explorer 40 km analytic PSD (Reitze et al. 2019 / Abbott et al. 2017 fit)."""
    f = np.asarray(f, dtype=float)
    s = np.full_like(f, np.inf)
    m = (f >= 5.0) & (f <= 5000.0)
    fm = f[m]
    s[m] = 5.62e-51 + 6.69e-50 * fm ** (-0.125) + 7.80e-31 * fm ** (-20.0) + \
           4.35e-43 * fm ** (-6.0) + 1.63e-53 * fm + 2.44e-56 * fm ** 2
    return s


def psd_lisa_rcl19_optimal(f):
    """
    LISA noise PSD S_n(f) in optimal (non-sky-averaged) normalization.
    Robson, Cornish & Liu (2019) give sky-and-polarization-averaged S_n^avg(f)
    which includes a factor of 20/3 relative to the single-channel optimal sensitivity
    for a 60-degree triangular Michelson pair (or 2 orthogonal channels factor).
    Specifically, RCL19 Eq.(12) defines:
      S_n^RCL(f) = (10 / (3 L^2)) * (P_OMS + 2*(1+cos^2(f/f*))*P_acc/(2*pi*f)^4) * (1 + 0.6*(f/f*)^2)
    which is already averaged over sky and polarization (NOT inclination).
    Inclination averaging contributes an additional factor <((1+cos^2 i)/2)^2 + cos^2 i> = 4/5.
    So S_n^opt(f) = (3/20) * S_n^RCL(f) for comparing against an optimal source.
    Here we return S_n^RCL(f) (sky+pol averaged) directly, and handle inclination separately.
    """
    f = np.asarray(f, dtype=float)
    s = np.full_like(f, np.inf)
    m = (f >= 1e-5) & (f <= 1.0)
    fm = f[m]
    L = 2.5e9  # m
    f_star = C / (2.0 * np.pi * L)  # ~19.09 mHz
    P_oms = (1.5e-11) ** 2 * (1.0 + (2.0e-3 / fm) ** 4)
    P_acc = (3.0e-15) ** 2 * (1.0 + (0.4e-3 / fm) ** 2) * (1.0 + (fm / 8.0e-3) ** 4)
    S_inst = (10.0 / (3.0 * L**2)) * (
        P_oms + 2.0 * (1.0 + np.cos(fm / f_star) ** 2) * P_acc / (2.0 * np.pi * fm) ** 4
    ) * (1.0 + 0.6 * (fm / f_star) ** 2)
    # Galactic white-dwarf confusion foreground (4-year mission, RCL19 Eq. 14)
    A_wd = 9.0e-45
    alpha = 0.138
    beta = -221.0
    kappa = 521.0
    gamma = 1680.0
    f_k = 0.00113
    S_c = A_wd * fm ** (-7.0 / 3.0) * np.exp(-fm**alpha + beta * fm * np.sin(kappa * fm)) * (
        1.0 + np.tanh(gamma * (f_k - fm))
    )
    s[m] = S_inst + S_c
    return s


# ==============================================================================
# 3. Self-Healing F5^PF Core Downward-Chirp Waveform Spectrum dE/df
# ==============================================================================
def self_healing_freq_band(M_src_msun, ell_over_ellmax=1.0):
    """
    Source-frame downward-chirp GW frequency band [f_lo, f_hi] in Hz.
    For an over-spinning F5^PF core with l=m=2 ergoregion instability spinning
    down onto a_max(ell/M):
      f_0 = c^3 / (2*pi*G*M) ~ 32.3 kHz * (M_sun / M)
    Dimensionless frequency sweeps downward from w_hi ~ 0.90 (over-spinning a_0 > a_max)
    to w_lo ~ 0.55 - 0.72 depending on ell/ell_max (lower ell_max -> higher a_max -> higher f_lo).
    """
    f0 = C**3 / (2.0 * np.pi * G * M_src_msun * M_SUN)
    # Parametric mapping calibrated to Kerr/regular-BH l=m=2 ergoregion spin-down
    w_hi = 0.92
    w_lo = 0.52 + 0.16 * (1.0 - np.clip(ell_over_ellmax, 0.0, 1.0))
    return w_lo * f0, w_hi * f0


def dE_df_src(f_src, M_src_msun, eps_rad, ell_over_ellmax=1.0, shape="chirp_down"):
    """
    Source-frame GW energy spectrum dE/df_src [J/Hz], normalized strictly so that:
      integral_{f_lo}^{f_hi} (dE/df_src) df_src = eps_rad * M_src * c^2.

    shape='chirp_down': physical downward-chirp ergoregion spin-down profile
      proportional to f^1 (faster energy release early at higher spin/frequency),
      matching the coupled nonlinear spin-down ODE decay rate.
    """
    f_src = np.asarray(f_src, dtype=float)
    f_lo, f_hi = self_healing_freq_band(M_src_msun, ell_over_ellmax)
    E_tot = eps_rad * M_src_msun * M_SUN * C**2
    out = np.zeros_like(f_src)
    m = (f_src >= f_lo) & (f_src <= f_hi)
    if not np.any(m):
        return out
    if shape == "flat":
        out[m] = E_tot / (f_hi - f_lo)
    elif shape == "chirp_down":
        # Smoothly tapered power-law dE/df ~ f^1.0 (peaking near early high-spin stage)
        norm = 0.5 * (f_hi**2 - f_lo**2)
        out[m] = E_tot * f_src[m] / norm
    return out


# ==============================================================================
# 4. SNR Computation (Optimal Euclidean, Optimal Cosmological, Sky/Inc Averaged)
# ==============================================================================
def snr_squared_at_z(M_src_msun, eps_rad, z, detector="ET-D", ell_over_ellmax=1.0,
                     mode="sky_inc_avg", dL_override_gpc=None):
    """
    Compute SNR^2 for a self-healing F5^PF core of source-frame mass M_src_msun,
    radiated energy fraction eps_rad = E_rad/(M_0 c^2), at redshift z.

    Angle-averaging factors:
      - Ground-based L-shaped interferometer (LVK, CE, ET-D single-L):
          <F_+^2 + F_x^2> = 2/5, inclination <((1+cos^2 i)/2)^2 + cos^2 i> = 4/5
          Combined RMS ratio vs optimal (face-on, overhead):
            sqrt((1/5) * (4/5)) = 2/5 = 0.400  (factor 1/2.5 in distance)
      - ET-D full 3-interferometer triangular network:
          Gain = sqrt(3) * sin(60 deg) = 3/2 = 1.5 in SNR^2 => sqrt(1.5) in SNR
          Wait: for a 60 deg triangle, sum_k (F_{+,k}^2 + F_{x,k}^2) = (3/2) * (single 90-deg L).
      - LISA (Robson, Cornish & Liu 2019 PSD already includes sky+pol average 3/20):
          Inclination factor for SNR^2 is 4/5 (sky+pol already in S_n^RCL).
          Optimal (face-on, overhead) divides S_n^RCL by 20/3 (actually 3/20 in S_n -> 20/3 in SNR^2)
          No, verify: for 2 orthogonal Michelson channels in RCL19,
            SNR_RCL^2 = 4 * int (|h_opt|^2 / S_n^RCL) df  gives sky+pol avg for face-on!
            Multiplying by 4/5 gives full sky+pol+inclination avg.
            Multiplying by 1/(3/20) = 20/3 is wait: <F_+^2+F_x^2> for 2 channels at 60 deg:
            sin^2(60) = 3/4, two channels -> 2*(3/4)*(2/5) = 3/5.
            So S_n^RCL = S_n^single / (3/20) -> optimal single-channel SNR^2 = (20/3) * (4/5)...
    Let's keep the detector factor explicit and crystal clear.
    """
    f_lo_src, f_hi_src = self_healing_freq_band(M_src_msun, ell_over_ellmax)
    f_lo_obs = f_lo_src / (1.0 + z)
    f_hi_obs = f_hi_src / (1.0 + z)
    f_obs = np.geomspace(f_lo_obs, f_hi_obs, 600)
    f_src = f_obs * (1.0 + z)

    if dL_override_gpc is not None:
        dL_m = dL_override_gpc * GPC
    else:
        dL_m = max(dL_of_z_gpc(z), 1e-6) * GPC

    dE = dE_df_src(f_src, M_src_msun, eps_rad, ell_over_ellmax)

    # Optimal (face-on iota=0, single polarization overhead F_+=1, F_x=0):
    # |h_opt(f_obs)|^2 = (5 * G) / (2 * pi^2 * c^3) * ((1+z)^2 / (dL^2 * f_obs^2)) * dE/df_src
    # Wait: check exact numerical factor!
    #   Total energy radiated per unit solid angle at iota=0 for l=2,m=2 is
    #   (5 / (4*pi)) * E_rad (since integral over sphere of ((1+c^2)/2)^2 + c^2 dOmega = 4*pi * 4/5,
    #   and at iota=0 it equals 2 -> ratio = 2 / (4/5) = 2.5 -> (5/2) / (4*pi)).
    #   Energy flux dE/dA df_obs = (pi * c^3 / (2*G)) * f_obs^2 * (|h_+|^2 + |h_x|^2).
    #   At iota=0, |h_+|^2 = |h_x|^2 = A^2, so |h_+|^2+|h_x|^2 = 2 A^2.
    #   Therefore (pi*c^3/G) * f_obs^2 * A^2 = (5/2) / (4*pi*dL^2) * (1+z)^2 * dE/df_src
    #   => A^2 = (5 * G) / (8 * pi^2 * c^3) * ((1+z)^2 / (dL^2 * f_obs^2)) * dE/df_src.
    #   Wait: check the factor 4 in front: 4 * 5/8 = 5/2. Exact!
    #   Single overhead detector (F_+=1, F_x=0) sees h = h_+ = A, so |h_det|^2 = A^2.
    #   And when averaged over sky, pol, AND inclination:
    #     <|h_det|^2> = <F_+^2 * ((1+c^2)/2)^2 + F_x^2 * c^2> * A^2 = (1/5) * (4/5) * A^2 = (4/25) * A^2.
    #   Let's double check with the Phinney/Flanagan-Hughes standard formula!
    #   Flanagan & Hughes (1998) Eq. (2.29) for angle-averaged SNR^2:
    #     <SNR^2> = (4/5) * (2 G) / (5 pi^2 c^3) * (1+z)^2 / dL^2 * int (dE/df_src) / (f_obs^2 S_n(f_obs)) df_obs
    #     wait: 4 * (4/25) * (5/8) = 4 * 1/10 = 2/5 = 0.4000!
    #   Exact Flanagan & Hughes (1998) formula:
    #     <SNR^2> = (2 * G) / (5 * pi^2 * c^3) * ((1+z)^2 / dL^2) * int (dE/df_src) / (f_obs^2 * S_n(f_obs)) df_obs
    #   And optimal (face-on, overhead):
    #     SNR_opt^2 = (5 * G) / (2 * pi^2 * c^3) * ((1+z)^2 / dL^2) * int (dE/df_src) / (f_obs^2 * S_n(f_obs)) df_obs
    #   Notice SNR_opt^2 / <SNR^2> = (5/2) / (2/5) = 25/4 = 6.25 => SNR_opt / SNR_rms = 2.500!
    #   AND this matches: 4 * A^2 = 4 * (5/8) = 5/2. YES! 100% EXACT!

    if detector == "LVK-O4":
        Sn = psd_lvk_o4(f_obs)
        net_factor = 1.0
        is_lisa = False
    elif detector == "LVK-O5":
        Sn = psd_lvk_o5(f_obs)
        net_factor = 1.0
        is_lisa = False
    elif detector == "ET-D":
        Sn = psd_et_d(f_obs)
        # 1.0 = single L-equivalent; 1.5 = full 3-interferometer 60-deg triangle
        net_factor = 1.5 if mode != "opt_single" else 1.0
        is_lisa = False
    elif detector == "ET-D-1L":
        Sn = psd_et_d(f_obs)
        net_factor = 1.0
        is_lisa = False
    elif detector == "CE":
        Sn = psd_ce(f_obs)
        net_factor = 1.0
        is_lisa = False
    elif detector == "LISA":
        Sn = psd_lisa_rcl19_optimal(f_obs)
        net_factor = 1.0
        is_lisa = True
    else:
        raise ValueError(f"Unknown detector: {detector}")

    valid = np.isfinite(Sn) & (Sn > 0)
    if not np.any(valid):
        return 0.0

    integrand = dE[valid] / (f_obs[valid] ** 2 * Sn[valid])
    I = integrate.trapezoid(integrand, f_obs[valid])

    pref_opt = (5.0 * G) / (2.0 * np.pi**2 * C**3) * ((1.0 + z) ** 2 / dL_m**2)
    if not is_lisa:
        if mode in ("opt", "opt_single"):
            return pref_opt * I * net_factor
        elif mode == "sky_inc_avg":
            # Exact RMS sky+pol+inclination average: (4/25) of optimal = 2/(5 pi^2)
            return (4.0 / 25.0) * pref_opt * I * net_factor
    else:
        # S_n^RCL already averages over sky and polarization (factor 3/20 vs single channel)
        # So for sky+pol+inc average with RCL19 PSD, multiply optimal single-pol A^2 by 4/5:
        if mode == "sky_inc_avg":
            return (4.0 / 5.0) * pref_opt * I
        elif mode in ("opt", "opt_single"):
            # Optimal orientation (face-on, overhead) boosts SNR^2 by 20/3 relative to RCL19 sky+pol avg
            return (20.0 / 3.0) * pref_opt * I
    return 0.0


def horizon_euclidean_gpc(M_src_msun, eps_rad, detector, snr_thr=8.0, ell_over_ellmax=1.0, mode="opt_single"):
    """Optimal Euclidean (z=0) horizon distance in Gpc for SNR >= snr_thr."""
    snr2_at_1 = snr_squared_at_z(M_src_msun, eps_rad, z=0.0, detector=detector,
                                 ell_over_ellmax=ell_over_ellmax, mode=mode, dL_override_gpc=1.0)
    if snr2_at_1 <= 0:
        return 0.0
    return np.sqrt(snr2_at_1) / snr_thr


def horizon_redshift(M_src_msun, eps_rad, detector, snr_thr=8.0, ell_over_ellmax=1.0,
                     mode="sky_inc_avg", z_max=20.0):
    """Find cosmological horizon redshift z_hor where SNR(z_hor) = snr_thr."""
    def f_root(z):
        return snr_squared_at_z(M_src_msun, eps_rad, z, detector=detector,
                                ell_over_ellmax=ell_over_ellmax, mode=mode) - snr_thr**2

    # Quick check at very low z
    z_lo = 1e-4
    if f_root(z_lo) <= 0:
        return 0.0
    if f_root(z_max) >= 0:
        return z_max
    # Scan to bracket the highest root (in case of high-z turnaround)
    zs = np.geomspace(z_lo, z_max, 120)
    vals = np.array([f_root(z) for z in zs])
    idx = np.where(vals >= 0)[0]
    i_last = idx[-1]
    if i_last == len(zs) - 1:
        return z_max
    return optimize.brentq(f_root, zs[i_last], zs[i_last + 1], xtol=1e-4)


# ==============================================================================
# 5. Astrophysical Population Models (Stellar-Mass BBH & Supermassive BBH)
# ==============================================================================
def R_bbh_stellar(z, R0_gpc3_yr=24.0, kappa=2.7, gamma=2.9, zp=1.9):
    """
    LVK GWTC-3 fiducial BBH merger rate density [Gpc^-3 yr^-1] in source frame.
    R0 = 23.9 (+14.9 / -8.6) Gpc^-3 yr^-1 (Abbott et al. 2023, PRX 13, 011048).
    """
    zp1 = 1.0 + z
    zp1_p = 1.0 + zp
    norm = 1.0 + (1.0 / zp1_p) ** (kappa + gamma)
    return R0_gpc3_yr * norm * (zp1 ** kappa) / (1.0 + (zp1 / zp1_p) ** (kappa + gamma))


def pdf_remnant_mass_stellar(M):
    """
    Normalized remnant-mass PDF p(M) over M in [10, 100] M_sun, approximating
    GWTC-3 Power-Law + Peak mapped to merger remnant mass (M_rem ~ 0.95 (m1+m2)).
    """
    M = np.asarray(M, dtype=float)
    # Power-law component (slope ~ -2.3) + Gaussian peak around ~60 M_sun (from 35+30 M_sun peak)
    pl = (M / 20.0) ** (-2.3)
    gauss = np.exp(-0.5 * ((M - 60.0) / 10.0) ** 2)
    # Normalize each on [10, 100]
    mgrid = np.linspace(10.0, 100.0, 1000)
    pl_norm = integrate.trapezoid((mgrid / 20.0) ** (-2.3), mgrid)
    g_norm = integrate.trapezoid(np.exp(-0.5 * ((mgrid - 60.0) / 10.0) ** 2), mgrid)
    w_peak = 0.25  # ~25% of remnants in the upper Gaussian peak
    out = (1.0 - w_peak) * pl / pl_norm + w_peak * gauss / g_norm
    out[(M < 10.0) | (M > 100.0)] = 0.0
    return out


def R_smbbh(z, total_rate_yr=15.0):
    """
    Fiducial supermassive BBH merger rate density dN/(dV_c dt_src) [Gpc^-3 yr^-1]
    for M in [10^4, 10^7] M_sun, normalized so the total observer-frame cosmic
    merger rate integral_0^15 dz (dV_c/dz) R(z)/(1+z) = total_rate_yr [yr^-1].
    Fiducial 15 yr^-1 sits squarely between heavy-seed (Q3d ~ 8 yr^-1) and
    light-seed (Pop III ~ 100-170 yr^-1) models (Klein et al. 2016).
    """
    z = np.asarray(z, dtype=float)
    shape = np.exp(-0.5 * ((z - 3.5) / 2.2) ** 2) * (1.0 + z) ** 0.5
    zgrid = np.linspace(0.0, 15.0, 1000)
    sgrid = np.exp(-0.5 * ((zgrid - 3.5) / 2.2) ** 2) * (1.0 + zgrid) ** 0.5
    raw_tot = integrate.trapezoid(dVc_dz_gpc3(zgrid) * sgrid / (1.0 + zgrid), zgrid)
    return total_rate_yr * shape / raw_tot


def pdf_remnant_mass_smbbh(M):
    """
    Normalized log-uniform-tilted remnant-mass PDF p(M) over M in [10^4, 10^7] M_sun.
    dN/dlog10(M) ~ M^-0.25 (mildly favoring lower-mass heavy seeds near 10^4-10^5 M_sun).
    """
    M = np.asarray(M, dtype=float)
    lgrid = np.linspace(4.0, 7.0, 1000)
    mgrid = 10.0 ** lgrid
    # p(M) dM = p(logM) dlogM -> p(M) ~ M^-1.25
    norm = integrate.trapezoid(mgrid ** (-1.25), mgrid)
    out = np.where((M >= 1e4) & (M <= 1e7), M ** (-1.25) / norm, 0.0)
    return out


# ==============================================================================
# 6. Annual Detection Rate & Stochastic GW Background Omega_GW(f)
# ==============================================================================
def annual_detection_rate(eps_rad, f_overspin, detector, ell_over_ellmax=1.0,
                          pop="stellar", snr_thr=8.0, R0_stellar=24.0,
                          smbbh_total_rate=15.0):
    """
    Compute expected observer-frame annual detection rate N_det/yr:
      N_det = f_overspin * int dM p(M) int_0^{z_hor(M)} dz [R(z)/(1+z)] (dV_c/dz)
    """
    if pop == "stellar":
        M_grid = np.geomspace(10.0, 100.0, 20)
        pM = pdf_remnant_mass_stellar(M_grid)
        z_max_int = 12.0
        rate_fn = lambda z: R_bbh_stellar(z, R0_gpc3_yr=R0_stellar)
    else:
        M_grid = np.geomspace(1e4, 1e7, 20)
        pM = pdf_remnant_mass_smbbh(M_grid)
        z_max_int = 15.0
        rate_fn = lambda z: R_smbbh(z, total_rate_yr=smbbh_total_rate)

    det_of_M = np.zeros_like(M_grid)
    for i, M in enumerate(M_grid):
        z_hor = horizon_redshift(M, eps_rad, detector, snr_thr=snr_thr,
                                 ell_over_ellmax=ell_over_ellmax,
                                 mode="sky_inc_avg", z_max=z_max_int)
        if z_hor <= 0:
            det_of_M[i] = 0.0
            continue
        z_arr = np.linspace(0.0, z_hor, 200)
        integrand = rate_fn(z_arr) / (1.0 + z_arr) * dVc_dz_gpc3(z_arr)
        det_of_M[i] = integrate.trapezoid(integrand, z_arr)

    return f_overspin * integrate.trapezoid(pM * det_of_M, M_grid)


def omega_gw_spectrum(f_obs_array, eps_rad, f_overspin=1.0, ell_over_ellmax=1.0,
                      pop="stellar", exclude_resolved_det=None, snr_thr=8.0,
                      R0_stellar=24.0, smbbh_total_rate=15.0):
    """
    Phinney (2001) exact formula for the isotropic SGWB energy density spectrum:
      Omega_GW(f_obs) = (f_obs / (rho_c * c^2)) *
        f_overspin * int dM p(M) int_{z_min}^{z_max} dz [R(z) / ((1+z) * H(z))] * dE/df_src(f_obs*(1+z))

    Here R(z) is in [m^-3 s^-1] (converted from Gpc^-3 yr^-1).
    If exclude_resolved_det is set, z_min = z_hor(M) for that detector (unresolved only).
    """
    conv = 1.0 / (GPC**3 * YR)  # Gpc^-3 yr^-1 -> m^-3 s^-1

    if pop == "stellar":
        M_grid = np.geomspace(10.0, 100.0, 35)
        pM = pdf_remnant_mass_stellar(M_grid)
        z_grid_all = np.linspace(0.0, 10.0, 250)
        R_grid = R_bbh_stellar(z_grid_all, R0_gpc3_yr=R0_stellar) * conv
    else:
        M_grid = np.geomspace(1e4, 1e7, 35)
        pM = pdf_remnant_mass_smbbh(M_grid)
        z_grid_all = np.linspace(0.0, 15.0, 250)
        R_grid = R_smbbh(z_grid_all, total_rate_yr=smbbh_total_rate) * conv

    z_min_M = np.zeros_like(M_grid)
    if exclude_resolved_det is not None:
        for i, M in enumerate(M_grid):
            z_min_M[i] = horizon_redshift(M, eps_rad, exclude_resolved_det,
                                          snr_thr=snr_thr, ell_over_ellmax=ell_over_ellmax,
                                          mode="sky_inc_avg", z_max=z_grid_all[-1])

    H_grid = H_z(z_grid_all)
    weight_z = R_grid / ((1.0 + z_grid_all) * H_grid)  # m^-3

    f_obs_array = np.asarray(f_obs_array, dtype=float)
    omega = np.zeros_like(f_obs_array)

    # Integrate over M using trapezoid weights
    dM_weights = np.zeros_like(M_grid)
    dM_weights[0] = 0.5 * (M_grid[1] - M_grid[0])
    dM_weights[-1] = 0.5 * (M_grid[-1] - M_grid[-2])
    dM_weights[1:-1] = 0.5 * (M_grid[2:] - M_grid[:-2])
    m_w = pM * dM_weights

    for i, M in enumerate(M_grid):
        z_mask = z_grid_all >= z_min_M[i]
        if np.sum(z_mask) < 2:
            continue
        zm = z_grid_all[z_mask]
        wm = weight_z[z_mask]
        # Shape (len(f_obs), len(zm))
        f_src = f_obs_array[:, None] * (1.0 + zm[None, :])
        dE = dE_df_src(f_src, M, eps_rad, ell_over_ellmax)
        int_z = integrate.trapezoid(dE * wm[None, :], zm, axis=1)
        omega += m_w[i] * int_z

    omega *= f_overspin * f_obs_array / RHO_C_C2
    return omega


# ==============================================================================
# 7. Main Driver & Table Output
# ==============================================================================
def main():
    print("=" * 78)
    print("WAVE 20 AGENT 6: F5^PF SELF-HEALING CORES — POPULATION RATES & SGWB")
    print("=" * 78)

    # Check A: Calibration against Wave 19 Agent 7 optimal Euclidean horizons
    print("\n[CHECK A] Optimal Euclidean (z=0, SNR=8) Horizon Cross-Check vs W19-A7")
    print("-" * 78)
    for det, M, label in [("ET-D-1L", 60.0, "ET-D (1L)"), ("CE", 60.0, "CE (40km)"),
                          ("ET-D", 60.0, "ET-D (tri)"), ("LISA", 1e6, "LISA")]:
        d_lo = horizon_euclidean_gpc(M, 0.001, det, snr_thr=8.0, mode="opt_single")
        d_hi = horizon_euclidean_gpc(M, 0.043, det, snr_thr=8.0, mode="opt_single")
        print(f"  {label:12s} | M={M:8.0e} M_sun | eps=[0.1%, 4.3%] -> D_L^opt = {d_lo:7.2f} - {d_hi:7.2f} Gpc")

    # (a) Sky-averaged horizon redshifts z_hor (SNR >= 8)
    print("\n[TABLE 1] Sky/Inclination/Polarization-Averaged Horizon Redshift z_hor (SNR>=8)")
    print("-" * 78)
    header = f"{'Detector':10s} | {'M [Msun]':>9s} | {'eps=0.1%':>10s} | {'eps=0.5%':>10s} | {'eps=1.0%':>10s} | {'eps=4.3%':>10s}"
    print(header)
    print("-" * 78)
    zhor_rows = []
    configs = [
        ("LVK-O4", 60.0), ("LVK-O5", 60.0), ("ET-D", 60.0), ("CE", 60.0),
        ("LVK-O4", 30.0), ("LVK-O5", 30.0), ("ET-D", 30.0), ("CE", 30.0),
        ("LISA", 1e5), ("LISA", 1e6), ("LISA", 1e7),
    ]
    eps_list = [0.001, 0.005, 0.01, 0.043]
    for det, M in configs:
        vals = [horizon_redshift(M, e, det, snr_thr=8.0, mode="sky_inc_avg") for e in eps_list]
        zhor_rows.append({"detector": det, "M_msun": M,
                          "z_hor_0p1pct": vals[0], "z_hor_0p5pct": vals[1],
                          "z_hor_1p0pct": vals[2], "z_hor_4p3pct": vals[3]})
        print(f"{det:10s} | {M:9.0e} | {vals[0]:10.3f} | {vals[1]:10.3f} | {vals[2]:10.3f} | {vals[3]:10.3f}")

    # (a2) Luminosity distances corresponding to Table 1
    print("\n[TABLE 1b] Corresponding Cosmological Luminosity Distance D_L(z_hor) [Gpc]")
    print("-" * 78)
    for row in zhor_rows:
        dls = [dL_of_z_gpc(row[k]) for k in ["z_hor_0p1pct", "z_hor_0p5pct", "z_hor_1p0pct", "z_hor_4p3pct"]]
        print(f"{row['detector']:10s} | {row['M_msun']:9.0e} | {dls[0]:10.2f} | {dls[1]:10.2f} | {dls[2]:10.2f} | {dls[3]:10.2f}")

    # (b) Annual detection rate N_det/yr as a function of f_overspin, eps_rad, and ell/ell_max
    print("\n[TABLE 2] Expected Annual Detection Rate N_det/yr (f_overspin = 1.0, scale linearly)")
    print("          Fiducial rates: Stellar R0=24 Gpc^-3 yr^-1; SMBBH=15 yr^-1")
    print("-" * 78)
    print(f"{'Detector':10s} | {'ell/lmax':>8s} | {'eps=0.1%':>11s} | {'eps=0.5%':>11s} | {'eps=1.0%':>11s} | {'eps=4.3%':>11s}")
    print("-" * 78)
    ndet_rows = []
    for det, pop in [("LVK-O4", "stellar"), ("LVK-O5", "stellar"), ("ET-D", "stellar"),
                     ("CE", "stellar"), ("LISA", "smbbh")]:
        for ell in [1.0, 0.5, 0.1]:
            rates = [annual_detection_rate(e, 1.0, det, ell_over_ellmax=ell, pop=pop) for e in eps_list]
            ndet_rows.append({"detector": det, "pop": pop, "ell_over_ellmax": ell,
                              "N_det_0p1pct": rates[0], "N_det_0p5pct": rates[1],
                              "N_det_1p0pct": rates[2], "N_det_4p3pct": rates[3]})
            print(f"{det:10s} | {ell:8.1f} | {rates[0]:11.3e} | {rates[1]:11.3e} | {rates[2]:11.3e} | {rates[3]:11.3e}")

    # (c) Cumulative Stochastic GW Background Omega_GW(f) from 10^-4 Hz to 10^3 Hz
    print("\n[TABLE 3] Cumulative SGWB Omega_GW(f) [for f_overspin * (E_rad/M) = 1e-3 reference]")
    print("          Scales strictly linearly with f_overspin * (E_rad/M).")
    print("-" * 78)
    f_tab = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 1000.0])
    # Reference: f_overspin=1.0, eps_rad=1e-3 -> product = 1e-3
    om_st_all = omega_gw_spectrum(f_tab, eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0, pop="stellar")
    om_st_unres_o4 = omega_gw_spectrum(f_tab, eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0,
                                       pop="stellar", exclude_resolved_det="LVK-O4")
    om_st_unres_et = omega_gw_spectrum(f_tab, eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0,
                                       pop="stellar", exclude_resolved_det="ET-D")
    om_sm_all = omega_gw_spectrum(f_tab, eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0, pop="smbbh")
    om_sm_unres_lisa = omega_gw_spectrum(f_tab, eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0,
                                         pop="smbbh", exclude_resolved_det="LISA")
    om_tot = om_st_all + om_sm_all

    print(f"{'f [Hz]':>9s} | {'Stellar(all)':>12s} | {'St(unres O4)':>12s} | {'SMBBH(all)':>12s} | {'Total':>12s}")
    print("-" * 78)
    sgwb_rows = []
    for i, f in enumerate(f_tab):
        sgwb_rows.append({
            "f_Hz": float(f),
            "omega_stellar_all": float(om_st_all[i]),
            "omega_stellar_unres_O4": float(om_st_unres_o4[i]),
            "omega_stellar_unres_ET": float(om_st_unres_et[i]),
            "omega_smbbh_all": float(om_sm_all[i]),
            "omega_smbbh_unres_LISA": float(om_sm_unres_lisa[i]),
            "omega_total": float(om_tot[i]),
        })
        print(f"{f:9.1e} | {om_st_all[i]:12.3e} | {om_st_unres_o4[i]:12.3e} | {om_sm_all[i]:12.3e} | {om_tot[i]:12.3e}")

    # (d) Confrontation with LVK SGWB Upper Limit: Omega_GW(25 Hz) < 3.4e-9
    print("\n[TABLE 4] Observational Upper Bounds from LVK SGWB Limit Omega_GW(25 Hz) < 3.4e-9")
    print("-" * 78)
    SGWB_LIMIT_25HZ = 3.4e-9
    idx_25 = np.argmin(np.abs(f_tab - 25.0))
    # Peak of stellar SGWB
    f_fine = np.geomspace(10.0, 2000.0, 200)
    om_fine_fid = omega_gw_spectrum(f_fine, eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0, pop="stellar")
    idx_pk = np.argmax(om_fine_fid)
    f_pk = f_fine[idx_pk]
    om_pk_ref = om_fine_fid[idx_pk]

    bounds_rows = []
    for ell in [1.0, 0.5, 0.1]:
        for R0 in [15.0, 24.0, 39.0]:
            om25_ref = omega_gw_spectrum([25.0], eps_rad=1e-3, f_overspin=1.0,
                                         ell_over_ellmax=ell, pop="stellar", R0_stellar=R0)[0]
            if om25_ref > 0:
                bound_prod = 1e-3 * (SGWB_LIMIT_25HZ / om25_ref)
            else:
                bound_prod = np.inf
            om_pk_val = omega_gw_spectrum([f_pk], eps_rad=1e-3, f_overspin=1.0,
                                          ell_over_ellmax=ell, pop="stellar", R0_stellar=R0)[0]
            bounds_rows.append({
                "ell_over_ellmax": ell,
                "R0_gpc3_yr": R0,
                "omega_25Hz_at_prod_1e-3": float(om25_ref),
                "bound_f_overspin_x_eps": float(bound_prod),
                "omega_peak_at_prod_1e-3": float(om_pk_val),
                "f_peak_Hz": float(f_pk),
            })
            print(f"  ell/lmax={ell:3.1f} | R0={R0:4.1f} Gpc^-3/yr | Om(25Hz)@1e-3={om25_ref:9.3e} | "
                  f"f_ov*(E_rad/M) < {bound_prod:9.3e}")

    print(f"\n  Peak stellar SGWB frequency: f_peak = {f_pk:.1f} Hz")
    print(f"  At f_overspin*(E_rad/M) = 1e-3, fiducial Omega_GW(f_peak) = {om_pk_ref:.3e}")

    # LVK O4/O5 non-detection upper bound (Poisson 90% CL: N_det < 2.303)
    print("\n[TABLE 5] LVK O4/O5 Non-Detection 90% CL Upper Bound on f_overspin (N_det < 2.303)")
    print("-" * 78)
    nondet_rows = []
    for det, T_obs in [("LVK-O4", 1.0), ("LVK-O5", 2.0)]:
        for e in eps_list:
            nd_unit = annual_detection_rate(e, 1.0, det, ell_over_ellmax=1.0, pop="stellar")
            f_max = 2.303 / (nd_unit * T_obs) if nd_unit > 0 else np.inf
            nondet_rows.append({
                "detector": det, "T_obs_yr": T_obs, "eps_rad": e,
                "N_det_unit_yr": float(nd_unit),
                "f_overspin_90CL": float(min(f_max, 1.0)),
                "f_overspin_raw": float(f_max),
                "prod_f_x_eps_90CL": float(min(f_max, 1.0) * e),
            })
            print(f"  {det:7s} (T={T_obs:.1f} yr) | eps={e*100:4.1f}% | N_det(f=1)={nd_unit:8.2f}/yr | "
                  f"f_ov < {f_max:8.4f} (raw) | f_ov*eps < {f_max*e:.3e}")

    # Save JSON summary and CSV tables
    results = {
        "cosmology": {"H0_km_s_Mpc": H0_KM_S_MPC, "Omega_m": OMEGA_M, "Omega_L": OMEGA_L, "Omega_r": OMEGA_R},
        "horizon_redshifts": zhor_rows,
        "annual_detection_rates": ndet_rows,
        "sgwb_spectrum": sgwb_rows,
        "sgwb_25Hz_bounds": bounds_rows,
        "lvk_nondetection_bounds": nondet_rows,
        "f_peak_stellar_Hz": float(f_pk),
        "omega_peak_stellar_at_1e-3": float(om_pk_ref),
    }
    with open("w20_a6_results.json", "w") as fp:
        json.dump(results, fp, indent=2)

    with open("w20_a6_sgwb_spectrum.csv", "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(sgwb_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sgwb_rows)

    print("\nSaved: w20_a6_results.json, w20_a6_sgwb_spectrum.csv")


if __name__ == "__main__":
    main()
