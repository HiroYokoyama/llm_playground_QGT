#!/usr/bin/env python3
"""
Wave 19 Agent 7: Nonlinear Ergoregion Instability Spin-Down, Horizon Reformation,
and Gravitational-Wave Transient Strain for Horizonless Rotating F5^PF.

Pure local Python (numpy/scipy only; zero network calls).
Anchors strictly to W16-A8, W17-A8, W18-A2 values:
  - Horizon limit: at a = 0.99, l_max / M = 0.030183
  - Growth rate: at a_0 = 0.99, l / M = 0.05, Im(wM) = +1.24e-5
    (tau_inst = 8.065e4 M ~ 3.97 s at 10 M_sun)
"""

import json
import numpy as np
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
# Fundamental constants (SI)
# ---------------------------------------------------------------------------
G_SI = 6.67430e-11        # m^3 kg^-1 s^-2
C_SI = 2.99792458e8       # m s^-1
M_SUN_KG = 1.98847e30     # kg
PC_M = 3.08567758149137e16  # m
MPC_M = 1.0e6 * PC_M      # m
GPC_M = 1.0e9 * PC_M      # m
T_SUN_S = G_SI * M_SUN_KG / C_SI**3   # 4.925490947641267e-6 s
E_SUN_J = M_SUN_KG * C_SI**2          # 1.78709e47 J

# ---------------------------------------------------------------------------
# W16-A8 / W17-A8 / W18-A2 Anchor Constants
# ---------------------------------------------------------------------------
A_ANCHOR = 0.99
L_MAX_ANCHOR = 0.030183
L_INST_ANCHOR = 0.05
IM_WM_ANCHOR = 1.24e-5
M_MODE = 2  # Dominant quadrupolar co-rotating mode (l_mode = m = 2)

# Calibrated horizon-existence limit coefficients so a_max(L_MAX_ANCHOR) = 0.99
C2_QUAD = (1.0 - A_ANCHOR) / (L_MAX_ANCHOR**2)            # 10.97677...
C1_LIN = (1.0 - A_ANCHOR) / L_MAX_ANCHOR                  # 0.331312...
CS_SQRT = (1.0 - A_ANCHOR**2) / (L_MAX_ANCHOR**2)         # 21.84377...


def a_max_horizon(lam, model="quadratic"):
    """Exact-anchored horizon-existence spin limit a_max(l/M)."""
    if model == "quadratic":
        return max(0.0, 1.0 - C2_QUAD * lam**2)
    elif model == "linear":
        return max(0.0, 1.0 - C1_LIN * lam)
    elif model == "sqrt":
        return float(np.sqrt(max(0.0, 1.0 - CS_SQRT * lam**2)))
    else:
        raise ValueError(f"Unknown a_max model: {model}")


def omega_R_M(a, lam, model="quadratic", scale=0.65):
    """
    Real dimensionless frequency Re(wM) of the dominant unstable (L=2, m=2) mode.
    For rapidly rotating horizonless compact objects, ergoregion modes sit near
    scale * m * Omega_eff(a), with Omega_eff ~ a / (2 * (1 + sqrt(max(0, 1 - a^2)))).
    At a = 0.99, scale = 0.65 gives Re(wM) = 0.5639 (f_GW ~ 1822 Hz at 10 M_sun).
    """
    omega_eff = a / (2.0 * (1.0 + np.sqrt(max(1e-8, 1.0 - min(a, 1.0)**2))))
    return scale * M_MODE * omega_eff


def im_omega_M(a, lam, model="quadratic", p_exp=2.0, q_exp=1.0):
    """
    Phenomenological superradiant / ergoregion instability growth rate Im(wM)(a, l/M),
    calibrated EXACTLY to Im(wM)(0.99, 0.05) = +1.24e-5 (W18-A2).

    Physics:
      - Strictly vanishes when a <= a_max(lam) (horizon forms and quenches instability).
      - Increases smoothly with horizonless spin excess delta_a = a - a_max(lam)
        and with overall ergoregion spin factor a (vanishes as a -> 0).
    """
    amax = a_max_horizon(lam, model=model)
    da = a - amax
    if da <= 0.0:
        return 0.0

    amax_ref = a_max_horizon(L_INST_ANCHOR, model=model)
    da_ref = A_ANCHOR - amax_ref
    if da_ref <= 0.0:
        return 0.0

    # Smooth scaling anchored exactly at (0.99, 0.05)
    # Factor (da / da_ref)^p_exp gives quenching near horizon; (a / A_ANCHOR)^q_exp
    # accounts for shrinking ergoregion at lower spin.
    rate = IM_WM_ANCHOR * (da / da_ref)**p_exp * (a / A_ANCHOR)**q_exp
    return max(0.0, float(rate))


# ---------------------------------------------------------------------------
# Detector Power Spectral Densities S_n(f) [Hz^-1]
# ---------------------------------------------------------------------------
def S_n_ETD(f):
    """
    Einstein Telescope (ET-D) analytic PSD fit (Hild et al. 2011 approximation).
    Valid roughly for 2 Hz <= f <= 5000 Hz. Returns inf outside band.
    """
    f = np.asarray(f, dtype=float)
    out = np.full_like(f, np.inf)
    mask = (f >= 1.5) & (f <= 6000.0)
    x = f[mask] / 100.0
    # Standard ET-D sensitivity fit (S_n^{1/2} in Hz^-1/2; S_0 ~ 1e-50 Hz^-1)
    asd = 1.0e-25 * (
        2.39e-27 * x**(-15.64)
        + 0.349 * x**(-2.145)
        + 1.76 * x**(-0.12)
        + 0.409 * x**(1.10)
    )
    out[mask] = asd**2
    return out


def S_n_CE(f):
    """
    Cosmic Explorer 40 km analytic PSD fit (Abbott et al. 2017 / Reitze et al. 2019).
    Matches ASD ~ 2.6e-25 Hz^-1/2 at 100 Hz, ~ 2.8e-25 at 300 Hz, ~ 1.3e-24 at 1.8 kHz.
    Valid roughly for 5 Hz <= f <= 5000 Hz.
    """
    f = np.asarray(f, dtype=float)
    out = np.full_like(f, np.inf)
    mask = (f >= 5.0) & (f <= 6000.0)
    fm = f[mask]
    s_n = 1.0e-50 * (
        (fm / 18.0)**(-12.0) * 5.0e1
        + (fm / 60.0)**(-3.0) * 6.0
        + 5.5
        + (fm / 600.0)**(2.2) * 1.5e1
    )
    out[mask] = s_n
    return out


def S_n_LISA(f):
    """
    LISA sky-averaged sensitivity S_n(f) from Robson, Cornish & Liu (2019) Eq. (13).
    Includes instrumental noise (OMS + acceleration) + galactic confusion approximation.
    Valid roughly for 1e-5 Hz <= f <= 1 Hz.
    """
    f = np.asarray(f, dtype=float)
    out = np.full_like(f, np.inf)
    mask = (f >= 1.0e-5) & (f <= 1.0)
    fm = f[mask]
    L = 2.5e9  # m
    f_star = 19.09e-3  # Hz

    P_oms = (1.5e-11)**2 * (1.0 + (2.0e-3 / fm)**4)
    P_acc = (3.0e-15)**2 * (1.0 + (0.4e-3 / fm)**2) * (1.0 + (fm / 8.0e-3)**4)
    S_inst = (10.0 / (3.0 * L**2)) * (
        P_oms + 2.0 * (1.0 + np.cos(fm / f_star)**2) * P_acc / (2.0 * np.pi * fm)**4
    ) * (1.0 + 0.6 * (fm / f_star)**2)

    # 4-year Galactic binary confusion noise fit
    A_gal = 9.0e-45
    alpha = 0.138
    beta = -221.0
    kappa = 521.0
    gamma = 1680.0
    fk = 0.00113
    S_c = A_gal * fm**(-7.0 / 3.0) * np.exp(-fm**alpha + beta * fm * np.sin(kappa * fm)) * (
        1.0 + np.tanh(gamma * (fk - fm))
    )
    out[mask] = S_inst + S_c
    return out


# ---------------------------------------------------------------------------
# Coupled Nonlinear ODE Evolution (Dimensionless units: M_0 = 1, G = c = 1)
# ---------------------------------------------------------------------------
def simulate_spindown(
    lam_0,
    a_0=0.99,
    M0_solar=10.0,
    E_sat_frac=1.0e-3,
    E_seed_frac=1.0e-12,
    amax_model="quadratic",
    wR_scale=0.65,
    p_exp=2.0,
    q_exp=1.0,
    t_max_M=2.0e8,
):
    """
    Integrate coupled quasi-linear/nonlinear ODEs in geometric units (M_0 = 1):
      y = [M, J, E_mode, E_rad]
      dE_mode/dt = 2 * w_I * E_mode - F_GW
      dM/dt      = -2 * w_I * E_mode
      dJ/dt      = -(m / w_R) * (2 * w_I * E_mode)
      dE_rad/dt  = F_GW
    with nonlinear saturation closure:
      F_GW = 2 * w_I * E_mode * (E_mode / (E_sat_frac * M))
    Total energy conservation: d(M + E_mode + E_rad)/dt = 0 identically.
    """
    J_0 = a_0  # since M_0 = 1
    y0 = [1.0, J_0, E_seed_frac, 0.0]

    def rhs(t, y):
        M, J, E_mode, E_rad = y
        M = max(M, 1e-6)
        E_mode = max(E_mode, 0.0)
        a = J / (M * M)
        lam = lam_0 / M

        wI_M = im_omega_M(a, lam, model=amax_model, p_exp=p_exp, q_exp=q_exp)
        wI = wI_M / M
        wR_M = omega_R_M(a, lam, model=amax_model, scale=wR_scale)
        wR = wR_M / M

        P_ext = 2.0 * wI * E_mode
        E_sat = E_sat_frac * M
        F_GW = P_ext * (E_mode / E_sat) if E_sat > 0.0 else 0.0

        dM_dt = -P_ext
        dJ_dt = -(M_MODE / wR) * P_ext if wR > 0.0 else 0.0
        dEm_dt = P_ext - F_GW
        dErad_dt = F_GW
        return [dM_dt, dJ_dt, dEm_dt, dErad_dt]

    def event_horizon(t, y):
        M, J, _, _ = y
        M = max(M, 1e-6)
        a = J / (M * M)
        lam = lam_0 / M
        return a - a_max_horizon(lam, model=amax_model)

    event_horizon.terminal = True
    event_horizon.direction = -1

    # Check if initially already has a horizon
    if a_0 <= a_max_horizon(lam_0, model=amax_model):
        return {
            "status": "INITIAL_HORIZON",
            "lam_0": lam_0, "a_0": a_0, "M0_solar": M0_solar,
            "horizon_formed": True, "t_final_M": 0.0,
        }

    # Integrate with adaptive stiff/non-stiff solver
    sol = solve_ivp(
        rhs,
        (0.0, t_max_M),
        y0,
        method="RK45",
        rtol=1e-9,
        atol=1e-13,
        events=event_horizon,
        max_step=t_max_M / 500.0,
    )

    t_M = sol.t
    M_arr, J_arr, Em_arr, Erad_arr = sol.y
    a_arr = J_arr / (M_arr**2)
    lam_arr = lam_0 / M_arr

    # Reconstruct time-series of derived quantities
    wR_M_arr = np.array([omega_R_M(a, l, model=amax_model, scale=wR_scale) for a, l in zip(a_arr, lam_arr)])
    wI_M_arr = np.array([im_omega_M(a, l, model=amax_model, p_exp=p_exp, q_exp=q_exp) for a, l in zip(a_arr, lam_arr)])
    wI_arr = wI_M_arr / M_arr
    wR_arr = wR_M_arr / M_arr
    P_ext_arr = 2.0 * wI_arr * Em_arr
    F_GW_arr = P_ext_arr * (Em_arr / (E_sat_frac * M_arr))

    # Physical unit conversions
    t_unit_s = M0_solar * T_SUN_S
    t_s = t_M * t_unit_s
    f_GW_Hz = wR_arr / (2.0 * np.pi * t_unit_s)

    # Gravitational-wave strain amplitude h_0(t) at fiducial D_L = 1 Gpc
    # Quadrupolar power relation: F_GW = (c^3 / (16 pi G)) * (2 pi f_GW)^2 * D_L^2 * <h_+^2 + h_x^2>
    # For optimal inclination (face-on) circularly polarized m=2 mode: <h_+^2 + h_x^2> = h_0^2
    # => h_0 = (2 / (omega_GW * D_L)) * sqrt(4 * G * F_GW_SI / c^3)
    # In geometric units (G=c=1): F_GW is dimensionless, omega_GW = wR_arr / t_unit_s
    # Note: (G * F_GW_SI / c^3) = F_GW_geom * (G * M_0 / c^2) * (1 / t_unit_s)?
    # Better directly: F_GW_SI = F_GW_geom * (c^5 / G), so:
    # h_0 = (4 * G * F_GW_SI / c^3)^(1/2) / (omega_GW * D_L)
    #     = 2 * sqrt(F_GW_geom) * c / (omega_GW_SI * D_L)
    # Wait: exact relation for h_+ = h_0 cos(wt), h_x = h_0 sin(wt):
    #   dE/dt = (c^3 / (16 pi G)) * D_L^2 * (4 pi) * <hdot_+^2 + hdot_x^2>  (with sin^2/cos^2 angle avg 2/5)
    # More precisely, angle-averaged luminosity for l=2,m=2 GW with face-on amplitude h_0:
    #   L_GW = (c^3 / (10 G)) * D_L^2 * omega_GW^2 * h_0^2  (Maggiore Vol. 1, Eq. 3.74 / 4.24)
    # Check: dE/dt_dOmega = (c^3 / (16 pi G)) * R^2 * ((1+cos^2 i)^2/4 + cos^2 i) * (h_0^2/2) * omega^2
    # Integral over dOmega of ((1+cos^2 i)^2/4 + cos^2 i) = 2 pi * integral_{-1}^1 (1/4 + 3/2 u^2 + 1/4 u^4) du
    #   = 2 pi * (1/2 + 1 + 1/10) = 2 pi * 8/5 = 16 pi / 5.
    # So L_GW = (c^3 / (16 pi G)) * R^2 * (16 pi / 5) * (h_0^2 / 2) * omega^2 = (c^3 / (10 G)) * R^2 * omega^2 * h_0^2!
    # Therefore: h_0 = sqrt(10 * G * L_GW / (c^3 * R^2 * omega^2)) = sqrt(10 * F_GW_geom) * (c / (omega_SI * D_L)).
    # In terms of dimensionless M_0: c / (omega_SI * D_L) = (G M_0 / c^2) / (D_L * wR_arr).
    D_1Gpc = GPC_M
    R_g = G_SI * (M0_solar * M_SUN_KG) / C_SI**2  # gravitational radius [m]
    h0_1Gpc = np.sqrt(10.0 * np.maximum(F_GW_arr, 0.0)) * (R_g / D_1Gpc) / np.maximum(wR_arr, 1e-12)

    # Optimal matched-filter SNR^2 = 4 * integral (|h_tilde(f)|^2 / S_n(f)) df
    # By Parseval's theorem for a quasi-monochromatic transient with slowly varying f_GW(t):
    #   SNR^2 = (2 / 5) * 4 * integral (h_0(t)^2 / S_n(f_GW(t))) dt   (sky- & inclination-avg)
    # Wait: for optimal (face-on, overhead) single-interferometer:
    #   integral 2 * |h_+(f)|^2 df = integral h_+(t)^2 dt = (1/2) integral h_0(t)^2 dt
    #   => SNR_opt^2 = 2 * integral (h_0(t)^2 / S_n(f_GW(t))) dt.
    # For ET (3 nested 60-deg interferometers, geometric factor sqrt(3/2)*sin(60) = 3/2? Actually ET-D PSD
    # is for a single L-shaped detector or full triangle; using standard single-detector SNR formula here
    # and noting sky-averaging factor ~ 1/2.26 gives conservative, transparent horizon distances).
    def compute_DL_horizon(psd_func, snr_thresh=8.0):
        Sn = psd_func(f_GW_Hz)
        integrand = np.where(np.isfinite(Sn), (h0_1Gpc**2) / Sn, 0.0)
        snr2_1Gpc = 2.0 * np.trapezoid(integrand, t_s)
        if snr2_1Gpc <= 0.0:
            return 0.0
        return float(np.sqrt(snr2_1Gpc) / snr_thresh)  # in Gpc

    DL_ETD_Gpc = compute_DL_horizon(S_n_ETD, snr_thresh=8.0)
    DL_CE_Gpc = compute_DL_horizon(S_n_CE, snr_thresh=8.0)
    DL_LISA_Gpc = compute_DL_horizon(S_n_LISA, snr_thresh=8.0)

    # Burst duration (FWHM and 90% energy duration T90)
    peak_idx = int(np.argmax(h0_1Gpc))
    h0_peak_1Gpc = float(h0_1Gpc[peak_idx])
    f_peak_Hz = float(f_GW_Hz[peak_idx])
    t_peak_s = float(t_s[peak_idx])
    F_GW_peak_geom = float(F_GW_arr[peak_idx])

    above_half = np.where(h0_1Gpc >= 0.5 * h0_peak_1Gpc)[0]
    t_fwhm_s = float(t_s[above_half[-1]] - t_s[above_half[0]]) if len(above_half) > 1 else 0.0

    E_tot_rad = float(Erad_arr[-1])
    if E_tot_rad > 0.0:
        cdf = Erad_arr / E_tot_rad
        i05 = int(np.searchsorted(cdf, 0.05))
        i95 = int(np.searchsorted(cdf, 0.95))
        T90_s = float(t_s[min(i95, len(t_s)-1)] - t_s[min(i05, len(t_s)-1)])
    else:
        T90_s = 0.0

    # Conservation check
    E_cons_err = float(np.max(np.abs((M_arr + Em_arr + Erad_arr) - (1.0 + E_seed_frac))))

    # Final state and asymptotic horizon-approach diagnostics
    horizon_formed = len(sol.t_events[0]) > 0
    amax_arr = np.array([a_max_horizon(l, model=amax_model) for l in lam_arr])
    da_arr = a_arr - amax_arr
    da_0 = float(da_arr[0])
    da_f = float(da_arr[-1])
    frac_shed = 1.0 - (da_f / da_0) if da_0 > 0.0 else 1.0
    idx_99 = np.where(da_arr <= 0.01 * da_0)[0]
    t_99_s = float(t_s[idx_99[0]]) if len(idx_99) > 0 else float("inf")
    M_f = float(M_arr[-1])
    J_f = float(J_arr[-1])
    a_f = float(a_arr[-1])
    lam_f = float(lam_arr[-1])
    amax_f = float(amax_arr[-1])
    Em_f = float(Em_arr[-1])
    Erad_f = float(Erad_arr[-1])
    t_f_M = float(t_M[-1])
    t_f_s = float(t_s[-1])

    if horizon_formed:
        status = "HORIZON_CROSSED"
    elif frac_shed >= 0.99:
        status = "ASYMP_HORIZON_99%"
    else:
        status = "SLOW_SPINDOWN"

    return {
        "status": status,
        "horizon_formed": horizon_formed,
        "lam_0": lam_0,
        "a_0": a_0,
        "M0_solar": M0_solar,
        "E_sat_frac": E_sat_frac,
        "amax_model": amax_model,
        "wR_scale": wR_scale,
        "p_exp": p_exp,
        "t_final_M": t_f_M,
        "t_final_s": t_f_s,
        "t_99_s": t_99_s,
        "t_peak_s": t_peak_s,
        "M_final_frac": M_f,
        "dM_frac": 1.0 - M_f,
        "a_final": a_f,
        "lam_final": lam_f,
        "amax_final": amax_f,
        "da_final": da_f,
        "frac_da_shed": frac_shed,
        "E_mode_final_frac": Em_f,
        "E_rad_frac": Erad_f,
        "E_rad_erg": Erad_f * M0_solar * E_SUN_J * 1.0e7,
        "F_GW_peak_geom": F_GW_peak_geom,
        "h0_peak_1Gpc": h0_peak_1Gpc,
        "h0_peak_100Mpc": h0_peak_1Gpc * 10.0,
        "f_start_Hz": float(f_GW_Hz[0]),
        "f_peak_Hz": f_peak_Hz,
        "f_final_Hz": float(f_GW_Hz[-1]),
        "t_fwhm_s": t_fwhm_s,
        "T90_s": T90_s,
        "DL_ETD_Gpc": DL_ETD_Gpc,
        "DL_CE_Gpc": DL_CE_Gpc,
        "DL_LISA_Gpc": DL_LISA_Gpc,
        "E_cons_err": E_cons_err,
        "n_steps": int(len(t_M)),
        "tau_inst_0_M": (1.0 / im_omega_M(a_0, lam_0, model=amax_model, p_exp=p_exp, q_exp=q_exp)),
        "tau_inst_0_s": (1.0 / im_omega_M(a_0, lam_0, model=amax_model, p_exp=p_exp, q_exp=q_exp)) * t_unit_s,
    }


def main():
    print("=" * 90)
    print("WAVE 19 AGENT 7: F5^PF NONLINEAR ERGOREGION SPIN-DOWN & HORIZON REFORMATION")
    print("=" * 90)

    # Verify exact W18-A2 anchor
    wI_check = im_omega_M(0.99, 0.05)
    tau_10_check = (1.0 / wI_check) * 10.0 * T_SUN_S
    print(f"Anchor check: a_max(0.030183) = {a_max_horizon(0.030183):.6f} (target 0.990000)")
    print(f"Anchor check: Im(wM)(0.99, 0.05) = {wI_check:.4e} (target 1.2400e-05)")
    print(f"Anchor check: tau_inst(10 M_sun) = {tau_10_check:.3f} s (target ~4.0 s)")
    print(f"Calibrated a_max constants: C2_quad={C2_QUAD:.4f}, C1_lin={C1_LIN:.4f}, Cs_sqrt={CS_SQRT:.4f}")
    print(
        f"Detector ASD sanity check [Hz^-1/2]: "
        f"ET-D(100Hz)={np.sqrt(S_n_ETD(100.0)):.2e}, ET-D(300Hz)={np.sqrt(S_n_ETD(300.0)):.2e}, ET-D(1.8kHz)={np.sqrt(S_n_ETD(1800.0)):.2e} | "
        f"CE(100Hz)={np.sqrt(S_n_CE(100.0)):.2e}, CE(300Hz)={np.sqrt(S_n_CE(300.0)):.2e}, CE(1.8kHz)={np.sqrt(S_n_CE(1800.0)):.2e} | "
        f"LISA(18mHz)={np.sqrt(S_n_LISA(0.018)):.2e}"
    )
    print("-" * 90)

    # 1. Baseline 3x3 grid: l/M_0 in {0.035, 0.05, 0.10}, M_0 in {10, 60, 1e6} M_sun
    lams = [0.035, 0.05, 0.10]
    masses = [10.0, 60.0, 1.0e6]
    baseline_results = []

    for lam0 in lams:
        for M0 in masses:
            res = simulate_spindown(
                lam_0=lam0, a_0=0.99, M0_solar=M0,
                E_sat_frac=1.0e-3, E_seed_frac=1.0e-12,
                amax_model="quadratic", wR_scale=0.65,
                p_exp=2.0, q_exp=1.0, t_max_M=2.0e8,
            )
            baseline_results.append(res)

    print("\n--- TABLE 1: BASELINE SPIN-DOWN & HORIZON REFORMATION (a_0=0.99, E_sat/M=1e-3, quad a_max, p=2) ---")
    hdr = f"{'l/M0':>6} {'M0[Msun]':>9} {'Status':>17} {'t_99[s]':>10} {'a_f':>7} {'l/M_f':>7} {'da_f':>9} {'dM/M':>8} {'E_rad/M':>9} {'E_err':>9}"
    print(hdr)
    for r in baseline_results:
        print(
            f"{r['lam_0']:6.3f} {r['M0_solar']:9.0f} {r['status']:>17} {r['t_99_s']:10.3e} "
            f"{r['a_final']:7.4f} {r['lam_final']:7.4f} {r['da_final']:9.2e} "
            f"{r['dM_frac']:8.4f} {r['E_rad_frac']:9.2e} {r['E_cons_err']:9.2e}"
        )

    print("\n--- TABLE 2: GW TRANSIENT SIGNATURES & OPTIMAL HORIZON DISTANCES (SNR=8, Euclidean) ---")
    hdr2 = f"{'l/M0':>6} {'M0[Msun]':>9} {'f_0[Hz]':>9} {'f_f[Hz]':>9} {'T90[s]':>9} {'h0@1Gpc':>10} {'ET-D[Gpc]':>10} {'CE[Gpc]':>10} {'LISA[Gpc]':>10}"
    print(hdr2)
    for r in baseline_results:
        print(
            f"{r['lam_0']:6.3f} {r['M0_solar']:9.0f} {r['f_start_Hz']:9.3g} {r['f_final_Hz']:9.3g} "
            f"{r['T90_s']:9.3e} {r['h0_peak_1Gpc']:10.2e} "
            f"{r['DL_ETD_Gpc']:10.3g} {r['DL_CE_Gpc']:10.3g} {r['DL_LISA_Gpc']:10.3g}"
        )

    # 2. Sensitivity sweep for fiducial (l/M_0 = 0.05, M_0 = 10 M_sun)
    sens_results = {}

    # 2a. E_sat_frac
    sens_results["E_sat_frac"] = [
        simulate_spindown(0.05, 0.99, 10.0, E_sat_frac=es)
        for es in [1.0e-4, 1.0e-3, 1.0e-2]
    ]
    # 2b. a_max model
    sens_results["amax_model"] = [
        simulate_spindown(0.05, 0.99, 10.0, amax_model=m)
        for m in ["quadratic", "linear", "sqrt"]
    ]
    # 2c. wR_scale (Re(wM) variation)
    sens_results["wR_scale"] = [
        simulate_spindown(0.05, 0.99, 10.0, wR_scale=ws)
        for ws in [0.45, 0.65, 0.85]
    ]
    # 2d. p_exp (near-threshold scaling of Im(wM) ~ (a - a_max)^p)
    sens_results["p_exp"] = [
        simulate_spindown(0.05, 0.99, 10.0, p_exp=pe)
        for pe in [0.0, 1.0, 2.0]
    ]

    print("\n--- TABLE 3: SENSITIVITY SWEEP (l/M_0=0.05, a_0=0.99, M_0=10 M_sun) ---")
    print(f"{'Sweep':>14} {'Value':>10} {'Status':>17} {'a_f':>7} {'da_f':>9} {'dM/M':>8} {'E_rad/M':>9} {'T90[s]':>9} {'h0@1Gpc':>9} {'ET-D[Gpc]':>9} {'CE[Gpc]':>8}")
    for key, rlist in sens_results.items():
        for r in rlist:
            val = str(r[key])
            print(
                f"{key:>14} {val:>10} {r['status']:>17} {r['a_final']:7.4f} {r['da_final']:9.2e} "
                f"{r['dM_frac']:8.4f} {r['E_rad_frac']:9.2e} {r['T90_s']:9.3e} "
                f"{r['h0_peak_1Gpc']:9.2e} {r['DL_ETD_Gpc']:9.3g} {r['DL_CE_Gpc']:8.3g}"
            )

    # Save full JSON output
    out_data = {
        "anchor": {
            "a_anchor": A_ANCHOR,
            "l_max_anchor": L_MAX_ANCHOR,
            "l_inst_anchor": L_INST_ANCHOR,
            "im_wM_anchor": IM_WM_ANCHOR,
            "tau_10Msun_s": tau_10_check,
        },
        "baseline": baseline_results,
        "sensitivity": sens_results,
    }
    with open("f5pf_ergoregion_results.json", "w") as f:
        json.dump(out_data, f, indent=2)
    print("\nSaved results to f5pf_ergoregion_results.json")


if __name__ == "__main__":
    main()
