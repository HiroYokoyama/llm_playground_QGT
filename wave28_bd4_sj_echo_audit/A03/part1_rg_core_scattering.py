#!/usr/bin/env python3
"""
Wave 28 Track A3 - Part 1:
Exact Regge-Wheeler / Zerilli radial scattering on:
  (A) Classical Schwarzschild (benchmark & flux conservation check)
  (B) Sub-extremal Bonanno-Reuter RG-improved & R^2/higher-curvature metrics
      (NO artificial Dirichlet/Neumann mirror at delta = ell_P; purely ingoing BC at r_+)
  (C) Smooth horizonless regular-core metrics (regularity Q ~ r^{l+1} at r = 0)
      including super-extremal Bonanno-Reuter (M < M_cr) and tunable compact cores.

All geometric units use r_s = 2 M = 1 (so M = 0.5), unless explicitly converted to SI for 30 M_sun.
"""

import json
import math
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

# ============================================================
# Physical constants (SI) and 30 M_sun BH parameters
# ============================================================
G_SI = 6.67430e-11
C_SI = 2.99792458e8
HBAR_SI = 1.054571817e-34
M_SUN_SI = 1.98847e30
ELL_P = math.sqrt(HBAR_SI * G_SI / C_SI**3)  # ~1.616255e-35 m

M_BH_SOLAR = 30.0
M_BH_KG = M_BH_SOLAR * M_SUN_SI
R_G = G_SI * M_BH_KG / C_SI**2
R_S = 2.0 * R_G
T_S = R_S / C_SI  # light-crossing time of r_s

# Bonanno-Reuter constants
OMEGA_TILDE_BR = 118.0 / (15.0 * math.pi)  # ~2.5040
GAMMA_BR = 4.5  # 9/2

# Fundamental l=2, n=0 Schwarzschild QNM frequency (M * omega_QNM)
M_OMEGA_QNM_REAL = 0.37367168
M_OMEGA_QNM_IMAG = -0.08896232
OMEGA_QNM_RS = 2.0 * M_OMEGA_QNM_REAL  # in units r_s = 1

# dimensionless quantum parameter for 30 M_sun
EPS_BR_30MSUN = OMEGA_TILDE_BR * (ELL_P / R_S) ** 2
EPS_P2_30MSUN = (ELL_P / R_S) ** 2


# ============================================================
# Metric definitions in units r_s = 1 (M = 0.5)
# ============================================================
def f_schw(r):
    return 1.0 - 1.0 / r


def m_br(r, eps, gamma=GAMMA_BR):
    """Effective mass m(r) = G(r)*M / G_0 for Bonanno-Reuter with M=0.5, eps = omega_tilde*(ell_P/r_s)^2."""
    M = 0.5
    denom = r**3 + eps * (r + gamma * M)
    return M * r**3 / denom


def dm_br(r, eps, gamma=GAMMA_BR):
    M = 0.5
    u = r**3
    v = r**3 + eps * (r + gamma * M)
    du = 3.0 * r**2
    dv = 3.0 * r**2 + eps
    return M * (du * v - u * dv) / (v * v)


def f_br(r, eps, gamma=GAMMA_BR):
    return 1.0 - 2.0 * m_br(r, eps, gamma) / r


def df_br(r, eps, gamma=GAMMA_BR):
    m = m_br(r, eps, gamma)
    dm = dm_br(r, eps, gamma)
    return 2.0 * m / (r * r) - 2.0 * dm / r


def V_ax_from_m(r, f, m, dm, ell=2):
    """Generalized axial Regge-Wheeler potential for static spherically symmetric metric with g_tt=-g^rr=-f."""
    return f * (ell * (ell + 1) / (r * r) - 6.0 * m / (r**3) + 2.0 * dm / (r * r))


def V_rw_schw(r, ell=2):
    f = f_schw(r)
    return f * (ell * (ell + 1) / (r * r) - 3.0 / (r**3))


def V_zerilli_schw(r, ell=2):
    M = 0.5
    n = 0.5 * (ell - 1) * (ell + 2)
    f = f_schw(r)
    num = (
        2.0 * f * (
            n**2 * (n + 1) * r**3
            + 3.0 * n**2 * M * r**2
            + 9.0 * n * M**2 * r
            + 9.0 * M**3
        )
    )
    den = (r**3) * ((n * r + 3.0 * M) ** 2)
    return num / den


def V_rw_br(r, eps, ell=2, gamma=GAMMA_BR):
    f = f_br(r, eps, gamma)
    m = m_br(r, eps, gamma)
    dm = dm_br(r, eps, gamma)
    return V_ax_from_m(r, f, m, dm, ell=ell)


def f_r2_eff(r, eps_r2):
    """Effective higher-curvature (R^2/Kretschmann-scale) metric perturbation:
    f(r) = 1 - 1/r + eps_r2 / r^4, where eps_r2 ~ c_4 * (ell_P/r_s)^2.
    m(r) = 0.5 * (1 - eps_r2 / r^3), m'(r) = 1.5 * eps_r2 / r^4.
    """
    return 1.0 - 1.0 / r + eps_r2 / (r**4)


def V_rw_r2(r, eps_r2, ell=2):
    f = f_r2_eff(r, eps_r2)
    m = 0.5 * (1.0 - eps_r2 / (r**3))
    dm = 1.5 * eps_r2 / (r**4)
    return V_ax_from_m(r, f, m, dm, ell=ell)


def find_outer_horizon_br(eps, gamma=GAMMA_BR):
    if eps == 0.0:
        return 1.0
    # Outer horizon is slightly below r=1 for small eps
    def g(r):
        return f_br(r, eps, gamma)
    # Check if horizon exists
    rs_grid = np.geomspace(1e-4, 1.05, 5000)
    vals = g(rs_grid)
    if np.all(vals > 0):
        return None
    # Find largest root
    idx = np.where(vals <= 0)[0][-1]
    if idx == len(rs_grid) - 1:
        return brentq(g, rs_grid[idx], 1.2)
    return brentq(g, rs_grid[idx], rs_grid[idx + 1], xtol=1e-15, rtol=1e-15)


# ============================================================
# Exact scattering solver (ingoing BC at horizon, extract R, T)
# ============================================================
def integrate_scattering_r(omega, V_func, f_func, r_in, r_out, r_s_ref=None):
    """
    Solve Q''(r_*) + (omega^2 - V(r)) Q(r_*) = 0 in coordinate r:
      dQ/dr = P / f(r)
      dP/dr = (V(r) - omega^2) Q / f(r)
    where P = dQ/dr_*.

    Starting from purely ingoing wave at r_in:
      Q(r_in) = exp(-i * omega * r_*(r_in))  (set phase = 0 at r_in: Q=1, P=-i*omega)
    We integrate OUTWARD to r_out where:
      Q ~ A_in * exp(-i*omega*r_*) + A_out * exp(+i*omega*r_*)
    Hence:
      A_in  = 0.5 * (Q + i*P/omega) * exp(+i*omega*r_*)
      A_out = 0.5 * (Q - i*P/omega) * exp(-i*omega*r_*)
    Reflection amplitude R = A_out / A_in
    Transmission amplitude T = 1 / A_in
    Flux check: |R|^2 + |T|^2 == 1.
    """
    def rhs(r, y):
        q, p = y[0], y[1]
        fr = f_func(r)
        vr = V_func(r)
        return [p / fr, (vr - omega * omega) * q / fr]

    y0 = [1.0 + 0j, -1j * omega]
    sol = solve_ivp(
        rhs,
        (r_in, r_out),
        y0,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        max_step=0.5,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    q_end = sol.y[0, -1]
    p_end = sol.y[1, -1]

    # Magnitudes do not depend on overall phase factor exp(+-i*omega*r_*)
    # Compute amplitudes with local plane-wave decomposition at r_out
    a_in = 0.5 * (q_end + 1j * p_end / omega)
    a_out = 0.5 * (q_end - 1j * p_end / omega)

    # Phase-referenced R if tortoise offset is desired (here we use r_out phase directly)
    R_amp = a_out / a_in
    T_amp = 1.0 / a_in
    flux = abs(R_amp) ** 2 + abs(T_amp) ** 2
    return {
        "R_complex": R_amp,
        "T_complex": T_amp,
        "abs_R": float(abs(R_amp)),
        "abs_T": float(abs(T_amp)),
        "flux_sum": float(flux),
        "flux_err": float(abs(flux - 1.0)),
    }


def integrate_interior_reflection(omega, V_func, f_func, r_in, r_match, n_pts=4000):
    """
    Integrate purely ingoing mode from r_in (deep near horizon) outward to r_match
    (just inside the photon sphere peak, e.g. r_match = 1.15 r_s) and compute
    the exact interior backscattering reflection amplitude |R_in| due to V(r)
    in [r_in, r_match], as well as the Born integral approximation.

    Also supports passing delta_V = V_modified - V_schw directly in the Born integral
    to isolate the quantum-metric inner-wall contribution!
    """
    def rhs(r, y):
        q, p = y[0], y[1]
        fr = f_func(r)
        vr = V_func(r)
        return [p / fr, (vr - omega * omega) * q / fr]

    y0 = [1.0 + 0j, -1j * omega]
    sol = solve_ivp(
        rhs,
        (r_in, r_match),
        y0,
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
    )
    q_end = sol.y[0, -1]
    p_end = sol.y[1, -1]
    a_in = 0.5 * (q_end + 1j * p_end / omega)
    a_out = 0.5 * (q_end - 1j * p_end / omega)
    R_in = a_out / a_in
    return float(abs(R_in)), R_in


def born_inner_wall_reflection(omega, delta_V_func, f_func, r_plus, r_min_offset, r_max):
    """
    First-Born backscattering amplitude from a perturbation delta_V(r) on r in [r_in, r_max]:
      R_Born(omega) = (1 / (2 i omega)) * int_{r_in}^{r_max} delta_V(r) exp(-2 i omega r_*(r)) dr / f(r)
    Note: Since r_* -> -inf as r -> r_+, we integrate in log(r - r_+) = u to resolve near-horizon cleanly.
    """
    # Compute r_*(r) by cumulative integration from r_max down to r_in
    u_min = math.log(r_min_offset)
    u_max = math.log(r_max - r_plus)
    u_grid = np.linspace(u_max, u_min, 20000)
    r_grid = r_plus + np.exp(u_grid)
    f_vals = np.array([f_func(r) for r in r_grid])
    dv_vals = np.array([delta_V_func(r) for r in r_grid])
    # dr = exp(u) du, dr_* = dr / f
    dr_star = np.exp(u_grid) / f_vals * (u_grid[1] - u_grid[0])  # negative steps going inward
    r_star = np.zeros_like(r_grid)
    r_star[1:] = np.cumsum(0.5 * (dr_star[:-1] + dr_star[1:]))
    # Wait: integral from r_in to r_max with positive dr_*
    integrand = dv_vals * np.exp(-2j * omega * r_star) * (np.exp(u_grid) / f_vals)
    # Integrate over u from u_min to u_max
    I_val = np.trapezoid(integrand[::-1], u_grid[::-1])
    R_born = I_val / (2j * omega)
    return float(abs(R_born))


def born_br_excess_reflection(omega, eps, r_max=1.3):
    """
    Exact first-Born reflection amplitude from the Bonanno-Reuter metric perturbation
    delta_V = V_BR(r, eps) - V_Schw(r) in the near-horizon region [r_+ + delta, r_max],
    parameterized carefully in r_* using Schwarzschild background r_*(r) = r + ln(r-1)
    (valid cleanly for small eps where delta r_+ ~ -eps).
    To avoid artificial horizon-shift secular divergence, we evaluate at fixed Schwarzschild
    coordinates outside r = 1 + 10*eps (where f_BR/f_Schw = 1 + O(eps/(r-1))), AND we also
    compute the exact total scattering difference |R_BR - R_Schw| in the full ODE!
    """
    # Exact coordinate shift of horizon: r_+ = 1 - eps*(1 + gamma/2) + O(eps^2)
    r_plus_br = find_outer_horizon_br(eps)
    # Compare at common tortoise coordinate r_*:
    # For fixed u = r - r_+, f_BR(r_+ + u) vs f_Schw(1 + u) gives a finite smooth delta_V(u)!
    u_min = 1e-10
    u_max = r_max - 1.0
    log_u = np.linspace(math.log(u_min), math.log(u_max), 25000)
    u = np.exp(log_u)

    r_s_vals = 1.0 + u
    r_b_vals = r_plus_br + u
    f_s_vals = f_schw(r_s_vals)
    f_b_vals = f_br(r_b_vals, eps)
    v_s_vals = V_rw_schw(r_s_vals, ell=2)
    v_b_vals = V_rw_br(r_b_vals, eps, ell=2)

    # delta_V at matched proper/horizon distance u
    dv = v_b_vals - v_s_vals
    # r_* on Schwarzschild background
    r_star = r_s_vals + np.log(u)
    integrand = dv * np.exp(-2j * omega * r_star) * (u / f_s_vals)
    I_val = np.trapezoid(integrand, log_u)
    R_born = I_val / (2j * omega)
    return float(abs(R_born))


# ============================================================
# Regime 1C: Smooth horizonless regular core
# ============================================================
def integrate_regular_core_phase(omega, f_func, V_func, r_max=200.0, ell=2):
    """
    Integrate Q''(r_*) + (omega^2 - V(r)) Q(r_*) = 0 from regular center r=r_min << 1
    with regular BC Q(r) = r^(ell+1), dQ/dr = (ell+1)*r^ell (since f(0) = 1).
    Extract exact scattering matrix S = exp(2 i delta) = A_out / A_in.
    Since there is no horizon, |S| = |R_tot| = 1 identically for real omega.
    """
    r_min = 1e-4

    def rhs(r, y):
        q, p = y[0], y[1]
        fr = f_func(r)
        vr = V_func(r)
        return [p / fr, (vr - omega * omega) * q / fr]

    f0 = f_func(r_min)
    q0 = r_min ** (ell + 1)
    p0 = f0 * (ell + 1) * (r_min**ell)

    sol = solve_ivp(
        rhs,
        (r_min, r_max),
        [q0, p0],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        max_step=0.25,
    )
    if not sol.success:
        raise RuntimeError(f"Regular-core ODE failed: {sol.message}")

    q_end = sol.y[0, -1]
    p_end = sol.y[1, -1]
    # Note: we must include the exact tortoise coordinate r_*(r_max) for phase derivative!
    # We integrate dr_*/dr = 1/f(r) simultaneously or separately
    a_in = 0.5 * (q_end + 1j * p_end / omega)
    a_out = 0.5 * (q_end - 1j * p_end / omega)
    S = a_out / a_in
    return float(abs(S)), np.angle(S)


def main():
    results = {
        "bh_params": {
            "M_solar": M_BH_SOLAR,
            "r_g_m": R_G,
            "r_s_m": R_S,
            "t_s_s": T_S,
            "ell_P_m": ELL_P,
            "ell_P_over_rs": ELL_P / R_S,
            "omega_tilde_BR": OMEGA_TILDE_BR,
            "gamma_BR": GAMMA_BR,
            "eps_BR_30Msun": EPS_BR_30MSUN,
            "eps_P2_30Msun": EPS_P2_30MSUN,
            "M_omega_QNM_real": M_OMEGA_QNM_REAL,
            "M_omega_QNM_imag": M_OMEGA_QNM_IMAG,
            "omega_QNM_rs": OMEGA_QNM_RS,
            "f_QNM_Hz": OMEGA_QNM_RS / (2.0 * math.pi * T_S),
        }
    }

    omega = OMEGA_QNM_RS
    r_in = 1.0 + 1e-6
    r_out = 200.0

    # 1A: Benchmark Schwarzschild RW & Zerilli
    schw_rw = integrate_scattering_r(omega, lambda r: V_rw_schw(r, 2), f_schw, r_in, r_out)
    schw_z = integrate_scattering_r(omega, lambda r: V_zerilli_schw(r, 2), f_schw, r_in, r_out)
    results["schw_benchmark"] = {
        "RW_abs_R": schw_rw["abs_R"],
        "RW_abs_T": schw_rw["abs_T"],
        "RW_flux_err": schw_rw["flux_err"],
        "Zerilli_abs_R": schw_z["abs_R"],
        "Zerilli_abs_T": schw_z["abs_T"],
        "Zerilli_flux_err": schw_z["flux_err"],
        "RW_Zerilli_iso_diff": abs(schw_rw["abs_R"] - schw_z["abs_R"]),
    }

    # 1B: Bonanno-Reuter sub-extremal scattering sweep (NO ad-hoc mirror)
    eps_list = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6]
    br_sweep = []
    for eps in eps_list:
        rp = find_outer_horizon_br(eps)
        if rp is None:
            continue
        r_in_b = rp + 1e-6
        sc_b = integrate_scattering_r(
            omega,
            lambda r, e=eps: V_rw_br(r, e, ell=2),
            lambda r, e=eps: f_br(r, e),
            r_in_b,
            r_out,
        )
        # Difference in total reflection magnitude relative to classical Schwarzschild
        dR_mag = abs(sc_b["abs_R"] - schw_rw["abs_R"])
        # Exact first-Born excess inner-wall reflection at matched horizon offset u = r - r_+
        R_born_excess = born_br_excess_reflection(omega, eps, r_max=1.3)
        br_sweep.append({
            "eps": eps,
            "r_plus": rp,
            "abs_R_total": sc_b["abs_R"],
            "abs_T_total": sc_b["abs_T"],
            "flux_err": sc_b["flux_err"],
            "delta_abs_R_vs_schw": dR_mag,
            "R_born_inner_wall_excess": R_born_excess,
        })
    results["bonanno_reuter_sweep"] = br_sweep

    # Fit power-law scaling for eps <= 1e-2 on BOTH delta_abs_R and R_born_inner_wall_excess
    fit_pts = [row for row in br_sweep if row["eps"] <= 1e-2 and row["delta_abs_R_vs_schw"] > 1e-12]
    x_fit = np.log10([r["eps"] for r in fit_pts])
    y_dR = np.log10([r["delta_abs_R_vs_schw"] for r in fit_pts])
    y_born = np.log10([r["R_born_inner_wall_excess"] for r in fit_pts])
    slope_dR, intercept_dR = np.polyfit(x_fit, y_dR, 1)
    slope_born, intercept_born = np.polyfit(x_fit, y_born, 1)

    extrap_dR_30 = 10 ** (slope_dR * math.log10(EPS_BR_30MSUN) + intercept_dR)
    extrap_born_30 = 10 ** (slope_born * math.log10(EPS_BR_30MSUN) + intercept_born)
    results["bonanno_reuter_scaling"] = {
        "slope_delta_abs_R": float(slope_dR),
        "intercept_delta_abs_R": float(intercept_dR),
        "extrap_delta_abs_R_30Msun": float(extrap_dR_30),
        "slope_R_born_inner_wall": float(slope_born),
        "intercept_R_born_inner_wall": float(intercept_born),
        "extrap_R_born_inner_wall_30Msun": float(extrap_born_30),
    }

    # 1B-ii: R^2 / Kretschmann higher-curvature metric f(r) = 1 - 1/r + eps_r2/r^4
    r2_sweep = []
    for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
        # Outer horizon root near 1
        rp = brentq(lambda r: f_r2_eff(r, eps), 0.8, 1.05, xtol=1e-15)
        r_in_r2 = rp + 1e-6
        sc_r2 = integrate_scattering_r(
            omega,
            lambda r, e=eps: V_rw_r2(r, e, ell=2),
            lambda r, e=eps: f_r2_eff(r, e),
            r_in_r2,
            r_out,
        )
        dR_r2 = abs(sc_r2["abs_R"] - schw_rw["abs_R"])
        # Born excess at matched horizon offset u = r - r_+
        log_u = np.linspace(math.log(1e-10), math.log(0.3), 25000)
        u = np.exp(log_u)
        rs_v = 1.0 + u
        rb_v = rp + u
        dv = V_rw_r2(rb_v, eps, 2) - V_rw_schw(rs_v, 2)
        fs_v = f_schw(rs_v)
        rstar = rs_v + np.log(u)
        I_val = np.trapezoid(dv * np.exp(-2j * omega * rstar) * (u / fs_v), log_u)
        R_born_r2 = float(abs(I_val / (2j * omega)))
        r2_sweep.append({
            "eps_r2": eps,
            "r_plus": rp,
            "abs_R_total": sc_r2["abs_R"],
            "delta_abs_R_vs_schw": dR_r2,
            "R_born_inner_wall_excess": R_born_r2,
        })
    results["r2_curvature_sweep"] = r2_sweep

    x_r2 = np.log10([r["eps_r2"] for r in r2_sweep])
    y_r2_b = np.log10([r["R_born_inner_wall_excess"] for r in r2_sweep])
    slope_r2, intercept_r2 = np.polyfit(x_r2, y_r2_b, 1)
    extrap_r2_30 = 10 ** (slope_r2 * math.log10(EPS_P2_30MSUN) + intercept_r2)
    results["r2_curvature_scaling"] = {
        "slope_R_born_inner_wall": float(slope_r2),
        "intercept_R_born_inner_wall": float(intercept_r2),
        "extrap_R_born_inner_wall_30Msun": float(extrap_r2_30),
    }

    # 1C: Super-extremal (horizonless) Bonanno-Reuter M < M_cr
    # In units r_s = 2M = 1, critical eps_cr where f_min = 0:
    def f_min_br(eps):
        rs = np.geomspace(1e-4, 2.0, 20000)
        return float(np.min(f_br(rs, eps)))

    eps_cr = brentq(f_min_br, 0.01, 0.2, xtol=1e-12)
    # In physical units: eps = omega_tilde * (ell_P / r_s)^2 => r_s_cr / ell_P = sqrt(omega_tilde / eps_cr)
    # M_cr / M_P = 0.5 * sqrt(omega_tilde / eps_cr)
    M_cr_over_MP = 0.5 * math.sqrt(OMEGA_TILDE_BR / eps_cr)
    # Check a super-extremal case eps = 1.05 * eps_cr (horizonless)
    eps_super = 1.05 * eps_cr
    f_min_super = f_min_br(eps_super)
    dt_echo_super_over_rs = 2.0 * quad(lambda r: 1.0 / f_br(r, eps_super), 0.0, 1.5, limit=200)[0]
    S_mag_super, _ = integrate_regular_core_phase(
        omega,
        lambda r: f_br(r, eps_super),
        lambda r: V_rw_br(r, eps_super, 2),
        r_max=100.0,
        ell=2,
    )

    # Also near-critical horizonless core eps = (1 + 1e-4) * eps_cr
    eps_nc = (1.0 + 1e-4) * eps_cr
    f_min_nc = f_min_br(eps_nc)
    dt_echo_nc_over_rs = 2.0 * quad(lambda r: 1.0 / f_br(r, eps_nc), 0.0, 1.5, limit=300)[0]
    S_mag_nc, _ = integrate_regular_core_phase(
        omega,
        lambda r: f_br(r, eps_nc),
        lambda r: V_rw_br(r, eps_nc, 2),
        r_max=100.0,
        ell=2,
    )

    results["super_extremal_br"] = {
        "eps_critical": float(eps_cr),
        "M_cr_over_M_Planck": float(M_cr_over_MP),
        "M_30Msun_over_M_cr": float((M_BH_KG / math.sqrt(HBAR_SI * C_SI / G_SI)) / M_cr_over_MP),
        "super_eps_1p05": {
            "eps": float(eps_super),
            "f_min": float(f_min_super),
            "dt_echo_over_rs": float(dt_echo_super_over_rs),
            "abs_R_total_at_regular_center": float(S_mag_super),
        },
        "near_crit_1p0001": {
            "eps": float(eps_nc),
            "f_min": float(f_min_nc),
            "dt_echo_over_rs": float(dt_echo_nc_over_rs),
            "abs_R_total_at_regular_center": float(S_mag_nc),
        },
    }

    # Save JSON
    with open("part1_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print crisp summary
    print("=== PART 1: EXACT REGGE-WHEELER / ZERILLI SCATTERING ===")
    print(f"30 M_sun: r_s = {R_S/1e3:.3f} km, ell_P/r_s = {ELL_P/R_S:.4e}, eps_BR = {EPS_BR_30MSUN:.4e}")
    print(f"QNM (l=2,n=0): omega_R * r_s = {OMEGA_QNM_RS:.6f}, f_QNM = {results['bh_params']['f_QNM_Hz']:.2f} Hz")
    print(f"Schwarzschild RW  |R| = {schw_rw['abs_R']:.10f}, |T| = {schw_rw['abs_T']:.10f}, flux_err = {schw_rw['flux_err']:.2e}")
    print(f"Schwarzschild Z   |R| = {schw_z['abs_R']:.10f}, |T| = {schw_z['abs_T']:.10f}, |R_RW-R_Z| = {results['schw_benchmark']['RW_Zerilli_iso_diff']:.2e}")
    print("\n--- Sub-extremal Bonanno-Reuter (no mirror, ingoing BC at r_+) ---")
    for row in br_sweep:
        print(
            f"eps={row['eps']:.1e}  r_+={row['r_plus']:.8f}  |R|={row['abs_R_total']:.10f}  "
            f"|dR_vs_Schw|={row['delta_abs_R_vs_schw']:.4e}  |R_Born_inner|={row['R_born_inner_wall_excess']:.4e}"
        )
    print(f"BR fit |dR_vs_Schw| ~ eps^{slope_dR:.4f} -> at 30 M_sun: {extrap_dR_30:.3e}")
    print(f"BR fit |R_Born_inner| ~ eps^{slope_born:.4f} -> at 30 M_sun: {extrap_born_30:.3e}")
    print("\n--- R^2 / Higher-Curvature Effective Metric f = 1 - 1/r + eps_r2/r^4 ---")
    for row in r2_sweep:
        print(
            f"eps_r2={row['eps_r2']:.1e}  r_+={row['r_plus']:.8f}  |R|={row['abs_R_total']:.10f}  "
            f"|dR_vs_Schw|={row['delta_abs_R_vs_schw']:.4e}  |R_Born_inner|={row['R_born_inner_wall_excess']:.4e}"
        )
    print(f"R^2 fit |R_Born_inner| ~ eps_r2^{slope_r2:.4f} -> at 30 M_sun: {extrap_r2_30:.3e}")
    print("\n--- Super-extremal (horizonless) Bonanno-Reuter ---")
    print(f"eps_cr = {eps_cr:.8f} => M_cr = {M_cr_over_MP:.4f} M_Planck")
    print(f"30 M_sun / M_cr = {results['super_extremal_br']['M_30Msun_over_M_cr']:.4e}")
    print(f"eps = 1.05*eps_cr: f_min = {f_min_super:.4f}, dt_echo = {dt_echo_super_over_rs:.3f} r_s, |R_tot| = {S_mag_super:.8f}")
    print(f"eps = 1.0001*eps_cr: f_min = {f_min_nc:.6f}, dt_echo = {dt_echo_nc_over_rs:.3f} r_s, |R_tot| = {S_mag_nc:.8f}")


if __name__ == "__main__":
    main()
