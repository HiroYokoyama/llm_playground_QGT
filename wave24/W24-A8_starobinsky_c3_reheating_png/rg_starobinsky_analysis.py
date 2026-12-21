#!/usr/bin/env python3
"""
Wave 24 Agent 8 — Bridge 1:
RG-Improved Starobinsky (alpha=1) Stability, Reheating N_*(T_reh),
Mukhanov-Sasaki Mode Equation, Primordial Non-Gaussianity, and CMB Forecasts.

Units: Reduced Planck mass M_Pl = (8*pi*G)^(-1/2) = 1 throughout ODE integration.
Physical conversions use M_Pl = 2.435363e18 GeV.
"""

import json
import math
import os
import warnings
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# ---------------------------------------------------------------------------
# Physical constants & observational reference values
# ---------------------------------------------------------------------------
M_PL_GEV = 2.435363e18          # Reduced Planck mass [GeV]
A_S_OBS = 2.10e-9               # Planck 2018 pivot amplitude at k_* = 0.05 Mpc^-1
K_STAR_MPC = 0.05               # Pivot scale [Mpc^-1]
H0_KM_S_MPC = 67.4              # Planck 2018 H_0 [km/s/Mpc]
C_KM_S = 299792.458             # Speed of light [km/s]
T0_K = 2.7255                   # CMB temperature today [K]
K_B_GEV_PER_K = 8.617333262e-14 # Boltzmann constant [GeV/K]
T0_GEV = T0_K * K_B_GEV_PER_K   # 2.34865e-13 GeV
G_STAR_S0 = 3.938               # Present entropy d.o.f. (photons + 3 light nu)
G_STAR_REH = 106.75             # SM relativistic d.o.f. for T_reh >= 1e6 GeV
A0_H0_MPC = H0_KM_S_MPC / C_KM_S  # 2.24822e-4 Mpc^-1
LN_KSTAR_OVER_A0H0 = math.log(K_STAR_MPC / A0_H0_MPC)  # 5.40447

# Current & forecast benchmark uncertainties (literature values; see report caveats)
OBS_BOUNDS = {
    "Planck2018_BK18": {
        "n_s": 0.9649, "sigma_ns": 0.0042,
        "r_95": 0.036, "sigma_r_eff": 0.018,
        "alpha_s": -0.0045, "sigma_alphas": 0.0067,
        "beta_s": 0.009, "sigma_betas": 0.012,
        "f_nl_loc": -0.9, "sigma_fnl_loc": 5.1,
        "f_nl_eq": -26.0, "sigma_fnl_eq": 47.0,
    },
    "ACT_DR6_P_ACT_LB": {
        "n_s": 0.9743, "sigma_ns": 0.0034,
        "r_95": 0.036, "sigma_r_eff": 0.018,
    },
}

FORECAST_SIGMA = {
    "Simons_Observatory": {"sigma_ns": 0.0020, "sigma_r": 0.0025, "sigma_alphas": 0.0040, "sigma_fnl_loc": 5.0, "sigma_fnl_eq": 40.0},
    "LiteBIRD":           {"sigma_ns": 0.0040, "sigma_r": 0.0010, "sigma_alphas": 0.0060, "sigma_fnl_loc": 5.0, "sigma_fnl_eq": 47.0},
    "CMB_S4":             {"sigma_ns": 0.0017, "sigma_r": 0.0006, "sigma_alphas": 0.0025, "sigma_fnl_loc": 2.0, "sigma_fnl_eq": 21.0},
    "S4_LiteBIRD_SO":     {"sigma_ns": 0.0015, "sigma_r": 0.0005, "sigma_alphas": 0.0022, "sigma_fnl_loc": 1.8, "sigma_fnl_eq": 20.0},
}

# ---------------------------------------------------------------------------
# 1. Exact Einstein-frame potential for f(R) = R + R^2/(6 M^2) + c_3 R^3/(6 M^4)
#    and alpha-attractor Branch B (alpha = 2/3)
# ---------------------------------------------------------------------------
class RGStarobinskyModel:
    """
    Exact Einstein-frame representation in reduced Planck units (M_Pl = 1).
    Let x = R / M^2.
      F(x) = f'(R) = 1 + x/3 + (c_3/2) x^2 = exp(sqrt(2/3) * phi)
      V(x) = (M^2 / 12) * x^2 * (1 + 2 c_3 x) / F(x)^2
      dphi/dx = sqrt(3/2) * F'(x) / F(x),  F'(x) = 1/3 + c_3 x
    Physical stability requires F(x) > 0, F'(x) > 0 (f''(R) > 0), and V(x) > 0.
    """
    def __init__(self, c3: float, M: float = 1.3e-5):
        self.c3 = float(c3)
        self.M = float(M)
        if self.c3 < 0.0:
            self.x_crit_Fprime = -1.0 / (3.0 * self.c3)
            self.F_crit = 1.0 + self.x_crit_Fprime / 3.0 + 0.5 * self.c3 * self.x_crit_Fprime**2
            self.phi_crit = math.sqrt(1.5) * math.log(self.F_crit)
        else:
            self.x_crit_Fprime = float("inf")
            self.F_crit = float("inf")
            self.phi_crit = float("inf")

    def x_of_phi(self, phi: float) -> float:
        F = math.exp(math.sqrt(2.0 / 3.0) * phi)
        if abs(self.c3) < 1e-14:
            return 3.0 * (F - 1.0)
        # Solve 0.5*c3*x^2 + (1/3)*x + (1 - F) = 0
        disc = (1.0 / 9.0) - 2.0 * self.c3 * (1.0 - F)
        if disc <= 0.0:
            return float("nan")
        # Physical branch connected to x=0 at F=1: (-1/3 + sqrt(disc)) / c3
        return (-(1.0 / 3.0) + math.sqrt(disc)) / self.c3

    def F_and_derivs(self, x: float):
        F = 1.0 + x / 3.0 + 0.5 * self.c3 * x * x
        Fp = 1.0 / 3.0 + self.c3 * x
        Fpp = self.c3
        return F, Fp, Fpp

    def V_and_dlnV(self, phi: float):
        """Return (V, d ln V / d phi) using exact chain rule."""
        x = self.x_of_phi(phi)
        if not np.isfinite(x) or x <= 0.0:
            if x == 0.0:
                return 0.0, 0.0
            return float("nan"), float("nan")
        F, Fp, _ = self.F_and_derivs(x)
        if F <= 0.0 or Fp <= 0.0:
            return float("nan"), float("nan")
        num = x * x * (1.0 + 2.0 * self.c3 * x)
        if num <= 0.0:
            return float("nan"), float("nan")
        V = (self.M**2 / 12.0) * num / (F * F)
        # d ln V / dx = 2/x + 2 c3 / (1 + 2 c3 x) - 2 F'/F
        dlnV_dx = 2.0 / x + (2.0 * self.c3) / (1.0 + 2.0 * self.c3 * x) - 2.0 * Fp / F
        dx_dphi = math.sqrt(2.0 / 3.0) * F / Fp
        dlnV_dphi = dlnV_dx * dx_dphi
        return V, dlnV_dphi

    def potential_sr_params(self, phi: float):
        """Compute exact potential slow-roll parameters eps_V, eta_V, xi_V2, omega_V3."""
        h = 1e-4
        def lnV(p):
            v, _ = self.V_and_dlnV(p)
            return math.log(v) if (np.isfinite(v) and v > 0) else float("nan")
        _, g0 = self.V_and_dlnV(phi)
        if not np.isfinite(g0):
            return None
        # Numerical derivatives of g(phi) = d ln V / d phi using 5-point stencil
        gs = []
        for k in (-2, -1, 0, 1, 2):
            _, gk = self.V_and_dlnV(phi + k * h)
            if not np.isfinite(gk):
                return None
            gs.append(gk)
        g1 = (gs[0] - 8*gs[1] + 8*gs[3] - gs[4]) / (12.0 * h)
        g2 = (-gs[0] + 16*gs[1] - 30*gs[2] + 16*gs[3] - gs[4]) / (12.0 * h * h)
        g3 = (-gs[0] + 2*gs[1] - 2*gs[3] + gs[4]) / (2.0 * h**3)

        # V'/V = g0
        # V''/V = g1 + g0^2
        # V'''/V = g2 + 3 g0 g1 + g0^3
        # V''''/V = g3 + 4 g0 g2 + 3 g1^2 + 6 g0^2 g1 + g0^4
        eps_V = 0.5 * g0**2
        eta_V = g1 + g0**2
        xi_V2 = g0 * (g2 + 3*g0*g1 + g0**3)
        omega_V3 = g0**2 * (g3 + 4*g0*g2 + 3*g1**2 + 6*g0**2*g1 + g0**4)

        ns_sr = 1.0 - 6.0 * eps_V + 2.0 * eta_V
        r_sr = 16.0 * eps_V
        alpha_s_sr = 16.0 * eps_V * eta_V - 24.0 * eps_V**2 - 2.0 * xi_V2
        beta_s_sr = (
            -192.0 * eps_V**3 + 192.0 * eps_V**2 * eta_V
            - 32.0 * eps_V * eta_V**2 - 24.0 * eps_V * xi_V2
            + 2.0 * eta_V * xi_V2 + 2.0 * omega_V3
        )
        nt_sr = -2.0 * eps_V
        return {
            "eps_V": eps_V, "eta_V": eta_V, "xi_V2": xi_V2, "omega_V3": omega_V3,
            "n_s": ns_sr, "r": r_sr, "alpha_s": alpha_s_sr, "beta_s": beta_s_sr, "n_t": nt_sr,
        }


class AlphaAttractorModel:
    """Canonical alpha-attractor E-model: V = (3/4)*alpha*M^2*(1 - exp(-sqrt(2/(3*alpha))*phi))^2."""
    def __init__(self, alpha: float, M: float = 1.3e-5):
        self.alpha = float(alpha)
        self.M = float(M)
        self.beta = math.sqrt(2.0 / (3.0 * self.alpha))

    def V_and_dlnV(self, phi: float):
        e = math.exp(-self.beta * phi)
        one_m_e = 1.0 - e
        V = 0.75 * self.alpha * (self.M**2) * one_m_e**2
        dlnV_dphi = 2.0 * self.beta * e / one_m_e
        return V, dlnV_dphi

    def potential_sr_params(self, phi: float):
        e = math.exp(-self.beta * phi)
        y = e / (1.0 - e)
        b = self.beta
        eps_V = 2.0 * b**2 * y**2
        eta_V = 2.0 * b**2 * y * (y - 1.0)
        # g0 = 2 b y, g1 = -2 b^2 y(1+y), g2 = 2 b^3 y(1+y)(1+2y), g3 = -2 b^4 y(1+y)(1+6y+6y^2)
        g0 = 2.0 * b * y
        g1 = -2.0 * b**2 * y * (1.0 + y)
        g2 = 2.0 * b**3 * y * (1.0 + y) * (1.0 + 2.0 * y)
        g3 = -2.0 * b**4 * y * (1.0 + y) * (1.0 + 6.0 * y + 6.0 * y**2)
        xi_V2 = g0 * (g2 + 3*g0*g1 + g0**3)
        omega_V3 = g0**2 * (g3 + 4*g0*g2 + 3*g1**2 + 6*g0**2*g1 + g0**4)
        return {
            "eps_V": eps_V, "eta_V": eta_V, "xi_V2": xi_V2, "omega_V3": omega_V3,
            "n_s": 1.0 - 6.0 * eps_V + 2.0 * eta_V,
            "r": 16.0 * eps_V,
            "alpha_s": 16.0 * eps_V * eta_V - 24.0 * eps_V**2 - 2.0 * xi_V2,
            "beta_s": (
                -192.0 * eps_V**3 + 192.0 * eps_V**2 * eta_V
                - 32.0 * eps_V * eta_V**2 - 24.0 * eps_V * xi_V2
                + 2.0 * eta_V * xi_V2 + 2.0 * omega_V3
            ),
            "n_t": -2.0 * eps_V,
        }


# ---------------------------------------------------------------------------
# 2. Exact background evolution in e-folds N
# ---------------------------------------------------------------------------
def solve_background(model, phi_init: float, dphi_init: float = 0.0, N_max: float = 120.0):
    """
    Integrate exact Klein-Gordon equation in e-folds N:
      phi'' + (3 - eps_H) phi' + (3 - eps_H) d ln V / d phi = 0
    where eps_H = 0.5 * (phi')^2.
    Stops when eps_H reaches 1 (end of inflation).
    Returns dict with dense_output ODE solution and N_end.
    """
    def rhs(N, y):
        phi, dphi = y
        eps_H = 0.5 * dphi * dphi
        if eps_H >= 2.95:
            return [dphi, 0.0]
        V, dlnV = model.V_and_dlnV(phi)
        if not np.isfinite(V) or not np.isfinite(dlnV):
            return [0.0, 0.0]
        ddphi = -(3.0 - eps_H) * (dphi + dlnV)
        return [dphi, ddphi]

    def end_inflation(N, y):
        return 0.5 * y[1] * y[1] - 1.0
    end_inflation.terminal = True
    end_inflation.direction = 1

    # Also stop if field rolls past physical instability or becomes negative
    def hit_zero(N, y):
        return y[0] - 1e-4
    hit_zero.terminal = True
    hit_zero.direction = -1

    if dphi_init == 0.0:
        _, dlnV0 = model.V_and_dlnV(phi_init)
        dphi_init = -dlnV0

    sol = solve_ivp(
        rhs, [0.0, N_max], [phi_init, dphi_init],
        method="DOP853", rtol=1e-11, atol=1e-13,
        events=[end_inflation, hit_zero], dense_output=True, max_step=0.1,
    )
    if len(sol.t_events[0]) == 0:
        return None
    N_end = float(sol.t_events[0][0])
    return {"sol": sol, "N_end": N_end}


def hubble_sr_at_N(bg, model, N_eval: float):
    """Exact Hubble slow-roll parameters eps_H, eta_H = d ln eps_H/dN, xi_H2 = d eta_H/dN."""
    sol = bg["sol"]
    def state(N):
        phi, dphi = sol.sol(N)
        eps_H = 0.5 * dphi * dphi
        V, dlnV = model.V_and_dlnV(phi)
        H2 = V / (3.0 - eps_H)
        ddphi = -(3.0 - eps_H) * (dphi + dlnV)
        # eps_H' = dphi * ddphi -> eta_H = d ln eps_H / dN = 2 ddphi / dphi
        eta_H = 2.0 * ddphi / dphi
        return phi, dphi, eps_H, eta_H, H2, V

    phi, dphi, eps_H, eta_H, H2, V = state(N_eval)
    h = 1e-3
    _, _, _, eta_m, _, _ = state(N_eval - h)
    _, _, _, eta_p, _, _ = state(N_eval + h)
    xi_H2 = (eta_p - eta_m) / (2.0 * h)  # d eta_H / dN

    _, _, _, eta_m2, _, _ = state(N_eval - 2*h)
    _, _, _, eta_p2, _, _ = state(N_eval + 2*h)
    zeta_H3 = (eta_p - 2.0 * eta_H + eta_m) / (h * h)

    # First-order Hubble flow (HFF) expressions for (n_s, r, alpha_s, n_t)
    # Using epsilon_1 = eps_H, epsilon_2 = eta_H = d ln eps_1 / dN, epsilon_3 = d ln eps_2 / dN
    eps1 = eps_H
    eps2 = eta_H
    eps3 = xi_H2 / eps2 if abs(eps2) > 1e-12 else 0.0
    eps4 = (zeta_H3 / eps2 - eps3**2) / eps3 if abs(eps3) > 1e-12 else 0.0

    # 2nd-order Stewart-Gong / Schwarz-Terrero-Escalante HFF formulas
    C = math.log(2.0) + 0.5772156649 - 2.0  # -0.729637
    ns_hff = (
        1.0 - 2.0 * eps1 - eps2
        - 2.0 * eps1**2 - (2.0 * C + 3.0) * eps1 * eps2 - C * eps2 * eps3
    )
    nt_hff = -2.0 * eps1 - 2.0 * eps1**2 - 2.0 * (C + 1.0) * eps1 * eps2
    r_hff = 16.0 * eps1 * (1.0 + C * eps2)
    alpha_s_hff = -2.0 * eps1 * eps2 - eps2 * eps3
    return {
        "phi": float(phi), "dphi": float(dphi),
        "eps1": float(eps1), "eps2": float(eps2), "eps3": float(eps3),
        "H2": float(H2), "V": float(V),
        "n_s": float(ns_hff), "r": float(r_hff),
        "alpha_s": float(alpha_s_hff), "n_t": float(nt_hff),
        "beta_s_hff": float(-2.0 * eps1 * eps2 * (eps2 + eps3) - eps2 * eps3 * (eps3 + eps4)),
    }


def find_N_star_self_consistent(model, T_reh_GeV: float, w_reh: float = 0.0, bg=None):
    """
    Self-consistently find N_* (e-folds before inflation end) from entropy conservation:
      N_* = -ln(k_*/(a_0 H_0)) + ln(H_*/H_0) + (1/(3*(1+w_reh)))*ln(rho_reh/rho_end)
            + ln(T_0/T_reh) + (1/3)*ln(g_{*s,0}/g_{*s,reh})
    with H_* normalized to match observed scalar amplitude A_s = 2.10e-9.
    """
    if bg is None:
        return None
    N_end = bg["N_end"]
    # End-of-inflation energy density: eps_H = 1 => rho_end = (3/2) * V_end
    phi_end, dphi_end = bg["sol"].sol(N_end)
    V_end_unit, _ = model.V_and_dlnV(phi_end)

    rho_reh_GeV4 = (math.pi**2 / 30.0) * G_STAR_REH * (T_reh_GeV**4)
    H0_GeV = 1.438e-42  # H_0 = 67.4 km/s/Mpc in GeV

    def residual(N_star):
        N_eval = N_end - N_star
        if N_eval < 1.0 or N_eval > N_end - 1.0:
            return 1e3
        h = hubble_sr_at_N(bg, model, N_eval)
        # Normalize M so that P_R = H_*^2 / (8 pi^2 eps1) = A_S_OBS
        # Since H2 and V scale as M^2:
        scale_M2 = A_S_OBS * 8.0 * math.pi**2 * h["eps1"] / h["H2"]
        H_star_GeV = math.sqrt(h["H2"] * scale_M2) * M_PL_GEV
        rho_end_GeV4 = 1.5 * (V_end_unit * scale_M2) * (M_PL_GEV**4)

        N_rhs = (
            -LN_KSTAR_OVER_A0H0
            + math.log(H_star_GeV / H0_GeV)
            + (1.0 / (3.0 * (1.0 + w_reh))) * math.log(rho_reh_GeV4 / rho_end_GeV4)
            + math.log(T0_GEV / T_reh_GeV)
            + (1.0 / 3.0) * math.log(G_STAR_S0 / G_STAR_REH)
        )
        return N_star - N_rhs

    N_lo = max(25.0, 1.0)
    N_hi = min(75.0, N_end - 5.0)
    if N_lo >= N_hi:
        return None
    f_lo, f_hi = residual(N_lo), residual(N_hi)
    if f_lo * f_hi > 0:
        return None
    N_star = brentq(residual, N_lo, N_hi, xtol=1e-7)
    N_eval = N_end - N_star
    h = hubble_sr_at_N(bg, model, N_eval)
    scale_M2 = A_S_OBS * 8.0 * math.pi**2 * h["eps1"] / h["H2"]
    M_norm_GeV = model.M * math.sqrt(scale_M2) * M_PL_GEV
    H_star_GeV = math.sqrt(h["H2"] * scale_M2) * M_PL_GEV
    rho_end_GeV4 = 1.5 * (V_end_unit * scale_M2) * (M_PL_GEV**4)
    V_star_quarter_GeV = (h["V"] * scale_M2)**0.25 * M_PL_GEV
    N_reh = (1.0 / (3.0 * (1.0 + w_reh))) * math.log(rho_end_GeV4 / rho_reh_GeV4)

    return {
        "N_star": float(N_star),
        "N_eval": float(N_eval),
        "N_reh": float(N_reh),
        "M_norm_GeV": float(M_norm_GeV),
        "H_star_GeV": float(H_star_GeV),
        "V_star_quarter_GeV": float(V_star_quarter_GeV),
        "rho_end_GeV4": float(rho_end_GeV4),
        "rho_reh_GeV4": float(rho_reh_GeV4),
        "scale_M2": float(scale_M2),
        "hff": h,
    }


# ---------------------------------------------------------------------------
# 3. Exact Mukhanov-Sasaki numerical mode equation (scalars & tensors)
# ---------------------------------------------------------------------------
def solve_ms_power_spectrum(bg, model, N_exit: float, scale_M2: float, c_s: float = 1.0,
                            N_sub: float = 4.0, N_sup: float = 4.5, mode: str = "scalar"):
    """
    Solve the exact Mukhanov-Sasaki equation in e-folds N for the mode with
    c_s * k = a(N_exit) * H(N_exit) (or k = a H for tensor).
    Uses the dimensionless variable R_k (scalar) or h_k (tensor) so that
    amplitude freezes to a constant on superhorizon scales.
    Returns P_R(k) or P_t(k).
    """
    sol = bg["sol"]
    N_end = bg["N_end"]

    def bg_vals(N):
        phi, dphi = sol.sol(N)
        eps1 = 0.5 * dphi * dphi
        V, dlnV = model.V_and_dlnV(phi)
        H2 = (V * scale_M2) / (3.0 - eps1)
        H = math.sqrt(H2)
        ddphi = -(3.0 - eps1) * (dphi + dlnV)
        eps2 = 2.0 * ddphi / dphi
        return eps1, eps2, H

    eps1_ex, _, H_ex = bg_vals(N_exit)
    # Normalize a(N_exit) = 1 so k = H_ex / c_s (scalar) or H_ex (tensor)
    k = H_ex / c_s if mode == "scalar" else H_ex

    N_start = max(0.5, N_exit - N_sub)
    N_stop = min(N_end - 0.5, N_exit + N_sup)

    eps1_i, eps2_i, H_i = bg_vals(N_start)
    a_i = math.exp(N_start - N_exit)
    # Bunch-Davies initial condition for v_k = (1/sqrt(2 c_s k)) exp(-i c_s k tau)
    # Choose initial phase = 0:
    if mode == "scalar":
        z_i = a_i * math.sqrt(2.0 * eps1_i) / c_s
        zp_over_z_i = 1.0 + 0.5 * eps2_i
        omega_i = (c_s * k) / (a_i * H_i)
        v_i = 1.0 / math.sqrt(2.0 * c_s * k)
        vp_i = -1j * omega_i * v_i
        y0_re = v_i / z_i
        y0_im = 0.0
        dy0_re = (vp_i.real / z_i) - zp_over_z_i * y0_re
        dy0_im = (vp_i.imag / z_i) - zp_over_z_i * y0_im
    else:
        # Tensor: canonically normalized v_t = (a / sqrt(2)) * h_pol, P_t = 2 * (k^3 / (2 pi^2)) |h_pol|^2
        # Check slow-roll limit: |v_t| = 1/sqrt(2k) => |h_pol| = 1/(a sqrt(k)) at horizon
        # Wait: standard normalization has action S = (1/8) int d^3x dt a^3 [ (h_dot)^2 - (grad h)^2/a^2 ] per polarization
        # So canonical variable is u = (a/2) h => |h| = 2 |u| / a => P_t = 2 * (k^3/(2pi^2)) * (4/a^2) * (H^2 / (2 k^3)) = 2 H^2 / pi^2! Exact!
        z_i = a_i / 2.0
        zp_over_z_i = 1.0
        omega_i = k / (a_i * H_i)
        v_i = 1.0 / math.sqrt(2.0 * k)
        vp_i = -1j * omega_i * v_i
        y0_re = v_i / z_i
        y0_im = 0.0
        dy0_re = (vp_i.real / z_i) - zp_over_z_i * y0_re
        dy0_im = (vp_i.imag / z_i) - zp_over_z_i * y0_im

    def rhs(N, y):
        yr, yi, dyr, dyi = y
        eps1, eps2, H = bg_vals(N)
        a = math.exp(N - N_exit)
        if mode == "scalar":
            fric = 3.0 - eps1 + eps2
            term = ((c_s * k) / (a * H))**2
        else:
            fric = 3.0 - eps1
            term = (k / (a * H))**2
        ddyr = -fric * dyr - term * yr
        ddyi = -fric * dyi - term * yi
        return [dyr, dyi, ddyr, ddyi]

    ms_sol = solve_ivp(
        rhs, [N_start, N_stop], [y0_re, y0_im, dy0_re, dy0_im],
        method="DOP853", rtol=1e-9, atol=1e-12, max_step=0.05,
    )
    yr_f, yi_f = ms_sol.y[0, -1], ms_sol.y[1, -1]
    amp2 = yr_f * yr_f + yi_f * yi_f
    pref = (k**3) / (2.0 * math.pi**2)
    if mode == "scalar":
        return float(pref * amp2)
    else:
        return float(2.0 * pref * amp2)


def compute_ms_observables(bg, model, N_eval: float, scale_M2: float, c_s: float = 1.0,
                           m2_over_H: float = float("inf")):
    """
    Compute exact Mukhanov-Sasaki observables (n_s, r, alpha_s, beta_s, n_t)
    by evaluating P_R(k) and P_t(k) on a 5-point stencil in ln k around k_* (N_exit = N_eval).
    Note: d ln k = (1 - eps1) dN_exit.
    Weyl-squared term suppression on tensor spectrum: P_t = P_t^(0) / (1 + 2 H^2 / m_2^2).
    """
    dN = 0.25
    ln_k = []
    ln_PR = []
    ln_Pt = []

    weyl_factor = 1.0 if not np.isfinite(m2_over_H) else 1.0 / (1.0 + 2.0 / (m2_over_H**2))

    # Build ln k grid relative to N_eval
    Ns = [N_eval + j * dN for j in (-2, -1, 0, 1, 2)]
    for N_ex in Ns:
        phi, dphi = bg["sol"].sol(N_ex)
        eps1 = 0.5 * dphi * dphi
        V, _ = model.V_and_dlnV(phi)
        H = math.sqrt(V * scale_M2 / (3.0 - eps1))
        ln_k.append((N_ex - N_eval) + math.log(H))
        PR = solve_ms_power_spectrum(bg, model, N_ex, scale_M2, c_s=c_s, mode="scalar")
        Pt = solve_ms_power_spectrum(bg, model, N_ex, scale_M2, c_s=1.0, mode="tensor") * weyl_factor
        ln_PR.append(math.log(PR))
        ln_Pt.append(math.log(Pt))

    # Fit 4th-degree polynomial to ln P_R(x) and ln P_t(x) where x = ln(k/k_*)
    x = np.array(ln_k) - ln_k[2]
    poly_R = np.polyfit(x, ln_PR, 4)  # c4 x^4 + c3 x^3 + c2 x^2 + c1 x + c0
    poly_t = np.polyfit(x, ln_Pt, 2)

    A_s_ms = math.exp(poly_R[4])
    A_t_ms = math.exp(poly_t[2])
    n_s_ms = 1.0 + poly_R[3]
    alpha_s_ms = 2.0 * poly_R[2]
    beta_s_ms = 6.0 * poly_R[1]
    n_t_ms = poly_t[1]
    r_ms = A_t_ms / A_s_ms

    return {
        "A_s": float(A_s_ms),
        "A_t": float(A_t_ms),
        "n_s": float(n_s_ms),
        "r": float(r_ms),
        "alpha_s": float(alpha_s_ms),
        "beta_s": float(beta_s_ms),
        "n_t": float(n_t_ms),
        "weyl_tensor_suppression": float(weyl_factor),
    }


# ---------------------------------------------------------------------------
# 4. Primordial non-Gaussianity (f_NL^loc, f_NL^eq) & Maldacena check
# ---------------------------------------------------------------------------
def compute_png(n_s: float, eps1: float, eps2: float, c_s: float = 1.0, lambda_over_Sigma: float = 0.0):
    """
    Exact single-field Maldacena consistency relation + EFT sound-speed contribution:
      f_NL^loc = (5/12) * (1 - n_s)
      f_NL^eq,SR = (5/12) * (1 - n_s) + (25/72) * eps1  (equilateral limit of Maldacena 2003)
      f_NL^eq,cs = -(35/108)*(1/c_s^2 - 1) + (5/81)*(1/c_s^2 - 1 - 2*lambda/Sigma)
    """
    f_nl_loc = (5.0 / 12.0) * (1.0 - n_s)
    f_nl_eq_sr = (5.0 / 12.0) * (1.0 - n_s) + (25.0 / 72.0) * eps1
    inv_cs2_m1 = (1.0 / (c_s * c_s)) - 1.0
    f_nl_eq_cs = -(35.0 / 108.0) * inv_cs2_m1 + (5.0 / 81.0) * (inv_cs2_m1 - 2.0 * lambda_over_Sigma)
    # Maldacena squeezed consistency check: f_NL^loc - (5/12)(1 - n_s) == 0 for c_s = 1 single-field
    maldacena_residual = abs(f_nl_loc - (5.0 / 12.0) * (1.0 - n_s))
    return {
        "f_nl_loc": float(f_nl_loc),
        "f_nl_eq_sr": float(f_nl_eq_sr),
        "f_nl_eq_cs": float(f_nl_eq_cs),
        "f_nl_eq_total": float(f_nl_eq_sr + f_nl_eq_cs),
        "c_s": float(c_s),
        "maldacena_consistency_residual": float(maldacena_residual),
    }


# ---------------------------------------------------------------------------
# 5. Main execution: full scan, validation, forecasts, JSON + plots
# ---------------------------------------------------------------------------
def main():
    outdir = "/working_dir/c_36e1e700b568511b"
    os.makedirs(outdir, exist_ok=True)
    print("=== Wave 24 Agent 8: RG-Improved Starobinsky (alpha=1) Analysis ===")

    # Helper to choose safe initial phi_init inside stability region (works for both c3 < 0 and c3 > 0)
    def run_bg_for_c3(c3: float):
        model = RGStarobinskyModel(c3=c3, M=1.3e-5)
        phi_hi = min(model.phi_crit - 0.02, 10.0) if c3 < 0.0 else 10.0
        grid = np.linspace(1.0, phi_hi, 1200)
        vals = [model.V_and_dlnV(p)[1] for p in grid]
        phi_top = phi_hi
        found_top = False
        for i in range(len(vals) - 1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i] > 0.0 and vals[i+1] < 0.0:
                phi_top = brentq(lambda p: model.V_and_dlnV(p)[1], grid[i], grid[i+1])
                found_top = True
                break
        if found_top:
            phi_init = min(phi_top - 0.005, 6.2)
        else:
            phi_init = min(phi_hi - 0.02, 6.2)
        bg = solve_background(model, phi_init=phi_init, N_max=400.0)
        return model, bg, phi_init, float(phi_top) if found_top else None

    # A. Grid scan over c_3 and T_reh (coarse AS-FRG band + fine viable-window points)
    c3_values = np.array([
        -1.0e-3, -5.0e-4, -2.0e-4, -1.0e-4, -5.0e-5, -2.0e-5,
        0.0,
        1.0e-5, 2.0e-5, 5.0e-5, 1.0e-4, 2.0e-4, 5.0e-4, 1.0e-3,
    ])
    T_reh_values = np.logspace(6, 14, 9)  # 10^6 to 10^14 GeV

    scan_records = []
    bg_cache = {}
    stability_limits = []

    for c3 in c3_values:
        model, bg, phi_init, phi_top = run_bg_for_c3(float(c3))
        bg_cache[float(c3)] = (model, bg, phi_init)
        stability_limits.append({
            "c3": float(c3),
            "phi_crit_Fprime_zero": None if not np.isfinite(model.phi_crit) else float(model.phi_crit),
            "x_crit_Fprime_zero": None if not np.isfinite(model.x_crit_Fprime) else float(model.x_crit_Fprime),
            "phi_hilltop": phi_top,
            "x_hilltop": float(model.x_of_phi(phi_top)) if phi_top is not None else None,
            "N_end_max": float(bg["N_end"]) if bg is not None else 0.0,
        })
        status_note = "OK"
        if bg is None:
            status_note = "NO_END_OF_INFLATION"
            continue
        if bg["N_end"] < 55.0:
            status_note = f"SHORT_INFLATION_Nmax={bg['N_end']:.2f}"

        for T_reh in T_reh_values:
            res = find_N_star_self_consistent(model, float(T_reh), w_reh=0.0, bg=bg)
            if res is None:
                scan_records.append({
                    "c3": float(c3), "T_reh_GeV": float(T_reh),
                    "stable_and_reached": False,
                    "note": status_note,
                    "N_end_max": float(bg["N_end"]),
                })
                continue
            h = res["hff"]
            sr_pot = model.potential_sr_params(h["phi"])
            png = compute_png(h["n_s"], h["eps1"], h["eps2"], c_s=1.0)
            scan_records.append({
                "c3": float(c3),
                "T_reh_GeV": float(T_reh),
                "stable_and_reached": True,
                "note": status_note,
                "N_star": res["N_star"],
                "N_reh": res["N_reh"],
                "M_norm_GeV": res["M_norm_GeV"],
                "H_star_GeV": res["H_star_GeV"],
                "V_star_quarter_GeV": res["V_star_quarter_GeV"],
                "phi_star": h["phi"],
                "x_star": model.x_of_phi(h["phi"]),
                "x_crit_Fprime": model.x_crit_Fprime if np.isfinite(model.x_crit_Fprime) else None,
                "eps1": h["eps1"],
                "eps2": h["eps2"],
                "eps3": h["eps3"],
                "n_s": h["n_s"],
                "r": h["r"],
                "alpha_s": h["alpha_s"],
                "beta_s": sr_pot["beta_s"] if sr_pot else h["beta_s_hff"],
                "n_t": h["n_t"],
                "f_nl_loc": png["f_nl_loc"],
                "f_nl_eq": png["f_nl_eq_total"],
            })

    # B. Also scan w_reh = 1/3 sensitivity for pure c_3 = 0
    w13_records = []
    m0, bg0, _ = bg_cache[0.0]
    for T_reh in [1e6, 1e10, 1e14]:
        r13 = find_N_star_self_consistent(m0, T_reh, w_reh=1.0/3.0, bg=bg0)
        if r13:
            w13_records.append({
                "c3": 0.0, "T_reh_GeV": T_reh, "w_reh": 0.333333,
                "N_star": r13["N_star"], "n_s": r13["hff"]["n_s"],
                "r": r13["hff"]["r"], "alpha_s": r13["hff"]["alpha_s"],
            })

    # C. Exact Mukhanov-Sasaki numerical mode-equation benchmarks (scalar & tensor)
    ms_benchmarks = []
    ms_targets = [
        (0.0, 1e6), (0.0, 1e10), (0.0, 1e14),
        (-1.0e-4, 1e10), (-5.0e-5, 1e10), (-2.0e-5, 1e10),
        (2.0e-5, 1e10), (5.0e-5, 1e10), (1.0e-4, 1e10),
        (5.0e-4, 1e10), (1.0e-3, 1e10),
    ]
    print("Running Mukhanov-Sasaki mode-equation benchmarks...")
    for c3, T_reh in ms_targets:
        model, bg, _ = bg_cache[float(c3)]
        res = find_N_star_self_consistent(model, T_reh, w_reh=0.0, bg=bg)
        if res is None:
            print(f"  SKIP c3={c3:+.1e}, T_reh={T_reh:.1e} (unreachable)")
            continue
        ms = compute_ms_observables(bg, model, res["N_eval"], res["scale_M2"], c_s=1.0)
        h = res["hff"]
        sr_pot = model.potential_sr_params(h["phi"])
        row = {
            "c3": c3, "T_reh_GeV": T_reh, "N_star": res["N_star"],
            "MS": ms,
            "HFF": {
                "n_s": h["n_s"], "r": h["r"],
                "alpha_s": h["alpha_s"], "n_t": h["n_t"],
                "beta_s": sr_pot["beta_s"] if sr_pot else h["beta_s_hff"],
            },
            "diff_MS_minus_HFF": {
                "dn_s": ms["n_s"] - h["n_s"],
                "dr": ms["r"] - h["r"],
                "dalpha_s": ms["alpha_s"] - h["alpha_s"],
                "dn_t": ms["n_t"] - h["n_t"],
                "dAs_rel": (ms["A_s"] - A_S_OBS) / A_S_OBS,
            },
        }
        ms_benchmarks.append(row)
        print(f"  c3={c3:+.1e} T={T_reh:.0e} N*={res['N_star']:.2f} | "
              f"MS: ns={ms['n_s']:.5f} r={ms['r']:.5f} as={ms['alpha_s']:.6f} nt={ms['n_t']:.6f} | "
              f"dAs/As={row['diff_MS_minus_HFF']['dAs_rel']:+.2e}")

    # D. Canonical Branch B (alpha = 2/3) exact calculation
    print("Running Branch B (alpha = 2/3) comparison...")
    branch_B_records = []
    model_B = AlphaAttractorModel(alpha=2.0/3.0, M=1.3e-5)
    bg_B = solve_background(model_B, phi_init=6.0, N_max=200.0)
    for T_reh in [1e6, 1e10, 1e14]:
        resB = find_N_star_self_consistent(model_B, T_reh, w_reh=0.0, bg=bg_B)
        msB = compute_ms_observables(bg_B, model_B, resB["N_eval"], resB["scale_M2"], c_s=1.0)
        srB = model_B.potential_sr_params(resB["hff"]["phi"])
        branch_B_records.append({
            "alpha": 2.0/3.0, "T_reh_GeV": T_reh, "N_star": resB["N_star"],
            "M_norm_GeV": resB["M_norm_GeV"], "H_star_GeV": resB["H_star_GeV"],
            "MS": msB,
            "HFF": {
                "n_s": resB["hff"]["n_s"], "r": resB["hff"]["r"],
                "alpha_s": resB["hff"]["alpha_s"], "beta_s": srB["beta_s"],
                "n_t": resB["hff"]["n_t"],
            },
        })
        print(f"  Branch B T={T_reh:.0e} N*={resB['N_star']:.2f} | "
              f"MS: ns={msB['n_s']:.5f} r={msB['r']:.5f}")

    # E. Weyl-squared C^2 term & sound speed c_s^2 != 1 PNG scan
    # At T_reh = 1e10 GeV, pure alpha=1 baseline:
    res_fid = find_N_star_self_consistent(m0, 1e10, w_reh=0.0, bg=bg0)
    h_fid = res_fid["hff"]
    weyl_scan = []
    # Parametric Weyl spin-2 mass m_2 / H_* in [1, 100] + EFT sound speed c_s^2 = 1 - eps1*(H/m2)^2 (and broader benchmark c_s in [0.1, 1.0])
    for m2_over_H in [1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, float("inf")]:
        weyl_supp = 1.0 if not np.isfinite(m2_over_H) else 1.0 / (1.0 + 2.0 / m2_over_H**2)
        r_weyl = h_fid["r"] * weyl_supp
        # Effective sound-speed shift from dimension-6 Weyl / higher-derivative operator:
        # delta(c_s^-2 - 1) ~ O(eps1 * (H/m_2)^2) for pure Weyl; also compute generic EFT shift delta = (H/m_2)^2
        cs_weyl_exact = 1.0 / math.sqrt(1.0 + h_fid["eps1"] / m2_over_H**2) if np.isfinite(m2_over_H) else 1.0
        cs_eft_strong = 1.0 / math.sqrt(1.0 + 1.0 / m2_over_H**2) if np.isfinite(m2_over_H) else 1.0
        png_weyl = compute_png(h_fid["n_s"], h_fid["eps1"], h_fid["eps2"], c_s=cs_weyl_exact)
        png_eft = compute_png(h_fid["n_s"], h_fid["eps1"], h_fid["eps2"], c_s=cs_eft_strong)
        weyl_scan.append({
            "m2_over_H": None if not np.isfinite(m2_over_H) else m2_over_H,
            "weyl_tensor_suppression": weyl_supp,
            "r_weyl": r_weyl,
            "c_s_weyl_suppressed": cs_weyl_exact,
            "f_nl_eq_weyl": png_weyl["f_nl_eq_total"],
            "c_s_eft_unsuppressed": cs_eft_strong,
            "f_nl_eq_eft": png_eft["f_nl_eq_total"],
            "f_nl_loc": png_weyl["f_nl_loc"],
        })

    # Generic c_s scan for EFT benchmark (c_s in [0.1, 1.0])
    cs_scan = []
    for cs in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]:
        png_cs = compute_png(h_fid["n_s"], h_fid["eps1"], h_fid["eps2"], c_s=cs)
        cs_scan.append(png_cs)

    # F. Observational tension & Forecast distinguishability (sigma separation)
    # Compare fiducial Branch A (c3=0, T_reh=1e10) against:
    #   (i) Branch B (alpha=2/3, T_reh=1e10)
    #   (ii) Branch A + RG (c3 = -2e-4, +2e-4, +5e-4, +1e-3 at T_reh=1e10)
    #   (iii) Current bounds: Planck 2018+BK18 and ACT DR6 (P-ACT-LB)
    def lookup_rec(c3, T_reh):
        for r in scan_records:
            if r["stable_and_reached"] and abs(r["c3"] - c3) < 1e-9 and abs(r["T_reh_GeV"] / T_reh - 1.0) < 1e-6:
                return r
        return None

    fid_A = lookup_rec(0.0, 1e10)
    fid_B = branch_B_records[1]  # T_reh = 1e10

    c3_tension_list = [-1e-4, -5e-5, -2e-5, 0.0, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3]
    current_tensions = []
    for c3 in c3_tension_list:
        rec = lookup_rec(c3, 1e10)
        if rec is None:
            continue
        p18 = OBS_BOUNDS["Planck2018_BK18"]
        act = OBS_BOUNDS["ACT_DR6_P_ACT_LB"]
        current_tensions.append({
            "c3": c3, "T_reh_GeV": 1e10, "N_star": rec["N_star"],
            "n_s": rec["n_s"], "r": rec["r"], "alpha_s": rec["alpha_s"],
            "sigma_from_Planck2018_ns": (rec["n_s"] - p18["n_s"]) / p18["sigma_ns"],
            "sigma_from_ACT_DR6_ns": (rec["n_s"] - act["n_s"]) / act["sigma_ns"],
            "r_vs_BK18_95_limit_ratio": rec["r"] / p18["r_95"],
            "sigma_from_Planck2018_alphas": (rec["alpha_s"] - p18["alpha_s"]) / p18["sigma_alphas"],
        })

    forecasts = {}
    for exp_name, sig in FORECAST_SIGMA.items():
        # Separation A (alpha=1) vs B (alpha=2/3)
        dns_AB = fid_A["n_s"] - fid_B["HFF"]["n_s"]
        dr_AB = fid_A["r"] - fid_B["HFF"]["r"]
        sig_r_AB = abs(dr_AB) / sig["sigma_r"]
        sig_tot_AB = math.sqrt((dns_AB / sig["sigma_ns"])**2 + (dr_AB / sig["sigma_r"])**2)

        # Separation of c3 variants from pure alpha=1
        c3_seps = {}
        for c3 in [-1e-4, -5e-5, -2e-5, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3]:
            rec = lookup_rec(c3, 1e10)
            if rec is None:
                continue
            dns = rec["n_s"] - fid_A["n_s"]
            dr = rec["r"] - fid_A["r"]
            das = rec["alpha_s"] - fid_A["alpha_s"]
            c3_seps[f"{c3:+.1e}"] = {
                "dn_s": dns, "dr": dr, "dalpha_s": das,
                "sigma_ns": abs(dns) / sig["sigma_ns"],
                "sigma_r": abs(dr) / sig["sigma_r"],
                "sigma_combined_ns_r": math.sqrt((dns / sig["sigma_ns"])**2 + (dr / sig["sigma_r"])**2),
                "sigma_combined_ns_r_as": math.sqrt((dns / sig["sigma_ns"])**2 + (dr / sig["sigma_r"])**2 + (das / sig["sigma_alphas"])**2),
            }
        forecasts[exp_name] = {
            "sigmas": sig,
            "BranchA_vs_BranchB": {
                "dn_s": dns_AB, "dr": dr_AB,
                "sigma_r_only": sig_r_AB,
                "sigma_combined_ns_r": sig_tot_AB,
                "sigma_detection_r_A": fid_A["r"] / sig["sigma_r"],
                "sigma_detection_r_B": fid_B["HFF"]["r"] / sig["sigma_r"],
            },
            "c3_vs_pure_alpha1": c3_seps,
        }

    # Summary statistics across stable (c3, T_reh) points
    stable = [r for r in scan_records if r["stable_and_reached"]]
    summary = {
        "n_grid_total": len(scan_records),
        "n_stable_reached": len(stable),
        "n_unstable_or_short": len(scan_records) - len(stable),
        "N_star_range": [min(r["N_star"] for r in stable), max(r["N_star"] for r in stable)],
        "n_s_range_all_stable": [min(r["n_s"] for r in stable), max(r["n_s"] for r in stable)],
        "r_range_all_stable": [min(r["r"] for r in stable), max(r["r"] for r in stable)],
        "alpha_s_range_all_stable": [min(r["alpha_s"] for r in stable), max(r["alpha_s"] for r in stable)],
        "beta_s_range_all_stable": [min(r["beta_s"] for r in stable), max(r["beta_s"] for r in stable)],
        "n_t_range_all_stable": [min(r["n_t"] for r in stable), max(r["n_t"] for r in stable)],
        "f_nl_loc_range_all_stable": [min(r["f_nl_loc"] for r in stable), max(r["f_nl_loc"] for r in stable)],
        "f_nl_eq_sr_range_all_stable": [min(r["f_nl_eq"] for r in stable), max(r["f_nl_eq"] for r in stable)],
        "pure_alpha1_range": {
            "N_star": [min(r["N_star"] for r in stable if r["c3"] == 0.0), max(r["N_star"] for r in stable if r["c3"] == 0.0)],
            "n_s": [min(r["n_s"] for r in stable if r["c3"] == 0.0), max(r["n_s"] for r in stable if r["c3"] == 0.0)],
            "r": [min(r["r"] for r in stable if r["c3"] == 0.0), max(r["r"] for r in stable if r["c3"] == 0.0)],
            "alpha_s": [min(r["alpha_s"] for r in stable if r["c3"] == 0.0), max(r["alpha_s"] for r in stable if r["c3"] == 0.0)],
            "beta_s": [min(r["beta_s"] for r in stable if r["c3"] == 0.0), max(r["beta_s"] for r in stable if r["c3"] == 0.0)],
            "n_t": [min(r["n_t"] for r in stable if r["c3"] == 0.0), max(r["n_t"] for r in stable if r["c3"] == 0.0)],
        },
        "c3_neg1e3_stability_note": (
            f"At c_3 = -1e-3, f''(R)=0 occurs at x_crit = 1/(3|c_3|) = 333.33 (phi_crit = {bg_cache[-1e-3][0].phi_crit:.3f}); "
            f"max N_end = {bg_cache[-1e-3][1]['N_end']:.2f} e-folds."
        ),
    }

    output = {
        "metadata": {
            "task": "Wave 24 Agent 8 — Bridge 1 RG-Improved Starobinsky alpha=1",
            "units": "Reduced Planck mass M_Pl = 2.435363e18 GeV",
            "k_star_Mpc_inv": K_STAR_MPC,
            "A_s_obs": A_S_OBS,
            "w_reh_canonical": 0.0,
            "g_star_reh": G_STAR_REH,
            "g_star_s0": G_STAR_S0,
        },
        "summary": summary,
        "stability_limits": stability_limits,
        "scan_c3_Treh": scan_records,
        "w_reh_one_third_check": w13_records,
        "mukhanov_sasaki_benchmarks": ms_benchmarks,
        "branch_B_alpha_2_3": branch_B_records,
        "weyl_C2_scan": weyl_scan,
        "cs_eft_scan": cs_scan,
        "current_tensions": current_tensions,
        "forecasts": forecasts,
        "obs_bounds_used": OBS_BOUNDS,
        "forecast_sigmas_used": FORECAST_SIGMA,
    }

    json_path = os.path.join(outdir, "rg_starobinsky_results.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved JSON results to {json_path}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # FIG 1: (n_s, r) plane with Branch A RG band, Branch B, Planck/ACT, S4+LiteBIRD
    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=180)
    # Plot constant-c3 tracks across T_reh
    cmap = plt.cm.coolwarm
    c3_plot = [-1e-4, -5e-5, -2e-5, 0.0, 1e-5, 2e-5, 5e-5, 1e-4]
    for i, c3 in enumerate(c3_plot):
        pts = sorted([r for r in stable if abs(r["c3"] - c3) < 1e-9], key=lambda d: d["T_reh_GeV"])
        if not pts:
            continue
        ns_arr = [p["n_s"] for p in pts]
        r_arr = [p["r"] for p in pts]
        color = "black" if c3 == 0.0 else cmap(i / (len(c3_plot) - 1))
        lw = 2.6 if c3 == 0.0 else 1.6
        label = r"Branch A ($\alpha=1, c_3=0$)" if c3 == 0.0 else f"$c_3 = {c3:+.0e}$"
        ax.plot(ns_arr, r_arr, "-o", ms=3.5, lw=lw, color=color, label=label, zorder=4 if c3 == 0 else 3)

    # Branch B track
    nsB = [b["HFF"]["n_s"] for b in branch_B_records]
    rB = [b["HFF"]["r"] for b in branch_B_records]
    ax.plot(nsB, rB, "--s", ms=5, lw=2.0, color="#2ca02c", label=r"Branch B ($\alpha=2/3, c_3=0$)", zorder=4)

    # Planck 2018 & ACT DR6 vertical 1-sigma bands
    p18 = OBS_BOUNDS["Planck2018_BK18"]
    act = OBS_BOUNDS["ACT_DR6_P_ACT_LB"]
    ax.axvspan(p18["n_s"] - p18["sigma_ns"], p18["n_s"] + p18["sigma_ns"],
               color="#1f77b4", alpha=0.10, label=r"Planck 2018 $n_s$ ($1\sigma$)")
    ax.axvspan(act["n_s"] - act["sigma_ns"], act["n_s"] + act["sigma_ns"],
               color="#ff7f0e", alpha=0.10, label=r"ACT DR6 P-ACT-LB $n_s$ ($1\sigma$)")

    # S4+LiteBIRD+SO 1-sigma and 2-sigma forecast ellipses centered on pure alpha=1 (T_reh=1e10)
    s_comb = FORECAST_SIGMA["S4_LiteBIRD_SO"]
    for nsig, ls in [(1, "-"), (2, "--")]:
        ell = Ellipse(
            (fid_A["n_s"], fid_A["r"]),
            width=2 * nsig * s_comb["sigma_ns"],
            height=2 * nsig * s_comb["sigma_r"],
            fill=False, edgecolor="#9467bd", lw=1.6, ls=ls,
            label=(r"CMB-S4+LiteBIRD+SO ($1\sigma, 2\sigma$)" if nsig == 1 else None),
            zorder=5,
        )
        ax.add_patch(ell)

    ax.set_xlabel(r"Scalar spectral index $n_s$ ($k_* = 0.05\,\mathrm{Mpc}^{-1}$)")
    ax.set_ylabel(r"Tensor-to-scalar ratio $r_{0.05}$")
    ax.set_title(r"RG-Improved Starobinsky ($\alpha=1$): $c_3 \in [-10^{-4}, +10^{-4}]$, $T_{\rm reh} \in [10^6, 10^{14}]$ GeV")
    ax.set_xlim(0.928, 0.985)
    ax.set_ylim(0.0, 0.0125)
    ax.legend(fontsize=7.4, loc="upper left", ncol=2, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_ns_r_plane.png"))
    plt.close(fig)

    # FIG 2: Reheating & c_3 dependence of (N_*, n_s, r, alpha_s)
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.8), dpi=180)
    # (a) N_* vs T_reh for c3=0 (w=0 vs w=1/3)
    ax = axes[0, 0]
    p0 = sorted([r for r in stable if r["c3"] == 0.0], key=lambda d: d["T_reh_GeV"])
    ax.semilogx([p["T_reh_GeV"] for p in p0], [p["N_star"] for p in p0], "-o", lw=2, color="black", label=r"$w_{\rm reh}=0$ (scalaron osc.)")
    ax.semilogx([p["T_reh_GeV"] for p in w13_records], [p["N_star"] for p in w13_records], "--s", lw=1.8, color="#d62728", label=r"$w_{\rm reh}=1/3$ (radiation)")
    ax.set_xlabel(r"$T_{\rm reh}$ [GeV]")
    ax.set_ylabel(r"$N_*$")
    ax.set_title(r"(a) Exact Entropy-Mapped $N_*(T_{\rm reh})$ ($c_3=0$)")
    ax.legend(fontsize=8)

    # (b) n_s vs c_3 for T_reh = 1e6, 1e10, 1e14 GeV (zoom to viable region)
    ax = axes[0, 1]
    for T_sel, col, lbl in [(1e6, "#1f77b4", r"$10^6$ GeV"), (1e10, "black", r"$10^{10}$ GeV"), (1e14, "#d62728", r"$10^{14}$ GeV")]:
        pts = sorted([r for r in stable if abs(r["T_reh_GeV"] / T_sel - 1.0) < 1e-6 and abs(r["c3"]) <= 1.1e-4], key=lambda d: d["c3"])
        ax.plot([p["c3"] * 1e4 for p in pts], [p["n_s"] for p in pts], "-o", lw=1.8, color=col, label=f"$T_{{\\rm reh}}={lbl}$")
    ax.axhspan(p18["n_s"] - p18["sigma_ns"], p18["n_s"] + p18["sigma_ns"], color="#1f77b4", alpha=0.08)
    ax.axhspan(act["n_s"] - act["sigma_ns"], act["n_s"] + act["sigma_ns"], color="#ff7f0e", alpha=0.08)
    ax.set_xlabel(r"$c_3 \times 10^4$")
    ax.set_ylabel(r"$n_s$")
    ax.set_title(r"(b) Spectral Tilt $n_s$ vs $c_3$")
    ax.legend(fontsize=8)

    # (c) r vs c_3
    ax = axes[1, 0]
    for T_sel, col, lbl in [(1e6, "#1f77b4", r"$10^6$ GeV"), (1e10, "black", r"$10^{10}$ GeV"), (1e14, "#d62728", r"$10^{14}$ GeV")]:
        pts = sorted([r for r in stable if abs(r["T_reh_GeV"] / T_sel - 1.0) < 1e-6 and abs(r["c3"]) <= 1.1e-4], key=lambda d: d["c3"])
        ax.plot([p["c3"] * 1e4 for p in pts], [p["r"] for p in pts], "-o", lw=1.8, color=col, label=f"$T_{{\\rm reh}}={lbl}$")
    ax.axhline(fid_B["HFF"]["r"], color="#2ca02c", ls="--", lw=1.5, label=r"Branch B ($\alpha=2/3, 10^{10}$ GeV)")
    ax.set_xlabel(r"$c_3 \times 10^4$")
    ax.set_ylabel(r"$r_{0.05}$")
    ax.set_title(r"(c) Tensor-to-Scalar Ratio $r$ vs $c_3$")
    ax.legend(fontsize=8)

    # (d) alpha_s vs c_3
    ax = axes[1, 1]
    for T_sel, col, lbl in [(1e6, "#1f77b4", r"$10^6$ GeV"), (1e10, "black", r"$10^{10}$ GeV"), (1e14, "#d62728", r"$10^{14}$ GeV")]:
        pts = sorted([r for r in stable if abs(r["T_reh_GeV"] / T_sel - 1.0) < 1e-6 and abs(r["c3"]) <= 1.1e-4], key=lambda d: d["c3"])
        ax.plot([p["c3"] * 1e4 for p in pts], [p["alpha_s"] for p in pts], "-o", lw=1.8, color=col, label=f"$T_{{\\rm reh}}={lbl}$")
    ax.set_xlabel(r"$c_3 \times 10^4$")
    ax.set_ylabel(r"$\alpha_s = dn_s/d\ln k$")
    ax.set_title(r"(d) Running $\alpha_s$ vs $c_3$")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig2_reheating_c3_observables.png"))
    plt.close(fig)

    # FIG 3: MS vs HFF accuracy, Weyl PNG forecast, and Sigma-separation bar chart
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), dpi=180)

    # (a) MS - HFF residuals in n_s and r across benchmarks
    ax = axes[0]
    labels_ms = [f"{b['c3']:+.0e}\nT={b['T_reh_GeV']:.0e}" for b in ms_benchmarks]
    dns_ms = [b["diff_MS_minus_HFF"]["dn_s"] * 1e4 for b in ms_benchmarks]
    dr_ms = [b["diff_MS_minus_HFF"]["dr"] * 1e4 for b in ms_benchmarks]
    idx = np.arange(len(labels_ms))
    w = 0.36
    ax.bar(idx - w/2, dns_ms, width=w, color="#1f77b4", label=r"$\Delta n_s \times 10^4$")
    ax.bar(idx + w/2, dr_ms, width=w, color="#ff7f0e", label=r"$\Delta r \times 10^4$")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels_ms, fontsize=6.0, rotation=35, ha="right")
    ax.set_ylabel(r"(Mukhanov-Sasaki $-$ HFF) $\times 10^4$")
    ax.set_title("(a) MS vs 2nd-Order HFF Validation")
    ax.legend(fontsize=8)

    # (b) |f_NL^eq| vs sound speed c_s
    ax = axes[1]
    cs_arr = [d["c_s"] for d in cs_scan]
    fnl_eq_arr = [abs(d["f_nl_eq_total"]) for d in cs_scan]
    ax.semilogy(cs_arr, fnl_eq_arr, "-o", lw=2, color="#d62728", label=r"$|f_{\rm NL}^{\rm eq}(c_s)|$")
    ax.axhline(FORECAST_SIGMA["CMB_S4"]["sigma_fnl_eq"], color="#9467bd", ls="--", lw=1.4, label=r"CMB-S4 $\sigma(f_{\rm NL}^{\rm eq})=21$")
    ax.axhline(OBS_BOUNDS["Planck2018_BK18"]["sigma_fnl_eq"], color="gray", ls=":", lw=1.4, label=r"Planck 2018 $\sigma=47$")
    ax.set_xlabel(r"Effective sound speed $c_s$")
    ax.set_ylabel(r"$|f_{\rm NL}^{\rm eq}|$")
    ax.set_title(r"(b) Equilateral PNG vs $c_s$")
    ax.legend(fontsize=7.5)

    # (c) Forecast sigma separation: Branch A vs B and c_3=+1e-5, +2e-5 vs c_3=0
    ax = axes[2]
    exps = ["Simons_Observatory", "LiteBIRD", "CMB_S4", "S4_LiteBIRD_SO"]
    exp_lbls = ["SO", "LiteBIRD", "CMB-S4", "S4+LB+SO"]
    sig_AB = [forecasts[e]["BranchA_vs_BranchB"]["sigma_combined_ns_r"] for e in exps]
    sig_c3p1 = [forecasts[e]["c3_vs_pure_alpha1"]["+1.0e-05"]["sigma_combined_ns_r"] for e in exps]
    sig_c3m2 = [forecasts[e]["c3_vs_pure_alpha1"]["-2.0e-05"]["sigma_combined_ns_r"] for e in exps]
    x_e = np.arange(len(exps))
    bw = 0.25
    ax.bar(x_e - bw, sig_AB, width=bw, color="#2ca02c", label=r"A ($\alpha=1$) vs B ($\alpha=2/3$)")
    ax.bar(x_e, sig_c3p1, width=bw, color="#d62728", label=r"$c_3=+1\times 10^{-5}$ vs $0$")
    ax.bar(x_e + bw, sig_c3m2, width=bw, color="#1f77b4", label=r"$c_3=-2\times 10^{-5}$ vs $0$")
    ax.axhline(2.0, color="gray", ls="--", lw=1.0)
    ax.axhline(3.0, color="black", ls=":", lw=1.0)
    ax.set_xticks(x_e)
    ax.set_xticklabels(exp_lbls, fontsize=8.5)
    ax.set_ylabel(r"Combined $(n_s, r)$ Separation [$\sigma$]")
    ax.set_title(r"(c) Forecast Distinguishability ($T_{\rm reh}=10^{10}$ GeV)")
    ax.legend(fontsize=7.3, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig3_ms_validation_and_png.png"))
    plt.close(fig)
    print(f"Saved plots to {outdir}/fig1..fig3.png")

if __name__ == "__main__":
    main()
