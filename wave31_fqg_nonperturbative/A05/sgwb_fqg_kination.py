#!/usr/bin/env python3
"""
Wave 31 Track A5: Breaking alpha-Attractor Degeneracy via Kination
High-Frequency Gravitational Waves & Delta N_eff.

Exact numerical Python/SciPy computation of:
1. FQG (Starobinsky + spin-2 fakeon) inflationary trajectory & scale-dependent
   suppression S(k) = (1 + 2 H(k)^2 / m_chi^2)^{-1} with xi_F = m_chi / M.
2. Matched alpha-attractor E-model twin (identical r and n_s at k_* = 0.05 Mpc^-1).
3. Exact Bessel/Hankel Bogoliubov transfer function across reheating/kination
   (w_reh -> 1/3) + Standard Model g_*(T), g_{*s}(T) step changes + RD/MD eq.
4. Integrated GW energy density Delta N_eff vs Planck+BBN (<0.28) and CMB-S4 (~0.03).
5. Detection SNRs and FQG vs alpha-attractor twin separation sigma for
   LISA, ET, CE, DECIGO, and BBO.
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import brentq, root
from scipy.special import jv, gamma

# =============================================================================
# 1. PHYSICAL & COSMOLOGICAL CONSTANTS (Planck 2018)
# =============================================================================
H_HUBBLE = 0.6736
H0_GEV = 100.0 * H_HUBBLE * 2.13312e-44  # GeV (H0 = 100 h km/s/Mpc)
H0_HZ = 100.0 * H_HUBBLE * 3.24078e-20   # s^-1 (Hz)
MPC_INV_TO_HZ = 1.54614e-15              # 1 Mpc^-1 in Hz (c / (2 pi Mpc))
K_PIVOT_MPC = 0.05                       # Mpc^-1
F_PIVOT_HZ = K_PIVOT_MPC * MPC_INV_TO_HZ # ~7.7307e-17 Hz
M_PL = 2.43536e18                        # Reduced Planck mass in GeV
T0_GEV = 2.34865e-13                     # CMB temp today (2.7255 K) in GeV
A_S_OBS = 2.10e-9                        # Scalar amplitude at k_* = 0.05 Mpc^-1

OMEGA_GAMMA_H2 = 2.4728e-5
OMEGA_R_H2 = 4.184e-5                    # Photons + 3 massless neutrinos (N_eff=3.044)
OMEGA_M_H2 = 0.1430
G_STAR_0 = 3.383
G_STARS_0 = 3.931
DELTA_NEFF_PREFACTOR = (8.0 / 7.0) * (11.0 / 4.0) ** (4.0 / 3.0)  # ~4.4036

F_EQ_HZ = 1.57e-17                       # Matter-radiation equality frequency
A0H0_MPC = H_HUBBLE * 100.0 / 299792.458 # Mpc^-1 (~2.247e-4 Mpc^-1)


# =============================================================================
# 2. STANDARD MODEL g_*(T) AND g_*s(T) (Lattice QCD + SM thresholds)
# =============================================================================
def sm_g_star(T_gev):
    """Smooth accurate fit to SM effective degrees of freedom g_*(T) and g_*s(T)."""
    T = np.asarray(T_gev, dtype=float)
    x = np.log10(np.maximum(T, 1e-6))
    # Smooth tanh steps for SM particle decoupling (approximate Saikawa & Shirai 2018)
    # (log10(T_step/GeV), width, delta_g_star, delta_g_stars)
    steps = [
        (-3.30, 0.25, 10.75 - 3.383, 10.75 - 3.931),  # e+e- annihilation (~0.5 MeV)
        (-0.80, 0.22, 51.0,  51.0),                    # QCD crossover (~160 MeV)
        (-0.10, 0.30, 14.0,  14.0),                    # muon / pion / strange
        (0.25,  0.30, 10.5,  10.5),                    # charm + tau (~1.5 GeV)
        (0.75,  0.30, 10.5,  10.5),                    # bottom (~5 GeV)
        (1.65,  0.30, 10.0,  10.0),                    # W/Z/Higgs/top (~45-170 GeV)
    ]
    g_rho = np.full_like(x, G_STAR_0)
    g_s = np.full_like(x, G_STARS_0)
    for x0, w, dg_r, dg_s in steps:
        s = 0.5 * (1.0 + np.tanh((x - x0) / w))
        g_rho += dg_r * s
        g_s += dg_s * s
    # Rescale high-T limit to exact SM value 106.75
    hi_r = G_STAR_0 + sum(st[2] for st in steps)
    hi_s = G_STARS_0 + sum(st[3] for st in steps)
    g_rho = G_STAR_0 + (g_rho - G_STAR_0) * (106.75 - G_STAR_0) / (hi_r - G_STAR_0)
    g_s = G_STARS_0 + (g_s - G_STARS_0) * (106.75 - G_STARS_0) / (hi_s - G_STARS_0)
    return g_rho, g_s


def g_factor_of_T(T_gev):
    """G(T_k) = (g_*(T_k)/g_*(T_0)) * (g_*s(T_0)/g_*s(T_k))^(4/3)."""
    g_r, g_s = sm_g_star(T_gev)
    return (g_r / G_STAR_0) * (G_STARS_0 / g_s) ** (4.0 / 3.0)


def f_to_T_rd(f_hz):
    """Approximate horizon re-entry temperature T_k (GeV) for frequency f in RD."""
    # Iterative refinement for g_*(T)
    T = f_hz / 2.66e-8
    for _ in range(4):
        g_r, g_s = sm_g_star(T)
        T = (f_hz / 2.66e-8) * (g_r / 106.75) ** (-0.5) * (g_s / 106.75) ** (1.0 / 3.0)
    return np.maximum(T, T0_GEV)


def f_reh_from_T(T_reh_gev):
    """Horizon re-entry frequency f_reh (Hz) at reheating temperature T_reh."""
    g_r, g_s = sm_g_star(T_reh_gev)
    return 2.66e-8 * (g_r / 106.75) ** 0.5 * (g_s / 106.75) ** (-1.0 / 3.0) * T_reh_gev


# =============================================================================
# 3. EXACT BESSEL/HANKEL TRANSFER FUNCTION ACROSS w_reh -> 1/3 TRANSITION
# =============================================================================
def transfer_reheating_exact(x_arr, w):
    """
    Exact Bogoliubov transfer function T_w(x) where x = f / f_reh for an
    instantaneous transition from equation of state w to radiation (w = 1/3).

    In w-domination: a ~ tau^q, q = 2/(1 + 3w).
    Mode with h(0)=1: h(z) = Gamma(nu+1) (2/z)^nu J_nu(z), nu = q - 1/2.
    At transition: z_r = q * x, y_r = x.
    Matches to RD: h(y) = C1 * sin(y)/y + C2 * cos(y)/y.
    Returns C1^2 + C2^2.
    """
    x = np.asarray(x_arr, dtype=float)
    if abs(w - 1.0 / 3.0) < 1e-6:
        return np.ones_like(x)

    q = 2.0 / (1.0 + 3.0 * w)
    nu = q - 0.5
    pref = gamma(nu + 1.0)

    # Split small x (exact series limit -> 1) and moderate/large x
    out = np.ones_like(x)
    mask = x > 1e-3
    xm = x[mask]
    zr = q * xm

    # h(z_r) and d/d(z) h(z_r) using exact Bessel recurrence:
    # d/dz [z^-nu J_nu(z)] = - z^-nu J_{nu+1}(z)
    inv_pow = (2.0 / zr) ** nu
    h = pref * inv_pow * jv(nu, zr)
    dh_dz = -pref * inv_pow * jv(nu + 1.0, zr)
    # Convert derivative w.r.t. y = k(tau - tau_0) where dz/dy = 1
    dh_dy = dh_dz

    # In RD, let u(y) = y * h(y) = C1 sin(y) + C2 cos(y)
    # Then u(y_r) = y_r * h,  u'(y_r) = h + y_r * dh_dy
    # And C1^2 + C2^2 = u^2 + u'^2
    # Wait: for pure RD (q=1), z_r = y_r, J_{1/2}(y) = sqrt(2/(pi y)) sin(y),
    # so h = sin(y)/y, u = sin(y), u' = cos(y), C1^2 + C2^2 = 1 exactly!
    u = xm * h
    up = h + xm * dh_dy
    out[mask] = u ** 2 + up ** 2
    return out


# =============================================================================
# 4. EXACT INFLATIONARY MODEL: STAROBINSKY (FQG) & ALPHA-ATTRACTOR E-MODEL
# =============================================================================
def starobinsky_alpha_potential_funcs(alpha):
    """
    E-model alpha-attractor potential:
      V(phi) = V0 * (1 - exp(-c * phi))^2,  c = sqrt(2 / (3 alpha)), M_Pl = 1.
    Starobinsky corresponds to alpha = 1.
    """
    c = math.sqrt(2.0 / (3.0 * alpha))

    def y_of_phi(phi):
        return np.exp(-c * phi)

    def eps_V(phi):
        y = y_of_phi(phi)
        return 0.5 * (2.0 * c * y / (1.0 - y)) ** 2

    def eta_V(phi):
        y = y_of_phi(phi)
        return 2.0 * c * c * y * (2.0 * y - 1.0) / (1.0 - y) ** 2

    def dlnV_dphi(phi):
        y = y_of_phi(phi)
        return 2.0 * c * y / (1.0 - y)

    def V_norm(phi):
        return (1.0 - y_of_phi(phi)) ** 2

    return c, eps_V, eta_V, dlnV_dphi, V_norm


def solve_inflation_model(alpha, N_star):
    """
    Solve exact slow-roll trajectory from phi_end (eps_V=1) up to N_star e-folds.
    Returns dict with callable interpolants for H/H_*, eps, ln(k/k_*) etc.,
    plus pivot observables (n_s, r_GR, V_star/V_end, N_star).
    """
    c, eps_V, eta_V, dlnV_dphi, V_norm = starobinsky_alpha_potential_funcs(alpha)

    # Exact phi_end where eps_V = 1: sqrt(2) c y / (1 - y) = 1 => y_end = 1 / (1 + sqrt(2) c)
    y_end = 1.0 / (1.0 + math.sqrt(2.0) * c)
    phi_end = -math.log(y_end) / c

    # Integrate dphi / dN = V'/V = dlnV_dphi from N=0 (end) to N=N_star
    # Use analytic inverse N(y) for E-model:
    # dN = (1 - y) / (2 c y) dphi = -(1 - y) / (2 c^2 y^2) dy
    # N(y) = [1/y - 1/y_end + ln(y / y_end)] / (2 c^2)
    def N_of_phi(phi):
        y = math.exp(-c * phi)
        return (1.0 / y - 1.0 / y_end + math.log(y / y_end)) / (2.0 * c * c)

    def phi_of_N(N_val):
        if N_val <= 0.0:
            return phi_end
        return brentq(lambda p: N_of_phi(p) - N_val, phi_end, phi_end + 40.0 / c, xtol=1e-13)

    phi_star = phi_of_N(N_star)
    eps_star = float(eps_V(phi_star))
    eta_star = float(eta_V(phi_star))
    n_s = 1.0 - 6.0 * eps_star + 2.0 * eta_star
    r_gr = 16.0 * eps_star

    # Build dense grid from N = 0 (end) to N = N_star + 5 (to cover k < k_*)
    N_grid = np.concatenate([
        np.geomspace(1e-5, 1.0, 200),
        np.linspace(1.0, N_star + 4.0, 800),
    ])
    phi_grid = np.array([phi_of_N(n) for n in N_grid])
    V_grid = V_norm(phi_grid)
    eps_grid = eps_V(phi_grid)
    eta_grid = eta_V(phi_grid)

    V_star = float(V_norm(phi_star))
    V_end = float(V_norm(phi_end))
    # H^2 = V / (3 - eps) in exact Hamilton-Jacobi-like slow-roll
    H2_norm = (V_grid / (3.0 - eps_grid)) / (V_star / (3.0 - eps_star))
    H_norm = np.sqrt(H2_norm)

    # Fix overall V0 (GeV^4) from A_s = H_*^2 / (8 pi^2 M_Pl^2 eps_*)
    H_star_gev = M_PL * math.sqrt(8.0 * math.pi ** 2 * A_S_OBS * eps_star)
    # In Starobinsky, V0 = 3/4 M^2 M_Pl^2, and V_star = V0 * V_norm(phi_star) = (3 - eps_star) H_*^2 M_Pl^2
    V0_gev4 = (3.0 - eps_star) * (H_star_gev ** 2) * (M_PL ** 2) / V_star
    M_scalaron_gev = math.sqrt(4.0 * V0_gev4 / (3.0 * M_PL ** 2))
    rho_end_gev4 = 1.5 * V0_gev4 * V_end  # eps_H = 1 => rho = (3/2) V

    # Comoving wavenumber k / k_* = (a H) / (a_* H_*) = exp(N_star - N) * (H / H_*)
    ln_k_ratio = (N_star - N_grid) + np.log(H_norm)
    # Reverse so ln_k_ratio is strictly increasing
    order = np.argsort(ln_k_ratio)
    ln_k_ratio = ln_k_ratio[order]
    N_grid = N_grid[order]
    H_norm = H_norm[order]
    eps_grid = eps_grid[order]
    eta_grid = eta_grid[order]

    return {
        "alpha": alpha,
        "N_star": N_star,
        "n_s": n_s,
        "r_gr": r_gr,
        "eps_star": eps_star,
        "eta_star": eta_star,
        "H_star_gev": H_star_gev,
        "V_star_gev4": (3.0 - eps_star) * (H_star_gev ** 2) * (M_PL ** 2),
        "V0_gev4": V0_gev4,
        "M_scalaron_gev": M_scalaron_gev,
        "rho_end_gev4": rho_end_gev4,
        "ln_k_ratio": ln_k_ratio,
        "H_norm": H_norm,
        "eps_grid": eps_grid,
        "N_grid": N_grid,
        "ln_k_end_over_kstar": float(np.max(ln_k_ratio)),
    }


def compute_fqg_observables(N_star, xi_F):
    """Starobinsky + spin-2 fakeon with m_chi = xi_F * M."""
    sol = solve_inflation_model(alpha=1.0, N_star=N_star)
    m_chi = xi_F * sol["M_scalaron_gev"]
    H_star = sol["H_star_gev"]
    S_star = 1.0 / (1.0 + 2.0 * (H_star / m_chi) ** 2)
    r_fqg = sol["r_gr"] * S_star
    sol["xi_F"] = xi_F
    sol["m_chi_gev"] = m_chi
    sol["S_star"] = S_star
    sol["r_fqg"] = r_fqg
    # Scale-dependent S(k) along grid
    H_grid = H_star * sol["H_norm"]
    sol["S_grid"] = 1.0 / (1.0 + 2.0 * (H_grid / m_chi) ** 2)
    return sol


def match_alpha_twin(fqg_sol):
    """
    Find alpha-attractor E-model twin with IDENTICAL (r, n_s) at k_* = 0.05 Mpc^-1.
    """
    target_ns = fqg_sol["n_s"]
    target_r = fqg_sol["r_fqg"]

    def residual(params):
        alpha, N_a = params
        if alpha <= 0.05 or alpha > 5.0 or N_a < 40.0 or N_a > 85.0:
            return [1.0, 1.0]
        s = solve_inflation_model(alpha, N_a)
        return [s["n_s"] - target_ns, (s["r_gr"] - target_r) / target_r]

    res = root(residual, [fqg_sol["S_star"], fqg_sol["N_star"]], tol=1e-11)
    alpha_opt, N_opt = float(res.x[0]), float(res.x[1])
    twin = solve_inflation_model(alpha_opt, N_opt)
    return twin


def N_star_from_reheating(sol, w_reh, T_reh_gev):
    """
    Exact Liddle-Leach relation for N_* given (w_reh, T_reh_gev) and inflationary scale.
    """
    g_r, g_s = sm_g_star(T_reh_gev)
    rho_reh = (math.pi ** 2 / 30.0) * g_r * (T_reh_gev ** 4)
    rho_end = sol["rho_end_gev4"]
    H_star = sol["H_star_gev"]

    term_k = -math.log(K_PIVOT_MPC / A0H0_MPC)
    term_H = math.log(H_star / H0_GEV)
    term_reh = math.log(rho_reh / rho_end) / (3.0 * (1.0 + w_reh))
    term_0 = (1.0 / 3.0) * math.log(G_STARS_0 / g_s) + math.log(T0_GEV / T_reh_gev)
    return term_k + term_H + term_reh + term_0


def solve_T_reh_for_Nstar(N_target, w_reh, xi_F=1.0):
    """Find T_reh (GeV) that yields N_* = N_target for a given w_reh."""
    sol = solve_inflation_model(alpha=1.0, N_star=N_target)

    def f_root(log10_T):
        return N_star_from_reheating(sol, w_reh, 10.0 ** log10_T) - N_target

    # Check bracket [1e-2, 1e14] GeV
    fa, fb = f_root(-2.0), f_root(14.0)
    if fa * fb > 0:
        return None, fa, fb
    return 10.0 ** brentq(f_root, -2.0, 14.0, xtol=1e-8), fa, fb


def compute_sgwb_spectrum(f_hz, sol, w_reh, T_reh_gev, is_fqg=True):
    """
    Compute Omega_GW(f) h^2 over frequency array f_hz (Hz).
    Includes:
      - Exact inflationary P_t(k) = (2 H(k)^2 / (pi^2 M_Pl^2)) * [S(k) if FQG else 1]
      - Exact SM g_*(T_k), g_*s(T_k) transfer factor G(T_k)
      - Exact Bessel/Hankel Bogoliubov transfer function T_w(f/f_reh)
      - Matter-radiation equality enhancement T_eq(f/f_eq)
      - Smooth UV cutoff at f_end
    """
    ln_k_over_kstar = np.log(f_hz / F_PIVOT_HZ)
    # Clamp below pivot to nearest grid value (slow-roll extrapolation near CMB)
    ln_k_grid = sol["ln_k_ratio"]
    ln_k_end = float(ln_k_grid[-1])

    H_norm = np.interp(ln_k_over_kstar, ln_k_grid, sol["H_norm"],
                       left=sol["H_norm"][0], right=sol["H_norm"][-1])
    P_t_gr = 2.0 * (sol["H_star_gev"] * H_norm / (math.pi * M_PL)) ** 2

    if is_fqg:
        S_k = np.interp(ln_k_over_kstar, ln_k_grid, sol["S_grid"],
                        left=sol["S_grid"][0], right=sol["S_grid"][-1])
        P_t = P_t_gr * S_k
    else:
        P_t = P_t_gr

    # Reheating frequency and end-of-inflation frequency
    f_reh = f_reh_from_T(T_reh_gev)
    g_r, g_s = sm_g_star(T_reh_gev)
    rho_reh = (math.pi ** 2 / 30.0) * g_r * (T_reh_gev ** 4)
    rho_end = sol["rho_end_gev4"]
    exp_end = (1.0 + 3.0 * w_reh) / (6.0 * (1.0 + w_reh))
    f_end = f_reh * (rho_end / rho_reh) ** exp_end

    # Transfer functions
    T_k = f_to_T_rd(np.minimum(f_hz, f_reh))
    G_k = g_factor_of_T(T_k)
    T_w = transfer_reheating_exact(f_hz / f_reh, w_reh)
    # Matter-radiation equality enhancement (standard Turner-White-Lidsey fit)
    T_eq = 1.0 + 1.57 * (F_EQ_HZ / f_hz) + 3.42 * (F_EQ_HZ / f_hz) ** 2
    # Sharp/smooth cutoff at f_end (zero above f_end)
    cutoff = np.where(f_hz <= f_end, 1.0, 0.0)

    omega_gw_h2 = (OMEGA_R_H2 / 24.0) * P_t * G_k * T_w * T_eq * cutoff
    return omega_gw_h2, f_reh, f_end


def compute_delta_neff(f_hz, omega_gw_h2, f_bbn=1e-10):
    """Integrate Omega_GW(f) h^2 d ln f from f_bbn to f_max and convert to Delta N_eff."""
    mask = (f_hz >= f_bbn) & (omega_gw_h2 > 0)
    if np.sum(mask) < 2:
        return 0.0, 0.0
    ln_f = np.log(f_hz[mask])
    omega_tot_h2 = float(trapezoid(omega_gw_h2[mask], ln_f))
    d_neff = DELTA_NEFF_PREFACTOR * (omega_tot_h2 / OMEGA_GAMMA_H2)
    return d_neff, omega_tot_h2


# =============================================================================
# 5. DETECTOR SENSITIVITY CURVES (Omega_sens(f) h^2)
# =============================================================================
def omega_sens_lisa(f):
    """LISA strain-to-Omega sensitivity (Robson, Cornish, Liu 2019, sky-averaged)."""
    L = 2.5e9
    f_star = 19.09e-3
    P_oms = (1.5e-11) ** 2 * (1.0 + (2e-3 / f) ** 4)
    P_acc = (3.0e-15) ** 2 * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8e-3) ** 4)
    S_n = (10.0 / (3.0 * L ** 2)) * (P_oms + 2.0 * (1.0 + np.cos(f / f_star) ** 2) * P_acc / (2.0 * np.pi * f) ** 4) * (1.0 + 0.6 * (f / f_star) ** 2)
    return (2.0 * np.pi ** 2 / (3.0 * H0_HZ ** 2)) * (f ** 3) * S_n * (H_HUBBLE ** 2)


def omega_sens_et(f):
    """Einstein Telescope (ET-D) approximate analytical sensitivity for SGWB."""
    x = f / 100.0
    S_n = 1e-50 * (2.39e-27 * x ** (-15.64) + 0.349 * x ** (-2.145) + 1.76 * x ** (-0.12) + 0.409 * x ** (1.10)) ** 2
    # Triangular detector overlap factor ~ 1/sqrt(3) already approx included via n_det=2
    return (2.0 * np.pi ** 2 / (3.0 * H0_HZ ** 2)) * (f ** 3) * S_n * (H_HUBBLE ** 2)


def omega_sens_ce(f):
    """Cosmic Explorer (CE, 40 km) approximate analytical sensitivity for SGWB."""
    x = f / 100.0
    S_n = 1.0e-49 * (0.04 * (20.0 / f) ** 4 + 0.35 * (f / 100.0) ** (-0.6) + 0.25 * (f / 250.0) ** 2)
    return (2.0 * np.pi ** 2 / (3.0 * H0_HZ ** 2)) * (f ** 3) * S_n * (H_HUBBLE ** 2)


def omega_sens_decigo(f):
    """DECIGO (Yagi & Seto 2011) sky-averaged sensitivity for SGWB."""
    f_p = 7.36
    S_n = (7.05e-48 * (1.0 + (f / f_p) ** 2)
           + 4.8e-51 * (f ** (-4)) / (1.0 + (f / f_p) ** 2)
           + 5.33e-52 * (f ** (-4)))
    return (2.0 * np.pi ** 2 / (3.0 * H0_HZ ** 2)) * (f ** 3) * S_n * (H_HUBBLE ** 2)


def omega_sens_bbo(f):
    """BBO (Yagi & Seto 2011) sky-averaged sensitivity for SGWB."""
    S_n = 2.0e-49 * (f ** 2) + 4.58e-49 + 1.26e-52 * (f ** (-4))
    return (2.0 * np.pi ** 2 / (3.0 * H0_HZ ** 2)) * (f ** 3) * S_n * (H_HUBBLE ** 2)


DETECTORS = {
    "LISA":   {"func": omega_sens_lisa,   "fmin": 1e-5, "fmax": 1e-1,   "T_yr": 4.0, "n_det": 1},
    "ET":     {"func": omega_sens_et,     "fmin": 2.0,  "fmax": 2e3,    "T_yr": 3.0, "n_det": 2},
    "CE":     {"func": omega_sens_ce,     "fmin": 5.0,  "fmax": 2e3,    "T_yr": 3.0, "n_det": 2},
    "DECIGO": {"func": omega_sens_decigo, "fmin": 1e-3, "fmax": 1e2,    "T_yr": 4.0, "n_det": 2},
    "BBO":    {"func": omega_sens_bbo,    "fmin": 1e-3, "fmax": 1e2,    "T_yr": 4.0, "n_det": 2},
}


def compute_snr(omega_gw_h2, det_name, f_grid):
    d = DETECTORS[det_name]
    T_sec = d["T_yr"] * 3.15576e7
    mask = (f_grid >= d["fmin"]) & (f_grid <= d["fmax"]) & (omega_gw_h2 > 0)
    if np.sum(mask) < 5:
        return 0.0
    fm = f_grid[mask]
    sens = d["func"](fm)
    integrand = (omega_gw_h2[mask] / sens) ** 2
    return float(math.sqrt(d["n_det"] * T_sec * trapezoid(integrand, fm)))


def compute_twin_separation_sigma(omega_fqg, omega_twin, det_name, f_grid):
    d = DETECTORS[det_name]
    T_sec = d["T_yr"] * 3.15576e7
    mask = (f_grid >= d["fmin"]) & (f_grid <= d["fmax"]) & ((omega_fqg > 0) | (omega_twin > 0))
    if np.sum(mask) < 5:
        return 0.0
    fm = f_grid[mask]
    sens = d["func"](fm)
    integrand = ((omega_fqg[mask] - omega_twin[mask]) / sens) ** 2
    return float(math.sqrt(d["n_det"] * T_sec * trapezoid(integrand, fm)))


# =============================================================================
# 6. MAIN COMPUTATION & OUTPUT
# =============================================================================
def main():
    f_grid = np.geomspace(1e-18, 1e10, 4000)

    # First verify transfer function normalization for w = 1/3, 0.5, 0.75, 1.0
    print("=== TRANSFER FUNCTION CHECK T_w(x) ===")
    for w in [1.0 / 3.0, 0.5, 0.75, 1.0]:
        vals = transfer_reheating_exact(np.array([0.01, 1.0, 10.0, 100.0, 1000.0]), w)
        slope = np.log(vals[-1] / vals[-2]) / np.log(10.0)
        print(f"  w={w:.4f}: T_w(0.01,1,10,1e2,1e3) = {[round(v, 4) for v in vals]}  | high-x slope = {slope:.4f}")

    # Part A: Check exact (w_reh, T_reh) <-> N_* mapping
    print("\n=== N_* vs (w_reh, T_reh) MAPPING (FQG Starobinsky scale) ===")
    w_list = [0.5, 0.75, 1.0]
    N_targets = [60.0, 62.93, 64.0, 66.0, 68.0]
    nstar_table = []
    for w in w_list:
        for N_t in N_targets:
            T_r, fa, fb = solve_T_reh_for_Nstar(N_t, w)
            if T_r is not None:
                sol_tmp = compute_fqg_observables(N_t, xi_F=0.71)
                print(f"  w={w:.2f}, N_*={N_t:.2f} -> T_reh={T_r:.3e} GeV, f_reh={f_reh_from_T(T_r):.3e} Hz, n_s={sol_tmp['n_s']:.5f}, r_FQG(0.71)={sol_tmp['r_fqg']:.5f}")
                nstar_table.append({
                    "w_reh": w, "N_star": N_t, "T_reh_gev": T_r,
                    "f_reh_hz": float(f_reh_from_T(T_r)), "n_s": sol_tmp["n_s"],
                })
            else:
                print(f"  w={w:.2f}, N_*={N_t:.2f} -> out of [1e-2, 1e14] GeV (fa={fa:.2f}, fb={fb:.2f})")

    # Part B: Full parameter scan over xi_F, w_reh, T_reh
    xi_list = [0.71, 0.85, 1.0, 2.0]
    T_scan = [1e-2, 1e0, 1e2, 1e4, 1e6, 1e8, 1e10, 1e12]

    rows = []
    for xi_F in xi_list:
        for w in w_list:
            for T_reh in T_scan:
                # Self-consistent N_* for this (w, T_reh)
                # 2-step fixed-point iteration
                N_curr = 60.0
                for _ in range(5):
                    fqg = compute_fqg_observables(N_curr, xi_F)
                    N_curr = N_star_from_reheating(fqg, w, T_reh)
                if N_curr < 45.0 or N_curr > 80.0:
                    continue
                fqg = compute_fqg_observables(N_curr, xi_F)
                twin = match_alpha_twin(fqg)

                om_fqg, f_reh, f_end = compute_sgwb_spectrum(f_grid, fqg, w, T_reh, is_fqg=True)
                om_twin, _, _ = compute_sgwb_spectrum(f_grid, twin, w, T_reh, is_fqg=False)

                dneff_fqg, omtot_fqg = compute_delta_neff(f_grid, om_fqg)
                dneff_twin, omtot_twin = compute_delta_neff(f_grid, om_twin)

                peak_fqg = float(np.max(om_fqg))
                peak_twin = float(np.max(om_twin))
                # Ratio at high freq (f_end / 2) and at peak
                ratio_uv = float(om_fqg[np.argmin(np.abs(f_grid - 0.5 * f_end))] /
                                 max(om_twin[np.argmin(np.abs(f_grid - 0.5 * f_end))], 1e-40))

                snrs = {dn: compute_snr(om_fqg, dn, f_grid) for dn in DETECTORS}
                seps = {dn: compute_twin_separation_sigma(om_fqg, om_twin, dn, f_grid) for dn in DETECTORS}

                row = {
                    "xi_F": xi_F,
                    "w_reh": w,
                    "T_reh_gev": T_reh,
                    "N_star": round(N_curr, 4),
                    "n_s": round(fqg["n_s"], 6),
                    "r_fqg": round(fqg["r_fqg"], 6),
                    "S_star": round(fqg["S_star"], 5),
                    "alpha_twin": round(twin["alpha"], 5),
                    "N_twin": round(twin["N_star"], 4),
                    "M_scalaron_gev": fqg["M_scalaron_gev"],
                    "m_chi_gev": fqg["m_chi_gev"],
                    "f_reh_hz": f_reh,
                    "f_end_hz": f_end,
                    "peak_omega_fqg_h2": peak_fqg,
                    "peak_omega_twin_h2": peak_twin,
                    "uv_ratio_fqg_over_twin": ratio_uv,
                    "delta_neff_fqg": dneff_fqg,
                    "delta_neff_twin": dneff_twin,
                    "pass_planck_bbn": dneff_fqg < 0.28,
                    "pass_cmbs4_2sig": dneff_fqg < 0.06,
                    **{f"snr_{dn}": snrs[dn] for dn in DETECTORS},
                    **{f"sep_sig_{dn}": seps[dn] for dn in DETECTORS},
                }
                rows.append(row)

    # Save CSV
    csv_path = "/working_dir/c_4a85dbb74d88056e/sgwb_scan_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Save JSON summary
    summary = {
        "n_models": len(rows),
        "nstar_mapping": nstar_table,
        "p_act_lb_kination_window": [r for r in rows if r["N_star"] >= 62.93],
        "planck_bbn_violators": [r for r in rows if not r["pass_planck_bbn"]],
        "max_delta_neff_overall": max(r["delta_neff_fqg"] for r in rows),
        "max_delta_neff_N_ge_62_93": max((r["delta_neff_fqg"] for r in rows if r["N_star"] >= 62.93), default=0.0),
        "max_snr": {dn: max(r[f"snr_{dn}"] for r in rows) for dn in DETECTORS},
        "max_sep_sigma": {dn: max(r[f"sep_sig_{dn}"] for r in rows) for dn in DETECTORS},
    }
    json_path = "/working_dir/c_4a85dbb74d88056e/sgwb_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== SCAN COMPLETE: {len(rows)} models saved to CSV/JSON ===")
    print(f"Max Delta N_eff (all models): {summary['max_delta_neff_overall']:.4e}")
    print(f"Max Delta N_eff (N_* >= 62.93): {summary['max_delta_neff_N_ge_62_93']:.4e}")
    print(f"Number of Planck+BBN (>0.28) violators: {len(summary['planck_bbn_violators'])}")
    print("\nMax Detection SNR across scan:")
    for dn, v in summary["max_snr"].items():
        print(f"  {dn:6s}: {v:.4e}")
    print("\nMax FQG vs alpha-twin separation (sigma) across scan:")
    for dn, v in summary["max_sep_sigma"].items():
        print(f"  {dn:6s}: {v:.4e}")

    print("\n=== SAMPLE ROWS: KINATION (w=1.0), xi_F=0.71 ===")
    for r in rows:
        if r["xi_F"] == 0.71 and r["w_reh"] == 1.0:
            print(
                f"  T={r['T_reh_gev']:.0e} GeV | N_*={r['N_star']:.2f} | n_s={r['n_s']:.5f} | "
                f"r={r['r_fqg']:.5f} | f_reh={r['f_reh_hz']:.2e} | f_end={r['f_end_hz']:.2e} | "
                f"pk_Om={r['peak_omega_fqg_h2']:.2e} | dNeff={r['delta_neff_fqg']:.3e} | "
                f"UV_rat={r['uv_ratio_fqg_over_twin']:.3f} | BBO_SNR={r['snr_BBO']:.2e} | BBO_sep={r['sep_sig_BBO']:.2e}"
            )

    print("\n=== SAMPLE ROWS: xi_F=2.0, w=1.0 ===")
    for r in rows:
        if r["xi_F"] == 2.0 and r["w_reh"] == 1.0:
            print(
                f"  T={r['T_reh_gev']:.0e} GeV | N_*={r['N_star']:.2f} | n_s={r['n_s']:.5f} | "
                f"r={r['r_fqg']:.5f} | pk_Om={r['peak_omega_fqg_h2']:.2e} | dNeff={r['delta_neff_fqg']:.3e} | "
                f"UV_rat={r['uv_ratio_fqg_over_twin']:.3f}"
            )


if __name__ == "__main__":
    main()
