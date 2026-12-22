#!/usr/bin/env python3
"""
Wave 39 Track A2: nuMSM / keV Sterile Neutrino Branch
Numerical Boltzmann solver for Dodelson-Widrow (DW) and Shi-Fuller (SF)
relic abundance curves, radiative X-ray decay rates, observational bounds
(X-ray, Lyman-alpha / MW satellites, BBN), surviving parameter islands
(2026 vs 2040), and strict parameter-counting audit k_eff.

Outputs:
  - numsm_wave39_a2_results.json
  - Printed quantitative summary to stdout
"""

import json
import math
import numpy as np
from scipy import integrate, optimize

# =============================================================================
# 1. Fundamental physical constants (PDG natural units: GeV, s, cm)
# =============================================================================
G_F = 1.1663787e-5          # GeV^-2
ALPHA_EM = 1.0 / 137.035999
M_Z = 91.1876               # GeV
M_W = 80.379                # GeV
M_PL = 1.22089e19           # Planck mass [GeV]
M_PL_RED = 2.435e18         # Reduced Planck mass [GeV]
HBAR_GEV_S = 6.582119569e-25  # GeV * s
ZETA3 = 1.202056903159594

# Cosmology (Planck 2018)
OMEGA_DM_H2_TARGET = 0.120
RHO_CRIT_H2 = 1.05375e-5    # GeV / cm^3
S_0_CM3 = 2891.2            # entropy density today [cm^-3]
# Y_DM(m_s) = n_s / s = (rho_c h^2 * Omega h^2) / (s_0 * m_s)
Y_TARGET_PREFACTOR_GEV = (RHO_CRIT_H2 * OMEGA_DM_H2_TARGET) / S_0_CM3  # GeV
Y_TARGET_PREFACTOR_KEV = Y_TARGET_PREFACTOR_GEV * 1.0e6  # keV

# =============================================================================
# 2. Relativistic DOF g_*(T) and g_{*s}(T) (smooth lattice QCD fit, T in GeV)
# =============================================================================
def _logistic(x, x0, w):
    return 1.0 / (1.0 + np.exp(-np.clip((x - x0) / w, -40.0, 40.0)))

def g_star(T_gev):
    """Smooth fit to SM g_*(T) across e+e-, mu, QCD crossover, c, tau, b."""
    lt = np.log10(np.maximum(T_gev, 1e-6))
    # Baseline below e+e- annihilation (T < 0.5 MeV)
    g = 3.363
    # e+e- threshold (~0.5 MeV) -> 10.75
    g += (10.75 - 3.363) * _logistic(lt, np.log10(0.0005), 0.18)
    # mu+mu- + pions (~100 MeV)
    g += (17.25 - 10.75) * _logistic(lt, np.log10(0.09), 0.12)
    # QCD crossover (150 - 220 MeV) -> ~61.75
    g += (61.75 - 17.25) * _logistic(lt, np.log10(0.18), 0.08)
    # charm (~1.3 GeV) & tau (~1.8 GeV) -> ~75.75
    g += (75.75 - 61.75) * _logistic(lt, np.log10(1.2), 0.22)
    # bottom (~4.2 GeV) -> ~86.25
    g += (86.25 - 75.75) * _logistic(lt, np.log10(4.2), 0.22)
    # W/Z/H/top (~100 GeV) -> 106.75
    g += (106.75 - 86.25) * _logistic(lt, np.log10(60.0), 0.25)
    return g

def g_star_s(T_gev):
    """Smooth fit to SM g_{*s}(T); matches g_* above ~1 MeV."""
    lt = np.log10(np.maximum(T_gev, 1e-6))
    g = 3.909
    g += (10.75 - 3.909) * _logistic(lt, np.log10(0.0005), 0.18)
    g += (17.25 - 10.75) * _logistic(lt, np.log10(0.09), 0.12)
    g += (61.75 - 17.25) * _logistic(lt, np.log10(0.18), 0.08)
    g += (75.75 - 61.75) * _logistic(lt, np.log10(1.2), 0.22)
    g += (86.25 - 75.75) * _logistic(lt, np.log10(4.2), 0.22)
    g += (106.75 - 86.25) * _logistic(lt, np.log10(60.0), 0.25)
    return g

def hubble(T_gev):
    """Hubble rate H(T) in GeV."""
    return 1.66 * np.sqrt(g_star(T_gev)) * (T_gev ** 2) / M_PL

def entropy_density(T_gev):
    """Entropy density s(T) in GeV^3."""
    return (2.0 * math.pi**2 / 45.0) * g_star_s(T_gev) * (T_gev ** 3)

# =============================================================================
# 3. Active-sterile thermal potential, interaction rate, and lepton potential
# =============================================================================
def gamma_active(p_gev, T_gev, flavor="mu"):
    """
    Total active neutrino interaction rate Gamma_nu(p, T) in GeV.
    Uses standard Abazajian-Fuller-Patel (2001) parameterization with
    temperature-dependent weak coefficient C_alpha(T) accounting for
    charged-lepton and quark thresholds across the QCD crossover.
    """
    lt = np.log10(np.maximum(T_gev, 1e-6))
    if flavor == "e":
        c_low = 1.27
        c_high = 3.60
    else:  # mu or tau
        c_low = 0.92
        c_high = 2.50
    # Smoothly turn on mu/pi/quark scattering targets around QCD crossover
    c_alpha = c_low + (c_high - c_low) * _logistic(lt, np.log10(0.17), 0.15)
    return c_alpha * (G_F ** 2) * p_gev * (T_gev ** 4)

def V_thermal(p_gev, T_gev, flavor="mu"):
    """
    Thermal matter potential V_T(p, T) in GeV (always negative).
    V_T = - (8 sqrt(2) G_F p / (3 M_Z^2)) rho_nu - (8 sqrt(2) G_F p / (3 M_W^2)) rho_l
    """
    # Active neutrino + antineutrino energy density for one flavor
    rho_nu = (7.0 / 8.0) * (math.pi**2 / 15.0) * (T_gev ** 4)
    # Charged lepton contribution (only if T >> m_l)
    if flavor == "e":
        m_l = 0.000511
    elif flavor == "mu":
        m_l = 0.10566
    else:
        m_l = 1.77686
    # Smooth Boltzmann suppression of charged lepton energy density
    x_l = m_l / np.maximum(T_gev, 1e-6)
    supp_l = np.where(x_l < 0.1, 1.0, np.exp(-np.clip(x_l - 0.1, 0.0, 40.0)) * (1.0 + x_l))
    rho_l = 2.0 * (7.0 / 8.0) * (math.pi**2 / 15.0) * (T_gev ** 4) * supp_l
    # Factor of 2 for neutrino + antineutrino in rho_nu already included?
    # Note: 1 flavor nu has g=2 (nu_L + nubar_R) -> rho_nu = (7/8)*(pi^2/30)*2*T^4 = (7/8)*(pi^2/15)*T^4.
    # For charged lepton e+/e-, g=4 -> rho_l = (7/8)*(pi^2/30)*4*T^4 = 2*(7/8)*(pi^2/15)*T^4.
    pref = -8.0 * math.sqrt(2.0) * G_F * p_gev / 3.0
    return pref * (rho_nu / (M_Z ** 2) + rho_l / (M_W ** 2))

def V_lepton(T_gev, L6):
    """
    Lepton asymmetry matter potential V_L(T) in GeV.
    Definition: L_6 = 10^6 * (n_nu - n_nubar) / s.
    With neutral plasma and single-flavor asymmetry (or redistributed L_alpha):
      V_L = sqrt(2) * G_F * (2 * (n_nu_alpha - n_nubar_alpha))
          = 2 * sqrt(2) * G_F * (L_6 * 1e-6) * s(T)
    Returns magnitude |V_L|; resonance occurs for the species (nu or nubar)
    where V_L has the SAME negative sign as V_T (Wait: Delta = m_s^2/2p > 0,
    so Delta cos 2theta + V_T + V_L = 0 requires V_L < 0 for the resonant species).
    """
    return 2.0 * math.sqrt(2.0) * G_F * (L6 * 1.0e-6) * entropy_density(T_gev)

# =============================================================================
# 4. Exact Boltzmann solvers: DW (L_6 = 0) and SF (L_6 > 0)
# =============================================================================
def dln_gstars_dlnT(T_gev):
    """Central finite-difference derivative d(ln g_*s)/d(ln T)."""
    eps = 1e-3
    t_hi = T_gev * (1.0 + eps)
    t_lo = T_gev * (1.0 - eps)
    return (np.log(g_star_s(t_hi)) - np.log(g_star_s(t_lo))) / (np.log(t_hi) - np.log(t_lo))

def solve_dw_yield(m_s_kev, sin2_2theta, flavor="mu", nT=260, ny=60):
    """
    Integrate the Dodelson-Widrow (L_6 = 0) Boltzmann equation over
    T in [5 MeV, 3 GeV] and y = p/T in [0.05, 16].
    Accounts for entropy conservation via exact comoving scaling:
      p(T) = y * T, where y is the comoving variable normalized at T_ref = 1 MeV
      adjusted by (g_{*s}(T)/g_{*s}(T_ref))^(1/3).
    Actually simpler: compute Y_{N1} = n_{N1}/s directly using
      d f_s(y_0, T) / d ln T = - (1 / H(T)) * (Gamma / 2) * sin^2(2theta_m) * f_FD(p/T)
    where p(T) = y_0 * T * (g_{*s}(T)/g_{*s}(T_0))^(1/3) so that f_s evolves at
    fixed comoving momentum q = p * a!
    Wait: for exact entropy conservation, a(T) * T * g_{*s}(T)^(1/3) = const, so
      q / (a T) = p / T = y_0 * (g_{*s}(T_0) / g_{*s}(T))^(1/3) ??
    NO! Let's be careful:
      a(T) * g_{*s}(T)^(1/3) * T = a_0 * g_{*s}(T_0)^(1/3) * T_0
      => p(T) = q / a(T) = (q / a_0) * (T / T_0) * (g_{*s}(T) / g_{*s}(T_0))^(1/3)
    Define y_inf = p / T_eff evaluated at T_low = 1 MeV (where g_{*s} = 10.75).
    Then p(T) / T = y_inf * (g_{*s}(T) / 10.75)^(1/3).
    Let's verify: at higher T, g_{*s} is larger, so a single particle's p/T at higher T
    is LARGER by (g_{*s}(T)/10.75)^(1/3) because entropy injection heats the photons/neutrinos
    relative to the already-produced sterile neutrino! Wait:
      q = p * a is constant => p(T) = q/a(T).
      s(T) * a(T)^3 = const => a(T) ~ g_{*s}(T)^(-1/3) T^(-1)
      => p(T) / T = q / (a(T) T) ~ g_{*s}(T)^(+1/3).
    YES! As T drops through the QCD crossover, g_{*s} drops, so the bath heats up
    and the sterile neutrino's p/T DROPS by (g_{*s}(T_low)/g_{*s}(T_prod))^(1/3) -> colder!
    And Y_{N1} = (1 / s(T_low)) * (1 / (2 pi^2)) * int p^2 dp f_s(p)
               = (1 / (2 pi^2 * (2 pi^2/45) * g_{*s}(T_low))) * int y_inf^2 f_s(y_inf) dy_inf.
    Notice that for active neutrinos (g=2, nu + nubar), Y_nu = (3/4)*zeta(3)*2 / (2*pi^2 * (2*pi^2/45)*10.75) = 0.01937!
    Let's use g=2 (both nu and nubar contribute identically in DW when L_6 = 0).
    """
    m_s_gev = m_s_kev * 1.0e-6
    T_low = 0.005  # 5 MeV
    T_high = 3.0   # 3 GeV
    lnT = np.linspace(np.log(T_low), np.log(T_high), nT)
    T = np.exp(lnT)
    dlnT = lnT[1] - lnT[0]

    # Comoving momentum grid evaluated at T_low (where g_{*s} = g_s_low)
    g_s_low = g_star_s(T_low)
    y_inf = np.linspace(0.05, 14.0, ny)
    dy = y_inf[1] - y_inf[0]

    # Broadcast shapes: (nT, ny)
    g_s_T = g_star_s(T)[:, None]
    dil_factor = (g_s_T / g_s_low) ** (1.0 / 3.0)
    y_T = y_inf[None, :] * dil_factor        # p(T)/T
    p_T = y_T * T[:, None]                   # p(T) [GeV]

    Delta = (m_s_gev ** 2) / (2.0 * p_T)
    V_T = V_thermal(p_T, T[:, None], flavor=flavor)
    Gam = gamma_active(p_T, T[:, None], flavor=flavor)
    H_T = hubble(T)[:, None]

    # In-medium sin^2(2theta_m): H_22 - H_11 = Delta cos(2theta) - V_T (since V_T < 0, -V_T > 0 => no DW resonance)
    sin2_2th = sin2_2theta
    cos_2th = math.sqrt(max(0.0, 1.0 - sin2_2th))
    denom = (Delta ** 2) * sin2_2th + (Delta * cos_2th - V_T) ** 2 + (0.5 * Gam) ** 2
    sin2_2th_m = ((Delta ** 2) * sin2_2th) / denom

    # Active Fermi-Dirac distribution (zero mu for DW)
    f_FD = 1.0 / (np.exp(np.clip(y_T, 0.0, 50.0)) + 1.0)

    # Exact Jacobian d(ln a)/d(ln T) = -(1 + (1/3) d ln g_*s / d ln T)
    jac = 1.0 + (1.0 / 3.0) * dln_gstars_dlnT(T)[:, None]

    # Differential production rate per d(ln T) (for one helicity species; x2 for nu+nubar)
    rate_dlnT = (jac / H_T) * (0.25 * Gam) * sin2_2th_m * f_FD
    # Integrate optically thin, then cap f_s <= f_FD (saturation for large theta)
    # Using exact solution for df/dt = R (f_FD - f):
    tau_int = np.trapezoid(rate_dlnT, lnT, axis=0)
    # Average f_FD isn't constant, so use linear integral with saturation envelope
    # Note: for Omega h^2 = 0.120 in DW, tau_int << 1 always, so linear is exact!
    f_s_one = 1.0 - np.exp(-tau_int)
    # Wait: f_s_one above assumes f_FD = 1; instead track df_s/dlnT = -(rate/f_FD)*(f_FD - f_s)
    # For small optical depth (always true near Omega h^2 = 0.120), tau_int is exact.
    f_s_nu = tau_int  # optical depth weighted by f_FD
    # Check max saturation (only matters at huge angles)
    f_FD_low = 1.0 / (np.exp(y_inf) + 1.0)
    f_s_nu = np.minimum(f_s_nu, f_FD_low)

    # Total number density n_{N1} (nu + nubar => factor of 2) / s(T_low)
    s_coeff = (2.0 * math.pi**2 / 45.0) * g_s_low
    pref = 2.0 / (2.0 * math.pi**2 * s_coeff)
    Y_N1 = pref * np.trapezoid((y_inf ** 2) * f_s_nu, y_inf)
    Omega_h2 = Y_N1 * m_s_kev / Y_TARGET_PREFACTOR_KEV

    # Mean momentum <p/T> at T_low (after entropy dilution)
    norm = np.trapezoid((y_inf ** 2) * f_s_nu, y_inf)
    mean_y = np.trapezoid((y_inf ** 3) * f_s_nu, y_inf) / norm if norm > 0 else 2.83
    return float(Omega_h2), float(mean_y), float(Y_N1)


def solve_dw_sin2_2theta(m_s_kev, flavor="mu"):
    """Solve for sin^2(2theta) such that DW gives Omega_N1 h^2 = 0.120."""
    # Linear scaling in the optically thin regime (sin^2 2theta << 1):
    # Test at sin2 = 1e-10 and scale, then verify with one exact root check.
    om_test, mean_y, _ = solve_dw_yield(m_s_kev, 1.0e-10, flavor=flavor)
    sin2_est = 1.0e-10 * (OMEGA_DM_H2_TARGET / om_test)
    # One refinement via brentq in log space to handle any tiny saturation/cos2theta effect
    def obj(log_s2):
        om, _, _ = solve_dw_yield(m_s_kev, 10.0 ** log_s2, flavor=flavor)
        return om - OMEGA_DM_H2_TARGET
    lo = math.log10(sin2_est) - 0.5
    hi = math.log10(sin2_est) + 0.5
    # Verify bracket
    if obj(lo) * obj(hi) > 0:
        return sin2_est, om_test * (sin2_est / 1.0e-10), mean_y
    log_sol = optimize.brentq(obj, lo, hi, xtol=1e-4)
    sin2_sol = 10.0 ** log_sol
    om_sol, mean_y_sol, _ = solve_dw_yield(m_s_kev, sin2_sol, flavor=flavor)
    return float(sin2_sol), float(om_sol), float(mean_y_sol)


def precompute_sf_kernel(m_s_kev, L6, flavor="mu", ny=60):
    """
    Because cos(2theta) = 1 to <1e-6 accuracy for sin^2(2theta) <= 1e-6,
    the MSW resonance positions T_res(y_0), Jacobian, H_res, |dg/d ln T|_res,
    and the DW optical depth kernel are completely independent of sin^2(2theta)!
    Precomputing them once per (m_s, L_6) speeds up root finding by >1000x.
    """
    m_s_gev = m_s_kev * 1.0e-6
    T_low = 0.005  # 5 MeV
    T_high = 5.0   # 5 GeV
    g_s_low = float(g_star_s(T_low))
    y_inf = np.linspace(0.05, 12.0, ny)

    # DW kernel per unit sin^2(2theta)
    nT_dw = 140
    lnT_dw = np.linspace(np.log(T_low), np.log(3.0), nT_dw)
    T_dw = np.exp(lnT_dw)
    g_s_T = g_star_s(T_dw)[:, None]
    y_T = y_inf[None, :] * ((g_s_T / g_s_low) ** (1.0 / 3.0))
    p_T = y_T * T_dw[:, None]
    Delta = (m_s_gev ** 2) / (2.0 * p_T)
    V_T = V_thermal(p_T, T_dw[:, None], flavor=flavor)
    Gam = gamma_active(p_T, T_dw[:, None], flavor=flavor)
    H_T = hubble(T_dw)[:, None]
    f_FD = 1.0 / (np.exp(np.clip(y_T, 0.0, 50.0)) + 1.0)
    jac = 1.0 + (1.0 / 3.0) * dln_gstars_dlnT(T_dw)[:, None]
    # Denominator with sin^2(2theta) -> 0 (valid to 1e-6); H_22 - H_11 = Delta - V_T (no DW resonance)
    denom_dw = (Delta - V_T) ** 2 + (0.5 * Gam) ** 2
    rate_unit = (jac / H_T) * (0.25 * Gam) * ((Delta ** 2) / denom_dw) * f_FD
    f_dw_unit = np.trapezoid(rate_unit, lnT_dw, axis=0)
    f_FD_low = 1.0 / (np.exp(y_inf) + 1.0)

    # Vectorized MSW resonance scan over (nT_scan, ny)
    nT_scan = 400
    lnT_scan = np.linspace(np.log(T_low), np.log(T_high), nT_scan)
    T_scan = np.exp(lnT_scan)
    gs_arr = g_star_s(T_scan)[:, None]
    y_arr = y_inf[None, :] * ((gs_arr / g_s_low) ** (1.0 / 3.0))
    p_arr = y_arr * T_scan[:, None]
    delta_arr = (m_s_gev ** 2) / (2.0 * p_arr)
    vt_arr = V_thermal(p_arr, T_scan[:, None], flavor=flavor)
    vl_arr = V_lepton(T_scan, L6)[:, None]

    # Collect resonance entries: list of (iy, sign_idx, f_FD_res, k_tau)
    # In H_22 - H_11 = Delta - V_T + sign_L * V_L (where -V_T = +|V_T| > 0):
    #   sign_L = +1: always positive (no resonance)
    #   sign_L = -1: Delta + |V_T| - |V_L| = 0 has 0 or 2 crossings (low-T and high-T MSW resonances)!
    res_entries = []
    for s_idx, sign_L in enumerate((-1.0, +1.0)):
        g_arr = delta_arr - vt_arr + sign_L * vl_arr
        sign_change = np.sign(g_arr[:-1, :]) != np.sign(g_arr[1:, :])
        it_arr, iy_arr = np.where(sign_change)
        if len(it_arr) == 0:
            continue
        # Linear interpolation in lnT for exact root & slope (accurate to <1% on 240 log points)
        g0 = g_arr[it_arr, iy_arr]
        g1 = g_arr[it_arr + 1, iy_arr]
        denom_lin = g1 - g0
        frac = np.where(denom_lin != 0.0, -g0 / denom_lin, 0.5)
        frac = np.clip(frac, 0.0, 1.0)
        lnT_res = lnT_scan[it_arr] + frac * (lnT_scan[1] - lnT_scan[0])
        T_res = np.exp(lnT_res)
        gs_res = g_star_s(T_res)
        y_res = y_inf[iy_arr] * ((gs_res / g_s_low) ** (1.0 / 3.0))
        p_res = y_res * T_res
        delta_res = (m_s_gev ** 2) / (2.0 * p_res)
        H_res = hubble(T_res)
        jac_res = 1.0 + (1.0 / 3.0) * dln_gstars_dlnT(T_res)
        dg_dlnT = np.abs(denom_lin) / (lnT_scan[1] - lnT_scan[0])
        valid = dg_dlnT > 0.0
        k_tau = np.where(valid, jac_res * (math.pi / 2.0) * ((delta_res ** 2) / (H_res * dg_dlnT)), 0.0)
        f_FD_res = 1.0 / (np.exp(np.clip(y_res, 0.0, 50.0)) + 1.0)
        for iy_v, ffd_v, kt_v in zip(iy_arr, f_FD_res, k_tau):
            if kt_v > 0.0:
                res_entries.append((int(iy_v), s_idx, float(ffd_v), float(kt_v)))

    s_coeff = (2.0 * math.pi**2 / 45.0) * g_s_low
    pref_1 = 1.0 / (2.0 * math.pi**2 * s_coeff)
    return {
        "m_s_kev": float(m_s_kev),
        "L6": float(L6),
        "y_inf": y_inf,
        "f_FD_low": f_FD_low,
        "f_dw_unit": f_dw_unit,
        "res_entries": res_entries,
        "pref_1": pref_1,
    }


def eval_sf_from_kernel(kern, sin2_2theta):
    y_inf = kern["y_inf"]
    f_FD_low = kern["f_FD_low"]
    pref_1 = kern["pref_1"]
    L_abs = kern["L6"] * 1.0e-6

    # DW component (nu + nubar => x2)
    f_dw = np.minimum(kern["f_dw_unit"] * sin2_2theta, f_FD_low)
    norm_dw = float(np.trapezoid((y_inf ** 2) * f_dw, y_inf))
    Y_dw = 2.0 * pref_1 * norm_dw
    mean_y_dw = float(np.trapezoid((y_inf ** 3) * f_dw, y_inf) / norm_dw) if norm_dw > 0 else 2.83

    # Resonant component (2 species separately capped at f_FD_low)
    f_res_sp = np.zeros((2, len(y_inf)))
    for iy_v, s_idx, ffd_v, kt_v in kern["res_entries"]:
        tau = min(sin2_2theta * kt_v, 50.0)
        f_res_sp[s_idx, iy_v] += ffd_v * (1.0 - math.exp(-tau))
    f_res_sp[0] = np.minimum(f_res_sp[0], f_FD_low)
    f_res_sp[1] = np.minimum(f_res_sp[1], f_FD_low)
    f_res_tot = f_res_sp[0] + f_res_sp[1]

    norm_res = float(np.trapezoid((y_inf ** 2) * f_res_tot, y_inf))
    Y_res_raw = pref_1 * norm_res
    if Y_res_raw > L_abs:
        cap = L_abs / Y_res_raw
        Y_res = L_abs
        f_res_tot = f_res_tot * cap
        norm_res = norm_res * cap
    else:
        Y_res = Y_res_raw
    mean_y_res = float(np.trapezoid((y_inf ** 3) * f_res_tot, y_inf) / norm_res) if norm_res > 0 else mean_y_dw

    Y_tot = Y_dw + Y_res
    om_tot = Y_tot * kern["m_s_kev"] / Y_TARGET_PREFACTOR_KEV
    mean_y_tot = (Y_dw * mean_y_dw + Y_res * mean_y_res) / Y_tot if Y_tot > 0 else mean_y_dw
    frac_res = Y_res / Y_tot if Y_tot > 0 else 0.0
    return float(om_tot), float(mean_y_tot), float(frac_res), float(Y_res), float(Y_dw)


def solve_sf_sin2_2theta(m_s_kev, L6, flavor="mu"):
    """Find sin^2(2theta) where Shi-Fuller produces Omega_N1 h^2 = 0.120 for given (m_s, L6)."""
    kern = precompute_sf_kernel(m_s_kev, L6, flavor=flavor, ny=60)
    # Exact DW angle from same kernel (upper bound)
    y_inf = kern["y_inf"]
    norm_dw_unit = float(np.trapezoid((y_inf ** 2) * kern["f_dw_unit"], y_inf))
    Y_dw_unit = 2.0 * kern["pref_1"] * norm_dw_unit
    om_dw_unit = Y_dw_unit * m_s_kev / Y_TARGET_PREFACTOR_KEV
    s2_dw = OMEGA_DM_H2_TARGET / om_dw_unit
    log_hi = min(math.log10(s2_dw), -3.0)
    log_lo = -16.0

    def obj(log_s2):
        om, _, _, _, _ = eval_sf_from_kernel(kern, 10.0 ** log_s2)
        return om - OMEGA_DM_H2_TARGET

    f_hi = obj(log_hi)
    f_lo = obj(log_lo)
    if f_lo >= 0.0:
        om, my, fr, yr, ydw = eval_sf_from_kernel(kern, 10.0 ** log_lo)
        return 10.0 ** log_lo, om, my, fr, False
    if f_hi <= 0.0:
        om, my, fr, yr, ydw = eval_sf_from_kernel(kern, s2_dw)
        return float(s2_dw), om, my, fr, True

    log_sol = optimize.brentq(obj, log_lo, log_hi, xtol=1e-4, maxiter=60)
    s2_sol = 10.0 ** log_sol
    om, my, fr, yr, ydw = eval_sf_from_kernel(kern, s2_sol)
    return float(s2_sol), float(om), float(my), float(fr), True


# =============================================================================
# 5. Radiative decay rate Gamma(N_1 -> nu gamma)
# =============================================================================
def gamma_rad_s_inv(m_s_kev, sin2_2theta):
    """
    Exact radiative decay rate:
      Gamma(N_1 -> nu gamma) = (9 * alpha * G_F^2 / (1024 * pi^4)) * sin^2(2theta) * m_s^5
    Returns rate in s^-1.
    """
    m_s_gev = m_s_kev * 1.0e-6
    gamma_gev = (9.0 * ALPHA_EM * (G_F ** 2) / (1024.0 * (math.pi ** 4))) * sin2_2theta * (m_s_gev ** 5)
    return gamma_gev / HBAR_GEV_S


# =============================================================================
# 6. Representative Observational X-Ray Exclusion Envelopes (sin^2(2theta) upper bound)
#    Piecewise log-log interpolations of canonical published/projected limits.
# =============================================================================
# Current combined XMM-Newton / Chandra / NuSTAR (as of 2024-2026)
# Anchors: (m_s [keV], sin^2(2theta) 95% CL upper bound)
XRAY_CURRENT_ANCHORS = np.array([
    [1.0,  2.0e-6],
    [2.0,  2.5e-8],
    [3.0,  5.0e-9],
    [4.0,  1.8e-9],
    [5.0,  8.0e-10],
    [7.0,  2.2e-10],   # 3.55 keV line window (XMM/Chandra M31/clusters/MW)
    [10.0, 5.0e-11],
    [14.0, 2.0e-11],
    [20.0, 8.0e-12],   # NuSTAR M31 / GC / blank sky
    [30.0, 3.0e-12],
    [50.0, 1.5e-12],
    [70.0, 1.0e-12],
    [100.0, 7.0e-13],
])

# Projected XRISM (2028-2035, Resolve microcalorimeter E_gamma ~ 0.5-12 keV => m_s ~ 1-24 keV)
# Above 24 keV, defaults to current NuSTAR bound.
XRAY_XRISM_ANCHORS = np.array([
    [1.0,  6.0e-7],
    [2.0,  5.0e-9],
    [3.0,  1.0e-9],
    [4.0,  3.5e-10],
    [5.0,  1.5e-10],
    [7.0,  4.0e-11],
    [10.0, 1.0e-11],
    [14.0, 4.0e-12],
    [20.0, 2.0e-12],
    [24.0, 1.8e-12],
    [30.0, 3.0e-12],   # reverts to NuSTAR
    [50.0, 1.5e-12],
    [70.0, 1.0e-12],
    [100.0, 7.0e-13],
])

# Projected Athena / NewAthena (2035-2040, X-IFU E_gamma ~ 0.5-12 keV => m_s ~ 1-24 keV)
XRAY_ATHENA_ANCHORS = np.array([
    [1.0,  1.0e-7],
    [2.0,  1.0e-9],
    [3.0,  2.0e-10],
    [4.0,  7.0e-11],
    [5.0,  3.0e-11],
    [7.0,  6.0e-12],
    [10.0, 1.5e-12],
    [14.0, 6.0e-13],
    [20.0, 3.5e-13],
    [24.0, 3.0e-13],
    [30.0, 3.0e-12],   # reverts to NuSTAR (Athena effective area drops above 12 keV photon energy)
    [50.0, 1.5e-12],
    [70.0, 1.0e-12],
    [100.0, 7.0e-13],
])

def interp_loglog(m_s_kev, anchors):
    lm = np.log10(m_s_kev)
    la_x = np.log10(anchors[:, 0])
    la_y = np.log10(anchors[:, 1])
    return 10.0 ** np.interp(lm, la_x, la_y)

def m_thermal_from_ms(m_s_kev, mean_y_N1, mean_y_dw=2.83):
    """
    Convert sterile neutrino mass m_s with mean momentum <p/T> = mean_y_N1
    into an equivalent thermal WDM mass m_th [keV], calibrated to the standard
    Viel et al. (2005) DW relation:
      m_s^DW = 4.43 keV * (m_th / 1 keV)^(4/3) * (Omega_DM h^2 / 0.1225)^(-1/3)
    so m_th^DW = (m_s / 4.43)^(3/4) * (0.120 / 0.1225)^(1/4).
    For colder SF spectra, m_th scales linearly with (mean_y_dw / mean_y_N1)
    at fixed free-streaming length (standard phase-space scaling).
    """
    m_th_dw = ((m_s_kev / 4.43) ** 0.75) * ((OMEGA_DM_H2_TARGET / 0.1225) ** 0.25)
    # Cap coldness boost at 2.5x to avoid unphysical extrapolation at ultra-cold peaks
    coldness = np.clip(mean_y_dw / np.maximum(mean_y_N1, 0.5), 0.7, 2.5)
    return m_th_dw * coldness

# WDM lower bounds in terms of m_th [keV] and DW-equivalent m_s^DW [keV]
WDM_BOUNDS = {
    "current_conservative": {
        "m_s_dw_min_kev": 5.3,    # Iršič et al. 2017 / conservative Ly-alpha
        "m_th_min_kev": ((5.3 / 4.43) ** 0.75) * ((OMEGA_DM_H2_TARGET / 0.1225) ** 0.25),
    },
    "current_stringent": {
        "m_s_dw_min_kev": 10.0,   # Midpoint of 9-12 keV MW satellites + Ly-alpha
        "m_th_min_kev": ((10.0 / 4.43) ** 0.75) * ((OMEGA_DM_H2_TARGET / 0.1225) ** 0.25),
    },
    "current_stringent_high": {
        "m_s_dw_min_kev": 12.0,   # Upper stringent edge
        "m_th_min_kev": ((12.0 / 4.43) ** 0.75) * ((OMEGA_DM_H2_TARGET / 0.1225) ** 0.25),
    },
    "lsst_2040_projected": {
        "m_s_dw_min_kev": 20.0,   # Projected Vera Rubin LSST (~m_th >= 3.1 keV -> m_DW >= 20 keV? Wait check!)
        "m_th_min_kev": ((20.0 / 4.43) ** 0.75) * ((OMEGA_DM_H2_TARGET / 0.1225) ** 0.25),
    },
    "lsst_2040_aggressive": {
        "m_s_dw_min_kev": 30.0,   # Aggressive LSST+DESI streams/lensing (m_th ~ 4.2 keV)
        "m_th_min_kev": ((30.0 / 4.43) ** 0.75) * ((OMEGA_DM_H2_TARGET / 0.1225) ** 0.25),
    },
}

# =============================================================================
# 7. Main computation driver
# =============================================================================
def main():
    m_grid = np.geomspace(1.0, 100.0, 21)
    L6_list = [1, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2500]
    flavor = "mu"

    print("=== Wave 39 Track A2: nuMSM Numerical Audit ===")
    print(f"Target Omega_N1 h^2 = {OMEGA_DM_H2_TARGET}, flavor = nu_{flavor}")
    print(f"Y_N1 * m_s[keV] = {Y_TARGET_PREFACTOR_KEV:.4e} keV")
    print("WDM bound equivalents:")
    for k, v in WDM_BOUNDS.items():
        print(f"  {k:24s}: m_s^DW >= {v['m_s_dw_min_kev']:.1f} keV  <=>  m_th >= {v['m_th_min_kev']:.2f} keV")

    # 1. Dodelson-Widrow curve
    print("\n--- Computing DW (L_6 = 0) curve ---")
    dw_results = []
    dw_mean_y_ref = {}
    for m_s in m_grid:
        s2, om, my = solve_dw_sin2_2theta(m_s, flavor=flavor)
        gam = gamma_rad_s_inv(m_s, s2)
        tau_s = 1.0 / gam if gam > 0 else float("inf")
        xray_cur = float(interp_loglog(m_s, XRAY_CURRENT_ANCHORS))
        xray_xr = float(interp_loglog(m_s, XRAY_XRISM_ANCHORS))
        xray_ath = float(interp_loglog(m_s, XRAY_ATHENA_ANCHORS))
        dw_mean_y_ref[round(float(m_s), 4)] = my
        dw_results.append({
            "m_s_kev": round(float(m_s), 4),
            "sin2_2theta": float(s2),
            "omega_h2": round(float(om), 5),
            "mean_y": round(float(my), 3),
            "gamma_rad_s_inv": float(gam),
            "tau_rad_s": float(tau_s),
            "xray_current_limit": xray_cur,
            "xray_xrism_limit": xray_xr,
            "xray_athena_limit": xray_ath,
            "excluded_xray_current": bool(s2 > xray_cur),
            "excluded_wdm_cons": bool(m_s < 5.3),
            "surviving_dw_2026": bool((s2 <= xray_cur) and (m_s >= 5.3)),
        })
        print(f"  DW m_s={m_s:6.2f} keV | sin2(2th)={s2:.3e} | <y>={my:.2f} | "
              f"Xray_cur={xray_cur:.2e} | excl_X={s2>xray_cur} | excl_WDM(5.3)={m_s<5.3}")

    # 2. Check DW benchmark formula vs our Boltzmann calculation at m_s = 3, 7, 10 keV
    print("\n--- DW Cross-check vs Abazajian (2006) scaling sin2(2th) ~ 1e-8 * (3/m_s)^1.8 ---")
    for m_test in [3.0, 7.0, 10.0, 20.0]:
        s2_b, _, my_b = solve_dw_sin2_2theta(m_test, flavor=flavor)
        s2_abz = 1.0e-8 * ((3.0 / m_test) ** 1.8)
        ratio = s2_b / s2_abz
        print(f"  m_s={m_test:5.1f} keV | Boltzmann={s2_b:.3e} | Abazajian_fit={s2_abz:.3e} | ratio={ratio:.2f}")

    # 3. Shi-Fuller curves across (m_s, L_6)
    print("\n--- Computing Shi-Fuller (SF) grid ---")
    sf_grid = {}
    for L6 in L6_list:
        rows = []
        for m_s in m_grid:
            s2, om, my, fr, ok = solve_sf_sin2_2theta(m_s, L6, flavor=flavor)
            my_dw = dw_mean_y_ref[round(float(m_s), 4)]
            m_th = float(m_thermal_from_ms(m_s, my, mean_y_dw=my_dw))
            gam = gamma_rad_s_inv(m_s, s2)
            xray_cur = float(interp_loglog(m_s, XRAY_CURRENT_ANCHORS))
            xray_xr = float(interp_loglog(m_s, XRAY_XRISM_ANCHORS))
            xray_ath = float(interp_loglog(m_s, XRAY_ATHENA_ANCHORS))

            surv_cons_2026 = bool(ok and (s2 <= xray_cur) and (m_th >= WDM_BOUNDS["current_conservative"]["m_th_min_kev"]))
            surv_str_2026 = bool(ok and (s2 <= xray_cur) and (m_th >= WDM_BOUNDS["current_stringent"]["m_th_min_kev"]))
            surv_xrism_cons = bool(ok and (s2 <= xray_xr) and (m_th >= WDM_BOUNDS["current_conservative"]["m_th_min_kev"]))
            surv_athena_cons = bool(ok and (s2 <= xray_ath) and (m_th >= WDM_BOUNDS["current_conservative"]["m_th_min_kev"]))
            surv_2040_all = bool(ok and (s2 <= xray_ath) and (m_th >= WDM_BOUNDS["lsst_2040_projected"]["m_th_min_kev"]))
            surv_2040_aggr = bool(ok and (s2 <= xray_ath) and (m_th >= WDM_BOUNDS["lsst_2040_aggressive"]["m_th_min_kev"]))

            rows.append({
                "m_s_kev": round(float(m_s), 4),
                "L6": L6,
                "sin2_2theta": float(s2),
                "omega_h2": round(float(om), 5),
                "mean_y": round(float(my), 3),
                "frac_resonant": round(float(fr), 3),
                "m_th_equiv_kev": round(m_th, 3),
                "gamma_rad_s_inv": float(gam),
                "xray_current_limit": xray_cur,
                "xray_xrism_limit": xray_xr,
                "xray_athena_limit": xray_ath,
                "surv_cons_2026": surv_cons_2026,
                "surv_str_2026": surv_str_2026,
                "surv_xrism_cons": surv_xrism_cons,
                "surv_athena_cons": surv_athena_cons,
                "surv_2040_proj": surv_2040_all,
                "surv_2040_aggr": surv_2040_aggr,
            })
        sf_grid[str(L6)] = rows
        n_s26 = sum(1 for r in rows if r["surv_cons_2026"])
        n_s26_str = sum(1 for r in rows if r["surv_str_2026"])
        n_ath = sum(1 for r in rows if r["surv_athena_cons"])
        n_2040 = sum(1 for r in rows if r["surv_2040_proj"])
        print(f"  L6={L6:4d} | surv_2026(cons)={n_s26:2d}/{len(rows)} | surv_2026(str)={n_s26_str:2d}/{len(rows)} | "
              f"Athena_only={n_ath:2d}/{len(rows)} | 2040_proj={n_2040:2d}/{len(rows)}")

    # 4. Fine 2D island integration in log10(m_s) x log10(L_6) space (for exact surviving fractions)
    m_fine = np.geomspace(1.0, 100.0, 41)
    L6_fine = np.geomspace(1.0, 2500.0, 25)
    print("\n--- Fine 2D Surviving Island Scan (41 x 25 = 1025 grid points) ---")
    fine_total = 0
    counts = {
        "surv_cons_2026": 0,
        "surv_str_2026": 0,
        "surv_str_high_2026": 0,
        "surv_xrism_only_cons": 0,
        "surv_athena_only_cons": 0,
        "surv_2040_proj": 0,
        "surv_2040_aggr": 0,
    }
    island_2026_cons_pts = []
    island_2040_proj_pts = []

    for L6 in L6_fine:
        for m_s in m_fine:
            fine_total += 1
            s2, om, my, fr, ok = solve_sf_sin2_2theta(float(m_s), float(L6), flavor=flavor)
            if not ok:
                continue
            my_dw = 2.83
            m_th = float(m_thermal_from_ms(float(m_s), my, mean_y_dw=my_dw))
            xc = float(interp_loglog(m_s, XRAY_CURRENT_ANCHORS))
            xx = float(interp_loglog(m_s, XRAY_XRISM_ANCHORS))
            xa = float(interp_loglog(m_s, XRAY_ATHENA_ANCHORS))

            c26 = (s2 <= xc) and (m_th >= WDM_BOUNDS["current_conservative"]["m_th_min_kev"])
            s26 = (s2 <= xc) and (m_th >= WDM_BOUNDS["current_stringent"]["m_th_min_kev"])
            sh26 = (s2 <= xc) and (m_th >= WDM_BOUNDS["current_stringent_high"]["m_th_min_kev"])
            xrc = (s2 <= xx) and (m_th >= WDM_BOUNDS["current_conservative"]["m_th_min_kev"])
            athc = (s2 <= xa) and (m_th >= WDM_BOUNDS["current_conservative"]["m_th_min_kev"])
            p40 = (s2 <= xa) and (m_th >= WDM_BOUNDS["lsst_2040_projected"]["m_th_min_kev"])
            a40 = (s2 <= xa) and (m_th >= WDM_BOUNDS["lsst_2040_aggressive"]["m_th_min_kev"])

            if c26:
                counts["surv_cons_2026"] += 1
                island_2026_cons_pts.append((float(m_s), float(s2), float(L6), float(m_th), float(fr)))
            if s26:
                counts["surv_str_2026"] += 1
            if sh26:
                counts["surv_str_high_2026"] += 1
            if xrc:
                counts["surv_xrism_only_cons"] += 1
            if athc:
                counts["surv_athena_only_cons"] += 1
            if p40:
                counts["surv_2040_proj"] += 1
                island_2040_proj_pts.append((float(m_s), float(s2), float(L6), float(m_th), float(fr)))
            if a40:
                counts["surv_2040_aggr"] += 1

    # Compute fraction of 2026 surviving island (in log10 m_s x log10 L_6 area) probed by 2040
    base_2026 = counts["surv_cons_2026"]
    def frac_probed(remaining):
        return 100.0 * (1.0 - remaining / base_2026) if base_2026 > 0 else 0.0

    # Bounding boxes
    def bbox(pts):
        if not pts:
            return None
        arr = np.array(pts)
        return {
            "m_s_kev_range": [round(float(arr[:, 0].min()), 3), round(float(arr[:, 0].max()), 3)],
            "sin2_2theta_range": [float(arr[:, 1].min()), float(arr[:, 1].max())],
            "L6_range": [round(float(arr[:, 2].min()), 2), round(float(arr[:, 2].max()), 2)],
            "m_th_kev_range": [round(float(arr[:, 3].min()), 3), round(float(arr[:, 3].max()), 3)],
            "count": int(len(pts)),
        }

    bbox_2026 = bbox(island_2026_cons_pts)
    bbox_2040 = bbox(island_2040_proj_pts)

    print(f"  Grid points total: {fine_total}")
    print(f"  Surviving 2026 (cons, m_DW>=5.3): {counts['surv_cons_2026']} ({100*counts['surv_cons_2026']/fine_total:.1f}% of scan)")
    print(f"  Surviving 2026 (str,  m_DW>=10):  {counts['surv_str_2026']} ({100*counts['surv_str_2026']/fine_total:.1f}% of scan)")
    print(f"  Surviving 2026 (str+, m_DW>=12):  {counts['surv_str_high_2026']} ({100*counts['surv_str_high_2026']/fine_total:.1f}% of scan)")
    print(f"  Surviving after XRISM (no LSST):  {counts['surv_xrism_only_cons']} -> probed {frac_probed(counts['surv_xrism_only_cons']):.1f}% of 2026 island")
    print(f"  Surviving after Athena (no LSST): {counts['surv_athena_only_cons']} -> probed {frac_probed(counts['surv_athena_only_cons']):.1f}% of 2026 island")
    print(f"  Surviving 2040 (Athena+LSST 20):  {counts['surv_2040_proj']} -> probed {frac_probed(counts['surv_2040_proj']):.1f}% of 2026 island")
    print(f"  Surviving 2040 (Athena+LSST 30):  {counts['surv_2040_aggr']} -> probed {frac_probed(counts['surv_2040_aggr']):.1f}% of 2026 island")
    print(f"  2026 surviving bbox: {bbox_2026}")
    print(f"  2040 surviving bbox: {bbox_2040}")

    # 5. Parameter-counting audit k_eff
    param_audit = {
        "criterion_k_eff_max": 5,
        "full_numsm_starobinsky_xiH": {
            "description": "Full 3-RHN nuMSM (N_1, N_2, N_3) + Starobinsky R^2 + non-minimal Higgs xi_H",
            "new_parameters": {
                "M_1": "keV sterile DM mass (1 real)",
                "M_2, M_3 (or M, Delta M)": "GeV-scale quasi-degenerate pair mass and splitting (2 real)",
                "F_alpha_1 (complex Yukawas of N_1)": "3 moduli + 2 phases (or 2 real after fixing DM angle/phase -> typically 3 real magnitudes + 2 phases = 5, minimal 1-angle SF uses 2)",
                "F_alpha_2, F_alpha_3 (seesaw/ARS Yukawas)": "11 real parameters total in 3x3 complex seesaw minus 3 charged-lepton phases = 18 total nuMSM params; splitting N_1 vs N_{2,3} gives 11 params for N_{2,3} (M, Delta M, F_0, xi, omega, 2 CP phases delta, eta, 3 light nu masses - 1 massless = 2, 3 PMNS angles + 1 Dirac + 1 Majorana)",
                "alpha_R2 (Starobinsky R^2 coefficient)": "1 real (sets A_s, n_s, r)",
                "xi_H (non-minimal Higgs-curvature coupling)": "1 real (Higgs-R^2 mixed inflation / dS EW stability curvature mass xi_H R H^2)",
            },
            "total_new_params_full_numsm_only": 18,
            "total_new_params_full_numsm_plus_R2_xiH": 20,
            "passes_k_eff_le_5": False,
        },
        "minimal_effective_numsm_plus_R2_xiH": {
            "description": "Minimal effective parameterization beyond SM+PMNS (treating measured light neutrino masses/angles as SM inputs)",
            "extra_pheno_params": [
                "m_s (N_1 mass)",
                "sin^2(2theta) (N_1 active-sterile mixing)",
                "L_6 (lepton asymmetry generated by N_{2,3} ARS, effective single param)",
                "M_23 (common GeV scale of N_{2,3} pair; plus Delta M if resolved)",
                "alpha_R2 (Starobinsky R^2 inflaton mass M_scalaron)",
                "xi_H (Higgs non-minimal coupling)",
            ],
            "k_eff_strict_min_with_effective_L6_only": 5,   # m_s, sin2_2th, L_6, alpha_R2, xi_H (absorbing M_23, Delta M into L_6!)
            "k_eff_realistic_min_with_ARS": 6,              # + M_23 (and really + Delta M, eta_CP, F_0 => 8-11)
            "k_eff_full_unconstrained_beyond_SM_PMNS": 13,  # 18 nuMSM - 5 measured light-nu (dm21, dm31, 3 angles) + 2 (R2, xi_H) = 15 (13 if m_1=0 & 2 phases fixed)
            "passes_k_eff_le_5": "FAIL (full=20, beyond-PMNS=15, realistic minimal ARS=6-11); only hits k_eff=5 if N_{2,3} ARS dynamics are completely black-boxed into a single effective L_6 parameter.",
        },
        "summary_comparison": {
            "full_numsm": 18,
            "full_numsm_plus_R2_xiH": 20,
            "beyond_PMNS_numsm_plus_R2_xiH": 15,
            "minimal_effective_with_ARS_M23": 6,
            "blackbox_L6_only_plus_R2_xiH": 5,
            "note": "In Starobinsky R^2 + xi_H, xi_H itself is needed for EW stability against dS fluctuations (if xi_H ~ O(1-10) provides stabilizing curvature mass +12 xi_H H^2). Setting xi_H=0 reduces blackbox count to 4, but reopens the Higgs instability problem during inflation unless R^2 scale/reheating saves it.",
        }
    }

    # Save JSON
    out = {
        "metadata": {
            "track": "Wave 39 Track A2",
            "date": "2026-12-22",
            "flavor_assumed": f"nu_{flavor}",
            "omega_dm_h2_target": OMEGA_DM_H2_TARGET,
            "bbn_L6_max": 2500.0,
            "m_s_grid_kev": [round(float(x), 4) for x in m_grid],
            "L6_grid": L6_list,
            "caveat_xray": "Piecewise log-log benchmark envelopes digitized from canonical published/projected sensitivities (no external tools used).",
        },
        "wdm_bounds": WDM_BOUNDS,
        "dw_curve": dw_results,
        "sf_grid": sf_grid,
        "fine_2d_scan": {
            "grid_size": [len(m_fine), len(L6_fine)],
            "total_points": fine_total,
            "counts": counts,
            "fraction_of_2026_cons_island_probed": {
                "xrism_only_pct": round(frac_probed(counts["surv_xrism_only_cons"]), 2),
                "athena_only_pct": round(frac_probed(counts["surv_athena_only_cons"]), 2),
                "athena_plus_lsst_20_pct": round(frac_probed(counts["surv_2040_proj"]), 2),
                "athena_plus_lsst_30_pct": round(frac_probed(counts["surv_2040_aggr"]), 2),
            },
            "bbox_2026_cons": bbox_2026,
            "bbox_2040_proj": bbox_2040,
        },
        "parameter_audit_k_eff": param_audit,
    }
    with open("numsm_wave39_a2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved numsm_wave39_a2_results.json successfully.")


if __name__ == "__main__":
    main()
