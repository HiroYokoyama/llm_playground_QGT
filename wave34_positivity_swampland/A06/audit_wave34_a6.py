#!/usr/bin/env python3
"""
Wave 34 Track A6: Exact Numerical Audit of Cauchy-Horizon-Free Regular Black Holes
and Compact Objects:
  (a) Inner-extremal regular BH (Carballo-Rubio et al. 2022-2024: degenerate kappa_- = 0)
  (b) Simpson-Visser regular black-bounce / traversable wormhole (a/M in [1e-3, 3.0])
  (c) Asymmetric quantum bounce (Lewandowski-Ma-Yang-Zhang 2023 LQG bounce)
  (d) Horizonless ultra-compact object / gravastar thin-shell (epsilon in [1e-10, 1e-1])

Evaluates across M = 10 M_sun, Sgr A* (4e6 M_sun), and M87* (6.5e9 M_sun).
Saves JSON and CSV summaries in the current working directory.
"""

import csv
import json
import math
import numpy as np
from scipy import integrate, optimize

# ==============================================================================
# Physical constants (SI)
# ==============================================================================
G_SI = 6.67430e-11          # m^3 kg^-1 s^-2
C_SI = 2.99792458e8         # m s^-1
HBAR_SI = 1.054571817e-34   # J s
MSUN_KG = 1.98847e30        # kg
L_PLANCK = math.sqrt(HBAR_SI * G_SI / C_SI**3)  # ~1.616255e-35 m
T_PLANCK = L_PLANCK / C_SI                      # ~5.391247e-44 s
GAMMA_BI = 0.2375                               # Barbero-Immirzi parameter
ALPHA_LMYZ_SI = 16.0 * math.sqrt(3.0) * math.pi * (GAMMA_BI**3) * (L_PLANCK**2)

MASSES_MSUN = {
    "10_Msun": 10.0,
    "SgrA_star": 4.0e6,
    "M87_star": 6.5e9,
}

# Schwarzschild reference values (G = c = 1, M = 1)
R_PH_SCHW = 3.0
R_SH_SCHW = 3.0 * math.sqrt(3.0)               # 5.196152422706632
OMEGA_QNM_SCHW_R = 0.37367168                  # l=2, n=0 gravitational (Leaver 1985)
OMEGA_QNM_SCHW_I = -0.08896232                 # l=2, n=0 gravitational
OMEGA_EIK_SCHW_R = 2.5 / (3.0 * math.sqrt(3.0))  # (l+1/2) Omega_c for l=2
OMEGA_EIK_SCHW_I = -0.5 / (3.0 * math.sqrt(3.0)) # -(n+1/2) lambda_L for n=0

# Pre-2050 observational thresholds (from prompt)
THRESH_SHADOW = 0.01   # 1% (optimistic ngEHT; conservative EHT ~5%)
THRESH_QNM = 1.0e-3    # 10^-3 (LISA / Einstein Telescope)


def mass_scales(m_msun):
    m_kg = m_msun * MSUN_KG
    r_g = G_SI * m_kg / (C_SI**2)
    r_s = 2.0 * r_g
    t_g = G_SI * m_kg / (C_SI**3)
    return {
        "M_Msun": m_msun,
        "r_g_m": r_g,
        "r_s_m": r_s,
        "t_g_s": t_g,
        "lP_over_rg": L_PLANCK / r_g,
        "lP_over_rs": L_PLANCK / r_s,
    }


# ==============================================================================
# General geometry helpers for ds^2 = -f(r) dt^2 + dr^2/f(r) + R(r)^2 dOmega^2
# (in geometric units G = c = 1, M = 1)
# ==============================================================================
def geometry_invariants(f_func, R_func, r, h=None):
    """High-precision central finite-difference curvature & stress-energy tensor."""
    if h is None:
        h = max(1e-6, abs(r) * 1e-5)
    f0 = f_func(r)
    fp = f_func(r + h)
    fm = f_func(r - h)
    f1 = (fp - fm) / (2.0 * h)
    f2 = (fp - 2.0 * f0 + fm) / (h * h)

    R0 = R_func(r)
    Rp = R_func(r + h)
    Rm = R_func(r - h)
    R1 = (Rp - Rm) / (2.0 * h)
    R2 = (Rp - 2.0 * R0 + Rm) / (h * h)

    # Orthonormal Riemann components
    R0101 = -0.5 * f2
    R0202 = -0.5 * f1 * R1 / R0
    R1212 = -(f1 * R1 + 2.0 * f0 * R2) / (2.0 * R0)
    R2323 = (1.0 - f0 * R1 * R1) / (R0 * R0)

    K = 4.0 * (R0101**2 + 2.0 * R0202**2 + 2.0 * R1212**2 + R2323**2)

    # Einstein tensor G^mu_nu = 8 pi T^mu_nu
    inv8pi = 1.0 / (8.0 * math.pi)
    rho = inv8pi * (R2323 - (f1 * R1 + 2.0 * f0 * R2) / R0)
    pr = inv8pi * (-R2323 + f1 * R1 / R0)
    pt = inv8pi * (0.5 * f2 + (f1 * R1 + f0 * R2) / R0)

    nec_r = rho + pr          # = -f R'' / (4 pi R)
    nec_t = rho + pt
    sec_sum = rho + pr + 2.0 * pt  # = (f'' + 2 f' R'/R)/(8 pi)
    return {
        "r": r, "f": f0, "f1": f1, "f2": f2,
        "R": R0, "R1": R1, "R2": R2,
        "K": K, "rho": rho, "pr": pr, "pt": pt,
        "nec_r": nec_r, "nec_t": nec_t, "sec_sum": sec_sum,
    }


def compute_null_geodesic_observables(f_func, R_func, r_min_search, r_max_search=20.0):
    """
    Finds the unstable outer photon sphere r_ph (maximum of V_eff = f/R^2),
    shadow radius r_sh = 1/sqrt(V_eff(r_ph)), orbital frequency Omega_c,
    Lyapunov exponent lambda_L, and eikonal l=2 QNM shifts relative to Schwarzschild.
    Also checks for any inner local minimum of V_eff (stable anti-photon sphere).
    """
    def V(r):
        R = R_func(r)
        return f_func(r) / (R * R)

    def neg_V(r):
        return -V(r)

    # Coarse grid scan to locate maxima and minima of V(r)
    grid = np.linspace(r_min_search, r_max_search, 4000)
    vals = np.array([V(float(x)) for x in grid])

    maxima = []
    minima = []
    # Check left boundary r = r_min_search for anti-photon sphere (e.g., r = 0 in SV 2 < a < 3)
    if r_min_search == 0.0 and vals[0] > 0 and vals[1] > vals[0]:
        minima.append((0.0, float(vals[0])))
    for i in range(1, len(grid) - 1):
        if vals[i] > vals[i - 1] and vals[i] >= vals[i + 1] and vals[i] > 0:
            res = optimize.minimize_scalar(neg_V, bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-12})
            maxima.append((float(res.x), float(-res.fun)))
        elif vals[i] < vals[i - 1] and vals[i] <= vals[i + 1] and vals[i] > 0:
            res = optimize.minimize_scalar(V, bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-12})
            minima.append((float(res.x), float(res.fun)))

    if not maxima:
        # Check boundary r_min_search (e.g., Simpson-Visser a >= 3M throat)
        r_ph = float(r_min_search)
        V_ph = V(r_ph)
    else:
        # Outermost maximum is the outer photon sphere
        r_ph, V_ph = maxima[-1]

    r_sh = 1.0 / math.sqrt(V_ph)
    delta_r_sh_rel = (r_sh - R_SH_SCHW) / R_SH_SCHW

    # Lyapunov exponent in coordinate time (Cardoso et al. 2009 Eq. (17)):
    # lambda_L = sqrt( - (V_eff''(r_ph) * f(r_ph)^2) / (2 * V_eff(r_ph)) )
    # (for ds^2 = -f dt^2 + dr^2/f + R^2 dOmega^2, (dr/dt)^2 = f^2 (1 - b^2 f/R^2))
    h = 1e-5
    f_ph = f_func(r_ph)
    V_p = V(r_ph + h)
    V_0 = V(r_ph)
    V_m = V(r_ph - h)
    V2 = (V_p - 2.0 * V_0 + V_m) / (h * h)
    Omega_c = math.sqrt(V_0)
    lam_sq = max(0.0, -0.5 * (f_ph**2) * V2 / V_0)
    lambda_L = math.sqrt(lam_sq)

    omega_eik_R = 2.5 * Omega_c
    omega_eik_I = -0.5 * lambda_L
    delta_omega_R_rel = (omega_eik_R - OMEGA_EIK_SCHW_R) / OMEGA_EIK_SCHW_R
    delta_omega_I_rel = (abs(omega_eik_I) - abs(OMEGA_EIK_SCHW_I)) / abs(OMEGA_EIK_SCHW_I)

    return {
        "r_ph": r_ph,
        "r_sh": r_sh,
        "delta_r_sh_rel": delta_r_sh_rel,
        "Omega_c": Omega_c,
        "lambda_L": lambda_L,
        "omega_eik_R": omega_eik_R,
        "omega_eik_I": omega_eik_I,
        "delta_omega_R_rel": delta_omega_R_rel,
        "delta_omega_I_rel": delta_omega_I_rel,
        "has_anti_photon_sphere": len(minima) > 0,
        "anti_photon_spheres": [m[0] for m in minima],
    }


# ==============================================================================
# (a) Inner-Extremal Regular BH (Carballo-Rubio et al. 2022-2024)
# f(r) = [(r - r_+)(r - r_-)^3] / [(r - r_+)(r - r_-)^3 + 2 M r^3]
# with r_+ = 2M - 3 r_-  (vanishing 1/r^2 charge term; 0 < r_- < M/2)
# Exact ADM mass M, exact outer horizon r_+, exact triple-root inner horizon r_-
# (kappa_- = 0), exact regular flat core at r = 0, strictly pole-free on [0, inf).
# ==============================================================================
def audit_inner_extremal():
    r_minus_values = [1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.4, 0.49]
    results = []
    for rm in r_minus_values:
        rp = 2.0 - 3.0 * rm
        def f_ie(r, rp=rp, rm=rm):
            num = (r - rp) * (r - rm)**3
            return num / (num + 2.0 * r**3)
        def R_ie(r):
            return r

        # Outer surface gravity kappa_+ = f'(r_+)/2
        h_k = max(1e-8, rm * 1e-6)
        kappa_plus = 0.5 * (f_ie(rp + h_k) - f_ie(rp - h_k)) / (2.0 * h_k)
        # Analytical kappa_+ = (r_+ - r_-)^3 / (4 M r_+^3)
        kappa_plus_exact = ((rp - rm)**3) / (4.0 * rp**3)
        # Inner surface gravity kappa_- = f'(r_-)/2 (exact 0)
        kappa_minus = 0.5 * abs((f_ie(rm + h_k) - f_ie(rm - h_k)) / (2.0 * h_k))

        # Exact K(r) max on [0, 5]
        rs = np.concatenate([
            np.linspace(1e-4, rm * 0.99, 300),
            np.linspace(rm * 0.99, rm * 1.01, 200),
            np.linspace(rm * 1.01, rp, 500),
            np.linspace(rp, 5.0, 400),
        ])
        ks = []
        min_nec_t = 1e99
        min_sec = 1e99
        for x in rs:
            inv = geometry_invariants(f_ie, R_ie, float(x), h=max(1e-7, float(x) * 1e-5))
            ks.append((inv["K"], float(x)))
            min_nec_t = min(min_nec_t, inv["nec_t"])
            min_sec = min(min_sec, inv["sec_sum"])
        K_max, r_K_max = max(ks, key=lambda t: t[0])

        # Integrated tangential NEC violation over [0, inf) where nec_t < 0
        def nec_t_neg(x):
            val = geometry_invariants(f_ie, R_ie, x, h=max(1e-7, x * 1e-5))["nec_t"]
            return val if val < 0.0 else 0.0

        grid_int = np.logspace(math.log10(max(1e-4, rm * 0.1)), math.log10(10.0), 600)
        y_int = np.array([nec_t_neg(float(x)) for x in grid_int])
        I_nec_t_neg = float(np.trapezoid(y_int, grid_int))

        obs = compute_null_geodesic_observables(f_ie, R_ie, r_min_search=rp + 1e-3, r_max_search=10.0)

        results.append({
            "r_minus_over_M": rm,
            "r_plus_over_M": rp,
            "kappa_plus_M": kappa_plus_exact,
            "kappa_minus_M": kappa_minus,
            "K_max_M4": K_max,
            "r_K_max_over_M": r_K_max,
            "I_nec_r": 0.0,  # R'' = 0 identically
            "min_nec_t_M2": min_nec_t,
            "I_nec_t_neg_M": I_nec_t_neg,
            "min_sec_M2": min_sec,
            "r_ph_over_M": obs["r_ph"],
            "r_sh_over_M": obs["r_sh"],
            "delta_r_sh_rel": obs["delta_r_sh_rel"],
            "delta_omega_R_rel": obs["delta_omega_R_rel"],
            "delta_omega_I_rel": obs["delta_omega_I_rel"],
            "has_anti_photon_sphere": obs["has_anti_photon_sphere"],
        })
    return results


# ==============================================================================
# (b) Simpson-Visser Regular Black-Bounce / Traversable Wormhole
# ds^2 = -(1 - 2M/sqrt(r^2+a^2)) dt^2 + dr^2/(1 - 2M/sqrt(r^2+a^2)) + (r^2+a^2) dOmega^2
# ==============================================================================
def audit_simpson_visser():
    a_values = [1e-3, 1e-2, 0.1, 0.5, 1.0, 1.5, 1.99, 2.0, 2.01, 2.2, 2.5, 2.9, 3.0]
    results = []
    for a in a_values:
        def f_sv(r, a=a):
            return 1.0 - 2.0 / math.sqrt(r * r + a * a)
        def R_sv(r, a=a):
            return math.sqrt(r * r + a * a)

        # Analytic K(0) at throat r = 0
        K0_exact = 4.0 * (3.0 * a * a - 8.0 * a + 9.0) / (a**6)

        # Scan r >= 0 for global max of K(r)
        rs = np.concatenate([
            np.array([0.0]),
            np.logspace(-5, math.log10(max(1.0, 5.0 * a)), 600),
        ])
        ks = []
        min_nec_r = 1e99
        min_nec_t = 1e99
        min_sec = 1e99
        for x in rs:
            inv = geometry_invariants(f_sv, R_sv, float(x), h=max(1e-6, float(x) * 1e-5))
            ks.append((inv["K"], float(x)))
            if inv["f"] > 0:
                min_nec_r = min(min_nec_r, inv["nec_r"])
            min_nec_t = min(min_nec_t, inv["nec_t"])
            min_sec = min(min_sec, inv["sec_sum"])
        K_max, r_K_max = max(ks, key=lambda t: t[0])

        # Exact closed-form radial ANEC integral: int_{-inf}^{inf} (rho+p_r)/f dr = -1/(8a)
        I_anec_exact = -1.0 / (8.0 * a)
        I_anec_num, _ = integrate.quad(
            lambda r: -a * a / (4.0 * math.pi * (r * r + a * a)**2),
            -np.inf, np.inf, epsabs=1e-12, epsrel=1e-10
        )

        # Branch classification
        if a < 2.0:
            branch = "regular_black_bounce"
            r_h = math.sqrt(4.0 - a * a)
            r_min_search = r_h + 1e-3
        elif a == 2.0:
            branch = "extremal_one_way_wormhole"
            r_h = 0.0
            r_min_search = 1e-3
        else:
            branch = "traversable_wormhole"
            r_h = None
            r_min_search = 0.0

        obs = compute_null_geodesic_observables(f_sv, R_sv, r_min_search=r_min_search, r_max_search=12.0)

        results.append({
            "a_over_M": a,
            "branch": branch,
            "r_h_over_M": r_h,
            "K_at_0_exact_M4": K0_exact,
            "K_max_M4": K_max,
            "r_K_max_over_M": r_K_max,
            "I_anec_exact_M": I_anec_exact,
            "I_anec_num_M": I_anec_num,
            "min_nec_r_ext_M2": min_nec_r if min_nec_r < 1e90 else None,
            "min_nec_t_M2": min_nec_t,
            "min_sec_M2": min_sec,
            "r_ph_over_M": obs["r_ph"],
            "r_sh_over_M": obs["r_sh"],
            "delta_r_sh_rel": obs["delta_r_sh_rel"],
            "delta_omega_R_rel": obs["delta_omega_R_rel"],
            "delta_omega_I_rel": obs["delta_omega_I_rel"],
            "has_anti_photon_sphere": obs["has_anti_photon_sphere"],
            "anti_photon_sphere_r": obs["anti_photon_spheres"],
        })
    return results


# ==============================================================================
# (c) Asymmetric Quantum Bounce (Lewandowski-Ma-Yang-Zhang 2023 LQG BH)
# f(r) = 1 - 2M/r + alpha M^2 / r^4,   alpha = 16 sqrt(3) pi gamma^3 l_P^2
# Bounce radius: r_b = (2 alpha M)^(1/3)
# ==============================================================================
def audit_lmyz():
    # First: exact Planck-scale results for the 3 astrophysical masses
    astro_results = []
    for name, m_msun in MASSES_MSUN.items():
        sc = mass_scales(m_msun)
        alpha_tilde = ALPHA_LMYZ_SI / (sc["r_g_m"]**2)  # dimensionless alpha / M^2
        rb_over_M = (2.0 * alpha_tilde)**(1.0 / 3.0)
        # Leading analytic shifts from f(r) = 1 - 2/r + alpha_tilde/r^4:
        # r_ph = 3 - (2/9) * alpha_tilde * ... actually f - r f'/2 = 0:
        # 1 - 3/r + 3 alpha_tilde / r^4 = 0 => r_ph = 3 - alpha_tilde / 27
        # r_sh = r_ph / sqrt(f(r_ph)) => delta_r_sh / r_sh = -alpha_tilde / 162
        delta_r_sh_analytic = -alpha_tilde / 162.0
        # Omega_c = 1/r_sh => delta Omega_c / Omega_c = +alpha_tilde / 162
        delta_omega_R_analytic = alpha_tilde / 162.0
        # K at bounce radius r_b = (2 alpha_tilde)^(1/3):
        # Algebraically: rb^12 = 16 * alpha_tilde^4, so
        # K_b * M^4 = 468 * alpha_tilde^2 / (16 * alpha_tilde^4) = 29.25 / alpha_tilde^2
        # (Exact leading term; next term is -192/8 / alpha_tilde^2 = -24 / alpha_tilde^2,
        #  and 48/4 / alpha_tilde^2 = +12 / alpha_tilde^2 => net exact coefficient = 17.25!)
        # Exact sum: 48/4 - 192/8 + 468/16 = 12 - 24 + 29.25 = 17.25 / alpha_tilde^2!
        alpha_over_lP2 = ALPHA_LMYZ_SI / (L_PLANCK**2)
        K_b_M4_exact_leading = 17.25 / (alpha_tilde**2)
        K_b_times_lP4 = 17.25 / (alpha_over_lP2**2)
        # Physical bounce time vs dynamical time vs white-hole lifetime (Haggard-Rovelli ~ M^2/l_P)
        t_bounce_s = sc["t_g_s"] * rb_over_M
        t_WH_s = sc["t_g_s"] * (sc["r_g_m"] / L_PLANCK)

        astro_results.append({
            "object": name,
            "M_Msun": m_msun,
            "r_g_m": sc["r_g_m"],
            "alpha_tilde": alpha_tilde,
            "r_b_over_M": rb_over_M,
            "r_b_m": rb_over_M * sc["r_g_m"],
            "K_b_M4_approx": K_b_M4_exact_leading,
            "K_b_times_lP4": K_b_times_lP4,
            "delta_r_sh_rel": delta_r_sh_analytic,
            "delta_omega_R_rel": delta_omega_R_analytic,
            "t_bounce_s": t_bounce_s,
            "t_WH_lifetime_s": t_WH_s,
            "I_nec_r": 0.0,
            "nec_satisfied": True,
            "wec_satisfied": True,
            "sec_satisfied": False,
        })

    # Second: numerical verification across rescaled alpha_tilde in [1e-4, 0.5]
    # Note: threshold for horizon existence is f(r_min) <= 0 <=> alpha_tilde <= 27/4?
    # Check: r_min = (2 alpha_tilde)^(1/3), f(r_min) = 1 - 3/2 (2/alpha_tilde)^(1/3) <= 0
    # <=> 2/alpha_tilde >= (2/3)^3 = 8/27 <=> alpha_tilde <= 27/4 = 6.75!
    rescaled_results = []
    for at in [1e-4, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0]:
        def f_lmyz(r, at=at):
            return 1.0 - 2.0 / r + at / (r**4)
        def R_lmyz(r):
            return r

        rb = (2.0 * at)**(1.0 / 3.0)
        # Find outer horizon r_+
        r_plus = optimize.brentq(f_lmyz, rb, 2.5) if f_lmyz(rb) < 0 else None
        inv_b = geometry_invariants(f_lmyz, R_lmyz, rb, h=rb * 1e-5)
        # Analytical K(r) for f = 1 - 2/r + at/r^4:
        # K = 48/r^6 - 192 at/r^9 + 468 at^2/r^12  (check: at=0 => 48/r^6)
        K_b_exact = 48.0 / rb**6 - 192.0 * at / rb**9 + 468.0 * at**2 / rb**12
        # Check SEC violation integral outside bounce: int_{rb}^{inf} (rho+p_r+2p_t) dr
        # rho+p_r+2p_t = -3 at / (2 pi r^6)
        I_sec_exact = -3.0 * at / (10.0 * math.pi * rb**5)

        obs = compute_null_geodesic_observables(f_lmyz, R_lmyz, r_min_search=(r_plus + 1e-3 if r_plus else rb), r_max_search=10.0)
        rescaled_results.append({
            "alpha_tilde": at,
            "r_b_over_M": rb,
            "r_plus_over_M": r_plus,
            "K_b_exact_M4": K_b_exact,
            "K_b_num_M4": inv_b["K"],
            "nec_r_at_rb": inv_b["nec_r"],
            "nec_t_at_rb": inv_b["nec_t"],
            "sec_at_rb": inv_b["sec_sum"],
            "I_sec_exact_M": I_sec_exact,
            "r_ph_over_M": obs["r_ph"],
            "r_sh_over_M": obs["r_sh"],
            "delta_r_sh_rel": obs["delta_r_sh_rel"],
            "delta_omega_R_rel": obs["delta_omega_R_rel"],
            "delta_omega_I_rel": obs["delta_omega_I_rel"],
        })

    return {"astrophysical": astro_results, "rescaled_verification": rescaled_results}


# ==============================================================================
# (d) Horizonless Ultra-Compact Object / Gravastar Thin-Shell
# r_surf = r_s (1 + epsilon) = 2M (1 + epsilon),  epsilon in [1e-10, 1e-1]
# Exterior: exact Schwarzschild. Interior: de Sitter core matched via Israel shell.
# ==============================================================================
def audit_gravastar():
    eps_values = [1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1]
    results = []
    for eps in eps_values:
        r_surf = 2.0 * (1.0 + eps)
        f_ext = 1.0 - 2.0 / r_surf  # = eps / (1 + eps)
        # Exterior Kretschmann max at surface
        K_ext_surf = 48.0 / (r_surf**6)
        # Match interior de Sitter f_int(r) = 1 - r^2/L^2 continuously at r_surf:
        # f_int(r_surf) = f_ext => r_surf^2 / L^2 = 2/r_surf => L^2 = r_surf^3 / 2
        L2 = (r_surf**3) / 2.0
        # Israel junction condition for continuous metric f_int = f_ext (pure jump in f'):
        # 4 pi sigma = 0 (since f_int = f_ext => sqrt(f_ext) - sqrt(f_int) = 0)
        # Jump in extrinsic curvature K^theta_theta = 0, K^t_t = (f'_ext - f'_int)/(2 sqrt(f))
        f1_ext = 2.0 / (r_surf**2)
        f1_int = -2.0 * r_surf / L2  # = -4 / r_surf^2
        # Surface pressure p_s from Israel junction: 8 pi p_s = (f'_ext - f'_int) / (2 sqrt(f))
        p_s = (f1_ext - f1_int) / (16.0 * math.pi * math.sqrt(f_ext))
        # sigma = 0 for continuous f, so sigma + p_s > 0 (shell satisfies NEC),
        # while interior de Sitter violates SEC (rho + p_r + 2p_t = -2 Lambda = -6/L^2 < 0)!
        sec_int = -6.0 / (8.0 * math.pi * L2)

        # Exact GW echo delay time: Delta t_echo = 2 [r_*(3M) - r_*(2M(1+eps))]
        dt_echo_M = 2.0 * (1.0 - 2.0 * eps - 2.0 * math.log(2.0 * eps))
        echo_times_s = {name: dt_echo_M * mass_scales(m)["t_g_s"] for name, m in MASSES_MSUN.items()}

        # Exterior is EXACT Schwarzschild for all eps < 0.5 (since r_surf < 3M):
        # Shadow shift = 0, prompt l=2 QNM shift = 0, anti-photon-sphere cavity exists!
        results.append({
            "epsilon": eps,
            "r_surf_over_M": r_surf,
            "f_ext_at_surf": f_ext,
            "K_ext_surf_M4": K_ext_surf,
            "surface_pressure_M": p_s,
            "interior_sec_M2": sec_int,
            "dt_echo_over_M": dt_echo_M,
            "dt_echo_s_10Msun": echo_times_s["10_Msun"],
            "dt_echo_s_SgrA": echo_times_s["SgrA_star"],
            "dt_echo_s_M87": echo_times_s["M87_star"],
            "delta_r_sh_rel": 0.0,
            "delta_omega_R_rel": 0.0,
            "delta_omega_I_rel": 0.0,
            "has_light_ring_cavity": True,
        })

    # Planckian epsilon benchmark for the 3 astrophysical masses
    planck_benchmarks = []
    for name, m_msun in MASSES_MSUN.items():
        sc = mass_scales(m_msun)
        eps_p = sc["lP_over_rs"]
        dt_echo_M = 2.0 * (1.0 - 2.0 * eps_p - 2.0 * math.log(2.0 * eps_p))
        planck_benchmarks.append({
            "object": name,
            "epsilon_planck": eps_p,
            "dt_echo_over_M": dt_echo_M,
            "dt_echo_s": dt_echo_M * sc["t_g_s"],
        })

    return {"epsilon_scan": results, "planck_benchmarks": planck_benchmarks}


# ==============================================================================
# Main execution & artifact saving
# ==============================================================================
def main():
    print("Running Wave 34 Track A6 exact numerical audit...")
    scales = {name: mass_scales(m) for name, m in MASSES_MSUN.items()}

    res_a = audit_inner_extremal()
    res_b = audit_simpson_visser()
    res_c = audit_lmyz()
    res_d = audit_gravastar()

    # Exact verdict summary
    summary = {
        "metadata": {
            "track": "Wave 34 Track A6",
            "date": "2026-12-22",
            "constants": {
                "G_SI": G_SI, "C_SI": C_SI, "MSUN_KG": MSUN_KG,
                "L_PLANCK_m": L_PLANCK, "T_PLANCK_s": T_PLANCK,
                "GAMMA_BI": GAMMA_BI, "ALPHA_LMYZ_m2": ALPHA_LMYZ_SI,
            },
            "thresholds": {
                "shadow_pre2050": THRESH_SHADOW,
                "qnm_pre2050": THRESH_QNM,
            },
        },
        "mass_scales": scales,
        "a_inner_extremal": res_a,
        "b_simpson_visser": res_b,
        "c_lmyz_quantum_bounce": res_c,
        "d_gravastar_shell": res_d,
    }

    with open("wave34_a6_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save concise CSV tables for quick inspection
    with open("wave34_a6_inner_extremal.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res_a[0].keys()))
        w.writeheader()
        w.writerows(res_a)

    with open("wave34_a6_simpson_visser.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res_b[0].keys()))
        w.writeheader()
        w.writerows(res_b)

    with open("wave34_a6_gravastar.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res_d["epsilon_scan"][0].keys()))
        w.writeheader()
        w.writerows(res_d["epsilon_scan"])

    # Print dense diagnostic tables to stdout
    print("\n--- (a) INNER-EXTREMAL REGULAR BH (r_+ = 2M - 3r_-, kappa_- = 0) ---")
    print(f"{'r-/M':>7} {'r+/M':>7} {'Kmax*M^4':>14} {'d_rsh/rsh':>12} {'d_wR/wR':>12} {'d_wI/wI':>12} {'I_nec_t-':>11}")
    for row in res_a:
        print(f"{row['r_minus_over_M']:7.3f} {row['r_plus_over_M']:7.3f} {row['K_max_M4']:14.4e} "
              f"{row['delta_r_sh_rel']:12.4e} {row['delta_omega_R_rel']:12.4e} "
              f"{row['delta_omega_I_rel']:12.4e} {row['I_nec_t_neg_M']:11.4e}")

    print("\n--- (b) SIMPSON-VISSER BLACK-BOUNCE / WORMHOLE ---")
    print(f"{'a/M':>6} {'branch':>25} {'K(0)*M^4':>13} {'I_ANEC*M':>11} {'r_ph/M':>7} {'d_rsh/rsh':>11} {'d_wR/wR':>11} {'antiPS':>6}")
    for row in res_b:
        print(f"{row['a_over_M']:6.3f} {row['branch']:>25} {row['K_at_0_exact_M4']:13.4e} "
              f"{row['I_anec_exact_M']:11.4f} {row['r_ph_over_M']:7.3f} {row['delta_r_sh_rel']:11.4e} "
              f"{row['delta_omega_R_rel']:11.4e} {str(row['has_anti_photon_sphere']):>6}")

    print("\n--- (c) LMYZ ASYMMETRIC QUANTUM BOUNCE (ASTRO SCALES) ---")
    print(f"{'Object':>10} {'alpha/M^2':>12} {'r_b/M':>12} {'K_b*lP^4':>10} {'d_rsh/rsh':>12} {'t_bounce(s)':>12} {'t_WH(s)':>12}")
    for row in res_c["astrophysical"]:
        print(f"{row['object']:>10} {row['alpha_tilde']:12.3e} {row['r_b_over_M']:12.3e} "
              f"{row['K_b_times_lP4']:10.3f} {row['delta_r_sh_rel']:12.3e} "
              f"{row['t_bounce_s']:12.3e} {row['t_WH_lifetime_s']:12.3e}")

    print("\n--- (d) GRAVASTAR / HORIZONLESS UCO (r_surf = 2M(1+eps)) ---")
    print(f"{'eps':>9} {'dt_echo/M':>10} {'10Msun(ms)':>11} {'SgrA*(s)':>11} {'M87*(days)':>11} {'p_s*M':>12} {'d_rsh/rsh':>10}")
    for row in res_d["epsilon_scan"]:
        print(f"{row['epsilon']:9.1e} {row['dt_echo_over_M']:10.3f} "
              f"{row['dt_echo_s_10Msun']*1e3:11.3f} {row['dt_echo_s_SgrA']:11.2f} "
              f"{row['dt_echo_s_M87']/86400.0:11.2f} {row['surface_pressure_M']:12.3e} {row['delta_r_sh_rel']:10.1e}")

    print("\nSaved: wave34_a6_results.json, wave34_a6_inner_extremal.csv, wave34_a6_simpson_visser.csv, wave34_a6_gravastar.csv")


if __name__ == "__main__":
    main()
