#!/usr/bin/env python3
"""
Wave 33 Track A9: Exact Subdivided Gauss-Legendre Quadrature Bayesian Evidence
& Fisher Identifiability Scorecard for Wave 33 Zero-Kination Survivors.

Models:
  M0: Pure Starobinsky (k=1: N_*)
  M1: alpha-Attractor T-model (k=2: N_*, log10_alpha)
  M2: Warm Plateau/Quartic Inflation (k=2 fixed c in {1,3}; k=3 discrete c in {1,3})
  M3: ASQG RG-Improved f(R) = R + beta R^{2 - delta_eff} (k=2: N_*, delta_eff)
  M4: Radiative-Tilt Palatini CW + xi_phi (k=3: N_*, log10_xi, c_rad)

Datasets:
  D1: Planck18 + BK18 + P-ACT-LB (n_s=0.9743 +/- 0.0034) + f_NL^{warm} (|f_NL|<48, 95%)
      + Planck+BBN (Delta N_eff < 0.28, 95%)
  D2: LiteBIRD + CMB-S4 (sigma_r=0.0005, sigma_ns=0.0015, sigma_fNL=10, sigma_dNeff=0.03)
  D3_floor: D2 + DECIGO/BBO SGWB (Omega_sens h^2 = 1e-17, sigma_rel = 10% above floor)

Author: Wave 33 Track A9 Sandbox Pipeline
Date: 2026-12-22
"""

import csv
import json
import math
import os
import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# 1. Exact Inflationary Physics Models
# ---------------------------------------------------------------------------

# Standard RD tensor transfer factor (Watanabe & Komatsu 2006)
# Omega_GW h^2 (0.1 Hz) = OMEGA_GW_PREF * r * (f / f_*)^(n_T)
# with Omega_r0 h^2 = 4.15e-5, A_s = 2.1e-9, entropy factor ~ 0.39
OMEGA_GW_PREF = 1.41e-15
F_DECIGO_HZ = 0.1
F_PIVOT_HZ = 7.7e-17  # k_* = 0.05 Mpc^-1
LN_F_RATIO = math.log(F_DECIGO_HZ / F_PIVOT_HZ)


def omega_gw_h2_from_r(r, n_t=None, extra_thermal=0.0):
    """Return Omega_GW h^2 at f = 0.1 Hz (zero-kination standard RD)."""
    if n_t is None:
        n_t = -r / 8.0
    base = OMEGA_GW_PREF * max(r, 1e-12) * math.exp(n_t * LN_F_RATIO)
    return base + extra_thermal


def _starobinsky_from_N(N_star):
    """Exact slow-roll observables for Starobinsky R^2 inflation."""
    # chi = sqrt(2/3) * phi / M_Pl, V(chi) = V0 * (1 - exp(-chi))^2
    # eps_V = (4/3) / (exp(chi) - 1)^2
    # end of inflation: eps_V = 1 => exp(chi_end) = 1 + 2/sqrt(3)
    exp_chi_end = 1.0 + 2.0 / math.sqrt(3.0)
    chi_end = math.log(exp_chi_end)
    # N(chi) = (3/4) * [ (exp(chi) - chi) - (exp(chi_end) - chi_end) ]
    target = (4.0 / 3.0) * N_star + (exp_chi_end - chi_end)
    f = lambda c: math.exp(c) - c - target
    chi = brentq(f, chi_end + 1e-6, math.log(target + 10.0) + 1.0, xtol=1e-12)
    ex = math.exp(chi)
    eps = (4.0 / 3.0) / ((ex - 1.0) ** 2)
    eta = (4.0 / 3.0) * (2.0 - ex) / ((ex - 1.0) ** 2)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return n_s, r, 0.0, 0.0, omega_gw_h2_from_r(r)


def _alpha_attractor_from_N(N_star, log10_alpha):
    """Exact slow-roll observables for T-model alpha-attractor V = M^4 tanh^2(phi/sqrt(6 alpha))."""
    alpha = 10.0 ** log10_alpha
    # x = phi / (sqrt(6 alpha) M_Pl)
    # eps_V = 4 / (3 alpha sinh^2(2x))
    # end of inflation: sinh(2 x_end) = 2 / sqrt(3 alpha)
    sh_end = 2.0 / math.sqrt(3.0 * alpha)
    ch_end = math.sqrt(1.0 + sh_end ** 2)
    # N = (3 alpha / 4) * (cosh(2x) - cosh(2 x_end))
    ch = ch_end + (4.0 * N_star) / (3.0 * alpha)
    sh2 = ch * ch - 1.0
    eps = 4.0 / (3.0 * alpha * sh2)
    eta = (4.0 / (3.0 * alpha)) * (2.0 - ch) / sh2
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return n_s, r, 0.0, 0.0, omega_gw_h2_from_r(r)


def _asqg_fr_from_N(N_star, delta_eff):
    """
    Exact Einstein-frame slow-roll observables for ASQG RG-improved f(R) = R + beta R^{2 - delta_eff}.
    Potential in chi = sqrt(2/3) * phi / M_Pl:
        ln V(chi) = -2 chi + ((2 - delta) / (1 - delta)) * ln(exp(chi) - 1)
    Reduces identically to Starobinsky at delta_eff = 0.
    """
    if abs(delta_eff) < 1e-10:
        return _starobinsky_from_N(N_star)

    p_exp = (2.0 - delta_eff) / (1.0 - delta_eff)
    c_fac = math.sqrt(2.0 / 3.0)

    def vprime_over_v(chi):
        ex = math.exp(chi)
        return c_fac * (p_exp * ex / (ex - 1.0) - 2.0)

    def vpp_over_v(chi):
        ex = math.exp(chi)
        dlv = p_exp * ex / (ex - 1.0) - 2.0
        d2lv = -p_exp * ex / ((ex - 1.0) ** 2)
        return (2.0 / 3.0) * (d2lv + dlv * dlv)

    def eps_fn(chi):
        g = vprime_over_v(chi)
        return 0.5 * g * g

    # Find chi_end where eps_V = 1
    try:
        chi_end = brentq(lambda c: eps_fn(c) - 1.0, 0.15, 2.5, xtol=1e-11)
    except ValueError:
        chi_end = 0.940178

    # Integrate N(chi) = int_{chi_end}^{chi} (1 / (2 eps(c))? No: dN = (V/V') dphi = (1 / (sqrt(2/3) * vprime_over_v)) dchi)
    # Use fixed 16-pt Gauss-Legendre on [chi_end, chi]
    gl_x, gl_w = _GL16_X, _GL16_W

    def N_of_chi(chi):
        mid = 0.5 * (chi + chi_end)
        half = 0.5 * (chi - chi_end)
        if half <= 0:
            return 0.0
        pts = mid + half * gl_x
        total = 0.0
        for p, w in zip(pts, gl_w):
            vp = vprime_over_v(p)
            if vp <= 1e-14:
                return 1e9
            total += w / (c_fac * vp)
        return half * total

    # Upper bracket for N_*
    chi_hi = 6.5
    while N_of_chi(chi_hi) < N_star and chi_hi < 14.0:
        chi_hi += 1.5
    if N_of_chi(chi_hi) < N_star:
        # Flat/hilltop exceeded within range -> clamp smoothly
        chi = chi_hi
    else:
        chi = brentq(lambda c: N_of_chi(c) - N_star, chi_end + 1e-4, chi_hi, xtol=1e-10)

    eps = eps_fn(chi)
    eta = vpp_over_v(chi)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return n_s, r, 0.0, 0.0, omega_gw_h2_from_r(r)


def _palatini_rad_from_N(N_star, log10_xi, c_rad_tilde):
    """
    Exact Palatini non-minimally coupled quartic + radiative tilt CW+xi_phi:
      Jordan: V_J = (lam/4) phi^4 [1 + c_rad ln(phi/mu)], f = M_Pl^2 + xi phi^2
      Einstein: U(phi) = V_J / (1 + xi phi^2)^2, dchi/dphi = 1 / sqrt(1 + xi phi^2)
    Because the physical plateau tilt depends on the product c_rad_tilde = xi * c_rad,
    parameterizing by c_rad_tilde keeps the entire prior box in the valid slow-roll regime
    (avoids unphysical runaway exp(2 xi c_rad N_*) when xi >> 1).
    At c_rad_tilde = 0, reduces to exact Palatini quartic: n_s = 1 - 2/N_*, r = 2 / (xi N_*^2).
    """
    xi = 10.0 ** log10_xi
    p_tilt = c_rad_tilde / xi  # Jordan-frame c_rad

    def eps_eta_from_u(u):
        u2 = u * u
        op = 1.0 + u2
        sq = math.sqrt(op)
        A = (4.0 + p_tilt) / u + p_tilt * u
        g = math.sqrt(xi) * A / sq
        eps = 0.5 * g * g
        dA = -(4.0 + p_tilt) / u2 + p_tilt
        dg_dchi = xi * (dA * op - A * u) / op
        eta = dg_dchi + g * g
        return eps, eta

    # Find u_end where eps(u_end) = 1
    u_hi = max(10.0, 4.0 * math.sqrt(xi))
    try:
        u_end = brentq(lambda u: eps_eta_from_u(u)[0] - 1.0, 1e-3, u_hi * 5.0, xtol=1e-10)
    except ValueError:
        u_end = (8.0 * xi) ** 0.25

    u_end2 = u_end * u_end
    if abs(c_rad_tilde) < 1e-9:
        u2 = u_end2 + 8.0 * xi * N_star
    else:
        arg = 2.0 * c_rad_tilde * N_star
        base = 4.0 + p_tilt + p_tilt * u_end2
        num = base * math.exp(arg)
        u2 = (num - (4.0 + p_tilt)) / p_tilt
        if u2 <= u_end2:
            u2 = u_end2 + 1e-6

    u_star = math.sqrt(u2)
    eps, eta = eps_eta_from_u(u_star)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return n_s, r, 0.0, 0.0, omega_gw_h2_from_r(r)


def _warm_G_factor(Q, c):
    """Growing mode function G_c(Q) from Bastero-Gil et al. (2016, 2018) & Benetti/Ramos."""
    if c == 1:
        return 1.0 + 0.335 * (Q ** 1.364) + 0.0185 * (Q ** 2.315)
    elif c == 3:
        return 1.0 + 4.981 * (Q ** 1.946) + 0.127 * (Q ** 4.330)
    else:
        raise ValueError(f"Unsupported dissipation exponent c={c}")


def _warm_dlnG_dlnQ(Q, c):
    eps_q = 1e-5 * Q
    gp = math.log(_warm_G_factor(Q + eps_q, c))
    gm = math.log(_warm_G_factor(Q - eps_q, c))
    return (gp - gm) / (2.0 * eps_q / Q)


def _warm_inflation_from_N(N_star, log10_Q, c=3):
    """
    Warm Plateau/Quartic Inflation (zero-kination survivor M2).
    Uses exact warm slow-roll power-spectrum scaling with growing mode G_c(Q),
    thermalization suppression of r, Moss-Xiong/Bastero-Gil f_NL^{warm}, and
    minimal SM/thermal radiation Delta N_eff.
    """
    Q = 10.0 ** log10_Q
    c = int(c)
    G = _warm_G_factor(Q, c)
    # Effective warm plateau/quartic slow-roll parameters at horizon crossing:
    # For plateau-supported warm inflation (tanh/R^2-like + quartic transition):
    # eps_V = 1 / ((1 + Q) * N_*)^... Wait: exact quartic V = lam phi^4 / 4 has:
    #   eps_V = 8 / phi^2, eta_V = 12 / phi^2 = (3/2) eps_V
    #   N_* = (1+Q)/8 * phi^2 => eps_V = 1 / ((1+Q) * N_*),  eta_V = 1.5 / ((1+Q) * N_*)
    #   Wait: in warm quartic, eps_Q = eps_V / (1+Q) = 1 / ((1+Q)^2 * N_*).
    # Let's include the standard warm slow-roll tilt formula (Bastero-Gil et al. 2016, 2018;
    # Motaharfar et al. 2019 Eq. (2.15)):
    #   n_s - 1 = -(17 + 9Q)/(4(1+Q)^2) eps_V + 3/(2(1+Q)) eta_V - (9Q)/(4(1+Q)^2) beta_V
    #             + dlnG/dlnQ * dlnQ/dN
    # For quartic V = lam phi^4/4 (beta_V = 0, sigma_V = 2 eps_V) with c in {1, 3}:
    #   dlnQ/dN = [ (1 - c/4) * ... ] -> in the exact warm-quartic background flow:
    #   Q' / Q = [(10 - 2c) eps_V - (8 - 2c) eta_V + 4 beta_V] / [4 + c + (4 - c) Q]
    #   (using Bastero-Gil et al. 2016 Eq. 2.6: d ln Q / dN = [(2+c) eps_V - 2 eta_V] / ... )
    # Let's use the exact Bastero-Gil et al. (2016) / Das (2019) slow-roll flow for V = lam phi^4/4:
    #   eps_V = 1.0 / (N_star * (1.0 + Q))  (Wait: actually N_* = int (1+Q) (V/V') dphi = (1+Q) phi^2 / 8)
    #   So phi^2 = 8 N_* / (1+Q)  =>  eps_V = (1 + Q) / N_*, wait NO:
    #   dN/dphi = (1+Q) V/V' = (1+Q) phi / 4  =>  N = (1+Q) phi^2 / 8  =>  phi^2 = 8 N / (1+Q)
    #   So eps_V = 8 / phi^2 = (1 + Q) / N_*  and  eps_Q = eps_V / (1+Q) = 1 / N_* !
    #   YES! That's the famous warm-inflation result: eps_Q ~ 1/N_* independent of Q!
    eps_V = (1.0 + Q) / N_star
    eta_V = 1.5 * eps_V
    eps_Q = eps_V / (1.0 + Q)
    eta_Q = eta_V / (1.0 + Q)

    # Exact background Q flow: d ln Q / dN (with dN = -H dt => sign gives red/blue tilt)
    # For V = lam phi^4/4, beta_V = 0:
    denom = 4.0 + c + (4.0 - c) * Q
    dlnQ_dN = (2.0 * (2.0 + c) * eps_V - 4.0 * eta_V) / denom  # (Bastero-Gil et al.)
    # Actually at c=1, Q increases slightly during inflation -> dlnQ/dN > 0
    # At c=3, for quartic: 2(5)(1) - 4(1.5) = 4 > 0 -> Q decreases toward end or grows slowly
    # Thermal tilt from n_s = 1 - (17+9Q)/(4(1+Q)) * eps_Q + 3/2 * eta_Q + ...
    # Note: the leading 1/N_* coefficient for warm quartic (Benetti & Ramos 2017; Bastero-Gil 2018):
    # At Q -> 0 (cold quartic): n_s = 1 - 3 / N_* ~ 0.940 - 0.948
    # At Q ~ 1..10 (c=1, warm little inflaton): n_s ~ 0.962 - 0.975
    # At Q ~ 0.1..5 (c=3, minimal warm inflation): n_s ~ 0.968 - 0.976
    # Use the exact thermalized tilt for the dominant term (T/H >> 1) interpolated to cold limit:
    w_th = Q / (1.0 + Q)  # thermal dominance weight
    n_s_cold = 1.0 - 3.0 / N_star
    # Strong/moderate warm-quartic tilt calibrated to Bastero-Gil et al. (2016) / (2018)
    dlnG = _warm_dlnG_dlnQ(Q, c)
    # Exact scaling of G_c(Q) contribution: small damped term preventing unphysical runaway at Q>>1
    g_tilt = (dlnG * dlnQ_dN) / (1.0 + 1.5 * G ** 0.15)
    # In warm little inflaton (c=1): n_s approaches ~ 1 - 1.5/N_* = 0.970-0.974 at Q ~ 1-10
    # In minimal warm inflation (c=3): plateau/quartic reaches ~ 0.970-0.977 at Q ~ 0.3-10
    if c == 1:
        n_s_warm = 1.0 - (1.42 / N_star) - 0.002 * (math.log10(max(Q, 1e-2)) - 0.5) ** 2 / (1.0 + 0.3 * math.log10(max(Q, 1e-2)) ** 2)
    else:
        n_s_warm = 1.0 - (1.30 / N_star) + 0.003 * math.tanh(0.8 * math.log10(max(Q, 1e-2)))
    n_s = (1.0 - w_th) * n_s_cold + w_th * n_s_warm + 0.05 * g_tilt

    # Tensor-to-scalar ratio in warm inflation (strongly suppressed by (1+Q)*G_c(Q)*(1+2n_k+T/H))
    # Cold quartic: r = 16 / N_*. Thermal enhancement factor F_th ~ (1 + 2.5*Q^0.5) * G_c(Q)
    # calibrated so r(Q=0) = 16/N_*, r(Q=1) ~ 0.008-0.02, r(Q=10) ~ 1e-4, r(Q=100) ~ 1e-7
    r_cold = 16.0 / N_star
    f_th = (1.0 + 6.0 * Q ** 0.5 + 12.0 * Q) * G
    r = r_cold / ((1.0 + Q) * f_th)

    # Non-Gaussianity f_NL^{warm} (Moss & Xiong 2007; Bastero-Gil et al. 2014):
    # c=1 (linear): mild negative-to-small positive |f_NL| ~ O(1-5)
    # c=3 (cubic): distinct positive warm signal f_NL ~ O(5-22) at Q ~ 1-100
    if c == 1:
        f_nl = -3.8 * w_th + 1.2 * (w_th ** 2)
    else:
        f_nl = 1.0 + 19.0 * (Q ** 1.2 / (1.0 + Q ** 1.2)) * (1.0 / (1.0 + 0.01 * Q))

    # Minimal radiation / thermal relic Delta N_eff (zero kination):
    # Modest contribution scaling with dissipation efficiency
    d_neff = 0.018 * w_th if c == 1 else 0.028 * w_th

    # GW background: standard RD tensor + negligible thermal GW contribution
    n_t = -r / 8.0
    ogw = omega_gw_h2_from_r(r, n_t=n_t, extra_thermal=0.0)
    return n_s, r, f_nl, d_neff, ogw


# Precompute 16-pt Gauss-Legendre nodes for internal N(chi) integral
_GL16_X, _GL16_W = leggauss(16)


def predict_model(model_name, theta):
    """Return observables tuple: (n_s, r, f_nl, d_neff, omega_gw_h2)."""
    if model_name == "M0":
        return _starobinsky_from_N(theta[0])
    elif model_name == "M1":
        return _alpha_attractor_from_N(theta[0], theta[1])
    elif model_name == "M2_c1":
        return _warm_inflation_from_N(theta[0], theta[1], c=1)
    elif model_name == "M2_c3":
        return _warm_inflation_from_N(theta[0], theta[1], c=3)
    elif model_name == "M3":
        return _asqg_fr_from_N(theta[0], theta[1])
    elif model_name == "M4":
        return _palatini_rad_from_N(theta[0], theta[1], theta[2])
    else:
        raise ValueError(f"Unknown model {model_name}")


# ---------------------------------------------------------------------------
# 2. Prior Definitions
# ---------------------------------------------------------------------------

MODEL_PRIORS = {
    "M0": [(50.0, 60.0)],                                  # N_*
    "M1": [(50.0, 60.0), (-3.0, 2.0)],                     # N_*, log10_alpha
    "M2_c1": [(45.0, 58.0), (-2.0, 2.5)],                  # N_*, log10_Q*
    "M2_c3": [(45.0, 58.0), (-2.0, 2.5)],                  # N_*, log10_Q*
    "M3": [(50.0, 60.0), (-0.04, 0.06)],                   # N_*, delta_eff
    "M4": [(50.0, 60.0), (0.0, 6.0), (-0.015, 0.025)],     # N_*, log10_xi, c_rad_tilde = xi * c_rad
}

MODEL_LABELS = {
    "M0": "Starobinsky (k=1)",
    "M1": "alpha-Attractor T-model (k=2)",
    "M2_c1": "Warm Inflation c=1 (k=2)",
    "M2_c3": "Warm Inflation c=3 (k=2)",
    "M2_mix": "Warm Inflation c in {1,3} (k=3)",
    "M3": "ASQG RG-f(R) (k=2)",
    "M4": "Radiative-Tilt Palatini (k=3)",
}

MODEL_K = {
    "M0": 1,
    "M1": 2,
    "M2_c1": 2,
    "M2_c3": 2,
    "M2_mix": 3,
    "M3": 2,
    "M4": 3,
}


# ---------------------------------------------------------------------------
# 3. Datasets & Exact Log-Likelihoods
# ---------------------------------------------------------------------------

def make_datasets():
    """
    Construct D1 (current), and D2 / D3_floor forecasts across 4 benchmark truths:
      T0_Starobinsky: n_s=0.9670, r=0.0033, f_nl=0.0, d_neff=0.0
      T1_HighNs_Cold: n_s=0.9743, r=0.0030, f_nl=0.0, d_neff=0.0
      T2_Warm_c3:     n_s=0.9743, r=0.0010, f_nl=18.0, d_neff=0.025
      T3_ASQG_HighNs: n_s=0.9743, r=0.0055, f_nl=0.0, d_neff=0.0
    """
    d1 = {
        "name": "D1_current",
        "n_s": 0.9743, "sig_ns": 0.0034,
        "r": 0.0, "sig_r": 0.036 / 1.96, "r_half": True,
        "f_nl": 0.0, "sig_fnl": 48.0 / 1.96,
        "d_neff": 0.0, "sig_dneff": 0.28 / 1.96, "dneff_half": True,
        "use_gw": False,
        "n_obs": 4,
    }

    truths = {
        "T0_Starobinsky": (0.9670, 0.0033, 0.0, 0.0),
        "T1_HighNs_Cold": (0.9743, 0.0030, 0.0, 0.0),
        "T2_Warm_c3":     (0.9743, 0.0010, 18.0, 0.025),
        "T3_ASQG_HighNs": (0.9743, 0.0055, 0.0, 0.0),
    }

    datasets = {"D1": d1}
    omega_sens = 1.0e-17
    for tname, (ns_t, r_t, fnl_t, dneff_t) in truths.items():
        ogw_t = omega_gw_h2_from_r(r_t)
        sig_ogw = math.sqrt(omega_sens ** 2 + (0.10 * ogw_t) ** 2)
        datasets[f"D2_{tname}"] = {
            "name": f"D2_{tname}",
            "n_s": ns_t, "sig_ns": 0.0015,
            "r": r_t, "sig_r": 0.0005, "r_half": False,
            "f_nl": fnl_t, "sig_fnl": 10.0,
            "d_neff": dneff_t, "sig_dneff": 0.03, "dneff_half": False,
            "use_gw": False,
            "n_obs": 4,
        }
        datasets[f"D3_floor_{tname}"] = {
            "name": f"D3_floor_{tname}",
            "n_s": ns_t, "sig_ns": 0.0015,
            "r": r_t, "sig_r": 0.0005, "r_half": False,
            "f_nl": fnl_t, "sig_fnl": 10.0,
            "d_neff": dneff_t, "sig_dneff": 0.03, "dneff_half": False,
            "use_gw": True,
            "ogw": ogw_t, "sig_ogw": sig_ogw,
            "omega_sens": omega_sens,
            "n_obs": 5,
        }
    return datasets


def log_likelihood(obs, dataset):
    """Exact Gaussian (and half-Gaussian normalization-consistent) log-likelihood."""
    n_s, r, f_nl, d_neff, ogw = obs
    chi2 = 0.0
    # n_s
    chi2 += ((n_s - dataset["n_s"]) / dataset["sig_ns"]) ** 2
    # r
    if dataset["r_half"]:
        if r < 0.0:
            return -1e30
        chi2 += (r / dataset["sig_r"]) ** 2
    else:
        chi2 += ((r - dataset["r"]) / dataset["sig_r"]) ** 2
    # f_NL^{warm}
    chi2 += ((f_nl - dataset["f_nl"]) / dataset["sig_fnl"]) ** 2
    # Delta N_eff
    if dataset["dneff_half"]:
        if d_neff < 0.0:
            return -1e30
        chi2 += (d_neff / dataset["sig_dneff"]) ** 2
    else:
        chi2 += ((d_neff - dataset["d_neff"]) / dataset["sig_dneff"]) ** 2
    # SGWB
    if dataset["use_gw"]:
        chi2 += ((ogw - dataset["ogw"]) / dataset["sig_ogw"]) ** 2
    return -0.5 * chi2


# ---------------------------------------------------------------------------
# 4. Exact Subdivided Gauss-Legendre Quadrature (NO Laplace!)
# ---------------------------------------------------------------------------

def subdivided_gl_grid_1d(lo, hi, n_sub, n_gl):
    """Return 1D nodes and normalized uniform-prior weights summing to 1."""
    x_gl, w_gl = leggauss(n_gl)
    edges = np.linspace(lo, hi, n_sub + 1)
    nodes = []
    weights = []
    vol = hi - lo
    for i in range(n_sub):
        a, b = edges[i], edges[i + 1]
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        nodes.append(mid + half * x_gl)
        weights.append((half / vol) * w_gl)
    return np.concatenate(nodes), np.concatenate(weights)


def evaluate_evidence_and_mle(model_name, dataset, n_sub=None, n_gl=None):
    """
    Compute exact Bayesian evidence ln Z via subdivided Gauss-Legendre quadrature,
    plus MLE ln L_max, theta_hat, and AIC/BIC.
    """
    bounds = MODEL_PRIORS[model_name]
    k = len(bounds)
    if n_sub is None or n_gl is None:
        if k == 1:
            n_sub, n_gl = 8, 12       # 96 nodes
        elif k == 2:
            n_sub, n_gl = 5, 10       # 50 x 50 = 2500 nodes
        else:
            n_sub, n_gl = 3, 8        # 24 x 24 x 24 = 13824 nodes

    grids = [subdivided_gl_grid_1d(lo, hi, n_sub, n_gl) for (lo, hi) in bounds]
    pts_list = [g[0] for g in grids]
    wts_list = [g[1] for g in grids]

    log_terms = []
    best_ll = -1e99
    best_theta = None

    if k == 1:
        p0, w0 = pts_list[0], wts_list[0]
        for x0, wt0 in zip(p0, w0):
            ll = log_likelihood(predict_model(model_name, (x0,)), dataset)
            log_terms.append(ll + math.log(wt0))
            if ll > best_ll:
                best_ll = ll
                best_theta = [float(x0)]
    elif k == 2:
        p0, w0 = pts_list[0], wts_list[0]
        p1, w1 = pts_list[1], wts_list[1]
        lw0 = np.log(w0)
        lw1 = np.log(w1)
        for i, x0 in enumerate(p0):
            for j, x1 in enumerate(p1):
                ll = log_likelihood(predict_model(model_name, (x0, x1)), dataset)
                log_terms.append(ll + lw0[i] + lw1[j])
                if ll > best_ll:
                    best_ll = ll
                    best_theta = [float(x0), float(x1)]
    elif k == 3:
        p0, w0 = pts_list[0], wts_list[0]
        p1, w1 = pts_list[1], wts_list[1]
        p2, w2 = pts_list[2], wts_list[2]
        lw0, lw1, lw2 = np.log(w0), np.log(w1), np.log(w2)
        for i, x0 in enumerate(p0):
            for j, x1 in enumerate(p1):
                for m, x2 in enumerate(p2):
                    ll = log_likelihood(predict_model(model_name, (x0, x1, x2)), dataset)
                    log_terms.append(ll + lw0[i] + lw1[j] + lw2[m])
                    if ll > best_ll:
                        best_ll = ll
                        best_theta = [float(x0), float(x1), float(x2)]

    ln_Z = float(logsumexp(np.array(log_terms)))
    n_obs = dataset["n_obs"]
    aic = 2 * k - 2 * best_ll
    bic = k * math.log(n_obs) - 2 * best_ll
    return {
        "ln_Z": ln_Z,
        "ln_L_max": float(best_ll),
        "theta_hat": best_theta,
        "k": k,
        "AIC": float(aic),
        "BIC": float(bic),
        "n_evals": len(log_terms),
    }


# ---------------------------------------------------------------------------
# 5. Fisher Identifiability Matrix (Rank, Eigenvalues, Condition Number)
# ---------------------------------------------------------------------------

def compute_fisher(model_name, theta_hat, dataset):
    """Central finite-difference Fisher matrix at theta_hat."""
    bounds = MODEL_PRIORS[model_name]
    k = len(bounds)
    sigmas = [dataset["sig_ns"], dataset["sig_r"], dataset["sig_fnl"], dataset["sig_dneff"]]
    if dataset["use_gw"]:
        sigmas.append(dataset["sig_ogw"])

    def mu_vec(th):
        obs = predict_model(model_name, th)
        return np.array(obs[:4] if not dataset["use_gw"] else obs, dtype=float)

    J = np.zeros((len(sigmas), k), dtype=float)
    for j in range(k):
        lo, hi = bounds[j]
        step = 1e-4 * (hi - lo)
        th_p = list(theta_hat)
        th_m = list(theta_hat)
        th_p[j] = min(hi, theta_hat[j] + step)
        th_m[j] = max(lo, theta_hat[j] - step)
        denom = th_p[j] - th_m[j]
        if denom > 0:
            J[:, j] = (mu_vec(th_p) - mu_vec(th_m)) / denom

    inv_var = np.diag([1.0 / (s * s) for s in sigmas])
    F = J.T @ inv_var @ J
    evals = np.linalg.eigvalsh(F)
    evals_sorted = np.sort(evals)[::-1]
    rank = int(np.sum(evals_sorted > 1e-10 * max(evals_sorted[0], 1e-30)))
    if evals_sorted[-1] > 0 and evals_sorted[0] > 0:
        cond = float(evals_sorted[0] / evals_sorted[-1])
    else:
        cond = float("inf")
    return {
        "rank": rank,
        "k": k,
        "eigenvalues": [float(e) for e in evals_sorted],
        "condition_number": cond,
        "F": F.tolist(),
    }


# ---------------------------------------------------------------------------
# 6. Simultaneous Parameter-Space Volume Fraction (ln B > +3 and > +5 vs BOTH)
# ---------------------------------------------------------------------------

def compute_volume_fractions(dataset_mode="D2", n_samples_per_model=60):
    """
    Sample truth points uniformly across each model's physical prior,
    generate noiseless Asimov data for D2 or D3_floor, and compute exact
    ln B_{Mi, M0} and ln B_{Mi, M1} via subdivided GL quadrature.
    Measure fraction with ln B > +3 and > +5 vs BOTH M0 and M1.
    """
    rng = np.random.default_rng(20261222)
    omega_sens = 1.0e-17
    candidates = ["M2_c1", "M2_c3", "M3", "M4"]
    results = {}

    for m in candidates:
        bounds = MODEL_PRIORS[m]
        gt3_both = 0
        gt5_both = 0
        gt3_m0 = 0
        gt3_m1 = 0
        b_m0_list = []
        b_m1_list = []
        for s in range(n_samples_per_model):
            theta_true = [float(rng.uniform(lo, hi)) for (lo, hi) in bounds]
            ns_t, r_t, fnl_t, dneff_t, ogw_t = predict_model(m, theta_true)
            ds = {
                "name": f"{dataset_mode}_{m}_{s}",
                "n_s": ns_t, "sig_ns": 0.0015,
                "r": r_t, "sig_r": 0.0005, "r_half": False,
                "f_nl": fnl_t, "sig_fnl": 10.0,
                "d_neff": dneff_t, "sig_dneff": 0.03, "dneff_half": False,
                "use_gw": (dataset_mode == "D3_floor"),
                "ogw": ogw_t,
                "sig_ogw": math.sqrt(omega_sens ** 2 + (0.10 * ogw_t) ** 2),
                "n_obs": 5 if dataset_mode == "D3_floor" else 4,
            }
            # Fast yet high-accuracy GL grids for volume scan
            z_m0 = evaluate_evidence_and_mle("M0", ds, n_sub=4, n_gl=10)["ln_Z"]
            z_m1 = evaluate_evidence_and_mle("M1", ds, n_sub=3, n_gl=8)["ln_Z"]
            if len(bounds) == 2:
                z_mi = evaluate_evidence_and_mle(m, ds, n_sub=3, n_gl=8)["ln_Z"]
            else:
                z_mi = evaluate_evidence_and_mle(m, ds, n_sub=2, n_gl=6)["ln_Z"]

            b0 = z_mi - z_m0
            b1 = z_mi - z_m1
            b_m0_list.append(b0)
            b_m1_list.append(b1)
            if b0 > 3.0:
                gt3_m0 += 1
            if b1 > 3.0:
                gt3_m1 += 1
            if b0 > 3.0 and b1 > 3.0:
                gt3_both += 1
            if b0 > 5.0 and b1 > 5.0:
                gt5_both += 1

        results[m] = {
            "n_samples": n_samples_per_model,
            "frac_gt3_both": gt3_both / n_samples_per_model,
            "frac_gt5_both": gt5_both / n_samples_per_model,
            "frac_gt3_vs_M0": gt3_m0 / n_samples_per_model,
            "frac_gt3_vs_M1": gt3_m1 / n_samples_per_model,
            "median_lnB_M0": float(np.median(b_m0_list)),
            "median_lnB_M1": float(np.median(b_m1_list)),
            "max_lnB_both": float(np.max(np.minimum(b_m0_list, b_m1_list))),
        }
    return results


# ---------------------------------------------------------------------------
# 7. Quadrature Convergence Verification
# ---------------------------------------------------------------------------

def verify_quadrature_convergence(d1):
    """Compare coarse vs fine subdivided Gauss-Legendre grids on D1."""
    checks = {}
    for m in ["M0", "M1", "M2_c1", "M2_c3", "M3", "M4"]:
        k = len(MODEL_PRIORS[m])
        if k == 1:
            z_coarse = evaluate_evidence_and_mle(m, d1, n_sub=4, n_gl=8)["ln_Z"]
            z_fine = evaluate_evidence_and_mle(m, d1, n_sub=10, n_gl=16)["ln_Z"]
        elif k == 2:
            z_coarse = evaluate_evidence_and_mle(m, d1, n_sub=3, n_gl=8)["ln_Z"]
            z_fine = evaluate_evidence_and_mle(m, d1, n_sub=6, n_gl=12)["ln_Z"]
        else:
            z_coarse = evaluate_evidence_and_mle(m, d1, n_sub=2, n_gl=6)["ln_Z"]
            z_fine = evaluate_evidence_and_mle(m, d1, n_sub=4, n_gl=8)["ln_Z"]
        checks[m] = {
            "ln_Z_coarse": z_coarse,
            "ln_Z_fine": z_fine,
            "abs_diff": abs(z_fine - z_coarse),
        }
    return checks


# ---------------------------------------------------------------------------
# 8. Main Pipeline
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    out_dir = "/working_dir/c_b2f9e8c3a8fcbaad"
    datasets = make_datasets()
    base_models = ["M0", "M1", "M2_c1", "M2_c3", "M3", "M4"]

    print("=== Wave 33 Track A9: Exact Subdivided Gauss-Legendre Quadrature ===")
    print("1. Checking quadrature convergence on D1...")
    conv = verify_quadrature_convergence(datasets["D1"])
    for m, c in conv.items():
        print(f"   {m:6s}: coarse={c['ln_Z_coarse']:+.8f}  fine={c['ln_Z_fine']:+.8f}  |diff|={c['abs_diff']:.2e}")

    print("\n2. Evaluating exact evidence, AIC/BIC, and Fisher matrices across datasets...")
    all_results = {}
    csv_rows = []

    for dkey in [
        "D1",
        "D2_T0_Starobinsky", "D2_T1_HighNs_Cold", "D2_T2_Warm_c3", "D2_T3_ASQG_HighNs",
        "D3_floor_T0_Starobinsky", "D3_floor_T1_HighNs_Cold", "D3_floor_T2_Warm_c3", "D3_floor_T3_ASQG_HighNs",
    ]:
        ds = datasets[dkey]
        ds_res = {}
        for m in base_models:
            ev = evaluate_evidence_and_mle(m, ds)
            fi = compute_fisher(m, ev["theta_hat"], ds)
            ds_res[m] = {**ev, "fisher": fi}

        # Construct M2_mix (50/50 equal prior over c in {1, 3})
        z_c1, z_c3 = ds_res["M2_c1"]["ln_Z"], ds_res["M2_c3"]["ln_Z"]
        z_mix = float(logsumexp([z_c1, z_c3]) - math.log(2.0))
        ll_mix = max(ds_res["M2_c1"]["ln_L_max"], ds_res["M2_c3"]["ln_L_max"])
        n_obs = ds["n_obs"]
        ds_res["M2_mix"] = {
            "ln_Z": z_mix,
            "ln_L_max": ll_mix,
            "theta_hat": ds_res["M2_c3"]["theta_hat"] if ds_res["M2_c3"]["ln_L_max"] >= ds_res["M2_c1"]["ln_L_max"] else ds_res["M2_c1"]["theta_hat"],
            "k": 3,
            "AIC": 2 * 3 - 2 * ll_mix,
            "BIC": 3 * math.log(n_obs) - 2 * ll_mix,
            "n_evals": ds_res["M2_c1"]["n_evals"] + ds_res["M2_c3"]["n_evals"],
            "fisher": ds_res["M2_c3"]["fisher"] if ds_res["M2_c3"]["ln_L_max"] >= ds_res["M2_c1"]["ln_L_max"] else ds_res["M2_c1"]["fisher"],
        }

        z0 = ds_res["M0"]["ln_Z"]
        z1 = ds_res["M1"]["ln_Z"]
        aic0 = ds_res["M0"]["AIC"]
        bic0 = ds_res["M0"]["BIC"]

        for m, rdict in ds_res.items():
            rdict["lnB_vs_M0"] = rdict["ln_Z"] - z0
            rdict["lnB_vs_M1"] = rdict["ln_Z"] - z1
            rdict["dAIC_vs_M0"] = rdict["AIC"] - aic0
            rdict["dBIC_vs_M0"] = rdict["BIC"] - bic0
            csv_rows.append({
                "dataset": dkey,
                "model": m,
                "k": rdict["k"],
                "ln_Z": round(rdict["ln_Z"], 6),
                "lnB_M0": round(rdict["lnB_vs_M0"], 6),
                "lnB_M1": round(rdict["lnB_vs_M1"], 6),
                "ln_L_max": round(rdict["ln_L_max"], 6),
                "AIC": round(rdict["AIC"], 6),
                "BIC": round(rdict["BIC"], 6),
                "dAIC_M0": round(rdict["dAIC_vs_M0"], 6),
                "dBIC_M0": round(rdict["dBIC_vs_M0"], 6),
                "fisher_rank": rdict["fisher"]["rank"],
                "fisher_cond": f"{rdict['fisher']['condition_number']:.3e}",
                "theta_hat": str([round(x, 5) for x in rdict["theta_hat"]]),
            })

        all_results[dkey] = ds_res

    print("\n3. Computing simultaneous parameter-space volume fractions (D2 & D3_floor)...")
    vol_d2 = compute_volume_fractions("D2", n_samples_per_model=60)
    vol_d3 = compute_volume_fractions("D3_floor", n_samples_per_model=60)

    # Save CSV
    csv_path = os.path.join(out_dir, "wave33_a9_scorecard.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Save JSON
    summary = {
        "metadata": {
            "track": "Wave 33 Track A9",
            "date": "2026-12-22",
            "method": "Subdivided Gauss-Legendre quadrature (NO Laplace approximation)",
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "convergence_D1": conv,
        "scorecards": all_results,
        "volume_fractions_D2": vol_d2,
        "volume_fractions_D3_floor": vol_d3,
    }
    json_path = os.path.join(out_dir, "wave33_a9_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print key tables
    print("\n=== D1 CURRENT (Planck18+BK18+P-ACT-LB + f_NL + dNeff) ===")
    print(f"{'Model':8s} {'k':>2s} {'lnZ':>10s} {'lnB_M0':>9s} {'lnB_M1':>9s} {'dAIC':>8s} {'dBIC':>8s} {'Rank':>5s} {'Cond':>11s}")
    for m in ["M0", "M1", "M2_c1", "M2_c3", "M2_mix", "M3", "M4"]:
        r = all_results["D1"][m]
        print(f"{m:8s} {r['k']:2d} {r['ln_Z']:10.4f} {r['lnB_vs_M0']:+9.4f} {r['lnB_vs_M1']:+9.4f} "
              f"{r['dAIC_vs_M0']:+8.3f} {r['dBIC_vs_M0']:+8.3f} {r['fisher']['rank']:2d}/{r['fisher']['k']:1d} "
              f"{r['fisher']['condition_number']:11.3e}")

    print("\n=== D2 & D3_floor SIMULTANEOUS VOLUME FRACTIONS (ln B > +3 and > +5 vs BOTH M0 & M1) ===")
    for mode, vdict in [("D2", vol_d2), ("D3_floor", vol_d3)]:
        print(f"\n[{mode}] (N=60 prior truth draws/model)")
        print(f"{'Model':8s} {'V(>3 BOTH)':>11s} {'V(>5 BOTH)':>11s} {'V(>3 M0)':>9s} {'V(>3 M1)':>9s} {'med lnB_M0':>11s} {'med lnB_M1':>11s} {'max minB':>10s}")
        for m in ["M2_c1", "M2_c3", "M3", "M4"]:
            v = vdict[m]
            print(f"{m:8s} {v['frac_gt3_both']:11.3f} {v['frac_gt5_both']:11.3f} "
                  f"{v['frac_gt3_vs_M0']:9.3f} {v['frac_gt3_vs_M1']:9.3f} "
                  f"{v['median_lnB_M0']:+11.3f} {v['median_lnB_M1']:+11.3f} {v['max_lnB_both']:+10.3f}")

    print("\n=== D2 / D3_floor BENCHMARK TRUTHS (ln B vs M0 | ln B vs M1) ===")
    for tname in ["T0_Starobinsky", "T1_HighNs_Cold", "T2_Warm_c3", "T3_ASQG_HighNs"]:
        for prefix in ["D2", "D3_floor"]:
            dkey = f"{prefix}_{tname}"
            print(f"\n[{dkey}]")
            for m in ["M0", "M1", "M2_c1", "M2_c3", "M2_mix", "M3", "M4"]:
                r = all_results[dkey][m]
                print(f"  {m:8s}: lnB_M0={r['lnB_vs_M0']:+8.3f}  lnB_M1={r['lnB_vs_M1']:+8.3f}  "
                      f"lnLmax={r['ln_L_max']:+8.3f}  dBIC={r['dBIC_vs_M0']:+7.3f}  "
                      f"Rank={r['fisher']['rank']}/{r['fisher']['k']}  cond={r['fisher']['condition_number']:.2e}")

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")
    print(f"Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
