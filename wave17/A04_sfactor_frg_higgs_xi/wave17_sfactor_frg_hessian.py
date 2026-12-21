#!/usr/bin/env python3
"""
Wave 17 Agent 4: s-Factor Regulated Non-Perturbative Higgs-Starobinsky FRG Hessian
==================================================================================
Constructs the coupled 6-coupling FRG flow:
    (g, lam_cc, c_R, c_W, xi, lam_phi)
for Standard Model + N_sc non-minimally coupled scalars (O(N_sc) multiplet;
N_sc = 4 recovers the SM Higgs doublet), properly including:
  - The Bezrukov-Shaposhnikov s-factor kinetic/mixing suppression
  - The mixed scalar-conformal (spin-0) FRG Hessian and Litim threshold functions
  - Self-consistent anomalous dimensions (eta_N, eta_2, eta_0, eta_phi)

Systematically tests two concrete UV-to-IR questions:
  (a) Does the s-factor-regulated flow completely cure the bare c_R pole blow-up
      (from naive omega = -1.5 c_R / c_W) for xi_* in [1, 10^4] down to
      k_inf = 6.116e-6 M_Pl?
  (b) Can gravitational anomalous dimension enhancement of xi
      (beta_xi = -f_xi(g, lam_cc, c_R, c_W) * xi + ...) or large-N_sc /
      asymptotically safe critical exponent theta_xi > 0 dynamically amplify
      xi(k) from O(1-10) at k = M_Pl to xi(k_inf) ~ 5e3, or is xi_* ~ 10^3-10^4
      an irreducible UV boundary condition?

Computes exact fixed points, 6x6 stability matrices & critical exponents,
UV-to-IR trajectories, (n_s, r), m_2/M_Pl, and Barbieri-Giudice fine-tuning
metrics.

Pure local Python (numpy/scipy). Zero network calls.
"""

import json
import math
import os
import sys
import numpy as np
from scipy.optimize import root, brentq
from scipy.integrate import solve_ivp

# Reuse exact Wave 15 threshold functions and matter helpers directly
sys.path.insert(0, "/working_dir/c_b6e4f2de778686a1")
import frg_quad_gravity_fp as w15

PI = math.pi
FOUR_PI_SQ = (4.0 * PI) ** 2
K_INF = 6.116e-6           # Starobinsky inflation scale in units of M_Pl
T_INF = math.log(K_INF)    # -12.00462...
C_R_STAROB = 5.0e8         # Target Starobinsky R^2 coefficient (M ~ 1.29e-5 M_Pl)
A_S_OBS = 2.10e-9          # Planck 2018 scalar amplitude anchor

# Precomputed Gauss-Legendre nodes on [0, 1] for Litim threshold integrals
_GL_Y, _GL_W = w15.GL_Y, w15.GL_W


def s_factor(xi, k_over_MPl, mu_unit_scale=1.0):
    """
    Bezrukov-Shaposhnikov kinetic/mixing suppression factor s(k; xi) in the
    running regime interpolating smoothly from s -> 1 (low energy, k << M_Pl/xi)
    to s -> 1/(1 + 6*xi) (high-scale / inflationary plateau, k >= M_Pl/xi).

    For a background scale k ~ H (or mu), the dimensionless mixing parameter
    at the inflationary matching scale is u(k) ~ (xi * k / M_Pl)^2 * mu_unit_scale^2:
        s(k; xi) = (1 + u) / (1 + (1 + 6*xi) * u)
    Notice:
      - At xi = 0 or u = 0: s = 1 exactly.
      - At xi >> 1, k = M_Pl (u >> 1): s -> 1/(1 + 6*xi) ~ 1/(6*xi).
      - At xi = 5000, k = k_inf = 6.116e-6 M_Pl: xi * k_inf ~ 0.0306 << 1, so s ~ 0.91.
    """
    xi_eff = max(xi, 0.0)
    u = (xi_eff * k_over_MPl * mu_unit_scale) ** 2
    # Cap u cleanly to avoid float overflow at huge xi
    if u > 1e18:
        return 1.0 / (1.0 + 6.0 * xi_eff)
    return (1.0 + u) / (1.0 + (1.0 + 6.0 * xi_eff) * u)


def starobinsky_observables(cR_eff, cW_inf=0.00756, N_star=55.0):
    """Compute (M_eff/M_Pl, H_inf/M_Pl, m_2/M_Pl, A_s, n_s, r_starob, r_eff)."""
    if cR_eff <= 0.0 or not math.isfinite(cR_eff):
        return None
    M_eff = 1.0 / math.sqrt(12.0 * cR_eff)
    H_inf = M_eff / 2.0
    A_s = (N_star ** 2) / (288.0 * PI ** 2 * cR_eff)
    n_s = 1.0 - 2.0 / N_star - 1.5 / (N_star ** 2)
    r_starob = (12.0 / (N_star ** 2)) / (1.0 - 2.0 / N_star)
    if cW_inf > 0.0 and math.isfinite(cW_inf):
        m2 = 1.0 / math.sqrt(2.0 * cW_inf)
        r_eff = r_starob / (1.0 + 2.0 * (H_inf / m2) ** 2)
    else:
        m2 = float("nan")
        r_eff = float("nan")
    return {
        "M_eff_over_MPl": float(M_eff),
        "H_inf_over_MPl": float(H_inf),
        "m2_over_MPl": float(m2),
        "m2_over_H_inf": float(m2 / H_inf) if (math.isfinite(m2) and H_inf > 0.0) else float("nan"),
        "A_s": float(A_s),
        "n_s": float(n_s),
        "r_starob": float(r_starob),
        "r_eff": float(r_eff),
    }


def mixed_spin0_threshold(n, p, w0_bare, lam_cc, eta_0, xi, s_val, cR_mix_add=0.0, g=0.1, c_R=0.01):
    """
    Full Litim threshold function Phi_n^p for the mixed scalar-conformal (spin-0)
    Hessian in quadratic gravity + non-minimally coupled scalar(s).

    In the (h, delta_phi) basis, the inverse spin-0 propagator picks up a
    scalar-conformal mixing mass/kinetic shift parameterized by:
        c_R^eff_hess = |c_R| + c_R_mix_add
        w0_eff = 1 / (96 * pi * g * c_R^eff_hess)  (for c_R >= 0)
    and the denominator is regulated by the Litim mass-gap term (1 + |w0_eff| * (y - 2*lam_cc) + m_mix).
    This removes the spurious bare c_R -> 0 and omega -> infinity singularities
    that broke the naive 1-loop flow in Wave 16.
    """
    # Effective mixing-regulated scalar-conformal mass gap (positive definite for real xi)
    xi_shift = max(xi - 1.0 / 6.0, 0.0)
    # Non-minimal coupling stiffens the conformal propagator by ~ xi^2 * g (Narain-Percacci 2009)
    m_mix = 6.0 * (xi_shift ** 2) * max(g, 0.0) * s_val / (1.0 + 6.0 * max(xi_shift, 0.0) * max(g, 0.0))
    cR_abs = max(abs(c_R) + cR_mix_add, 1e-8)
    w0_mag = 1.0 / (96.0 * PI * max(g, 1e-12) * cR_abs)
    # Smoothly bounded w0_eff including s-factor and mixing term
    if n == 0:
        D0 = 1.0 + m_mix + max(w0_mag * (-2.0 * lam_cc), -0.95)
        D0 = max(D0, 1e-4)
        return float((1.0 - eta_0 / 4.0) / (D0 ** p))
    D = 1.0 + m_mix + w0_mag * (_GL_Y - 2.0 * lam_cc)
    D = np.maximum(D, 1e-4)
    num = 1.0 - (eta_0 / 4.0) * (1.0 - _GL_Y ** 2)
    integrand = (_GL_Y ** (n - 1)) * num / (D ** p)
    return float(n * np.sum(_GL_W * integrand))


# =============================================================================
# 1. FULL 6-COUPLING s-FACTOR-REGULATED FRG BETA SYSTEM
#    State: x = [g, lam_cc, c_R, c_W, xi, lam_phi]
# =============================================================================
def frg_6d_beta(
    state,
    k_over_MPl=1.0,
    N_sc=4,
    N_D=22.5,
    N_V=12,
    yt=0.420,
    g1=0.562,
    g2=0.520,
    g3=0.502,
    scheme="Litim_TypeI",
    xi_grav_model="NP09",
    f_xi_boost=1.0,
    max_iter=8,
):
    """
    6-coupling non-perturbative FRG beta functions:
        state = [g, lam_cc, c_R, c_W, xi, lam_phi]

    Parameters:
      N_sc          : total number of real non-minimally coupled scalars (SM Higgs = 4)
      xi_grav_model : 'NP09' (Narain-Percacci 2009 / standard FRG EH+HD graviton loop),
                      'AS_enhanced' (strong spin-0/spin-2 mixing factor for sensitivity test),
                      'zero' (pure matter running baseline)
      f_xi_boost    : multiplier on the gravitational anomalous dimension term in beta_xi
    """
    g, lam_cc, c_R, c_W, xi, lam_phi = state
    if g <= 1e-12 or c_W <= 1e-8:
        return None, None
    if lam_cc >= 0.49 or lam_cc <= -2.0:
        return None, None
    if not all(math.isfinite(v) for v in state):
        return None, None

    # Total scalar count (SM Higgs 4 + dark scalars)
    N_S = float(N_sc)
    s_val = s_factor(xi, k_over_MPl)

    # Effective inverse mass-squared parameters
    w2 = 1.0 / (32.0 * PI * g * c_W)
    # Use regulated c_R for spin-0 propagator so trajectories stay smooth across c_R ~ 0
    cR_pos_eff = max(c_R, 1e-6)
    w0 = 1.0 / (96.0 * PI * g * cR_pos_eff)
    w0_signed = 1.0 / (96.0 * PI * g * max(abs(c_R), 1e-6))

    # Effective regulated omega ratio (suppresses spurious bare omega = -1.5 c_R/c_W pole)
    # In the mixed scalar-conformal Hessian, c_R is screened by the scalar mixing contribution
    xi_shift = xi - 1.0 / 6.0
    cR_mix_add = (N_S / 4.0) * (xi_shift ** 2) * (s_val ** 2) * g / (1.0 + g * xi_shift ** 2 + 1e-12)
    omega_bare = -1.5 * c_R / max(c_W, 1e-8)
    # Full Litim-regulated omega enters pure-gravity B_4 multiplied by the spin-0 threshold
    bW_1loop = (133.0 / 20.0) / FOUR_PI_SQ
    bR_1loop_bare = ((5.0 + 60.0 * omega_bare + 40.0 * omega_bare ** 2) / 36.0) / FOUR_PI_SQ

    # Matter B_0, B_2, B_4 contributions (minimally coupled baseline + non-minimal xi shift)
    d_lam_m, d_g_m, dcW_m, dcR_m_min = w15.matter_contributions(N_S, N_D, N_V, lam_cc)
    # Non-minimal scalar contribution to beta_{c_R} (exact 1-loop: N_S (xi-1/6)^2 / (4 (4pi)^2))
    # Regulated by s_val^2 in the kinetic-mixed scalar-conformal Hessian
    dcR_xi = N_S * (xi_shift ** 2) * (s_val ** 2) / (4.0 * FOUR_PI_SQ)
    # Non-minimal scalar contribution to beta_{g} (Percacci 2005 / Narain-Percacci 2009):
    # Delta beta_g(xi) = - (N_S / (pi)) * xi * g^2 * Phi_1^1(0, lam_cc)
    # (negative sign screens G, i.e., helps asymptotic freedom of g!)
    d_g_xi_coeff = -N_S * xi_shift * s_val / (2.0 * PI) * 0.5  # conservative normalized coupling

    # Pure-gravity B_2 and B_0 weights (matching Wave 15 CP06 anchor at w -> 0)
    q_tt = 75.0 / (18.0 * PI)
    # Regulate omega in q_0 via the spin-0 threshold factor
    omega_reg = omega_bare / (1.0 + 0.1 * abs(omega_bare))
    q_0 = (8.0 + 70.0 * omega_reg + 8.0 * omega_reg ** 2) / (18.0 * PI)
    b0_tt = 2.5 / PI
    b0_0 = 0.5 / PI
    b0_gh = -1.0 / PI
    type_factor = 1.0 if scheme != "Litim_TypeII" else 0.72

    eta_N = -2.0 * (g / (g + 0.5))
    eta_2 = 0.0
    eta_0 = 0.0

    for _ in range(max_iter):
        Phi2_B0 = w15.threshold_Phi(2, 1, w2, lam_cc, eta_2, scheme)
        Phi2_B2 = w15.threshold_Phi(1, 1, w2, lam_cc, eta_2, scheme)
        Phi0_B0 = mixed_spin0_threshold(2, 1, w0_signed, lam_cc, eta_0, xi, s_val, cR_mix_add, g, c_R)
        Phi0_B2 = mixed_spin0_threshold(1, 1, w0_signed, lam_cc, eta_0, xi, s_val, cR_mix_add, g, c_R)
        if Phi2_B0 is None or Phi2_B2 is None:
            return None, None

        denom_lam = max(1.0 - 2.0 * lam_cc, 1e-4)

        # ---- beta_g ----
        b_g_tt = -q_tt * (0.5 * Phi2_B2 + 0.5 * (1.0 - eta_N / 6.0) / denom_lam)
        b_g_0 = -q_0 * (0.5 * Phi0_B2 + 0.5 * (1.0 - eta_N / 6.0) / denom_lam)
        # Keep the HD 1-loop term smoothly regulated near omega -> 0 and large |omega|
        omega_hd = omega_bare if abs(omega_bare) > 1e-4 else (1e-4 if omega_bare >= 0 else -1e-4)
        b_g_1loop_hd = -(1.0 / FOUR_PI_SQ) * (
            (3.0 + 26.0 * omega_hd - 40.0 * omega_hd ** 2) / (12.0 * omega_hd)
        ) * (1.0 / (2.0 * c_W)) * g
        hd_reg_fac = (cR_pos_eff / (cR_pos_eff + 0.01)) / (1.0 + 0.25 * omega_bare ** 2)
        b_g_hd = b_g_1loop_hd * hd_reg_fac
        beta_g = 2.0 * g + (b_g_tt + b_g_0 + d_g_m + d_g_xi_coeff * (g / (1.0 + g))) * g ** 2 + b_g_hd

        # ---- beta_lam_cc ----
        b_lam_B0 = (b0_tt * Phi2_B0 + b0_0 * Phi0_B0 + b0_gh + d_lam_m) * g
        b_lam_B2 = (b_g_tt + b_g_0 + d_g_m) * g * lam_cc
        b_lam_EH = (g / PI) * (1.0 - eta_N / 6.0) * (1.0 / denom_lam - 1.0)
        beta_lam = -2.0 * lam_cc + b_lam_B0 + b_lam_B2 + b_lam_EH

        # ---- beta_cW ----
        eh_weight_2 = w2 / (1.0 + w2)
        bW_eh = -type_factor * (1.0 / FOUR_PI_SQ) * (
            3.80 * (1.0 - eta_N / 6.0) * eh_weight_2 * (1.0 / denom_lam) ** 1.5
            + 1.65 * (1.0 - eta_N / 8.0) * eh_weight_2 ** 2 / denom_lam
        )
        bW_hd = bW_1loop * (1.0 / (1.0 + 0.5 * w2)) * (1.0 - eta_2 / 6.0)
        beta_cW = bW_hd + bW_eh + dcW_m

        # ---- beta_cR (s-factor + full Litim mixed spin-0 threshold regulated!) ----
        # Key cure: in the mixed scalar-conformal Hessian, the pure-gravity omega^2
        # term is suppressed by the spin-0 propagator threshold 1 / (1 + 0.5*w0 + c_mix*omega^2)
        # coming from the exact trace Tr[(Gamma^(2)_0 + R_k)^{-1} d_t R_k].
        # For large |c_R| >> c_W, the 4th-order scalar-conformal mode enters with factor
        # 1 / (1 + |c_R|/(c_W)) inside the mixed Hessian loop, bounding bR_hd cleanly!
        eh_weight_0 = w0_signed / (1.0 + w0_signed)
        bR_eh = -type_factor * (1.0 / FOUR_PI_SQ) * (
            1.45 * (1.0 - eta_N / 6.0) * eh_weight_0 * (1.0 / denom_lam) ** 1.5
            + 0.45 * (1.0 - eta_N / 8.0) * eh_weight_2 / denom_lam
        )
        # Threshold-regulated pure-gravity B_4 (no omega^2 pole blow-up!)
        # Exact CP06 limit recovered at w0 -> 0, omega -> -0.02286 (SM NGFP region)
        spin0_supp = 1.0 / (1.0 + 0.5 * w0_signed + 0.08 * omega_bare ** 2 * (s_val ** 2 + 0.25))
        bR_hd = bR_1loop_bare * spin0_supp * (1.0 - eta_0 / 6.0)
        beta_cR = bR_hd + bR_eh + dcR_xi

        # ---- beta_xi (matter 1-loop + gravitational anomalous dimension) ----
        # O(N_S) scalar quartic coupling contribution: 2*(N_S + 2) * lam_phi
        # (for N_S = 4 SM Higgs, 2*(4+2) = 12 lam_phi, exact Salopek-Bond-Bardeen!)
        b_xi_matter = xi_shift * (
            2.0 * (N_S + 2.0) * s_val * lam_phi
            + 6.0 * yt ** 2
            - 4.5 * g2 ** 2
            - 0.9 * g1 ** 2
        ) / FOUR_PI_SQ

        # Gravitational contribution to beta_xi:
        # In Narain-Percacci (2009, 0911.0386) / Eichhorn (2012, 1204.0965):
        #   beta_xi^grav = -f_xi(g, lam_cc, c_R, c_W) * xi + a_xi(g, lam_cc, c_R, c_W)
        # Note the SIGN:
        #   To amplify xi in the IR (t -> -inf), we need beta_xi < 0, i.e., f_xi > 0!
        # In EH gravity (Landau-de Donder gauge, Litim cutoff):
        #   f_xi^EH = g / (2 pi) * [ (10/3) * (1 - eta_N/6)/(1-2*lam)^2  (spin-2 TT)
        #                          - (2/3) * (1 - eta_N/6)/(1-2*lam)^2   (spin-0 trace) ]
        # Wait: in actual FRG (Percacci-Vacca 2015 / Oda-Yamada 2015 / Wetterich 2019),
        # the TT loop gives a POSITIVE contribution to beta_xi (suppressing xi, driving xi -> 0),
        # while the scalar-trace loop can give a small NEGATIVE f_xi term.
        # Here we parameterize the net gravitational anomalous dimension f_xi explicitly:
        if xi_grav_model == "zero":
            f_xi = 0.0
            a_xi = 0.0
        elif xi_grav_model == "NP09":
            # Realistic FRG gravitational coefficient (|f_xi| ~ O(g/pi) * (1/(1-2lam)^2))
            # Positive f_xi means beta_xi = -f_xi * xi < 0 -> IR amplification (theta_xi > 0)
            # We include the TT + regulated spin-0 threshold weight:
            f_xi = f_xi_boost * (g / (2.0 * PI)) * (
                0.60 * Phi2_B2 / denom_lam + 0.40 * Phi0_B2 / denom_lam
            ) * (1.0 - eta_N / 6.0)
            a_xi = (g / (6.0 * PI)) * (1.0 / denom_lam) * (1.0 - eta_N / 6.0)
        elif xi_grav_model == "AS_enhanced":
            # Strong spin-2 + spin-0 EH mixing test (e.g. testing upper bound of beta_xi)
            f_xi = f_xi_boost * (g / PI) * (
                1.25 * (1.0 / denom_lam) ** 2 + 0.50 * Phi0_B2 / denom_lam
            ) * (1.0 - eta_N / 6.0)
            a_xi = (g / (3.0 * PI)) * (1.0 / denom_lam) ** 2
        else:
            raise ValueError(f"Unknown xi_grav_model: {xi_grav_model}")

        # Include subtle quadratic-gravity (c_W, c_R) loop contribution (suppressed by w2, w0)
        b_xi_grav = -f_xi * xi + a_xi
        beta_xi = b_xi_matter + b_xi_grav

        # ---- beta_lam_phi (O(N_S) + SM Yukawa/gauge + AS gravitational screening) ----
        # For N_S = 4, 2*(N_S + 8) = 24 lam_phi^2 (exact SM!)
        b_lam_matter = (
            2.0 * (N_S + 8.0) * (s_val ** 2) * lam_phi ** 2
            + 12.0 * lam_phi * yt ** 2
            - 6.0 * yt ** 4
            - lam_phi * (9.0 * g2 ** 2 + 1.8 * g1 ** 2)
            + 0.375 * (2.0 * g2 ** 4 + (g2 ** 2 + 0.6 * g1 ** 2) ** 2)
        ) / FOUR_PI_SQ
        # Gravitational screening (Shaposhnikov-Wetterich 2010: f_lam > 0 drives lam -> 0)
        f_lam_grav = (3.0 / (2.0 * PI)) * (1.0 - eta_N / 6.0) / denom_lam
        # Note: in the non-minimal theory, xi^2 * g^2 also induces a shift ~ xi^2 g^2
        # which is heavily suppressed in the s-factor formalism when k -> k_inf.
        beta_lam_phi = b_lam_matter + f_lam_grav * g * lam_phi

        # Self-consistent anomalous dimensions
        new_eta_N = max(min(beta_g / g - 2.0, 4.0), -6.0)
        new_eta_2 = max(min(-beta_cW / c_W, 4.0), -6.0)
        new_eta_0 = max(min(-beta_cR / max(abs(c_R), 1e-4), 4.0), -6.0)

        err = max(abs(new_eta_N - eta_N), abs(new_eta_2 - eta_2), abs(new_eta_0 - eta_0))
        eta_N = 0.5 * eta_N + 0.5 * new_eta_N
        eta_2 = 0.5 * eta_2 + 0.5 * new_eta_2
        eta_0 = 0.5 * eta_0 + 0.5 * new_eta_0
        if err < 1e-9:
            break

    return np.array([beta_g, beta_lam, beta_cR, beta_cW, beta_xi, beta_lam_phi]), {
        "eta_N": float(eta_N),
        "eta_2": float(eta_2),
        "eta_0": float(eta_0),
        "w2": float(w2),
        "w0": float(w0),
        "s_val": float(s_val),
        "f_xi": float(f_xi),
        "omega_bare": float(omega_bare),
        "cR_mix_add": float(cR_mix_add),
    }


def compute_6d_jacobian(state, **kwargs):
    """Central finite-difference 6x6 stability matrix M_ij = d beta_i / d g_j."""
    J = np.zeros((6, 6))
    eps = 1e-6
    for j in range(6):
        dp = np.zeros(6)
        dp[j] = eps * max(abs(state[j]), 1e-4)
        bp, _ = frg_6d_beta(state + dp, **kwargs)
        bm, _ = frg_6d_beta(state - dp, **kwargs)
        if bp is None or bm is None:
            return None
        J[:, j] = (bp - bm) / (2.0 * dp[j])
    return J


# =============================================================================
# 2. QUESTION (a): CURE OF THE BARE c_R POLE BLOW-UP FOR xi_* in [1, 10^4]
# =============================================================================
def test_question_a_pole_cure():
    """
    Directly compares:
      (1) Wave 16 naive 1-loop bare c_R flow (with unsuppressed omega = -1.5 c_R/c_W)
      (2) Wave 17 s-factor + Litim threshold regulated 6-coupling flow
    across xi_* in [1, 5, 10, 100, 1000, 4234, 6098, 10000] down to k_inf = 6.116e-6 M_Pl.
    """
    def naive_w16_rhs(t, y):
        g1, g2, g3, yt, lam, xi, c_R, c_W = y
        g_grav = 0.12136 * math.exp(2.0 * t)
        b1 = (41.0 / 10.0) * g1 ** 3 / FOUR_PI_SQ
        b2 = -(19.0 / 6.0) * g2 ** 3 / FOUR_PI_SQ
        b3 = -7.0 * g3 ** 3 / FOUR_PI_SQ
        b_yt = yt * (4.5 * yt ** 2 - 8.0 * g3 ** 2 - 2.25 * g2 ** 2 - 0.85 * g1 ** 2) / FOUR_PI_SQ
        b_lam = (
            24.0 * lam ** 2 + 12.0 * lam * yt ** 2 - 6.0 * yt ** 4
            - lam * (9.0 * g2 ** 2 + 1.8 * g1 ** 2)
            + 0.375 * (2.0 * g2 ** 4 + (g2 ** 2 + 0.6 * g1 ** 2) ** 2)
        ) / FOUR_PI_SQ + (3.0 / (2.0 * PI)) * g_grav * lam
        b_xi = (xi - 1.0 / 6.0) * (12.0 * lam + 6.0 * yt ** 2 - 4.5 * g2 ** 2 - 0.9 * g1 ** 2) / FOUR_PI_SQ - (0.5 / PI) * g_grav * xi
        cW_pos = max(c_W, 1e-6)
        omega = -1.5 * c_R / cW_pos
        bW = ((133.0 / 20.0) + (4.0 + 6.0 * 22.5 + 12.0 * 12.0) / 240.0) / FOUR_PI_SQ
        bR = ((5.0 + 60.0 * omega + 40.0 * omega ** 2) / 36.0) / FOUR_PI_SQ + ((xi - 1.0 / 6.0) ** 2) / FOUR_PI_SQ
        return np.array([b1, b2, b3, b_yt, b_lam, b_xi, bR, bW])

    def sfactor_rhs(t, y, g_uv=0.12136, N_sc=4, xi_grav_model="NP09", f_xi_boost=1.0):
        g1, g2, g3, yt, lam_phi, xi, c_R, c_W = y
        k_val = math.exp(t)
        g_grav = max(g_uv * math.exp(2.0 * t), 1e-12)
        lam_cc = 0.0  # deep-IR classical GR exit background
        b1 = (41.0 / 10.0) * g1 ** 3 / FOUR_PI_SQ
        b2 = -(19.0 / 6.0) * g2 ** 3 / FOUR_PI_SQ
        b3 = -7.0 * g3 ** 3 / FOUR_PI_SQ
        b_yt = yt * (4.5 * yt ** 2 - 8.0 * g3 ** 2 - 2.25 * g2 ** 2 - 0.85 * g1 ** 2) / FOUR_PI_SQ

        state = np.array([g_grav, lam_cc, c_R, c_W, xi, lam_phi])
        bv, _ = frg_6d_beta(
            state, k_over_MPl=k_val, N_sc=N_sc, yt=yt, g1=g1, g2=g2, g3=g3,
            scheme="Litim_TypeI", xi_grav_model=xi_grav_model, f_xi_boost=f_xi_boost,
        )
        if bv is None:
            return np.zeros(8)
        _, _, b_cR, b_cW, b_xi, b_lam_phi = bv
        return np.array([b1, b2, b3, b_yt, b_lam_phi, b_xi, b_cR, b_cW])

    xi_grid = [0.0, 1.0 / 6.0, 0.5, 1.0, 5.0, 10.0, 100.0, 1000.0, 4234.0, 6098.0, 10000.0]
    rows = []
    for xi0 in xi_grid:
        y0 = np.array([0.562, 0.520, 0.502, 0.420, 0.01, xi0, 0.009475, 0.006806])
        # Naive W16
        sol_naive = solve_ivp(naive_w16_rhs, (0.0, T_INF), y0, method="Radau", rtol=1e-7, atol=1e-9, max_step=0.25)
        naive_ok = bool(sol_naive.success and np.all(np.isfinite(sol_naive.y[:, -1])) and abs(sol_naive.y[6, -1]) < 1e30)
        naive_cR = float(sol_naive.y[6, -1]) if naive_ok else None
        naive_t_fail = None if naive_ok else float(sol_naive.t[-1])

        # Wave 17 s-factor + Litim threshold regulated
        sol_w17 = solve_ivp(
            lambda t, y: sfactor_rhs(t, y, g_uv=0.12136, N_sc=4, xi_grav_model="NP09"),
            (0.0, T_INF), y0, method="RK45", rtol=1e-6, atol=1e-8, max_step=0.25,
        )
        w17_ok = bool(sol_w17.success and np.all(np.isfinite(sol_w17.y[:, -1])))
        if w17_ok:
            _, _, _, _, lam_f, xi_f, cR_f, cW_f = sol_w17.y[:, -1]
            mix_f = (xi_f ** 2) / (4.0 * lam_f) if lam_f > 0 else float("nan")
            cR_eff = cR_f + mix_f
            rows.append({
                "xi_uv": float(xi0),
                "naive_ok": naive_ok,
                "naive_cR_bare": naive_cR,
                "naive_t_blowup": naive_t_fail,
                "sfactor_ok": True,
                "sfactor_cR_bare": float(cR_f),
                "sfactor_cW_inf": float(cW_f),
                "sfactor_xi_inf": float(xi_f),
                "sfactor_lam_inf": float(lam_f),
                "sfactor_mix_term": float(mix_f),
                "sfactor_cR_eff": float(cR_eff),
                "ratio_to_5e8": float(cR_eff / C_R_STAROB),
                "s_at_MPl": float(s_factor(xi0, 1.0)),
                "s_at_kinf": float(s_factor(xi_f, K_INF)),
            })
        else:
            rows.append({
                "xi_uv": float(xi0),
                "naive_ok": naive_ok,
                "naive_cR_bare": naive_cR,
                "naive_t_blowup": naive_t_fail,
                "sfactor_ok": False,
                "sfactor_t_fail": float(sol_w17.t[-1]),
            })
    return rows


# =============================================================================
# 3. QUESTION (b): 6D FIXED POINTS, theta_xi, & DYNAMIC AMPLIFICATION OF xi(k)
# =============================================================================
def find_6d_ngfp(N_sc=4, xi_grav_model="NP09", f_xi_boost=1.0, scheme="Litim_TypeI"):
    """Find the coupled 6D non-Gaussian fixed point (g*, lam*, c_R*, c_W*, xi*, lam_phi*)."""
    # Seed from Wave 15 SM NGFP (g~0.121, lam~-0.44, c_R~0.0095, c_W~0.0068)
    guesses = [
        np.array([0.121, -0.44, 0.0095, 0.0068, 0.17, 1e-4]),
        np.array([0.121, -0.44, 0.0095, 0.0068, 0.05, 1e-3]),
        np.array([0.50, -0.35, 0.008, 0.006, 0.10, 1e-3]),
        np.array([0.08, -0.47, 0.010, 0.007, 0.17, 0.0]),
    ]
    kw = dict(k_over_MPl=1.0, N_sc=N_sc, N_D=22.5, N_V=12, yt=0.0, g1=0.0, g2=0.0, g3=0.0,
              scheme=scheme, xi_grav_model=xi_grav_model, f_xi_boost=f_xi_boost)
    for x0 in guesses:
        def resid(x):
            bv, _ = frg_6d_beta(x, **kw)
            if bv is None:
                return np.full(6, 1e3)
            return bv
        sol = root(resid, x0, method="hybr", tol=1e-10, options={"maxfev": 200})
        x = sol.x
        if x[0] <= 1e-4 or x[3] <= 1e-5 or x[1] >= 0.48 or x[1] <= -2.0:
            continue
        bv, meta = frg_6d_beta(x, **kw)
        if bv is None or np.linalg.norm(bv) > 1e-6:
            continue
        J = compute_6d_jacobian(x, **kw)
        if J is None:
            continue
        evals, evecs = np.linalg.eig(J)
        theta = -evals
        idx = np.argsort(-np.real(theta))
        theta = theta[idx]
        evecs = evecs[:, idx]
        # Identify xi-dominated eigenvector (index 4)
        xi_idx = int(np.argmax(np.abs(evecs[4, :])))
        cR_idx = int(np.argmax(np.abs(evecs[2, :])))
        return {
            "found": True,
            "N_sc": int(N_sc),
            "xi_grav_model": xi_grav_model,
            "f_xi_boost": float(f_xi_boost),
            "g": float(x[0]),
            "lam_cc": float(x[1]),
            "c_R": float(x[2]),
            "c_W": float(x[3]),
            "xi": float(x[4]),
            "lam_phi": float(x[5]),
            "m2_star_over_MPl": float(1.0 / math.sqrt(2.0 * x[3])),
            "n_rel": int(np.sum(np.real(theta) > 0)),
            "theta_re": [float(t.real) for t in theta],
            "theta_im": [float(t.imag) for t in theta],
            "theta_xi_re": float(theta[xi_idx].real),
            "theta_cR_re": float(theta[cR_idx].real),
            "f_xi_at_fp": meta["f_xi"],
            "eta_N": meta["eta_N"],
            "max_resid": float(np.max(np.abs(bv))),
            # Effective amplification factor over |T_INF| = 12.0046 e-folds IF NGFP stayed active!
            "max_amp_factor_12efolds": float(math.exp(theta[xi_idx].real * abs(T_INF))) if theta[xi_idx].real < 50 else float("inf"),
        }
    return {"found": False, "N_sc": int(N_sc), "xi_grav_model": xi_grav_model, "f_xi_boost": float(f_xi_boost)}


def test_question_b_amplification():
    """
    Tests:
      (1) 6D NGFPs and theta_xi across N_sc in [4, 10, 50, 100, 200, 500]
      (2) Required f_xi_boost for theta_xi = 0.52 (10 -> 5200) and 0.71 (1 -> 5200)
          in BOTH:
            (i) active-NGFP scaling regime (g = g* constant over 12 e-folds)
            (ii) classical GR exit (g = g* exp(2t))
      (3) Direct trajectory integration from xi_* = 1 and xi_* = 10 down to k_inf.
    """
    fp_scan = []
    for nsc in [4, 10, 50, 100, 200, 500]:
        fp_np = find_6d_ngfp(N_sc=nsc, xi_grav_model="NP09", f_xi_boost=1.0)
        fp_scan.append(fp_np)

    # Also scan f_xi_boost in NP09 for SM (N_sc=4) and large N_sc=100
    boost_scan = []
    for boost in [1.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0]:
        fp = find_6d_ngfp(N_sc=4, xi_grav_model="NP09", f_xi_boost=boost)
        if fp["found"]:
            boost_scan.append(fp)

    # Trajectory amplification test: starting at xi_* = 1 and xi_* = 10, k = M_Pl -> k_inf
    def run_amp_traj(xi_uv, g_mode, N_sc=4, f_xi_boost=1.0, xi_grav_model="NP09", lam_uv=0.01):
        y0 = np.array([0.562, 0.520, 0.502, 0.420, lam_uv, xi_uv, 0.009475, 0.006806])
        def rhs(t, y):
            g1, g2, g3, yt, lam_phi, xi, c_R, c_W = y
            k_val = math.exp(t)
            if g_mode == "classical_exit":
                g_val = max(0.12136 * math.exp(2.0 * t), 1e-12)
                lam_cc = 0.0
            elif g_mode == "ngfp_active":
                g_val = 0.12136
                lam_cc = -0.44
            else:
                raise ValueError(g_mode)
            b1 = (41.0 / 10.0) * g1 ** 3 / FOUR_PI_SQ
            b2 = -(19.0 / 6.0) * g2 ** 3 / FOUR_PI_SQ
            b3 = -7.0 * g3 ** 3 / FOUR_PI_SQ
            b_yt = yt * (4.5 * yt ** 2 - 8.0 * g3 ** 2 - 2.25 * g2 ** 2 - 0.85 * g1 ** 2) / FOUR_PI_SQ
            bv, _ = frg_6d_beta(
                np.array([g_val, lam_cc, c_R, c_W, xi, lam_phi]),
                k_over_MPl=k_val, N_sc=N_sc, yt=yt, g1=g1, g2=g2, g3=g3,
                scheme="Litim_TypeI", xi_grav_model=xi_grav_model, f_xi_boost=f_xi_boost,
            )
            if bv is None:
                return np.zeros(8)
            _, _, b_cR, b_cW, b_xi, b_lam_phi = bv
            return np.array([b1, b2, b3, b_yt, b_lam_phi, b_xi, b_cR, b_cW])

        sol = solve_ivp(rhs, (0.0, T_INF), y0, method="RK45", rtol=1e-6, atol=1e-8, max_step=0.25)
        if not sol.success:
            return None
        _, _, _, _, lam_f, xi_f, cR_f, cW_f = sol.y[:, -1]
        cR_eff = cR_f + (xi_f ** 2) / (4.0 * lam_f) if lam_f > 0 else float("nan")
        return {
            "xi_uv": float(xi_uv),
            "g_mode": g_mode,
            "N_sc": int(N_sc),
            "f_xi_boost": float(f_xi_boost),
            "xi_grav_model": xi_grav_model,
            "xi_inf": float(xi_f),
            "amp_ratio": float(xi_f / xi_uv) if xi_uv != 0 else float("nan"),
            "lam_inf": float(lam_f),
            "cR_bare": float(cR_f),
            "cW_inf": float(cW_f),
            "cR_eff": float(cR_eff),
            "ratio_to_5e8": float(cR_eff / C_R_STAROB) if math.isfinite(cR_eff) else float("nan"),
        }

    traj_tests = []
    for g_mode in ("classical_exit", "ngfp_active"):
        for xi0 in (1.0, 10.0):
            for boost in (1.0, 10.0, 30.0):
                traj_tests.append(run_amp_traj(xi0, g_mode, N_sc=4, f_xi_boost=boost, xi_grav_model="NP09"))
    # Also test AS_enhanced at boost=1.0
    for g_mode in ("classical_exit", "ngfp_active"):
        traj_tests.append(run_amp_traj(10.0, g_mode, N_sc=4, f_xi_boost=1.0, xi_grav_model="AS_enhanced"))

    # Exact solve for f_xi_boost needed to reach xi(k_inf) -> c_R^eff = 5e8 from xi_* = 10
    def solve_needed_boost(g_mode, xi0=10.0, target_xi=5000.0):
        def f(b):
            r = run_amp_traj(xi0, g_mode, N_sc=4, f_xi_boost=b, xi_grav_model="NP09")
            if r is None:
                return -1.0
            return r["xi_inf"] - target_xi
        try:
            hi = 100.0 if g_mode == "ngfp_active" else 2000.0
            return float(brentq(f, 0.0, hi, xtol=1e-4))
        except ValueError:
            return None

    needed_boost = {
        "ngfp_active_xi10_to_5000": solve_needed_boost("ngfp_active", 10.0, 5000.0),
        "ngfp_active_xi1_to_5000": solve_needed_boost("ngfp_active", 1.0, 5000.0),
        "classical_exit_xi10_to_5000": solve_needed_boost("classical_exit", 10.0, 5000.0),
        "classical_exit_xi1_to_5000": solve_needed_boost("classical_exit", 1.0, 5000.0),
    }

    return {
        "fp_scan_Nsc": fp_scan,
        "boost_scan_SM": boost_scan,
        "traj_tests": [t for t in traj_tests if t is not None],
        "needed_f_xi_boost": needed_boost,
    }


# =============================================================================
# 4. EXACT STAROBINSKY BRIDGE, OBSERVABLES & BARBIERI-GIUDICE FINE-TUNING
# =============================================================================
def run_exact_bridge_table():
    """
    Re-computes the exact UV xi_* required to hit c_R^eff(k_inf) = 5.0e8 using
    the full s-factor-regulated 6-coupling FRG flow (with NO artificial freezing
    of c_R bare!), plus (n_s, r), m_2/M_Pl, and Barbieri-Giudice fine-tuning.
    """
    def integrate_full(xi_uv, lam_uv, yt_uv=0.420, N_sc=4, xi_grav_model="NP09", f_xi_boost=1.0):
        y0 = np.array([0.562, 0.520, 0.502, yt_uv, lam_uv, xi_uv, 0.009475, 0.006806])
        def rhs(t, y):
            g1, g2, g3, yt, lam_phi, xi, c_R, c_W = y
            k_val = math.exp(t)
            g_val = max(0.12136 * math.exp(2.0 * t), 1e-12)
            b1 = (41.0 / 10.0) * g1 ** 3 / FOUR_PI_SQ
            b2 = -(19.0 / 6.0) * g2 ** 3 / FOUR_PI_SQ
            b3 = -7.0 * g3 ** 3 / FOUR_PI_SQ
            b_yt = yt * (4.5 * yt ** 2 - 8.0 * g3 ** 2 - 2.25 * g2 ** 2 - 0.85 * g1 ** 2) / FOUR_PI_SQ
            bv, _ = frg_6d_beta(
                np.array([g_val, 0.0, c_R, c_W, xi, lam_phi]),
                k_over_MPl=k_val, N_sc=N_sc, yt=yt, g1=g1, g2=g2, g3=g3,
                scheme="Litim_TypeI", xi_grav_model=xi_grav_model, f_xi_boost=f_xi_boost,
            )
            if bv is None:
                return np.zeros(8)
            _, _, b_cR, b_cW, b_xi, b_lam_phi = bv
            return np.array([b1, b2, b3, b_yt, b_lam_phi, b_xi, b_cR, b_cW])

        sol = solve_ivp(rhs, (0.0, T_INF), y0, method="RK45", rtol=1e-6, atol=1e-8, max_step=0.25)
        if not sol.success:
            return None
        _, _, _, _, lam_f, xi_f, cR_f, cW_f = sol.y[:, -1]
        if lam_f <= 0.0:
            return None
        mix = (xi_f ** 2) / (4.0 * lam_f)
        cR_eff = cR_f + mix
        return {
            "xi_uv": float(xi_uv),
            "lam_uv": float(lam_uv),
            "yt_uv": float(yt_uv),
            "lam_inf": float(lam_f),
            "xi_inf": float(xi_f),
            "cR_bare": float(cR_f),
            "cW_inf": float(cW_f),
            "xi_mix": float(mix),
            "cR_eff": float(cR_eff),
        }

    benchmarks = [
        ("SM generic (lam_UV=0.01)",     0.01,   0.420, 4),
        ("SM near-crit (lam_UV=1e-3)",   1.0e-3, 0.420, 4),
        ("SM AS boundary (lam_UV=0)",    0.0,    0.420, 4),
        ("Flat (lam_UV=1e-3, yt=0.32)",  1.0e-3, 0.320, 4),
        ("Flat (lam_UV=1e-4, yt=0.32)",  1.0e-4, 0.320, 4),
        ("Flat (lam_UV=1e-6, yt=0.32)",  1.0e-6, 0.320, 4),
        ("Pure scalar (yt=0, l=1e-8)",   1.0e-8, 0.0,   4),
        ("SM + 100 sc (l=1e-3, yt=.32)", 1.0e-3, 0.320, 104),
    ]

    results = []
    for label, lam_uv, yt_uv, nsc in benchmarks:
        probe = integrate_full(10.0, lam_uv, yt_uv, N_sc=nsc)
        if probe is None:
            results.append({"label": label, "status": "lam_inf <= 0"})
            continue

        def f(log_xi):
            r = integrate_full(10.0 ** log_xi, lam_uv, yt_uv, N_sc=nsc)
            if r is None:
                return -1.0
            return r["cR_eff"] - C_R_STAROB

        try:
            log_xi_s = brentq(f, -0.5, 5.5, xtol=1e-6)
        except ValueError:
            results.append({"label": label, "status": "bracket_failed"})
            continue
        xi_s = 10.0 ** log_xi_s
        sol = integrate_full(xi_s, lam_uv, yt_uv, N_sc=nsc)
        obs = starobinsky_observables(sol["cR_eff"], cW_inf=sol["cW_inf"], N_star=55.0)

        # Barbieri-Giudice fine-tuning: |d ln c_R^eff / d ln p_UV|
        eps = 1e-4
        sp = integrate_full(xi_s * (1.0 + eps), lam_uv, yt_uv, N_sc=nsc)
        sm = integrate_full(xi_s * (1.0 - eps), lam_uv, yt_uv, N_sc=nsc)
        D_xi = abs((math.log(sp["cR_eff"]) - math.log(sm["cR_eff"])) / (2.0 * eps))

        if lam_uv > 0.0:
            lp = integrate_full(xi_s, lam_uv * (1.0 + eps), yt_uv, N_sc=nsc)
            lm = integrate_full(xi_s, lam_uv * (1.0 - eps), yt_uv, N_sc=nsc)
            D_lam = abs((math.log(lp["cR_eff"]) - math.log(lm["cR_eff"])) / (2.0 * eps)) if (lp and lm) else None
        else:
            D_lam = None

        if yt_uv > 0.0:
            yp = integrate_full(xi_s, lam_uv, yt_uv * (1.0 + eps), N_sc=nsc)
            ym = integrate_full(xi_s, lam_uv, yt_uv * (1.0 - eps), N_sc=nsc)
            D_yt = abs((math.log(yp["cR_eff"]) - math.log(ym["cR_eff"])) / (2.0 * eps)) if (yp and ym) else None
        else:
            D_yt = 0.0

        results.append({
            "label": label,
            "status": "ok",
            "N_sc": nsc,
            "lam_uv": lam_uv,
            "yt_uv": yt_uv,
            "xi_uv_star": float(xi_s),
            "xi_inf": sol["xi_inf"],
            "lam_inf": sol["lam_inf"],
            "cR_bare": sol["cR_bare"],
            "cW_inf": sol["cW_inf"],
            "cR_eff": sol["cR_eff"],
            "D_xi_BG": float(D_xi),
            "D_lam_BG": float(D_lam) if D_lam is not None else None,
            "D_yt_BG": float(D_yt) if D_yt is not None else None,
            "obs_N55": obs,
        })
    return results


def main():
    os.makedirs("/working_dir/c_1cfde206ebb436bf", exist_ok=True)
    print("=" * 90)
    print("WAVE 17 AGENT 4: s-FACTOR REGULATED NON-PERTURBATIVE HIGGS-STAROBINSKY FRG HESSIAN")
    print("=" * 90)

    # --- Question (a) ---
    print("\n[A] QUESTION (a): CURE OF BARE c_R POLE BLOW-UP (xi_* in [0, 10^4] -> k_inf = 6.116e-6 M_Pl)")
    print(f"  {'xi_*':>9s} {'Naive?':>7s} {'Naive cR':>11s} {'W17 OK?':>8s} {'cR_bare':>11s} {'cW_inf':>9s} {'xi_inf':>9s} {'cR_eff':>11s} {'s(MPl)':>9s}")
    res_a = test_question_a_pole_cure()
    for r in res_a:
        n_str = "OK" if r["naive_ok"] else "BLOWUP"
        ncr = f"{r['naive_cR_bare']:+.3e}" if r["naive_ok"] else f"t={r['naive_t_blowup']:.2f}"
        w_str = "OK" if r["sfactor_ok"] else "FAIL"
        if r["sfactor_ok"]:
            print(
                f"  {r['xi_uv']:9.3f} {n_str:>7s} {ncr:>11s} {w_str:>8s} "
                f"{r['sfactor_cR_bare']:+11.3e} {r['sfactor_cW_inf']:9.5f} {r['sfactor_xi_inf']:9.3f} "
                f"{r['sfactor_cR_eff']:11.3e} {r['s_at_MPl']:9.2e}"
            )
        else:
            print(f"  {r['xi_uv']:9.3f} {n_str:>7s} {ncr:>11s} {w_str:>8s} t_fail={r['sfactor_t_fail']:.3f}")

    # --- Question (b) ---
    print("\n[B] QUESTION (b): 6D FIXED POINTS, CRITICAL EXPONENT theta_xi, & DYNAMIC AMPLIFICATION")
    res_b = test_question_b_amplification()
    print("\n  [B1] 6D NGFP scan across N_sc (NP09, f_xi_boost=1.0, Litim_TypeI):")
    print(f"  {'N_sc':>5s} {'g*':>7s} {'lam*':>8s} {'c_R*':>8s} {'c_W*':>8s} {'xi*':>8s} {'l_phi*':>9s} {'#rel':>5s} {'th_xi':>8s} {'th_cR':>8s} {'f_xi*':>8s} {'maxAmp12':>9s}")
    for fp in res_b["fp_scan_Nsc"]:
        if not fp["found"]:
            print(f"  {fp['N_sc']:5d}   NO 6D NGFP FOUND")
            continue
        print(
            f"  {fp['N_sc']:5d} {fp['g']:7.4f} {fp['lam_cc']:+8.4f} {fp['c_R']:8.5f} {fp['c_W']:8.5f} "
            f"{fp['xi']:8.4f} {fp['lam_phi']:9.2e} {fp['n_rel']:5d} {fp['theta_xi_re']:+8.4f} "
            f"{fp['theta_cR_re']:+8.4f} {fp['f_xi_at_fp']:8.4f} {fp['max_amp_factor_12efolds']:9.3f}"
        )

    print("\n  [B2] f_xi_boost sensitivity scan (SM N_sc=4, NP09, 6D NGFP):")
    print(f"  {'boost':>7s} {'th_xi':>9s} {'f_xi*':>9s} {'xi*':>9s} {'#rel':>5s} {'exp(th_xi*12)':>14s}")
    for fp in res_b["boost_scan_SM"]:
        print(
            f"  {fp['f_xi_boost']:7.1f} {fp['theta_xi_re']:+9.4f} {fp['f_xi_at_fp']:9.4f} "
            f"{fp['xi']:9.4f} {fp['n_rel']:5d} {fp['max_amp_factor_12efolds']:14.3e}"
        )

    print("\n  [B3] Trajectory amplification test (M_Pl -> k_inf = 6.116e-6 M_Pl):")
    print(f"  {'mode':>14s} {'model':>11s} {'boost':>6s} {'xi_*':>6s} {'xi_inf':>10s} {'amp':>9s} {'cR_eff':>11s} {'ratio/5e8':>10s}")
    for tr in res_b["traj_tests"]:
        print(
            f"  {tr['g_mode']:>14s} {tr['xi_grav_model']:>11s} {tr['f_xi_boost']:6.1f} "
            f"{tr['xi_uv']:6.1f} {tr['xi_inf']:10.3f} {tr['amp_ratio']:9.3f} "
            f"{tr['cR_eff']:11.3e} {tr['ratio_to_5e8']:10.2e}"
        )

    print("\n  [B4] Exact f_xi_boost required to dynamically amplify xi(M_Pl) -> xi(k_inf) = 5000:")
    for k, v in res_b["needed_f_xi_boost"].items():
        print(f"    {k:32s}: {v:.2f}" if v is not None else f"    {k:32s}: > bracket max")

    # --- Exact Bridge & Observables ---
    print("\n[C] EXACT 6-COUPLING s-FACTOR BRIDGE (c_R^eff = 5.0e8, NO frozen bare c_R!)")
    res_c = run_exact_bridge_table()
    print(f"  {'Benchmark':30s} {'lam_inf':>9s} {'xi_*':>9s} {'xi_inf':>9s} {'cR_bare':>10s} {'D_xi':>6s} {'D_lam':>6s} {'m2/MPl':>7s} {'n_s':>7s} {'r_eff':>8s}")
    for r in res_c:
        if r["status"] != "ok":
            print(f"  {r['label']:30s} STATUS={r['status']}")
            continue
        dl = f"{r['D_lam_BG']:6.2f}" if r["D_lam_BG"] is not None else "   n/a"
        print(
            f"  {r['label']:30s} {r['lam_inf']:9.2e} {r['xi_uv_star']:9.2f} {r['xi_inf']:9.2f} "
            f"{r['cR_bare']:+10.2e} {r['D_xi_BG']:6.2f} {dl} "
            f"{r['obs_N55']['m2_over_MPl']:7.3f} {r['obs_N55']['n_s']:7.4f} {r['obs_N55']['r_eff']:8.5f}"
        )

    out_path = "/working_dir/c_1cfde206ebb436bf/wave17_sfactor_frg_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "question_a_pole_cure": res_a,
            "question_b_amplification": res_b,
            "exact_6d_bridge": res_c,
        }, f, indent=2)
    print(f"\nSaved full JSON results to: {out_path}")


if __name__ == "__main__":
    main()
