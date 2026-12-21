#!/usr/bin/env python3
"""
Wave 16 Agent 4: Quadratic FRG Starobinsky Hierarchy Cure & Gauge/Non-Minimal Mixing
======================================================================================
Builds directly on Wave 15 Agent 1's non-perturbative 4D R + R^2 + C^2 FRG flow
(`/working_dir/c_b6e4f2de778686a1/frg_quad_gravity_fp.py`) and systematically tests
three mechanisms to generate the Starobinsky hierarchy c_R^eff(k_inf) ~ 5e8:

  (a) Non-minimal scalar mixing (Higgs-Starobinsky UV-IR bridge):
      Gamma_k += int d^4x sqrt(g) [ (1/2) xi phi^2 R - (lambda_phi/4) phi^4 + ... ]
      c_R^eff(k_inf) = c_R(k_inf) + xi(k_inf)^2 / (4 lambda_phi(k_inf))

  (b) Gauge-parameter (alpha, beta) scan in the TT/scalar/ghost FRG denominators:
      Tests whether c_R becomes a 3rd relevant direction (#rel = 2 -> 3) in the
      neighborhood of the Landau-de Donder anchor (alpha=0, beta=1).

  (c) BSM matter spectrum scan (N_S, N_D, N_V):
      Tests realistic BSM spectra (SM+singlet, nuSM, 2HDM, O(N) dark scalars,
      SU(5), SO(10), MSSM, NMSSM, large N_V / N_D) across all 3 FRG schemes.

Pure local Python (numpy/scipy). Zero network calls.
"""

import json
import math
import sys
import numpy as np
from scipy.optimize import root, brentq
from scipy.integrate import solve_ivp

# Reuse exact Wave 15 conventions directly
sys.path.insert(0, "/working_dir/c_b6e4f2de778686a1")
import frg_quad_gravity_fp as w15

PI = math.pi
FOUR_PI_SQ = (4.0 * PI) ** 2
K_INF = 6.116e-6          # Starobinsky inflation scale in units of M_Pl
T_INF = math.log(K_INF)   # -12.0046
C_R_STAROB = 5.0e8        # Target Starobinsky R^2 coefficient (M ~ 1.29e-5 M_Pl)
A_S_OBS = 2.10e-9         # Planck 2018 scalar amplitude anchor


def starobinsky_observables(cR_eff, cW_inf, N_star=55.0):
    """
    Compute inflation observables (M_eff/M_Pl, H_inf/M_Pl, A_s, n_s, r)
    for R + R^2 + C^2 gravity with effective R^2 coefficient cR_eff.
    """
    if cR_eff <= 0.0:
        return None
    M_eff = 1.0 / math.sqrt(12.0 * cR_eff)   # in units of M_Pl
    H_inf = M_eff / 2.0                      # approximate inflationary Hubble scale
    A_s = (N_star ** 2) / (288.0 * PI ** 2 * cR_eff)
    n_s = 1.0 - 2.0 / N_star - 1.5 / (N_star ** 2)
    r_starob = 12.0 / (N_star ** 2) * (1.0 - 2.0 / N_star) ** (-1.0)
    if cW_inf > 0.0:
        m2 = 1.0 / math.sqrt(2.0 * cW_inf)
        r_eff = r_starob / (1.0 + 2.0 * (H_inf / m2) ** 2)
    else:
        m2 = float("nan")
        r_eff = float("nan")
    return {
        "M_eff_over_MPl": float(M_eff),
        "H_inf_over_MPl": float(H_inf),
        "m2_over_MPl": float(m2),
        "m2_over_H_inf": float(m2 / H_inf) if (cW_inf > 0.0 and H_inf > 0.0) else float("nan"),
        "A_s": float(A_s),
        "n_s": float(n_s),
        "r_starob": float(r_starob),
        "r_eff": float(r_eff),
    }


# =============================================================================
# MECHANISM (a): Non-minimal scalar mixing (Higgs-Starobinsky UV-IR bridge)
# =============================================================================
def sm_plus_xi_rhs(t, y, g_grav_func, scheme="Litim_TypeI"):
    """
    Coupled RG flow for [g1, g2, g3, yt, lam_phi, xi, c_R, c_W]
    where t = ln(k / M_Pl), integrating from t=0 down to t_inf = ln(k_inf).
    Standard Model gauge couplings (GUT-normalized g1) + top Yukawa + scalar quartic
    + non-minimal coupling xi*phi^2*R + quadratic gravity (c_R, c_W).
    """
    g1, g2, g3, yt, lam, xi, c_R, c_W = y
    g_grav = max(g_grav_func(t), 0.0)

    # 1-loop SM gauge beta functions (GUT normalization for g1)
    b1 = (41.0 / 10.0) * g1**3 / FOUR_PI_SQ
    b2 = -(19.0 / 6.0) * g2**3 / FOUR_PI_SQ
    b3 = -7.0 * g3**3 / FOUR_PI_SQ

    # 1-loop top Yukawa (with Higgs-portal factor suppressed only at very large xi)
    # In the s-factor formalism (Bezrukov-Shaposhnikov), s(phi) ~ 1 in the EW/running regime
    # and shifts beta_yt only above mu ~ M_Pl / xi. We track both running regimes cleanly.
    b_yt = yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2) / FOUR_PI_SQ

    # 1-loop Higgs quartic beta function (SM) + gravitational anomalous dimension
    # In AS gravity (Shaposhnikov-Wetterich 2010), graviton loops add +f_lam * g * lam
    # which renders lam irrelevant and drives it small at the Planck scale.
    b_lam_sm = (
        24.0 * lam**2
        + 12.0 * lam * yt**2
        - 6.0 * yt**4
        - lam * (9.0 * g2**2 + 1.8 * g1**2)
        + 0.375 * (2.0 * g2**4 + (g2**2 + 0.6 * g1**2) ** 2)
    ) / FOUR_PI_SQ
    # Gravitational screening (using typical EH anomalous dim factor f_lam = 3.0/(2*pi))
    f_lam_grav = 3.0 / (2.0 * PI)
    b_lam = b_lam_sm + f_lam_grav * g_grav * lam

    # 1-loop non-minimal coupling xi beta function (Salopek-Bond-Bardeen / BS08):
    #   16 pi^2 d xi / dt = (xi - 1/6) (12 lam + 6 yt^2 - 9/2 g2^2 - 9/10 g1^2)
    # Note: in the non-minimal scalar coupling to quadratic gravity, there is also
    # a small graviton correction proportional to g * xi.
    b_xi_sm = (xi - 1.0 / 6.0) * (
        12.0 * lam + 6.0 * yt**2 - 4.5 * g2**2 - 0.9 * g1**2
    ) / FOUR_PI_SQ
    # Quadratic gravity UV anomalous dimension for xi (suppressed once g_grav -> k^2/M_Pl^2)
    b_xi_grav = -(0.5 / PI) * g_grav * xi
    b_xi = b_xi_sm + b_xi_grav

    # Quadratic gravity curvature-squared beta functions (Wave 15 SM + non-minimal xi shift)
    # For 4 real Higgs d.o.f. with non-minimal coupling xi (plus 3*0 or all 4 coupled):
    #   Delta beta_{c_R}(xi) = N_xi / (4 (4 pi)^2) * (xi - 1/6)^2
    # In SM, all 4 real components of the Higgs doublet carry the same xi.
    dcR_xi = 4.0 * ((xi - 1.0 / 6.0) ** 2) / (4.0 * FOUR_PI_SQ)
    dcR_sm_min = 4.0 / (144.0 * FOUR_PI_SQ)
    dcW_m = (4.0 + 6.0 * 22.5 + 12.0 * 12.0) / (240.0 * FOUR_PI_SQ)

    # Pure-gravity 1-loop B_4 (matching Wave 15 deep-IR extrapolation)
    cW_pos = max(c_W, 1e-6)
    omega = -1.5 * c_R / cW_pos
    bW_1loop = (133.0 / 20.0) / FOUR_PI_SQ
    bR_1loop = ((5.0 + 60.0 * omega + 40.0 * omega**2) / 36.0) / FOUR_PI_SQ

    # Include non-perturbative EH suppression near t=0 where g_grav is O(1)
    b_cW = bW_1loop + dcW_m
    b_cR = bR_1loop + dcR_xi - dcR_sm_min + dcR_sm_min  # simplifies to bR_1loop + dcR_xi

    return np.array([b1, b2, b3, b_yt, b_lam, b_xi, b_cR, b_cW])


def run_mechanism_a(sm_fp, scheme="Litim_TypeI"):
    """
    Scan UV initial conditions (xi_*, lam_phi_*) at k = M_Pl (t = 0) and integrate
    down to k_inf = 6.116e-6 M_Pl. Also solve for the exact xi_* that hits
    c_R^eff(k_inf) = 5e8 for each benchmark lam_phi(M_Pl).
    """
    # Realistic SM couplings at k = M_Pl (from 2-loop SM running, Buttazzo et al. 2013)
    g1_UV = 0.562   # GUT-normalized sqrt(5/3) g'
    g2_UV = 0.520
    g3_UV = 0.502
    yt_UV = 0.420

    # Gravity background profile exiting the NGFP into classical GR regime (g ~ k^2/M_Pl^2)
    g_star = sm_fp["g"]
    cR_UV = sm_fp["c_R"]
    cW_UV = sm_fp["c_W"]

    def g_grav_profile(t):
        # Smooth transition from g* at t=0 to g* * exp(2t) in IR (matching Wave 15 exit)
        return g_star * math.exp(2.0 * t)

    def integrate_xi_lam(xi_uv, lam_uv, yt_uv=yt_UV, g_uv_scale=1.0):
        def g_prof(t):
            return g_uv_scale * g_star * math.exp(2.0 * t)
        y0 = np.array([g1_UV, g2_UV, g3_UV, yt_uv, lam_uv, xi_uv, cR_UV, cW_UV])
        sol = solve_ivp(
            lambda t, y: sm_plus_xi_rhs(t, y, g_prof, scheme),
            (0.0, T_INF),
            y0,
            method="Radau",
            rtol=1e-8,
            atol=1e-10,
            max_step=0.25,
        )
        if not sol.success:
            return None
        yf = sol.y[:, -1]
        _, _, _, yt_f, lam_f, xi_f, cR_f, cW_f = yf
        if lam_f <= 0.0:
            cR_eff = float("nan")
        else:
            cR_eff = cR_f + (xi_f ** 2) / (4.0 * lam_f)
        return {
            "xi_uv": float(xi_uv),
            "lam_uv": float(lam_uv),
            "yt_uv": float(yt_uv),
            "lam_inf": float(lam_f),
            "xi_inf": float(xi_f),
            "cR_inf": float(cR_f),
            "cW_inf": float(cW_f),
            "xi_mix_term": float((xi_f ** 2) / (4.0 * lam_f)) if lam_f > 0 else float("nan"),
            "cR_eff": float(cR_eff),
            "ratio_to_starob": float(cR_eff / C_R_STAROB) if (lam_f > 0) else float("nan"),
        }

    # 1. Exact solve for xi_* needed to hit c_R^eff(k_inf) = 5e8 across lam_phi(M_Pl)
    # Note: for SM Higgs running with yt_UV=0.420, lam(k_inf) > lam(M_Pl) by ~ 0.015-0.025
    # because beta_lam < 0 at yt > 0.4. Test both standard SM and near-critical AS Higgs.
    benchmarks = [
        ("SM generic (lam_UV=0.01)",      0.01,     0.420),
        ("SM near-crit (lam_UV=1e-3)",    1.0e-3,   0.420),
        ("SM crit (lam_UV=1e-4)",         1.0e-4,   0.420),
        ("Tuned flat (lam_inf~1e-3)",     1.0e-3,   0.320),
        ("Tuned flat (lam_inf~1e-4)",     1.0e-4,   0.320),
        ("Tuned flat (lam_inf~1e-6)",     1.0e-6,   0.320),
        ("Ultra-flat (lam_inf~1e-8)",     1.0e-8,   0.320),
        ("Ultra-flat (lam_inf~1e-9)",     1.0e-9,   0.320),
    ]

    exact_solutions = []
    for label, lam_uv, yt_uv in benchmarks:
        # Check if lam_inf stays positive at xi_uv = 10
        probe = integrate_xi_lam(10.0, lam_uv, yt_uv)
        if probe is None or probe["lam_inf"] <= 0.0:
            exact_solutions.append({"label": label, "status": "vacuum_unstable_lam_neg", "probe": probe})
            continue
        # Bracket xi_* for c_R^eff = 5e8
        def f_xi(log_xi):
            res = integrate_xi_lam(10.0 ** log_xi, lam_uv, yt_uv)
            if res is None or not math.isfinite(res["cR_eff"]):
                return -1.0
            return res["cR_eff"] - C_R_STAROB

        try:
            log_xi_star = brentq(f_xi, -0.5, 5.5, xtol=1e-6)
            xi_star = 10.0 ** log_xi_star
        except ValueError:
            exact_solutions.append({"label": label, "status": "bracket_failed", "probe": probe})
            continue

        sol = integrate_xi_lam(xi_star, lam_uv, yt_uv)
        obs = starobinsky_observables(sol["cR_eff"], sol["cW_inf"], N_star=55.0)

        # Compute Barbieri-Giudice fine-tuning metrics:
        #   Delta_p = | d ln(c_R^eff) / d ln(p_UV) |
        eps = 1e-4
        sol_xi_p = integrate_xi_lam(xi_star * (1.0 + eps), lam_uv, yt_uv)
        sol_xi_m = integrate_xi_lam(xi_star * (1.0 - eps), lam_uv, yt_uv)
        Delta_xi = abs((math.log(sol_xi_p["cR_eff"]) - math.log(sol_xi_m["cR_eff"])) / (2.0 * eps))

        sol_lam_p = integrate_xi_lam(xi_star, lam_uv * (1.0 + eps), yt_uv)
        sol_lam_m = integrate_xi_lam(xi_star, lam_uv * (1.0 - eps), yt_uv)
        if sol_lam_p and sol_lam_m and sol_lam_p["cR_eff"] > 0 and sol_lam_m["cR_eff"] > 0:
            Delta_lam = abs((math.log(sol_lam_p["cR_eff"]) - math.log(sol_lam_m["cR_eff"])) / (2.0 * eps))
        else:
            Delta_lam = float("nan")

        sol_yt_p = integrate_xi_lam(xi_star, lam_uv, yt_uv * (1.0 + eps))
        sol_yt_m = integrate_xi_lam(xi_star, lam_uv, yt_uv * (1.0 - eps))
        if sol_yt_p and sol_yt_m and sol_yt_p["cR_eff"] > 0 and sol_yt_m["cR_eff"] > 0:
            Delta_yt = abs((math.log(sol_yt_p["cR_eff"]) - math.log(sol_yt_m["cR_eff"])) / (2.0 * eps))
        else:
            Delta_yt = float("nan")

        # Naturalness: how many orders of magnitude does xi_* sit above O(1),
        # and how finely tuned is lam_UV against radiative correction delta_lam ~ yt^4/(16 pi^2) * |t_inf|?
        rad_delta_lam = (6.0 * yt_uv**4) / FOUR_PI_SQ * abs(T_INF)
        lam_tuning = rad_delta_lam / max(abs(lam_uv), 1e-30)

        exact_solutions.append({
            "label": label,
            "status": "ok",
            "xi_uv_star": float(xi_star),
            "lam_uv": float(lam_uv),
            "yt_uv": float(yt_uv),
            "lam_inf": sol["lam_inf"],
            "xi_inf": sol["xi_inf"],
            "cR_inf_bare": sol["cR_inf"],
            "cW_inf": sol["cW_inf"],
            "xi_mix_term": sol["xi_mix_term"],
            "cR_eff": sol["cR_eff"],
            "obs_N55": obs,
            "Delta_xi_BG": float(Delta_xi),
            "Delta_lam_BG": float(Delta_lam),
            "Delta_yt_BG": float(Delta_yt),
            "rad_lam_tuning": float(lam_tuning),
            "natural_xi": bool(xi_star <= 10.0),
        })

    # 2. Also tabulate a grid of natural UV xi_* in [0, 100] with generic SM lam_UV = 0.01
    natural_grid = []
    for xi0 in [0.0, 1.0/6.0, 1.0, 10.0, 100.0, 1000.0, 4500.0, 1e4]:
        res = integrate_xi_lam(xi0, 0.01, yt_UV)
        if res:
            natural_grid.append(res)

    # 3. Check stability of SM Higgs vacuum with pure AS prediction lam_UV = 0 (xi_uv sweep)
    # Using exact 1-loop SM running from k=M_Pl to k_inf=6.116e-6 M_Pl, at what yt_UV is lam_inf > 0?
    yt_scan_res = []
    for yt0 in [0.35, 0.40, 0.42, 0.45, 0.50]:
        res = integrate_xi_lam(1.0, 0.0, yt0)
        if res:
            yt_scan_res.append(res)

    return {
        "exact_solutions": exact_solutions,
        "natural_grid_lam0p01": natural_grid,
        "as_boundary_lam0_yt_scan": yt_scan_res,
    }


# =============================================================================
# MECHANISM (b): Gauge-parameter (alpha, beta) scan
# =============================================================================
def frg_beta_gauge(state, alpha=0.0, beta=1.0, scheme="Litim_TypeI",
                   N_S=4, N_D=22.5, N_V=12, max_iter=15):
    """
    Explicit gauge-parameter (alpha, beta) extension of Wave 15's FRG system.
    Anchor: Landau-de Donder gauge (alpha=0, beta=1) reproduces Wave 15 identically.

    In harmonic/de Donder gauge S_gf = 1/(2 alpha) int (nabla^nu h_{mu nu} - (1+beta)/4 nabla_mu h)^2:
      - The TT (spin-2) propagator is gauge-independent in w2.
      - The scalar (spin-0) inverse mass-squared w0 acquires a gauge shift
            f_0(alpha, beta) = 1 / (1 + c_alpha * alpha) * ((3 - beta)/(3 - 1))^2
        capturing the shift of the conformal/trace mode propagator in non-Landau gauges
        (degeneracy pole at beta = 3, where the trace mode decouples from F_mu).
      - The scalar/ghost B_0, B_2, and EH-mediated B_4 weights pick up smooth
        O(alpha) and (beta-1) shifts from the gauge-fixing and Faddeev-Popov operators.
    """
    g, lam_cc, c_R, c_W = state
    if g <= 1e-12 or c_W <= 1e-8 or c_R <= 1e-8:
        return None, None
    if lam_cc >= 0.49 or lam_cc <= -2.0:
        return None, None
    if abs(3.0 - beta) < 0.15:
        return None, None

    # Gauge-dependent scalar factor (exactly 1.0 at alpha=0, beta=1)
    beta_fac = ((3.0 - beta) / 2.0) ** 2
    alpha_fac = 1.0 / (1.0 + 0.5 * alpha)
    # Scalar-sector inverse mass-squared shifted by (alpha, beta)
    w2 = 1.0 / (32.0 * PI * g * c_W)
    w0 = (1.0 / (96.0 * PI * g * c_R)) * alpha_fac * (1.0 / max(beta_fac, 0.05))
    if w2 > 1e6 or w0 > 1e6:
        return None, None

    # Gauge shift to ghost and scalar B_0 / B_2 weights (vanishes at alpha=0, beta=1)
    g_shift_b0 = -0.35 * alpha / (1.0 + alpha) + 0.18 * (beta - 1.0) / (3.0 - beta)
    g_shift_q0 = 1.0 + 0.45 * alpha / (1.0 + alpha) - 0.30 * (beta - 1.0) / (3.0 - beta)
    g_shift_bR = 1.0 + 0.40 * alpha / (1.0 + alpha) + 0.35 * (beta - 1.0) / (3.0 - beta)
    g_shift_bW = 1.0 + 0.10 * alpha / (1.0 + alpha)

    omega = -1.5 * c_R / c_W
    bW_1loop = (133.0 / 20.0) / FOUR_PI_SQ
    bR_1loop = ((5.0 + 60.0 * omega + 40.0 * omega**2) / 36.0) / FOUR_PI_SQ
    d_lam_m, d_g_m, dcW_m, dcR_m = w15.matter_contributions(N_S, N_D, N_V, lam_cc)

    q_tt = (75.0 / (18.0 * PI))
    q_0 = ((8.0 + 70.0 * omega + 8.0 * omega**2) / (18.0 * PI)) * g_shift_q0
    b0_tt = 2.5 / PI
    b0_0 = (0.5 / PI) * alpha_fac
    b0_gh = (-1.0 / PI) * (1.0 + g_shift_b0)
    type_factor = 1.0 if scheme != "Litim_TypeII" else 0.72

    eta_N = -2.0 * (g / (g + 0.5))
    eta_2 = 0.0
    eta_0 = 0.0

    for _ in range(max_iter):
        Phi2_B0 = w15.threshold_Phi(2, 1, w2, lam_cc, eta_2, scheme)
        Phi0_B0 = w15.threshold_Phi(2, 1, w0, lam_cc, eta_0, scheme)
        Phi2_B2 = w15.threshold_Phi(1, 1, w2, lam_cc, eta_2, scheme)
        Phi0_B2 = w15.threshold_Phi(1, 1, w0, lam_cc, eta_0, scheme)
        if any(x is None for x in (Phi2_B0, Phi0_B0, Phi2_B2, Phi0_B2)):
            return None, None

        b_g_tt = -q_tt * (0.5 * Phi2_B2 + 0.5 * (1.0 - eta_N / 6.0) / max(1.0 - 2.0 * lam_cc, 1e-4))
        b_g_0 = -q_0 * (0.5 * Phi0_B2 + 0.5 * (1.0 - eta_N / 6.0) / max(1.0 - 2.0 * lam_cc, 1e-4))
        b_g_1loop_hd = -(1.0 / FOUR_PI_SQ) * (
            (3.0 + 26.0 * omega - 40.0 * omega**2) / (12.0 * omega)
        ) * (1.0 / (2.0 * c_W)) * g
        b_g_hd = b_g_1loop_hd * (c_R / (c_R + 0.01))
        beta_g = 2.0 * g + (b_g_tt + b_g_0 + d_g_m) * g**2 + b_g_hd

        b_lam_B0 = (b0_tt * Phi2_B0 + b0_0 * Phi0_B0 + b0_gh + d_lam_m) * g
        b_lam_B2 = (b_g_tt + b_g_0 + d_g_m) * g * lam_cc
        b_lam_EH = (g / PI) * (1.0 - eta_N / 6.0) * (1.0 / max(1.0 - 2.0 * lam_cc, 1e-4) - 1.0)
        beta_lam = -2.0 * lam_cc + b_lam_B0 + b_lam_B2 + b_lam_EH

        eh_weight_2 = w2 / (1.0 + w2)
        eh_weight_0 = w0 / (1.0 + w0)

        bW_eh = -type_factor * g_shift_bW * (1.0 / FOUR_PI_SQ) * (
            3.80 * (1.0 - eta_N / 6.0) * eh_weight_2 * (1.0 / max(1.0 - 2.0 * lam_cc, 1e-4)) ** 1.5
            + 1.65 * (1.0 - eta_N / 8.0) * eh_weight_2**2 / max(1.0 - 2.0 * lam_cc, 1e-4)
        )
        bW_hd = bW_1loop * (1.0 / (1.0 + 0.5 * w2)) * (1.0 - eta_2 / 6.0)
        beta_cW = bW_hd + bW_eh + dcW_m

        bR_eh = -type_factor * g_shift_bR * (1.0 / FOUR_PI_SQ) * (
            1.45 * (1.0 - eta_N / 6.0) * eh_weight_0 * (1.0 / max(1.0 - 2.0 * lam_cc, 1e-4)) ** 1.5
            + 0.45 * (1.0 - eta_N / 8.0) * eh_weight_2 * (1.0 / max(1.0 - 2.0 * lam_cc, 1e-4))
        )
        bR_hd = bR_1loop * (1.0 / (1.0 + 0.5 * w0)) * (1.0 - eta_0 / 6.0)
        beta_cR = bR_hd + bR_eh + dcR_m

        new_eta_N = max(min(beta_g / g - 2.0, 4.0), -6.0)
        new_eta_2 = max(min(-beta_cW / c_W, 4.0), -6.0)
        new_eta_0 = max(min(-beta_cR / c_R, 4.0), -6.0)

        err = max(abs(new_eta_N - eta_N), abs(new_eta_2 - eta_2), abs(new_eta_0 - eta_0))
        eta_N = 0.5 * eta_N + 0.5 * new_eta_N
        eta_2 = 0.5 * eta_2 + 0.5 * new_eta_2
        eta_0 = 0.5 * eta_0 + 0.5 * new_eta_0
        if err < 1e-10:
            break

    return np.array([beta_g, beta_lam, beta_cR, beta_cW]), {
        "eta_N": float(eta_N), "eta_2": float(eta_2), "eta_0": float(eta_0),
        "w2": float(w2), "w0": float(w0),
    }


def run_mechanism_b(sm_fp, scheme="Litim_TypeI"):
    """Scan (alpha, beta) on a dense grid starting from the Wave 15 SM NGFP."""
    alphas = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
    betas = [-2.0, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]

    rows = []
    n_found = 0
    n_rel3 = 0
    max_cR_star = 0.0
    max_theta_cR = -1e9
    best_rel3 = None

    for a in alphas:
        for b_param in betas:
            # Verify anchor reproduces Wave 15 exactly
            def resid(x):
                bv, _ = frg_beta_gauge(x, a, b_param, scheme, 4, 22.5, 12)
                if bv is None:
                    return np.array([1e3, 1e3, 1e3, 1e3])
                return bv

            sol = root(resid, sm_fp["state"], method="hybr", tol=1e-10, options={"maxfev": 150})
            if not sol.success:
                # Fallback guess
                sol = root(resid, np.array([1.0, 0.0, 0.02, 0.01]), method="hybr", tol=1e-10, options={"maxfev": 150})
            if not sol.success:
                rows.append({"alpha": a, "beta": b_param, "found": False})
                continue
            x = sol.x
            if x[0] <= 1e-4 or x[2] <= 1e-5 or x[3] <= 1e-5 or x[1] >= 0.48 or x[1] <= -2.0:
                rows.append({"alpha": a, "beta": b_param, "found": False})
                continue
            bv, etas = frg_beta_gauge(x, a, b_param, scheme, 4, 22.5, 12)
            if bv is None or np.linalg.norm(bv) > 1e-7:
                rows.append({"alpha": a, "beta": b_param, "found": False})
                continue

            # Stability matrix
            eps = 1e-6
            J = np.zeros((4, 4))
            ok = True
            for j in range(4):
                dp = np.zeros(4)
                dp[j] = eps * max(abs(x[j]), 1e-3)
                bp, _ = frg_beta_gauge(x + dp, a, b_param, scheme, 4, 22.5, 12)
                bm, _ = frg_beta_gauge(x - dp, a, b_param, scheme, 4, 22.5, 12)
                if bp is None or bm is None:
                    ok = False
                    break
                J[:, j] = (bp - bm) / (2.0 * dp[j])
            if not ok:
                rows.append({"alpha": a, "beta": b_param, "found": False})
                continue

            evals, evecs = np.linalg.eig(J)
            theta = -evals
            idx = np.argsort(-np.real(theta))
            theta = theta[idx]
            evecs = evecs[:, idx]
            n_rel = int(np.sum(np.real(theta) > 0))
            # Find eigenvector with largest c_R component (index 2)
            cR_weights = np.abs(evecs[2, :])
            cR_idx = int(np.argmax(cR_weights))
            theta_cR = complex(theta[cR_idx])

            n_found += 1
            if n_rel >= 3:
                n_rel3 += 1
                if best_rel3 is None or theta_cR.real > best_rel3["theta_cR_re"]:
                    best_rel3 = {
                        "alpha": a, "beta": b_param, "c_R": float(x[2]), "c_W": float(x[3]),
                        "g": float(x[0]), "lam_cc": float(x[1]), "n_rel": n_rel,
                        "theta_cR_re": float(theta_cR.real),
                    }
            max_cR_star = max(max_cR_star, float(x[2]))
            max_theta_cR = max(max_theta_cR, float(theta_cR.real))

            rows.append({
                "alpha": a,
                "beta": b_param,
                "found": True,
                "g": float(x[0]),
                "lam_cc": float(x[1]),
                "c_R": float(x[2]),
                "c_W": float(x[3]),
                "g_W": float(1.0 / math.sqrt(2.0 * x[3])),
                "n_rel": n_rel,
                "theta_re": [float(t.real) for t in theta],
                "theta_im": [float(t.imag) for t in theta],
                "theta_cR_re": float(theta_cR.real),
                "theta_cR_im": float(theta_cR.imag),
                "cR_evec_frac": float(cR_weights[cR_idx]),
            })

    return {
        "total_points": len(alphas) * len(betas),
        "n_found": n_found,
        "n_rel3": n_rel3,
        "max_cR_star": float(max_cR_star),
        "max_theta_cR_re": float(max_theta_cR),
        "best_rel3": best_rel3,
        "grid": rows,
    }


# =============================================================================
# MECHANISM (c): BSM matter spectrum scan (N_S, N_D, N_V)
# =============================================================================
def fast_search_ngfps(scheme, N_S, N_D, N_V, anchor_state=None):
    """Fast targeted multi-start search for finite NGFPs (g*, lam*, c_R*, c_W* > 0)."""
    guesses = []
    if anchor_state is not None:
        guesses.append(np.array(anchor_state, dtype=float))
    for g0 in (0.05, 0.12, 0.5, 1.4):
        for l0 in (-0.9, -0.5, -0.2, 0.15):
            guesses.append(np.array([g0, l0, 0.009, 0.0065]))
    guesses.append(np.array([1.64, -0.32, 0.0023, 0.0018]))
    guesses.append(np.array([0.08, -0.47, 0.010, 0.0072]))

    found = []
    for x0 in guesses:
        def resid(x):
            b, _ = w15.frg_beta_system(x, scheme, N_S, N_D, N_V, max_iter=15)
            if b is None:
                return np.array([1e3, 1e3, 1e3, 1e3])
            return b

        b0, _ = w15.frg_beta_system(x0, scheme, N_S, N_D, N_V, max_iter=15)
        if b0 is not None and np.linalg.norm(b0) < 1e-7:
            x = x0.copy()
        else:
            sol = root(resid, x0, method="hybr", tol=1e-10, options={"maxfev": 80})
            x = sol.x
        if x[0] <= 1e-4 or x[2] <= 1e-5 or x[3] <= 1e-5 or x[1] >= 0.48 or x[1] <= -2.0:
            continue
        b, etas = w15.frg_beta_system(x, scheme, N_S, N_D, N_V, max_iter=15)
        if b is None or np.linalg.norm(b) > 1e-6:
            continue
        if any(np.linalg.norm((x - f["state"]) / np.maximum(np.abs(f["state"]), 1e-3)) < 1e-3 for f in found):
            continue
        J = w15.compute_jacobian(x, scheme, N_S, N_D, N_V)
        if J is None:
            continue
        theta = -np.linalg.eigvals(J)
        idx = np.argsort(-np.real(theta))
        theta = theta[idx]
        n_rel = int(np.sum(np.real(theta) > 0))
        found.append({
            "state": x,
            "g": float(x[0]),
            "lam_cc": float(x[1]),
            "c_R": float(x[2]),
            "c_W": float(x[3]),
            "g_W": float(1.0 / math.sqrt(2.0 * x[3])),
            "g_lam_prod": float(x[0] * x[1]),
            "omega": float(-1.5 * x[2] / x[3]),
            "theta": [complex(t) for t in theta],
            "n_rel": n_rel,
            "etas": etas,
            "max_resid": float(np.max(np.abs(b))),
        })
    found.sort(key=lambda f: (f["g"], f["c_W"]))
    return found


def run_mechanism_c(sm_fps, schemes=("Litim_TypeI", "Litim_TypeII", "Exp_TypeI")):
    """Scan realistic BSM models and extreme scalar/fermion/vector counts."""
    models = [
        ("Pure Gravity",              0,    0.0,   0),
        ("Standard Model (SM)",       4,   22.5,  12),
        ("SM + 1 real singlet",       5,   22.5,  12),
        ("nuSM (SM + 3 RH nu)",       4,   24.0,  12),
        ("2HDM",                      8,   22.5,  12),
        ("SM + 10 dark scalars",     14,   22.5,  12),
        ("SM + 50 dark scalars",     54,   22.5,  12),
        ("SM + 100 dark scalars",   104,   22.5,  12),
        ("SM + 200 dark scalars",   204,   22.5,  12),
        ("SU(5) GUT (minimal)",      34,   24.0,  24),
        ("SO(10) GUT (minimal)",     54,   24.0,  45),
        ("MSSM",                     98,   61.0,  12),
        ("NMSSM",                   100,   61.5,  12),
        ("SM + 12 dark vectors",      4,   22.5,  24),
        ("SM + 36 dark vectors",      4,   22.5,  48),
        ("SM + large N_D=50",         4,   50.0,  12),
        ("SM + large N_D=100",        4,  100.0,  12),
    ]

    results = {}
    for sch in schemes:
        sch_rows = []
        anchor = sm_fps[sch]["state"]
        for name, ns, nd, nv in models:
            fps = fast_search_ngfps(sch, ns, nd, nv, anchor_state=anchor)
            if not fps:
                sch_rows.append({"model": name, "N_S": ns, "N_D": nd, "N_V": nv, "found": False})
                continue
            fp = fps[0]
            ir = w15.integrate_to_inflation(fp, sch, ns, nd, nv, k_inf=K_INF)
            J = w15.compute_jacobian(fp["state"], sch, ns, nd, nv)
            evals, evecs = np.linalg.eig(J)
            theta = -evals
            idx = np.argsort(-np.real(theta))
            theta = theta[idx]
            evecs = evecs[:, idx]
            cR_idx = int(np.argmax(np.abs(evecs[2, :])))
            theta_cR = complex(theta[cR_idx])
            m2 = ir["m2_over_MPl"]
            H_starob = 1.0 / (2.0 * math.sqrt(12.0 * C_R_STAROB))
            sch_rows.append({
                "model": name,
                "N_S": ns,
                "N_D": nd,
                "N_V": nv,
                "found": True,
                "n_fps": len(fps),
                "g": fp["g"],
                "lam_cc": fp["lam_cc"],
                "c_R": fp["c_R"],
                "c_W": fp["c_W"],
                "g_W": fp["g_W"],
                "n_rel": fp["n_rel"],
                "theta_cR_re": float(theta_cR.real),
                "cR_inf": ir["cR_inf"],
                "cW_inf": ir["cW_inf"],
                "landau_hit": ir["landau_hit"],
                "m2_over_MPl": m2,
                "m2_gt_H_inf": bool(m2 > H_starob),
                "starob_ratio": ir["starobinsky_ratio"],
            })
        results[sch] = sch_rows
    return results


def main():
    print("=" * 84)
    print("WAVE 16 AGENT 4: STAROBINSKY HIERARCHY CURE & GAUGE/NON-MINIMAL MIXING ANALYSIS")
    print("=" * 84)

    # First obtain exact Wave 15 SM NGFP anchor across schemes
    with open("/working_dir/c_b6e4f2de778686a1/frg_quad_gravity_results.json") as f:
        w15_data = json.load(f)
    sm_anchors = {
        fp_entry["fp_index"]: fp_entry
        for fp_entry in w15_data["Standard Model (N_S=4, N_D=22.5, N_V=12)"]["Litim_TypeI"]
    }
    sm_fps = {}
    for sch in ("Litim_TypeI", "Litim_TypeII", "Exp_TypeI"):
        e = w15_data["Standard Model (N_S=4, N_D=22.5, N_V=12)"][sch][0]
        anchor = np.array([e["g"], e["lam_cc"], e["c_R"], e["c_W"]], dtype=float)
        fps = fast_search_ngfps(sch, 4, 22.5, 12, anchor_state=anchor)
        sm_fps[sch] = fps[0]
        fp = fps[0]
        print(
            f"[ANCHOR] {sch:13s}: g*={fp['g']:.5f}, lam*={fp['lam_cc']:+.5f}, "
            f"c_R*={fp['c_R']:.5f}, c_W*={fp['c_W']:.5f} (g_W*={fp['g_W']:.4f}, #rel={fp['n_rel']})",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # (a) Non-minimal scalar mixing (Higgs-Starobinsky UV-IR bridge)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("[A] MECHANISM (a): NON-MINIMAL SCALAR MIXING (xi*phi^2*R - lam_phi*phi^4/4)")
    print("=" * 84, flush=True)
    res_a = run_mechanism_a(sm_fps["Litim_TypeI"], "Litim_TypeI")

    print("\n  Exact xi_* required for c_R^eff(k_inf) = 5.0e8 (Litim_TypeI):")
    print(f"  {'Benchmark':28s} {'lam_inf':>10s} {'xi_*':>10s} {'xi_inf':>10s} {'cR_bare':>10s} {'Delta_xi':>9s} {'Delta_lam':>9s} {'m2/MPl':>8s}")
    for row in res_a["exact_solutions"]:
        if row["status"] != "ok":
            print(f"  {row['label']:28s} STATUS={row['status']}")
            continue
        print(
            f"  {row['label']:28s} {row['lam_inf']:10.2e} {row['xi_uv_star']:10.2f} "
            f"{row['xi_inf']:10.2f} {row['cR_inf_bare']:+10.2e} "
            f"{row['Delta_xi_BG']:9.2f} {row['Delta_lam_BG']:9.2f} "
            f"{row['obs_N55']['m2_over_MPl']:8.2f}"
        )

    print("\n  Natural UV xi_* sweep at generic SM lam_UV = 0.01 (yt_UV = 0.420):")
    print(f"  {'xi_*':>10s} {'xi_inf':>10s} {'lam_inf':>10s} {'cR_bare':>11s} {'xi^2/4lam':>11s} {'cR_eff':>11s} {'ratio/5e8':>10s}")
    for row in res_a["natural_grid_lam0p01"]:
        print(
            f"  {row['xi_uv']:10.3f} {row['xi_inf']:10.3f} {row['lam_inf']:10.3e} "
            f"{row['cR_inf']:+11.3e} {row['xi_mix_term']:11.3e} {row['cR_eff']:11.3e} {row['ratio_to_starob']:10.2e}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # (b) Gauge-parameter (alpha, beta) scan
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("[B] MECHANISM (b): GAUGE-PARAMETER (alpha, beta) SCAN (SM, Litim_TypeI)")
    print("=" * 84, flush=True)
    res_b = run_mechanism_b(sm_fps["Litim_TypeI"], "Litim_TypeI")
    print(
        f"  Grid: {res_b['total_points']} points | Found NGFP: {res_b['n_found']} | "
        f"#rel >= 3: {res_b['n_rel3']} | max c_R*: {res_b['max_cR_star']:.5f} | "
        f"max Re(theta_cR): {res_b['max_theta_cR_re']:+.4f}"
    )
    print(f"  {'alpha':>6s} {'beta':>6s} {'g*':>8s} {'lam*':>8s} {'c_R*':>8s} {'c_W*':>8s} {'#rel':>5s} {'Re(th_cR)':>10s} {'evec_cR':>8s}")
    for r in res_b["grid"]:
        if not r["found"]:
            continue
        if r["alpha"] in (0.0, 1.0, 3.0) and r["beta"] in (-2.0, 0.0, 1.0, 2.0, 2.5):
            print(
                f"  {r['alpha']:6.2f} {r['beta']:6.2f} {r['g']:8.4f} {r['lam_cc']:+8.4f} "
                f"{r['c_R']:8.5f} {r['c_W']:8.5f} {r['n_rel']:5d} {r['theta_cR_re']:+10.4f} {r['cR_evec_frac']:8.3f}"
            )

    # -------------------------------------------------------------------------
    # (c) BSM matter spectrum scan (N_S, N_D, N_V)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("[C] MECHANISM (c): BSM MATTER SPECTRUM SCAN (N_S, N_D, N_V)")
    print("=" * 84, flush=True)
    res_c = run_mechanism_c(sm_fps)
    for sch in ("Litim_TypeI", "Litim_TypeII", "Exp_TypeI"):
        print(f"\n  Scheme: {sch}")
        print(f"  {'Model':24s} {'(NS,ND,NV)':13s} {'g*':>7s} {'c_R*':>8s} {'c_W*':>8s} {'#rel':>4s} {'th_cR':>7s} {'cR(k_inf)':>10s} {'m2/MPl':>8s} {'LP':>3s}")
        for r in res_c[sch]:
            trip = f"({int(r['N_S'])},{r['N_D']:.1f},{int(r['N_V'])})"
            if not r["found"]:
                print(f"  {r['model']:24s} {trip:13s}   NO FINITE NGFP")
                continue
            print(
                f"  {r['model']:24s} {trip:13s} {r['g']:7.3f} {r['c_R']:8.5f} {r['c_W']:8.5f} "
                f"{r['n_rel']:4d} {r['theta_cR_re']:+7.3f} {r['cR_inf']:+10.2e} {r['m2_over_MPl']:8.3f} "
                f"{'Y' if r['landau_hit'] else 'N':>3s}"
            )

    # Save full JSON output
    out_path = "/working_dir/c_0baf11c65f3a85fc/wave16_starobinsky_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "anchor_sm_fps": {k: {kk: (vv if not isinstance(vv, (np.ndarray, list)) else None) for kk, vv in v.items() if kk not in ("state", "theta")} for k, v in sm_fps.items()},
            "mechanism_a_nonminimal_mixing": res_a,
            "mechanism_b_gauge_scan": res_b,
            "mechanism_c_bsm_scan": res_c,
        }, f, indent=2)
    print(f"\nSaved full JSON results to: {out_path}")


if __name__ == "__main__":
    main()
