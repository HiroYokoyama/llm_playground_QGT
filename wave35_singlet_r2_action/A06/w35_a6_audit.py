#!/usr/bin/env python3
"""
Wave 35 Track A6: Exact 4D S-Matrix Positivity, CEMZ Causality & Swampland
Species-Scale Audit of the Single Action S_W35.

Conventions:
  - Signature: (-, +, +, +)
  - Reduced Planck mass: M_P = 2.435e18 GeV
  - Jordan-frame action:
      S_W35 = int d^4x sqrt(-g) [ (M_P^2 / 2) R + (alpha / 2) R^2
                                  - (1/2) xi_phi phi^2 R - xi_H |H|^2 R
                                  - (1/2) (partial phi)^2 - |D H|^2 - V(H, phi) + L_SM ]
    Note: With (alpha/2) R^2, the scalaron mass is M_s = M_P / sqrt(6 alpha).
    (We also report the factor-of-2 mapping to alpha_alt R^2 where M_s = M_P / sqrt(12 alpha_alt).)
  - Conformal coupling in (-,+,+,+) with - (1/2) xi phi^2 R is xi = +1/6.
"""

import csv
import json
import math
import numpy as np
from scipy import integrate, optimize

# ---------------------------------------------------------------------------
# Physical constants & W35/W34 reference inputs
# ---------------------------------------------------------------------------
M_P = 2.435e18          # Reduced Planck mass [GeV]
A_S_OBS = 2.10e-9       # Planck/P-ACT-LB scalar amplitude
N_STAR_LIST = [50, 55, 60]

# Standard Model + 1 real singlet scalar field content (for 1-loop heat kernel a_2, a_3)
N_S = 5                 # 4 real Higgs d.o.f. + 1 real singlet phi
N_F_WEYL = 45           # 3 generations * (6*2 quark + 2 lepton + 1 e_R) = 45 Weyl fermions
N_F_DIRAC = N_F_WEYL / 2.0
N_V = 12                # 8 gluons + 3 W + 1 B

# ---------------------------------------------------------------------------
# Part 1: Starobinsky / R^2-phi Inflation Background & Exact Field Excursion
# ---------------------------------------------------------------------------
def slow_roll_params(x):
    """Given x = exp(sqrt(2/3) * sigma / M_P), return (epsilon_V, eta_V) for Starobinsky valley."""
    xm1 = x - 1.0
    eps = (4.0 / 3.0) / (xm1 ** 2)
    eta = -(4.0 / 3.0) * (x - 2.0) / (xm1 ** 2)
    return eps, eta

def efolds_from_x(x, x_end):
    """Exact analytical N(x) = int_{sigma_end}^{sigma} (V / (M_P^2 V')) dsigma."""
    return 0.75 * (x - x_end - math.log(x / x_end))

def solve_inflation_bg(N_star):
    """Solve for x_end (epsilon=1) and x_star (N=N_star), plus observables & alpha_eff."""
    # epsilon = 1 => 4/3 = (x_end - 1)^2 => x_end = 1 + 2/sqrt(3)
    x_end = 1.0 + 2.0 / math.sqrt(3.0)
    sigma_end = math.sqrt(1.5) * math.log(x_end)

    sol = optimize.brentq(lambda x: efolds_from_x(x, x_end) - N_star, x_end + 1.0, 200.0)
    x_star = sol
    sigma_star = math.sqrt(1.5) * math.log(x_star)

    eps_star, eta_star = slow_roll_params(x_star)
    n_s = 1.0 - 6.0 * eps_star + 2.0 * eta_star
    r = 16.0 * eps_star

    # A_s = V_* / (24 pi^2 M_P^4 eps_*)
    # V_* / M_P^4 = (1 / (8 alpha_eff)) * (1 - 1/x_star)^2
    V_star_over_MP4 = 24.0 * math.pi**2 * A_S_OBS * eps_star
    V_star_quarter = M_P * (V_star_over_MP4 ** 0.25)
    H_star = M_P * math.sqrt(V_star_over_MP4 / 3.0)
    alpha_eff = ((1.0 - 1.0 / x_star) ** 2) / (8.0 * V_star_over_MP4)
    M_s_eff = M_P / math.sqrt(6.0 * alpha_eff)

    return {
        "N_star": N_star,
        "x_end": x_end,
        "sigma_end_MP": sigma_end,
        "x_star": x_star,
        "sigma_star_MP": sigma_star,
        "delta_sigma_end_to_star_MP": sigma_star - sigma_end,
        "delta_sigma_0_to_star_MP": sigma_star,
        "eps_star": eps_star,
        "eta_star": eta_star,
        "n_s": n_s,
        "r": r,
        "V_star_over_MP4": V_star_over_MP4,
        "V_star_quarter_GeV": V_star_quarter,
        "H_star_GeV": H_star,
        "alpha_eff": alpha_eff,
        "M_s_eff_GeV": M_s_eff,
    }


def canonical_path_length_2field(x_low, x_high, alpha, xi, lam_phi):
    """
    Exact 2-field canonical geodesic/valley path length Delta s / M_P:
      ds^2 = dsigma^2 + exp(-sqrt(2/3) sigma / M_P) dphi^2
    Along the valley:
      (phi/M_P)^2 = c_v * (x - 1),   where c_v = xi / (xi^2 + 2 * alpha * lam_phi),
      x = exp(sqrt(2/3) sigma / M_P),
      dsigma / M_P = sqrt(3/2) dx / x,
      d(phi/M_P)/dx = sqrt(c_v) / (2 sqrt(x - 1)).
    So:
      (ds/dx)^2 / M_P^2 = 3/(2 x^2) + c_v / (4 x (x - 1)).
    Note: for x -> 1+, c_v/(4 x (x-1)) is integrable (like dx/sqrt(x-1)).
    """
    c_v = xi / (xi**2 + 2.0 * alpha * lam_phi)

    def integrand(x):
        return math.sqrt(1.5 / (x * x) + c_v / (4.0 * x * (x - 1.0)))

    val, err = integrate.quad(integrand, x_low, x_high, epsabs=1e-12, epsrel=1e-12, limit=200)
    return val, err, c_v


# ---------------------------------------------------------------------------
# Part 2: Exact Low-Energy IR EFT Wilson Coefficients & Positivity/Causality
# ---------------------------------------------------------------------------
def compute_wilson_coefficients(alpha, xi, m_loop_GeV, mu_GeV, M_s_GeV):
    """
    Compute exact tree-level and 1-loop IR EFT Wilson coefficients after
    integrating out the scalaron (M_s) and SM + singlet matter (mass ~ m_loop_GeV).

    IR effective action (dimension-4 and higher-derivative terms):
      S_eff = int d^4x sqrt(-g) [
          (M_P^2 / 2) R
        + c_{R^2} R^2
        + c_{C^2} C_{munurhosigma}^2
        + c_2 (partial phi)^4
        + c_3 R^3  (scalar curvature cubed, redundant on-shell)
        + alpha_3 (M_P^2 / 2) R_{munu}^{rhosigma} R_{rhosigma}^{alphabeta} R_{alphabeta}^{munu}
        + g_2^+ (R_{munurhosigma} R^{munurhosigma})^2 + g_2^- (R_{munurhosigma} R~^{munurhosigma})^2
      ]
    """
    # 1) c_{R^2}
    # Tree level from (alpha/2) R^2
    c_R2_tree = 0.5 * alpha
    c_R2_tree_alt = alpha  # if action written as alpha R^2

    # 1-loop beta-function coefficient for R^2 (Birrell-Davies / Avramidi / Codello et al.):
    # For a single real scalar with curvature coupling -1/2 xi phi^2 R:
    #   b_{R^2}^{(s)} = (1/2) * (xi - 1/6)^2
    # Fermions & gauge bosons are classically conformal in 4D => zero R^2 beta contribution at 1-loop!
    #   (4 real Higgs d.o.f. with xi_H ~ 0 contribute 4 * (1/2) * (1/6)^2 = 1/18;
    #    1 real singlet phi contributes (1/2) * (xi - 1/6)^2.)
    b_R2_Higgs = 4.0 * 0.5 * (0.0 - 1.0 / 6.0) ** 2
    b_R2_phi = 1.0 * 0.5 * (xi - 1.0 / 6.0) ** 2
    log_ratio = math.log(max(M_s_GeV / max(mu_GeV, 1.0), 1.0))
    c_R2_1loop = (b_R2_Higgs + b_R2_phi) / (16.0 * math.pi**2) * log_ratio

    # 2) c_{C^2} (Weyl-squared)
    c_C2_tree = 0.0  # EXACTLY ZERO in S_W35!
    # 1-loop heat kernel a_2 coefficient for C^2 (negative sign in Euclidean log-running convention
    # corresponds to asymptotic freedom of Weyl^2; magnitude c_W = (1/120) N_s + (1/20) N_f_D + (1/10) N_v)
    c_W_SM_plus_phi = N_S / 120.0 + N_F_DIRAC / 20.0 + N_V / 10.0
    c_C2_1loop_mag = (c_W_SM_plus_phi / (16.0 * math.pi**2)) * log_ratio
    # Effective spin-2 Weyl ghost mass if one naively trusted the 1-loop log at high E:
    # M_ghost = M_P / sqrt(2 * c_C2_1loop_mag)
    M_ghost_1loop_GeV = M_P / math.sqrt(max(2.0 * c_C2_1loop_mag, 1e-30))

    # 3) c_2 for (partial phi)^4 [units: GeV^-4]
    # Exact tree-level result from integrating out the scalaron (trace of EOM):
    #   c_2^tree = alpha * (1 - 6 xi)^2 / (2 M_P^4) = (1 - 6 xi)^2 / (12 M_P^2 M_s^2)
    c2_tree_minimal = alpha / (2.0 * M_P**4)
    c2_tree_with_xi = alpha * ((1.0 - 6.0 * xi) ** 2) / (2.0 * M_P**4)
    c2_tree_dimless = c2_tree_with_xi * (M_P**2 * M_s_GeV**2)
    c2_minimal_dimless = c2_tree_minimal * (M_P**2 * M_s_GeV**2)  # exact = 1/12

    # Weakest gravitational positivity bound (Caron-Huot et al. 2021 / Alberte et al. 2020):
    #   c_2 >= - O(1) / (M_P^2 M_s^2)
    c2_grav_bound_neg = -1.0 / (M_P**2 * M_s_GeV**2)

    # 1-loop singlet/scalar contribution to c_2 (from integrating out a scalar of mass m_loop):
    # Note: quartic lambda_phi loop gives c_2^{1-loop} ~ + lambda_phi^2 / (480 pi^2 m_loop^4) > 0
    # Here we evaluate at m_loop = M_s for heavy modes and note the parametric form.
    lam_phi_ref = 0.05
    c2_1loop_at_Ms = (lam_phi_ref**2) / (480.0 * math.pi**2 * M_s_GeV**4)

    # 4) Pure-gravity R^3: c_3 and alpha_3
    c3_tree = 0.0
    alpha3_tree = 0.0
    # 1-loop Riemann^3 coefficient (in (M_P^2/2) * alpha_3 * R_{munu}^{rhosigma} R_{rhosigma}^{alphabeta} R_{alphabeta}^{munu}):
    # From Gilkey/Avramidi/Goon-Hinterbichler-Joyce-Trodden 2016:
    #   alpha_3^{1-loop} = (N_s - 2 N_f_D + 2 N_v) / (7560 * 16 pi^2 * m^2 * (M_P^2 / 2))
    # Dimensionless combination alpha_3 * M_s^4:
    eff_dof_R3 = N_S - 2.0 * N_F_DIRAC + 2.0 * N_V
    alpha3_1loop_GeV_m4 = (2.0 * eff_dof_R3) / (7560.0 * 16.0 * math.pi**2 * m_loop_GeV**2 * M_P**2)
    alpha3_1loop_dimless_Ms = alpha3_1loop_GeV_m4 * (M_s_GeV**4)

    # 5) Pure-gravity R^4: g_2^+, g_2^- (4-graviton EFT amplitude coefficients)
    g2_plus_tree = 0.0
    g2_minus_tree = 0.0
    # Parametric 1-loop scalar/SM contribution at scale m_loop (Bern et al. 2021 / Caron-Huot et al. 2022):
    # For a real scalar of mass m, g_2^+ = (1/2) * (something > 0) / (16 pi^2 m^4 M_P^4)
    # Using the exact partial-wave/box-integral scaling from Bern et al. (2021):
    #   g_2^+ ~ (N_s + 2 N_f_D + 4 N_v) / (240 * 16 pi^2 * m^4 * M_P^4) > 0
    #   |g_2^-| <= g_2^+
    g2_plus_1loop_GeV_m8 = (N_S + 2.0 * N_F_DIRAC + 4.0 * N_V) / (240.0 * 16.0 * math.pi**2 * m_loop_GeV**4 * M_P**4)
    g2_plus_dimless_Ms = g2_plus_1loop_GeV_m8 * (M_s_GeV**4 * M_P**4)

    # 6) CEMZ Shapiro time-delay causality check at impact parameter b = 1 / M_s (minimum EFT b)
    # Delta t_R3 / t_GR ~ |alpha_3| / b^4 * (M_s b)^2 (for E ~ M_s) -> |alpha_3| * M_s^4 at b = 1/M_s
    shapiro_ratio_tree = abs(alpha3_tree) * (M_s_GeV**4)
    shapiro_ratio_1loop_at_b_inv_Ms = abs(alpha3_1loop_dimless_Ms)

    return {
        "c_R2_tree_in_half_alpha": c_R2_tree,
        "c_R2_tree_alt_alpha": c_R2_tree_alt,
        "c_R2_1loop_log": c_R2_1loop,
        "b_R2_Higgs": b_R2_Higgs,
        "b_R2_phi": b_R2_phi,
        "c_C2_tree": c_C2_tree,
        "c_W_SM_plus_phi": c_W_SM_plus_phi,
        "c_C2_1loop_mag": c_C2_1loop_mag,
        "M_ghost_1loop_GeV": M_ghost_1loop_GeV,
        "M_ghost_over_MP": M_ghost_1loop_GeV / M_P,
        "c2_tree_minimal_GeV_m4": c2_tree_minimal,
        "c2_tree_with_xi_GeV_m4": c2_tree_with_xi,
        "c2_minimal_times_MP2_Ms2": c2_minimal_dimless,
        "c2_with_xi_times_MP2_Ms2": c2_tree_dimless,
        "c2_grav_bound_neg_GeV_m4": c2_grav_bound_neg,
        "c2_1loop_at_Ms_GeV_m4": c2_1loop_at_Ms,
        "c3_tree": c3_tree,
        "alpha3_tree": alpha3_tree,
        "eff_dof_R3": eff_dof_R3,
        "alpha3_1loop_GeV_m4": alpha3_1loop_GeV_m4,
        "alpha3_1loop_times_Ms4": alpha3_1loop_dimless_Ms,
        "g2_plus_tree": g2_plus_tree,
        "g2_minus_tree": g2_minus_tree,
        "g2_plus_1loop_GeV_m8": g2_plus_1loop_GeV_m8,
        "g2_plus_dimless_Ms": g2_plus_dimless_Ms,
        "shapiro_ratio_tree": shapiro_ratio_tree,
        "shapiro_ratio_1loop_at_b_inv_Ms": shapiro_ratio_1loop_at_b_inv_Ms,
    }


# ---------------------------------------------------------------------------
# Part 3: Swampland Species-Scale & Hierarchy Scan
# ---------------------------------------------------------------------------
def run_full_audit():
    bg_results = {N: solve_inflation_bg(N) for N in N_STAR_LIST}
    bg_55 = bg_results[55]

    # Grid across alpha/xi^2 in [1, 5], lambda_{H phi} in [0.30, 0.35]
    # Note: in S_W35, lambda_{H phi} fixes EW vacuum stability and induces a small
    # 1-loop running contribution to lambda_phi via the portal:
    #   beta_{lambda_phi} >= (1 / (16 pi^2)) * (2 * lambda_{H phi}^2)
    # Over log(M_P / v) ~ 37, delta lambda_phi ~ (2 * lambda_{H phi}^2 / (16 pi^2)) * 37 ~ 0.042 - 0.057.
    alpha_over_xi2_grid = [1.0, 2.0, 3.0, 4.0, 5.0]
    lam_Hphi_grid = [0.30, 0.325, 0.35]
    alpha_SDC_vals = [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(2.0)]

    # Use canonical UV cutoff estimate from W34 for R^2-phi (alpha/xi^2 >= 1 => Lambda_UV ~ M_P / sqrt(max(1, xi^2/alpha)) = M_P)
    # For explicit comparison, also track tree-level unitarity cutoff for phi-phi scattering: M_P / xi vs M_P (with R^2 unitarization).
    scan_rows = []
    for r_ax in alpha_over_xi2_grid:
        for lam_Hphi in lam_Hphi_grid:
            # Portal-induced minimal IR-to-UV quartic lambda_phi at inflation scale mu ~ M_s:
            # 1-loop RG: d(lambda_phi)/d(ln mu) = 2 lambda_{H phi}^2 / (16 pi^2) + ...
            ln_mu_v = math.log(bg_55["M_s_eff_GeV"] / 246.0)
            lam_phi_rg = (2.0 * lam_Hphi**2 / (16.0 * math.pi**2)) * ln_mu_v

            # Exact relation: alpha_eff = alpha + xi^2 / (2 * lam_phi_rg) = alpha * (1 + 1 / (2 * r_ax * lam_phi_rg))
            enhancement = 1.0 + 1.0 / (2.0 * r_ax * lam_phi_rg)
            alpha = bg_55["alpha_eff"] / enhancement
            xi = math.sqrt(alpha / r_ax)
            M_s = M_P / math.sqrt(6.0 * alpha)

            # Exact 2-field path lengths
            ds_end_star, err1, c_v = canonical_path_length_2field(
                bg_55["x_end"], bg_55["x_star"], alpha, xi, lam_phi_rg
            )
            ds_0_star, err2, _ = canonical_path_length_2field(
                1.0, bg_55["x_star"], alpha, xi, lam_phi_rg
            )

            # Species-scale cutoffs using Delta sigma from end->star (inflationary excursion)
            # AND also report the more conservative 0->star (total excursion from IR vacuum)
            Lsp_end_low = M_P * math.exp(-alpha_SDC_vals[0] * ds_end_star)   # alpha_SDC = 1/sqrt(6)
            Lsp_end_high = M_P * math.exp(-alpha_SDC_vals[1] * ds_end_star)  # alpha_SDC = 1/sqrt(2)
            Lsp_0_low = M_P * math.exp(-alpha_SDC_vals[0] * ds_0_star)
            Lsp_0_high = M_P * math.exp(-alpha_SDC_vals[1] * ds_0_star)

            # Scale hierarchy check: H_* < M_s < V_*^{1/4} < Lambda_UV <= Lambda_sp <= M_P
            H_s = bg_55["H_star_GeV"]
            V_q = bg_55["V_star_quarter_GeV"]
            # Since alpha/xi^2 >= 1, the R^2 term pushes the unitarity cutoff to Lambda_UV ~ M_P
            # (or conservatively Lambda_UV = min(M_P, Lsp)).
            Lambda_UV_naive = M_P / xi  # without R^2 unitarization (for reference only)
            Lambda_UV_R2 = M_P          # R^2-unitarized cutoff in S_W35

            hier_base = (H_s < M_s) and (M_s < V_q)
            hier_end_low = hier_base and (V_q < Lsp_end_low)
            hier_end_high = hier_base and (V_q < Lsp_end_high)
            hier_0_low = hier_base and (V_q < Lsp_0_low)
            hier_0_high = hier_base and (V_q < Lsp_0_high)
            # Strict Lambda_UV <= Lambda_sp check when Lambda_UV = M_P:
            # Because exp(-alpha_SDC * Delta sigma / M_P) < 1, Lambda_sp is strictly < M_P!
            uv_le_sp_end_high = (Lambda_UV_R2 <= Lsp_end_high)

            # Wilson coefficients at this point
            wc = compute_wilson_coefficients(
                alpha=alpha, xi=xi, m_loop_GeV=M_s, mu_GeV=246.0, M_s_GeV=M_s
            )

            scan_rows.append({
                "alpha_over_xi2": r_ax,
                "lambda_Hphi": lam_Hphi,
                "lambda_phi_rg": round(lam_phi_rg, 5),
                "alpha": alpha,
                "xi": xi,
                "M_s_GeV": M_s,
                "H_star_GeV": H_s,
                "V_star_quarter_GeV": V_q,
                "Lambda_UV_naive_MP_over_xi_GeV": Lambda_UV_naive,
                "c_v_valley": c_v,
                "ds_end_to_star_MP": ds_end_star,
                "ds_0_to_star_MP": ds_0_star,
                "ds_1field_end_to_star_MP": bg_55["delta_sigma_end_to_star_MP"],
                "ds_1field_0_to_star_MP": bg_55["delta_sigma_0_to_star_MP"],
                "Lambda_sp_end_a1sqrt6_GeV": Lsp_end_low,
                "Lambda_sp_end_a1sqrt2_GeV": Lsp_end_high,
                "Lambda_sp_0_a1sqrt6_GeV": Lsp_0_low,
                "Lambda_sp_0_a1sqrt2_GeV": Lsp_0_high,
                "Lsp_end_a1sqrt6_over_MP": Lsp_end_low / M_P,
                "Lsp_end_a1sqrt2_over_MP": Lsp_end_high / M_P,
                "Lsp_0_a1sqrt6_over_MP": Lsp_0_low / M_P,
                "Lsp_0_a1sqrt2_over_MP": Lsp_0_high / M_P,
                "hier_H_Ms_Vq": hier_base,
                "hier_Vq_lt_Lsp_end_a1sqrt6": hier_end_low,
                "hier_Vq_lt_Lsp_end_a1sqrt2": hier_end_high,
                "hier_Vq_lt_Lsp_0_a1sqrt6": hier_0_low,
                "hier_Vq_lt_Lsp_0_a1sqrt2": hier_0_high,
                "strict_MP_le_Lsp": uv_le_sp_end_high,
                "c2_with_xi_GeV_m4": wc["c2_tree_with_xi_GeV_m4"],
                "c2_with_xi_dimless": wc["c2_with_xi_times_MP2_Ms2"],
                "c_C2_tree": wc["c_C2_tree"],
                "c_C2_1loop_mag": wc["c_C2_1loop_mag"],
                "M_ghost_over_MP": wc["M_ghost_over_MP"],
                "alpha3_1loop_times_Ms4": wc["alpha3_1loop_times_Ms4"],
            })

    # Benchmark Wilson coefficients at central point: alpha/xi^2 = 3, lambda_{H phi} = 0.325
    bench_row = [r for r in scan_rows if r["alpha_over_xi2"] == 3.0 and r["lambda_Hphi"] == 0.325][0]
    bench_wc = compute_wilson_coefficients(
        alpha=bench_row["alpha"],
        xi=bench_row["xi"],
        m_loop_GeV=bench_row["M_s_GeV"],
        mu_GeV=246.0,
        M_s_GeV=bench_row["M_s_GeV"],
    )

    # Also compute benchmark for pure Starobinsky / prompt's M_s = 6e13 - 10e13 GeV
    Ms_benchmarks = {}
    for Ms_val in [6.0e13, 8.0e13, 1.0e14]:
        alpha_val = (M_P / Ms_val) ** 2 / 6.0
        Ms_benchmarks[f"{Ms_val:.1e}_GeV"] = {
            "M_s_GeV": Ms_val,
            "alpha": alpha_val,
            "wc_minimal_xi0": compute_wilson_coefficients(alpha_val, 0.0, Ms_val, 246.0, Ms_val),
        }

    # Verify sign & edge case of c_2 at conformal coupling xi = 1/6
    c2_conformal = compute_wilson_coefficients(
        alpha=bench_row["alpha"], xi=1.0 / 6.0, m_loop_GeV=bench_row["M_s_GeV"], mu_GeV=246.0, M_s_GeV=bench_row["M_s_GeV"]
    )["c2_tree_with_xi_GeV_m4"]

    # Output JSON & CSV
    summary = {
        "inflation_background": bg_results,
        "benchmark_point": {"alpha_over_xi2": 3.0, "lambda_Hphi": 0.325, **bench_row},
        "benchmark_wilson_coefficients": bench_wc,
        "c2_at_conformal_xi_1_6": c2_conformal,
        "Ms_6e13_to_1e14_benchmarks": Ms_benchmarks,
        "scan_summary": {
            "n_points": len(scan_rows),
            "Ms_min_GeV": min(r["M_s_GeV"] for r in scan_rows),
            "Ms_max_GeV": max(r["M_s_GeV"] for r in scan_rows),
            "alpha_min": min(r["alpha"] for r in scan_rows),
            "alpha_max": max(r["alpha"] for r in scan_rows),
            "xi_min": min(r["xi"] for r in scan_rows),
            "xi_max": max(r["xi"] for r in scan_rows),
            "ds_end_star_min_MP": min(r["ds_end_to_star_MP"] for r in scan_rows),
            "ds_end_star_max_MP": max(r["ds_end_to_star_MP"] for r in scan_rows),
            "ds_0_star_min_MP": min(r["ds_0_to_star_MP"] for r in scan_rows),
            "ds_0_star_max_MP": max(r["ds_0_to_star_MP"] for r in scan_rows),
            "all_pass_H_Ms_Vq": all(r["hier_H_Ms_Vq"] for r in scan_rows),
            "all_pass_Vq_lt_Lsp_end_a1sqrt6": all(r["hier_Vq_lt_Lsp_end_a1sqrt6"] for r in scan_rows),
            "all_pass_Vq_lt_Lsp_end_a1sqrt2": all(r["hier_Vq_lt_Lsp_end_a1sqrt2"] for r in scan_rows),
            "all_pass_Vq_lt_Lsp_0_a1sqrt6": all(r["hier_Vq_lt_Lsp_0_a1sqrt6"] for r in scan_rows),
            "all_pass_Vq_lt_Lsp_0_a1sqrt2": all(r["hier_Vq_lt_Lsp_0_a1sqrt2"] for r in scan_rows),
            "any_strict_MP_le_Lsp": any(r["strict_MP_le_Lsp"] for r in scan_rows),
        },
        "scan_rows": scan_rows,
    }

    with open("/working_dir/c_7778d6aa26f2866a/w35_a6_audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fieldnames = list(scan_rows[0].keys())
    with open("/working_dir/c_7778d6aa26f2866a/w35_a6_scan.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scan_rows)

    # Print concise stdout report
    print("=== INFLATION BACKGROUND (Starobinsky valley) ===")
    for N in N_STAR_LIST:
        b = bg_results[N]
        print(
            f"N*={N}: sigma_end={b['sigma_end_MP']:.4f} M_P, sigma_*={b['sigma_star_MP']:.4f} M_P, "
            f"Delta(end->*)={b['delta_sigma_end_to_star_MP']:.4f} M_P, n_s={b['n_s']:.5f}, r={b['r']:.5f}, "
            f"alpha_eff={b['alpha_eff']:.3e}, H_*={b['H_star_GeV']:.3e} GeV, "
            f"M_s_eff={b['M_s_eff_GeV']:.3e} GeV, V_*^(1/4)={b['V_star_quarter_GeV']:.3e} GeV"
        )

    print("\n=== BENCHMARK WILSON COEFFICIENTS (alpha/xi^2=3.0, lam_Hphi=0.325, N*=55) ===")
    print(f"alpha={bench_row['alpha']:.3e}, xi={bench_row['xi']:.3e}, M_s={bench_row['M_s_GeV']:.3e} GeV, lam_phi_rg={bench_row['lambda_phi_rg']:.5f}")
    print(f"c_R2_tree (in (alpha/2) R^2) = {bench_wc['c_R2_tree_in_half_alpha']:.3e} (alt alpha R^2: {bench_wc['c_R2_tree_alt_alpha']:.3e})")
    print(f"c_R2_1loop (log M_s/v)       = {bench_wc['c_R2_1loop_log']:.3e}")
    print(f"c_C2_tree                    = {bench_wc['c_C2_tree']:.1f}  [NO tree-level Weyl ghost!]")
    print(f"c_C2_1loop_mag (SM+phi)      = {bench_wc['c_C2_1loop_mag']:.3e}  (c_W={bench_wc['c_W_SM_plus_phi']:.4f})")
    print(f"M_ghost_1loop                = {bench_wc['M_ghost_1loop_GeV']:.3e} GeV ({bench_wc['M_ghost_over_MP']:.2f} M_P)")
    print(f"c_2_tree (minimal, xi=0)     = +{bench_wc['c2_tree_minimal_GeV_m4']:.3e} GeV^-4  (c_2*M_P^2*M_s^2 = +{bench_wc['c2_minimal_times_MP2_Ms2']:.6f} = +1/12)")
    print(f"c_2_tree (with xi)           = +{bench_wc['c2_tree_with_xi_GeV_m4']:.3e} GeV^-4  (c_2*M_P^2*M_s^2 = +{bench_wc['c2_with_xi_times_MP2_Ms2']:.3e})")
    print(f"c_2_grav_bound (-1/M_P^2M_s^2)= {bench_wc['c2_grav_bound_neg_GeV_m4']:.3e} GeV^-4")
    print(f"c_2_tree (at xi=1/6 conf.)   = {c2_conformal:.3e} GeV^-4")
    print(f"c_3_tree, alpha_3_tree       = {bench_wc['c3_tree']:.1f}, {bench_wc['alpha3_tree']:.1f}")
    print(f"alpha_3_1loop * M_s^4        = {bench_wc['alpha3_1loop_times_Ms4']:.3e} (eff dof={bench_wc['eff_dof_R3']:.1f})")
    print(f"g_2^+_tree, g_2^-_tree       = {bench_wc['g2_plus_tree']:.1f}, {bench_wc['g2_minus_tree']:.1f}")
    print(f"g_2^+_1loop * M_s^4 M_P^4    = {bench_wc['g2_plus_dimless_Ms']:.3e}")
    print(f"CEMZ Shapiro |alpha_3|M_s^4  = {bench_wc['shapiro_ratio_tree']:.1f} (tree), {bench_wc['shapiro_ratio_1loop_at_b_inv_Ms']:.3e} (1-loop at b=1/M_s)")

    print("\n=== SWAMPLAND & HIERARCHY SCAN SUMMARY (15 grid points) ===")
    s = summary["scan_summary"]
    print(f"M_s range: [{s['Ms_min_GeV']:.3e}, {s['Ms_max_GeV']:.3e}] GeV")
    print(f"alpha range: [{s['alpha_min']:.3e}, {s['alpha_max']:.3e}]")
    print(f"xi range: [{s['xi_min']:.3e}, {s['xi_max']:.3e}]")
    print(f"Delta s (end->*) range: [{s['ds_end_star_min_MP']:.4f}, {s['ds_end_star_max_MP']:.4f}] M_P (1-field: {bg_55['delta_sigma_end_to_star_MP']:.4f})")
    print(f"Delta s (0->*)   range: [{s['ds_0_star_min_MP']:.4f}, {s['ds_0_star_max_MP']:.4f}] M_P (1-field: {bg_55['delta_sigma_0_to_star_MP']:.4f})")
    print(f"ALL pass H_* < M_s < V_*^(1/4): {s['all_pass_H_Ms_Vq']}")
    print(f"ALL pass V_*^(1/4) < Lambda_sp (end->*, a=1/sqrt(6)): {s['all_pass_Vq_lt_Lsp_end_a1sqrt6']}")
    print(f"ALL pass V_*^(1/4) < Lambda_sp (end->*, a=1/sqrt(2)): {s['all_pass_Vq_lt_Lsp_end_a1sqrt2']}")
    print(f"ALL pass V_*^(1/4) < Lambda_sp (0->*,   a=1/sqrt(6)): {s['all_pass_Vq_lt_Lsp_0_a1sqrt6']}")
    print(f"ALL pass V_*^(1/4) < Lambda_sp (0->*,   a=1/sqrt(2)): {s['all_pass_Vq_lt_Lsp_0_a1sqrt2']}")
    print(f"ANY pass strict M_P <= Lambda_sp: {s['any_strict_MP_le_Lsp']}")

    print("\n=== SCAN TABLE (N*=55) ===")
    for r in scan_rows:
        print(
            f"a/xi2={r['alpha_over_xi2']:.1f} lHp={r['lambda_Hphi']:.3f} | "
            f"M_s={r['M_s_GeV']:.2e} | ds_end={r['ds_end_to_star_MP']:.3f} ds_0={r['ds_0_to_star_MP']:.3f} | "
            f"Lsp_e(6)={r['Lambda_sp_end_a1sqrt6_GeV']:.2e} Lsp_e(2)={r['Lambda_sp_end_a1sqrt2_GeV']:.2e} | "
            f"Lsp_0(2)={r['Lambda_sp_0_a1sqrt2_GeV']:.2e} | "
            f"V<Lsp_e2={r['hier_Vq_lt_Lsp_end_a1sqrt2']} V<Lsp_02={r['hier_Vq_lt_Lsp_0_a1sqrt2']}"
        )

if __name__ == "__main__":
    run_full_audit()
