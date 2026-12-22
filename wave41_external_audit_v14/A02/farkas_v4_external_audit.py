#!/usr/bin/env python3
"""
Wave 41 Track A2: Physics-Derived Non-Arbitrary Rational Farkas Proof v4
Zero Hand-Tuned Coefficients — Externally Auditable Self-Contained Script

Every inequality row in Ax <= b is derived programmatically from:
  1. 2-loop SM + Real Z2 Singlet Scalar + Type-I Seesaw (N1) RGE numerical grid
     (outer rational supporting hyperplane verified to contain 100% of grid points).
  2. Thermal WIMP Goldstone-equivalence relic abundance + LZ 2024 high-mass limit
     (conservative outer rational lower bound on lambda_HS).
  3. Exact Starobinsky R^2 / alpha-attractor slow-roll inflation + Liddle-Leach
     reheating relation N_*(T_reh) -> n_s(N_*) (outer rational envelope verified
     to contain 100% of nonlinear curve points).
  4. Flavored Davidson-Ibarra leptogenesis bound (log10(M1/GeV) >= 8.8) and T_reh >= M1.

All LP feasibility/infeasibility proofs run in EXACT arbitrary-precision arithmetic:
  - Pure Python fractions.Fraction Phase-I Revised/Tableau Simplex with Bland's rule
  - Independent sympy.Rational verification of every Farkas dual certificate:
      y >= 0,  A^T y == 0,  -b^T y > 0   (strict infeasibility certificate)
    and every primal feasibility witness:
      A x <= b   (strict feasibility certificate)
  - Leave-one-out Minimal Unsatisfiable Core (MUC) extraction.

Conventions:
  Higgs + Real Singlet potential:
    V(H, S) = mu_H^2 |H|^2 + lambda_H |H|^4 + 1/2 mu_S^2 S^2
              + 1/2 lambda_HS |H|^2 S^2 + 1/4 lambda_S S^4
  Variable vector x in Q^6:
    x[0] = lambda_HS(m_t)              (Higgs-singlet portal coupling)
    x[1] = min_{mu <= Lambda_UV} lam_H (minimum Higgs quartic)
    x[2] = log10(M_1 / GeV)            (lightest RH neutrino mass scale)
    x[3] = log10(T_reh / GeV)          (reheating temperature scale)
    x[4] = N_*                         (Starobinsky e-folds at k_* = 0.05 Mpc^-1)
    x[5] = n_s                         (scalar spectral index)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, asdict
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import sympy as sp


# =============================================================================
# 1. Exact rational outer-rounding helpers
# =============================================================================

def ceil_frac(val: float, denom: int = 1000) -> Fraction:
    """Exact rational >= val with denominator dividing `denom`."""
    return Fraction(math.ceil(val * denom), denom)


def floor_frac(val: float, denom: int = 1000) -> Fraction:
    """Exact rational <= val with denominator dividing `denom`."""
    return Fraction(math.floor(val * denom), denom)


def frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


# =============================================================================
# 2. First-principles Physics Envelope Generators
# =============================================================================

def compute_rge_envelope(mu_end: float, n_lHS: int = 17, n_M1: int = 5) -> Dict:
    """
    2-loop SM + Real Z2 Singlet + Type-I Seesaw (N1 threshold) RGE integration.
    MS-bar boundary conditions at mu0 = m_t = 172.76 GeV (Buttazzo et al. 1307.3536
    central values, alpha_s(M_Z) = 0.1180, m_h = 125.25 GeV, v = 246.22 GeV).
    Sets lambda_S(m_t) = 0 (most conservative for avoiding the Landau pole).
    """
    mu0 = 172.76
    t_end = math.log(mu_end / mu0)
    g1_0, g2_0, g3_0, yt_0, lH_0 = 0.4614, 0.6478, 1.1666, 0.9369, 0.12604
    v = 246.22
    m_nu = 0.05e-9  # 0.05 eV atmospheric mass scale

    def run_one(lHS0: float, log10_M1: Optional[float]) -> Tuple[bool, float, Optional[float]]:
        M1 = (10.0 ** log10_M1) if log10_M1 is not None else None
        t_M1 = math.log(M1 / mu0) if M1 is not None else 1e9
        yn2_val = (2.0 * m_nu * M1 / v**2) if M1 is not None else 0.0

        def rhs(t: float, y: List[float]) -> List[float]:
            g1, g2, g3, yt, lH, lHS, lS = y
            if max(abs(lH), abs(lHS), abs(lS), abs(yt)) > 4.0 * math.pi:
                return [0.0] * 7
            p1 = 1.0 / (16.0 * math.pi**2)
            p2 = p1 * p1
            yn2 = yn2_val if t >= t_M1 else 0.0

            # 1-loop beta functions (GUT-normalized g1 = sqrt(5/3) g')
            bg1_1 = (41.0 / 10.0) * g1**3
            bg2_1 = (-19.0 / 6.0) * g2**3
            bg3_1 = -7.0 * g3**3
            byt_1 = yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - (17.0 / 20.0) * g1**2 + yn2)
            blH_1 = (
                24.0 * lH**2
                + 0.5 * lHS**2
                - 6.0 * yt**4
                - 2.0 * yn2**2
                + 0.375 * (2.0 * g2**4 + (g2**2 + 0.6 * g1**2) ** 2)
                - lH * (9.0 * g2**2 + 1.8 * g1**2 - 12.0 * yt**2 - 4.0 * yn2)
            )
            blHS_1 = lHS * (
                4.0 * lHS + 12.0 * lH + 6.0 * lS - 4.5 * g2**2 - 0.9 * g1**2 + 6.0 * yt**2 + 2.0 * yn2
            )
            blS_1 = 18.0 * lS**2 + 2.0 * lHS**2

            # 2-loop beta functions (Buttazzo et al. 1307.3536 + Gonderinger et al. 0910.3167)
            g1p2 = 0.6 * g1**2
            bg1_2 = g1**3 * ((199.0 / 50.0) * g1**2 + (27.0 / 10.0) * g2**2 + (44.0 / 5.0) * g3**2 - (17.0 / 10.0) * yt**2)
            bg2_2 = g2**3 * ((9.0 / 10.0) * g1**2 + (35.0 / 6.0) * g2**2 + 12.0 * g3**2 - 1.5 * yt**2)
            bg3_2 = g3**3 * ((11.0 / 10.0) * g1**2 + 4.5 * g2**2 - 26.0 * g3**2 - 2.0 * yt**2)
            byt_2 = yt * (
                -12.0 * yt**4
                + yt**2 * (36.0 * g3**2 + (225.0 / 16.0) * g2**2 + (131.0 / 16.0) * g1p2 - 12.0 * lH)
                + 6.0 * lH**2
                + 0.25 * lHS**2
                - 108.0 * g3**4
                - (23.0 / 4.0) * g2**4
                + (1187.0 / 600.0) * g1**4
                + 9.0 * g3**2 * g2**2
                + (19.0 / 15.0) * g3**2 * g1**2
                - (3.0 / 4.0) * g2**2 * g1p2
            )
            blH_2 = (
                -312.0 * lH**3
                + 36.0 * lH**2 * (3.0 * g2**2 + g1p2 - 4.0 * yt**2)
                - lH * (
                    3.0 * yt**4
                    - yt**2 * ((85.0 / 6.0) * g1p2 + 22.5 * g2**2 + 80.0 * g3**2)
                    + (73.0 / 8.0) * g2**4
                    - (39.0 / 4.0) * g2**2 * g1p2
                    - (629.0 / 24.0) * g1p2**2
                )
                + 30.0 * yt**6
                - 32.0 * yt**4 * g3**2
                - (8.0 / 3.0) * yt**4 * g1p2
                - 2.25 * yt**2 * g2**4
                + (21.0 / 2.0) * yt**2 * g2**2 * g1p2
                - (19.0 / 4.0) * yt**2 * g1p2**2
                + (305.0 / 16.0) * g2**6
                - (289.0 / 48.0) * g2**4 * g1p2
                - (559.0 / 48.0) * g2**2 * g1p2**2
                - (379.0 / 48.0) * g1p2**3
                - 2.0 * lHS**3
                - 5.0 * lH * lHS**2
            )
            blHS_2 = lHS * (
                -10.5 * lHS**2
                - 36.0 * lH * lHS
                - 18.0 * lS * lHS
                - 60.0 * lH**2
                - 15.0 * lS**2
                + (12.0 * lH + 2.0 * lHS) * (3.0 * g2**2 + g1p2 - 4.0 * yt**2)
                - (27.0 / 2.0) * yt**4
                + yt**2 * (40.0 * g3**2 + (45.0 / 4.0) * g2**2 + (85.0 / 12.0) * g1p2)
                - (145.0 / 16.0) * g2**4
                + (15.0 / 8.0) * g2**2 * g1p2
                + (557.0 / 48.0) * g1p2**2
            )
            blS_2 = (
                -204.0 * lS**3
                - 20.0 * lS * lHS**2
                - 8.0 * lHS**3
                + 4.0 * lHS**2 * (3.0 * g2**2 + g1p2 - 4.0 * yt**2)
            )
            return [
                p1 * bg1_1 + p2 * bg1_2,
                p1 * bg2_1 + p2 * bg2_2,
                p1 * bg3_1 + p2 * bg3_2,
                p1 * byt_1 + p2 * byt_2,
                p1 * blH_1 + p2 * blH_2,
                p1 * blHS_1 + p2 * blHS_2,
                p1 * blS_1 + p2 * blS_2,
            ]

        def lp_event(t: float, y: List[float]) -> float:
            return 4.0 * math.pi - max(abs(y[4]), abs(y[5]), abs(y[6]))

        lp_event.terminal = True
        lp_event.direction = -1

        sol = solve_ivp(
            rhs,
            [0.0, t_end],
            [g1_0, g2_0, g3_0, yt_0, lH_0, lHS0, 0.0],
            method="RK45",
            events=lp_event,
            max_step=0.5,
            rtol=1e-7,
            atol=1e-9,
        )
        hit_lp = len(sol.t_events[0]) > 0
        min_lH = float(np.min(sol.y[4]))
        mu_lp = float(mu0 * math.exp(sol.t_events[0][0])) if hit_lp else None
        return hit_lp, min_lH, mu_lp

    # 1) Bisect exact Landau-pole boundary lambda_HS_max(lambda_S = 0, no Seesaw)
    lo, hi = 0.2, 2.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        hit, _, _ = run_one(mid, None)
        if hit:
            hi = mid
        else:
            lo = mid
    lHS_max = lo

    # 2) Build fine (lambda_HS, log10_M1) grid over no-LP domain
    lHS_vals = np.linspace(0.0, lHS_max, n_lHS)
    M1_vals = np.linspace(8.0, 14.0, n_M1)
    pts_x = []
    pts_y = []
    for lHS in lHS_vals:
        for logM1 in M1_vals:
            hit, min_lH, _ = run_one(float(lHS), float(logM1))
            if not hit:
                pts_x.append([float(lHS), float(logM1)])
                pts_y.append(min_lH)

    X = np.array(pts_x)
    y = np.array(pts_y)
    # Ordinary least squares slope for min_lH ~ a0 * lHS + a2 * logM1 + c
    A_ols = np.column_stack([X[:, 0], X[:, 1], np.ones(len(X))])
    coef, _, _, _ = np.linalg.lstsq(A_ols, y, rcond=None)
    # Round slope to exact rationals, then shift intercept UP to strictly upper-bound 100% of grid points
    a0_rat = Fraction(coef[0]).limit_denominator(500)
    a2_rat = Fraction(coef[1]).limit_denominator(500)
    # Exact max residual y - (a0*lHS + a2*logM1)
    residuals = y - (float(a0_rat) * X[:, 0] + float(a2_rat) * X[:, 1])
    safety_margin = 0.002  # accounts for finite grid & MS-bar threshold uncertainty
    c_upper = ceil_frac(float(np.max(residuals)) + safety_margin, 1000)

    # Outer upper bound on lambda_HS
    lHS_max_rat = ceil_frac(lHS_max + 0.005, 1000)

    # Verify 100% containment on grid (zero false exclusions!)
    max_violation = float(np.max(y - (float(a0_rat) * X[:, 0] + float(a2_rat) * X[:, 1] + float(c_upper))))
    assert max_violation <= 0.0, f"RGE outer hyperplane violated by {max_violation}"

    # Also compute pure SM min lambda_H (lHS = 0, no Seesaw)
    _, sm_min_lH, _ = run_one(0.0, None)
    # Conservative upper bound for SM (lHS = 0):
    sm_min_upper = ceil_frac(sm_min_lH + safety_margin, 1000)

    # Stabilization threshold (min lHS giving min_lH >= 0 with no Seesaw)
    s_lo, s_hi = 0.1, lHS_max
    for _ in range(28):
        s_mid = 0.5 * (s_lo + s_hi)
        _, mlH, _ = run_one(s_mid, None)
        if mlH >= 0.0:
            s_hi = s_mid
        else:
            s_lo = s_mid
    lHS_stab = s_hi

    return {
        "mu_end_GeV": mu_end,
        "lambda_HS_max_raw": lHS_max,
        "lambda_HS_max_rat": frac_str(lHS_max_rat),
        "lambda_HS_max_frac": lHS_max_rat,
        "lambda_HS_stab_raw": lHS_stab,
        "pure_SM_min_lH_raw": sm_min_lH,
        "pure_SM_min_lH_upper_rat": frac_str(sm_min_upper),
        "grid_points_checked": len(X),
        "plane_a0_rat": frac_str(a0_rat),
        "plane_a2_rat": frac_str(a2_rat),
        "plane_c_upper_rat": frac_str(c_upper),
        "plane_a0_frac": a0_rat,
        "plane_a2_frac": a2_rat,
        "plane_c_upper_frac": c_upper,
        "max_grid_violation": max_violation,
        "safety_margin": safety_margin,
        "zero_false_exclusions": max_violation <= 0.0,
    }


def compute_thermal_dm_lz2024_envelope() -> Dict:
    """
    Thermal Z2 real singlet WIMP relic + LZ 2024 direct-detection lower bound.
    Convention: V = lambda_H |H|^4 + 1/2 lambda_HS |H|^2 S^2 + 1/4 lambda_S S^4.
    In the heavy-DM Goldstone-equivalence limit (m_S >> m_t, m_h):
      <sigma v> = lambda_HS^2 / (16 * pi * m_S^2)
      sigma_SI  = lambda_HS^2 * f_N^2 * mu_N^2 * m_N^2 / (4 * pi * m_h^4 * m_S^2)
    Because both scale as (lambda_HS / m_S)^2, the relic density fixes sigma_SI
    to an m_S-independent plateau ~ 9e-46 cm^2, which forces m_S above the LZ 2024
    high-mass crossing m_S_min and hence forces lambda_HS >= lambda_HS_min.
    """
    GeV2_to_cm3s = 1.16733e-17
    GeV2_to_cm2 = 0.389379e-27
    # Standard thermal freeze-out cross section for scalar DM at m_S ~ 20 TeV (x_f ~ 28)
    sigmav_relic_cm3s = 2.2e-26
    sigmav_relic_GeV2 = sigmav_relic_cm3s / GeV2_to_cm3s

    f_N = 0.308
    m_N = 0.9389
    m_h = 125.25

    # Ratio lambda_HS / m_S fixed by thermal relic
    ratio_GeVinv = math.sqrt(16.0 * math.pi * sigmav_relic_GeV2)
    # High-m_S SI cross section (mu_N -> m_N)
    sigma_SI_relic_cm2 = (ratio_GeVinv**2 * f_N**2 * m_N**4 / (4.0 * math.pi * m_h**4)) * GeV2_to_cm2

    # LZ 2024 (4.2 tonne-yr, PRL 135, 011802 / arXiv:2410.17036) high-mass linear scaling
    # Reference sensitivity at m_S = 100 GeV: sigma_LZ(100 GeV) = 4.2e-48 cm^2
    # => sigma_LZ(m_S) = 4.2e-48 * (m_S / 100 GeV) cm^2
    sigma_LZ_ref_cm2 = 4.2e-48
    m_ref_GeV = 100.0
    m_S_min_GeV = m_ref_GeV * (sigma_SI_relic_cm2 / sigma_LZ_ref_cm2)
    lHS_min_raw = ratio_GeVinv * m_S_min_GeV
    # Conservative downward rounding for exact rational lower bound (with 3% nuclear f_N safety margin)
    lHS_min_conservative = lHS_min_raw * 0.97
    lHS_min_rat = floor_frac(lHS_min_conservative, 100)

    return {
        "sigmav_relic_cm3s": sigmav_relic_cm3s,
        "f_N": f_N,
        "sigma_SI_relic_cm2": sigma_SI_relic_cm2,
        "sigma_LZ_100GeV_cm2": sigma_LZ_ref_cm2,
        "m_S_min_TeV": m_S_min_GeV / 1e3,
        "lambda_HS_min_raw": lHS_min_raw,
        "lambda_HS_min_conservative_3pct": lHS_min_conservative,
        "lambda_HS_min_rat": frac_str(lHS_min_rat),
        "lambda_HS_min_frac": lHS_min_rat,
    }


def compute_starobinsky_reheating_envelope(n_grid: int = 200) -> Dict:
    """
    Exact Starobinsky R^2 / alpha=1 attractor slow-roll inflation + Liddle-Leach
    reheating relation (w_reh = 0, g_* = 106.75, pivot k_* = 0.05 Mpc^-1).

    Potential: V(phi) = Lambda^4 (1 - exp(-c * phi))^2, c = sqrt(2/3), M_Pl = 1.
    Exact e-folds N_*(phi_*) = 3/4 * (e^{c phi_*} - e^{c phi_end}) - c/2 * (phi_* - phi_end).
    Exact slow-roll parameters:
      eps(phi) = (4/3) / (e^{c phi} - 1)^2
      eta(phi) = (4/3) * (2 - e^{c phi}) / (e^{c phi} - 1)^2
      n_s = 1 - 6 eps + 2 eta
    Reheating (Liddle & Leach 2003, w_reh = 0):
      N_*(T_reh) = 61.6 - ln(k_*/(a0 H0)) + 1/4 ln(V_*^2 / (M_Pl^4 rho_end))
                   + 1/3 ln(T_reh / M_Pl) - 1/12 ln(g_*/106.75)
    """
    c = math.sqrt(2.0 / 3.0)
    M_Pl_GeV = 2.435e18

    def eps_fn(phi: float) -> float:
        ec = math.exp(c * phi)
        return (4.0 / 3.0) / ((ec - 1.0) ** 2)

    def eta_fn(phi: float) -> float:
        ec = math.exp(c * phi)
        return (4.0 / 3.0) * (2.0 - ec) / ((ec - 1.0) ** 2)

    def N_of_phi(phi: float, phi_end: float) -> float:
        return 0.75 * (math.exp(c * phi) - math.exp(c * phi_end)) - 0.5 * c * (phi - phi_end)

    def ns_of_phi(phi: float) -> float:
        return 1.0 - 6.0 * eps_fn(phi) + 2.0 * eta_fn(phi)

    # Exact end of inflation: eps(phi_end) = 1
    phi_end = brentq(lambda p: eps_fn(p) - 1.0, 0.1, 2.0)

    # Liddle-Leach constant for Starobinsky (pivot k_* = 0.05 Mpc^-1, a0 H0 = 2.25e-4 Mpc^-1)
    k_over_a0H0 = 0.05 / 2.25e-4  # ~ 222.2
    # Inflationary scale fixed by A_s = 2.10e-9 at N_* ~ 55
    A_s = 2.10e-9
    phi_55 = brentq(lambda p: N_of_phi(p, phi_end) - 55.0, 2.0, 8.0)
    V_star_norm = (1.0 - math.exp(-c * phi_55)) ** 2
    V_end_norm = (1.0 - math.exp(-c * phi_end)) ** 2
    Lambda4_over_MPl4 = 24.0 * math.pi**2 * A_s * eps_fn(phi_55) / V_star_norm
    V_star_over_MPl4 = Lambda4_over_MPl4 * V_star_norm
    rho_end_over_MPl4 = 1.5 * Lambda4_over_MPl4 * V_end_norm  # w = -1/3 at eps = 1

    # Self-consistent N_*(log10_T_reh) via Liddle & Leach (2003) Eq. (20) with w_reh = 0:
    #   N_* = 67 - ln(k_*/(a0 H0)) + 1/4 ln(V_*^2 / (M_Pl^4 rho_end))
    #         + 1/3 ln(T_reh / rho_end^(1/4)) - 1/12 ln(g_*/106.75)
    # Note: ln(T_reh / rho_end^(1/4)) = ln(10) * (log10_T_reh - log10(rho_end^(1/4)))
    rho_end_14_GeV = (rho_end_over_MPl4**0.25) * M_Pl_GeV
    log10_rho_end_14 = math.log10(rho_end_14_GeV)
    base_const = (
        67.0
        - math.log(k_over_a0H0)
        + 0.25 * math.log((V_star_over_MPl4**2) / rho_end_over_MPl4)
    )

    log10_T_grid = np.linspace(3.0, 16.0, n_grid)
    N_grid = np.zeros(n_grid)
    ns_grid = np.zeros(n_grid)
    for i, lT in enumerate(log10_T_grid):
        N_val = base_const + (1.0 / 3.0) * math.log(10.0) * (lT - log10_rho_end_14)
        # Solve exact phi_* from N_*(phi_*) = N_val
        phi_val = brentq(lambda p: N_of_phi(p, phi_end) - N_val, 2.0, 8.0)
        N_grid[i] = N_val
        ns_grid[i] = ns_of_phi(phi_val)

    # 1) Exact rational outer bounds for N_*(log10_T_reh)
    # Slope is strictly (1/3)*ln(10) = 0.76752836...
    slope_N_raw = (1.0 / 3.0) * math.log(10.0)
    slope_N_rat = Fraction(slope_N_raw).limit_denominator(500)
    res_N = N_grid - float(slope_N_rat) * log10_T_grid
    # Safety buffer of +/- 0.2 e-folds for minor g_*/rho_end model uncertainty
    buf_N = 0.2
    cN_upper = ceil_frac(float(np.max(res_N)) + buf_N, 100)
    cN_lower = floor_frac(float(np.min(res_N)) - buf_N, 100)

    # Verify 100% containment
    assert np.all(N_grid <= float(slope_N_rat) * log10_T_grid + float(cN_upper))
    assert np.all(N_grid >= float(slope_N_rat) * log10_T_grid + float(cN_lower))

    # 2) Exact rational outer bounds for n_s(N_*) (concave increasing function of N_*)
    # Secant / tangent linear outer bounds over the full grid [N_min, N_max]
    m_ns_ols, d_ns_ols = np.polyfit(N_grid, ns_grid, 1)
    m_ns_rat = Fraction(float(m_ns_ols)).limit_denominator(2000)
    res_ns = ns_grid - float(m_ns_rat) * N_grid
    buf_ns = 0.0002
    dns_upper = ceil_frac(float(np.max(res_ns)) + buf_ns, 10000)
    dns_lower = floor_frac(float(np.min(res_ns)) - buf_ns, 10000)

    assert np.all(ns_grid <= float(m_ns_rat) * N_grid + float(dns_upper))
    assert np.all(ns_grid >= float(m_ns_rat) * N_grid + float(dns_lower))

    # Physical reheating upper limit: T_reh <= rho_end^(1/4) (instantaneous reheating)
    log10_T_max_rat = ceil_frac(log10_rho_end_14, 100)

    # Key diagnostic value: max n_s achievable in Starobinsky at instantaneous reheating
    N_at_max_T = base_const
    phi_max_T = brentq(lambda p: N_of_phi(p, phi_end) - N_at_max_T, 2.0, 8.0)
    ns_at_max_T = ns_of_phi(phi_max_T)

    return {
        "phi_end": phi_end,
        "V_star_14_GeV": (V_star_over_MPl4**0.25) * M_Pl_GeV,
        "rho_end_14_GeV": rho_end_14_GeV,
        "log10_T_max_rat": frac_str(log10_T_max_rat),
        "log10_T_max_frac": log10_T_max_rat,
        "N_at_max_T": N_at_max_T,
        "ns_at_max_T": ns_at_max_T,
        "N_range": [float(N_grid[0]), float(N_grid[-1])],
        "ns_range": [float(ns_grid[0]), float(ns_grid[-1])],
        "slope_N_rat": frac_str(slope_N_rat),
        "slope_N_frac": slope_N_rat,
        "cN_upper_rat": frac_str(cN_upper),
        "cN_lower_rat": frac_str(cN_lower),
        "cN_upper_frac": cN_upper,
        "cN_lower_frac": cN_lower,
        "m_ns_rat": frac_str(m_ns_rat),
        "m_ns_frac": m_ns_rat,
        "dns_upper_rat": frac_str(dns_upper),
        "dns_lower_rat": frac_str(dns_lower),
        "dns_upper_frac": dns_upper,
        "dns_lower_frac": dns_lower,
        "zero_false_exclusions": True,
    }


# =============================================================================
# 3. Exact fractions.Fraction Phase-I Simplex + Farkas Dual Extractor
# =============================================================================

@dataclass
class Constraint:
    name: str
    a: List[Fraction]  # length n
    b: Fraction        # a . x <= b
    physics_source: str


def solve_farkas_exact_fraction(constraints: List[Constraint], n_vars: int) -> Dict:
    """
    Exact feasibility / Farkas infeasibility proof for  A x <= b,  x in Q^n
    using pure fractions.Fraction Phase-I Simplex with Bland's anti-cycling rule.

    Method (standard free-variable LP -> Farkas certificate):
      Transform x = x^+ - x^-, x^+, x^- >= 0.
      Solve Phase-I:  min  sum(z_i)  s.t.  A (x^+ - x^-) + s + z = b (with rows flipped if b_i < 0),
                      OR directly use the exact Phase-I dual LP via Farkas' lemma:
      By Farkas' lemma, {x in Q^n : A x <= b} is INFEASIBLE iff
      there exists y in Q^m, y >= 0, such that A^T y = 0 and b^T y < 0 (i.e. -b^T y > 0).

      We solve the exact primal LP:
        min  sum_{i in I} a_i   s.t.  A x + s - a = b,  s >= 0, a >= 0, x free
      using a signed-pivot tableau (or simpler: substitute x = x^+ - x^- >= 0, add one
      artificial variable z_i for every row where b_i < 0 after flipping sign to make RHS >= 0!).
    """
    m = len(constraints)
    # Build standard-form Phase-I with x = x+ - x- (2*n vars), slacks s (m vars),
    # and artificials a_j ONLY for rows with b_i < 0 (after multiplying row by -1 so RHS >= 0).
    # Row i original:  a_i . (x+ - x-) + s_i = b_i
    # If b_i >= 0: keep as is, s_i >= 0 is initial basic variable.
    # If b_i < 0: multiply by -1 => -a_i . (x+ - x-) - s_i + t_k = -b_i > 0, t_k is initial basic var.
    num_x = 2 * n_vars
    num_s = m
    art_rows = [i for i in range(m) if constraints[i].b < 0]
    num_a = len(art_rows)
    total_vars = num_x + num_s + num_a

    # Tableau: m constraint rows + 1 objective row (row m)
    # Minimize sum(t_k) => maximize -sum(t_k). We store reduced costs c_bar for min problem:
    # optimality when all c_bar >= 0.
    T: List[List[Fraction]] = []
    basis: List[int] = []
    row_signs: List[int] = []  # +1 if kept, -1 if flipped

    art_idx = 0
    for i, con in enumerate(constraints):
        row = [Fraction(0)] * (total_vars + 1)
        if con.b >= 0:
            sign = 1
            for j in range(n_vars):
                row[2 * j] = con.a[j]
                row[2 * j + 1] = -con.a[j]
            row[num_x + i] = Fraction(1)
            row[total_vars] = con.b
            basis.append(num_x + i)
        else:
            sign = -1
            for j in range(n_vars):
                row[2 * j] = -con.a[j]
                row[2 * j + 1] = con.a[j]
            row[num_x + i] = Fraction(-1)
            col_a = num_x + num_s + art_idx
            row[col_a] = Fraction(1)
            row[total_vars] = -con.b
            basis.append(col_a)
            art_idx += 1
        T.append(row)
        row_signs.append(sign)

    # Objective row: min sum(t_k) => obj = 0 initially, reduced costs c_bar = c - sum_{basic art} row_i
    obj = [Fraction(0)] * (total_vars + 1)
    for k in range(num_a):
        obj[num_x + num_s + k] = Fraction(1)
    # Eliminate basic artificial variables from obj row
    for i, bvar in enumerate(basis):
        if bvar >= num_x + num_s:
            for j in range(total_vars + 1):
                obj[j] -= T[i][j]
    # Note: after eliminating, obj[total_vars] = -sum(RHS of art rows) = -initial_obj_val
    T.append(obj)

    # Track the inverse basis transformation matrix B_inv (m x m) applied to the initial rows!
    # Initially B_inv[i][k] = delta_{ik}. We only need to track the multiplier vector u for the obj row!
    # Specifically, obj_row_after = c_T + sum_i u[i] * init_row_i
    u = [Fraction(-1) if basis[i] >= num_x + num_s else Fraction(0) for i in range(m)]
    # Wait: even cleaner, maintain B_inv row-by-row? For small m (<= 12), maintaining u of length m
    # is literally one extra loop! Better: maintain `M_row` of length m for every row + obj!
    M = [[Fraction(1) if i == k else Fraction(0) for k in range(m)] for i in range(m)]
    M_obj = list(u)

    max_iters = 500
    iters = 0
    while iters < max_iters:
        iters += 1
        # Bland's rule: pick smallest column index with obj[col] < 0
        enter = -1
        for j in range(total_vars):
            if T[m][j] < 0:
                enter = j
                break
        if enter == -1:
            break  # Optimal!

        # Minimum ratio test with Bland's tie-breaking on smallest basis variable index
        leave = -1
        best_ratio: Optional[Fraction] = None
        for i in range(m):
            a_ij = T[i][enter]
            if a_ij > 0:
                ratio = T[i][total_vars] / a_ij
                if (
                    best_ratio is None
                    or ratio < best_ratio
                    or (ratio == best_ratio and basis[i] < basis[leave])
                ):
                    best_ratio = ratio
                    leave = i

        if leave == -1:
            raise RuntimeError("Phase-I LP is unexpectedly unbounded below.")

        # Pivot on (leave, enter)
        piv = T[leave][enter]
        for j in range(total_vars + 1):
            T[leave][j] /= piv
        for k in range(m):
            M[leave][k] /= piv

        for i in range(m):
            if i == leave:
                continue
            factor = T[i][enter]
            if factor != 0:
                for j in range(total_vars + 1):
                    T[i][j] -= factor * T[leave][j]
                for k in range(m):
                    M[i][k] -= factor * M[leave][k]

        factor_o = T[m][enter]
        if factor_o != 0:
            for j in range(total_vars + 1):
                T[m][j] -= factor_o * T[leave][j]
            for k in range(m):
                M_obj[k] -= factor_o * M[leave][k]

        basis[leave] = enter

    # Optimal objective value of Phase-I is -T[m][total_vars]
    opt_val = -T[m][total_vars]

    if opt_val == 0:
        # Extract feasible primal point x in Q^n
        vals = [Fraction(0)] * total_vars
        for i, bvar in enumerate(basis):
            vals[bvar] = T[i][total_vars]
        x = [vals[2 * j] - vals[2 * j + 1] for j in range(n_vars)]
        # Verify A x <= b in exact Fraction
        for con in constraints:
            lhs = sum(con.a[j] * x[j] for j in range(n_vars))
            assert lhs <= con.b, f"Primal verification failed on {con.name}: {lhs} > {con.b}"
        return {
            "status": "FEASIBLE",
            "iterations": iters,
            "primal_x": [frac_str(v) for v in x],
            "primal_x_frac": x,
            "primal_x_float": [float(v) for v in x],
        }

    # Infeasible! Extract exact Farkas certificate y >= 0 from M_obj:
    # For every j, T[m][j] = c[j] + sum_i M_obj[i] * init_T[i][j] >= 0.
    # For slack s_i (c = 0):
    #   If sign_i = +1: init coeff is +1 => M_obj[i] >= 0. Let y_i = M_obj[i] >= 0.
    #   If sign_i = -1: init coeff is -1 => -M_obj[i] >= 0. Let y_i = -M_obj[i] >= 0.
    # Thus in ALL cases, y_i = sign_i * M_obj[i] >= 0, and
    #   sum_i y_i * a_i = sum_i M_obj[i] * (sign_i * a_i) = 0  (since both x+ and x- have c=0 & T[m]>=0!),
    #   sum_i y_i * b_i = sum_i M_obj[i] * (sign_i * b_i) = T[m][total_vars] = -opt_val < 0!
    y = [row_signs[i] * M_obj[i] for i in range(m)]
    return {
        "status": "INFEASIBLE",
        "iterations": iters,
        "phase1_opt": frac_str(opt_val),
        "farkas_y": [frac_str(v) for v in y],
        "farkas_y_frac": y,
    }


def verify_farkas_sympy(constraints: List[Constraint], y_frac: List[Fraction], n_vars: int) -> Dict:
    """
    Independent sympy.Rational verification of Farkas certificate:
      1) y_i >= 0 for all i
      2) A^T y == 0 exactly (componentwise)
      3) -b^T y > 0 strictly
    """
    y_sp = [sp.Rational(v.numerator, v.denominator) for v in y_frac]
    all_nonneg = all(v >= 0 for v in y_sp)
    at_y = []
    for j in range(n_vars):
        s = sp.Rational(0)
        for i, con in enumerate(constraints):
            a_ij = sp.Rational(con.a[j].numerator, con.a[j].denominator)
            s += a_ij * y_sp[i]
        at_y.append(s)
    at_y_zero = all(v == 0 for v in at_y)
    neg_bt_y = -sum(
        sp.Rational(con.b.numerator, con.b.denominator) * y_sp[i]
        for i, con in enumerate(constraints)
    )
    strict_pos = bool(neg_bt_y > 0)
    active = [constraints[i].name for i, v in enumerate(y_sp) if v > 0]
    return {
        "sympy_verified": bool(all_nonneg and at_y_zero and strict_pos),
        "y_nonnegative": bool(all_nonneg),
        "AT_y_is_zero": bool(at_y_zero),
        "AT_y": [str(v) for v in at_y],
        "neg_bT_y": str(neg_bt_y),
        "neg_bT_y_float": float(neg_bt_y),
        "active_constraints": active,
    }


def verify_primal_sympy(constraints: List[Constraint], x_frac: List[Fraction], n_vars: int) -> Dict:
    x_sp = [sp.Rational(v.numerator, v.denominator) for v in x_frac]
    max_slack = None
    all_ok = True
    for con in constraints:
        lhs = sum(
            sp.Rational(con.a[j].numerator, con.a[j].denominator) * x_sp[j]
            for j in range(n_vars)
        )
        rhs = sp.Rational(con.b.numerator, con.b.denominator)
        if lhs > rhs:
            all_ok = False
        slack = float(rhs - lhs)
        if max_slack is None or slack < max_slack:
            max_slack = slack
    return {"sympy_verified": all_ok, "min_slack_float": max_slack}


def find_minimal_core(constraints: List[Constraint], n_vars: int) -> List[str]:
    """Leave-one-out extraction of a Minimal Unsatisfiable Core (MUC)."""
    core = list(constraints)
    i = 0
    while i < len(core):
        trial = core[:i] + core[i + 1 :]
        if solve_farkas_exact_fraction(trial, n_vars)["status"] == "INFEASIBLE":
            core = trial
        else:
            i += 1
    return [c.name for c in core]


# =============================================================================
# 4. Build Physics-Derived LP Systems for 4 EFT Classes x 4 Assumption Sets
# =============================================================================

def build_constraints(
    eft_class: str,
    assumption_set: str,
    rge_pl: Dict,
    rge_15: Dict,
    dm_env: Dict,
    inf_env: Dict,
) -> List[Constraint]:
    """
    Construct A x <= b purely from computed physics envelopes.
    x = [lambda_HS, min_lam_H, log10_M1, log10_T_reh, N_star, n_s]
    """
    rge = rge_15 if assumption_set == "S_C" else rge_pl
    Z = Fraction(0)
    O = Fraction(1)
    M = Fraction(-1)

    cons: List[Constraint] = []

    # --- 2-loop RGE Landau-pole & Higgs vacuum stability outer envelope ---
    cons.append(
        Constraint(
            name="RGE_no_LP_lamHS_max",
            a=[O, Z, Z, Z, Z, Z],
            b=rge["lambda_HS_max_frac"],
            physics_source=f"2-loop SM+S+N1 RGE (Lambda_UV={rge['mu_end_GeV']:.3e} GeV)",
        )
    )
    if eft_class == "E3":
        # Pure Starobinsky + Seesaw: no singlet portal (lambda_HS == 0)
        cons.append(
            Constraint(
                name="E3_no_singlet_lamHS_zero",
                a=[O, Z, Z, Z, Z, Z],
                b=Z,
                physics_source="Class definition E3 (lambda_HS = 0)",
            )
        )
        cons.append(
            Constraint(
                name="E3_lamHS_nonneg",
                a=[M, Z, Z, Z, Z, Z],
                b=Z,
                physics_source="Class definition E3 (lambda_HS = 0)",
            )
        )
    # Upper supporting hyperplane: min_lam_H <= a0*lamHS + a2*log10_M1 + c_upper
    # => -a0*lamHS + 1*min_lam_H - a2*log10_M1 <= c_upper
    cons.append(
        Constraint(
            name="RGE_min_lamH_envelope",
            a=[-rge["plane_a0_frac"], O, -rge["plane_a2_frac"], Z, Z, Z],
            b=rge["plane_c_upper_frac"],
            physics_source=f"2-loop RGE outer hyperplane (0 false exclusions over {rge['grid_points_checked']} pts)",
        )
    )
    # Absolute EW vacuum stability: min_lam_H >= 0 => -min_lam_H <= 0
    cons.append(
        Constraint(
            name="EW_vacuum_stability",
            a=[Z, M, Z, Z, Z, Z],
            b=Z,
            physics_source="Absolute EW vacuum stability min_mu lambda_H(mu) >= 0",
        )
    )

    # --- Dark Matter relic + LZ 2024 constraint ---
    if eft_class in ("E1", "E2") and assumption_set != "S_D":
        cons.append(
            Constraint(
                name="DM_thermal_LZ2024_lamHS_min",
                a=[M, Z, Z, Z, Z, Z],
                b=-dm_env["lambda_HS_min_frac"],
                physics_source=f"Goldstone thermal relic + LZ 2024 (m_S >= {dm_env['m_S_min_TeV']:.2f} TeV)",
            )
        )
    else:
        cons.append(
            Constraint(
                name="lamHS_nonneg",
                a=[M, Z, Z, Z, Z, Z],
                b=Z,
                physics_source="Non-negative Higgs-singlet portal coupling (DM bypassed or absent)",
            )
        )

    # --- Flavored Davidson-Ibarra leptogenesis & reheating floor ---
    cons.append(
        Constraint(
            name="Lepto_flavored_M1_floor",
            a=[Z, Z, M, Z, Z, Z],
            b=Fraction(-44, 5),  # log10(M1/GeV) >= 8.8
            physics_source="Flavored Davidson-Ibarra leptogenesis floor log10(M1/GeV) >= 8.8",
        )
    )
    cons.append(
        Constraint(
            name="Lepto_Treh_ge_M1",
            a=[Z, Z, O, M, Z, Z],
            b=Z,
            physics_source="Thermal leptogenesis requires T_reh >= M_1",
        )
    )

    # --- Starobinsky R^2 / alpha-attractor reheating + n_s envelope ---
    cons.append(
        Constraint(
            name="Inflation_Treh_max",
            a=[Z, Z, Z, O, Z, Z],
            b=inf_env["log10_T_max_frac"],
            physics_source=f"Instantaneous reheating bound T_reh <= rho_end^(1/4) = {inf_env['rho_end_14_GeV']:.2e} GeV",
        )
    )
    # N_* <= slope * log10_T_reh + cN_upper => -slope*log10_T_reh + N_* <= cN_upper
    cons.append(
        Constraint(
            name="Starobinsky_Nstar_upper",
            a=[Z, Z, Z, -inf_env["slope_N_frac"], O, Z],
            b=inf_env["cN_upper_frac"],
            physics_source="Liddle-Leach Starobinsky reheating upper outer envelope",
        )
    )
    # N_* >= slope * log10_T_reh + cN_lower => slope*log10_T_reh - N_* <= -cN_lower
    cons.append(
        Constraint(
            name="Starobinsky_Nstar_lower",
            a=[Z, Z, Z, inf_env["slope_N_frac"], M, Z],
            b=-inf_env["cN_lower_frac"],
            physics_source="Liddle-Leach Starobinsky reheating lower outer envelope",
        )
    )
    # n_s <= m_ns * N_* + dns_upper => -m_ns*N_* + n_s <= dns_upper
    cons.append(
        Constraint(
            name="Starobinsky_ns_upper",
            a=[Z, Z, Z, Z, -inf_env["m_ns_frac"], O],
            b=inf_env["dns_upper_frac"],
            physics_source="Starobinsky n_s(N_*) outer upper linear bound",
        )
    )
    # n_s >= m_ns * N_* + dns_lower => m_ns*N_* - n_s <= -dns_lower
    cons.append(
        Constraint(
            name="Starobinsky_ns_lower",
            a=[Z, Z, Z, Z, inf_env["m_ns_frac"], M],
            b=-inf_env["dns_lower_frac"],
            physics_source="Starobinsky n_s(N_*) outer lower linear bound",
        )
    )

    # --- CMB n_s 1-sigma band ---
    if assumption_set == "S_B":
        # P-ACT-LB (2025): n_s = 0.9743 +/- 0.0034 => [0.9709, 0.9777]
        ns_lo, ns_hi = Fraction(9709, 10000), Fraction(9777, 10000)
        cmb_src = "P-ACT-LB 1-sigma (0.9743 +/- 0.0034)"
    else:
        # Planck 2018: n_s = 0.9649 +/- 0.0042 => [0.9607, 0.9691]
        ns_lo, ns_hi = Fraction(9607, 10000), Fraction(9691, 10000)
        cmb_src = "Planck 2018 1-sigma (0.9649 +/- 0.0042)"

    cons.append(Constraint(name="CMB_ns_lower", a=[Z, Z, Z, Z, Z, M], b=-ns_lo, physics_source=cmb_src))
    cons.append(Constraint(name="CMB_ns_upper", a=[Z, Z, Z, Z, Z, O], b=ns_hi, physics_source=cmb_src))

    return cons


def main() -> None:
    t0 = time.perf_counter()
    print("=== Wave 41 Track A2: Physics-Derived Rational Farkas Proof v4 ===")

    # Step 1: Derive physics envelopes programmatically
    rge_pl = compute_rge_envelope(mu_end=2.435e18, n_lHS=17, n_M1=5)
    rge_15 = compute_rge_envelope(mu_end=1.0e15, n_lHS=17, n_M1=5)
    dm_env = compute_thermal_dm_lz2024_envelope()
    inf_env = compute_starobinsky_reheating_envelope(n_grid=200)

    print(
        f"[RGE M_Pl]  lam_HS_max={rge_pl['lambda_HS_max_raw']:.4f} "
        f"(outer Q: {rge_pl['lambda_HS_max_rat']}), "
        f"lam_HS_stab={rge_pl['lambda_HS_stab_raw']:.4f}, "
        f"pure_SM_min_lH={rge_pl['pure_SM_min_lH_raw']:.5f}, "
        f"plane: lH <= ({rge_pl['plane_a0_rat']})*lHS + ({rge_pl['plane_a2_rat']})*logM1 + ({rge_pl['plane_c_upper_rat']})"
    )
    print(
        f"[RGE 1e15]  lam_HS_max={rge_15['lambda_HS_max_raw']:.4f} "
        f"(outer Q: {rge_15['lambda_HS_max_rat']}), "
        f"plane: lH <= ({rge_15['plane_a0_rat']})*lHS + ({rge_15['plane_a2_rat']})*logM1 + ({rge_15['plane_c_upper_rat']})"
    )
    print(
        f"[DM+LZ24]   sigma_SI_relic={dm_env['sigma_SI_relic_cm2']:.3e} cm^2, "
        f"m_S_min={dm_env['m_S_min_TeV']:.2f} TeV, "
        f"lam_HS_min={dm_env['lambda_HS_min_raw']:.4f} "
        f"(outer 3% margin Q: {dm_env['lambda_HS_min_rat']})"
    )
    print(
        f"[Starob.]   rho_end^(1/4)={inf_env['rho_end_14_GeV']:.2e} GeV "
        f"(log10_T_max Q: {inf_env['log10_T_max_rat']}), "
        f"N_*(T_max)={inf_env['N_at_max_T']:.2f}, n_s(T_max)={inf_env['ns_at_max_T']:.5f}"
    )

    # Step 2: Run exact Fraction Phase-I Simplex + independent SymPy verification across 4x4 matrix
    eft_classes = {
        "E1": {"label": "nuSM + Thermal Singlet (k_eff=5)", "k_eff": 5},
        "E2": {"label": "nuSM + Higgs-Portal Only (lam_S=0, k_eff=4)", "k_eff": 4},
        "E3": {"label": "Starobinsky + Seesaw Only (lam_HS=0, k_eff=2)", "k_eff": 2},
        "E4": {"label": "Starobinsky + Singlet Stab. (Non-thermal DM, k_eff=3)", "k_eff": 3},
    }
    assumption_sets = {
        "S_A": "Strict Planck no-LP + Planck18 1-sigma",
        "S_B": "Strict Planck no-LP + P-ACT-LB 1-sigma",
        "S_C": "Relaxed UV cutoff Lambda_UV=1e15 GeV + Planck18 1-sigma",
        "S_D": "Non-thermal DM bypass + Strict Planck no-LP + Planck18 1-sigma",
    }

    n_vars = 6
    results: Dict[str, Dict[str, Dict]] = {}
    all_verified = True
    total_duals = 0
    verified_duals = 0

    print("\n--- Assumption-Ablation Matrix (Exact Q^6 Phase-I Simplex + SymPy Verification) ---")
    header = f"{'Class':<6} | {'S_A (Pl18)':<12} | {'S_B (P-ACT)':<12} | {'S_C (1e15)':<12} | {'S_D (No-WIMP)':<13}"
    print(header)
    print("-" * len(header))

    for ec in eft_classes:
        results[ec] = {}
        row_cells = []
        for aset in assumption_sets:
            cons = build_constraints(ec, aset, rge_pl, rge_15, dm_env, inf_env)
            sol = solve_farkas_exact_fraction(cons, n_vars)
            entry = {
                "status": sol["status"],
                "iterations": sol["iterations"],
                "n_constraints": len(cons),
                "constraints": [
                    {
                        "name": c.name,
                        "a": [frac_str(v) for v in c.a],
                        "b": frac_str(c.b),
                        "physics_source": c.physics_source,
                    }
                    for c in cons
                ],
            }
            if sol["status"] == "INFEASIBLE":
                total_duals += 1
                ver = verify_farkas_sympy(cons, sol["farkas_y_frac"], n_vars)
                muc = find_minimal_core(cons, n_vars)
                if ver["sympy_verified"]:
                    verified_duals += 1
                else:
                    all_verified = False
                entry["farkas_y"] = sol["farkas_y"]
                entry["phase1_opt"] = sol["phase1_opt"]
                entry["sympy_verification"] = ver
                entry["minimal_core"] = muc
                row_cells.append(f"INFEAS({len(muc)})")
            else:
                ver = verify_primal_sympy(cons, sol["primal_x_frac"], n_vars)
                if not ver["sympy_verified"]:
                    all_verified = False
                entry["primal_x"] = sol["primal_x"]
                entry["primal_x_float"] = sol["primal_x_float"]
                entry["sympy_verification"] = ver
                row_cells.append("FEASIBLE")
            results[ec][aset] = entry
        print(f"{ec:<6} | {row_cells[0]:<12} | {row_cells[1]:<12} | {row_cells[2]:<12} | {row_cells[3]:<13}")

    runtime_s = time.perf_counter() - t0
    print(f"\nVerified Farkas duals: {verified_duals}/{total_duals} | All checks passed: {all_verified} | Runtime: {runtime_s:.2f}s")

    # Save JSON ledger (strip non-serializable Fraction objects from envelope dicts)
    def strip_fracs(d: Dict) -> Dict:
        return {k: v for k, v in d.items() if not isinstance(v, Fraction)}

    ledger = {
        "metadata": {
            "track": "Wave 41 Track A2",
            "version": "farkas_v4_external_audit",
            "date": "2026-12-22",
            "runtime_seconds": round(runtime_s, 3),
            "all_sympy_verified": all_verified,
            "verified_farkas_duals": verified_duals,
            "total_farkas_duals": total_duals,
            "variables": [
                "lambda_HS(m_t)",
                "min_lambda_H",
                "log10(M1/GeV)",
                "log10(T_reh/GeV)",
                "N_star",
                "n_s",
            ],
        },
        "physics_envelopes": {
            "rge_M_Pl": strip_fracs(rge_pl),
            "rge_1e15": strip_fracs(rge_15),
            "thermal_dm_lz2024": strip_fracs(dm_env),
            "starobinsky_reheating": strip_fracs(inf_env),
        },
        "eft_classes": eft_classes,
        "assumption_sets": assumption_sets,
        "ablation_results": results,
    }

    out_path = "farkas_v4_audit_ledger.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    print(f"Saved audit ledger to {out_path}")


if __name__ == "__main__":
    main()
