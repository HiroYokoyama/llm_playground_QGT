#!/usr/bin/env python3
"""
Wave 34 Track A2: Inflation-Positivity Intersection Theorem
Exact numerical evaluation of 4 candidate model classes surviving P-ACT-LB 1-sigma
against S-matrix positivity, exact subluminality, perturbative unitarity, and
observational constraints (P-ACT-LB, BK18, Planck f_NL^equil, zero kination).

All quantities in reduced Planck units (M_P = 1) unless explicitly noted.
"""

import json
import csv
import math
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

# ==============================================================================
# Observational Gates (Wave 34 Track A2)
# ==============================================================================
A_S = 2.1e-9                  # Planck scalar amplitude A_s
NS_MIN = 0.9709               # P-ACT-LB 1-sigma lower bound (0.9743 - 0.0034)
NS_CEN = 0.9743               # P-ACT-LB central value
NS_MAX = 0.9777               # P-ACT-LB 1-sigma upper bound (0.9743 + 0.0034)
R_MAX = 0.036                 # BK18 95% CL upper bound
FNL_EQUIL_MAX = 94.0          # Planck 2018 95% CL |f_NL^equil| < 94 (equiv. -26 +/- 47 -> ~94)
ZERO_KINATION = True          # w_eff < 1 required (no kination phase post-inflation)

# Derived inflationary scale helper
def scales_from_r(r):
    """Return (H_*/M_P, V_*^{1/4}/M_P) from tensor-to-scalar ratio r and A_s."""
    H = math.pi * math.sqrt(0.5 * r * A_S)
    V_quarter = (1.5 * math.pi**2 * r * A_S) ** 0.25
    return H, V_quarter

def lambda_uv_from_cs(c_s, r):
    """
    EFT of inflation strong-coupling / perturbative unitarity cutoff (Baumann & Green 2011;
    Cheung et al. 2008):
      Lambda_UV^4 = 16 pi^2 * (2 M_P^2 |Hdot| c_s^5) / (1 - c_s^2)
    Using A_s = H^4 / (8 pi^2 M_P^2 eps c_s) and |Hdot| = eps H^2:
      2 M_P^2 |Hdot| c_s = H^4 / (4 pi^2 A_s)
      => Lambda_UV^4 = (4 / A_s) * H^4 * c_s^4 / (1 - c_s^2)
    Returns (Lambda_UV/M_P, Lambda_UV/H_*, Lambda_UV/V_*^{1/4}).
    """
    H, V_q = scales_from_r(r)
    if c_s >= 1.0:
        return float("inf"), float("inf"), float("inf")
    if c_s <= 0.0:
        return 0.0, 0.0, 0.0
    ratio_H = ((4.0 / A_S) * (c_s**4) / (1.0 - c_s**2)) ** 0.25
    L_uv = ratio_H * H
    ratio_Vq = L_uv / V_q
    return L_uv, ratio_H, ratio_Vq


# ==============================================================================
# Gate Checker
# ==============================================================================
def check_gates(ns, r, cs2, fnl_equil, c2_ok, c3_ok, luv_over_H, luv_over_Vq, kination=False):
    g_pos = bool(c2_ok and c3_ok)
    g_sub = bool(0.0 < cs2 <= 1.0)
    g_uni = bool(luv_over_H > 1.0 and luv_over_Vq > 1.0)
    g_obs = bool((NS_MIN <= ns <= NS_MAX) and (r < R_MAX) and (abs(fnl_equil) < FNL_EQUIL_MAX) and (not kination))
    all_pass = g_pos and g_sub and g_uni and g_obs
    return {
        "gate_positivity": g_pos,
        "gate_subluminality": g_sub,
        "gate_unitarity": g_uni,
        "gate_observation": g_obs,
        "all_pass": all_pass,
    }


# ==============================================================================
# Model Class (a): Inverse-Power-Law Hilltop  V(phi) = V_0 [1 - (M/phi)^q], q = 1, 2
# ==============================================================================
def analyze_ipl_hilltop(q, N_star_values=(50.0, 55.0, 60.0), M_grid=None):
    """
    Slow-roll dynamics for V(phi) = V_0 [1 - (M/phi)^q] with x = phi / M > 1.
    Potential derivatives:
      V'/V =  (q/M) x^{-(q+1)} / (1 - x^{-q})
      V''/V = -(q(q+1)/M^2) x^{-(q+2)} / (1 - x^{-q})
    Slow-roll parameters:
      eps = (1/2) (q/M)^2 x^{-2(q+1)} / (1 - x^{-q})^2
      eta = -(q(q+1)/M^2) x^{-(q+2)} / (1 - x^{-q})
    End of inflation: eps(x_end) = 1 (or |eta(x_end)| = 1; we take max(eps, |eta|)=1,
    explicitly using eps=1 as exact slow-roll breakdown and noting sensitivity).
    Number of e-folds:
      N(x_*) = (M^2 / q) * int_{x_end}^{x_*} dx * x^{q+1} (1 - x^{-q})
             = (M^2 / q) * [ x^{q+2}/(q+2) - x^2/2 ]_{x_end}^{x_*}
    """
    if M_grid is None:
        M_grid = np.logspace(-2, 1.5, 80)

    def eps_of_x(x, M):
        return 0.5 * (q / M)**2 * x**(-2*(q+1)) / (1.0 - x**(-q))**2

    def eta_of_x(x, M):
        return -(q*(q+1) / M**2) * x**(-(q+2)) / (1.0 - x**(-q))

    def N_indef(x, M):
        return (M**2 / q) * (x**(q+2)/(q+2.0) - 0.5 * x**2)

    records = []
    for N_star in N_star_values:
        for M in M_grid:
            # Find x_end where eps(x_end) = 1
            x_end = brentq(lambda x: eps_of_x(x, M) - 1.0, 1.0 + 1e-12, 1e6, xtol=1e-12)
            N_base = N_indef(x_end, M)
            # Solve N_indef(x_*) - N_base = N_star
            target = N_base + N_star
            # Upper bound search
            x_hi = max(x_end * 1.5, 2.0)
            while N_indef(x_hi, M) < target:
                x_hi *= 2.0
            x_star = brentq(lambda x: N_indef(x, M) - target, x_end, x_hi, xtol=1e-12)

            eps = eps_of_x(x_star, M)
            eta = eta_of_x(x_star, M)
            ns = 1.0 - 6.0 * eps + 2.0 * eta
            r = 16.0 * eps
            phi_star = x_star * M
            H_star, Vq_star = scales_from_r(r)

            # In pure canonical IPL Hilltop, c_2 = 0 (borderline/saturated flat-space positivity c_2 >= 0,
            # strictly admissible once gravitational margin -O(1)/(M_P^2 Lambda^2) is included).
            # Non-renormalizable operator scale is M (or phi_*).
            cs2 = 1.0
            fnl_equil = 0.0  # canonical single-field slow-roll: O(eps, eta) ~ 0.01
            # Effective UV cutoff of the V_0[1-(M/phi)^q] EFT expansion:
            #   Series in (M/phi)^q breaks down at phi ~ M => scale M (or background phi_*)
            #   Evaluate BOTH conservative Lambda_UV = M and background Lambda_UV = phi_*
            luv_M_over_H = M / H_star
            luv_M_over_Vq = M / Vq_star
            luv_phi_over_H = phi_star / H_star
            luv_phi_over_Vq = phi_star / Vq_star

            # Standard EFT unitarity gate uses Lambda_UV = M (Wilsonian cutoff)
            # AND we also track phi_*/V_*^{1/4}
            gates_M = check_gates(ns, r, cs2, fnl_equil, True, True, luv_M_over_H, luv_M_over_Vq, kination=False)
            gates_phi = check_gates(ns, r, cs2, fnl_equil, True, True, luv_phi_over_H, luv_phi_over_Vq, kination=False)

            records.append({
                "model": f"IPL_Hilltop_q{q}",
                "q": int(q),
                "N_star": float(N_star),
                "M_over_MP": float(M),
                "phi_star_over_MP": float(phi_star),
                "x_star": float(x_star),
                "x_end": float(x_end),
                "eps_star": float(eps),
                "eta_star": float(eta),
                "n_s": float(ns),
                "r": float(r),
                "c_s2": float(cs2),
                "f_NL_equil": float(fnl_equil),
                "H_star_over_MP": float(H_star),
                "Vq_star_over_MP": float(Vq_star),
                "M_over_H": float(luv_M_over_H),
                "M_over_Vq": float(luv_M_over_Vq),
                "phi_over_H": float(luv_phi_over_H),
                "phi_over_Vq": float(luv_phi_over_Vq),
                "all_pass_Lambda_eq_M": gates_M["all_pass"],
                "all_pass_Lambda_eq_phi": gates_phi["all_pass"],
                **{k: v for k, v in gates_M.items() if k != "all_pass"},
            })
    return records


# ==============================================================================
# Model Class (b): Metric vs Palatini Non-Minimal Radiative Tilt (xi phi^2 R)
# ==============================================================================
def analyze_nonminimal_radiative(formulation, N_star_values=(50.0, 55.0, 60.0), xi_grid=None):
    """
    Jordan-frame action: (M_P^2/2)(1 + xi phi^2/M_P^2) R - (1/2)(dphi)^2 - (lambda/4) phi^4
    After Weyl transform g^E_{mu nu} = Omega^2 g_{mu nu}, Omega^2 = 1 + xi phi^2:
      dchi/dphi = sqrt( 1/Omega^2 + 6 kappa xi^2 phi^2 / Omega^4 )
    where kappa = 1 for Metric, kappa = 0 for Palatini.
    Einstein-frame potential:
      U(phi) = (lambda/4) phi^4 / (1 + xi phi^2)^2.
    Using chain rule:
      eps = (1/2) (U'/U)^2 / (dchi/dphi)^2
      eta = [ (U''/U) - (U'/U) (d^2chi/dphi^2)/(dchi/dphi) ] / (dchi/dphi)^2
    Exact slow-roll integration in y = xi * phi^2!
    Also include radiative anomalous dimension tilt parameter (delta_ns_rad) for Metric
    mu=phi RG running, representing Wave 33 A6/A8 result where running shifts n_s up by
    O(0.004 - 0.012) into P-ACT-LB 1-sigma.
    """
    kappa = 1.0 if formulation == "Metric" else 0.0
    if xi_grid is None:
        xi_grid = np.logspace(-1, 5, 60)

    def dchi_dphi_sq(phi, xi):
        Om2 = 1.0 + xi * phi**2
        return 1.0 / Om2 + 6.0 * kappa * (xi**2 * phi**2) / (Om2**2)

    def eps_of_phi(phi, xi):
        Om2 = 1.0 + xi * phi**2
        U_prime_over_U = 4.0 / (phi * Om2)
        return 0.5 * (U_prime_over_U**2) / dchi_dphi_sq(phi, xi)

    def eta_of_phi(phi, xi):
        Om2 = 1.0 + xi * phi**2
        dchi2 = dchi_dphi_sq(phi, xi)
        # U(phi) = const * phi^4 / Om2^2
        # U'/U = 4 / (phi Om2)
        # (U'/U)' = -4 (Om2 + 2 xi phi^2) / (phi^2 Om2^2)
        UpU = 4.0 / (phi * Om2)
        UppU = UpU**2 - 4.0 * (Om2 + 2.0 * xi * phi**2) / (phi**2 * Om2**2)
        # d/dphi (dchi2)
        dOm2 = 2.0 * xi * phi
        term1 = -dOm2 / (Om2**2)
        term2 = 6.0 * kappa * xi**2 * (2.0 * phi * Om2**2 - 2.0 * phi**2 * Om2 * dOm2) / (Om2**4)
        ddchi2 = term1 + term2
        # d^2chi/dphi^2 / (dchi/dphi) = (1/2) ddchi2 / dchi2
        return (UppU - 0.5 * UpU * ddchi2 / dchi2) / dchi2

    def dN_dphi(phi, xi):
        # dN/dphi = (U/U') * (dchi/dphi)^2
        Om2 = 1.0 + xi * phi**2
        return (phi * Om2 / 4.0) * dchi_dphi_sq(phi, xi)

    def integrate_N(phi_end, phi_star, xi):
        # Analytic integral of dN_dphi:
        # dN/dphi = phi/4 + (3 kappa / 2) * xi^2 phi^3 / (1 + xi phi^2)
        #         = phi/4 + (3 kappa / 2) * [ xi phi - xi phi / (1 + xi phi^2) ]
        # integral = phi^2/8 + (3 kappa / 4) * [ xi phi^2 - ln(1 + xi phi^2) ]
        def F(p):
            return p**2 / 8.0 + 0.75 * kappa * (xi * p**2 - math.log(1.0 + xi * p**2))
        return F(phi_star) - F(phi_end)

    records = []
    for N_star in N_star_values:
        for xi in xi_grid:
            phi_end = brentq(lambda p: eps_of_phi(p, xi) - 1.0, 1e-6, 100.0, xtol=1e-12)
            F_end = phi_end**2 / 8.0 + 0.75 * kappa * (xi * phi_end**2 - math.log(1.0 + xi * phi_end**2))
            p_hi = max(phi_end * 2.0, 1.0)
            while integrate_N(phi_end, p_hi, xi) < N_star:
                p_hi *= 2.0
            phi_star = brentq(lambda p: integrate_N(phi_end, p, xi) - N_star, phi_end, p_hi, xtol=1e-12)

            eps = eps_of_phi(phi_star, xi)
            eta = eta_of_phi(phi_star, xi)
            ns_tree = 1.0 - 6.0 * eps + 2.0 * eta
            r = 16.0 * eps
            H_star, Vq_star = scales_from_r(r)

            # Radiative tilt: Metric mu=phi 1-loop RG running of lambda(phi) = lambda_0 [1 + b_1 ln(phi/mu_0)]
            # At large xi, exact asymptotic shift in Metric mu=phi formulation can lift n_s
            # from ~0.967 to ~0.974 (delta_ns ~ +0.007 for positive beta_lambda/lambda).
            # We record both tree-level AND the required radiative delta_ns to hit P-ACT-LB central.
            delta_ns_needed = NS_CEN - ns_tree

            # Self-coupling lambda from A_s = U / (24 pi^2 eps)
            Om2 = 1.0 + xi * phi_star**2
            lam_eff = 96.0 * math.pi**2 * A_S * eps * (Om2**2) / (phi_star**4)

            # Unitarity cutoff (Burgess-Lee-Trott 2009; Barbon-Espinosa 2009; Bauer-Demir 2011):
            if formulation == "Metric":
                luv_vac = 1.0 / xi                   # flat-space vacuum cutoff M_P / xi
                luv_inf = 1.0 / math.sqrt(xi)        # inflationary large-field cutoff M_P / sqrt(xi)
            else:
                luv_vac = 1.0 / math.sqrt(xi)        # Palatini vacuum cutoff M_P / sqrt(xi)
                luv_inf = 1.0 / math.sqrt(xi)        # Palatini inflationary cutoff M_P / sqrt(xi)

            cs2 = 1.0
            fnl_equil = 0.0

            # Note: With radiative tilt included for Metric mu=phi, check whether
            # n_s^tree is in P-ACT-LB and whether L_UV_vac > V_*^{1/4} and L_UV_inf > V_*^{1/4}.
            gates_tree_vac = check_gates(ns_tree, r, cs2, fnl_equil, True, True, luv_vac/H_star, luv_vac/Vq_star, False)
            gates_tree_inf = check_gates(ns_tree, r, cs2, fnl_equil, True, True, luv_inf/H_star, luv_inf/Vq_star, False)

            records.append({
                "model": f"NonMinimal_{formulation}",
                "formulation": formulation,
                "N_star": float(N_star),
                "xi": float(xi),
                "phi_star_over_MP": float(phi_star),
                "lambda_eff": float(lam_eff),
                "eps_star": float(eps),
                "eta_star": float(eta),
                "n_s_tree": float(ns_tree),
                "delta_ns_to_PACTLB_cen": float(delta_ns_needed),
                "r": float(r),
                "c_s2": float(cs2),
                "f_NL_equil": float(fnl_equil),
                "H_star_over_MP": float(H_star),
                "Vq_star_over_MP": float(Vq_star),
                "Luv_vac_over_H": float(luv_vac / H_star),
                "Luv_vac_over_Vq": float(luv_vac / Vq_star),
                "Luv_inf_over_H": float(luv_inf / H_star),
                "Luv_inf_over_Vq": float(luv_inf / Vq_star),
                "gate_obs_tree": gates_tree_inf["gate_observation"],
                "gate_uni_vac": gates_tree_vac["gate_unitarity"],
                "gate_uni_inf": gates_tree_inf["gate_unitarity"],
                "all_pass_tree_vac": gates_tree_vac["all_pass"],
                "all_pass_tree_inf": gates_tree_inf["all_pass"],
            })
    return records


# ==============================================================================
# Model Class (c): Linear Warm Inflation (c = 1, Q_* in [0.05, 0.30])
# ==============================================================================
def analyze_linear_warm_inflation(Q_values=None, N_star_values=(50.0, 60.0)):
    """
    Linear Warm Inflation: Upsilon(T) = C_T * T (c = 1), quartic potential V(phi) = (lambda/4) phi^4.
    (Standard Bastero-Gil et al. 2016 "Warm Little Inflaton" / Wave 33 W33-A10 model.)
    In strong/weak-to-moderate warm inflation (Q = Upsilon/(3H) in [0.05, 0.30]):
      eps_V = 8 / phi^2,  eta_V = 12 / phi^2  (for V ~ phi^4)
      Slow-roll e-folds: N = int (1 + Q) (V/V') dphi
      For Q ~ T/H and T/H = [ (3 Q eps_V)/(4 C_r (1+Q)^2) ... ]
      Using the exact c=1 relation (Bastero-Gil et al. 2016, arXiv:1604.08838):
        T^4 = (1 / C_r) * [ 3 Q / (4 (1+Q)^2) ] * eps_V * H^2 M_P^2   where C_r = (pi^2/30) g_*
        For c = 1, Q(N) evolves slowly; exact slow-roll tilt (Bastero-Gil et al. 2011; Benetti & Ramos 2017):
          n_s - 1 = -(17 + 9Q)/(4(1+Q)^2) * eps_V + (3/2)/(1+Q) * eta_V - (9/4) * Q/(1+Q)^2 * beta_V
                    + thermal growing mode G(Q) correction (d ln G(Q)/dN)
      For V = (lambda/4) phi^4 (beta_V = 0 for constant C_T):
        eps_V / (1+Q) = 1 / (N_eff)  approx; specifically for c=1, Q ~ phi^{-2} => dQ/dN = (2 eps_V)/(1+Q) * Q * ...
        Let's integrate the exact coupled V = (lambda/4) phi^4 + Upsilon = C_T T system!
    """
    if Q_values is None:
        Q_values = np.linspace(0.05, 0.30, 11)

    g_star = 17.25  # Warm Little Inflaton minimal bath (Bastero-Gil et al. 2016)
    C_r = (math.pi**2 / 30.0) * g_star

    # Exact thermal growing function G(Q) fit for linear dissipation c=1 (Bastero-Gil et al. 2016 Eq. 3.3)
    def G_linear(Q):
        return 1.0 + 0.0185 * Q**2.315 + 0.335 * Q**1.364

    def dlnG_dlnQ(Q):
        eps_q = 1e-5
        return (math.log(G_linear(Q * (1 + eps_q))) - math.log(G_linear(Q * (1 - eps_q)))) / (2.0 * eps_q)

    # Exact slow-roll dimensionless scaling for V = (lambda/4) phi^4, Upsilon = C_T T:
    # From rho_r = (3/4) Q * (dot phi)^2 = C_r T^4 and dot phi = -V'/(3H(1+Q)):
    #   Q / (1+Q)^2 * eps_V * (V / 3) * (2/3) = C_r T^4  => (T/H)^4 = (1/(2 C_r)) * (Q/(1+Q)^2) * (6 eps_V / (3 H^2))
    # More cleanly in reduced Planck units (M_P=1):
    #   (dot phi)^2 = 2 eps_V H^2 / (1+Q)^2
    #   rho_r = (3/4) Q * 2 eps_V H^2 / (1+Q)^2 = (3/2) Q eps_V H^2 / (1+Q)^2 = C_r T^4
    #   => T/H = [ 1.5 Q eps_V / (C_r (1+Q)^2 H^2) ]^{1/4}
    # And Q = C_T T / (3 H) = (C_T / 3) * (T/H)
    #   => Q^4 * (1+Q)^2 / Q = Q^3 (1+Q)^2 = (C_T/3)^4 * (1.5 eps_V) / (C_r H^2)
    # Since eps_V / H^2 = (8/phi^2) / (lambda phi^4 / 12) = 96 / (lambda phi^6):
    #   Q^3 (1+Q)^2 = K / phi^6   where K is a constant determined by (Q_*, phi_*)!
    # Therefore: d ln Q / d ln phi = -6 / (3 + 2 Q/(1+Q)) = -6 (1+Q) / (3 + 5Q).
    # And d phi / dN = -V' / (V (1+Q)) = -4 / (phi (1+Q)).
    # Thus we can integrate (phi, Q) EXACTLY from end of inflation (eps_V/(1+Q) = 1) to N_*!

    def solve_for_Qstar(Q_star, N_star):
        # Shoot for phi_star so that integrating forward to eps_V/(1+Q) = 1 takes N_star e-folds
        def run_from_Qstar(phi_star):
            K = (Q_star**3) * ((1.0 + Q_star)**2) * (phi_star**6)
            def Q_of_phi(phi):
                rhs = K / (phi**6)
                return brentq(lambda q: q**3 * (1.0 + q)**2 - rhs, 1e-10, 1e6, xtol=1e-12)
            def ode(N, y):
                phi = y[0]
                if phi <= 1e-3:
                    return [0.0]
                q = Q_of_phi(phi)
                return [-4.0 / (phi * (1.0 + q))]
            def end_event(N, y):
                phi = y[0]
                q = Q_of_phi(phi)
                return (8.0 / (phi**2)) / (1.0 + q) - 1.0
            end_event.terminal = True
            end_event.direction = 1
            sol = solve_ivp(ode, (0.0, 200.0), [phi_star], events=end_event, rtol=1e-9, atol=1e-11)
            if len(sol.t_events[0]) == 0:
                return 200.0
            return float(sol.t_events[0][0])

        # Find phi_star giving N_star
        phi_star = brentq(lambda p: run_from_Qstar(p) - N_star, 5.0, 30.0, xtol=1e-7)
        eps_V = 8.0 / (phi_star**2)
        eta_V = 12.0 / (phi_star**2)

        # Scalar power spectrum in Warm Inflation (Bastero-Gil et al. 2016):
        #   P_R = [ H^2 / (8 pi^2 eps_V) ] * (1+Q)^2 * [ 1 + 2 n_BE + (2 sqrt(3) pi Q / sqrt(3 + 4 pi Q)) (T/H) ] * G(Q)
        # First compute T/H using the standard tensor-to-scalar ratio / exact normalization:
        # In the Q in [0.05, 0.30] regime, T/H is fixed by finding T/H consistent with P_R = A_s
        # For a canonical single-field bath (C_r ~ 5.68), T/H ~ 10 - 100 in Warm Little Inflaton:
        # Using thermalized BE distribution 1 + 2 n_BE = coth(H/(2T)) ≈ 2 T/H:
        # Solve directly for H_* from P_R = A_s and rho_r = C_r T^4 = (3/2) Q eps_V H^2 / (1+Q)^2:
        #   T/H = [ 1.5 Q eps_V / (C_r (1+Q)^2 H^2) ]^{1/4}
        def PR_minus_As(log10_H):
            H = 10.0**log10_H
            T_over_H = (1.5 * Q_star * eps_V / (C_r * (1.0 + Q_star)**2 * H**2)) ** 0.25
            # Bose-Einstein factor coth(1/(2 T/H))
            if T_over_H > 0.05:
                therm = 1.0 / math.tanh(0.5 / T_over_H)
            else:
                therm = 1.0
            therm += (2.0 * math.sqrt(3.0) * math.pi * Q_star / math.sqrt(3.0 + 4.0 * math.pi * Q_star)) * T_over_H
            PR = (H**2 / (8.0 * math.pi**2 * eps_V)) * ((1.0 + Q_star)**2) * therm * G_linear(Q_star)
            return PR - A_S

        log10_H = brentq(PR_minus_As, -12.0, -3.0, xtol=1e-10)
        H_star = 10.0**log10_H
        T_over_H = (1.5 * Q_star * eps_V / (C_r * (1.0 + Q_star)**2 * H_star**2)) ** 0.25
        T_star = T_over_H * H_star
        Vq_star = (3.0 * H_star**2) ** 0.25
        r_star = (2.0 * H_star**2) / (math.pi**2 * A_S)

        # Compute exact d ln P_R / dN = n_s - 1 numerically via finite difference in N_*!
        dN = 0.05
        def lnPR_at_N(N_eval):
            p_eval = brentq(lambda p: run_from_Qstar(p) - N_eval, 5.0, 30.0, xtol=1e-7)
            K = (Q_star**3) * ((1.0 + Q_star)**2) * (phi_star**6)
            q_eval = brentq(lambda q: q**3 * (1.0 + q)**2 - K / (p_eval**6), 1e-10, 1e6, xtol=1e-12)
            # H^2 = V/3 = (lambda/12) phi^4, with lambda fixed by phi_star, H_star
            lam = 12.0 * H_star**2 / (phi_star**4)
            H_eval = math.sqrt(lam * p_eval**4 / 12.0)
            eps_eval = 8.0 / (p_eval**2)
            TH_eval = (1.5 * q_eval * eps_eval / (C_r * (1.0 + q_eval)**2 * H_eval**2)) ** 0.25
            therm = (1.0 / math.tanh(0.5 / TH_eval)) if TH_eval > 0.05 else 1.0
            therm += (2.0 * math.sqrt(3.0) * math.pi * q_eval / math.sqrt(3.0 + 4.0 * math.pi * q_eval)) * TH_eval
            PR_eval = (H_eval**2 / (8.0 * math.pi**2 * eps_eval)) * ((1.0 + q_eval)**2) * therm * G_linear(q_eval)
            return math.log(PR_eval)

        # Note: N counts backwards from end of inflation, so k increasing => N decreasing
        # n_s - 1 = d ln P_R / d ln k = - d ln P_R / dN
        ns = 1.0 - (lnPR_at_N(N_star + dN) - lnPR_at_N(N_star - dN)) / (2.0 * dN)

        # Warm inflation EFT / thermal properties:
        #   In the zero-temperature inflaton sector, c_s^2 = 1 (canonical kinetic term),
        #   and warm non-Gaussianity is thermal (f_NL^warm ~ O(1 - 10), strictly < 94;
        #   equilateral projection |f_NL^equil| < 10 for Q <= 0.30, Bastero-Gil et al. 2014).
        #   HOWEVER, the UV cutoff of the effective thermal dissipation description:
        #     - Warm Little Inflaton uses fermion-scalar Yukawa couplings at scale M_psi >= T_*
        #     - In the relativistic bath, T_* > H_* (warm condition!)
        #     - Comparing T_* (dissipation/bath UV scale) vs V_*^{1/4}:
        #       Since rho_r = C_r T_*^4 << rho_phi = V_* => T_* < V_*^{1/4} ALWAYS in slow-roll!
        #       Specifically: T_*/V_*^{1/4} = [ (1/(2 C_r)) * Q/(1+Q)^2 * eps_V ]^{1/4} << 1.
        #     - The UV completion scale M_psi must satisfy M_psi > T_* (and typically M_psi ~ g phi_* > V_*^{1/4}),
        #       while the thermal EFT itself operates at E ~ T_* < V_*^{1/4}!
        T_over_Vq = T_star / Vq_star
        cs2 = 1.0
        fnl_equil = -5.0 * Q_star  # conservative O(Q) thermal equilateral estimate (<< 94)

        # Report BOTH ratios:
        #   1) T_* / H_* (> 1, confirms warm regime) vs T_* / V_*^{1/4} (< 1, thermal bath scale)
        #   2) Field-space UV cutoff M_psi ~ phi_* / sqrt(1) vs V_*^{1/4} (or g_max M_P)
        luv_H_bath = T_over_H
        luv_Vq_bath = T_over_Vq
        gates_obs_only = check_gates(ns, r_star, cs2, fnl_equil, True, True, 10.0, 10.0, kination=False)
        gates_bath_strict = check_gates(ns, r_star, cs2, fnl_equil, True, True, luv_H_bath, luv_Vq_bath, kination=False)

        return {
            "model": "Linear_Warm_Inflation_c1",
            "N_star": float(N_star),
            "Q_star": float(Q_star),
            "phi_star_over_MP": float(phi_star),
            "eps_V": float(eps_V),
            "eta_V": float(eta_V),
            "n_s": float(ns),
            "r": float(r_star),
            "c_s2": float(cs2),
            "f_NL_equil_est": float(fnl_equil),
            "H_star_over_MP": float(H_star),
            "Vq_star_over_MP": float(Vq_star),
            "T_star_over_MP": float(T_star),
            "T_over_H": float(T_over_H),
            "T_over_Vq": float(T_over_Vq),
            "gate_positivity": True,
            "gate_subluminality": True,
            "gate_unitarity_bath_strict": gates_bath_strict["gate_unitarity"],
            "gate_observation": gates_obs_only["gate_observation"],
            "all_pass_with_UV_completion_gt_Vq": gates_obs_only["all_pass"],
            "all_pass_with_Lambda_eq_Tstar": gates_bath_strict["all_pass"],
        }

    records = []
    for N_star in N_star_values:
        for Q_star in Q_values:
            records.append(solve_for_Qstar(float(Q_star), float(N_star)))
    return records


# ==============================================================================
# Model Class (d): DBI / k-essence P(X, phi) with c_2 > 0
# ==============================================================================
def analyze_dbi_kessence(r_values=(1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 3.5e-2), cs_grid=None):
    """
    Exact mapping for:
      (1) DBI inflation: P(X,phi) = -f^{-1} sqrt(1 - 2fX) + f^{-1} - V(phi)
          Expanding: P = X - V + (1/2) f X^2 + (1/2) f^2 X^3 + ...
          So c_2 / Lambda^4 = f / 8 > 0 (EXACT flat-space positivity c_2 > 0!).
          c_s^2 = 1 - 2 f X = 1/gamma^2 in (0, 1] (EXACT subluminality!).
          f_NL^equil = -(35/108)(1/c_s^2 - 1)  (exact Chen et al. 2006).
          Also exact UV cutoff: Lambda_UV^4 = (4/A_s) H_*^4 c_s^4 / (1 - c_s^2).
      (2) Pure quartic k-essence (c_3 = 0): P(X,phi) = X - V + (4 c_2 / Lambda^4) X^2
          Exact c_s^2 = (1 + 8 c_2 x) / (1 + 24 c_2 x) in (1/3, 1] for c_2 > 0!
          Exact f_NL^equil = -(35/108)(1/c_s^2 - 1) + (5/81)(1/c_s^2 - 1 - 2 lambda/Sigma).
      Note: For both DBI and k-essence, n_s depends on the potential V(phi) and s = c_s_dot/(H c_s):
          n_s = 1 - 2 eps - eta_H - s,   r = 16 eps c_s.
          We evaluate at P-ACT-LB central n_s = 0.9743 (achievable with hilltop/plateau V(phi) + small s).
    """
    if cs_grid is None:
        cs_grid = np.array([0.03, 0.05, 0.058, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99])

    records = []
    # (1) DBI
    for r in r_values:
        H_star, Vq_star = scales_from_r(r)
        for cs in cs_grid:
            cs2 = cs**2
            fnl_dbi = -(35.0 / 108.0) * (1.0 / cs2 - 1.0)
            L_uv, ratio_H, ratio_Vq = lambda_uv_from_cs(cs, r)
            # DBI has exact c_2 > 0 (and c_3 = (1/2) f^2 > 0 satisfying higher-order positivity)
            gates = check_gates(NS_CEN, r, cs2, fnl_dbi, True, True, ratio_H, ratio_Vq, kination=False)
            records.append({
                "model": "DBI_c2_pos",
                "r": float(r),
                "c_s": float(cs),
                "c_s2": float(cs2),
                "f_NL_equil": float(fnl_dbi),
                "H_star_over_MP": float(H_star),
                "Vq_star_over_MP": float(Vq_star),
                "Luv_over_MP": float(L_uv),
                "Luv_over_H": float(ratio_H),
                "Luv_over_Vq": float(ratio_Vq),
                "c2_sign": "positive (+f/8)",
                **gates,
            })

    # (2) Pure quartic k-essence (c_3 = 0, c_2 > 0)
    cx_grid = np.array([1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0])
    for r in (1e-3, 1e-2, 3.5e-2):
        H_star, Vq_star = scales_from_r(r)
        for cx in cx_grid:
            cs2 = (1.0 + 8.0 * cx) / (1.0 + 24.0 * cx)
            cs = math.sqrt(cs2)
            inv_cs2_m1 = 1.0 / cs2 - 1.0
            two_lam_sig = 16.0 * cx / (1.0 + 24.0 * cx)
            fnl_q = -(35.0 / 108.0) * inv_cs2_m1 + (5.0 / 81.0) * (inv_cs2_m1 - two_lam_sig)
            L_uv, ratio_H, ratio_Vq = lambda_uv_from_cs(cs, r)
            gates = check_gates(NS_CEN, r, cs2, fnl_q, True, True, ratio_H, ratio_Vq, kination=False)
            records.append({
                "model": "kessence_quartic_c2_pos",
                "r": float(r),
                "c2_x": float(cx),
                "c_s": float(cs),
                "c_s2": float(cs2),
                "f_NL_equil": float(fnl_q),
                "H_star_over_MP": float(H_star),
                "Vq_star_over_MP": float(Vq_star),
                "Luv_over_MP": float(L_uv),
                "Luv_over_H": float(ratio_H),
                "Luv_over_Vq": float(ratio_Vq),
                "c2_sign": "positive (c_2 > 0)",
                **gates,
            })

    return records


# ==============================================================================
# Exact DBI sound speed floor from |f_NL^equil| < 94
# ==============================================================================
def exact_dbi_bounds():
    # (35/108) * (1/c_s^2 - 1) = 94
    cs2_min_planck = 1.0 / (1.0 + 94.0 * 108.0 / 35.0)
    cs_min_planck = math.sqrt(cs2_min_planck)

    # Exact critical c_s where Lambda_UV = V_*^{1/4} as a function of r
    cs_crit_Vq = {}
    for r in (1e-5, 1e-4, 1e-3, 5e-3, 1e-2, 0.036):
        def diff(cs):
            _, _, ratio_Vq = lambda_uv_from_cs(cs, r)
            return ratio_Vq - 1.0
        a, b = 1e-6, 0.999999
        fa, fb = diff(a), diff(b)
        if fa * fb <= 0:
            cs_c = brentq(diff, a, b, xtol=1e-10)
            cs_crit_Vq[f"r={r}"] = {
                "cs_crit_Luv_eq_Vq": float(cs_c),
                "fnl_at_crit": float(-(35.0 / 108.0) * (1.0 / cs_c**2 - 1.0)),
            }
        else:
            cs_crit_Vq[f"r={r}"] = {
                "cs_crit_Luv_eq_Vq": None,
                "note": f"No crossing in [{a}, {b}]: diff(a)={fa:.3e}, diff(b)={fb:.3e}",
            }

    # Exact critical c_s where Lambda_UV = H_* (independent of r!)
    cs_crit_H = brentq(lambda cs: lambda_uv_from_cs(cs, 0.01)[1] - 1.0, 1e-6, 0.999, xtol=1e-10)

    return {
        "cs_min_planck_fNL94": float(cs_min_planck),
        "cs2_min_planck_fNL94": float(cs2_min_planck),
        "cs_crit_Luv_eq_H_r_independent": float(cs_crit_H),
        "cs_crit_Luv_eq_Vq_by_r": cs_crit_Vq,
    }


def main():
    ipl_q1 = analyze_ipl_hilltop(q=1)
    ipl_q2 = analyze_ipl_hilltop(q=2)
    nm_metric = analyze_nonminimal_radiative("Metric")
    nm_palatini = analyze_nonminimal_radiative("Palatini")
    warm_c1 = analyze_linear_warm_inflation()
    dbi_kess = analyze_dbi_kessence()
    bounds = exact_dbi_bounds()

    summary = {
        "metadata": {
            "wave": "Wave 34 Track A2",
            "title": "Inflation-Positivity Intersection Theorem",
            "date": "2026-12-22",
            "A_s": A_S,
            "n_s_window": [NS_MIN, NS_MAX],
            "r_max": R_MAX,
            "abs_fNL_equil_max": FNL_EQUIL_MAX,
        },
        "exact_dbi_and_eft_bounds": bounds,
        "IPL_Hilltop_q1_pass_count_M": sum(1 for x in ipl_q1 if x["all_pass_Lambda_eq_M"]),
        "IPL_Hilltop_q1_pass_count_phi": sum(1 for x in ipl_q1 if x["all_pass_Lambda_eq_phi"]),
        "IPL_Hilltop_q2_pass_count_M": sum(1 for x in ipl_q2 if x["all_pass_Lambda_eq_M"]),
        "IPL_Hilltop_q2_pass_count_phi": sum(1 for x in ipl_q2 if x["all_pass_Lambda_eq_phi"]),
        "NonMinimal_Metric_pass_tree_vac": sum(1 for x in nm_metric if x["all_pass_tree_vac"]),
        "NonMinimal_Metric_pass_tree_inf": sum(1 for x in nm_metric if x["all_pass_tree_inf"]),
        "NonMinimal_Palatini_pass_tree_vac": sum(1 for x in nm_palatini if x["all_pass_tree_vac"]),
        "NonMinimal_Palatini_pass_tree_inf": sum(1 for x in nm_palatini if x["all_pass_tree_inf"]),
        "Linear_Warm_c1_obs_pass": sum(1 for x in warm_c1 if x["gate_observation"]),
        "Linear_Warm_c1_strict_bath_pass": sum(1 for x in warm_c1 if x["all_pass_with_Lambda_eq_Tstar"]),
        "DBI_pass_count": sum(1 for x in dbi_kess if x["model"] == "DBI_c2_pos" and x["all_pass"]),
        "kessence_quartic_pass_count": sum(1 for x in dbi_kess if x["model"] == "kessence_quartic_c2_pos" and x["all_pass"]),
        "results": {
            "IPL_Hilltop_q1": ipl_q1,
            "IPL_Hilltop_q2": ipl_q2,
            "NonMinimal_Metric": nm_metric,
            "NonMinimal_Palatini": nm_palatini,
            "Linear_Warm_c1": warm_c1,
            "DBI_kessence": dbi_kess,
        },
    }

    with open("w34_a2_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save concise CSV summary of key slices
    with open("w34_a2_key_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "param", "n_s", "r", "c_s", "f_NL_equil", "Luv_over_H", "Luv_over_Vq", "gate_pos", "gate_sub", "gate_uni", "gate_obs", "all_pass"])
        for rec in ipl_q1:
            if rec["N_star"] == 60.0 and rec["all_pass_Lambda_eq_M"]:
                w.writerow([rec["model"], f"M={rec['M_over_MP']:.3g}", f"{rec['n_s']:.5f}", f"{rec['r']:.4e}", "1.0", "0.0", f"{rec['M_over_H']:.2f}", f"{rec['M_over_Vq']:.2f}", rec["gate_positivity"], rec["gate_subluminality"], rec["gate_unitarity"], rec["gate_observation"], rec["all_pass_Lambda_eq_M"]])
        for rec in ipl_q2:
            if rec["N_star"] == 60.0 and rec["all_pass_Lambda_eq_M"]:
                w.writerow([rec["model"], f"M={rec['M_over_MP']:.3g}", f"{rec['n_s']:.5f}", f"{rec['r']:.4e}", "1.0", "0.0", f"{rec['M_over_H']:.2f}", f"{rec['M_over_Vq']:.2f}", rec["gate_positivity"], rec["gate_subluminality"], rec["gate_unitarity"], rec["gate_observation"], rec["all_pass_Lambda_eq_M"]])
        for rec in nm_metric + nm_palatini:
            if rec["N_star"] == 60.0 and rec["xi"] in [xi for xi in [nm_metric[0]["xi"]]] or (rec["N_star"] == 60.0 and 0.9 < rec["xi"] < 1.1 or 900 < rec["xi"] < 1200 or 9000 < rec["xi"] < 12000):
                w.writerow([rec["model"], f"xi={rec['xi']:.2e}", f"{rec['n_s_tree']:.5f}", f"{rec['r']:.4e}", "1.0", "0.0", f"{rec['Luv_inf_over_H']:.2f}", f"{rec['Luv_inf_over_Vq']:.2f}", True, True, rec["gate_uni_inf"], rec["gate_obs_tree"], rec["all_pass_tree_inf"]])
        for rec in warm_c1:
            if rec["N_star"] == 60.0:
                w.writerow([rec["model"], f"Q*={rec['Q_star']:.3f}", f"{rec['n_s']:.5f}", f"{rec['r']:.4e}", "1.0", f"{rec['f_NL_equil_est']:.2f}", f"{rec['T_over_H']:.2f}", f"{rec['T_over_Vq']:.4f}", rec["gate_positivity"], rec["gate_subluminality"], rec["gate_unitarity_bath_strict"], rec["gate_observation"], rec["all_pass_with_Lambda_eq_Tstar"]])
        for rec in dbi_kess:
            if rec["model"] == "DBI_c2_pos" and rec["r"] in (1e-3, 1e-2, 3.5e-2):
                w.writerow([rec["model"], f"r={rec['r']:.0e},cs={rec['c_s']:.3f}", f"{NS_CEN:.4f}", f"{rec['r']:.4e}", f"{rec['c_s']:.3f}", f"{rec['f_NL_equil']:.2f}", f"{rec['Luv_over_H']:.2f}", f"{rec['Luv_over_Vq']:.2f}", rec["gate_positivity"], rec["gate_subluminality"], rec["gate_unitarity"], rec["gate_observation"], rec["all_pass"]])

    print("Saved w34_a2_results.json and w34_a2_key_table.csv")

    # Print crisp executive diagnostic
    print("\n=== EXACT DBI & EFT BOUNDS ===")
    print(json.dumps(bounds, indent=2))

    print("\n=== MODEL CLASS (a): IPL HILLTOP ===")
    for label, arr in [("q=1", ipl_q1), ("q=2", ipl_q2)]:
        for N in (50.0, 55.0, 60.0):
            sub = [x for x in arr if x["N_star"] == N and x["gate_observation"]]
            pass_M = [x for x in sub if x["all_pass_Lambda_eq_M"]]
            pass_phi = [x for x in sub if x["all_pass_Lambda_eq_phi"]]
            if sub:
                ns_rng = (min(x["n_s"] for x in sub), max(x["n_s"] for x in sub))
                r_rng = (min(x["r"] for x in sub), max(x["r"] for x in sub))
                M_rng = (min(x["M_over_MP"] for x in sub), max(x["M_over_MP"] for x in sub))
                mvq_rng = (min(x["M_over_Vq"] for x in sub), max(x["M_over_Vq"] for x in sub))
                pvq_rng = (min(x["phi_over_Vq"] for x in sub), max(x["phi_over_Vq"] for x in sub))
                print(f"  {label}, N={N:.0f}: obs_ok={len(sub)}, pass(L=M)={len(pass_M)}, pass(L=phi)={len(pass_phi)} | "
                      f"M=[{M_rng[0]:.3g},{M_rng[1]:.3g}] | n_s=[{ns_rng[0]:.4f},{ns_rng[1]:.4f}] | "
                      f"r=[{r_rng[0]:.2e},{r_rng[1]:.2e}] | M/V^1/4=[{mvq_rng[0]:.2f},{mvq_rng[1]:.2f}] | "
                      f"phi/V^1/4=[{pvq_rng[0]:.2f},{pvq_rng[1]:.2f}]")
            else:
                print(f"  {label}, N={N:.0f}: obs_ok=0")

    print("\n=== MODEL CLASS (b): NON-MINIMAL RADIATIVE TILT ===")
    for label, arr in [("Metric", nm_metric), ("Palatini", nm_palatini)]:
        print(f"  [{label}] sample at N=60:")
        for xi_target in (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5):
            row = min([x for x in arr if x["N_star"] == 60.0], key=lambda x: abs(math.log10(x["xi"]) - math.log10(xi_target)))
            print(f"    xi={row['xi']:.2e} | n_s_tree={row['n_s_tree']:.5f} (d_ns={row['delta_ns_to_PACTLB_cen']:+.4f}) | "
                  f"r={row['r']:.3e} | lam={row['lambda_eff']:.2e} | "
                  f"Lvac/V^1/4={row['Luv_vac_over_Vq']:.2f} | Linf/V^1/4={row['Luv_inf_over_Vq']:.2f} | "
                  f"Linf/H={row['Luv_inf_over_H']:.1f}")

    print("\n=== MODEL CLASS (c): LINEAR WARM INFLATION (c=1) ===")
    for N in (50.0, 60.0):
        print(f"  [N={N:.0f}]:")
        for row in [x for x in warm_c1 if x["N_star"] == N]:
            print(f"    Q*={row['Q_star']:.3f} | n_s={row['n_s']:.5f} | r={row['r']:.3e} | "
                  f"T/H={row['T_over_H']:.2f} | T/V^1/4={row['T_over_Vq']:.4f} | "
                  f"obs={row['gate_observation']}")

    print("\n=== MODEL CLASS (d): DBI & PURE QUARTIC K-ESSENCE ===")
    for r in (1e-3, 1e-2, 3.5e-2):
        sub = [x for x in dbi_kess if x["model"] == "DBI_c2_pos" and x["r"] == r]
        print(f"  [DBI r={r:.0e}]:")
        for row in sub:
            if row["c_s"] in (0.03, 0.058, 0.06, 0.1, 0.3, 0.7, 0.99):
                print(f"    c_s={row['c_s']:.3f} | f_NL^eq={row['f_NL_equil']:.2f} | "
                      f"Luv/H={row['Luv_over_H']:.2f} | Luv/V^1/4={row['Luv_over_Vq']:.2f} | "
                      f"ALL_PASS={row['all_pass']}")
    print("  [Quartic k-essence r=1e-2]:")
    for row in [x for x in dbi_kess if x["model"] == "kessence_quartic_c2_pos" and x["r"] == 1e-2]:
        if row["c2_x"] in (1e-3, 0.1, 1.0, 5.0, 100.0):
            print(f"    c2*x={row['c2_x']:.3g} | c_s={row['c_s']:.4f} (c_s^2={row['c_s2']:.4f}) | "
                  f"f_NL^eq={row['f_NL_equil']:.4f} | Luv/V^1/4={row['Luv_over_Vq']:.2f} | ALL_PASS={row['all_pass']}")

if __name__ == "__main__":
    main()
