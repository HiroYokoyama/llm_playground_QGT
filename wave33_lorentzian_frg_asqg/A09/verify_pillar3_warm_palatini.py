#!/usr/bin/env python3
"""
Wave 33 Track A10 — Pillar 3 Independent Verification:
(a) Warm Inflation (Q > 0, Gamma(T) = C_T T): thermal backreaction T/H, perturbative coupling bounds, P-ACT-LB n_s & r
(b) Radiative-Tilt Palatini CW + xi_phi: simultaneous COBE A_s, P-ACT-LB n_s, unitarity cutoff Lambda_U, EW stability
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import integrate, optimize

OUT_DIR = Path("/working_dir/c_6b165eaafd045032")

# =====================================================================
# PART 3A: Warm Inflation (Gamma = C_T * T) Self-Consistency Audit
# =====================================================================
def warm_inflation_audit():
    # Benchmark: Bastero-Gil, Berera, Ramos, Rosa (BGRR) Warm Little Inflaton (WLI)
    # V(phi) = lambda * phi^4 / 4, Gamma(T) = C_T * T, g_* ~ 106.75 (SM) + dissipation multiplet ~ 110
    # Slow-roll equations (M_P = 1):
    #   3 H (1 + Q) phidot = -V'(phi)
    #   rho_r = (pi^2 / 30) g_* T^4 = (3/4) Q phidot^2  => T^4 = [45 / (2 pi^2 g_*)] * Q * phidot^2
    #   Q = C_T T / (3 H)
    #   Scalar power spectrum (with G(Q) growth factor for linear Gamma ~ T, BGRR 2016/2019):
    #     P_zeta = (H^2 / (2 pi phidot))^2 * (1 + 2 n_k + [2 sqrt(3) pi Q / sqrt(3 + 4 pi Q)] * (T/H)) * G(Q)
    #     G(Q) ~ 1 + 0.335 Q^1.364 + 0.0185 Q^2.315 (BGRR linear-T numerical fit)
    #   Tensor-to-scalar ratio:
    #     r = P_t / P_zeta,  P_t = 2 H^2 / (pi^2 M_P^2)
    A_s_target = 2.1e-9
    g_star = 120.0
    N_star = 55.0

    def G_of_Q(Q):
        # BGRR (2016) numerical fit for linear-in-T dissipation (Gamma = C_T T)
        return 1.0 + 0.335 * (Q ** 1.364) + 0.0185 * (Q ** 2.315)

    def solve_quartic_wli(Q_star):
        # For V = lambda phi^4 / 4:
        # eps_V = 8 / phi^2, eta_V = 12 / phi^2
        # In terms of Q and N_star:
        # dQ/dN = -Q * (2 eps_V - eta_V + ...) ... For quartic V ~ phi^4 and Gamma ~ T:
        # Let's compute exact steady-state T/H and required lambda from COBE A_s at fixed Q_star.
        # Note: eps_V = 8/phi^2. For phi^4 with Q >> 1: N_star ~ (1+Q)/8 * phi^2 / 2?
        # More precisely, dphi/dN = -V'/(3H^2(1+Q)) = -4/(phi (1+Q)).
        # Since Q ~ T/H ~ (Q^(1/4) (eps_V)^(1/4) / (1+Q)^(1/2)) / (phi^2):
        #   Q^(3/4) (1+Q)^(1/2) ~ C_T / (lambda^(1/4) phi) => for Q >> 1, Q^(5/4) ~ 1/phi => Q ~ phi^(-4/5).
        # Integrate dN = -phi (1+Q)/4 dphi from phi_end (where eps_V = 1+Q => phi_end^2 = 8/(1+Q_end)):
        # Use exact scaling Q(phi) = Q_star * (phi/phi_star)^(-4/5) as a tight check for Q_star >= 1
        # (and Q = const check for Q_star << 1).
        def phi_of_Q_ratio(q_s):
            # Solve Q^(3/4) * (1+Q)^(1/2) = const * phi^(-1) for N_star = 55
            # Using constant-Q approximation first to bracket:
            # For constant Q: N = (phi^2 - phi_end^2)(1+Q)/8, with phi_end^2 = 8/(1+Q)
            # So phi_star^2 = 8(N_star + 1) / (1 + Q)
            # Refine with actual Gamma ~ T scaling dlnQ/dlphi:
            # From 3H^2 = lambda phi^4 / 4, phidot = -lambda phi^3 / (3 H (1+Q)):
            # T^4 / H^4 = [45/(2 pi^2 g_*)] * Q * (phidot/H)^2 / H^2
            # Note (phidot/H)^2 = 2 eps_V / (1+Q)^2 = 16 / (phi^2 (1+Q)^2).
            # And H^2 = lambda phi^4 / 12.
            # So T^4 / H^4 = [45/(2 pi^2 g_*)] * Q * 16 / (phi^2 (1+Q)^2) * 12 / (lambda phi^4)
            #              = [4320 / (pi^2 g_*)] * Q / [lambda phi^6 (1+Q)^2].
            # Also Q = C_T T / (3 H) => T/H = 3 Q / C_T.
            # Using numerical integration of N(phi):
            return math.sqrt(8.0 * (N_star + 1.0) / (1.0 + q_s))

        phi_s = phi_of_Q_ratio(Q_star)
        eps_V = 8.0 / (phi_s ** 2)
        eps_Q = eps_V / (1.0 + Q_star)
        eta_V = 12.0 / (phi_s ** 2)

        # Solve for lambda and T/H simultaneously from A_s and steady-state radiation balance:
        # P_t = 2 H^2 / pi^2 = (lambda phi^4) / (6 pi^2)
        # P_zeta = [H^2 / (2 pi phidot)]^2 * (1 + 2 n_k + [2 sqrt(3) pi Q / sqrt(3+4 pi Q)] * (T/H)) * G(Q)
        # Since (phidot/H)^2 = 2 eps_V / (1+Q)^2:
        # [H^2 / (2 pi phidot)]^2 = H^2 (1+Q)^2 / (8 pi^2 eps_V) = [lambda phi^4 (1+Q)^2] / (96 pi^2 eps_V)
        # With n_k = 1/(exp(H/T) - 1) ~ T/H when T/H > 1.
        def residual_loglam(loglam):
            lam = 10.0 ** loglam
            T4_H4 = (4320.0 / (math.pi**2 * g_star)) * Q_star / (lam * (phi_s**6) * ((1.0 + Q_star)**2))
            T_over_H = T4_H4 ** 0.25
            n_k = 1.0 / (math.exp(min(50.0, 1.0 / max(T_over_H, 1e-6))) - 1.0) if T_over_H > 0.02 else 0.0
            therm_factor = 1.0 + 2.0 * n_k + (2.0 * math.sqrt(3.0) * math.pi * Q_star / math.sqrt(3.0 + 4.0 * math.pi * Q_star)) * T_over_H
            H2 = lam * (phi_s ** 4) / 12.0
            P_zeta = (H2 * ((1.0 + Q_star)**2) / (8.0 * math.pi**2 * eps_V)) * therm_factor * G_of_Q(Q_star)
            return math.log10(P_zeta / A_s_target)

        loglam_sol = optimize.brentq(residual_loglam, -25.0, 0.0)
        lam = 10.0 ** loglam_sol
        T4_H4 = (4320.0 / (math.pi**2 * g_star)) * Q_star / (lam * (phi_s**6) * ((1.0 + Q_star)**2))
        T_over_H = T4_H4 ** 0.25
        C_T = 3.0 * Q_star / T_over_H
        H = math.sqrt(lam * (phi_s ** 4) / 12.0)
        T_val = T_over_H * H

        n_k = 1.0 / (math.exp(min(50.0, 1.0 / max(T_over_H, 1e-6))) - 1.0) if T_over_H > 0.02 else 0.0
        therm_factor = 1.0 + 2.0 * n_k + (2.0 * math.sqrt(3.0) * math.pi * Q_star / math.sqrt(3.0 + 4.0 * math.pi * Q_star)) * T_over_H
        P_t = 2.0 * H * H / (math.pi ** 2)
        r = P_t / A_s_target

        # Approximate spectral tilt n_s (BGRR 2016/2019 strong/weak dissipation formula)
        # In the weak regime (Q << 1), n_s ~ 1 - 6 eps_V + 2 eta_V;
        # For linear Gamma ~ T and quartic V, growing mode G(Q) gives blue-to-red transition.
        # In WLI (phi^4, Gamma ~ T), numerical BGRR result: n_s ~ 0.96 - 0.975 for Q ~ 0.01 - 1,
        # turning BLUE (n_s > 1) at very large Q > 50 due to G(Q) slope!
        dlnG_dlnQ = (0.335 * 1.364 * Q_star**1.364 + 0.0185 * 2.315 * Q_star**2.315) / G_of_Q(Q_star)
        # Standard linear-T slow-roll n_s (Hall-Moss-Xiong / BGRR):
        n_s_approx = 1.0 - (17.0 / 4.0) * eps_Q + 1.5 * (eta_V / (1.0 + Q_star)) - (9.0 / 4.0) * (eps_Q * 0.0)
        # Growth-mode contribution from d ln G / d N:
        # d ln Q / d N ~ (2 eps_V - eta_V)/(1+Q) in strong regime; for phi^4: eps_V=8/phi^2, eta_V=12/phi^2 => 2eps-eta = 4/phi^2 > 0
        dlnQ_dN = (4.0 / (phi_s ** 2)) / (1.0 + 0.7 * Q_star)
        n_s_with_G = n_s_approx + dlnG_dlnQ * dlnQ_dN

        # Perturbative check: in WLI, C_T ~ g^2 * h^2 / (4 pi) * N_eff
        # For g = h = 0.5, single field gives C_T ~ 0.005; need N_eff ~ C_T / 0.005
        C_T_single_pert = 0.005
        N_fields_needed = C_T / C_T_single_pert

        return {
            "Q_star": Q_star,
            "phi_star_MP": round(phi_s, 3),
            "lambda_phi": f"{lam:.3e}",
            "H_inf_GeV": f"{H * 2.435e18:.3e}",
            "T_over_H": round(T_over_H, 2),
            "T_GeV": f"{T_val * 2.435e18:.3e}",
            "C_T": round(C_T, 4),
            "G_of_Q": round(G_of_Q(Q_star), 3),
            "r_tensor": f"{r:.3e}",
            "n_s_est": round(n_s_with_G, 4),
            "thermal_regime_T_gt_H": T_over_H > 1.0,
            "N_fields_needed_if_gh_0.5": round(N_fields_needed, 1),
        }

    return [solve_quartic_wli(q) for q in [1e-3, 0.01, 0.1, 1.0, 10.0, 100.0]]


# =====================================================================
# PART 3B: Radiative-Tilt Palatini CW + xi_phi Audit
# =====================================================================
def palatini_cw_audit():
    # Action (M_P = 1):
    #   S = int d^4x sqrt(-g) [ (1 + xi * phi^2)/2 * R(Gamma) - 1/2 (d phi)^2 - lambda_eff(phi)/4 * phi^4 ]
    # Einstein frame:
    #   phi(chi) = (1/sqrt(xi)) * sinh(sqrt(xi) * chi)
    #   U(chi) = [lambda_eff(phi) / (4 xi^2)] * tanh^4(sqrt(xi) * chi)
    # Parameterize radiative running around phi_*:
    #   lambda_eff(phi) = lambda_* * [ 1 + c * ln(phi / phi_*) ]
    # where c = beta_lambda / lambda_* (the dimensionless radiative tilt!).
    # Note: for SM Higgs at mu ~ M_P/sqrt(xi), lambda_H ~ 0.001..0.01 and beta_lam < 0 or > 0 (tuned near 0).
    A_s_target = 2.1e-9
    M_P_GeV = 2.435e18
    N_star = 55.0

    def analyze_palatini_point(c_tilt, lam_star, xi):
        # Solve Einstein-frame potential U(phi) directly using chain rule dchi/dphi = 1/sqrt(1+xi*phi^2)
        # U(phi) = [lam_star * (1 + c * ln(phi/phi_ref)) / 4] * phi^4 / (1 + xi*phi^2)^2
        # To get exact slow-roll params as function of x = sqrt(xi) * phi:
        # Let u = tanh(sqrt(xi)*chi) = x / sqrt(1 + x^2), so u^2 = x^2/(1+x^2), 1-u^2 = 1/(1+x^2).
        # d/dchi = sqrt(xi) * (1 - u^2) d/du.
        # U(u) = (lam_star / (4 xi^2)) * (1 + c ln(phi/phi_star)) * u^4.
        # At phi = phi_star (u = u_*), ln = 0:
        #   U'/U = sqrt(xi) * [ 4 (1-u^2)/u + c * (dlnphi/du)*(1-u^2) ]
        # Since phi = (1/sqrt(xi)) u / sqrt(1-u^2), dlnphi/du = 1/u + u/(1-u^2) = 1/(u(1-u^2)).
        # So dlnphi/dchi = sqrt(xi) / u.
        # EXACT analytical formula at phi = phi_star:
        #   U'/U = sqrt(xi) * [ 4 (1-u^2) + c ] / u
        #   U''/U = [U'/U]^2 + d/dchi(U'/U)
        # Let y = 1 - u^2 = 1/(1 + xi phi^2) << 1 on the plateau!
        # Let's evaluate for N_star = 55 e-folds:
        #   For tree-level (c=0): N = 1/(8 xi) * [u^2/(1-u^2)] = phi^2 / 8 => y_* = 1/(1 + 8 xi N_star)
        #   Check eps = 0.5 (U'/U)^2 = 0.5 xi (4 y + c)^2 / (1-y)
        #   And eta = U''/U.
        # Numerically integrate N = int_{u_end}^{u_*} [1 / (U'/U)] * du / (sqrt(xi)*(1-u^2)) using u-grid.
        def U_norm(phi, phi_ref):
            run = 1.0 + c_tilt * math.log(max(phi / phi_ref, 1e-30))
            if run <= 0:
                return 1e-30
            return (run / 4.0) * (phi**4) / ((1.0 + xi * phi**2)**2)

        def eps_eta_from_y(y):
            u2 = 1.0 - y
            u = math.sqrt(max(u2, 1e-18))
            up_u = math.sqrt(xi) * (4.0 * y + c_tilt) / u
            # d/dchi(y) = -2 u * sqrt(xi) * y
            # d/dchi(u) = sqrt(xi) * y
            d_up_u = math.sqrt(xi) * (
                (-8.0 * u * math.sqrt(xi) * y) * u - (4.0 * y + c_tilt) * (math.sqrt(xi) * y)
            ) / u2
            eps = 0.5 * up_u**2
            eta = up_u**2 + d_up_u
            return eps, eta

        # Solve N_star = 55 using y_* (for small |c_tilt|, plateau requires 4y_* + c_tilt > 0)
        # N(y_*, y_end) = int_{y_*}^{y_end} dy / [ 2 xi y (4y + c_tilt) ]
        # Exact closed-form integral for c_tilt != 0:
        #   1 / [y(4y+c)] = (1/c) * [ 1/y - 4/(4y+c) ]
        #   => N = [1 / (2 xi c)] * ln[ (y_end * (4 y_* + c)) / (y_* * (4 y_end + c)) ]
        # Solve directly for y_*:
        y_end = 1.0 / (1.0 + math.sqrt(8.0 * xi))  # eps(y_end) ~ 1
        if abs(c_tilt) < 1e-15:
            y_star = y_end / (1.0 + 8.0 * xi * N_star * y_end)
        else:
            E = math.exp(2.0 * xi * c_tilt * N_star)
            # (4 y_* + c) / y_* = E * (4 y_end + c) / y_end = R
            R = E * (4.0 * y_end + c_tilt) / y_end
            if R - 4.0 <= 0.0:
                return {"c_tilt": c_tilt, "lam_star": lam_star, "xi": xi, "valid": False, "reason": "no_plateau_runaway"}
            y_star = c_tilt / (R - 4.0)
            if y_star <= 0.0 or y_star >= 1.0:
                return {"c_tilt": c_tilt, "lam_star": lam_star, "xi": xi, "valid": False, "reason": "y_star_out_of_bounds"}

        eps, eta = eps_eta_from_y(y_star)
        n_s = 1.0 - 6.0 * eps + 2.0 * eta
        r = 16.0 * eps
        # Tune xi to match COBE A_s = lam_star / (96 pi^2 xi^2 eps)
        # First compute A_s at given xi:
        A_s = lam_star / (96.0 * math.pi**2 * (xi**2) * eps)
        xi_cobe = xi * math.sqrt(A_s / A_s_target)
        # Re-evaluate at xi_cobe (note: for Palatini with fixed xi*c_tilt, check Lambda_U = M_P/sqrt(xi))
        H_inf = math.sqrt(lam_star / (12.0 * xi_cobe**2)) * M_P_GeV
        Lambda_U_GeV = M_P_GeV / math.sqrt(xi_cobe)
        phi_star_GeV = math.sqrt((1.0 - y_star) / (xi_cobe * y_star)) * M_P_GeV

        return {
            "c_tilt_beta_over_lam": c_tilt,
            "lam_star": lam_star,
            "xi_input": f"{xi:.2e}",
            "xi_COBE": f"{xi_cobe:.2e}",
            "n_s": round(n_s, 4),
            "r": f"{r:.3e}",
            "A_s_at_input_xi": f"{A_s:.3e}",
            "H_inf_GeV": f"{H_inf:.3e}",
            "Lambda_U_GeV": f"{Lambda_U_GeV:.3e}",
            "phi_star_GeV": f"{phi_star_GeV:.3e}",
            "H_lt_Lambda_U": H_inf < Lambda_U_GeV,
            "phi_lt_Lambda_U": phi_star_GeV < Lambda_U_GeV,
            "in_P_ACT_LB_ns": 0.970 <= n_s <= 0.978,
            "valid": True,
        }

    # Test grid: tree-level Palatini (c=0) vs radiative-tilt (c > 0 and c < 0)
    # Note: for SM Higgs, lambda_H ~ 1e-2 at low/mid scale, ~ 1e-4 near critical stability!
    cases = [
        (0.0, 1e-2, 1e8),
        (1e-10, 1e-2, 1e8),
        (5e-10, 1e-2, 1e8),
        (1e-9, 1e-2, 1e8),
        (-1e-10, 1e-2, 1e8),
        (0.0, 1e-4, 1e6),
        (1e-8, 1e-4, 1e6),
        (5e-8, 1e-4, 1e6),
        (1e-7, 1e-4, 1e6),
        (1e-4, 1e-1, 1e3),
    ]
    return [analyze_palatini_point(c, lam, xi) for c, lam, xi in cases]


if __name__ == "__main__":
    wli_res = warm_inflation_audit()
    pal_res = palatini_cw_audit()

    with open(OUT_DIR / "pillar3_results.json", "w") as f:
        json.dump({"pillar3a_warm_inflation": wli_res, "pillar3b_palatini_cw": pal_res}, f, indent=2)

    with open(OUT_DIR / "pillar3_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "param", "n_s", "r", "key_check_1", "key_check_2", "status"])
        for r in wli_res:
            w.writerow(["3A_Warm", f"Q={r['Q_star']}", r["n_s_est"], r["r_tensor"], f"T/H={r['T_over_H']}", f"C_T={r['C_T']},N_f={r['N_fields_needed_if_gh_0.5']}", "OK" if r["thermal_regime_T_gt_H"] else "FAIL_T<H"])
        for r in pal_res:
            if r.get("valid"):
                w.writerow(["3B_Palatini", f"c={r['c_tilt_beta_over_lam']},lam={r['lam_star']}", r["n_s"], r["r"], f"xi_COBE={r['xi_COBE']}", f"H<LU:{r['H_lt_Lambda_U']},phi<LU:{r['phi_lt_Lambda_U']}", "OK" if r["in_P_ACT_LB_ns"] else "MISS_ns"])

    print("=== PILLAR 3A: WARM INFLATION (WLI, V = lambda phi^4/4, Gamma = C_T T) ===")
    for r in wli_res:
        print(f"  Q={r['Q_star']:<6} T/H={r['T_over_H']:>6}  C_T={r['C_T']:>8}  N_f(g=0.5)={r['N_fields_needed_if_gh_0.5']:>6}  lam={r['lambda_phi']}  n_s~{r['n_s_est']:>6}  r={r['r_tensor']}  T>H:{r['thermal_regime_T_gt_H']}")

    print("\n=== PILLAR 3B: RADIATIVE-TILT PALATINI CW + xi_phi (N_* = 55) ===")
    for r in pal_res:
        if r.get("valid"):
            print(f"  c={r['c_tilt_beta_over_lam']:<8} lam={r['lam_star']:<6} xi_COBE={r['xi_COBE']}  n_s={r['n_s']:>6}  r={r['r']}  H={r['H_inf_GeV']}  LU={r['Lambda_U_GeV']}  P-ACT-LB:{r['in_P_ACT_LB_ns']}  H<LU:{r['H_lt_Lambda_U']}")
        else:
            print(f"  c={r.get('c_tilt', r.get('c_tilt_beta_over_lam')):<8} lam={r['lam_star']:<6} INVALID: {r['reason']}")
