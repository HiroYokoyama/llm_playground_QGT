#!/usr/bin/env python3
"""
Wave 22 Agent 9 - Follow-up Verification:
Fisher-weighted optimal pivot frequency x* in (ln A_eff(x*), beta_shape, ln r_chirp)
across eta_abs in [0.05, 0.99], plus exact VIF/cond(C) summary.
"""
import numpy as np
from scipy import linalg
from w22_orthogonal_echo_analysis import (
    compute_network_fisher_degenerate,
    fisher_diagnostics,
)

def optimal_pivot_x(F_old, eta_abs, f_ov, eps_OWA=0.80):
    """
    In log coordinates phi_0 = (ln A_eff(0), beta_shape, ln r_chirp),
    the covariance between ln A_eff(x*) and beta_shape is:
        Cov(ln A_0 - x* beta, beta) = Cov(ln A_0, beta) - x* Var(beta) = 0
    => exact decorrelating pivot frequency x* = Cov(ln A_0, beta) / Var(beta).
    """
    R0 = 1.0 - eta_abs
    J0 = np.array([
        [-R0, 0.0, 0.0],
        [ 0.0, 0.0, f_ov],
        [ 0.0, 1.0, 0.0],
    ])
    F0 = J0.T @ F_old @ J0
    cov0 = linalg.inv(F0)
    x_star = cov0[0, 1] / cov0[1, 1]
    return x_star, cov0

def main():
    f_ov = 0.50
    beta = 1.00
    eps_OWA = 0.80

    print("=== OPTIMAL PIVOT FREQUENCY x* DECORRELATION SWEEP (3D FULL) ===")
    print(f"{'eta_abs':>7s} | {'x*':>7s} | {'cond(C)_old':>11s} | {'cond(C)_opt':>11s} | {'VIF_max_old':>11s} | {'VIF_max_opt':>11s} | {'max|rho|_opt':>12s} | {'cond(F)_opt':>11s}")
    print("-" * 102)
    for eta in [0.05, 0.20, 0.50, 0.80, 0.90, 0.95, 0.99]:
        F_old = compute_network_fisher_degenerate(
            eta, f_ov, beta, eps_OWA=eps_OWA,
            n_echo_max=8, use_multi_echo=True, use_tilt=True, use_chirp=True, k_dim=3
        )
        d_old = fisher_diagnostics(F_old, ["eta_abs", "f_ov", "beta_shape"])
        x_star, _ = optimal_pivot_x(F_old, eta, f_ov, eps_OWA=eps_OWA)

        R0 = 1.0 - eta
        J_opt = np.array([
            [-R0, -R0 * x_star, 0.0],
            [ 0.0, 0.0,         f_ov],
            [ 0.0, 1.0,         0.0],
        ])
        F_opt = J_opt.T @ F_old @ J_opt
        d_opt = fisher_diagnostics(F_opt, ["ln_A*", "beta_shape", "ln_r_chirp"])
        print(f"{eta:7.2f} | {x_star:7.4f} | {d_old['cond_C']:11.2f} | {d_opt['cond_C']:11.2f} | {d_old['vifs'].max():11.2f} | {d_opt['vifs'].max():11.2f} | {d_opt['max_rho']:12.4f} | {d_opt['cond_F']:11.2f}")

    # Check exact 2D (ln_A_eff(x*), ln_r_chirp) with beta fixed at canonical Boltzmann value beta=1
    print("\n=== 2D FIXED-BOLTZMANN (beta=1) ORTHOGONAL CHECK ===")
    print(f"{'eta_abs':>7s} | {'cond(C)_2D':>10s} | {'VIF_2D':>8s} | {'|rho|_2D':>8s} | {'sigma(lnA)':>10s} | {'sigma(lnrc)':>11s}")
    print("-" * 68)
    for eta in [0.05, 0.20, 0.50, 0.80, 0.90, 0.95, 0.99]:
        F2_old = compute_network_fisher_degenerate(
            eta, f_ov, beta, eps_OWA=eps_OWA,
            n_echo_max=8, use_multi_echo=True, use_tilt=True, use_chirp=True, k_dim=2
        )
        R0 = 1.0 - eta
        J2 = np.array([[-R0, 0.0], [0.0, f_ov]])
        F2_opt = J2.T @ F2_old @ J2
        d2 = fisher_diagnostics(F2_opt, ["ln_Aeff", "ln_r_chirp"])
        print(f"{eta:7.2f} | {d2['cond_C']:10.3f} | {d2['vifs'].max():8.4f} | {d2['max_rho']:8.4f} | {d2['sigmas'][0]:10.5f} | {d2['sigmas'][1]:11.5f}")

if __name__ == "__main__":
    main()
