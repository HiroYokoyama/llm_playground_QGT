#!/usr/bin/env python3
"""
Wave 22 Agent 6: Reheating-marginalized CMB-S4 + LiteBIRD + DESI distinguishability
forecast against Starobinsky R^2 (alpha = 1) using exact slow-roll integration
of the E-model hyperbolic alpha-attractor potential:
  V(phi) = V_0 * (1 - exp(-sqrt(2/(3*alpha)) * phi))^2

Pure local numpy/scipy only. No network calls.
"""

import json
import numpy as np
from scipy import optimize


def e_model_observables(alpha, N_star):
    """Exact slow-roll observables (n_s, r, alpha_s) for E-model alpha-attractor at N_star."""
    b = np.sqrt(2.0 / (3.0 * alpha))

    def eps_of_phi(phi):
        ex = np.exp(-b * phi)
        return 0.5 * (2.0 * b * ex / (1.0 - ex)) ** 2

    def eta_of_phi(phi):
        ex = np.exp(-b * phi)
        return 2.0 * b * b * ex * (2.0 * ex - 1.0) / ((1.0 - ex) ** 2)

    # End of inflation: eps(phi_end) = 1
    phi_end = optimize.brentq(lambda p: eps_of_phi(p) - 1.0, 1e-4, 20.0)

    # Analytic e-folds from phi_end to phi:
    # N(phi) = int_{phi_end}^{phi} (V / V') dphi = (1/(2 b^2)) * [ exp(b phi) - b phi ]_{phi_end}^{phi}
    def N_of_phi(phi):
        return (1.0 / (2.0 * b * b)) * ((np.exp(b * phi) - b * phi) - (np.exp(b * phi_end) - b * phi_end))

    phi_star = optimize.brentq(lambda p: N_of_phi(p) - N_star, phi_end + 1e-5, 50.0)
    eps = eps_of_phi(phi_star)
    eta = eta_of_phi(phi_star)
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return dict(alpha=alpha, N_star=N_star, phi_end=phi_end, phi_star=phi_star, eps=eps, eta=eta, n_s=n_s, r=r)


def distinguishability_vs_starobinsky(alpha_model, N_min=50.0, N_max=60.0, sigma_r=0.0005, sigma_ns=0.0015):
    """
    Compute reheating-marginalized minimum chi^2 and significance (sqrt(chi^2) in sigma)
    between an E-model alpha-attractor (at fixed N_* = 55) and Starobinsky R^2 (alpha = 1)
    marginalized over Starobinsky's reheating e-folds N_star_S in [N_min, N_max].
    """
    m55 = e_model_observables(alpha_model, 55.0)

    def chi2_func(N_S):
        s = e_model_observables(1.0, N_S)
        return ((m55['r'] - s['r']) / sigma_r) ** 2 + ((m55['n_s'] - s['n_s']) / sigma_ns) ** 2

    res = optimize.minimize_scalar(chi2_func, bounds=(N_min, N_max), method='bounded')
    s_best = e_model_observables(1.0, res.x)
    s55 = e_model_observables(1.0, 55.0)
    chi2_fixed = ((m55['r'] - s55['r']) / sigma_r) ** 2 + ((m55['n_s'] - s55['n_s']) / sigma_ns) ** 2

    return {
        'alpha': alpha_model,
        'n_s_55': m55['n_s'],
        'r_55': m55['r'],
        'dr_55': m55['r'] - s55['r'],
        'dns_55': m55['n_s'] - s55['n_s'],
        'sigma_fixed_N55': float(np.sqrt(chi2_fixed)),
        'sigma_reheat_marg': float(np.sqrt(res.fun)),
        'N_S_bestfit': float(res.x),
        'r_S_55': s55['r'],
        'n_s_S_55': s55['n_s'],
    }


def main():
    models = [
        ('Starobinsky R^2', 1.00000),
        ('FRG de_Donder (central)', 0.97654),
        ('FRG Landau_deWitt (central)', 1.02231),
        ('FRG York_TT_scalar (central)', 1.02291),
        ('FRG band low (de_Donder)', 0.92221),
        ('FRG band high (York)', 1.15166),
        ('Wave 21 ansatz (c_eff=1)', 0.68787),
        ('Discrete Poincare (2/3)', 2.0 / 3.0),
        ('Smeared BD4+M=6', 0.64230),
        ('alpha = 1/3 benchmark', 1.0 / 3.0),
    ]

    print("=== REHEATING-MARGINALIZED CMB-S4 + LiteBIRD + DESI FORECAST vs STAROBINSKY (alpha=1) ===")
    print("Assumed 1-sigma sensitivities: sigma(r)=0.0005 (optimistic) / 0.0010 (conservative), sigma(n_s)=0.0015")
    print(f"{'Model':<28} {'alpha':>7} {'n_s(55)':>9} {'r(55)':>9} {'dr(55)':>9} "
          f"{'sig_fix':>8} {'sig_marg(0.5e-3)':>16} {'sig_marg(1e-3)':>14}")
    rows = []
    for name, a in models:
        r_opt = distinguishability_vs_starobinsky(a, 50.0, 60.0, sigma_r=0.0005, sigma_ns=0.0015)
        r_con = distinguishability_vs_starobinsky(a, 50.0, 60.0, sigma_r=0.0010, sigma_ns=0.0015)
        row = {
            'name': name,
            **r_opt,
            'sigma_reheat_marg_conservative': r_con['sigma_reheat_marg'],
        }
        rows.append(row)
        print(f"{name:<28} {a:7.4f} {r_opt['n_s_55']:9.5f} {r_opt['r_55']:9.5f} {r_opt['dr_55']:+9.5f} "
              f"{r_opt['sigma_fixed_N55']:8.2f} {r_opt['sigma_reheat_marg']:16.2f} {r_con['sigma_reheat_marg']:14.2f}")

    with open('/working_dir/c_5c5fa5f896d1cdb0/wave22_cmb_results.json', 'w') as f:
        json.dump(rows, f, indent=2)


if __name__ == '__main__':
    main()
