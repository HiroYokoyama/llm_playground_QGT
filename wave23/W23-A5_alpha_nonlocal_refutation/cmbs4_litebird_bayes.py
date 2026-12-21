#!/usr/bin/env python3
"""
Wave 23 Agent 5 — Part 2:
Exact slow-roll (n_s, r) predictions (marginalized over reheating N_* in [50, 60])
and Bayesian model-selection separation (ln B, sigma discriminability) between
discrete-geometry candidate alpha = 2/3 (and alpha = 1/3, Wave 22 FRG band) vs.
pure Starobinsky alpha = 1 for CMB-S4 + LiteBIRD:
  sigma(r) = 5e-4,  sigma(n_s) = 2e-3.

Uses exact numerical integration of N_* = int_{phi_end}^{phi_*} dphi / sqrt(2 eps_V)
for the E-model (exact Starobinsky generalization at alpha = 1):
  V(phi) = V_0 * (1 - exp(-sqrt(2 / (3*alpha)) * phi / M_P))^2
and cross-checks against the symmetric T-model:
  V(phi) = V_0 * tanh^2(phi / (sqrt(6*alpha) * M_P)).

Pure local Python (numpy/scipy/mpmath). No network calls.
"""
import numpy as np
from scipy import optimize, integrate


def emodel_slow_roll(x, alpha):
    """
    E-model alpha-attractor potential:
      V(x) = V_0 * (1 - exp(-c * x))^2,  c = sqrt(2 / (3 * alpha)),  x = phi / M_P.
    Exact analytical epsilon_V and eta_V.
    """
    c = np.sqrt(2.0 / (3.0 * alpha))
    e = np.exp(-c * x)
    one_minus_e = 1.0 - e
    # V'/V = 2 c e / (1 - e)
    dlnV = 2.0 * c * e / one_minus_e
    eps = 0.5 * dlnV**2
    # V''/V = 2 c^2 e * (2 e - 1) / (1 - e)^2
    eta = 2.0 * c**2 * e * (2.0 * e - 1.0) / (one_minus_e**2)
    return eps, eta


def tmodel_slow_roll(x, alpha):
    """
    T-model alpha-attractor potential:
      V(x) = V_0 * tanh^2(b * x),  b = 1 / sqrt(6 * alpha),  x = phi / M_P.
    Exact analytical epsilon_V and eta_V.
    """
    b = 1.0 / np.sqrt(6.0 * alpha)
    sh = np.sinh(2.0 * b * x)
    ch = np.cosh(2.0 * b * x)
    # V'/V = 4 b / sinh(2 b x)
    dlnV = 4.0 * b / sh
    eps = 0.5 * dlnV**2
    # eta = 8 b^2 (2 - cosh(2 b x)) / sinh^2(2 b x)
    eta = 8.0 * b**2 * (2.0 - ch) / (sh**2)
    return eps, eta


def solve_ns_r(alpha, N_star, model="E"):
    """
    Exact numerical solution for (n_s, r) at given (alpha, N_star).
    Finds x_end where eps_V(x_end) = 1, then solves N(x_star) = N_star.
    """
    sr_func = emodel_slow_roll if model == "E" else tmodel_slow_roll

    if model == "E":
        c = np.sqrt(2.0 / (3.0 * alpha))
        # Exact closed form for eps = 1: sqrt(2) c e / (1 - e) = 1 -> e = 1 / (1 + sqrt(2) c)
        e_end = 1.0 / (1.0 + np.sqrt(2.0) * c)
        x_end = -np.log(e_end) / c
        # Exact closed-form N(x) for E-model:
        # int_{x_end}^{x} (1 - e)/(2 c e) dx = (1 / (2 c^2)) * [ (e^(cx) - e^(cx_end)) - c(x - x_end) ]
        def N_of_x(x):
            return (1.0 / (2.0 * c**2)) * ((np.exp(c * x) - np.exp(c * x_end)) - c * (x - x_end))
        x_star = optimize.brentq(lambda x: N_of_x(x) - N_star, x_end + 1e-6, x_end + 80.0 / c)
    else:
        b = 1.0 / np.sqrt(6.0 * alpha)
        # eps = 8 b^2 / sinh^2(2 b x) = 1 -> sinh(2 b x_end) = 2 sqrt(2) b
        x_end = np.arcsinh(2.0 * np.sqrt(2.0) * b) / (2.0 * b)
        # Exact closed-form N(x) for T-model:
        # int_{x_end}^{x} sinh(2 b x) / (4 b) dx = (1 / (8 b^2)) * (cosh(2 b x) - cosh(2 b x_end))
        def N_of_x(x):
            return (1.0 / (8.0 * b**2)) * (np.cosh(2.0 * b * x) - np.cosh(2.0 * b * x_end))
        x_star = optimize.brentq(lambda x: N_of_x(x) - N_star, x_end + 1e-6, x_end + 40.0 / b)

    eps, eta = sr_func(x_star, alpha)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    return ns, r


def log_bayesian_evidence_vs_starobinsky(alpha_test, N_true=55.0, alpha_true=1.0,
                                         sigma_r=5e-4, sigma_ns=2e-3,
                                         N_min=50.0, N_max=60.0, model="E"):
    """
    Compute exact Bayes factor ln B(alpha_test / alpha_true) marginalized over a
    uniform reheating prior N_* ~ Uniform[N_min, N_max], using a Gaussian CMB-S4 + LiteBIRD
    likelihood centered on the fiducial truth (n_s(alpha_true, N_true), r(alpha_true, N_true)):
      L(N_*) = exp( -0.5 * [ ((r(N_*) - r_obs)/sigma_r)^2 + ((n_s(N_*) - n_s_obs)/sigma_ns)^2 ] )
      Z(alpha) = (1 / (N_max - N_min)) * int_{N_min}^{N_max} L(N_*) dN_*
      ln B_{test, true} = ln(Z(alpha_test)) - ln(Z(alpha_true)).
    Also computes the profile-likelihood (best-fit N_*) significance sqrt(-2 ln(L_max_test / L_max_true))
    and the fixed-N_*=N_true Gaussian sigma separation.
    """
    ns_obs, r_obs = solve_ns_r(alpha_true, N_true, model=model)
    N_grid = np.linspace(N_min, N_max, 2001)

    def chi2_grid(alpha):
        chi2 = np.zeros_like(N_grid)
        for i, N in enumerate(N_grid):
            ns, r = solve_ns_r(alpha, N, model=model)
            chi2[i] = ((r - r_obs) / sigma_r)**2 + ((ns - ns_obs) / sigma_ns)**2
        return chi2

    chi2_true = chi2_grid(alpha_true)
    chi2_test = chi2_grid(alpha_test)

    # Log-sum-exp numerical integration for stability
    def log_evidence(chi2_arr):
        m = np.min(chi2_arr)
        logL = -0.5 * (chi2_arr - m)
        trap = integrate.trapezoid(np.exp(logL), N_grid) / (N_max - N_min)
        return -0.5 * m + np.log(trap)

    lnZ_true = log_evidence(chi2_true)
    lnZ_test = log_evidence(chi2_test)
    lnB_test_vs_true = lnZ_test - lnZ_true

    # Best-fit (profiled) delta chi2 across N_* in [50, 60]
    dchi2_profile = float(np.min(chi2_test) - np.min(chi2_true))
    sigma_profile = np.sqrt(max(0.0, dchi2_profile))

    # Fixed N_* = N_true separation
    ns_t, r_t = solve_ns_r(alpha_test, N_true, model=model)
    dchi2_fixed = ((r_t - r_obs) / sigma_r)**2 + ((ns_t - ns_obs) / sigma_ns)**2
    sigma_fixed = np.sqrt(dchi2_fixed)

    return {
        "ns_obs": ns_obs,
        "r_obs": r_obs,
        "ns_test": ns_t,
        "r_test": r_t,
        "delta_r": r_t - r_obs,
        "delta_ns": ns_t - ns_obs,
        "lnB_test_vs_true": float(lnB_test_vs_true),
        "sigma_fixed": float(sigma_fixed),
        "sigma_profile": float(sigma_profile),
        "dchi2_profile": dchi2_profile,
        "N_best_test": float(N_grid[np.argmin(chi2_test)]),
    }


def main():
    print("=" * 78)
    print("WAVE 23 AGENT 5 — PART 2: CMB-S4 + LITEBIRD (n_s, r) & BAYESIAN SELECTION")
    print("=" * 78)
    print("Assumed CMB-S4 + LiteBIRD sensitivity: sigma(r) = 5.0e-4, sigma(n_s) = 2.0e-3")
    print("Reheating marginalization prior: N_* ~ Uniform[50, 60]")

    print("\n[1] Exact E-model (Starobinsky generalization) Predictions across N_* in [50, 60]:")
    print(f"    {'Model / alpha':>24s} | {'N=50 (n_s, r)':>20s} | {'N=55 (n_s, r)':>20s} | {'N=60 (n_s, r)':>20s}")
    print("-" * 94)
    alphas = [
        ("Starobinsky (alpha=1)",    1.0),
        ("Poincare H^2 (alpha=2/3)", 2.0 / 3.0),
        ("Minimal disk (alpha=1/3)", 1.0 / 3.0),
        ("Wave 22 FRG low (0.922)",  0.922),
        ("Wave 22 FRG high (1.152)", 1.152),
    ]
    for label, a in alphas:
        vals = [solve_ns_r(a, N, model="E") for N in (50.0, 55.0, 60.0)]
        print(f"    {label:>24s} | ({vals[0][0]:.5f}, {vals[0][1]:.5f}) | "
              f"({vals[1][0]:.5f}, {vals[1][1]:.5f}) | ({vals[2][0]:.5f}, {vals[2][1]:.5f})")

    print("\n[2] Exact T-model Cross-Check at N_* = 55:")
    for label, a in alphas[:3]:
        nsE, rE = solve_ns_r(a, 55.0, model="E")
        nsT, rT = solve_ns_r(a, 55.0, model="T")
        print(f"    {label:>24s} | E-model: ({nsE:.5f}, {rE:.5f}) | T-model: ({nsT:.5f}, {rT:.5f}) | "
              f"|dr|={abs(rE-rT):.2e}")

    print("\n[3] Bayesian Evidence & Sigma Discriminability: alpha = 2/3 vs. Starobinsky alpha = 1")
    print("    (Scenario A: True Universe = Starobinsky alpha = 1)")
    print(f"    {'N_*^true':>8s} | {'r(1)':>8s} | {'r(2/3)':>8s} | {'dr':>9s} | "
          f"{'sig_fix':>8s} | {'sig_prof':>8s} | {'N_best':>6s} | {'ln B(1 / 2/3)':>14s}")
    print("-" * 86)
    for N_true in (50.0, 55.0, 60.0):
        res = log_bayesian_evidence_vs_starobinsky(2.0 / 3.0, N_true=N_true, alpha_true=1.0, model="E")
        print(f"    {N_true:8.1f} | {res['r_obs']:8.5f} | {res['r_test']:8.5f} | {res['delta_r']:9.5f} | "
              f"{res['sigma_fixed']:8.2f} | {res['sigma_profile']:8.2f} | {res['N_best_test']:6.1f} | "
              f"{-res['lnB_test_vs_true']:14.3f}")

    print("\n    (Scenario B: True Universe = Discrete alpha = 2/3)")
    print(f"    {'N_*^true':>8s} | {'r(2/3)':>8s} | {'r(1)':>8s} | {'dr':>9s} | "
          f"{'sig_fix':>8s} | {'sig_prof':>8s} | {'N_best':>6s} | {'ln B(2/3 / 1)':>14s}")
    print("-" * 86)
    for N_true in (50.0, 55.0, 60.0):
        res = log_bayesian_evidence_vs_starobinsky(1.0, N_true=N_true, alpha_true=2.0 / 3.0, model="E")
        print(f"    {N_true:8.1f} | {res['r_obs']:8.5f} | {res['r_test']:8.5f} | {res['delta_r']:9.5f} | "
              f"{res['sigma_fixed']:8.2f} | {res['sigma_profile']:8.2f} | {res['N_best_test']:6.1f} | "
              f"{-res['lnB_test_vs_true']:14.3f}")

    print("\n[4] Check: Can Wave 22 FRG band [0.922, 1.152] be resolved from alpha = 1?")
    for a_frg in (0.922, 1.152):
        res = log_bayesian_evidence_vs_starobinsky(a_frg, N_true=55.0, alpha_true=1.0, model="E")
        print(f"    alpha={a_frg:.3f} vs alpha=1.0 (N_true=55): dr={res['delta_r']:+.5f}, "
              f"sig_fix={res['sigma_fixed']:.2f}, sig_prof={res['sigma_profile']:.2f}, "
              f"ln B(1 / {a_frg:.3f})={-res['lnB_test_vs_true']:.3f}")

    print("\n[5] Key Reheating Degeneracy Note (Jeffreys scale: |ln B| = 1 weak, 2.5 mod, 5 strong):")
    print("    - Fixed N_* = 55: |r(1) - r(2/3)| = 1.17e-3 -> 2.34 sigma at sigma(r) = 5e-4.")
    print("    - Marginalized over N_* in [50, 60]: reheating uncertainty shifts r(1) down")
    print("      from 0.0042 (N=50) to 0.0030 (N=60), while r(2/3) spans 0.0029 (N=50) to 0.0020 (N=60).")
    print("      This OVERLAP absorbs part of the separation (especially for N_true=60 Starobinsky")
    print("      vs N_best=50 alpha=2/3), reducing |ln B| unless reheating N_* is constrained!")
    print("    - By contrast, for N_true = 50 Starobinsky (r=0.0042) vs alpha=2/3 (max r=0.0029),")
    print("      separation is decisive even after marginalizing over reheating.")


if __name__ == "__main__":
    main()
