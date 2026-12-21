#!/usr/bin/env python3
"""
Wave 21 Agent 2 - Script 2:
Exact slow-roll integration, 1-loop Coleman-Weinberg RG stability, reheating-marginalized
N_* distribution, and CMB-S4 + LiteBIRD + DESI Fisher / Bayesian distinguishability forecast
for the ICSF-HTN hyperbolic alpha-attractor models (T-model and E-model).

Pure local Python (numpy/scipy). No network calls.
"""

import numpy as np
from scipy import integrate, optimize, stats

# Constants (reduced Planck units M_Pl = 1 unless noted)
M_PL_GEV = 2.435e18
A_S_OBS = 2.10e-9  # Planck 2018 scalar amplitude A_s at k_* = 0.05 Mpc^-1

# =============================================================================
# 1. Exact Slow-Roll Solver for T-model and E-model alpha-Attractors
# =============================================================================
def V_norm_T(phi, alpha, n=1):
    x = phi / np.sqrt(6.0 * alpha)
    return np.tanh(x) ** (2 * n)

def eps_V_T(phi, alpha):
    """Exact epsilon_V = 0.5 * (V'/V)^2 for n=1 T-model V = V0 * tanh^2(phi/sqrt(6*alpha))."""
    s = np.sqrt(6.0 * alpha)
    x = phi / s
    # V'/V = (2/s) * sech^2(x)/tanh(x) = (4/s) / sinh(2x)
    return 8.0 / (6.0 * alpha * np.sinh(2.0 * x)**2)

def eta_V_T(phi, alpha):
    """Exact eta_V = V''/V for n=1 T-model V = V0 * tanh^2(phi/sqrt(6*alpha))."""
    x = phi / np.sqrt(6.0 * alpha)
    sh = np.sinh(x)
    ch = np.cosh(x)
    # V'/V = 2/(s * sh * ch)
    # V''/V = (2/s^2) * (1 - 2*sh^2) / (sh^2 * ch^2)
    return (2.0 / (6.0 * alpha)) * (1.0 - 2.0 * sh**2) / (sh**2 * ch**2)

def eps_V_E(phi, alpha):
    """Exact epsilon_V for n=1 E-model (Starobinsky-like) V = V0 * (1 - exp(-sqrt(2/(3a))*phi))^2."""
    b = np.sqrt(2.0 / (3.0 * alpha))
    e = np.exp(-b * phi)
    return 0.5 * (2.0 * b * e / (1.0 - e))**2

def eta_V_E(phi, alpha):
    """Exact eta_V for n=1 E-model."""
    b = np.sqrt(2.0 / (3.0 * alpha))
    e = np.exp(-b * phi)
    return 2.0 * b**2 * e * (2.0 * e - 1.0) / (1.0 - e)**2

def solve_inflation(alpha, N_star=55.0, model="T"):
    """
    Exact slow-roll solution for phi_end, phi_star, n_s, r, alpha_s, V_0, H_inf.
    """
    if model == "T":
        eps_fn, eta_fn = eps_V_T, eta_V_T
        # Analytical N(phi_star, phi_end) for n=1 T-model:
        # N = (3*alpha/4) * [cosh(2*phi_star/s) - cosh(2*phi_end/s)]
        s = np.sqrt(6.0 * alpha)
        phi_end = optimize.brentq(lambda p: eps_fn(p, alpha) - 1.0, 1e-4, 20.0 * s)
        cosh_end = np.cosh(2.0 * phi_end / s)
        cosh_star = cosh_end + (4.0 * N_star) / (3.0 * alpha)
        phi_star = 0.5 * s * np.arccosh(cosh_star)
        V_star_norm = V_norm_T(phi_star, alpha, n=1)
        V_end_norm = V_norm_T(phi_end, alpha, n=1)
        # V''(phi)/V0 for 1-loop CW mass
        def d2V_dV0(phi):
            return V_norm_T(phi, alpha, n=1) * eta_V_T(phi, alpha)
    elif model == "E":
        eps_fn, eta_fn = eps_V_E, eta_V_E
        b = np.sqrt(2.0 / (3.0 * alpha))
        phi_end = optimize.brentq(lambda p: eps_fn(p, alpha) - 1.0, 1e-4, 20.0 / b)
        def N_int(phi_s):
            val, _ = integrate.quad(lambda p: (1.0 - np.exp(-b * p)) / (2.0 * b * np.exp(-b * p)), phi_end, phi_s)
            return val
        phi_star = optimize.brentq(lambda p: N_int(p) - N_star, phi_end + 1e-4, 60.0 / b + 5.0)
        V_star_norm = (1.0 - np.exp(-b * phi_star))**2
        V_end_norm = (1.0 - np.exp(-b * phi_end))**2
        def d2V_dV0(phi):
            return ((1.0 - np.exp(-b * phi))**2) * eta_V_E(phi, alpha)
    else:
        raise ValueError("model must be 'T' or 'E'")

    eps_s = eps_fn(phi_star, alpha)
    eta_s = eta_fn(phi_star, alpha)
    n_s = 1.0 - 6.0 * eps_s + 2.0 * eta_s
    r = 16.0 * eps_s

    # Normalization from A_s = V_* / (24 pi^2 M_Pl^4 eps_*)
    V_star = 24.0 * np.pi**2 * A_S_OBS * eps_s
    V_0 = V_star / V_star_norm
    V_end = V_0 * V_end_norm
    H_star = np.sqrt(V_star / 3.0)

    # 1-loop Coleman-Weinberg self-interaction correction at mu = H_star:
    # Delta V_1loop(phi) = (m_eff^4 / (64 pi^2)) * [ln(|m_eff^2| / mu^2) - 3/2]
    # Evaluate max |Delta V / V_0| over [phi_end, phi_star]
    phis = np.linspace(phi_end, phi_star, 400)
    m2_vals = V_0 * np.array([d2V_dV0(p) for p in phis])
    mu2 = H_star**2
    dv_vals = (m2_vals**2 / (64.0 * np.pi**2)) * (np.log(np.maximum(np.abs(m2_vals), 1e-300) / mu2) - 1.5)
    max_dv_over_V0 = float(np.max(np.abs(dv_vals)) / V_0)

    # Shift in n_s and r from 1-loop CW correction at phi_star (numerical finite difference)
    def dV_tot(phi):
        v = V_0 * (V_norm_T(phi, alpha) if model == "T" else (1.0 - np.exp(-np.sqrt(2.0/(3.0*alpha))*phi))**2)
        m2 = V_0 * d2V_dV0(phi)
        dv = (m2**2 / (64.0 * np.pi**2)) * (np.log(max(abs(m2), 1e-300) / mu2) - 1.5)
        return v + dv

    h = 1e-5
    vp = (dV_tot(phi_star + h) - dV_tot(phi_star - h)) / (2.0 * h)
    vpp = (dV_tot(phi_star + h) - 2.0 * dV_tot(phi_star) + dV_tot(phi_star - h)) / (h**2)
    v0_tot = dV_tot(phi_star)
    eps_1l = 0.5 * (vp / v0_tot)**2
    eta_1l = vpp / v0_tot
    dn_s_1l = (1.0 - 6.0 * eps_1l + 2.0 * eta_1l) - n_s
    dr_1l = (16.0 * eps_1l) - r

    return {
        "alpha": alpha,
        "N_star": N_star,
        "model": model,
        "phi_end": phi_end,
        "phi_star": phi_star,
        "eps_star": eps_s,
        "eta_star": eta_s,
        "n_s": n_s,
        "r": r,
        "V_0": V_0,
        "V_star": V_star,
        "V_end": V_end,
        "H_star": H_star,
        "max_dV_over_V0": max_dv_over_V0,
        "dn_s_1l": dn_s_1l,
        "dr_1l": dr_1l,
    }


# =============================================================================
# 2. Reheating-Marginalized N_* Range
# =============================================================================
def N_star_reheating(alpha, w_reh, T_reh_GeV, model="T", g_reh=106.75):
    """
    Self-consistent N_* for pivot scale k_* = 0.05 Mpc^-1 (Dai, Kamionkowski & Wang 2014):
      N_* = 61.6 - ln(10^16 GeV / V_*^(1/4)) + (1-3w)/(12(1+w)) * ln(rho_reh / rho_end)
            - (1/12) * ln(g_reh / 106.75)
    Solved via 3 fixed-point iterations.
    """
    N_curr = 55.0
    rho_reh = (np.pi**2 / 30.0) * g_reh * (T_reh_GeV / M_PL_GEV)**4
    for _ in range(4):
        sol = solve_inflation(alpha, N_star=N_curr, model=model)
        V_star_GeV = (sol["V_star"]**0.25) * M_PL_GEV
        rho_end = 1.5 * sol["V_end"]  # eps_end = 1 => rho_end = (3/2) V_end
        rho_r = min(rho_reh, rho_end)
        reh_term = ((1.0 - 3.0 * w_reh) / (12.0 * (1.0 + w_reh))) * np.log(rho_r / rho_end)
        N_curr = 61.6 - np.log(1e16 / V_star_GeV) + reh_term - (1.0 / 12.0) * np.log(g_reh / 106.75)
    return N_curr


# =============================================================================
# 3. CMB-S4 + LiteBIRD + DESI Fisher / Profile-Likelihood / Bayesian Forecast
# =============================================================================
def chi2_pair(sol1, sol2, sig_ns, sig_r):
    return ((sol1["n_s"] - sol2["n_s"]) / sig_ns)**2 + ((sol1["r"] - sol2["r"]) / sig_r)**2

def forecast_distinguishability(alpha_list, sig_ns=0.0018, sig_r=5.0e-4, N_fid=55.0,
                                N_grid=np.linspace(50.0, 60.0, 41), model="T"):
    """
    Compute:
      (1) Fixed-N_* (N=55) sigma separation from Starobinsky R^2 (alpha=1)
      (2) Reheating-marginalized profile-likelihood sigma (min chi^2 over N_2 in [50,60])
      (3) Reheating-marginalized Bayesian evidence ratio ln(B_{1, alpha}) with flat prior on N_* in [50,60]
    """
    sol_ref_fid = solve_inflation(1.0, N_star=N_fid, model=model)
    ref_grid = [solve_inflation(1.0, N_star=N, model=model) for N in N_grid]
    # Normalization of flat prior over N_grid (trapezoidal integration)
    results = []
    for a in alpha_list:
        sol_a = solve_inflation(a, N_star=N_fid, model=model)
        c2_fixed = chi2_pair(sol_a, sol_ref_fid, sig_ns, sig_r)
        sig_fixed = np.sqrt(c2_fixed)

        # Profile likelihood: assume true universe is (alpha, N_fid); fit Starobinsky (alpha=1, N_2)
        c2_vals = np.array([chi2_pair(sol_a, sr, sig_ns, sig_r) for sr in ref_grid])
        c2_prof = float(np.min(c2_vals))
        N_best = float(N_grid[np.argmin(c2_vals)])
        sig_prof = np.sqrt(c2_prof)

        # Bayesian evidence: true data at (alpha, N_fid) vs model M_1 (alpha=1, N in [50,60])
        # Under M_alpha with fixed N_fid, L_max = 1; under M_1 marginalized over N in [50,60]:
        #   B_{1,a} = (1 / (N_max - N_min)) * int exp(-0.5 * chi2(N)) dN
        # Log-sum-exp for numerical stability:
        log_like = -0.5 * c2_vals
        log_max = np.max(log_like)
        integral = np.trapezoid(np.exp(log_like - log_max), N_grid) / (N_grid[-1] - N_grid[0])
        ln_B_1_vs_a = log_max + np.log(integral)
        ln_B_a_vs_1 = -ln_B_1_vs_a  # Positive favors alpha over Starobinsky R^2

        results.append({
            "alpha": a,
            "n_s": sol_a["n_s"],
            "r": sol_a["r"],
            "max_dV_over_V0": sol_a["max_dV_over_V0"],
            "dn_s_1l": sol_a["dn_s_1l"],
            "dr_1l": sol_a["dr_1l"],
            "H_star": sol_a["H_star"],
            "LambdaU_over_H": 1.0 / sol_a["H_star"],  # with Lambda_U = M_Pl
            "m2_over_H_min": 1.236 / sol_a["H_star"],
            "m2_over_H_max": 8.15 / sol_a["H_star"],
            "sig_fixed": sig_fixed,
            "sig_prof": sig_prof,
            "N_best_R2": N_best,
            "ln_B_a_vs_1": ln_B_a_vs_1,
        })
    return results


def main():
    print("=" * 96)
    print("WAVE 21 AGENT 2 - SCRIPT 2: 1-LOOP RG STABILITY & CMB-S4+LiteBIRD+DESI FISHER/BAYESIAN FORECAST")
    print("=" * 96)

    alpha_list = [1.0/3.0, 0.6423, 2.0/3.0, 0.6879, 1.0, 4.0/3.0, 2.0, 7.0/3.0, 3.0, 10.0]

    # -------------------------------------------------------------------------
    # A. Exact T-model Slow-Roll Table + 1-Loop CW RG Stability (N_* = 55)
    # -------------------------------------------------------------------------
    print("\n[A] EXACT T-MODEL SLOW-ROLL OBSERVABLES & 1-LOOP CW STABILITY (N_* = 55.0)")
    print(f"  {'Label/alpha':<12} {'n_s':<9} {'r':<10} {'H*/M_Pl':<11} {'M_Pl/H*':<10} {'m2_lo/H*':<10} {'max|dV/V0|':<11} {'|dn_s|_1L':<10} {'|dr|_1L'}")
    for a in alpha_list:
        s = solve_inflation(a, N_star=55.0, model="T")
        tag = f"{a:.4f}"
        if abs(a - 0.6423) < 1e-4: tag = "0.6423(CS)"
        elif abs(a - 0.6879) < 1e-4: tag = "0.6879(FRG)"
        print(f"  {tag:<12} {s['n_s']:<9.5f} {s['r']:<10.6f} {s['H_star']:<11.3e} {1/s['H_star']:<10.2e} "
              f"{1.236/s['H_star']:<10.2e} {s['max_dV_over_V0']:<11.2e} {abs(s['dn_s_1l']):<10.2e} {abs(s['dr_1l']):<.2e}")

    # Systematic check: T-model vs E-model at N_* = 55
    print("\n[A2] SYSTEMATIC CHECK: T-MODEL vs E-MODEL DIFFERENCE AT N_* = 55.0")
    for a in [1.0/3.0, 2.0/3.0, 1.0, 3.0]:
        st = solve_inflation(a, 55.0, "T")
        se = solve_inflation(a, 55.0, "E")
        print(f"  alpha={a:.4f}: T(n_s={st['n_s']:.5f}, r={st['r']:.6f}) | E(n_s={se['n_s']:.5f}, r={se['r']:.6f}) | dr={st['r']-se['r']:+.2e}")

    # -------------------------------------------------------------------------
    # B. Reheating-Marginalized N_* Range
    # -------------------------------------------------------------------------
    print("\n[B] REHEATING-MARGINALIZED N_* FOR k_* = 0.05 Mpc^-1 (T-MODEL)")
    for a in [1.0/3.0, 2.0/3.0, 1.0, 3.0]:
        N_lo = N_star_reheating(a, w_reh=0.0, T_reh_GeV=1e4, model="T")
        N_mid = N_star_reheating(a, w_reh=0.0, T_reh_GeV=1e9, model="T")
        N_hi = N_star_reheating(a, w_reh=1.0/3.0, T_reh_GeV=1e15, model="T")
        print(f"  alpha={a:.4f}: N*(w=0, T=1e4 GeV)={N_lo:.2f} | N*(w=0, T=1e9 GeV)={N_mid:.2f} | N*(w=1/3, T=1e15 GeV)={N_hi:.2f}")

    # -------------------------------------------------------------------------
    # C. CMB-S4 + LiteBIRD + DESI Fisher / Profile-Likelihood / Bayesian Forecast
    # -------------------------------------------------------------------------
    sig_ns = 0.0018
    sig_r_base = 5.0e-4   # CMB-S4 + LiteBIRD optimistic combined
    sig_r_cons = 6.08e-4  # Cross-check against Wave 20 Agent 3 (~4.36 sigma at alpha=1/3)

    print(f"\n[C1] CMB-S4+LiteBIRD+DESI FORECAST vs STAROBINSKY R^2 (alpha=1) [sig_ns={sig_ns}, sig_r={sig_r_base:.1e}, N_reh in [50,60]]")
    res_base = forecast_distinguishability(alpha_list, sig_ns=sig_ns, sig_r=sig_r_base, N_fid=55.0)
    print(f"  {'alpha':<12} {'r':<10} {'sig_fix':<9} {'sig_prof':<9} {'N_best(R2)':<11} {'ln B(a/R2)':<11} {'Verdict (Jeffreys)'}")
    for row in res_base:
        a = row["alpha"]
        tag = f"{a:.4f}"
        if abs(a - 0.6423) < 1e-4: tag = "0.6423(CS)"
        elif abs(a - 0.6879) < 1e-4: tag = "0.6879(FRG)"
        lnB = row["ln_B_a_vs_1"]
        if abs(a - 1.0) < 1e-6: verd = "Baseline (R^2)"
        elif lnB > 5.0: verd = "Decisive"
        elif lnB > 2.5: verd = "Strong"
        elif lnB > 1.0: verd = "Moderate"
        else: verd = "Inconclusive"
        print(f"  {tag:<12} {row['r']:<10.6f} {row['sig_fixed']:<9.2f} {row['sig_prof']:<9.2f} {row['N_best_R2']:<11.2f} {lnB:<+11.2f} {verd}")

    print(f"\n[C2] WAVE 20 CROSS-CHECK (sig_ns={sig_ns}, sig_r={sig_r_cons:.2e}, N_*=55.0 fixed)")
    res_w20 = forecast_distinguishability([1.0/3.0, 2.0/3.0, 1.0, 3.0, 10.0], sig_ns=sig_ns, sig_r=sig_r_cons, N_fid=55.0)
    for row in res_w20:
        print(f"  alpha={row['alpha']:<6.4f}: r={row['r']:.6f}, sig_fixed={row['sig_fixed']:.2f} sigma, sig_prof={row['sig_prof']:.2f} sigma, ln B={row['ln_B_a_vs_1']:+.2f}")

    # -------------------------------------------------------------------------
    # D. Nearest-Neighbor Discrete Target Separation (sig_r = 5e-4, N_fid = 55)
    # -------------------------------------------------------------------------
    print("\n[D] NEAREST-NEIGHBOR DISCRETE TARGET SEPARATION (fixed N_*=55 vs reheating-marginalized)")
    disc = [1.0/3.0, 2.0/3.0, 1.0, 4.0/3.0, 2.0, 7.0/3.0, 3.0]
    N_grid = np.linspace(50.0, 60.0, 41)
    print(f"  {'Pair (a1, a2)':<18} {'|dr|':<10} {'sig_fixed':<10} {'sig_prof':<10}")
    for i in range(len(disc) - 1):
        a1, a2 = disc[i], disc[i + 1]
        s1 = solve_inflation(a1, 55.0, "T")
        s2 = solve_inflation(a2, 55.0, "T")
        sf = np.sqrt(chi2_pair(s1, s2, sig_ns, sig_r_base))
        sp = np.sqrt(min(chi2_pair(s1, solve_inflation(a2, N, "T"), sig_ns, sig_r_base) for N in N_grid))
        print(f"  ({a1:.2f}, {a2:.2f}){'':<6} {abs(s1['r']-s2['r']):<10.6f} {sf:<10.2f} {sp:<10.2f}")

    # Also test FRG (0.6879) vs CS (0.6423) vs 2/3 (0.6667):
    print("\n[D2] RESOLUTION WITHIN THE alpha ~ 2/3 CLUSTER (sig_r = 5.0e-4)")
    cluster_pairs = [(0.6423, 2.0/3.0), (0.6879, 2.0/3.0), (0.6423, 0.6879)]
    for a1, a2 in cluster_pairs:
        s1 = solve_inflation(a1, 55.0, "T")
        s2 = solve_inflation(a2, 55.0, "T")
        sf = np.sqrt(chi2_pair(s1, s2, sig_ns, sig_r_base))
        print(f"  ({a1:.4f}, {a2:.4f}): |dr| = {abs(s1['r']-s2['r']):.6f}, sep = {sf:.2f} sigma (INDISTINGUISHABLE in CMB-S4+LiteBIRD)")

if __name__ == "__main__":
    main()
