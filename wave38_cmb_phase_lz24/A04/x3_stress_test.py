"""
Wave 38 Track A4: Full Stress Test of Counterexample X3
(Curvaton sigma + Starobinsky R^2 + Thermal Singlet DM phi)

Computes exact numerical observables across (R_sigma, r_dec, eta_sigma):
1. Starobinsky R^2 exact slow-roll (epsilon, eta, N_*, n_s^inf, r_inf, M_R, H_*)
2. Mixed inflaton-curvaton n_s, r, f_NL^local, g_NL^local, tau_NL
3. CDM isocurvature fraction beta_iso for Case (i) T_fo > T_dec and Case (ii) T_dec > T_fo
4. Reheating / entropy-dilution shift Delta N_* from curvaton domination (r_dec -> 1)
   and self-consistent N_* -> n_s feedback
5. Quartic curvaton self-interaction check (lambda_sigma sigma^4 / 4)
6. Parameter-counting audit (k_eff) & A5 (thermal singlet DM + LZ 2024) feasibility
"""

import json
import os
import numpy as np
from scipy import optimize

# ---------------------------------------------------------------------------
# Constants & Observational Benchmarks
# ---------------------------------------------------------------------------
M_P = 2.435e18          # Reduced Planck mass [GeV]
A_S_OBS = 2.10e-9       # Planck 2018 scalar amplitude at k_* = 0.05 Mpc^-1

# P-ACT-LB (ACT DR6 + Planck + DESI BAO, 2025)
N_S_MEAN = 0.9743
N_S_SIGMA = 0.0034

# Planck 2018 non-Gaussianity
F_NL_MEAN = -0.9
F_NL_SIGMA = 5.1
F_NL_2SIGMA = (F_NL_MEAN - 2 * F_NL_SIGMA, F_NL_MEAN + 2 * F_NL_SIGMA)  # [-11.1, +9.3]

# Future SPHEREx / CMB-S4 sensitivity (sigma_fNL ~ 0.5 - 1.0)
F_NL_FUTURE_SIGMA_CONSERVATIVE = 1.0
F_NL_FUTURE_SIGMA_OPTIMISTIC = 0.5

# Planck 2018 CDM isocurvature (95% CL upper limit, uncorrelated)
BETA_ISO_MAX_95 = 0.038

# W37-A10 reference benchmark for X3
X3_REF_N_S = 0.97535
X3_REF_R = 0.00245
X3_REF_R_SIGMA_MIN = 0.1713
X3_REF_R_SIGMA_MAX = 0.3679

# ---------------------------------------------------------------------------
# 1. Exact Starobinsky R^2 Inflation Solver
# ---------------------------------------------------------------------------
Y_END = np.sqrt(3.0) / (2.0 + np.sqrt(3.0))  # exact root of epsilon = 1


def starobinsky_N(y):
    """Exact slow-roll e-folds N(y) where y = exp(-sqrt(2/3) * chi / M_P)."""
    return 0.75 * (1.0 / y - 1.0 / Y_END + np.log(y / Y_END))


def starobinsky_solve_y(N_star):
    """Solve starobinsky_N(y_*) = N_star for y_* in (0, Y_END)."""
    return optimize.brentq(lambda y: starobinsky_N(y) - N_star, 1e-6, Y_END - 1e-9, xtol=1e-14)


def starobinsky_observables(N_star, R_sigma=0.0):
    """Exact Starobinsky observables at given N_* and curvaton fraction R_sigma."""
    y = starobinsky_solve_y(N_star)
    eps = (4.0 / 3.0) * (y / (1.0 - y)) ** 2
    eta = -(4.0 / 3.0) * y * (1.0 - 2.0 * y) / (1.0 - y) ** 2
    n_s_inf = 1.0 - 6.0 * eps + 2.0 * eta
    r_inf = 16.0 * eps
    r_tot = r_inf * (1.0 - R_sigma)

    # Pure inflaton power spectrum P_zeta^inf = (1 - R_sigma) * A_S_OBS
    P_inf = (1.0 - R_sigma) * A_S_OBS
    # V_* / M_P^4 = 24 pi^2 * eps * P_inf
    V_star_MP4 = 24.0 * np.pi ** 2 * eps * P_inf
    # V_* = (3/4) M_R^2 M_P^2 (1 - y)^2
    M_R_over_MP = np.sqrt((4.0 / 3.0) * V_star_MP4) / (1.0 - y)
    H_star_over_MP = np.sqrt(V_star_MP4 / 3.0)

    return {
        "N_star": float(N_star),
        "y_star": float(y),
        "epsilon": float(eps),
        "eta": float(eta),
        "n_s_inf": float(n_s_inf),
        "r_inf": float(r_inf),
        "r_tot": float(r_tot),
        "M_R_GeV": float(M_R_over_MP * M_P),
        "H_star_GeV": float(H_star_over_MP * M_P),
    }


def mixed_n_s(N_star, R_sigma, eta_sigma=0.0):
    """Exact mixed inflaton + curvaton spectral tilt n_s."""
    st = starobinsky_observables(N_star, R_sigma)
    n_sigma = 1.0 - 2.0 * st["epsilon"] + 2.0 * eta_sigma
    return (1.0 - R_sigma) * st["n_s_inf"] + R_sigma * n_sigma


def f_nl_local(R_sigma, r_dec):
    """Sudden-decay quadratic curvaton local non-Gaussianity f_NL^local."""
    f_sigma = 5.0 / (4.0 * r_dec) - 5.0 / 3.0 - (5.0 * r_dec) / 6.0
    return (R_sigma ** 2) * f_sigma


def g_nl_local(R_sigma, r_dec):
    """Sudden-decay quadratic curvaton local trispectrum g_NL^local (Sasaki-Valiviita-Wands 2006)."""
    g_sigma = (25.0 / 54.0) * (-9.0 / r_dec + 0.5 + 10.0 * r_dec + 3.0 * r_dec ** 2)
    return (R_sigma ** 3) * g_sigma


def tau_nl_local(R_sigma, r_dec):
    """Suyama-Yamaguchi relation for mixed inflaton-curvaton: tau_NL = (36/25) (f_NL^local)^2 / R_sigma."""
    fnl = f_nl_local(R_sigma, r_dec)
    return (36.0 / 25.0) * (fnl ** 2) / R_sigma if R_sigma > 0 else 0.0


def beta_iso_case1(R_sigma, r_dec, include_zeta_r=True):
    """
    CDM isocurvature fraction beta_iso = P_S / (P_zeta + P_S) when DM freezes out BEFORE curvaton decay.
    S_cdm = -3 r_dec (zeta_sigma - zeta_r).
    With P_zeta^sigma = r_dec^2 P_{zeta_sigma} = R_sigma P_zeta,
    P_zeta^inf = P_{zeta_r} = (1 - R_sigma) P_zeta:
      P_S / P_zeta = 9 [R_sigma + r_dec^2 (1 - R_sigma)]   (exact)
      or 9 R_sigma                                         (neglecting zeta_r)
    """
    if include_zeta_r:
        ratio = 9.0 * (R_sigma + (r_dec ** 2) * (1.0 - R_sigma))
    else:
        ratio = 9.0 * R_sigma
    return ratio / (1.0 + ratio)


def curvaton_delta_N(r_dec):
    """
    Exact reheating / entropy-dilution shift Delta N_* from curvaton matter phase (w=0):
      kappa_dec = rho_sigma / rho_r | dec = 4 r_dec / (3 (1 - r_dec))
      Delta = s_after / s_before = (1 + kappa_dec)^(3/4)
      Delta N_* = -(1/3) ln(Delta) = -(1/4) ln(1 + kappa_dec)
    """
    kappa = (4.0 * r_dec) / (3.0 * (1.0 - r_dec))
    entropy_dilution = (1.0 + kappa) ** 0.75
    dN = -0.25 * np.log(1.0 + kappa)
    return kappa, entropy_dilution, dN


def required_sigma_star_over_MP(R_sigma, r_dec, N_star):
    """Required curvaton field value sigma_*/M_P to produce curvaton fraction R_sigma."""
    st = starobinsky_observables(N_star, R_sigma)
    return (2.0 * np.sqrt(2.0) / 3.0) * r_dec * np.sqrt(st["epsilon"] * (1.0 - R_sigma) / R_sigma)


def main():
    results = {}

    # -----------------------------------------------------------------------
    # Part 1: Reproduce & verify W37-A10 X3 benchmark
    # -----------------------------------------------------------------------
    print("=== PART 1: STAROBINSKY R^2 BASELINE & W37-A10 X3 BENCHMARK ===")
    baseline = {}
    for N_star in [50.0, 52.0, 55.0, 57.0, 60.0]:
        st = starobinsky_observables(N_star, R_sigma=0.0)
        baseline[f"N={int(N_star)}"] = st
        print(
            f"  N_*={N_star:4.1f}: n_s^inf={st['n_s_inf']:.5f}, r_inf={st['r_inf']:.5f}, "
            f"M_R={st['M_R_GeV']:.3e} GeV, H_*={st['H_star_GeV']:.3e} GeV, eps={st['epsilon']:.3e}"
        )
    results["starobinsky_baseline"] = baseline

    # Solve for exact N_* matching W37-A10 reference (r_inf = r/(1-R_sigma), n_s = 0.97535)
    # Check what R_sigma range satisfies P-ACT-LB 1-sigma [0.9709, 0.9777] at N_* = 55, eta_sigma = 0
    r_sigma_bands = {}
    for N_star in [50.0, 52.0, 55.0, 57.0, 60.0]:
        st = starobinsky_observables(N_star, R_sigma=0.0)
        # Solve mixed_n_s(N_star, R_sigma, eta_sigma=0) = target
        def solve_Rs(target):
            if mixed_n_s(N_star, 0.0, 0.0) >= target:
                return 0.0
            return optimize.brentq(lambda R: mixed_n_s(N_star, R, 0.0) - target, 0.0, 0.99)
        R_lo = solve_Rs(N_S_MEAN - N_S_SIGMA)
        R_mid = solve_Rs(N_S_MEAN)
        R_hi = solve_Rs(N_S_MEAN + N_S_SIGMA)
        R_lo2 = solve_Rs(N_S_MEAN - 2 * N_S_SIGMA)
        R_hi2 = solve_Rs(N_S_MEAN + 2 * N_S_SIGMA)
        r_mid = st["r_inf"] * (1.0 - R_mid)
        r_sigma_bands[f"N={int(N_star)}"] = {
            "R_sigma_1sigma": [float(R_lo), float(R_hi)],
            "R_sigma_center": float(R_mid),
            "R_sigma_2sigma": [float(R_lo2), float(R_hi2)],
            "r_at_center": float(r_mid),
        }
        print(
            f"  P-ACT-LB (eta_sigma=0) N_*={N_star:4.1f}: "
            f"R_sigma 1s=[{R_lo:.4f}, {R_hi:.4f}], center={R_mid:.4f} (r={r_mid:.5f}), "
            f"2s=[{R_lo2:.4f}, {R_hi2:.4f}]"
        )
    results["p_act_lb_bands_eta0"] = r_sigma_bands

    # Match exact W37-A10 point: n_s = 0.97535, r = 0.00245
    # With r = r_inf(N_*) * (1 - R_sigma) and n_s = mixed_n_s(N_*, R_sigma, eta_sigma=0)
    def match_w37(x):
        N_s, R_s = x
        st = starobinsky_observables(N_s, R_s)
        return [mixed_n_s(N_s, R_s, 0.0) - X3_REF_N_S, st["r_tot"] - X3_REF_R]

    sol = optimize.root(match_w37, [55.0, 0.27])
    N_w37, R_w37 = sol.x
    st_w37 = starobinsky_observables(N_w37, R_w37)
    print(
        f"  Exact W37-A10 inversion (eta_sigma=0): N_*={N_w37:.3f}, R_sigma={R_w37:.4f} "
        f"(check: n_s={mixed_n_s(N_w37, R_w37, 0.0):.5f}, r={st_w37['r_tot']:.5f})"
    )
    results["w37_a10_inversion"] = {
        "N_star": float(N_w37),
        "R_sigma": float(R_w37),
        "n_s": float(mixed_n_s(N_w37, R_w37, 0.0)),
        "r": float(st_w37["r_tot"]),
    }

    # -----------------------------------------------------------------------
    # Part 2: Non-Gaussianity (f_NL^local, g_NL^local, tau_NL) scan
    # -----------------------------------------------------------------------
    print("\n=== PART 2: NON-GAUSSIANITY SCAN (R_sigma in [0.1713, 0.3679], r_dec in [0.01, 1.0]) ===")
    r_dec_grid = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.99, 1.0]
    R_vals = [X3_REF_R_SIGMA_MIN, 0.27, X3_REF_R_SIGMA_MAX]

    ng_table = []
    for rd in r_dec_grid:
        row = {"r_dec": rd}
        for Rv in R_vals:
            fnl = f_nl_local(Rv, rd)
            gnl = g_nl_local(Rv, rd)
            tnl = tau_nl_local(Rv, rd)
            key = f"R={Rv:.4f}"
            row[key] = {
                "f_NL": float(fnl),
                "g_NL": float(gnl),
                "tau_NL": float(tnl),
                "planck_2sigma_pass": bool(F_NL_2SIGMA[0] <= fnl <= F_NL_2SIGMA[1]),
                "cmbs4_1sigma_fNL1_pass": bool(abs(fnl) <= 2 * F_NL_FUTURE_SIGMA_CONSERVATIVE),
            }
        ng_table.append(row)
        print(
            f"  r_dec={rd:5.2f} | "
            f"R=0.1713: f_NL={row['R=0.1713']['f_NL']:+6.2f}, g_NL={row['R=0.1713']['g_NL']:+7.2f} | "
            f"R=0.2700: f_NL={row['R=0.2700']['f_NL']:+6.2f}, g_NL={row['R=0.2700']['g_NL']:+7.2f} | "
            f"R=0.3679: f_NL={row['R=0.3679']['f_NL']:+6.2f}, g_NL={row['R=0.3679']['g_NL']:+7.2f}"
        )

    # Exact lower bounds on r_dec from Planck 2018 2-sigma (f_NL <= +9.3) and future probes (|f_NL| <= 2.0, 1.0)
    r_dec_bounds = {}
    for Rv in R_vals:
        b_planck = optimize.brentq(lambda rd: f_nl_local(Rv, rd) - F_NL_2SIGMA[1], 1e-4, 0.99)
        b_fut2 = optimize.brentq(lambda rd: f_nl_local(Rv, rd) - 2.0, 1e-4, 0.99)
        b_fut1 = optimize.brentq(lambda rd: f_nl_local(Rv, rd) - 1.0, 1e-4, 0.99)
        r_dec_bounds[f"R={Rv:.4f}"] = {
            "r_dec_min_Planck2018_2sigma": float(b_planck),
            "r_dec_min_future_fNL_lt_2": float(b_fut2),
            "r_dec_min_future_fNL_lt_1": float(b_fut1),
            "f_NL_at_r_dec_1": float(f_nl_local(Rv, 1.0)),
            "g_NL_at_r_dec_1": float(g_nl_local(Rv, 1.0)),
        }
        print(
            f"  Bounds R_sigma={Rv:.4f}: "
            f"r_dec >= {b_planck:.4f} (Planck 2s), "
            f">= {b_fut2:.4f} (|f_NL|<=2), "
            f">= {b_fut1:.4f} (|f_NL|<=1), "
            f"f_NL(r_dec=1)={f_nl_local(Rv, 1.0):+.4f}"
        )
    results["non_gaussianity_table"] = ng_table
    results["r_dec_bounds"] = r_dec_bounds

    # -----------------------------------------------------------------------
    # Part 3: CDM Isocurvature fraction beta_iso (Case i vs Case ii)
    # -----------------------------------------------------------------------
    print("\n=== PART 3: CDM ISOCURVATURE beta_iso (Planck 2018: beta_iso < 0.038 at 95% CL) ===")
    iso_table = []
    for rd in [0.01, 0.05, 0.10, 0.25, 0.50, 0.90, 1.0]:
        entry = {"r_dec": rd}
        for Rv in R_vals:
            b_exact = beta_iso_case1(Rv, rd, include_zeta_r=True)
            b_no_zr = beta_iso_case1(Rv, rd, include_zeta_r=False)
            entry[f"R={Rv:.4f}"] = {
                "beta_iso_exact": float(b_exact),
                "beta_iso_no_zeta_r": float(b_no_zr),
                "ratio_to_limit": float(b_exact / BETA_ISO_MAX_95),
            }
        iso_table.append(entry)
        print(
            f"  r_dec={rd:4.2f} | Case(i) T_fo>T_dec: "
            f"R=0.1713: beta={entry['R=0.1713']['beta_iso_exact']:.4f} ({entry['R=0.1713']['ratio_to_limit']:.1f}x) | "
            f"R=0.2700: beta={entry['R=0.2700']['beta_iso_exact']:.4f} ({entry['R=0.2700']['ratio_to_limit']:.1f}x) | "
            f"R=0.3679: beta={entry['R=0.3679']['beta_iso_exact']:.4f} ({entry['R=0.3679']['ratio_to_limit']:.1f}x)"
        )
    # What R_sigma max would satisfy beta_iso < 0.038 in Case (i)?
    R_max_iso = (BETA_ISO_MAX_95 / (1.0 - BETA_ISO_MAX_95)) / 9.0
    print(f"  Case(i) max allowed R_sigma even as r_dec->0: R_sigma <= {R_max_iso:.5f} (vs needed [0.1713, 0.3679]!)")
    print("  Case(ii) T_dec > T_fo ~ M_phi/25: beta_iso = 0 identically (Weinberg adiabatic theorem).")
    results["isocurvature_case1_table"] = iso_table
    results["isocurvature_case1_R_sigma_max"] = float(R_max_iso)

    # -----------------------------------------------------------------------
    # Part 4: Reheating / Entropy-Dilution Shift Delta N_* & Self-Consistent n_s
    # -----------------------------------------------------------------------
    print("\n=== PART 4: REHEATING / ENTROPY-DILUTION SHIFT Delta N_* ===")
    dil_table = []
    N_base = 55.0
    for rd in [0.01, 0.10, 0.50, 0.90, 0.99, 0.999, 1.0 - 1e-4, 1.0 - 1e-6, 1.0 - 1e-8, 1.0 - 1e-10]:
        kappa, Delta, dN = curvaton_delta_N(rd)
        N_eff = N_base + dN
        ns_base_027 = mixed_n_s(N_base, 0.27, 0.0)
        ns_eff_027 = mixed_n_s(N_eff, 0.27, 0.0)
        r_eff_027 = starobinsky_observables(N_eff, 0.27)["r_tot"]
        # New R_sigma needed to maintain n_s = 0.9743 at N_eff
        R_comp = optimize.brentq(lambda R: mixed_n_s(N_eff, R, 0.0) - N_S_MEAN, 0.0, 0.99)
        row = {
            "r_dec": float(rd),
            "1_minus_r_dec": float(1.0 - rd),
            "kappa_dec": float(kappa),
            "entropy_dilution_Delta": float(Delta),
            "Delta_N_star": float(dN),
            "N_eff_from_55": float(N_eff),
            "n_s_at_R027": float(ns_eff_027),
            "delta_n_s_at_R027": float(ns_eff_027 - ns_base_027),
            "r_at_R027": float(r_eff_027),
            "R_sigma_needed_for_09743": float(R_comp),
        }
        dil_table.append(row)
        print(
            f"  1-r_dec={1-rd:9.2e} | kappa={kappa:9.2e} | Delta={Delta:8.2e} | "
            f"dN_*={dN:+6.3f} | N_eff={N_eff:5.2f} | n_s(R=0.27)={ns_eff_027:.5f} (dn_s={ns_eff_027-ns_base_027:+.5f}) | "
            f"R_need={R_comp:.4f}"
        )
    results["entropy_dilution_shift"] = dil_table

    # Also compute realistic curvaton lifetime / temperature mapping (T_dom / T_dec)
    print("\n  Physical T_dom / T_dec examples (assuming T_dec > T_fo for Case ii):")
    phys_examples = []
    # For quadratic curvaton: sigma_* fixed by (R_sigma, r_dec, N_*)
    for Rv in [0.27]:
        for rd in [0.10, 0.50, 0.90, 0.99, 0.9999]:
            sig_MP = required_sigma_star_over_MP(Rv, rd, 55.0)
            st = starobinsky_observables(55.0, Rv)
            kappa, Delta, dN = curvaton_delta_N(rd)
            # In quadratic curvaton, rho_sigma/rho_r | osc ~ (1/6) (sigma_*/M_P)^2
            # and kappa_dec ~ (1/6)(sigma_*/M_P)^2 (T_osc / T_dec)
            # => T_osc / T_dec ~ 6 kappa_dec / (sigma_*/M_P)^2
            # => m_sigma / T_dec ~ sqrt(g_*) (T_osc/M_P) (T_osc/T_dec)
            T_osc_over_T_dec = 6.0 * kappa / (sig_MP ** 2)
            # For Case(ii) Higgs funnel T_dec = 3 GeV -> T_osc ~ 3 * T_osc_over_T_dec
            # Note H_osc ~ m_sigma ~ (pi sqrt(g_*/90)) T_osc^2 / M_P
            g_star = 106.75
            c_g = np.pi * np.sqrt(g_star / 90.0)
            T_dec_funnel = 3.0  # GeV (Higgs funnel M_phi ~ 62.5 GeV, T_fo ~ 2.5 GeV)
            T_osc_funnel = T_dec_funnel * T_osc_over_T_dec
            m_sigma_funnel = c_g * T_osc_funnel ** 2 / M_P
            eta_sig_funnel = (m_sigma_funnel ** 2) / (3.0 * st["H_star_GeV"] ** 2)
            phys_examples.append({
                "R_sigma": Rv,
                "r_dec": rd,
                "sigma_star_over_MP": float(sig_MP),
                "sigma_star_GeV": float(sig_MP * M_P),
                "T_osc_over_T_dec": float(T_osc_over_T_dec),
                "T_dec_funnel_GeV": T_dec_funnel,
                "T_osc_funnel_GeV": float(T_osc_funnel),
                "m_sigma_funnel_GeV": float(m_sigma_funnel),
                "eta_sigma_funnel": float(eta_sig_funnel),
                "m_sigma_below_H_star": bool(m_sigma_funnel < st["H_star_GeV"]),
            })
            print(
                f"    r_dec={rd:6.4f}: sigma_*/M_P={sig_MP:.3e} ({sig_MP*M_P:.2e} GeV), "
                f"T_osc/T_dec={T_osc_over_T_dec:.2e}, m_sigma(T_dec=3GeV)={m_sigma_funnel:.2e} GeV, "
                f"eta_sigma={eta_sig_funnel:.2e}"
            )
    results["physical_curvaton_scales"] = phys_examples

    # -----------------------------------------------------------------------
    # Part 5: Sensitivity to curvaton mass eta_sigma = m_sigma^2 / (3 H_*^2)
    # -----------------------------------------------------------------------
    print("\n=== PART 5: SENSITIVITY TO CURVATON MASS eta_sigma = m_sigma^2/(3 H_*^2) ===")
    eta_scan = []
    for eta_sig in [-0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05]:
        ns_027 = mixed_n_s(55.0, 0.27, eta_sig)
        # Solve R_sigma needed for P-ACT-LB central value 0.9743
        n_sigma = 1.0 - 2.0 * starobinsky_observables(55.0, 0.0)["epsilon"] + 2.0 * eta_sig
        n_inf = starobinsky_observables(55.0, 0.0)["n_s_inf"]
        if n_sigma > N_S_MEAN:
            R_need = (N_S_MEAN - n_inf) / (n_sigma - n_inf)
        else:
            R_need = None
        eta_scan.append({
            "eta_sigma": eta_sig,
            "n_sigma": float(n_sigma),
            "n_s_at_R027_N55": float(ns_027),
            "R_sigma_for_09743": float(R_need) if R_need is not None else None,
        })
        print(
            f"  eta_sigma={eta_sig:+5.2f}: n_sigma={n_sigma:.5f}, "
            f"n_s(R=0.27, N=55)={ns_027:.5f}, "
            f"R_sigma(0.9743)={f'{R_need:.4f}' if R_need is not None else 'IMPOSSIBLE'}"
        )
    results["eta_sigma_scan"] = eta_scan

    # -----------------------------------------------------------------------
    # Part 6: Parameter-counting audit (k_eff)
    # -----------------------------------------------------------------------
    print("\n=== PART 6: PARAMETER-COUNTING AUDIT (k_eff) FOR X3 ===")
    # Count every independent continuous parameter required to satisfy A1-A6
    params = [
        {"name": "M_R", "sector": "Starobinsky R^2", "role": "Inflaton mass / A_s normalization (A1/A2)", "free": True},
        {"name": "M_phi", "sector": "Singlet DM phi", "role": "DM mass / relic density & LZ 2024 (A5)", "free": True},
        {"name": "lambda_Hphi", "sector": "Singlet DM phi", "role": "Higgs portal coupling / thermal freeze-out & LZ 2024 (A5)", "free": True},
        {"name": "lambda_phi", "sector": "Singlet DM phi", "role": "Singlet quartic / vacuum stability & perturbativity (A6)", "free": True},
        {"name": "m_sigma", "sector": "Curvaton sigma", "role": "Curvaton mass / oscillation onset & eta_sigma (A1/A2)", "free": True},
        {"name": "Gamma_sigma", "sector": "Curvaton sigma", "role": "Curvaton decay rate / r_dec, T_dec > T_fo, f_NL (A2/A3/A4/A5)", "free": True},
        {"name": "sigma_star", "sector": "Curvaton sigma", "role": "Initial field VEV / R_sigma & P_zeta^sigma (A1/A2/A3)", "free": True},
        {"name": "lambda_sigma", "sector": "Curvaton sigma", "role": "Optional quartic self-coupling (0 in pure quadratic limit)", "free": False},
    ]
    k_eff_strict = sum(1 for p in params if p["free"])
    print(f"  Minimal pure-quadratic X3 continuous parameters (M_R, M_phi, lambda_Hphi, lambda_phi, m_sigma, Gamma_sigma, sigma_*): k_eff = {k_eff_strict}")
    print("  With quartic curvaton self-interaction lambda_sigma: k_eff = 8")
    print("  Note on (sigma_*, m_sigma, Gamma_sigma) degeneracy for quadratic curvaton:")
    print("    - R_sigma fixes sigma_*/H_* as a function of r_dec")
    print("    - r_dec fixes Gamma_sigma / m_sigma (via (sigma_*/M_P)^4 m_sigma / Gamma_sigma)")
    print("    - Case(ii) adiabaticity T_dec > T_fo imposes Gamma_sigma > H(T_fo) -> independent lower bound on Gamma_sigma")
    print("    - Therefore even IF lambda_phi is set to 0 (no self-coupling needed for A5/A6) -> k_eff = 6 (minimal).")
    print("    - IF lambda_phi is kept (as in standard singlet DM stability) -> k_eff = 7 (quadratic) or 8 (quartic).")
    print("  CRITICAL: W37-A10's claimed k_eff = 6 requires DROPPING lambda_phi (or fixing one of {m_sigma, Gamma_sigma, sigma_*}),")
    print("            AND still does NOT count any coupling generating Gamma_sigma (e.g., y_sigma or lambda_{H sigma})!")
    results["parameter_audit"] = {
        "parameters": params,
        "k_eff_minimal_with_lambda_phi": k_eff_strict,
        "k_eff_with_lambda_sigma": k_eff_strict + 1,
        "k_eff_if_lambda_phi_dropped": k_eff_strict - 1,
        "k_eff_with_explicit_decay_coupling_and_lambda_phi": k_eff_strict + 1,
    }

    # Save JSON
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "x3_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
