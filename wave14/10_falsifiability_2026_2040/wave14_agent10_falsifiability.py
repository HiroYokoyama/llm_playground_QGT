#!/usr/bin/env python3
"""
Wave 14 Agent 10: 2026-2040 Multi-Probe Falsifiability v3
1. Correlated 3x3 Observational Covariance Audit for 2026-2040 CMB+LSS
2. Exact F_6^PF (O((l/M)^3)) vs F_5^PF (O((l/M)^2)) Multi-Messenger GW + ngEHT Contours
3. Frequency-Domain Boltzmann-Damped Teukolsky GW Echo Transfer Function & Matched-Filter SNR
"""

import json
import math
import numpy as np
from scipy import optimize, integrate

# Physical constants
G = 6.67430e-11          # m^3 kg^-1 s^-2
c = 2.99792458e8         # m/s
M_sun = 1.98847e30       # kg
t_sun = G * M_sun / c**3 # 4.92549e-6 s
l_Pl = 1.616255e-35      # m
r_sun = G * M_sun / c**2 # 1476.625 m


# ==============================================================================
# PART 1: CORRELATED 3x3 OBSERVATIONAL COVARIANCE AUDIT (CMB+LSS 2026-2040)
# ==============================================================================

def starobinsky_exact(N_e):
    """Exact Einstein-frame slow-roll observables for pure Starobinsky R + R^2/(6M^2).
    V(phi) = V0 * (1 - exp(-sqrt(2/3)*phi))^2.
    """
    # End of inflation: epsilon(y_e) = 1 => (4/3) y_e^2 / (1-y_e)^2 = 1 => y_e = sqrt(3) / (2 + sqrt(3))
    sqrt_23 = math.sqrt(2.0 / 3.0)
    y_e = math.sqrt(3.0) / (2.0 + math.sqrt(3.0))

    # Solve N_e = (3/4) * (1/y - 1/y_e + ln(y/y_e))
    def f_N(y):
        return 0.75 * (1.0 / y - 1.0 / y_e + math.log(y / y_e)) - N_e

    y = optimize.brentq(f_N, 1e-6, y_e * 0.9999)

    eps = (4.0 / 3.0) * y**2 / (1.0 - y)**2
    eta = (4.0 / 3.0) * y * (2.0 * y - 1.0) / (1.0 - y)**2
    # xi^2 = V' V''' / V^2
    # V' = 2 V0 sqrt(2/3) y (1-y)
    # V'' = -4/3 V0 y (1-2y)
    # V''' = 4/3 sqrt(2/3) V0 y (1-4y)
    xi2 = (16.0 / 9.0) * y**2 * (1.0 - 4.0 * y) / (1.0 - y)**2

    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = 16.0 * eps * eta - 24.0 * eps**2 - 2.0 * xi2
    return np.array([n_s, r, alpha_s])


def starobinsky_derivatives(N_e, dN=0.05):
    return (starobinsky_exact(N_e + dN) - starobinsky_exact(N_e - dN)) / (2.0 * dN)


def part1_cmb_lss_audit():
    print("=" * 80)
    print("PART 1: CORRELATED 3x3 OBSERVATIONAL COVARIANCE AUDIT (2026-2040 CMB+LSS)")
    print("=" * 80)

    N_e0 = 54.4
    sigma_Ne = 1.5

    # Baseline Pure Starobinsky at N_e = 54.4
    theta_star = starobinsky_exact(N_e0)
    dtheta_dNe = starobinsky_derivatives(N_e0)

    print(f"Pure Starobinsky (N_e={N_e0}): n_s={theta_star[0]:.6f}, r={theta_star[1]:.6f}, alpha_s={theta_star[2]:.6f}")
    print(f"dtheta/dN_e: dn_s/dN={dtheta_dNe[0]:.6f}, dr/dN={dtheta_dNe[1]:.6f}, dalpha_s/dN={dtheta_dNe[2]:.6f}")

    # 2026-2040 Joint CMB+LSS (LiteBIRD + CMB-S4 + Euclid/DESI) 1-sigma observational errors
    sig_ns = 0.0012
    sig_r = 0.0005
    sig_as = 0.0015
    sig_vec = np.array([sig_ns, sig_r, sig_as])

    # Models relative to Pure Starobinsky at N_e = 54.4 (from Wave 13 Agent 10 ICSF-HTN EFT parameterization)
    # Shifts delta_theta = [delta_ns, delta_r, delta_alpha_s]
    models = {
        "Pure Starobinsky":   np.array([ 0.0000,  0.00000,  0.00000]),
        "Pade [1/1]":         np.array([+0.0005, -0.00018, -0.00004]),
        "Log-RG (a=0.006)":   np.array([+0.0038, +0.00062, -0.00024]),
        "Log-RG (a=0.010)":   np.array([+0.0062, +0.00105, -0.00040]),
        "UV BiMet R^3":       np.array([+0.0001, -0.00005, -0.00001]),
        "M=6 LW":             np.array([-0.0008, +0.00015, +0.00006]),
        "Null r=0":           np.array([ 0.0000, -theta_star[1], 0.00000]),
    }

    # Reheating covariance matrix (rank-1)
    Sigma_reh = (sigma_Ne ** 2) * np.outer(dtheta_dNe, dtheta_dNe)

    rho_ns_as_list = [0.0, -0.4, -0.6]
    rho_ns_r_list = [-0.2, 0.0, +0.2]

    results = {}
    print("\nSurvey 1-sigma errors: sigma(n_s)=0.0012, sigma(r)=0.0005, sigma(alpha_s)=0.0015")
    print(f"Reheating prior: N_e = {N_e0} +/- {sigma_Ne}")
    print("\nModel shifts (delta_n_s, delta_r, delta_alpha_s) vs Pure Starobinsky:")
    for name, dth in models.items():
        print(f"  {name:20s}: dns={dth[0]:+.5f}, dr={dth[1]:+.5f}, das={dth[2]:+.5f}")

    # Evaluate full 3x3 correlation grid
    print("\n" + "-" * 80)
    print(f"{'Model':18s} | {'Diag Z':>7s} {'lnB':>6s} | {'(-0.4,0) Z':>10s} {'lnB':>6s} | {'(-0.6,-0.2) Z':>13s} {'lnB':>6s} | {'(-0.6,+0.2) Z':>13s} {'lnB':>6s}")
    print("-" * 80)

    def eval_pair(dth, rho_as, rho_r):
        R_corr = np.array([
            [1.0,    rho_r,  rho_as],
            [rho_r,  1.0,    0.0   ],
            [rho_as, 0.0,    1.0   ],
        ])
        # Verify positive definiteness
        eigvals = np.linalg.eigvalsh(R_corr)
        assert np.all(eigvals > 0), f"Non-PD corr matrix: {eigvals}"
        Sigma_obs = np.outer(sig_vec, sig_vec) * R_corr
        Sigma_tot = Sigma_obs + Sigma_reh
        chi2 = float(dth @ np.linalg.solve(Sigma_tot, dth))
        Z = math.sqrt(max(0.0, chi2))
        lnB = 0.5 * chi2
        return Z, lnB

    for name, dth in models.items():
        z_diag, b_diag = eval_pair(dth, 0.0, 0.0)
        z_m4_0, b_m4_0 = eval_pair(dth, -0.4, 0.0)
        z_m6_m2, b_m6_m2 = eval_pair(dth, -0.6, -0.2)
        z_m6_p2, b_m6_p2 = eval_pair(dth, -0.6, +0.2)
        print(f"{name:18s} | {z_diag:7.3f} {b_diag:6.2f} | {z_m4_0:10.3f} {b_m4_0:6.2f} | {z_m6_m2:13.3f} {b_m6_m2:6.2f} | {z_m6_p2:13.3f} {b_m6_p2:6.2f}")
        results[name] = {
            "delta_theta": dth.tolist(),
            "grid": {}
        }
        for r_as in rho_ns_as_list:
            for r_r in rho_ns_r_list:
                z, b = eval_pair(dth, r_as, r_r)
                results[name]["grid"][f"rho_as={r_as},rho_r={r_r}"] = {"Z": round(z, 4), "lnB": round(b, 4)}

    # Detailed range summary for Log-RG models across all 9 correlation pairs
    print("\nSummary of Z-sigma range across all 9 (rho(n_s,alpha_s), rho(n_s,r)) pairs:")
    for name in ["Log-RG (a=0.006)", "Log-RG (a=0.010)", "Null r=0", "Pade [1/1]", "M=6 LW"]:
        zs = [v["Z"] for v in results[name]["grid"].values()]
        bs = [v["lnB"] for v in results[name]["grid"].values()]
        z0 = results[name]["grid"]["rho_as=0.0,rho_r=0.0"]["Z"]
        print(f"  {name:18s}: diag Z={z0:.3f} | range Z=[{min(zs):.3f}, {max(zs):.3f}] (delta={max(zs)-min(zs):.3f}) | lnB=[{min(bs):.2f}, {max(bs):.2f}]")

    # Verify equivalence of Woodbury rank-1 reheating marginalization vs profiling over N_e
    dth_test = models["Log-RG (a=0.006)"]
    R_test = np.array([[1.0, -0.2, -0.6], [-0.2, 1.0, 0.0], [-0.6, 0.0, 1.0]])
    S_obs = np.outer(sig_vec, sig_vec) * R_test
    S_inv = np.linalg.inv(S_obs)
    def chi2_prof(dN):
        r = dth_test - dN * dtheta_dNe
        return float(r @ S_inv @ r) + (dN / sigma_Ne) ** 2
    res_prof = optimize.minimize_scalar(chi2_prof)
    chi2_woodbury = float(dth_test @ np.linalg.solve(S_obs + Sigma_reh, dth_test))
    print(f"\nWoodbury vs N_e-profiling check (Log-RG a=0.006, rho=(-0.6,-0.2)):")
    print(f"  Woodbury Z = {math.sqrt(chi2_woodbury):.6f}, Profiled Z = {math.sqrt(res_prof.fun):.6f}, diff = {abs(chi2_woodbury-res_prof.fun):.2e}")

    return results


# ==============================================================================
# PART 2: EXACT F_6^PF (O((l/M)^3)) vs F_5^PF (O((l/M)^2)) GW + ngEHT CONTOURS
# ==============================================================================

def horizon_max_spin_F6(eps):
    """Exact horizon-existence limit a_max(eps) / M for F_6^PF with eps = l/M.
    Delta_6(r) = r^2 - 2Mr + a^2 + r^2 * delta_f6(r) = 0,
    where delta_f6(r) = 10 M l^3 (4M - 3l) / r^5.
    Extremal condition: Delta_6(r_e) = 0 and Delta_6'(r_e) = 0.
    Setting M = 1, C_6(eps) = 10 * eps^3 * (4 - 3*eps):
      Delta_6(r) = r^2 - 2r + a^2 + C_6 / r^3
      Delta_6'(r) = 2r - 2 - 3 C_6 / r^4 = 0  =>  2 r^5 - 2 r^4 - 3 C_6 = 0
    """
    C6 = 10.0 * (eps ** 3) * (4.0 - 3.0 * eps)
    # Solve 2 r^5 - 2 r^4 - 3 C6 = 0 for r > 0
    def dD(r):
        return 2.0 * r - 2.0 - 3.0 * C6 / (r ** 4)
    # For C6 >= 0, unique root in [1, infinity)
    if C6 >= 0:
        r_e = optimize.brentq(dD, 1.0 if C6 > 0 else 1.0, max(5.0, (3.0 * C6)**0.25 + 2.0))
        a2_max = 2.0 * r_e - r_e ** 2 - C6 / (r_e ** 3)
        if a2_max < 0:
            return 0.0, r_e
        return math.sqrt(a2_max), r_e
    else:
        return 1.0, 1.0


def horizon_max_spin_F5(eps, c5=1.0):
    """Exact horizon-existence limit a_max(eps)/M for F_5^PF with delta_f5 = c5 M^2 l^2 / r^4.
    Delta_5(r) = r^2 - 2r + a^2 + c5 eps^2 / r^2 = 0.
    Delta_5'(r) = 2r - 2 - 2 c5 eps^2 / r^3 = 0.
    """
    C5 = c5 * (eps ** 2)
    if C5 <= 0:
        return 1.0, 1.0
    def dD(r):
        return 2.0 * r - 2.0 - 2.0 * C5 / (r ** 3)
    r_e = optimize.brentq(dD, 1.0, max(5.0, (2.0 * C5)**0.25 + 2.0))
    a2_max = 2.0 * r_e - r_e ** 2 - C5 / (r_e ** 2)
    if a2_max < 0:
        return 0.0, r_e
    return math.sqrt(a2_max), r_e


def kerr_prograde_lr(a):
    """Prograde equatorial light-ring radius r_LR / M for Kerr spin a/M in [0, 1)."""
    a_c = min(max(a, 0.0), 0.999999)
    return 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a_c)))


def fractional_qnm_shift(eps, a, order=6, c5=1.0):
    """Estimate fractional prograde eikonal QNM / shadow shift |delta omega / omega|
    induced by delta_f(r) evaluated at the Kerr prograde light ring r_LR(a):
      For static metric f = 1 - 2/r + delta_f, shadow radius b_c = r_LR / sqrt(f(r_LR)),
      so |delta b_c / b_c| = (1/2) |delta_f(r_LR)| / f_Kerr(r_LR),
      and eikonal QNM shift |delta omega / omega| = |delta b_c / b_c|.
    For rotating BH, we evaluate at the Kerr prograde r_LR(a) with effective f_eff = 1 - 2/r_LR + a^2/r_LR^2.
    """
    r_lr = kerr_prograde_lr(a)
    f0 = max(1e-3, 1.0 - 2.0 / r_lr + (a ** 2) / (r_lr ** 2))
    if order == 6:
        df = 10.0 * (eps ** 3) * (4.0 - 3.0 * eps) / (r_lr ** 5)
    elif order == 5:
        df = c5 * (eps ** 2) / (r_lr ** 4)
    else:
        raise ValueError(order)
    return 0.5 * abs(df) / f0


def solve_eps_for_threshold(a, target_frac, order=6, c5=1.0):
    """Find smallest eps = l/M in (0, 1.3] such that fractional shift == target_frac."""
    def g(eps):
        return fractional_qnm_shift(eps, a, order=order, c5=c5) - target_frac
    if g(1e-6) >= 0:
        return 1e-6
    eps_hi = 1.2 if order == 6 else 2.0
    if g(eps_hi) < 0:
        return None
    return optimize.brentq(g, 1e-6, eps_hi)


def part2_contours():
    print("\n" + "=" * 80)
    print("PART 2: EXACT F_6^PF (O((l/M)^3)) vs F_5^PF (O((l/M)^2)) GW + ngEHT CONTOURS")
    print("=" * 80)

    # 1. Exact horizon-existence curve a_max(l/M) for F_6^PF
    print("\nExact Horizon-Existence Limit a_max(l/M) for F_6^PF (delta_f6 = 10 M l^3 (4M-3l)/r^5):")
    eps_grid = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
    for e in eps_grid:
        amax6, re6 = horizon_max_spin_F6(e)
        amax5, re5 = horizon_max_spin_F5(e, c5=1.0)
        print(f"  l/M={e:4.2f} -> F_6^PF: a_max/M={amax6:.4f} (r_e/M={re6:.4f}) | F_5^PF (c5=1): a_max/M={amax5:.4f} (r_e/M={re5:.4f})")

    # Maximum l/M with ANY horizon at a=0
    def zero_a_f6(e):
        amax, _ = horizon_max_spin_F6(e)
        return amax - 1e-6
    # Find where a2_max == 0 at a=0
    def f6_a0_min(e):
        C6 = 10.0 * (e ** 3) * (4.0 - 3.0 * e)
        r_e = optimize.brentq(lambda r: 2*r - 2 - 3*C6/(r**4), 1.0, 5.0)
        return 2*r_e - r_e**2 - C6/(r_e**3)
    eps_crit_F6 = optimize.brentq(f6_a0_min, 0.05, 0.8)
    print(f"\n  => F_6^PF critical non-rotating horizon-loss limit: (l/M)_crit(a=0) = {eps_crit_F6:.4f}")

    # 2. Multi-messenger probe 1-sigma fractional sensitivities
    probes = {
        "LIGO O5":       0.030,   # 3.0% QNM frequency shift (1-sigma)
        "ngEHT":         0.010,   # 1.0% shadow radius shift (1-sigma)
        "ET+CE":         0.002,   # 0.2% QNM frequency shift (1-sigma)
        "LISA (MBHB+E)": 0.0003,  # 0.03% combined MBHB+EMRI (1-sigma)
    }
    spins = [0.0, 0.5, 0.7, 0.9]

    print("\nDetection Contours in (l/M) at fixed spin a/M: F_6^PF vs F_5^PF (c5=1)")
    print("Status: [IN] if a/M <= a_max(l/M), [OUT] if a/M > a_max(l/M) (beyond extremal limit!)")
    print("-" * 92)
    print(f"{'Probe':14s} | {'a/M':>4s} | {'F6 2sig':>8s} {'F6 5sig':>8s} {'a_max(5s)':>9s} {'Status':>6s} | {'F5 2sig':>8s} {'F5 5sig':>8s} {'Status':>6s}")
    print("-" * 92)

    contour_data = {}
    for pname, sig1 in probes.items():
        contour_data[pname] = {}
        for a in spins:
            e6_2 = solve_eps_for_threshold(a, 2.0 * sig1, order=6)
            e6_5 = solve_eps_for_threshold(a, 5.0 * sig1, order=6)
            e5_2 = solve_eps_for_threshold(a, 2.0 * sig1, order=5, c5=1.0)
            e5_5 = solve_eps_for_threshold(a, 5.0 * sig1, order=5, c5=1.0)

            am6_5, _ = horizon_max_spin_F6(e6_5) if e6_5 is not None else (0.0, 0.0)
            st6 = "IN" if (e6_5 is not None and a <= am6_5) else "OUT"

            am5_5, _ = horizon_max_spin_F5(e5_5, c5=1.0) if e5_5 is not None else (0.0, 0.0)
            st5 = "IN" if (e5_5 is not None and a <= am5_5) else "OUT"

            s_e6_2 = f"{e6_2:.4f}" if e6_2 is not None else "N/A"
            s_e6_5 = f"{e6_5:.4f}" if e6_5 is not None else "N/A"
            s_e5_2 = f"{e5_2:.4f}" if e5_2 is not None else "N/A"
            s_e5_5 = f"{e5_5:.4f}" if e5_5 is not None else "N/A"
            print(f"{pname:14s} | {a:4.1f} | {s_e6_2:>8s} {s_e6_5:>8s} {am6_5:9.4f} {st6:>6s} | {s_e5_2:>8s} {s_e5_5:>8s} {st5:>6s}")
            contour_data[pname][f"a={a}"] = {
                "F6_2sig": round(e6_2, 5) if e6_2 else None,
                "F6_5sig": round(e6_5, 5) if e6_5 else None,
                "F6_amax_at_5sig": round(am6_5, 5),
                "F6_5sig_status": st6,
                "F5_2sig": round(e5_2, 5) if e5_2 else None,
                "F5_5sig": round(e5_5, 5) if e5_5 else None,
                "F5_amax_at_5sig": round(am5_5, 5),
                "F5_5sig_status": st5,
            }

    return {"eps_crit_F6_a0": round(eps_crit_F6, 5), "contours": contour_data}


# ==============================================================================
# PART 3: BOLTZMANN-DAMPED TEUKOLSKY GW ECHO TRANSFER FUNCTION & MATCHED-FILTER SNR
# ==============================================================================

def kerr_qnm_220(a_star):
    """Berti-Cardoso-Starinets (2009) fitting formulas for Kerr (l=2, m=2, n=0) QNM:
      M * omega_R = f1 + f2 * (1 - a_star)^f3
      Q = q1 + q2 * (1 - a_star)^q3
      M * omega_I = M * omega_R / (2 Q)
    """
    f1, f2, f3 = 1.5251, -1.1568, 0.1292
    q1, q2, q3 = 0.7000, 1.4187, -0.4990
    wR = f1 + f2 * (1.0 - a_star) ** f3
    Q = q1 + q2 * (1.0 - a_star) ** q3
    wI = wR / (2.0 * Q)
    return wR, wI, Q


def kerr_params(M_solar, a_star):
    """Return physical Kerr horizon quantities in geometric units (M=1) and seconds."""
    M_sec = M_solar * t_sun
    M_m = M_solar * r_sun
    rp = 1.0 + math.sqrt(max(0.0, 1.0 - a_star ** 2))
    rm = 1.0 - math.sqrt(max(0.0, 1.0 - a_star ** 2))
    Omega_H = a_star / (2.0 * rp)  # M * Omega_H
    T_H = (rp - rm) / (4.0 * math.pi * (rp ** 2 + a_star ** 2))  # M * T_H
    # Planck-scale surface r_0 = r_+ + l_Pl
    eps_Pl = l_Pl / M_m
    # Exact cavity delay Delta t_echo ~ (1 / (2 pi T_H)) * ln((r_+ - r_-) / l_Pl) [in units of M]
    # Note: for a_star = 0, r_+ - r_- = 2, T_H = 1/(8 pi) => 1/(2 pi T_H) = 4, so Delta t = 4 ln(2/eps_Pl)
    delta_t_M = (1.0 / (2.0 * math.pi * T_H)) * math.log((rp - rm) / eps_Pl)
    delta_t_sec = delta_t_M * M_sec
    return {
        "M_sec": M_sec, "M_m": M_m, "rp": rp, "rm": rm,
        "Omega_H": Omega_H, "T_H": T_H, "eps_Pl": eps_Pl,
        "delta_t_M": delta_t_M, "delta_t_sec": delta_t_sec,
    }


def echo_snr_exact(M_solar, a_star, snr_rd, R0, boltzmann=True, m=2):
    """Compute exact comb-averaged matched-filter GW echo SNR:
      <|K(f)|^2>_comb = |T_BH|^4 |R_wall|^2 / (1 - |R_BH|^2 |R_wall|^2)
    weighted by the ringdown Lorentzian SNR spectrum |h_RD(f)|^2 / S_n(f)
    (locally flat S_n(f) across the QNM peak, normalized so int |h_RD|^2/S_n df = SNR_RD^2).

    BH barrier transmission (Poeschl-Teller / WKB greybody approximation):
      |T_BH(w)|^2 = 1 / (1 + exp(-(w - w_R) / w_I))   [with unitarity |R_BH|^2 = 1 - |T_BH|^2]
    Wall reflectivity:
      Constant:  R_wall(w) = R0
      Boltzmann: R_wall(w) = R0 * exp(-|w - m Omega_H| / (2 T_H))
    """
    kp = kerr_params(M_solar, a_star)
    wR, wI, Q = kerr_qnm_220(a_star)
    Omega_H = kp["Omega_H"]
    T_H = kp["T_H"]

    # Frequency grid in dimensionless units w = M * omega = 2 * pi * M * f
    w_min = max(1e-4, wR - 10.0 * wI)
    w_max = wR + 10.0 * wI
    w = np.linspace(w_min, w_max, 8000)

    # Ringdown Lorentzian power spectrum (normalized to integral 1)
    # Include both +wR peak for positive frequencies
    psd_rd = 1.0 / ((w - wR) ** 2 + wI ** 2)
    norm_rd = np.trapezoid(psd_rd, w)
    psd_rd /= norm_rd

    # BH barrier transmission & reflection (unitary Poeschl-Teller barrier)
    # Width scale matched to QNM damping rate w_I
    arg_T = np.clip(-(w - wR) / max(wI, 1e-6), -500.0, 500.0)
    T2 = 1.0 / (1.0 + np.exp(arg_T))
    Rbh2 = 1.0 - T2

    # Wall reflectivity
    if boltzmann:
        arg_B = np.clip(-np.abs(w - m * Omega_H) / (2.0 * T_H), -500.0, 0.0)
        Rwall = R0 * np.exp(arg_B)
    else:
        Rwall = np.full_like(w, R0)
    Rwall2 = Rwall ** 2

    # Exact comb-averaged |K(f)|^2 = T2^2 * Rwall2 / (1 - Rbh2 * Rwall2)
    # Cap denominator to avoid division by zero only at exact instability threshold
    denom = np.maximum(1.0 - Rbh2 * Rwall2, 1e-12)
    K2_avg = (T2 ** 2) * Rwall2 / denom

    frac_power = float(np.trapezoid(psd_rd * K2_avg, w))
    snr_echo = snr_rd * math.sqrt(max(0.0, frac_power))
    return snr_echo, frac_power, kp


def solve_R0_for_snr5(M_solar, a_star, snr_rd, boltzmann=True, target_snr=5.0):
    """Find R_0 in (0, 1] required to achieve SNR_echo = target_snr."""
    snr_max, _, _ = echo_snr_exact(M_solar, a_star, snr_rd, 1.0, boltzmann=boltzmann)
    if snr_max < target_snr:
        return None, snr_max
    def g(R0):
        s, _, _ = echo_snr_exact(M_solar, a_star, snr_rd, R0, boltzmann=boltzmann)
        return s - target_snr
    return optimize.brentq(g, 1e-6, 1.0), snr_max


def part3_echo_snr():
    print("\n" + "=" * 80)
    print("PART 3: BOLTZMANN-DAMPED TEUKOLSKY GW ECHO TRANSFER FUNCTION & MATCHED-FILTER SNR")
    print("=" * 80)

    configs = [
        ("ET+CE (60 M_sun, SNR_RD=150)",   60.0,  150.0),
        ("LISA (1e6 M_sun, SNR_RD=1000)", 1.0e6, 1000.0),
    ]
    spins = [0.0, 0.7, 0.9, 0.99]
    R0_vals = [0.1, 0.5, 1.0]

    echo_results = {}
    for label, M_sol, snr_rd in configs:
        print(f"\n--- {label} ---")
        print(f"{'a/M':>5s} | {'M*w_220':>7s} {'m*OmH':>7s} {'M*T_H':>8s} {'dt_echo[s]':>11s} | {'Const R=1':>9s} {'Boltz R=1':>9s} | {'R0(5s,Const)':>12s} {'R0(5s,Boltz)':>12s}")
        print("-" * 98)
        echo_results[label] = {}
        for a in spins:
            wR, wI, Q = kerr_qnm_220(a)
            s_c1, _, kp = echo_snr_exact(M_sol, a, snr_rd, 1.0, boltzmann=False)
            s_b1, _, _  = echo_snr_exact(M_sol, a, snr_rd, 1.0, boltzmann=True)
            r0_c, _ = solve_R0_for_snr5(M_sol, a, snr_rd, boltzmann=False)
            r0_b, _ = solve_R0_for_snr5(M_sol, a, snr_rd, boltzmann=True)

            sr0_c = f"{r0_c:.5f}" if r0_c is not None else ">1.0 (NO-GO)"
            sr0_b = f"{r0_b:.5f}" if r0_b is not None else ">1.0 (NO-GO)"
            print(f"{a:5.2f} | {wR:7.4f} {2*kp['Omega_H']:7.4f} {kp['T_H']:8.5f} {kp['delta_t_sec']:11.4g} | {s_c1:9.3f} {s_b1:9.4e} | {sr0_c:>12s} {sr0_b:>12s}")

            row = {
                "M_w220": round(wR, 5), "m_OmegaH": round(2*kp["Omega_H"], 5),
                "M_TH": round(kp["T_H"], 6), "dt_echo_sec": kp["delta_t_sec"],
                "snr_const_R1": round(s_c1, 4), "snr_boltz_R1": s_b1,
                "R0_5sig_const": round(r0_c, 6) if r0_c is not None else None,
                "R0_5sig_boltz": round(r0_b, 6) if r0_b is not None else None,
                "det_boltz_R1": s_b1 >= 5.0,
            }
            for r0 in R0_vals:
                sc, _, _ = echo_snr_exact(M_sol, a, snr_rd, r0, boltzmann=False)
                sb, _, _ = echo_snr_exact(M_sol, a, snr_rd, r0, boltzmann=True)
                row[f"const_R={r0}"] = round(sc, 4)
                row[f"boltz_R={r0}"] = sb
            echo_results[label][f"a={a}"] = row

    # Cross-check exact comb-averaged integral against direct phase quadrature
    a_chk = 0.7
    wR, wI, _ = kerr_qnm_220(a_chk)
    T2_chk = 0.5
    Rbh2_chk = 0.5
    Rwall_chk = 0.8
    exact_avg = (T2_chk ** 2) * (Rwall_chk ** 2) / (1.0 - Rbh2_chk * (Rwall_chk ** 2))
    num_avg, _ = integrate.quad(
        lambda phi: (T2_chk ** 2) * (Rwall_chk ** 2) / (abs(1.0 - math.sqrt(Rbh2_chk) * Rwall_chk * np.exp(-1j * phi)) ** 2),
        0.0, 2.0 * math.pi
    )
    num_avg /= (2.0 * math.pi)
    print(f"\nComb-average analytic vs numerical phase-quadrature check: analytic={exact_avg:.8f}, quad={num_avg:.8f}, rel_err={abs(exact_avg-num_avg)/exact_avg:.2e}")

    return echo_results


def main():
    p1 = part1_cmb_lss_audit()
    p2 = part2_contours()
    p3 = part3_echo_snr()

    out = {"part1_cmb_lss": p1, "part2_F6_vs_F5": p2, "part3_echo_snr": p3}
    out_path = "/working_dir/c_5faa9db46eb9148e/wave14_agent10_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved verified JSON results to {out_path}")


if __name__ == "__main__":
    main()
