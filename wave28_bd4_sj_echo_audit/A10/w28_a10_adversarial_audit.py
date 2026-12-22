"""
Wave 28 Track A10: Hostile First-Principles Referee
Adversarial Quantitative Audit of the Wave 28 ICSF-HTN Pivot
"""
import math
import json
import numpy as np

# ==============================================================================
# PHYSICAL CONSTANTS (SI and natural units where needed)
# ==============================================================================
c = 2.99792458e8          # m/s
G = 6.67430e-11           # m^3 kg^-1 s^-2
hbar = 1.054571817e-34    # J s
M_sun = 1.98847e30        # kg
eV = 1.602176634e-19      # J
GeV = 1e9 * eV

# Reduced Planck mass M_P = sqrt(hbar c / (8 pi G))
M_P_GeV = 2.43536e18      # GeV
l_P_m = math.sqrt(hbar * G / c**3)  # ~1.616e-35 m
t_P_s = l_P_m / c         # ~5.391e-44 s
M_P_kg = math.sqrt(hbar * c / G)

# Cosmological observables (Planck 2018)
A_s = 2.10e-9             # scalar amplitude
n_s = 0.9649              # spectral index
r_bound = 0.036           # BICEP/Keck 2021 upper bound
H0_km_s_Mpc = 67.4
Mpc_m = 3.085677581e22
H0_s = H0_km_s_Mpc * 1e3 / Mpc_m
t_H_s = 1.0 / H0_s
R_H_m = c * t_H_s

# ==============================================================================
# AUDIT 1: "NEW PATCHWORK" AUDIT — PARAMETER COUNT & SCALE DECOUPLING
# ==============================================================================
def audit_new_patchwork():
    results = {}
    # Inflationary parameters at N_* = 55
    N_star = 55.0
    # Starobinsky R + R^2/(6 M_S^2) = R + alpha_R2 * R^2 / M_P^2 (in L = M_P^2/2 * [R + R^2/(6 M_S^2)])
    # A_s = N_*^2 / (24 pi^2) * (M_S / M_P)^2
    M_S_over_MP = math.sqrt(24.0 * math.pi**2 * A_s) / N_star
    M_S_GeV = M_S_over_MP * M_P_GeV
    # Coefficient alpha_R2 in L = M_P^2/2 * R + alpha_R2 * R^2
    alpha_R2 = 1.0 / (12.0 * M_S_over_MP**2)
    # Alternative convention: L = M_P^2/2 * R + (alpha/2) * R^2 => alpha = 2 * alpha_R2
    alpha_R2_half_conv = 2.0 * alpha_R2

    # Pure Higgs inflation (alpha_R2 = 0) with lambda_H(mu_inf) ~ 0.01 (running at high scale) and 0.129 (EW)
    lambda_H_EW = 0.129
    lambda_H_inf = 0.01
    # A_s = lambda_H * N_*^2 / (12 pi^2 * xi^2)  [standard Bezrukov-Shaposhnikov: A_s = N^2 / (24 pi^2) * (lambda_H / xi^2)]
    xi_pure_EW = N_star * math.sqrt(lambda_H_EW / (24.0 * math.pi**2 * A_s))
    xi_pure_inf = N_star * math.sqrt(lambda_H_inf / (24.0 * math.pi**2 * A_s))

    # Unitarity cutoff for pure Higgs inflation: Lambda_U ~ M_P / xi
    Lambda_U_pure_EW = M_P_GeV / xi_pure_EW
    Lambda_U_pure_inf = M_P_GeV / xi_pure_inf
    H_inf_GeV = M_S_GeV / math.sqrt(3.0)  # approximate Starobinsky Hubble scale

    # Mixed Higgs-R^2 unitarity threshold: roughly xi^2 <= 12 * lambda_H * alpha_R2
    # Wait: Ema (2017) / Gorbunov-Tokareva (2018): UV cutoff restored to M_P when alpha_R2 >= xi^2 / (4 pi) or xi^2 / 12
    # Specifically, scalaron-Higgs coupling becomes strong unless xi <= sqrt(12 * alpha_R2) / (something) ~ 1e4
    xi_unitarity_bound = math.sqrt(alpha_R2) * 0.5  # conservative estimate O(sqrt(alpha_R2))

    # Ratio between scales
    # 1. Causal set scale ell_0 = l_P => M_CS = M_P (reduced: M_P_GeV)
    # 2. Scalaron scale M_S => M_CS / M_S
    scale_gap_CS_to_scalaron = M_P_GeV / M_S_GeV
    # 3. Electroweak / Higgs scale v = 246 GeV => M_CS / v
    scale_gap_CS_to_EW = M_P_GeV / 246.22
    # 4. BD4 smearing fine-tuning from W27-A2: epsilon ~ 1e-19
    bd4_eps_tuning = 1e-19
    # 5. Everpresent Lambda: N_Hubble in 4D ~ (R_H / l_P)^4
    N_Hubble_4D = (R_H_m / l_P_m)**4
    log10_N_Hubble = 4.0 * math.log10(R_H_m / l_P_m)
    sigma_Lambda_over_MP2 = 1.0 / math.sqrt(N_Hubble_4D)

    # Effective parameter count k_eff in pivoted ICSF-HTN vs single-action claims
    parameters = {
        "ell_0 (CS discreteness length)": "Independent (fixed by hand to ~l_P)",
        "epsilon_BD (BD4 smearing scale)": "Independent (relocated tuning ~1e-19 per W27-A2)",
        "xi (Higgs non-minimal coupling)": "Independent (free, unitarity-bounded)",
        "alpha_R2 (R^2 scalaron coupling)": "Independent (~5e8 to 1e9 from CMB A_s)",
        "alpha_Lambda (Everpresent Lambda O(1) coeff)": "Independent (stochastic amplitude)",
        "lambda_SJ / slab cutoff (SJ regularization)": "Independent (MMI fails at lam=0.02 per W27-A3)",
    }

    results = {
        "N_star": N_star,
        "M_S_over_MP": M_S_over_MP,
        "M_S_GeV": M_S_GeV,
        "alpha_R2_L_eq_alpha_R2": alpha_R2,
        "alpha_R2_L_eq_half_alpha_R2": alpha_R2_half_conv,
        "xi_pure_EW": xi_pure_EW,
        "xi_pure_inf": xi_pure_inf,
        "Lambda_U_pure_EW_GeV": Lambda_U_pure_EW,
        "Lambda_U_pure_inf_GeV": Lambda_U_pure_inf,
        "H_inf_GeV": H_inf_GeV,
        "xi_unitarity_bound_approx": xi_unitarity_bound,
        "scale_gap_MP_over_MS": scale_gap_CS_to_scalaron,
        "scale_gap_MP_over_vEW": scale_gap_CS_to_EW,
        "bd4_epsilon_tuning_W27_A2": bd4_eps_tuning,
        "log10_N_Hubble_4D": log10_N_Hubble,
        "log10_sigma_Lambda_over_MP2": math.log10(sigma_Lambda_over_MP2),
        "k_eff_inflation_only": 2,
        "k_eff_pivoted_composite": len(parameters),
        "parameters": parameters,
    }
    return results

# ==============================================================================
# AUDIT 2: HORIZON-WALL DILEMMA AUDIT (Kerr a* = 0.67, W27-A3 & W27-A4)
# ==============================================================================
def audit_horizon_wall():
    a_star = 0.67  # W27-A3 Kerr spin parameter
    m_mode = 2
    l_mode = 2

    # In geometric units G = c = M = 1:
    r_plus = 1.0 + math.sqrt(1.0 - a_star**2)
    r_minus = 1.0 - math.sqrt(1.0 - a_star**2)
    kappa = (r_plus - r_minus) / (2.0 * (r_plus**2 + a_star**2))
    T_H = kappa / (2.0 * math.pi)
    Omega_H = a_star / (r_plus**2 + a_star**2)

    # Berti, Cardoso, Starinets (2009) fitting formula for Kerr l=2, m=2, n=0 QNM:
    # M omega_R = f1 + f2 * (1 - a_star)^f3
    f1, f2, f3 = 1.5251, -1.1568, 0.1292
    q1, q2, q3 = 0.7000, 1.4187, -0.4990
    M_omega_R = f1 + f2 * (1.0 - a_star)**f3
    Q_factor = q1 + q2 * (1.0 - a_star)**q3
    M_omega_I = -M_omega_R / (2.0 * Q_factor)

    # Horizon-frame frequency: omega_tilde = omega_R - m * Omega_H
    M_omega_tilde = M_omega_R - m_mode * Omega_H

    # Boltzmann reflectivity (Oshita, Wang, Afshordi 2020):
    # |R_Boltz| = exp(-|omega_R - m * Omega_H| / (2 * T_H))
    R_Boltz_horizon_frame = math.exp(-abs(M_omega_tilde) / (2.0 * T_H))

    # Lab-frame (zero Omega_H shift) Boltzmann reflectivity for comparison
    R_Boltz_lab_frame = math.exp(-M_omega_R / (2.0 * T_H))

    # Alternative factor pi * omega_tilde / kappa (= omega_tilde / (2 T_H), identical!)
    # Check what effective frequency gives |R_Boltz| = 0.1304 (from W27-A3):
    target_R = 0.1304
    ratio_needed = -2.0 * math.log(target_R)  # |omega - m Omega_H| / T_H
    M_omega_implied_by_W27 = ratio_needed * T_H

    # Compare bulk CS dispersion reflectivity vs Boltzmann wall
    R_bulk_CS = 1e-80
    echo_amplitude_suppression = R_bulk_CS / target_R
    echo_energy_suppression = (R_bulk_CS / target_R)**2

    # Echo delay time universality:
    # Delta t_echo = 2 * |r*(r_peak) - r*(r_+ + delta_r)| ~ (1/kappa) * ln(M / delta_r)
    # In geometric units, approximate r_plus + delta_r -> leading log term:
    # Check for GW150914-like M = 62 M_sun and LISA SMBH M = 1e6 M_sun
    def echo_delay_stats(M_msun, wall_ratios):
        M_m = G * (M_msun * M_sun) / c**2
        M_s = M_m / c
        out = {}
        dt_base = None
        for label, ratio in wall_ratios:
            delta_r_m = ratio * l_P_m
            # Tortoise coordinate near horizon: r* ~ (1 / (2 kappa)) ln((r - r_+)/(2 M))
            # So 2 |r*(r_peak) - r*(r_+ + delta_r)| ~ (1/kappa) * ln(M / delta_r)
            dt_M = (1.0 / kappa) * math.log(M_m / delta_r_m)
            dt_s = dt_M * M_s
            if dt_base is None:
                dt_base = dt_s
            frac_shift = (dt_s - dt_base) / dt_base
            out[label] = {
                "ell_over_lP": ratio,
                "dt_echo_M": dt_M,
                "dt_echo_s": dt_s,
                "frac_shift_vs_lP": frac_shift,
            }
        return out

    wall_ratios = [
        ("l_P (Planck wall)", 1.0),
        ("10 l_P", 10.0),
        ("1e2 l_P", 1e2),
        ("1e5 l_P", 1e5),
        ("1e10 l_P", 1e10),
    ]

    delays_62 = echo_delay_stats(62.0, wall_ratios)
    delays_1e6 = echo_delay_stats(1e6, wall_ratios)

    return {
        "a_star": a_star,
        "r_plus_M": r_plus,
        "r_minus_M": r_minus,
        "kappa_M": kappa,
        "T_H_M": T_H,
        "Omega_H_M": Omega_H,
        "M_omega_220_R": M_omega_R,
        "M_omega_220_I": M_omega_I,
        "M_omega_tilde_horizon": M_omega_tilde,
        "R_Boltz_horizon_frame_220": R_Boltz_horizon_frame,
        "R_Boltz_lab_frame_220": R_Boltz_lab_frame,
        "W27_A3_R_Boltz_reported": target_R,
        "ratio_omega_over_TH_for_W27": ratio_needed,
        "M_omega_implied_by_W27_R": M_omega_implied_by_W27,
        "R_bulk_CS": R_bulk_CS,
        "amplitude_suppression_vs_wall": echo_amplitude_suppression,
        "energy_suppression_vs_wall": echo_energy_suppression,
        "echo_delays_62_Msun": delays_62,
        "echo_delays_1e6_Msun": delays_1e6,
    }

# ==============================================================================
# AUDIT 3: NON-PERTURBATIVE VIABILITY AUDIT (W27-A1 Sign Problem & 1st-Order)
# ==============================================================================
def audit_nonperturbative():
    # W27-A1: Lorentzian sign problem collapses max tilt angle to theta_max = 5.50 deg at N = 64
    N_ref = 64.0
    theta_ref_deg = 5.50
    theta_ref_rad = math.radians(theta_ref_deg)

    # Model 1: Power-law collapse theta_max(N) = theta_0 * (N / N_ref)^(-p)
    # Using conservative p = 0.5, 1.0, 1.5
    tilt_extrap = {}
    for p in [0.5, 1.0, 1.5]:
        tilt_extrap[f"power_law_p={p}"] = {
            f"N={N}": theta_ref_deg * (N / N_ref)**(-p)
            for N in [64, 256, 1024, 10000, 1e6]
        }

    # Model 2: Average phase / sign problem scaling |<e^{iS}>| ~ exp(-c * N^alpha)
    # At N = 64, if sin(theta_max) ~ 0.09585 corresponds to effective tilt window before oscillation collapse,
    # even a very mild extensive sign problem with delta_f = 0.05 or 0.1 per element gives:
    # M_MC = (1 / (0.01)^2) * exp(2 * delta_f * N)
    mc_scaling = {}
    for delta_f in [0.02, 0.05, 0.10]:
        mc_scaling[f"extensive_delta_f={delta_f}"] = {}
        for N in [64, 256, 1024, 4096]:
            log10_M = 4.0 + (2.0 * delta_f * N) / math.log(10.0)
            mc_scaling[f"extensive_delta_f={delta_f}"][f"N={N}"] = {
                "avg_phase_log10": -(delta_f * N) / math.log(10.0),
                "required_MC_samples_log10": log10_M,
            }

    # Kleitman-Rothschild (1975) entropic dominance in 4D:
    # log2 |P_N| = N^2 / 4 + O(N log N) => ln |P_N| = (ln 2 / 4) * N^2
    # vs Benincasa-Dowker action |S_BD| ~ O(N) (typically c_BD * N with c_BD ~ O(1))
    kr_entropy_vs_bd = {}
    for N in [64, 256, 1024, 10000]:
        S_KR = (math.log(2.0) / 4.0) * (N**2)
        S_BD_est = 1.0 * N  # O(N) action scale
        ratio_KR_to_BD = S_KR / S_BD_est
        kr_entropy_vs_bd[f"N={N}"] = {
            "ln_KR_states": S_KR,
            "S_BD_order_N": S_BD_est,
            "ratio_KR_over_BD": ratio_KR_to_BD,
        }

    # 1st-order transition barrier: tunneling time ~ exp(sigma * N^((d-1)/d))
    # Comparing d=2 (N^(1/2)) vs d=4 (N^(3/4)) at sigma = 1.0
    first_order_barrier = {}
    for N in [64, 256, 1024, 10000]:
        barrier_2d = N**0.5
        barrier_4d = N**0.75
        first_order_barrier[f"N={N}"] = {
            "2D_barrier_log_tau": barrier_2d,
            "4D_barrier_log_tau": barrier_4d,
            "log10_tau_4D": barrier_4d / math.log(10.0),
        }

    return {
        "W27_A1_N_ref": N_ref,
        "W27_A1_theta_max_deg": theta_ref_deg,
        "W27_A1_sin_theta_max": math.sin(theta_ref_rad),
        "tilt_angle_extrapolation_deg": tilt_extrap,
        "sign_problem_MC_complexity": mc_scaling,
        "KR_entropy_vs_BD_action": kr_entropy_vs_bd,
        "first_order_tunneling_barrier": first_order_barrier,
        "Hubble_4D_N_approx_log10": 4.0 * math.log10(R_H_m / l_P_m),
    }

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    a1 = audit_new_patchwork()
    a2 = audit_horizon_wall()
    a3 = audit_nonperturbative()

    report = {
        "audit_1_new_patchwork": a1,
        "audit_2_horizon_wall_dilemma": a2,
        "audit_3_nonperturbative_viability": a3,
    }

    with open("/working_dir/c_513931c8674a6b5c/w28_a10_audit_results.json", "w") as f:
        json.dump(report, f, indent=2)

    print("=== AUDIT 1: NEW PATCHWORK & SCALE DECOUPLING ===")
    print(f"M_S / M_P = {a1['M_S_over_MP']:.4e}  (M_S = {a1['M_S_GeV']:.3e} GeV)")
    print(f"alpha_R2 (L = M_P^2/2 R + alpha R^2) = {a1['alpha_R2_L_eq_alpha_R2']:.3e}")
    print(f"alpha_R2 (L = M_P^2/2 R + alpha/2 R^2) = {a1['alpha_R2_L_eq_half_alpha_R2']:.3e}")
    print(f"Pure Higgs xi (lambda_H=0.129): {a1['xi_pure_EW']:.1f}, Lambda_U = {a1['Lambda_U_pure_EW_GeV']:.3e} GeV")
    print(f"Pure Higgs xi (lambda_H=0.01):  {a1['xi_pure_inf']:.1f}, Lambda_U = {a1['Lambda_U_pure_inf_GeV']:.3e} GeV")
    print(f"Approx H_inf = {a1['H_inf_GeV']:.3e} GeV")
    print(f"Scale gap M_P / M_S = {a1['scale_gap_MP_over_MS']:.3e} (~{math.log10(a1['scale_gap_MP_over_MS']):.2f} decades)")
    print(f"Scale gap M_P / v_EW = {a1['scale_gap_MP_over_vEW']:.3e} (~{math.log10(a1['scale_gap_MP_over_vEW']):.2f} decades)")
    print(f"BD4 smearing tuning (W27-A2): epsilon ~ {a1['bd4_epsilon_tuning_W27_A2']:.1e}")
    print(f"4D Hubble causal-set cardinality: log10(N_H) = {a1['log10_N_Hubble_4D']:.2f}")
    print(f"Everpresent Lambda RMS: log10(sigma_Lambda / M_P^2) = {a1['log10_sigma_Lambda_over_MP2']:.2f}")
    print(f"k_eff (inflation sector only): {a1['k_eff_inflation_only']}")
    print(f"k_eff (pivoted composite total): {a1['k_eff_pivoted_composite']}")

    print("\n=== AUDIT 2: HORIZON-WALL DILEMMA (Kerr a*=0.67) ===")
    print(f"r_+ = {a2['r_plus_M']:.4f} M, r_- = {a2['r_minus_M']:.4f} M")
    print(f"kappa = {a2['kappa_M']:.5f} /M, T_H = {a2['T_H_M']:.5f} /M, Omega_H = {a2['Omega_H_M']:.5f} /M")
    print(f"Kerr 220 QNM (Berti09): M*omega = {a2['M_omega_220_R']:.4f} {a2['M_omega_220_I']:+.4f} i")
    print(f"Horizon-frame M*(omega_R - 2*Omega_H) = {a2['M_omega_tilde_horizon']:.5f}")
    print(f"|R_Boltz| (horizon frame, 220 QNM) = {a2['R_Boltz_horizon_frame_220']:.4f}")
    print(f"|R_Boltz| (lab frame, no Omega_H)  = {a2['R_Boltz_lab_frame_220']:.4e}")
    print(f"W27-A3 |R_Boltz| = {a2['W27_A3_R_Boltz_reported']:.4f} implies |omega_eff| / T_H = {a2['ratio_omega_over_TH_for_W27']:.4f} (M*omega_eff = {a2['M_omega_implied_by_W27_R']:.5f})")
    print(f"Bulk CS |R_bulk| = {a2['R_bulk_CS']:.1e} => amplitude suppression = {a2['amplitude_suppression_vs_wall']:.2e}, energy = {a2['energy_suppression_vs_wall']:.2e}")
    print("Echo delay times (62 M_sun remnant):")
    for k, v in a2['echo_delays_62_Msun'].items():
        print(f"  {k:20s}: dt = {v['dt_echo_s']:.4f} s ({v['dt_echo_M']:.1f} M), shift vs l_P = {v['frac_shift_vs_lP']*100:+.2f}%")
    print("Echo delay times (1e6 M_sun LISA SMBH):")
    for k, v in a2['echo_delays_1e6_Msun'].items():
        print(f"  {k:20s}: dt = {v['dt_echo_s']:.1f} s ({v['dt_echo_M']:.1f} M), shift vs l_P = {v['frac_shift_vs_lP']*100:+.2f}%")

    print("\n=== AUDIT 3: NON-PERTURBATIVE VIABILITY ===")
    print(f"W27-A1 anchor: N={a3['W27_A1_N_ref']:.0f}, theta_max={a3['W27_A1_theta_max_deg']:.2f} deg (sin={a3['W27_A1_sin_theta_max']:.4f})")
    print("Tilt angle collapse extrapolation (deg):")
    for model, vals in a3['tilt_angle_extrapolation_deg'].items():
        row = ", ".join(f"{k}: {v:.3f}°" for k, v in vals.items())
        print(f"  {model}: {row}")
    print("Sign problem MC samples log10(M_MC) for 1% precision:")
    for model, vals in a3['sign_problem_MC_complexity'].items():
        row = ", ".join(f"{k}: 10^{v['required_MC_samples_log10']:.1f}" for k, v in vals.items())
        print(f"  {model}: {row}")
    print("Kleitman-Rothschild entropy vs BD action:")
    for k, v in a3['KR_entropy_vs_BD_action'].items():
        print(f"  {k:8s}: ln|KR| = {v['ln_KR_states']:.1f}, S_BD ~ {v['S_BD_order_N']:.0f}, ratio = {v['ratio_KR_over_BD']:.1f}x")
    print("1st-order transition barrier (sigma=1):")
    for k, v in a3['first_order_tunneling_barrier'].items():
        print(f"  {k:8s}: ln(tau_2D) = {v['2D_barrier_log_tau']:.1f}, ln(tau_4D) = {v['4D_barrier_log_tau']:.1f} (10^{v['log10_tau_4D']:.1f})")
    print("\nSaved JSON results to /working_dir/c_513931c8674a6b5c/w28_a10_audit_results.json")
