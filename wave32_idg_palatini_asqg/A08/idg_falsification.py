import json
import numpy as np
import mpmath as mp

mp.mp.dps = 50


def idg_complex_plane_scan():
    """Test exp(z) essential singularity and divergent sectors for F_n(z) = exp(z^n)."""
    radii = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    thetas_deg = [0, 30, 45, 60, 90, 120, 135, 150, 180]
    results = {}
    for n in [1, 2, 3]:
        grid = []
        divergent_sector_fraction = 0.0
        thetas_dense = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
        re_zn = np.cos(n * thetas_dense)
        # Propagator P(z) = 1 / (z * exp(z^n)) blows up when Re(z^n) < 0
        divergent_sector_fraction = float(np.mean(re_zn < 0))
        for R in radii:
            row = {"R_k2_over_Ms2": R}
            for th in thetas_deg:
                th_rad = mp.radians(th)
                z = R * mp.exp(1j * th_rad)
                # P(z) = 1 / (z * exp(z^n))
                zn = z**n
                log10_abs_P = float((-mp.log(R) - mp.re(zn)) / mp.log(10))
                row[f"theta_{th}_log10_abs_P"] = round(log10_abs_P, 3)
            grid.append(row)
        results[f"n={n}"] = {
            "divergent_sector_fraction": round(divergent_sector_fraction, 4),
            "scan": grid,
        }
    return results


def idg_truncation_root_instability():
    """
    Truncate the IDG entire operator exp(z) to order N: P_N(z) = sum_{k=0}^N z^k / k!.
    Show that roots proliferate along the Szego curve and act as spurious ghost/tachyon poles.
    """
    out = []
    for N in [2, 4, 8, 12, 16, 20, 24, 30]:
        coeffs = [1.0 / mp.factorial(k) for k in range(N, -1, -1)]
        coeffs_f = [float(c) for c in coeffs]
        # Scale z = N * w to avoid overflow in numpy.roots for high N
        scaled_coeffs = [coeffs_f[i] * (N ** (N - i)) for i in range(N + 1)]
        w_roots = np.roots(scaled_coeffs)
        z_roots = N * w_roots
        n_complex_pairs = int(np.sum(np.abs(z_roots.imag) > 1e-8) // 2)
        n_real_neg = int(np.sum((np.abs(z_roots.imag) <= 1e-8) & (z_roots.real < 0)))
        n_real_pos = int(np.sum((np.abs(z_roots.imag) <= 1e-8) & (z_roots.real > 0)))
        min_abs = float(np.min(np.abs(z_roots)))
        max_abs = float(np.max(np.abs(z_roots)))
        min_re = float(np.min(z_roots.real))
        max_re = float(np.max(z_roots.real))
        out.append({
            "truncation_order_N": N,
            "total_spurious_poles": N,
            "complex_conjugate_pairs": n_complex_pairs,
            "real_negative_tachyons": n_real_neg,
            "real_positive_ghosts": n_real_pos,
            "min_abs_z": round(min_abs, 4),
            "max_abs_z": round(max_abs, 4),
            "min_re_z": round(min_re, 4),
            "max_re_z": round(max_re, 4),
            "ratio_min_abs_to_N": round(min_abs / N, 4),
        })
    return out


def idg_dispersion_arc_divergence():
    """
    Estimate the integral of |P(R e^{i theta})| along a semicircle of radius R in the complex k^2 plane.
    If this does not vanish (or grow slower than polynomial), standard dispersion relations fail.
    """
    out = []
    for R in [1.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
        # Log-sum-exp along upper semicircle theta in [0, pi]
        thetas = np.linspace(0, np.pi, 1000)
        log_integrand = -R * np.cos(thetas)  # since |exp(-z)| = exp(-R cos theta)
        max_log = float(np.max(log_integrand))
        log_integral = max_log + np.log(np.trapezoid(np.exp(log_integrand - max_log), thetas))
        log10_arc = float(log_integral / np.log(10))
        out.append({
            "R_k2_over_Ms2": R,
            "log10_arc_integral_n1": round(log10_arc, 3),
        })
    return out


def idg_newtonian_eotwash_bound():
    """
    In IDG with a(Box) = exp(-Box/M_s^2), the static Newtonian potential is:
    V(r) = -(G M / r) * erf(M_s r / 2).
    Find M_s such that fractional deviation |V - V_N| / |V_N| = erfc(M_s r / 2) <= 0.01 at r = 40 um.
    """
    hbar_c_eV_m = 1.973269804e-7
    r_m = 40e-6  # 40 micrometers (Eot-Wash 2020 scale)
    # erfc(x) = 0.01 -> x ~ 1.821386
    x_crit = float(mp.findroot(lambda x: mp.erfc(x) - 0.01, 1.8))
    M_s_eV = 2.0 * x_crit * hbar_c_eV_m / r_m
    return {
        "r_eotwash_um": 40.0,
        "x_crit_erfc_0p01": round(x_crit, 5),
        "M_s_min_eV": round(M_s_eV, 6),
        "M_s_min_meV": round(M_s_eV * 1e3, 3),
        "note": "Extremely weak from fifth-force alone (~0.018 eV); real constraints come from LHC/inflation (~10^13-10^16 GeV).",
    }


def main():
    result = {
        "candidate": "IDG (Non-Local Infinite-Derivative Gravity)",
        "complex_plane_essential_singularity": idg_complex_plane_scan(),
        "truncation_root_instability": idg_truncation_root_instability(),
        "dispersion_arc_divergence": idg_dispersion_arc_divergence(),
        "eotwash_fifth_force_bound": idg_newtonian_eotwash_bound(),
        "inflation_check": {
            "P_ACT_LB_ns_obs": 0.9743,
            "P_ACT_LB_ns_err": 0.0034,
            "IDG_R2_ns_N55": round(1.0 - 2.0 / 55.0, 4),
            "IDG_R2_ns_N60": round(1.0 - 2.0 / 60.0, 4),
            "IDG_R2_ns_N75": round(1.0 - 2.0 / 75.0, 4),
            "IDG_R2_tension_sigma_N60": round((0.9743 - (1.0 - 2.0 / 60.0)) / 0.0034, 2),
        },
        "parameters_k_eff": {
            "minimal_IDG_action_params": ["M_s", "F_1(Box) functional freedom", "F_2(Box) functional freedom", "F_3(Box) functional freedom"],
            "effective_free_parameters_finite": "infinity (entire function coefficients c_n in F_i(Box) = sum c_n (Box/M_s^2)^n)",
            "if_restricted_to_exp_minus_Box_Ms2_plus_SM": 4,
            "note": "Unfixing the entire function F(Box) gives infinite parameter freedom (epicycle stacking in function space).",
        },
    }
    with open("idg_falsification.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Wrote idg_falsification.json")
    print("Divergent sectors (n=1,2,3):",
          result["complex_plane_essential_singularity"]["n=1"]["divergent_sector_fraction"],
          result["complex_plane_essential_singularity"]["n=2"]["divergent_sector_fraction"],
          result["complex_plane_essential_singularity"]["n=3"]["divergent_sector_fraction"])
    print("Log10|P| at R=100, n=1, theta=180 (timelike):",
          result["complex_plane_essential_singularity"]["n=1"]["scan"][-1]["theta_180_log10_abs_P"])
    print("Log10 arc integral at R=100:", result["dispersion_arc_divergence"][-1]["log10_arc_integral_n1"])
    print("Eot-Wash M_s_min (meV):", result["eotwash_fifth_force_bound"]["M_s_min_meV"])


if __name__ == "__main__":
    main()
