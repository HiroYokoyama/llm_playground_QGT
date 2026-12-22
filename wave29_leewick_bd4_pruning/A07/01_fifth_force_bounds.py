#!/usr/bin/env python3
"""
Wave 29 Track A7 — Script 1:
Laboratory & Astrophysical Yukawa / Oscillatory Fifth-Force Bounds
on BD4 Lee-Wick scale M_LW and non-analytic k^4 ln(k) branch-cut tail.
"""

import json
import csv
import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma

# Physical constants (SI and natural units)
hbar_c_eV_m = 1.973269804e-7      # hbar * c in eV * m
hbar_c_eV_um = 1.973269804e-1     # hbar * c in eV * um
M_pl_eV = 1.220890e28             # Planck mass in eV
L_pl_m = 1.616255e-35             # Planck length in m

# BD4 parameters from Wave 28 (W28-A3 & W28-A8)
RE_MLW_DIM = 5.05224
IM_MLW_DIM = -0.37560
ABS_MLW_DIM = math.hypot(RE_MLW_DIM, IM_MLW_DIM)
C2_LOG = -0.38985


def v_ratio_lw(r, ell_s, alpha_lw=4.0/3.0, phi=0.0):
    """Fractional deviation dV/V_N from the BD4 complex Lee-Wick pole."""
    re_m = RE_MLW_DIM / ell_s
    im_m = IM_MLW_DIM / ell_s
    return alpha_lw * np.exp(-re_m * r) * np.cos(im_m * r + phi)


def v_ratio_log_dim2(r, ell_s, c2_log=C2_LOG):
    """
    Fractional deviation dV/V_N from the non-analytic branch-cut tail
    when the wave operator is Box * F_4(k^2 ell_s^2) = k^2 [1 + c_{2,log} k^2 ell_s^2 ln(k ell_s)].
    Using the exact 3D distributional Fourier transform:
      FT[ln k](r) = -1 / (4 pi r^3)
    => dV_log(r) / V_N(r) = c_{2,log} * (ell_s / r)^2.
    """
    return c2_log * (ell_s / r) ** 2


def v_ratio_log_dim4(r, ell_s, c2_log=C2_LOG):
    """
    Alternative interpretation: if F_4(k^2 ell_s^2) = 1 + c_{2,log} k^4 ell_s^4 ln(k ell_s),
    then 1/(k^2 F_4) ~ 1/k^2 - c_{2,log} k^2 ell_s^4 ln(k ell_s).
    Using the exact 3D distributional Fourier transform:
      FT[k^2 ln k](r) = +3 / (2 pi r^5)
    => dV_log(r) / V_N(r) = -6 * c_{2,log} * (ell_s / r)^4.
    """
    return -6.0 * c2_log * (ell_s / r) ** 4


def verify_fourier_identities():
    """Verify the 3D distributional Fourier transform coefficients analytically via Gamma limit."""
    eps = 1e-7
    def coeff(lam):
        return (2.0 ** lam) / (math.pi ** 1.5) * gamma((3.0 + lam) / 2.0) / gamma(-lam / 2.0)

    ft_ln_k_at_0 = (coeff(eps) - coeff(-eps)) / (2.0 * eps)
    ft_k2_ln_k_at_2 = (coeff(2.0 + eps) - coeff(2.0 - eps)) / (2.0 * eps)
    exact_0 = -1.0 / (4.0 * math.pi)
    exact_2 = +3.0 / (2.0 * math.pi)
    return {
        "FT_ln_k_numerical_deriv": ft_ln_k_at_0,
        "FT_ln_k_exact": exact_0,
        "FT_ln_k_rel_err": abs(ft_ln_k_at_0 - exact_0) / abs(exact_0),
        "FT_k2_ln_k_numerical_deriv": ft_k2_ln_k_at_2,
        "FT_k2_ln_k_exact": exact_2,
        "FT_k2_ln_k_rel_err": abs(ft_k2_ln_k_at_2 - exact_2) / abs(exact_2),
    }


def ell_s_to_M_LW_eV(ell_s_m):
    """Convert ell_s (meters) to Re(M_LW) and |M_LW| in eV."""
    return {
        "ell_s_m": ell_s_m,
        "ell_s_um": ell_s_m * 1e6,
        "ell_s_over_L_pl": ell_s_m / L_pl_m,
        "lambda_LW_um": (ell_s_m / RE_MLW_DIM) * 1e6,
        "Re_M_LW_eV": (RE_MLW_DIM * hbar_c_eV_m) / ell_s_m,
        "Im_M_LW_eV": (IM_MLW_DIM * hbar_c_eV_m) / ell_s_m,
        "Abs_M_LW_eV": (ABS_MLW_DIM * hbar_c_eV_m) / ell_s_m,
    }


def solve_yukawa_bound(lambda_max_um, alpha_ref=1.0, alpha_lw=4.0/3.0, phi=0.0, r_eval_um=52.0):
    """
    Solve for maximum allowed ell_s given:
    (a) Direct range match: lambda_LW = ell_s / Re(M_LW_dim) <= lambda_max_um
    (b) Force-amplitude match at r_eval_um:
        |alpha_lw * exp(-r/lambda_LW) * cos(Im/Re * r/lambda_LW + phi)| <= alpha_ref * exp(-r/lambda_max_um)
    """
    # Direct range match (alpha = 1 benchmark)
    ell_s_direct_um = RE_MLW_DIM * lambda_max_um

    # Amplitude match at r_eval_um (including alpha = 4/3 and oscillatory cosine factor)
    target = alpha_ref * math.exp(-r_eval_um / lambda_max_um)
    def residual(ell_s_um):
        return abs(v_ratio_lw(r_eval_um, ell_s_um, alpha_lw=alpha_lw, phi=phi)) - target

    # Bracket search
    lo = 1.0
    hi = ell_s_direct_um * 2.0
    if residual(lo) < 0 and residual(hi) > 0:
        ell_s_amp_um = brentq(residual, lo, hi, xtol=1e-12)
    else:
        # Handle oscillatory zero-crossings by scanning downward from hi
        grid = np.linspace(hi, lo, 20000)
        vals = np.array([residual(g) for g in grid])
        idx = np.where(vals <= 0)[0]
        ell_s_amp_um = float(grid[idx[0]]) if len(idx) > 0 else float("nan")

    return {
        "lambda_max_um": lambda_max_um,
        "r_eval_um": r_eval_um,
        "alpha_lw": alpha_lw,
        "phi_rad": phi,
        "ell_s_direct_um": ell_s_direct_um,
        "ell_s_amp_matched_um": ell_s_amp_um,
        "Re_M_LW_direct_eV": (RE_MLW_DIM * hbar_c_eV_um) / ell_s_direct_um,
        "Re_M_LW_amp_matched_eV": (RE_MLW_DIM * hbar_c_eV_um) / ell_s_amp_um,
    }


def main():
    ft_check = verify_fourier_identities()

    # 1. Pure Yukawa + oscillatory Lee-Wick pole bounds
    # Eot-Wash: lambda <= 38 um (Lee et al. 2020, ~38.6 um at |alpha|=1) and 50 um (Kapner et al. 2007 benchmark)
    lw_bounds = {
        "EW_38um_phi0": solve_yukawa_bound(38.0, alpha_ref=1.0, alpha_lw=4.0/3.0, phi=0.0, r_eval_um=52.0),
        "EW_38p6um_phi0": solve_yukawa_bound(38.6, alpha_ref=1.0, alpha_lw=4.0/3.0, phi=0.0, r_eval_um=52.0),
        "EW_50um_phi0": solve_yukawa_bound(50.0, alpha_ref=1.0, alpha_lw=4.0/3.0, phi=0.0, r_eval_um=52.0),
        "EW_38um_alpha1_phi0": solve_yukawa_bound(38.0, alpha_ref=1.0, alpha_lw=1.0, phi=0.0, r_eval_um=52.0),
    }

    # Check phase dependence phi in [0, pi) at lambda_max = 38 um
    phi_vals = [0.0, math.pi / 6, math.pi / 4, math.pi / 3, math.pi / 2]
    phi_scan = []
    for ph in phi_vals:
        cos_at_r = math.cos(IM_MLW_DIM / RE_MLW_DIM * (52.0 / 38.0) + ph)
        phi_scan.append({
            "phi_deg": math.degrees(ph),
            "cos_at_52um": cos_at_r,
            "ell_s_bound_um": solve_yukawa_bound(38.0, alpha_ref=1.0, alpha_lw=4.0/3.0, phi=ph, r_eval_um=52.0)["ell_s_amp_matched_um"],
        })

    # 2. Logarithmic branch-cut power-law tail bounds
    # At Eot-Wash minimum separation r_EW = 52 um (and benchmark r = 100 um)
    # Using fractional deviation thresholds eps = 1.0, 0.1, 0.01, 1e-3
    log_dim2_bounds = {}
    log_dim4_bounds = {}
    for r_ew_um in [52.0, 100.0]:
        for eps in [1.0, 0.1, 0.01, 1e-3]:
            key = f"r_{int(r_ew_um)}um_eps_{eps}"
            ell_s_2 = r_ew_um * math.sqrt(eps / abs(C2_LOG))
            ell_s_4 = r_ew_um * (eps / (6.0 * abs(C2_LOG))) ** 0.25
            log_dim2_bounds[key] = ell_s_to_M_LW_eV(ell_s_2 * 1e-6)
            log_dim4_bounds[key] = ell_s_to_M_LW_eV(ell_s_4 * 1e-6)

    # Also compute exact combined potential |dV_LW + dV_log| at r = 52 um for threshold eps = exp(-52/38) = 0.2545
    eps_ew_52 = math.exp(-52.0 / 38.0)
    def combined_res_dim2(ell_s_um):
        return abs(v_ratio_lw(52.0, ell_s_um) + v_ratio_log_dim2(52.0, ell_s_um)) - eps_ew_52
    def combined_res_dim4(ell_s_um):
        return abs(v_ratio_lw(52.0, ell_s_um) + v_ratio_log_dim4(52.0, ell_s_um)) - eps_ew_52

    ell_s_comb_dim2 = brentq(combined_res_dim2, 1.0, 300.0, xtol=1e-12)
    ell_s_comb_dim4 = brentq(combined_res_dim4, 1.0, 300.0, xtol=1e-12)

    # Eot-Wash power-law parameterization: V(r) = -GM/r * (1 + beta_k * (r_0 / r)^k) with r_0 = 1 mm
    # For k=2 (dim2 tail: c_{2,log} * (ell_s / r)^2): beta_2(1 mm) = c_{2,log} * (ell_s / 1000 um)^2
    # Lee et al. 2020 (1/r^3) gives |beta_2| <~ 1e-3 - 1.3e-3 at r_0 = 1 mm (check sensitivity)
    beta2_ref_list = [1e-2, 1e-3, 1.3e-4]
    beta2_bounds = {}
    for b2 in beta2_ref_list:
        ell_s_b2_um = 1000.0 * math.sqrt(b2 / abs(C2_LOG))
        beta2_bounds[f"beta2_{b2}_at_1mm"] = ell_s_to_M_LW_eV(ell_s_b2_um * 1e-6)

    # Save profile CSV for plotting/inspection
    ell_s_ref_um = 100.0
    r_grid = np.geomspace(10.0, 1000.0, 200)
    with open("fifth_force_profile.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r_um", "dV_LW_over_VN", "dV_log_dim2_over_VN", "dV_log_dim4_over_VN", "ratio_log2_to_LW"])
        for r in r_grid:
            v_lw = v_ratio_lw(r, ell_s_ref_um)
            v_l2 = v_ratio_log_dim2(r, ell_s_ref_um)
            v_l4 = v_ratio_log_dim4(r, ell_s_ref_um)
            ratio = abs(v_l2) / max(abs(v_lw), 1e-300)
            w.writerow([f"{r:.6g}", f"{v_lw:.6e}", f"{v_l2:.6e}", f"{v_l4:.6e}", f"{ratio:.6e}"])

    results = {
        "parameters": {
            "RE_MLW_DIM": RE_MLW_DIM,
            "IM_MLW_DIM": IM_MLW_DIM,
            "ABS_MLW_DIM": ABS_MLW_DIM,
            "C2_LOG": C2_LOG,
            "osc_ratio_Im_over_Re": IM_MLW_DIM / RE_MLW_DIM,
        },
        "fourier_identity_verification": ft_check,
        "yukawa_lw_bounds": lw_bounds,
        "phi_sensitivity_at_38um": phi_scan,
        "eps_ew_52um_at_lambda38": eps_ew_52,
        "combined_EW_52um_bound": {
            "dim2_tail_ell_s_um": ell_s_comb_dim2,
            "dim2_tail_Re_M_LW_eV": (RE_MLW_DIM * hbar_c_eV_um) / ell_s_comb_dim2,
            "dim4_tail_ell_s_um": ell_s_comb_dim4,
            "dim4_tail_Re_M_LW_eV": (RE_MLW_DIM * hbar_c_eV_um) / ell_s_comb_dim4,
        },
        "log_dim2_ell_s2_over_r3_bounds": log_dim2_bounds,
        "log_dim4_ell_s4_over_r5_bounds": log_dim4_bounds,
        "beta2_1mm_benchmark_bounds": beta2_bounds,
    }

    with open("fifth_force_bounds.json", "w") as f:
        json.dump(results, f, indent=2)

    print("=== FIFTH-FORCE BOUNDS SUMMARY ===")
    print(f"Fourier check FT[ln k]: num={ft_check['FT_ln_k_numerical_deriv']:.10f}, exact={ft_check['FT_ln_k_exact']:.10f}, err={ft_check['FT_ln_k_rel_err']:.2e}")
    print(f"Fourier check FT[k^2 ln k]: num={ft_check['FT_k2_ln_k_numerical_deriv']:.10f}, exact={ft_check['FT_k2_ln_k_exact']:.10f}, err={ft_check['FT_k2_ln_k_rel_err']:.2e}")
    for k, v in lw_bounds.items():
        print(f"  {k}: ell_s_direct <= {v['ell_s_direct_um']:.2f} um (M_LW >= {v['Re_M_LW_direct_eV']*1e3:.3f} meV) | ell_s_amp <= {v['ell_s_amp_matched_um']:.2f} um (M_LW >= {v['Re_M_LW_amp_matched_eV']*1e3:.3f} meV)")
    print(f"  Combined (LW + dim2 log tail) at r=52 um, eps={eps_ew_52:.4f}: ell_s <= {ell_s_comb_dim2:.2f} um, Re(M_LW) >= {(RE_MLW_DIM * hbar_c_eV_um)/ell_s_comb_dim2*1e3:.3f} meV")
    print(f"  Combined (LW + dim4 log tail) at r=52 um, eps={eps_ew_52:.4f}: ell_s <= {ell_s_comb_dim4:.2f} um, Re(M_LW) >= {(RE_MLW_DIM * hbar_c_eV_um)/ell_s_comb_dim4*1e3:.3f} meV")
    print(f"  dim2 log tail only (r=52 um, eps=0.01): ell_s <= {log_dim2_bounds['r_52um_eps_0.01']['ell_s_um']:.2f} um, Re(M_LW) >= {log_dim2_bounds['r_52um_eps_0.01']['Re_M_LW_eV']*1e3:.2f} meV")
    print(f"  beta_2(1mm) <= 1e-3: ell_s <= {beta2_bounds['beta2_0.001_at_1mm']['ell_s_um']:.2f} um, Re(M_LW) >= {beta2_bounds['beta2_0.001_at_1mm']['Re_M_LW_eV']*1e3:.2f} meV")


if __name__ == "__main__":
    main()
