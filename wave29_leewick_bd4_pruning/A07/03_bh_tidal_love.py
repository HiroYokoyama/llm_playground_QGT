#!/usr/bin/env python3
"""
Wave 29 Track A7 — Script 3:
Static l=2 Tidal Love Numbers k_2(M, ell_s) for Schwarzschild Black Holes
(M = 10 M_sun, 30 M_sun, and reference 10^6 M_sun for LISA)
with BD4 / Lee-Wick higher-derivative corrections at O((ell_s/r_s)^2) and O((ell_s/r_s)^4).

Units in the ODE: r_s = 2 G M / c^2 = 1, x = r / r_s >= 1, f(x) = 1 - 1/x.
Pure GR Sturm-Liouville equation for static l=2 perturbation H(x):
  d/dx [ x(x-1) H'(x) ] - [ 6 + 1/(x(x-1)) ] H(x) = 0
Exact horizon-regular GR solution: H_0(x) = x(x-1) = x^2 - x  =>  k_2^GR = 0.

With an EFT/BD4 perturbative potential shift:
  d/dx [ x(x-1) H'(x) ] - [ 6 + 1/(x(x-1)) + delta_U(x) ] H(x) = 0
we solve numerically via scipy.integrate.solve_ivp AND cross-check against
the exact first-order Wronskian / Green's function integral.
"""

import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp, quad

# Physical constants
G_N = 6.67430e-11
c = 2.99792458e8
M_sun = 1.98840987e30
hbar_c_eV_m = 1.973269804e-7
L_pl_m = 1.616255e-35

# BD4 parameters
RE_MLW_DIM = 5.05224
IM_MLW_DIM = -0.37560
ABS_MLW_DIM = math.hypot(RE_MLW_DIM, IM_MLW_DIM)
C2_LOG = -0.38985
C2_LW_EFF = 1.0 / (ABS_MLW_DIM ** 2)   # ~ 0.038961
C4_LW_EFF = 1.0 / (ABS_MLW_DIM ** 4)   # ~ 0.001518


def r_s_meters(M_solar):
    return 2.0 * G_N * (M_solar * M_sun) / (c ** 2)


def solve_love_ode(delta_U_func, eps_h=1e-5, x_max=15.0):
    """
    Solve the exact first-order perturbed Sturm-Liouville equation for delta_H(x)
    where H(x) = H_0(x) + delta_H(x):
      d/dx [ p(x) delta_H'(x) ] - q_0(x) delta_H(x) = delta_U(x) H_0(x)
    Eliminates catastrophic float64 cancellation from the growing mode H_0 ~ x^2.
    Matches delta_H(x_max) to (a_1 H_0 + b Q_0) to extract c_dec / c_grow.
    """
    def rhs(x, y):
        dH, dHp = y
        p = x * (x - 1.0)
        dp = 2.0 * x - 1.0
        q0 = 6.0 + 1.0 / p
        H0 = p
        dHpp = (q0 * dH + delta_U_func(x) * H0 - dp * dHp) / p
        return [dHp, dHpp]

    x0 = 1.0 + eps_h
    sol = solve_ivp(
        rhs,
        (x0, x_max),
        [0.0, 0.0],
        method="DOP853",
        rtol=1e-12,
        atol=1e-15,
    )
    if not sol.success:
        raise RuntimeError(f"ODE failed: {sol.message}")

    xm = sol.t[-1]
    dHm, dHmp = sol.y[0, -1], sol.y[1, -1]

    # Exact GR basis at xm:
    I_inf, _ = quad(lambda t: 1.0 / (t ** 3 * (t - 1.0) ** 3), xm, np.inf, epsabs=1e-16, epsrel=1e-13)
    H0_m = xm * (xm - 1.0)
    H0p_m = 2.0 * xm - 1.0
    Q0_m = H0_m * I_inf
    Q0p_m = H0p_m * I_inf - H0_m / (xm ** 3 * (xm - 1.0) ** 3)

    det = H0_m * Q0p_m - H0p_m * Q0_m
    a1 = (dHm * Q0p_m - dHmp * Q0_m) / det
    b = (H0_m * dHmp - H0p_m * dHm) / det
    a = 1.0 + a1

    # Since H_0(x) ~ x^2 and Q_0(x) ~ (1/5) x^{-3} as x -> inf:
    c_dec_over_c_grow = (b / a) / 5.0
    # k_2 in Hinderer convention with R = r_s = 2M: k_2 = 0.5 * (c_dec / c_grow)
    # With R = M: k_2^(M) = 16 * (c_dec / c_grow)
    k2_rs = 0.5 * c_dec_over_c_grow
    k2_M = 16.0 * c_dec_over_c_grow
    return {
        "a": float(a),
        "b": float(b),
        "c_dec_over_c_grow": float(c_dec_over_c_grow),
        "k2_rs": float(k2_rs),
        "k2_M": float(k2_M),
    }


def greens_function_c_dec(delta_U_func, eps_h=1e-6):
    """
    Exact first-order perturbation theory (variation of parameters) for:
      d/dx [ p(x) H' ] - [ q_0(x) + delta_U(x) ] H = 0
    At x -> inf:
      H(x) = H_0(x) + b * Q_0(x)
    Wait: W(H_0, Q_0) = H_0 Q_0' - H_0' Q_0 = -H_0^2 / (x^3(x-1)^3) = -1 / (x(x-1)) = -1 / p(x).
    So p(x) W(H_0, Q_0) = -1.
    By variation of parameters:
      b = - int_1^inf delta_U(x) H_0(x)^2 dx
    and since Q_0(x) ~ (1/5) x^{-3}:
      c_dec / c_grow = -(1/5) int_1^inf delta_U(x) H_0(x)^2 dx
      k_2^(r_s) = (1/2) (c_dec / c_grow) = -(1/10) int_1^inf delta_U(x) x^2 (x-1)^2 dx
    """
    val, err = quad(lambda x: delta_U_func(x) * (x ** 2) * ((x - 1.0) ** 2), 1.0 + eps_h, np.inf, epsabs=1e-16, epsrel=1e-12)
    c_dec_over_c_grow = -val / 5.0
    return {
        "integral": float(val),
        "abs_err": float(err),
        "c_dec_over_c_grow": float(c_dec_over_c_grow),
        "k2_rs": float(0.5 * c_dec_over_c_grow),
        "k2_M": float(16.0 * c_dec_over_c_grow),
    }


def main():
    # Benchmark normalized perturbation profiles delta_U(x) = eps * u(x)
    # 1. Pure GR sanity check (eps = 0)
    gr_check = solve_love_ode(lambda x: 0.0)

    # 2. Dimension-6 / O((ell_s/r_s)^2) EFT operator (e.g. non-analytic c_{2,log} * (ell_s/r_s)^2
    #    coupling to background tidal curvature C ~ 1/x^3 => delta_U ~ 1/x^6, or p=6, 7)
    #    Wait: for integral int_1^inf x^2 (x-1)^2 / x^p dx to converge, we need p >= 6!
    #    In fact, curvature^2 ~ R_{abcd} R^{abcd} = 12 r_s^2 / r^6 = 12 / x^6!
    #    And a dimensionless EFT potential delta_U(x) = x(x-1) * delta_V(x) with
    #    delta_V(x) ~ (ell_s/r_s)^2 * (1/r_s^2) * x^{-4} gives delta_U ~ x^{-6} (wait: check!).
    eps_test = 1e-4
    profiles = {
        # Order (ell_s/r_s)^2: curvature-squared scale R^2 ~ r_s^2 / r^6 -> delta_U(x) = coeff * (ell_s/r_s)^2 * x^{-6}
        "dim2_x_minus6": (lambda x: eps_test / (x ** 6), "x^{-6}"),
        "dim2_x_minus7": (lambda x: eps_test / (x ** 7), "x^{-7}"),
        # Order (ell_s/r_s)^4: cubic-curvature scale R^3 ~ r_s^3 / r^9 -> delta_U(x) = coeff * (ell_s/r_s)^4 * x^{-8}
        "dim4_x_minus8": (lambda x: eps_test / (x ** 8), "x^{-8}"),
        "dim4_Kretschmann_x_minus6_f": (lambda x: eps_test * (x - 1.0) / (x ** 7), "(x-1)/x^7"),
    }

    ode_vs_green = {}
    for pname, (ufunc, desc) in profiles.items():
        ode_res = solve_love_ode(ufunc)
        grn_res = greens_function_c_dec(ufunc)
        # Unit-coefficient response kappa_k2_rs = k2_rs / eps_test
        kappa_rs = grn_res["k2_rs"] / eps_test
        kappa_M = grn_res["k2_M"] / eps_test
        rel_diff = abs(ode_res["k2_rs"] - grn_res["k2_rs"]) / max(abs(grn_res["k2_rs"]), 1e-30)
        ode_vs_green[pname] = {
            "profile": desc,
            "eps_test": eps_test,
            "ODE_k2_rs": ode_res["k2_rs"],
            "Green_k2_rs": grn_res["k2_rs"],
            "rel_diff_ODE_vs_Green": rel_diff,
            "kappa_rs_per_eps": kappa_rs,
            "kappa_M_per_eps": kappa_M,
        }

    # Exact response coefficients for BD4 parameters:
    # (A) Non-analytic O((ell_s / r_s)^2) with |c_{2,log}| = 0.38985 and u(x) = 1/x^6 (or Kretschmann-like)
    #     Using exact Green's function coefficient kappa_rs(1/x^6) = -(1/10) int_1^inf (x-1)^2/x^4 dx = -(1/10)*(1/3 - 1/2 + 1/5)? Let's use computed value!
    kappa_rs_6 = ode_vs_green["dim2_x_minus6"]["kappa_rs_per_eps"]
    kappa_rs_8 = ode_vs_green["dim4_x_minus8"]["kappa_rs_per_eps"]

    # Coefficient in k_2^(r_s) = C_n * (ell_s / r_s)^n
    # Note: for O((ell_s/r_s)^2) non-analytic BD4 term: C_2 = c_{2,log} * kappa_rs_6 (Wait: magnitude |c_{2,log}|)
    # Also include O(1) generic EFT benchmark (C_2 = 1, C_4 = 1) for upper-bound conservatism
    masses = [10.0, 30.0, 1.0e6]
    sigma_levels = [1.0e-2, 1.0e-3, 1.0e-4]

    bounds = {}
    for M_sol in masses:
        rs = r_s_meters(M_sol)
        m_key = f"M_{int(M_sol)}Msun" if M_sol < 1e4 else "M_1e6Msun"
        entry = {"M_solar": M_sol, "r_s_m": rs, "r_s_km": rs / 1e3, "O_ell2": {}, "O_ell4": {}, "eval_at_EW_192um": {}}

        for sig in sigma_levels:
            # O((ell_s/r_s)^2): BD4 c_{2,log} * kappa_rs_6
            eff_C2_bd4 = abs(C2_LOG * kappa_rs_6)
            eff_C2_O1 = 1.0  # conservative O(1) benchmark
            ell2_bd4 = rs * math.sqrt(sig / eff_C2_bd4)
            ell2_O1 = rs * math.sqrt(sig / eff_C2_O1)

            # O((ell_s/r_s)^4): BD4 c_LW^2 * kappa_rs_8 vs generic O(1) cubic-curvature EFT (Cardoso et al. 2018)
            eff_C4_bd4 = abs(C4_LW_EFF * kappa_rs_8)
            eff_C4_O1 = 1.0
            ell4_bd4 = rs * (sig / eff_C4_bd4) ** 0.25
            ell4_O1 = rs * (sig / eff_C4_O1) ** 0.25

            s_key = f"sigma_{sig:.0e}"
            entry["O_ell2"][s_key] = {
                "BD4_c2log_ell_s_m": ell2_bd4,
                "BD4_c2log_Re_M_LW_eV": (RE_MLW_DIM * hbar_c_eV_m) / ell2_bd4,
                "O1_EFT_ell_s_m": ell2_O1,
                "O1_EFT_Re_M_LW_eV": (RE_MLW_DIM * hbar_c_eV_m) / ell2_O1,
            }
            entry["O_ell4"][s_key] = {
                "BD4_cLW2_ell_s_m": ell4_bd4,
                "BD4_cLW2_Re_M_LW_eV": (RE_MLW_DIM * hbar_c_eV_m) / ell4_bd4,
                "O1_EFT_ell_s_m": ell4_O1,
                "O1_EFT_Re_M_LW_eV": (RE_MLW_DIM * hbar_c_eV_m) / ell4_O1,
            }

        # Evaluate predicted k_2 at Eot-Wash bound ell_s = 192 um and ell_s = 26 um
        for label, ell_m in [("ell_192um", 192e-6), ("ell_26um", 26e-6), ("ell_1m", 1.0), ("ell_100m", 100.0)]:
            ratio = ell_m / rs
            arg_exp = RE_MLW_DIM * rs / ell_m
            entry["eval_at_EW_192um"][label] = {
                "ell_s_over_r_s": ratio,
                "k2_rs_O_ell2_BD4": abs(C2_LOG * kappa_rs_6) * (ratio ** 2),
                "k2_rs_O_ell4_BD4": abs(C4_LW_EFF * kappa_rs_8) * (ratio ** 4),
                "k2_rs_O_ell4_O1": ratio ** 4,
                "exp_ReMLW_rs_suppression_log10": -arg_exp / math.log(10.0),
            }

        bounds[m_key] = entry

    # Save scan CSV for M = 10, 30 M_sun across ell_s from 1e-6 m to 1e4 m
    ell_grid = np.geomspace(1e-6, 1e4, 80)
    with open("bh_tidal_love_scan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["M_solar", "r_s_m", "ell_s_m", "ell_s_over_r_s", "k2_rs_O_ell2_BD4", "k2_rs_O_ell4_BD4", "k2_rs_O_ell4_O1"])
        for M_sol in [10.0, 30.0]:
            rs = r_s_meters(M_sol)
            for ell_m in ell_grid:
                rat = ell_m / rs
                k2_2 = abs(C2_LOG * kappa_rs_6) * (rat ** 2)
                k2_4 = abs(C4_LW_EFF * kappa_rs_8) * (rat ** 4)
                k2_4_o1 = rat ** 4
                w.writerow([f"{M_sol:.1f}", f"{rs:.6e}", f"{ell_m:.6e}", f"{rat:.6e}", f"{k2_2:.6e}", f"{k2_4:.6e}", f"{k2_4_o1:.6e}"])

    results = {
        "GR_sanity_check": gr_check,
        "ODE_vs_Green_verification": ode_vs_green,
        "mass_bounds": bounds,
    }

    with open("bh_tidal_love_bounds.json", "w") as f:
        json.dump(results, f, indent=2)

    print("=== BH STATIC TIDAL LOVE NUMBERS k_2 SUMMARY ===")
    print(f"Pure GR check (exact k_2 = 0): k_2^(r_s) = {gr_check['k2_rs']:.3e}, c_dec/c_grow = {gr_check['c_dec_over_c_grow']:.3e}")
    for pname, v in ode_vs_green.items():
        print(f"  {pname} ({v['profile']}): kappa_rs = {v['kappa_rs_per_eps']:.6f}, kappa_M = {v['kappa_M_per_eps']:.6f}, ODE vs Green rel err = {v['rel_diff_ODE_vs_Green']:.2e}")
    for m_key, entry in bounds.items():
        print(f"\n  {m_key} (r_s = {entry['r_s_km']:.3f} km):")
        for s_key in ["sigma_1e-02", "sigma_1e-04"]:
            o2 = entry["O_ell2"][s_key]
            o4 = entry["O_ell4"][s_key]
            print(f"    {s_key}: O(ell_s^2) BD4 ell_s <= {o2['BD4_c2log_ell_s_m']:.2f} m | O(ell_s^4) BD4 ell_s <= {o4['BD4_cLW2_ell_s_m']:.2f} m | O(ell_s^4) O(1) ell_s <= {o4['O1_EFT_ell_s_m']:.2f} m")
        ev = entry["eval_at_EW_192um"]["ell_192um"]
        print(f"    At Eot-Wash ell_s = 192 um: k2_O2 = {ev['k2_rs_O_ell2_BD4']:.3e}, k2_O4 = {ev['k2_rs_O_ell4_BD4']:.3e}, exp(-Re(M_LW)r_s) ~ 10^({ev['exp_ReMLW_rs_suppression_log10']:.2e})")


if __name__ == "__main__":
    main()
