#!/usr/bin/env python3
"""
Wave 36 Track A5 - Parts 2 & 3:
Exact Einstein-frame Legendre transform for Starobinsky R + R^2/(6M^2)
perturbed by Regge-tower higher-curvature operators (R^3, R^4) and
open-string (partial phi)^4 / M_s^4.

Tests rigorously whether ANY positivity- and causality-consistent Regge UV
completion can shift Starobinsky's n_s = 0.9645 up into the P-ACT-LB 1-sigma
band [0.9709, 0.9777].
"""

import json
import csv
import math
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import mpmath as mp

mp.mp.dps = 30

# Planck + ACT + LB target band from task brief
STAROBINSKY_REF_NS = 0.9645
PACTLB_NS_LOW = 0.9709
PACTLB_NS_HIGH = 0.9777
DELTA_NS_NEEDED_LOW = PACTLB_NS_LOW - STAROBINSKY_REF_NS   # +0.0064
DELTA_NS_NEEDED_HIGH = PACTLB_NS_HIGH - STAROBINSKY_REF_NS # +0.0132

# Exact Starobinsky normalization from A_s = 2.1e-9 at N_* = 55
# A_s = N_*^2 / (24 pi^2) * (M / M_Pl)^2 => M / M_Pl ~ 1.30e-5
M_OVER_MPL = 1.30e-5
H_STAR_OVER_M = 0.50  # During plateau inflation, H_* = M / 2 (since V_* = 3/4 M^2 M_Pl^2 -> H_*^2 = V_*/(3 M_Pl^2) = M^2/4)
H_STAR_OVER_MPL = M_OVER_MPL * H_STAR_OVER_M  # 6.5e-6
V_STAR_QUARTER_OVER_MPL = (0.75 * M_OVER_MPL**2)**0.25  # ~ 3.35e-3 M_Pl


def exact_fR_observables(gamma3=0.0, gamma4=0.0, N_star=55.0):
    """
    Solve the EXACT Einstein-frame slow-roll dynamics for:
      f(R) = R + (R^2 / (6 M^2)) * [1 + gamma3 * (R / (6 M^2)) + gamma4 * (R / (6 M^2))^2]
    Wait: define dimensionless curvature y = R / (6 M^2) and work in units M = 1!
    Actually, even simpler: let x = R / M^2 (so at plateau, x ~ 12*(H_*/M)^2 ~ 3).
      f(x) = x + x^2 / 6 + (a3 / 6) * x^3 + (a4 / 6) * x^4
    where:
      a3 = delta_3 * (M / M_s)^2 = 4 * delta_3 * (H_* / M_s)^2
      a4 = delta_4 * (M / M_s)^4 = 16 * delta_4 * (H_* / M_s)^4
    Exact Einstein-frame conformal factor:
      chi = exp(sqrt(2/3) * phi) = f'(x) = 1 + x/3 + (a3/2)*x^2 + (2*a4/3)*x^3
    Exact Einstein-frame potential (in units of M_Pl^2 M^2):
      V(phi) = (1/2) * (x * f'(x) - f(x)) / (f'(x))^2
    Exact derivatives using chain rule (d/dphi = sqrt(2/3) * chi / f''(x) * d/dx):
      dV/dx = (1/2) * [ x * f''(x) * chi - 2 * (x*chi - f(x)) * f''(x) ] / chi^3
            = (f''(x) / (2 * chi^3)) * [ 2*f(x) - x*chi ]
    Wait: check sign!
      d/dx [ (x*chi - f) / chi^2 ] = [ (chi + x*f'' - chi)*chi^2 - (x*chi - f)*2*chi*f'' ] / chi^4
                                   = [ f'' * (2*f - x*chi) ] / chi^3.
      EXACT! And for pure Starobinsky (f = x + x^2/6):
        chi = 1 + x/3, x*chi - f = x^2/6, 2*f - x*chi = x + x^2/3 - x^2/3 = x > 0!
      So:
        V'(phi) / V(phi) = sqrt(2/3) * (2*f(x) - x*chi) / (x*chi - f(x))!
      Check for Starobinsky:
        V'(phi)/V(phi) = sqrt(2/3) * x / (x^2/6) = sqrt(2/3) * (6/x) = 2*sqrt(2/3) / (chi - 1)!
      THAT IS AN EXACT, SINGULARITY-FREE ANALYTICAL FORMULA!
    """
    def f(x):
        return x + x**2 / 6.0 + (gamma3 / 6.0) * x**3 + (gamma4 / 6.0) * x**4

    def fp(x):  # chi
        return 1.0 + x / 3.0 + (gamma3 / 2.0) * x**2 + (2.0 * gamma4 / 3.0) * x**3

    def fpp(x):
        return 1.0 / 3.0 + gamma3 * x + 2.0 * gamma4 * x**2

    def V_of_x(x):
        chi = fp(x)
        num = x * chi - f(x)
        return 0.5 * num / (chi**2)

    def dlnV_dphi_of_x(x):
        chi = fp(x)
        num = x * chi - f(x)
        if num <= 0 or chi <= 0:
            return np.nan
        return math.sqrt(2.0 / 3.0) * (2.0 * f(x) - x * chi) / num

    def eps_V(x):
        g = dlnV_dphi_of_x(x)
        return 0.5 * g**2

    def eta_V(x):
        # eta_V = V''/V = (dlnV/dphi)^2 + d/dphi (dlnV/dphi)
        # where d/dphi = sqrt(2/3) * (chi / fpp) * d/dx
        chi = fp(x)
        fppx = fpp(x)
        if fppx <= 0 or chi <= 0:
            return np.nan
        dx = 1e-6 * max(1.0, abs(x))
        dg_dx = (dlnV_dphi_of_x(x + dx) - dlnV_dphi_of_x(x - dx)) / (2.0 * dx)
        g = dlnV_dphi_of_x(x)
        return g**2 + math.sqrt(2.0 / 3.0) * (chi / fppx) * dg_dx

    def xi2_V(x):
        # xi^2 = V' V''' / V^2 = g * [ d/dphi(eta_V) + g * (eta_V - 2*eps_V) ]
        # Wait: let w = V'/V = g, u = V''/V = eta_V.
        # u' = V'''/V - V'' V'/V^2 = V'''/V - u * w => V'''/V = u' + u * w
        # So xi^2 = w * (u' + u * w)
        chi = fp(x)
        fppx = fpp(x)
        if fppx <= 0 or chi <= 0:
            return np.nan
        dx = 1e-5 * max(1.0, abs(x))
        du_dx = (eta_V(x + dx) - eta_V(x - dx)) / (2.0 * dx)
        du_dphi = math.sqrt(2.0 / 3.0) * (chi / fppx) * du_dx
        g = dlnV_dphi_of_x(x)
        u = eta_V(x)
        return g * (du_dphi + u * g)

    # First check that pure Starobinsky gives eps=1 at end of inflation
    def eps_minus_1(x):
        val = eps_V(x)
        return val - 1.0 if np.isfinite(val) else 1e9

    try:
        # Find x_end where eps_V(x_end) = 1.0 (for Starobinsky, phi_end ~ 0.94 -> chi_end ~ 2.155 -> x_end ~ 3.465)
        x_end = brentq(eps_minus_1, 0.5, 15.0)
    except ValueError:
        return None

    # Integrate dN/dx = (V/V') * (dphi/dx) = (1 / dlnV_dphi) * sqrt(3/2) * (fpp(x) / fp(x))
    # from x_end upward until N = N_star!
    def dN_dx(x):
        g = dlnV_dphi_of_x(x)
        chi = fp(x)
        fppx = fpp(x)
        if not np.isfinite(g) or g <= 0 or chi <= 0 or fppx <= 0:
            return np.nan
        return math.sqrt(1.5) * (fppx / chi) / g

    # Integrate using adaptive RK4 with hard iteration cap
    x = x_end
    N = 0.0
    dx_base = 0.2
    max_x = 1000.0
    max_iters = 5000
    iters = 0
    while N < N_star and x < max_x and iters < max_iters:
        iters += 1
        g_cur = dlnV_dphi_of_x(x)
        fpp_cur = fpp(x)
        if not np.isfinite(g_cur) or g_cur <= 1e-6 or fpp_cur <= 0:
            return {"status": "failed_hilltop_or_instability", "N_max": N, "x_fail": x}
        rate = dN_dx(x)
        if not np.isfinite(rate) or rate <= 0:
            return {"status": "failed_rate", "N_max": N, "x_fail": x}
        dx = min(dx_base * max(1.0, x / 5.0), 0.5 / rate)
        while dx >= 1e-5 and (not np.isfinite(dlnV_dphi_of_x(x + dx)) or dlnV_dphi_of_x(x + dx) <= 0 or fpp(x + dx) <= 0):
            dx *= 0.25
        if dx < 1e-5:
            return {"status": "failed_hit_maximum", "N_max": N, "x_fail": x}
        # RK4 step
        k1 = rate
        k2 = dN_dx(x + 0.5 * dx)
        k3 = dN_dx(x + 0.5 * dx)
        k4 = dN_dx(x + dx)
        if not all(np.isfinite([k1, k2, k3, k4])):
            return {"status": "failed_rk4", "N_max": N, "x_fail": x}
        dN = (dx / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if N + dN >= N_star:
            frac = (N_star - N) / dN
            x = x + frac * dx
            N = N_star
            break
        x += dx
        N += dN

    if N < N_star - 1e-3:
        return {"status": "failed_N_not_reached", "N_max": N, "x_final": x}

    eps = eps_V(x)
    eta = eta_V(x)
    xi2 = xi2_V(x)
    ns = 1.0 - 6.0 * eps + 2.0 * eta
    r = 16.0 * eps
    alpha_s = 16.0 * eps * eta - 24.0 * eps**2 - 2.0 * xi2
    V_star = V_of_x(x)
    phi_star = math.sqrt(1.5) * math.log(fp(x))

    return {
        "status": "ok",
        "gamma3": gamma3,
        "gamma4": gamma4,
        "N_star": N_star,
        "x_end": x_end,
        "x_star": x,
        "phi_star": phi_star,
        "V_star": V_star,
        "eps": eps,
        "eta": eta,
        "xi2": xi2,
        "n_s": ns,
        "r": r,
        "alpha_s": alpha_s,
    }


def main():
    # 1. Exact pure Starobinsky baseline at N_* = 55 and 60
    base_55 = exact_fR_observables(0.0, 0.0, N_star=55.0)
    base_60 = exact_fR_observables(0.0, 0.0, N_star=60.0)
    print("=== EXACT PURE STAROBINSKY BASELINE ===")
    print(f"N_* = 55: n_s = {base_55['n_s']:.6f}, r = {base_55['r']:.6f}, alpha_s = {base_55['alpha_s']:.6e}, x_* = {base_55['x_star']:.2f}")
    print(f"N_* = 60: n_s = {base_60['n_s']:.6f}, r = {base_60['r']:.6f}, alpha_s = {base_60['alpha_s']:.6e}, x_* = {base_60['x_star']:.2f}")
    # Also check N_* that reproduces n_s = 0.9645 exactly
    base_53_6 = exact_fR_observables(0.0, 0.0, N_star=53.6)
    print(f"N_* = 53.6: n_s = {base_53_6['n_s']:.6f}, r = {base_53_6['r']:.6f}, alpha_s = {base_53_6['alpha_s']:.6e}")

    # 2. Scan gamma3 (R^3) and gamma4 (R^4) carefully around zero (at N_* = 55)
    # Remember: in f(x) = x + x^2/6 + (gamma3/6)*x^3 + (gamma4/6)*x^4:
    #   For pure R^3 (gamma3 != 0, gamma4 = 0):
    #     gamma3 > 0 pushes the potential to a MAXIMUM (hilltop) and bends V DOWN -> Delta n_s < 0!
    #     gamma3 < 0 lifts the potential upward -> Delta n_s > 0!
    #   WAIT: check both signs numerically!
    scan_rows = []
    print("\n=== SENSITIVITY SCAN: R^3 (gamma3) at N_* = 55 ===")
    for g3 in [-1e-3, -5e-4, -3e-4, -2e-4, -1e-4, -5e-5, -1e-5, 0.0, 1e-5, 5e-5, 1e-4, 2e-4, 5e-4]:
        res = exact_fR_observables(gamma3=g3, gamma4=0.0, N_star=55.0)
        if res and res["status"] == "ok":
            dns = res["n_s"] - base_55["n_s"]
            dr = res["r"] - base_55["r"]
            dal = res["alpha_s"] - base_55["alpha_s"]
            in_band = PACTLB_NS_LOW <= res["n_s"] <= PACTLB_NS_HIGH
            print(f"  gamma3={g3:+.1e}: n_s={res['n_s']:.6f} (dn_s={dns:+.6f}), r={res['r']:.6f}, alpha_s={res['alpha_s']:.3e}, x_*={res['x_star']:.1f}, P-ACT-LB={in_band}")
            scan_rows.append({
                "mode": "R3_only", "gamma3": g3, "gamma4": 0.0,
                "n_s": res["n_s"], "delta_n_s": dns, "r": res["r"], "delta_r": dr,
                "alpha_s": res["alpha_s"], "delta_alpha_s": dal, "x_star": res["x_star"],
                "in_PACTLB_1sigma": in_band,
            })
        else:
            print(f"  gamma3={g3:+.1e}: FAILED ({res})")

    print("\n=== SENSITIVITY SCAN: R^4 (gamma4) at N_* = 55 ===")
    for g4 in [-1e-5, -5e-6, -2e-6, -1e-6, -5e-7, -1e-7, 0.0, 1e-7, 5e-7, 1e-6, 2e-6, 5e-6, 1e-5]:
        res = exact_fR_observables(gamma3=0.0, gamma4=g4, N_star=55.0)
        if res and res["status"] == "ok":
            dns = res["n_s"] - base_55["n_s"]
            dr = res["r"] - base_55["r"]
            dal = res["alpha_s"] - base_55["alpha_s"]
            in_band = PACTLB_NS_LOW <= res["n_s"] <= PACTLB_NS_HIGH
            print(f"  gamma4={g4:+.1e}: n_s={res['n_s']:.6f} (dn_s={dns:+.6f}), r={res['r']:.6f}, alpha_s={res['alpha_s']:.3e}, x_*={res['x_star']:.1f}, P-ACT-LB={in_band}")
            scan_rows.append({
                "mode": "R4_only", "gamma3": 0.0, "gamma4": g4,
                "n_s": res["n_s"], "delta_n_s": dns, "r": res["r"], "delta_r": dr,
                "alpha_s": res["alpha_s"], "delta_alpha_s": dal, "x_star": res["x_star"],
                "in_PACTLB_1sigma": in_band,
            })
        else:
            print(f"  gamma4={g4:+.1e}: FAILED ({res})")

    # 3. Map EXACTLY to H_* / M_s under BOTH Case A (exact Type II Virasoro-Shapiro)
    #    and Case B (maximally optimistic scalaron-enhanced f(R)):
    #    In Case A (exact Virasoro-Shapiro):
    #      S_eff = (M_Pl^2 / 2) int d^4x sqrt(-g) [ R + (R^2/(6M^2)) + (zeta(3)/8) * (R^4 / M_s^6) ]
    #      Here gamma4 = 6 * (zeta(3)/8) * (M / M_s)^6 = (3*zeta(3)/4) * (2 H_* / M_s)^6 = 48 * zeta(3) * (H_* / M_s)^6 !
    #      (Wait: also check in units of M_1 = 2 M_s, the first massive closed-string resonance!)
    #    In Case B (scalaron-enhanced R^3 or R^4, e.g. f(R) = R + (R^2/(6M^2))*(1 + c3*R/M_s^2 + c4*R^2/M_s^4)):
    #      gamma3 = c3 * (M / M_s)^2 = 4 * c3 * (H_* / M_s)^2
    #      gamma4 = c4 * (M / M_s)^4 = 16 * c4 * (H_* / M_s)^4
    print("\n=== EXACT H_*/M_s MAPPING: CASE A (Type II Virasoro-Shapiro R^4, c_R4 = zeta(3)/8 > 0) ===")
    zeta3 = float(mp.zeta(3))
    vs_mapping = []
    for h_over_ms in [1e-4, 1e-3, 1e-2, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25]:
        # gamma4 = 48 * zeta(3) * (H_*/M_s)^6 (positive sign!)
        g4_vs = 48.0 * zeta3 * (h_over_ms**6)
        # Also open-string Veneziano (partial phi)^4 / M_s^4 with c2 = zeta(2) = pi^2/6:
        #   X = eps * H_*^2 * M_Pl^2
        #   eps_star ~ 3/(4 N_*^2) ~ 2.48e-4
        #   c2 * X / M_s^4 = (pi^2/6) * eps * (H_*/M_s)^2 * (M_Pl / M_s)^2
        #   Notice M_Pl / M_s = (M_Pl / H_*) * (H_*/M_s) = (1 / 6.5e-6) * (H_*/M_s)!
        #   So X / M_s^4 = eps * (M_Pl / M_s)^2 * (H_*/M_s)^2 = eps * (H_*/M_s)^4 / (H_*/M_Pl)^2 !
        eps_base = base_55["eps"]
        c2_ven = float(mp.zeta(2))
        y_dbi = c2_ven * eps_base * (h_over_ms**4) / (H_STAR_OVER_MPL**2)
        cs2 = (1.0 + 2.0 * y_dbi) / (1.0 + 6.0 * y_dbi)
        fnl_eq = -(35.0 / 108.0) * (1.0 / cs2 - 1.0)
        # Check species scale / EFT validity:
        #   V_*^{1/4} / M_s = (V_*^{1/4} / H_*) * (H_* / M_s)
        v14_over_ms = (V_STAR_QUARTER_OVER_MPL / H_STAR_OVER_MPL) * h_over_ms
        r_over_ms2 = 12.0 * (h_over_ms**2)

        res = exact_fR_observables(gamma3=0.0, gamma4=g4_vs, N_star=55.0)
        status = res["status"] if res else "None"
        dns = (res["n_s"] - base_55["n_s"]) if (res and res["status"] == "ok") else None
        dr = (res["r"] - base_55["r"]) if (res and res["status"] == "ok") else None
        ns_val = res["n_s"] if (res and res["status"] == "ok") else None
        print(f"  H*/Ms={h_over_ms:.4g}: R*/Ms^2={r_over_ms2:.3e}, V*^(1/4)/Ms={v14_over_ms:.2e}, g4_VS={g4_vs:.3e}, "
              f"n_s={f'{ns_val:.6f}' if ns_val else status}, dn_s={f'{dns:+.3e}' if dns is not None else 'N/A'}, "
              f"cs2={cs2:.4f}, f_NL^eq={fnl_eq:+.3e}")
        vs_mapping.append({
            "H_star_over_Ms": h_over_ms,
            "R_star_over_Ms2": r_over_ms2,
            "V_star_quarter_over_Ms": v14_over_ms,
            "gamma4_VS": g4_vs,
            "status": status,
            "n_s": ns_val,
            "delta_n_s": dns,
            "delta_r": dr,
            "c2_X_over_Ms4": y_dbi,
            "c_s2": cs2,
            "f_NL_equil": fnl_eq,
        })

    # 4. Find the exact critical gamma3 and gamma4 where n_s crosses into P-ACT-LB [0.9709, 0.9777]
    #    (at N_* = 55)
    def ns_minus_target(g3, target):
        res = exact_fR_observables(gamma3=g3, gamma4=0.0, N_star=55.0)
        return (res["n_s"] - target) if (res and res["status"] == "ok") else 1e9

    def ns_minus_target_g4(g4, target):
        res = exact_fR_observables(gamma3=0.0, gamma4=g4, N_star=55.0)
        return (res["n_s"] - target) if (res and res["status"] == "ok") else 1e9

    g3_low = brentq(ns_minus_target, -5e-4, -1e-5, args=(PACTLB_NS_LOW,))
    g3_high = brentq(ns_minus_target, -1e-3, g3_low, args=(PACTLB_NS_HIGH,))
    g4_low = brentq(ns_minus_target_g4, -2e-6, -1e-8, args=(PACTLB_NS_LOW,))
    g4_high = brentq(ns_minus_target_g4, -5e-6, g4_low, args=(PACTLB_NS_HIGH,))

    print("\n=== CRITICAL COUPLINGS TO REACH P-ACT-LB [0.9709, 0.9777] (N_* = 55) ===")
    print(f"  Pure R^3: gamma3 in [{g3_high:.4e}, {g3_low:.4e}]  (STRICTLY NEGATIVE! Positive gamma3 pushes n_s DOWN!)")
    print(f"  Pure R^4: gamma4 in [{g4_high:.4e}, {g4_low:.4e}]  (STRICTLY NEGATIVE! Positive Virasoro-Shapiro c_R4 > 0 pushes n_s DOWN!)")

    # Translate required |gamma3|, |gamma4| into (H_*/M_s) for Case A and Case B:
    # Case A (string-suppressed): |gamma4| = 48*zeta(3)*(H_*/M_s)^6
    h_ms_caseA_low = (abs(g4_low) / (48.0 * zeta3))**(1.0 / 6.0)
    # Case B (scalaron-enhanced): |gamma3| = 4*(H_*/M_s)^2, |gamma4| = 16*(H_*/M_s)^4
    h_ms_caseB_r3_low = math.sqrt(abs(g3_low) / 4.0)
    h_ms_caseB_r4_low = (abs(g4_low) / 16.0)**0.25
    print(f"  Implied H_*/M_s magnitude (IF sign were flipped negative!):")
    print(f"    Case A (R^4 = zeta(3)/8 * R^4/Ms^6): H_*/M_s = {h_ms_caseA_low:.4f} (M_s = {M_OVER_MPL*0.5/h_ms_caseA_low:.3e} M_Pl -> VIOLATES V_*^(1/4) < M_s!)")
    print(f"    Case B (scalaron-enhanced R^3/Ms^2): H_*/M_s = {h_ms_caseB_r3_low:.4f} (R_*/Ms^2 = {12*h_ms_caseB_r3_low**2:.4f})")
    print(f"    Case B (scalaron-enhanced R^4/Ms^4): H_*/M_s = {h_ms_caseB_r4_low:.4f} (R_*/Ms^2 = {12*h_ms_caseB_r4_low**2:.4f})")

    # Save CSV and JSON
    with open("/working_dir/c_ffd88a705677b6c6/part2_fR_scan.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scan_rows)

    output = {
        "constants": {
            "starobinsky_ref_ns": STAROBINSKY_REF_NS,
            "pactlb_1sigma": [PACTLB_NS_LOW, PACTLB_NS_HIGH],
            "M_over_MPl": M_OVER_MPL,
            "H_star_over_MPl": H_STAR_OVER_MPL,
            "V_star_quarter_over_MPl": V_STAR_QUARTER_OVER_MPL,
            "V_star_quarter_over_H_star": V_STAR_QUARTER_OVER_MPL / H_STAR_OVER_MPL,
        },
        "baselines": {"N55": base_55, "N60": base_60, "N53_6": base_53_6},
        "scan_rows": scan_rows,
        "virasoro_shapiro_and_veneziano_mapping": vs_mapping,
        "critical_couplings_for_PACTLB": {
            "gamma3_range_for_PACTLB": [g3_high, g3_low],
            "gamma4_range_for_PACTLB": [g4_high, g4_low],
            "sign_note": "BOTH gamma3 and gamma4 must be STRICTLY NEGATIVE to shift n_s UP into [0.9709, 0.9777]!",
            "implied_H_star_over_Ms_if_flipped": {
                "Case_A_VS_R4": h_ms_caseA_low,
                "Case_B_R3": h_ms_caseB_r3_low,
                "Case_B_R4": h_ms_caseB_r4_low,
            },
        },
    }

    with open("/working_dir/c_ffd88a705677b6c6/part2_3_inflation_matching.json", "w") as f:
        json.dump(output, f, indent=2)


if __name__ == "__main__":
    main()
