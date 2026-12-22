#!/usr/bin/env python3
"""
Wave 32 Track A3: Non-Local IDG Black Hole Interior, Regularity & Mass-Gap Audit
Date: 2026-12-22

Computes exact static spherically symmetric metric potentials, horizons, surface
gravities, inner-horizon mass-inflation instability rates, curvature invariants
(R, R_{mu nu}^2, K, C^2), energy conditions, and nonlinear breakdown diagnostics
for Infinite Derivative Gravity (IDG) with form factor a(k^2) = exp(k^2 / M_s^2).

Dimensionless conventions:
  x     = M_s * r
  alpha = G * M * M_s   (equals M * M_s when G = 1, or (M / M_P)(M_s / M_P) in general)
  All curvature invariants below are normalized by the corresponding power of M_s
  (e.g., R / M_s^2, R_munu^2 / M_s^4, K / M_s^4, C^2 / M_s^4).
"""

import csv
import json
import math
import os
import numpy as np
from scipy import optimize, special

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def m_over_M(x):
    """Enclosed mass fraction m(r)/M = erf(x/2) - (x/sqrt(pi)) * exp(-x^2/4)."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-4
    out = np.empty_like(x)
    if np.any(small):
        xs = x[small]
        # Taylor series: x^3/(6 sqrt(pi)) * (1 - 3/20 x^2 + 3/224 x^4 - 1/1152 x^6)
        out[small] = (xs**3 / (6.0 * math.sqrt(math.pi))) * (
            1.0 - 0.15 * xs**2 + (3.0 / 224.0) * xs**4 - (1.0 / 1152.0) * xs**6
        )
    if np.any(~small):
        xl = x[~small]
        out[~small] = special.erf(0.5 * xl) - (xl / math.sqrt(math.pi)) * np.exp(-0.25 * xl**2)
    return out if out.ndim > 0 else float(out)


def rho_dimless(x):
    """Dimensionless density rho(r) / (M * M_s^3) = (1/(8 pi^(3/2))) * exp(-x^2/4)."""
    return np.exp(-0.25 * np.asarray(x, dtype=np.float64)**2) / (8.0 * math.pi**1.5)


def f_metric(x, alpha):
    """Semi-nonlinear IDG/NSS metric function f(x) = 1 - 2 alpha m(x)/(M x)."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-4
    out = np.empty_like(x)
    if np.any(small):
        xs = x[small]
        out[small] = 1.0 - (alpha / (3.0 * math.sqrt(math.pi))) * xs**2 * (
            1.0 - 0.15 * xs**2 + (3.0 / 224.0) * xs**4 - (1.0 / 1152.0) * xs**6
        )
    if np.any(~small):
        xl = x[~small]
        out[~small] = 1.0 - 2.0 * alpha * m_over_M(xl) / xl
    return out if out.ndim > 0 else float(out)


def g_func(x):
    """g(x) = m(x)/(M x), so f(x) = 1 - 2 alpha g(x)."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-4
    out = np.empty_like(x)
    if np.any(small):
        xs = x[small]
        out[small] = (xs**2 / (6.0 * math.sqrt(math.pi))) * (
            1.0 - 0.15 * xs**2 + (3.0 / 224.0) * xs**4 - (1.0 / 1152.0) * xs**6
        )
    if np.any(~small):
        xl = x[~small]
        out[~small] = m_over_M(xl) / xl
    return out if out.ndim > 0 else float(out)


def f_derivs(x, alpha):
    """Exact analytic derivatives f(x), f'(x), f''(x) with respect to x = M_s r."""
    x = np.asarray(x, dtype=np.float64)
    scalar = x.ndim == 0
    x = np.atleast_1d(x)
    f = np.empty_like(x)
    fp = np.empty_like(x)
    fpp = np.empty_like(x)

    small = np.abs(x) < 1e-3
    if np.any(small):
        xs = x[small]
        c = alpha / (3.0 * math.sqrt(math.pi))
        # f(x) = 1 - c (x^2 - 3/20 x^4 + 3/224 x^6 - 1/1152 x^8)
        f[small] = 1.0 - c * (xs**2 - 0.15 * xs**4 + (3.0 / 224.0) * xs**6 - (1.0 / 1152.0) * xs**8)
        fp[small] = -c * (2.0 * xs - 0.6 * xs**3 + (18.0 / 224.0) * xs**5 - (8.0 / 1152.0) * xs**7)
        fpp[small] = -c * (2.0 - 1.8 * xs**2 + (90.0 / 224.0) * xs**4 - (56.0 / 1152.0) * xs**6)

    if np.any(~small):
        xl = x[~small]
        m = m_over_M(xl)
        mp = (xl**2 / (2.0 * math.sqrt(math.pi))) * np.exp(-0.25 * xl**2)
        mpp = ((2.0 * xl - 0.5 * xl**3) / (2.0 * math.sqrt(math.pi))) * np.exp(-0.25 * xl**2)
        f[~small] = 1.0 - 2.0 * alpha * m / xl
        fp[~small] = -2.0 * alpha * (mp * xl - m) / (xl**2)
        fpp[~small] = -2.0 * alpha * (mpp * xl**2 - 2.0 * mp * xl + 2.0 * m) / (xl**3)

    if scalar:
        return float(f[0]), float(fp[0]), float(fpp[0])
    return f, fp, fpp


def curvature_invariants_semi_nonlinear(x, alpha):
    """
    Exact curvature invariants for ds^2 = -f(r) dt^2 + f(r)^(-1) dr^2 + r^2 dOmega^2.
    Returned in units of M_s^2 (for R) and M_s^4 (for Ric^2, K, C^2).
    """
    f, fp, fpp = f_derivs(x, alpha)
    x = np.asarray(x, dtype=np.float64)
    scalar = x.ndim == 0
    x = np.atleast_1d(x)
    f = np.atleast_1d(f)
    fp = np.atleast_1d(fp)
    fpp = np.atleast_1d(fpp)

    R = np.empty_like(x)
    Ric2 = np.empty_like(x)
    K = np.empty_like(x)
    C2 = np.empty_like(x)

    small = np.abs(x) < 1e-4
    if np.any(small):
        lam = alpha / math.sqrt(math.pi)  # Lambda_eff / M_s^2
        R[small] = 4.0 * lam
        Ric2[small] = 4.0 * lam**2
        K[small] = (8.0 / 3.0) * lam**2
        C2[small] = 0.0

    if np.any(~small):
        xl = x[~small]
        fl, fpl, fppl = f[small == False], fp[small == False], fpp[small == False]
        A = fppl
        B = 2.0 * fpl / xl
        D = 2.0 * (fl - 1.0) / xl**2
        R[~small] = -(A + 2.0 * B + D)
        Ric2[~small] = 0.5 * (A + B)**2 + 0.5 * (B + D)**2
        K[~small] = A**2 + B**2 + D**2
        C2[~small] = ((A - B + D)**2) / 3.0

    if scalar:
        return {
            "R": float(R[0]),
            "Ric2": float(Ric2[0]),
            "K": float(K[0]),
            "C2": float(C2[0]),
            "identity_err": float(abs(K[0] - (C2[0] + 2.0 * Ric2[0] - R[0]**2 / 3.0))),
        }
    return {
        "R": R,
        "Ric2": Ric2,
        "K": K,
        "C2": C2,
        "identity_err": np.abs(K - (C2 + 2.0 * Ric2 - R**2 / 3.0)),
    }


def phi_linearized(x, alpha):
    """Exact linearized IDG potential Phi(r) = Psi(r) = -(GM/r) erf(M_s r / 2)."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-4
    out = np.empty_like(x)
    if np.any(small):
        xs = x[small]
        out[small] = -(alpha / math.sqrt(math.pi)) * (1.0 - xs**2 / 12.0 + xs**4 / 160.0)
    if np.any(~small):
        xl = x[~small]
        out[~small] = -alpha * special.erf(0.5 * xl) / xl
    return out if out.ndim > 0 else float(out)


def find_critical_alpha():
    """
    Exact critical mass alpha_crit = (G M M_s)_crit where f(x) = 0 has a double root.
    Maximizing g(x) = m(x)/(M x) gives g'(x_ext) = 0 and alpha_crit = 1 / (2 g(x_ext)).
    """
    def neg_g(x):
        return -float(g_func(x))

    res = optimize.minimize_scalar(neg_g, bounds=(1.0, 6.0), method="bounded", options={"xatol": 1e-14})
    x_ext = float(res.x)
    g_max = -float(res.fun)
    alpha_crit = 1.0 / (2.0 * g_max)
    # Refine root of g'(x) = 0 using brentq
    def gp(x):
        _, fp, _ = f_derivs(x, 0.5)  # f = 1 - g => fp = -g'
        return -fp

    x_ext = float(optimize.brentq(gp, x_ext - 0.1, x_ext + 0.1, xtol=1e-15, rtol=1e-15))
    alpha_crit = 1.0 / (2.0 * float(g_func(x_ext)))
    f_val, fp_val, fpp_val = f_derivs(x_ext, alpha_crit)
    return {
        "x_ext": x_ext,
        "alpha_crit": alpha_crit,
        "g_max": float(g_func(x_ext)),
        "f_at_ext": f_val,
        "fp_at_ext": fp_val,
        "fpp_at_ext": fpp_val,
        "kappa_at_ext": 0.5 * fp_val,
    }


def find_horizons(alpha, x_ext):
    """Find inner Cauchy horizon x_- and outer event horizon x_+ for alpha > alpha_crit."""
    f_min = f_metric(x_ext, alpha)
    if f_min > 0.0:
        return None
    if abs(f_min) < 1e-13:
        return (x_ext, x_ext)
    # Inner root in (0, x_ext)
    x_minus = optimize.brentq(lambda x: f_metric(x, alpha), 1e-15, x_ext, xtol=1e-15, rtol=1e-15)
    # Outer root in (x_ext, max(2*alpha + 2.0, x_ext + 2.0))
    x_hi = max(2.0 * alpha + 2.0, x_ext + 2.0)
    x_plus = optimize.brentq(lambda x: f_metric(x, alpha), x_ext, x_hi, xtol=1e-15, rtol=1e-15)
    return (float(x_minus), float(x_plus))


def main():
    crit = find_critical_alpha()
    x_ext = crit["x_ext"]
    alpha_crit = crit["alpha_crit"]

    print("=== CRITICAL MASS (EXTREMAL HORIZON / MASS GAP) ===")
    print(f"x_ext = M_s * r_ext   = {x_ext:.12f}")
    print(f"alpha_crit = (GMM_s)  = {alpha_crit:.12f}")
    print(f"f(x_ext)              = {crit['f_at_ext']:.3e}")
    print(f"f'(x_ext)             = {crit['fp_at_ext']:.3e}")
    print(f"f''(x_ext)            = {crit['fpp_at_ext']:.12f}")

    # Core curvature at x_ext, alpha_crit
    inv_ext_core = curvature_invariants_semi_nonlinear(0.0, alpha_crit)
    inv_ext_hor = curvature_invariants_semi_nonlinear(x_ext, alpha_crit)
    print(f"At alpha_crit: K(0)/M_s^4 = {inv_ext_core['K']:.10f}, K(r_ext)/M_s^4 = {inv_ext_hor['K']:.10f}")

    # Verification of algebraic identities across x in [1e-5, 20]
    xs_check = np.geomspace(1e-5, 20.0, 200)
    inv_check = curvature_invariants_semi_nonlinear(xs_check, 5.0)
    max_id_err = float(np.max(inv_check["identity_err"]))
    rel_id_err = float(np.max(inv_check["identity_err"] / np.maximum(inv_check["K"], 1e-30)))
    print(f"Max 4D curvature identity |K - (C^2 + 2 Ric^2 - R^2/3)|: abs={max_id_err:.3e}, rel={rel_id_err:.3e}")

    # Verify linearized potential satisfies Poisson equation nabla^2 Phi = 4 pi G rho
    x_test = np.array([0.2, 0.5, 1.0, 2.0, 3.0, 5.0])
    h = 1e-5
    lap_phi = (
        (phi_linearized(x_test + h, 1.0) - 2.0 * phi_linearized(x_test, 1.0) + phi_linearized(x_test - h, 1.0)) / h**2
        + (2.0 / x_test) * (phi_linearized(x_test + h, 1.0) - phi_linearized(x_test - h, 1.0)) / (2.0 * h)
    )
    rhs = 4.0 * math.pi * rho_dimless(x_test)
    poisson_err = float(np.max(np.abs(lap_phi - rhs) / rhs))
    print(f"Max relative Poisson residual |nabla^2 Phi - 4pi G rho| / (4pi G rho): {poisson_err:.3e}")

    # Scan alpha = G M M_s in [0.1, 100.0]
    alphas = [
        0.1, 0.5, 1.0, 1.5, 1.9, round(alpha_crit, 6),
        2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 50.0, 75.0, 100.0
    ]
    rows = []
    for a in alphas:
        row = {
            "alpha": float(a),
            "has_horizon": False,
            "x_minus": None,
            "x_plus": None,
            "r_plus_over_2GM": None,
            "kappa_minus_over_Ms": None,
            "kappa_plus_over_Ms": None,
            "kappa_minus_over_kappa_plus": None,
            "kappa_minus_times_2GM": None,
            "K_0_over_Ms4": curvature_invariants_semi_nonlinear(0.0, a)["K"],
            "R_0_over_Ms2": curvature_invariants_semi_nonlinear(0.0, a)["R"],
            "Ric2_0_over_Ms4": curvature_invariants_semi_nonlinear(0.0, a)["Ric2"],
            "C2_0_over_Ms4": 0.0,
            "K_rminus_over_Ms4": None,
            "K_rplus_over_Ms4": None,
            "phi_0_abs": float(abs(phi_linearized(0.0, a))),
            "x_nl_phi_eq_1": None,
            "r_nl_over_rs": None,
        }
        # Nonlinear breakdown radius where |Phi(x)| = 1
        if abs(phi_linearized(0.0, a)) > 1.0:
            x_nl = optimize.brentq(lambda x: abs(phi_linearized(x, a)) - 1.0, 1e-12, a + 2.0, xtol=1e-13)
            row["x_nl_phi_eq_1"] = float(x_nl)
            row["r_nl_over_rs"] = float(x_nl / (2.0 * a))

        h_pair = find_horizons(a, x_ext)
        if h_pair is not None:
            xm, xp = h_pair
            _, fpm, _ = f_derivs(xm, a)
            _, fpp, _ = f_derivs(xp, a)
            km = 0.5 * abs(fpm)
            kp = 0.5 * abs(fpp)
            row["has_horizon"] = True
            row["x_minus"] = xm
            row["x_plus"] = xp
            row["r_plus_over_2GM"] = xp / (2.0 * a)
            row["kappa_minus_over_Ms"] = km
            row["kappa_plus_over_Ms"] = kp
            row["kappa_minus_over_kappa_plus"] = (km / kp) if kp > 0 else None
            row["kappa_minus_times_2GM"] = km * (2.0 * a)
            row["K_rminus_over_Ms4"] = curvature_invariants_semi_nonlinear(xm, a)["K"]
            row["K_rplus_over_Ms4"] = curvature_invariants_semi_nonlinear(xp, a)["K"]
        rows.append(row)

    # Fine-grid summary for alpha in [0.1, 100.0]
    fine_alphas = np.geomspace(0.1, 100.0, 120)
    fine_horizon_count = 0
    for a in fine_alphas:
        if f_metric(x_ext, a) <= 0.0:
            fine_horizon_count += 1

    # Check exact mass-inflation asymptotic scaling at large alpha
    # For alpha >> 1: x_- ~ (3 sqrt(pi) / alpha)^(1/2)
    # f'(x_-) ~ -2 sqrt(alpha) / (3 sqrt(pi))^(1/2) * ... wait:
    # f(x) ~ 1 - (alpha / (3 sqrt(pi))) x^2  =>  x_- ~ (3 sqrt(pi) / alpha)^(1/2)
    # f'(x_-) ~ -(2 alpha / (3 sqrt(pi))) x_- = -2 (alpha / (3 sqrt(pi)))^(1/2)
    # kappa_- / M_s = |f'(x_-)| / 2 ~ (alpha / (3 sqrt(pi)))^(1/2)
    # kappa_+ / M_s ~ 1 / (4 alpha)
    # kappa_- / kappa_+ ~ 4 alpha^(3/2) / (3 sqrt(pi))^(1/2)
    # e-folding rate in Eddington-Finkelstein v in units of light-crossing time r_s = 2 G M:
    # kappa_- * r_s = 2 alpha * (kappa_- / M_s) ~ 2 alpha^(3/2) / (3 sqrt(pi))^(1/2)
    c_asymp = math.sqrt(3.0 * math.sqrt(math.pi))
    asymp_checks = []
    for a in [10.0, 30.0, 100.0, 1000.0, 1e6]:
        xm, xp = find_horizons(a, x_ext)
        _, fpm, _ = f_derivs(xm, a)
        _, fpp, _ = f_derivs(xp, a)
        km = 0.5 * abs(fpm)
        kp = 0.5 * abs(fpp)
        km_asymp = math.sqrt(a) / c_asymp
        xm_asymp = c_asymp / math.sqrt(a)
        asymp_checks.append({
            "alpha": a,
            "x_minus": xm,
            "x_minus_asymp": xm_asymp,
            "x_minus_rel_err": abs(xm - xm_asymp) / xm,
            "kappa_minus_over_Ms": km,
            "kappa_minus_asymp": km_asymp,
            "kappa_minus_rel_err": abs(km - km_asymp) / km,
            "kappa_minus_over_kappa_plus": km / kp,
            "K_0_over_Ms4": curvature_invariants_semi_nonlinear(0.0, a)["K"],
        })

    # Astrophysical benchmarks (using analytic asymptotic + exact scaling)
    # Solar mass M_sun = 1.98847e30 kg, M_P = 2.176434e-8 kg => M_sun / M_P = 9.1364e37
    # Sgr A* M ~ 4.3e6 M_sun => 3.9286e44 M_P
    # Primordial BH M ~ 1e12 kg => 4.5947e19 M_P
    astro_cases = []
    for name, M_over_MP in [
        ("PBH_1e12kg", 4.5947e19),
        ("Stellar_1Msun", 9.1364e37),
        ("Stellar_10Msun", 9.1364e38),
        ("SMBH_SgrA_4.3e6Msun", 3.9286e44),
    ]:
        for ms_label, Ms_over_MP in [("Ms=M_P", 1.0), ("Ms=1e-3M_P", 1e-3), ("Ms=1e-16M_P(TeV)", 1e-16)]:
            alpha = M_over_MP * Ms_over_MP
            # x_- = (3 sqrt(pi) / alpha)^(1/2)
            # r_- in Planck lengths: l_P = 1/M_P => r_- / l_P = x_- / (M_s/M_P)
            xm_log10 = math.log10(c_asymp) - 0.5 * math.log10(alpha)
            r_minus_over_lP_log10 = xm_log10 - math.log10(Ms_over_MP)
            # K(0) / M_P^4 = (8 / (3 pi)) alpha^2 (M_s / M_P)^4 = (8/(3pi)) (M/M_P)^2 (M_s/M_P)^6
            K0_over_MP4_log10 = math.log10(8.0 / (3.0 * math.pi)) + 2.0 * math.log10(M_over_MP) + 6.0 * math.log10(Ms_over_MP)
            # kappa_- / M_s = sqrt(alpha) / c_asymp
            # kappa_- / kappa_+ = 4 alpha^(3/2) / c_asymp
            km_over_kp_log10 = math.log10(4.0) + 1.5 * math.log10(alpha) - math.log10(c_asymp)
            # |Phi(0)| = alpha / sqrt(pi)
            phi0_log10 = math.log10(alpha) - 0.5 * math.log10(math.pi)
            # r_nl / r_s = 1/2 (where |Phi(r)| = 1 => r_nl = G M = r_s/2)
            astro_cases.append({
                "object": name,
                "M_over_MP": M_over_MP,
                "Ms_label": ms_label,
                "Ms_over_MP": Ms_over_MP,
                "log10_alpha": math.log10(alpha),
                "log10_x_minus": xm_log10,
                "log10_r_minus_over_lP": r_minus_over_lP_log10,
                "log10_K0_over_MP4": K0_over_MP4_log10,
                "log10_kappa_minus_over_kappa_plus": km_over_kp_log10,
                "log10_phi0": phi0_log10,
                "trans_planckian_core": K0_over_MP4_log10 > 0.0,
                "sub_planckian_r_minus": r_minus_over_lP_log10 < 0.0,
            })

    # Energy conditions for semi-nonlinear effective source
    # rho(x) > 0, p_r = -rho, p_t = -rho - (x/2) rho'(x) = rho * (x^2/4 - 1)
    # NEC_r: rho + p_r = 0; NEC_t: rho + p_t = (x^2/4) rho >= 0
    # SEC: rho + p_r + 2 p_t = 2 p_t = 2 rho (x^2/4 - 1) -> VIOLATED for x < 2!
    # DEC: rho >= |p_t| <=> x^2/4 - 1 <= 1 <=> x <= 2 sqrt(2)
    ec_summary = {
        "NEC_radial": "rho + p_r = 0 (marginally satisfied everywhere)",
        "NEC_tangential": "rho + p_t = (x^2 / 4) * rho >= 0 (satisfied everywhere)",
        "WEC": "rho > 0 and NEC satisfied everywhere",
        "SEC_violation_region": "x < 2.0 (r < 2 / M_s); rho + p_r + 2 p_t = 2 rho (x^2/4 - 1) < 0",
        "DEC_violation_region": "x > 2*sqrt(2) = 2.828427 (r > 2.828427 / M_s); p_t > rho",
    }

    # Save CSV scan table
    csv_path = os.path.join(OUT_DIR, "idg_bh_scan.csv")
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # Save full radial profile for representative alpha values (1.0 sub-crit, alpha_crit, 5.0, 20.0)
    radial_profiles = {}
    for label, a in [("subcrit_1.0", 1.0), ("extremal", alpha_crit), ("supercrit_5.0", 5.0), ("supercrit_20.0", 20.0)]:
        xs = np.array([0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 20.0])
        prof = []
        for x in xs:
            f_val, fp_val, _ = f_derivs(x, a)
            inv = curvature_invariants_semi_nonlinear(x, a)
            prof.append({
                "x": float(x),
                "f": float(f_val),
                "fp": float(fp_val),
                "m_over_M": float(m_over_M(x)),
                "phi_lin": float(phi_linearized(x, a)),
                "R_over_Ms2": inv["R"],
                "Ric2_over_Ms4": inv["Ric2"],
                "K_over_Ms4": inv["K"],
                "C2_over_Ms4": inv["C2"],
            })
        radial_profiles[label] = {"alpha": float(a), "points": prof}

    summary = {
        "audit": "Wave 32 Track A3: Non-Local IDG Black Hole Interior, Regularity & Mass-Gap Audit",
        "date": "2026-12-22",
        "critical_horizon": crit,
        "verification": {
            "max_4D_identity_abs_err": max_id_err,
            "max_4D_identity_rel_err": rel_id_err,
            "max_poisson_rel_err": poisson_err,
            "fine_grid_count": len(fine_alphas),
            "fine_grid_with_horizon": fine_horizon_count,
        },
        "scan_rows": rows,
        "asymptotic_checks": asymp_checks,
        "astrophysical_benchmarks": astro_cases,
        "energy_conditions": ec_summary,
        "radial_profiles": radial_profiles,
    }
    json_path = os.path.join(OUT_DIR, "idg_bh_audit_summary.json")
    with open(json_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n=== SCAN SUMMARY (alpha in [0.1, 100.0]) ===")
    print(f"{'alpha':>8} {'x_-':>10} {'x_+':>10} {'k-/Ms':>10} {'k+/Ms':>10} {'k-/k+':>12} {'K(0)/Ms^4':>12} {'|Phi(0)|':>10}")
    for r in rows:
        xm = f"{r['x_minus']:.5f}" if r["x_minus"] is not None else "   ---    "
        xp = f"{r['x_plus']:.5f}" if r["x_plus"] is not None else "   ---    "
        km = f"{r['kappa_minus_over_Ms']:.5f}" if r["kappa_minus_over_Ms"] is not None else "   ---    "
        kp = f"{r['kappa_plus_over_Ms']:.5f}" if r["kappa_plus_over_Ms"] is not None else "   ---    "
        ratio = f"{r['kappa_minus_over_kappa_plus']:.3f}" if r["kappa_minus_over_kappa_plus"] is not None else "    ---     "
        print(f"{r['alpha']:8.4f} {xm:>10} {xp:>10} {km:>10} {kp:>10} {ratio:>12} {r['K_0_over_Ms4']:12.4e} {r['phi_0_abs']:10.4f}")

    print("\n=== LARGE-alpha ASYMPTOTIC CHECK ===")
    for ac in asymp_checks:
        print(
            f"alpha={ac['alpha']:.0e}: x_-={ac['x_minus']:.6e} (rel_err={ac['x_minus_rel_err']:.2e}), "
            f"k-/Ms={ac['kappa_minus_over_Ms']:.6e} (rel_err={ac['kappa_minus_rel_err']:.2e}), "
            f"k-/k+={ac['kappa_minus_over_kappa_plus']:.3e}, K(0)/Ms^4={ac['K_0_over_Ms4']:.3e}"
        )

    print("\n=== ASTROPHYSICAL BENCHMARKS (log10) ===")
    for ac in astro_cases:
        print(
            f"{ac['object']:20s} {ac['Ms_label']:17s} "
            f"log10(alpha)={ac['log10_alpha']:5.2f} "
            f"log10(r-/l_P)={ac['log10_r_minus_over_lP']:6.2f} "
            f"log10(K0/M_P^4)={ac['log10_K0_over_MP4']:6.2f} "
            f"log10(k-/k+)={ac['log10_kappa_minus_over_kappa_plus']:6.2f} "
            f"log10(|Phi0|)={ac['log10_phi0']:5.2f}"
        )

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
