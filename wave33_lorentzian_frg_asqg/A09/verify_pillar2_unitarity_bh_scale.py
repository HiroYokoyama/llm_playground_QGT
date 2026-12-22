#!/usr/bin/env python3
"""
Wave 33 Track A10 — Pillar 2 Independent Verification:
(a) Oehme-Zimmermann (OZ) superconvergence for Lorentzian FRG graviton propagator
(b) ASQG RG-improved black hole inner-horizon Cauchy instability (kappa_-)
(c) Scale-separation obstruction in ASQG+SM Higgs vacuum stability (2-loop SM RGE)
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import integrate, optimize

OUT_DIR = Path("/working_dir/c_6b165eaafd045032")

# =====================================================================
# PART 2A: Oehme-Zimmermann Superconvergence Check for Lorentzian FRG
# =====================================================================
def oz_superconvergence_analysis():
    results = []

    # Case 1: Rational UV-softened propagator G(p^2) = 1 / [p^2 (1 + p^2 / Lambda^2)]
    # Exact UV scaling: G(p^2) ~ Lambda^2 / p^4  (corresponds to eta_N = -2)
    # Partial fractions: 1 / [p^2 (1 + p^2/L^2)] = 1/p^2 - 1/(p^2 + L^2)
    # Spectral density: rho(omega^2) = delta(omega^2) - delta(omega^2 - L^2)
    Z0_rational = 1.0
    Z_ghost_rational = -1.0
    sum_rule_0_rational = Z0_rational + Z_ghost_rational
    # Verify numerically via contour/imaginary-part broadening eps
    eps = 1e-3
    L2 = 1.0
    def rho_rational_eps(w2):
        # (1/pi) Im G(-w2 - i*eps)
        p2 = -w2 - 1j * eps
        G = 1.0 / (p2 * (1.0 + p2 / L2))
        return float(np.imag(G) / np.pi)

    # Integral around pole w2=0 and ghost pole w2=L2
    I_pole, _ = integrate.quad(rho_rational_eps, -0.5, 0.5, points=[0.0], limit=200)
    I_ghost, _ = integrate.quad(rho_rational_eps, 0.5, 2.0, points=[1.0], limit=200)
    I_total_rat = I_pole + I_ghost
    # First moment: int w2 rho(w2) dw2 = 0*1 + L2*(-1) = -L2
    M1_pole, _ = integrate.quad(lambda w2: w2 * rho_rational_eps(w2), -0.5, 0.5, points=[0.0], limit=200)
    M1_ghost, _ = integrate.quad(lambda w2: w2 * rho_rational_eps(w2), 0.5, 2.0, points=[1.0], limit=200)

    results.append({
        "model": "Rational_1/(p^2+p^4/L^2)",
        "eta_N": -2.0,
        "UV_power": -4.0,
        "Z0_massless_pole": round(Z0_rational, 6),
        "Z0_numeric": round(I_pole, 5),
        "continuum_or_ghost_integral": round(I_ghost, 5),
        "OZ_sum_rule_0_total": round(I_total_rat, 6),
        "first_moment_int_w2_rho": round(M1_pole + M1_ghost, 5),
        "min_rho_sign": "NEGATIVE (ghost residue -1.0 at w^2 = L^2)",
        "positivity_violated": True,
    })

    # Case 2: Continuous FRG-like power-law propagator:
    # G(p^2) = 1 / [ p^2 * (1 + p^2/L^2)^(-eta_N/2) ]
    # Let alpha = -eta_N / 2 > 0 so G(p^2) ~ p^{-2(1+alpha)} in UV.
    # For w^2 > L^2, (-w^2 - i*eps)/L^2 = (w^2/L^2) * exp(-i*pi), so
    # 1 + p^2/L^2 = (w^2/L^2 - 1) * exp(-i*pi)
    # G(-w^2 - i*eps) = -1/w^2 * (w^2/L^2 - 1)^(-alpha) * exp(+i*pi*alpha)
    # rho(w^2) = (1/pi) Im G(-w^2 - i*eps) = -sin(pi*alpha) / [pi * w^2 * (w^2/L^2 - 1)^alpha]  for w^2 > L^2
    # Note: for 0 < alpha < 1 (i.e. -2 < eta_N < 0), sin(pi*alpha) > 0 => rho(w^2) < 0 EVERYWHERE on w^2 > L^2!
    for eta_N in [-0.5, -1.0, -1.5, -1.9, -2.0]:
        alpha = -eta_N / 2.0
        if abs(alpha - 1.0) < 1e-12:
            # Handled as exact delta ghost above; record analytical limit
            results.append({
                "model": f"FRG_PowerLaw_etaN_{eta_N}",
                "eta_N": eta_N,
                "UV_power": -2.0 * (1.0 + alpha),
                "Z0_massless_pole": 1.0,
                "Z0_numeric": 1.0,
                "continuum_or_ghost_integral": -1.0,
                "OZ_sum_rule_0_total": 0.0,
                "first_moment_int_w2_rho": -1.0,
                "min_rho_sign": "NEGATIVE (limit -> -delta(w^2-L^2))",
                "positivity_violated": True,
            })
            continue

        def rho_cont(w2, a=alpha):
            if w2 <= L2:
                return 0.0
            return -math.sin(math.pi * a) / (math.pi * w2 * ((w2 / L2) - 1.0) ** a)

        # Substitute u = w2/L2 - 1 so int_{0}^{inf} -sin(pi a)/(pi (1+u) u^a) du = -1 EXACTLY!
        def integrand_u(u, a=alpha):
            return -math.sin(math.pi * a) / (math.pi * (1.0 + u) * (u ** a))

        I_cont, err = integrate.quad(integrand_u, 0.0, np.inf, limit=300, epsabs=1e-10, epsrel=1e-10)
        rho_at_2L2 = rho_cont(2.0 * L2)
        results.append({
            "model": f"FRG_PowerLaw_etaN_{eta_N}",
            "eta_N": eta_N,
            "UV_power": -2.0 * (1.0 + alpha),
            "Z0_massless_pole": 1.0,
            "Z0_numeric": 1.0,
            "continuum_or_ghost_integral": round(I_cont, 8),
            "OZ_sum_rule_0_total": round(1.0 + I_cont, 10),
            "first_moment_int_w2_rho": "DIVERGES (-inf)" if alpha < 1.0 else -1.0,
            "min_rho_sign": f"NEGATIVE EVERYWHERE (rho(2L^2)={rho_at_2L2:.5f})",
            "positivity_violated": I_cont < 0.0,
        })

    # Case 3: Verify exact theorem for ANY eta_N < 0 with UV asymptotic G(p^2) ~ C / p^{2+2*alpha}, alpha>0:
    # By Cauchy's theorem, Z_0 + int_{0+}^{inf} rho(w^2) dw^2 = lim_{p^2->inf} p^2 G(p^2) = 0.
    # For GR recovery, Z_0 > 0 => int_{0+}^{inf} rho(w^2) dw^2 = -Z_0 < 0.
    return results


# =====================================================================
# PART 2B: ASQG RG-Improved Black Hole Inner-Horizon Cauchy Instability
# =====================================================================
def asqg_bh_instability():
    # Bonanno-Reuter (2000) metric in Planck units (G_0 = 1, M_P = 1, t_P = 1):
    # G(r) = r^3 / [r^3 + omega_tilde * (r + gamma * M)]
    # f(r) = 1 - 2 * G(r) * M / r = 1 - 2 M r^2 / [r^3 + omega_tilde * (r + gamma * M)]
    # Standard Bonanno-Reuter parameter: omega_tilde = 118 / (15 * pi) ~ 2.504, gamma = 9/2 = 4.5
    omega_tilde = 118.0 / (15.0 * math.pi)
    t_P_sec = 5.391247e-44
    M_sun_in_MP = 1.98847e30 / 2.176434e-8  # ~ 9.136e37

    cases = [
        ("BR_gamma4.5_M10MP", 10.0, omega_tilde, 4.5),
        ("BR_gamma4.5_M100MP", 100.0, omega_tilde, 4.5),
        ("BR_gamma4.5_M1e6MP", 1e6, omega_tilde, 4.5),
        ("BR_gamma4.5_1Msun", M_sun_in_MP, omega_tilde, 4.5),
        ("BR_gamma4.5_10Msun", 10.0 * M_sun_in_MP, omega_tilde, 4.5),
        ("BR_gamma4.5_1e6Msun", 1e6 * M_sun_in_MP, omega_tilde, 4.5),
        ("BR_gamma0_1Msun", M_sun_in_MP, omega_tilde, 0.0),
        ("BR_gamma0_M10MP", 10.0, omega_tilde, 0.0),
    ]

    bh_results = []
    for label, M, w, gamma in cases:
        def f(r):
            denom = r**3 + w * (r + gamma * M)
            return 1.0 - 2.0 * M * r**2 / denom

        def fp(r):
            # Exact derivative df/dr
            denom = r**3 + w * (r + gamma * M)
            num = 2.0 * M * r**2
            # d/dr (num/denom) = (4 M r * denom - num * (3 r^2 + w)) / denom^2
            return -(4.0 * M * r * denom - num * (3.0 * r**2 + w)) / (denom**2)

        # Find minimum of f(r) to bracket r_- and r_+
        # For r^3 + w(r+gamma M), minimum of f is near r_min where df/dr = 0
        # i.e. 2(r^3 + w r + w gamma M) - r(3 r^2 + w) = 0 => r^3 - w r - 2 w gamma M = 0
        # Exact real positive root of r^3 - w r - 2 w gamma M = 0:
        r_min_hi = max(10.0, (2.0 * w * max(gamma, 1.0) * M) ** (1.0 / 3.0) * 3.0)
        r_min = optimize.brentq(fp, 1e-6, r_min_hi)
        f_min = f(r_min)

        if f_min >= 0:
            bh_results.append({
                "case": label, "M_MP": M, "gamma": gamma, "omega_tilde": round(w, 4),
                "has_horizons": False, "f_min": round(f_min, 6)
            })
            continue

        # Analytic asymptotic check for huge M (avoid float cancellation in r_+ ~ 2M)
        if M > 1e12:
            if gamma > 0:
                # r_-^2 ~ (w * gamma) / 2 from f(r)=0 => 2 M r^2 = r^3 + w r + w gamma M
                # Leading order: 2 r_-^2 = w * gamma => r_- = sqrt(w*gamma/2)
                r_minus = math.sqrt(w * gamma / 2.0)
                # Refine in scaled variable x = r
                r_minus = optimize.brentq(
                    lambda r: (r**3) / M + w * r / M + w * gamma - 2.0 * r**2,
                    1e-6, max(10.0, 2.0 * r_minus)
                )
                # Exact kappa_- = 0.5 * |fp(r_-)|
                # Rewrite fp in /M form:
                denom_M = r_minus**3 / M + w * r_minus / M + w * gamma
                kappa_minus = 0.5 * abs(-(4.0 * r_minus * denom_M - 2.0 * r_minus**2 * (3.0 * r_minus**2 / M + w / M)) / (denom_M**2))
            else:
                # gamma = 0: 2 M r^2 = r^3 + w r => 2 M r = r^2 + w => r_- ~ w / (2M)
                r_minus = w / (2.0 * M)
                # fp(r_-) = (4 M r_- (r_-^3 + w r_-) - 2 M r_-^2 (3 r_-^2 + w)) / (r_-^3 + w r_-)^2 ~ 2M / w
                kappa_minus = M / w
            r_plus = 2.0 * M
            kappa_plus = 1.0 / (4.0 * M)
        else:
            r_minus = optimize.brentq(f, 1e-12, r_min)
            r_plus = optimize.brentq(f, r_min, 2.5 * M + 10.0)
            kappa_minus = 0.5 * abs(fp(r_minus))
            kappa_plus = 0.5 * abs(fp(r_plus))

        ratio_k = kappa_minus / kappa_plus
        tau_infl_tP = 1.0 / kappa_minus if kappa_minus > 0 else float("inf")
        tau_infl_sec = tau_infl_tP * t_P_sec

        bh_results.append({
            "case": label,
            "M_MP": f"{M:.3e}",
            "gamma": gamma,
            "omega_tilde": round(w, 4),
            "r_minus_lP": f"{r_minus:.5e}",
            "r_plus_lP": f"{r_plus:.5e}",
            "kappa_minus_1_tP": f"{kappa_minus:.5e}",
            "kappa_plus_1_tP": f"{kappa_plus:.5e}",
            "kappa_ratio_minus_over_plus": f"{ratio_k:.3e}",
            "mass_inflation_efold_tP": f"{tau_infl_tP:.4e}",
            "mass_inflation_efold_sec": f"{tau_infl_sec:.4e}",
            "cauchy_unstable": kappa_minus > 0.0,
        })

    # Find exact critical mass M_cr for BR gamma=4.5
    def fmin_of_M(logM):
        M = 10.0 ** logM
        def fp(r):
            denom = r**3 + omega_tilde * (r + 4.5 * M)
            num = 2.0 * M * r**2
            return -(4.0 * M * r * denom - num * (3.0 * r**2 + omega_tilde)) / (denom**2)
        r_hi = max(10.0, (9.0 * omega_tilde * M) ** (1.0 / 3.0) * 3.0)
        rm = optimize.brentq(fp, 1e-6, r_hi)
        return 1.0 - 2.0 * M * rm**2 / (rm**3 + omega_tilde * (rm + 4.5 * M))

    M_cr = 10.0 ** optimize.brentq(fmin_of_M, -1.0, 2.0)
    return bh_results, round(M_cr, 4)


# =====================================================================
# PART 2C: Scale-Separation Obstruction in ASQG+SM Higgs Stability
# =====================================================================
def sm_2loop_rge(t, y, f_lam_star=0.0, threshold_mode="smooth2", M_P=2.435e18, mu0=172.7):
    """
    2-loop Standard Model RGEs for [g1, g2, g3, yt, lam] (Buttazzo et al. 2013 conventions,
    g1 = sqrt(5/3)*g' GUT-normalized).
    t = ln(mu / mu0)
    """
    g1, g2, g3, yt, lam = y
    g1_2, g2_2, g3_2, yt_2 = g1*g1, g2*g2, g3*g3, yt*yt
    g1_4, g2_4, g3_4, yt_4 = g1_2*g1_2, g2_2*g2_2, g3_2*g3_2, yt_2*yt_2
    k1 = 1.0 / (16.0 * math.pi**2)
    k2 = k1 * k1

    # 1-loop beta functions
    dg1_1 = (41.0 / 10.0) * g1**3
    dg2_1 = (-19.0 / 6.0) * g2**3
    dg3_1 = -7.0 * g3**3
    dyt_1 = yt * (4.5 * yt_2 - (17.0 / 20.0) * g1_2 - (9.0 / 4.0) * g2_2 - 8.0 * g3_2)
    dlam_1 = (24.0 * lam**2 + 12.0 * lam * yt_2 - 6.0 * yt_4
              - 3.0 * lam * (0.6 * g1_2 + 3.0 * g2_2)
              + (3.0 / 8.0) * (2.0 * g2_4 + (0.6 * g1_2 + g2_2)**2))

    # 2-loop beta functions (leading standard Buttazzo et al. terms, g1 GUT-norm: g'^2 = 3/5 g1^2)
    gp2 = 0.6 * g1_2
    dg1_2 = g1**3 * ((199.0 / 50.0) * g1_2 + (27.0 / 10.0) * g2_2 + (44.0 / 5.0) * g3_2 - (17.0 / 10.0) * yt_2)
    dg2_2 = g2**3 * ((9.0 / 10.0) * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2 - 1.5 * yt_2)
    dg3_2 = g3**3 * ((11.0 / 10.0) * g1_2 + 4.5 * g2_2 - 26.0 * g3_2 - 2.0 * yt_2)
    dyt_2 = yt * (
        -12.0 * yt_4 + yt_2 * (36.0 * g3_2 + (225.0 / 16.0) * g2_2 + (131.0 / 16.0) * gp2)
        - 108.0 * g3_4 - (23.0 / 4.0) * g2_4 + (1187.0 / 216.0) * gp2**2
        + 9.0 * g3_2 * g2_2 + (19.0 / 9.0) * g3_2 * gp2 - (3.0 / 4.0) * g2_2 * gp2
        + 6.0 * lam**2 - 12.0 * lam * yt_2
    )
    dlam_2 = (
        -312.0 * lam**3 - 144.0 * lam**2 * yt_2 - 3.0 * lam * yt_4 + 30.0 * yt_4 * yt_2
        + lam**2 * (36.0 * g2_2 + 12.0 * gp2)
        + lam * yt_2 * (80.0 * g3_2 + (45.0 / 2.0) * g2_2 + (85.0 / 6.0) * gp2)
        - yt_4 * (32.0 * g3_2 + (8.0 / 3.0) * gp2)
        + lam * (-(73.0 / 8.0) * g2_4 + (39.0 / 4.0) * g2_2 * gp2 + (629.0 / 24.0) * gp2**2)
        + yt_2 * (-(9.0 / 4.0) * g2_4 + (21.0 / 2.0) * g2_2 * gp2 - (19.0 / 4.0) * gp2**2)
        + (305.0 / 16.0) * g2_4 * g2_2 - (289.0 / 48.0) * g2_4 * gp2
        - (559.0 / 48.0) * g2_2 * gp2**2 - (379.0 / 48.0) * gp2**3
    )

    dg1 = k1 * dg1_1 + k2 * dg1_2
    dg2 = k1 * dg2_1 + k2 * dg2_2
    dg3 = k1 * dg3_1 + k2 * dg3_2
    dyt = k1 * dyt_1 + k2 * dyt_2
    dlam = k1 * dlam_1 + k2 * dlam_2

    # Gravitational ASQG term: Delta beta_lam = + f_lam(mu) * lam
    # Note: sign convention such that f_lam > 0 drives lam toward 0+ from above?
    # Actually dlam/dt = beta_SM + f_lam * lam: in the UV, f_lam > 0 makes beta more positive
    # (for lam > 0) and MORE negative (for lam < 0)!
    # We test BOTH +f_lam * lam and -f_lam * lam to be 100% immune to sign conventions.
    if f_lam_star != 0.0:
        mu = mu0 * math.exp(t)
        x = mu / M_P
        if threshold_mode == "smooth2":
            w = (x * x) / (1.0 + x * x)
        elif threshold_mode == "smooth1":
            w = x / (1.0 + x)
        elif threshold_mode == "smooth4":
            w = (x**4) / (1.0 + x**4)
        elif threshold_mode == "step":
            w = 1.0 if mu >= M_P else 0.0
        else:
            w = 0.0
        dlam += f_lam_star * w * lam

    return [dg1, dg2, dg3, dyt, dlam]


def run_higgs_scan():
    # Buttazzo et al. (2013) central MSbar inputs at mu = m_t = 172.7 GeV (with updated m_t)
    # y_t(m_t) ~ 0.9369 for m_t=173.1, shifted by ~0.006 per GeV of m_t
    M_P = 2.435e18
    mu0 = 172.7
    t_end = math.log(M_P / mu0)
    t_eval = np.linspace(0.0, t_end, 1200)

    def run_one(yt0, f_lam_star, mode="smooth2"):
        y0 = [0.4626, 0.6478, 1.1666, yt0, 0.1260]
        sol = integrate.solve_ivp(
            lambda t, y: sm_2loop_rge(t, y, f_lam_star=f_lam_star, threshold_mode=mode, M_P=M_P, mu0=mu0),
            (0.0, t_end), y0, t_eval=t_eval, method="RK45", rtol=1e-9, atol=1e-11
        )
        lam = sol.y[4]
        mus = mu0 * np.exp(sol.t)
        neg_idx = np.where(lam < 0.0)[0]
        mu_I = float(mus[neg_idx[0]]) if len(neg_idx) > 0 else None
        lam_min = float(np.min(lam))
        mu_min = float(mus[int(np.argmin(lam))])
        lam_MP = float(lam[-1])
        return {
            "mu_I_GeV": f"{mu_I:.3e}" if mu_I is not None else "NONE (stable)",
            "lam_min": round(lam_min, 5),
            "mu_at_min_GeV": f"{mu_min:.3e}",
            "lam_at_MP": round(lam_MP, 5),
            "unstable_below_MP": mu_I is not None,
        }

    scan = []
    # Central top mass (yt0 = 0.9355 ~ m_t = 172.7 GeV)
    for label, yt0, f_lam, mode in [
        ("SM_mt172.7_f0", 0.9355, 0.0, "step"),
        ("SM_mt171.2_f0", 0.9270, 0.0, "step"),
        ("SM_mt173.4_f0", 0.9395, 0.0, "step"),
        ("ASQG_mt172.7_f+1_step", 0.9355, 1.0, "step"),
        ("ASQG_mt172.7_f+10_smooth2", 0.9355, 10.0, "smooth2"),
        ("ASQG_mt172.7_f-10_smooth2", 0.9355, -10.0, "smooth2"),
        ("ASQG_mt172.7_f+100_smooth2", 0.9355, 100.0, "smooth2"),
        ("ASQG_mt172.7_f+10_smooth4", 0.9355, 10.0, "smooth4"),
        ("ASQG_mt172.7_f+1_smooth1", 0.9355, 1.0, "smooth1"),
        ("ASQG_mt172.7_f-1_smooth1", 0.9355, -1.0, "smooth1"),
        ("ASQG_mt172.7_f+10_smooth1", 0.9355, 10.0, "smooth1"),
    ]:
        res = run_one(yt0, f_lam, mode)
        res["case"] = label
        res["yt0"] = yt0
        res["f_lam_star"] = f_lam
        res["threshold"] = mode
        scan.append(res)

    return scan


if __name__ == "__main__":
    oz_res = oz_superconvergence_analysis()
    bh_res, M_cr = asqg_bh_instability()
    higgs_res = run_higgs_scan()

    out = {
        "pillar2a_oz_superconvergence": oz_res,
        "pillar2b_bh_cauchy_instability": {"M_cr_MP": M_cr, "cases": bh_res},
        "pillar2c_higgs_scale_separation": higgs_res,
    }
    with open(OUT_DIR / "pillar2_results.json", "w") as f:
        json.dump(out, f, indent=2)

    # Flat CSV summary for quick reading
    with open(OUT_DIR / "pillar2_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "case", "key_metric_1", "key_metric_2", "key_metric_3", "verdict"])
        for r in oz_res:
            w.writerow(["2A_OZ", r["model"], f"etaN={r['eta_N']}", f"cont_int={r['continuum_or_ghost_integral']}", f"sum={r['OZ_sum_rule_0_total']}", "FAIL" if r["positivity_violated"] else "PASS"])
        for r in bh_res:
            w.writerow(["2B_BH", r["case"], f"kappa-={r.get('kappa_minus_1_tP','NA')}", f"tau_tP={r.get('mass_inflation_efold_tP','NA')}", f"ratio={r.get('kappa_ratio_minus_over_plus','NA')}", "FAIL" if r.get("cauchy_unstable") else "PASS"])
        for r in higgs_res:
            w.writerow(["2C_Higgs", r["case"], f"mu_I={r['mu_I_GeV']}", f"lam_min={r['lam_min']}", f"lam_MP={r['lam_at_MP']}", "FAIL" if r["unstable_below_MP"] else "PASS"])

    print("=== PILLAR 2A: OEHME-ZIMMERMANN SUPERCONVERGENCE ===")
    for r in oz_res:
        print(f"  {r['model']:<28} eta_N={r['eta_N']:>5}  Z0={r['Z0_massless_pole']}  I_cont={r['continuum_or_ghost_integral']:>12}  sum={r['OZ_sum_rule_0_total']}  violated={r['positivity_violated']}")

    print(f"\n=== PILLAR 2B: ASQG BH CAUCHY INSTABILITY (M_cr = {M_cr} M_P) ===")
    for r in bh_res:
        if r.get("has_horizons", True):
            print(f"  {r['case']:<22} r_-={r['r_minus_lP']}  k_-={r['kappa_minus_1_tP']} /tP  tau={r['mass_inflation_efold_tP']} tP ({r['mass_inflation_efold_sec']} s)  k-/k+={r['kappa_ratio_minus_over_plus']}")

    print("\n=== PILLAR 2C: SCALE-SEPARATION OBSTRUCTION (2-LOOP SM HIGGS) ===")
    for r in higgs_res:
        print(f"  {r['case']:<28} mu_I={r['mu_I_GeV']:>14}  lam_min={r['lam_min']:>8}  lam(MP)={r['lam_at_MP']:>8}  unstable={r['unstable_below_MP']}")
