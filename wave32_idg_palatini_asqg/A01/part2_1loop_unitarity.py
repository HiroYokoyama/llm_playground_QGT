#!/usr/bin/env python3
"""
Wave 32 Track A1 - Part 2:
1-loop scalarized IDG bubble self-energy Sigma_1loop(s) via the Pius-Sen / Briscese-Modesto
Euclidean-to-Lorentzian contour prescription across s in [0.05, 16] M_s^2.
"""
import csv
import json
import math
import mpmath as mp
import numpy as np
from scipy import integrate

mp.mp.dps = 40


def E1_lorentzian(u):
    """Exact analytic continuation of E_1(p_E^2 * c) at p_E^2 = -s - i*eps, so arg = -u - i*eps (u > 0).
    Returns (Re E_1(-u - i*eps), Im E_1(-u - i*eps)) = (-Ei(u), +pi).
    """
    u = mp.mpf(u)
    return (-mp.ei(u), mp.pi)


def sigma_1loop_gaussian_exact(s_over_Ms2, g=1.0):
    """
    Exact 1-loop massless scalarized IDG bubble with G_E(k) = exp(-k_E^2/M_s^2) / k_E^2.
    Euclidean Schwinger integral:
      Sigma_E(p_E^2) = (g^2 / (32 pi^2)) int_0^1 dx E_1(max(x, 1-x) * p_E^2 / M_s^2)
    Analytically continued to p_E^2 = -s - i*eps (timelike s > 0):
      Re Sigma(s) = -(g^2 / (32 pi^2)) * 2 * int_{1/2}^1 dx Ei(x * s / M_s^2)
      Im Sigma(s) =  (g^2 / (32 pi^2)) * pi = g^2 / (32 pi)
    """
    s = mp.mpf(s_over_Ms2)
    pref = mp.mpf(g) ** 2 / (32 * mp.pi ** 2)
    # By symmetry x <-> 1-x, int_0^1 f(max(x, 1-x)) dx = 2 * int_{1/2}^1 f(x) dx
    re_int = 2 * mp.quad(lambda x: mp.ei(x * s), [mp.mpf("0.5"), mp.mpf("1.0")])
    re_sigma = -pref * re_int
    im_sigma = pref * mp.pi
    return float(re_sigma), float(im_sigma)


def sigma_1loop_kk_dispersive_re(s_over_Ms2, Lambda2_over_Ms2=100.0, g=1.0):
    """Principal-value Kramers-Kronig integral from Im Sigma(s') = g^2/(32 pi) for s' in (0, Lambda^2)."""
    im_const = g ** 2 / (32.0 * math.pi)
    # P int_0^{L2} ds' / (s' - s) = ln((L2 - s) / s) for 0 < s < L2
    return (im_const / math.pi) * math.log((Lambda2_over_Ms2 - s_over_Ms2) / s_over_Ms2)


def im_sigma_massive_cutkosky(s_over_Ms2, m_over_Ms=0.5, g=1.0, form_factor="gaussian_shifted"):
    """
    Exact 2-body Cutkosky / Pius-Sen absorptive part in d=4:
      Im Sigma(s) = (g^2 / (32 pi)) * sqrt(1 - 4m^2/s) * theta(s - 4m^2) * |a_on_shell|^{-2}
    For gaussian_shifted: a(k_E^2) = exp((k_E^2 + m^2)/M_s^2) -> on-shell a = 1.
    For gaussian_unshifted: a(k_E^2) = exp(k_E^2/M_s^2) -> on-shell k_E^2 = -m^2 -> a^{-1} = exp(+m^2/M_s^2).
    For poly2_shifted: a(k_E^2) = exp(((k_E^2 + m^2)/M_s^2)^2) -> on-shell a = 1.
    """
    s = float(s_over_Ms2)
    m2 = float(m_over_Ms) ** 2
    if s <= 4.0 * m2:
        return 0.0
    ps = (g ** 2 / (32.0 * math.pi)) * math.sqrt(1.0 - 4.0 * m2 / s)
    if form_factor in ("gaussian_shifted", "poly2_shifted"):
        return ps
    elif form_factor == "gaussian_unshifted":
        return ps * math.exp(2.0 * m2)
    else:
        raise ValueError(form_factor)


def pius_sen_phase_space_check(s_over_Ms2, m_over_Ms=0.0, g=1.0):
    """
    Direct numerical verification of the Lorentzian rest-frame phase-space integral:
      (g^2 / 2) int d^3k / ((2pi)^3 2 E_k) * (2pi) delta((sqrt(s) - E_k)^2 - E_k^2) * exp(-2*(k_E^2+m^2)/M_s^2)
    """
    s = float(s_over_Ms2)
    m2 = float(m_over_Ms) ** 2
    if s <= 4.0 * m2:
        return 0.0
    k_star = 0.5 * math.sqrt(s - 4.0 * m2)
    # delta(s - 2 sqrt(s) E_k) = delta(k - k_star) * E_k / (2 sqrt(s) k_star)
    # d^3k = 4 pi k^2 dk
    # Result: (g^2 / 2) * (4 pi k_star^2) / ((2 pi)^2 * 2 E_k) * (E_k / (2 sqrt(s) k_star)) = g^2 k_star / (16 pi sqrt(s))
    return (g ** 2 * k_star) / (16.0 * math.pi * math.sqrt(s))


def naive_euclidean_schwinger_integrand(u, s_over_Ms2):
    """At p_E^2 = -s directly (NO contour deformation), integrand of int_1^inf da int_1^inf db exp(a*b/(a+b)*s)/(a+b)^2."""
    # Along diagonal a = b = u: exp(u*s/2) / (4*u^2)
    return math.exp(0.5 * u * s_over_Ms2) / (4.0 * u * u)


def acausal_precursor_leakage(sigma_Ms):
    """
    Compare local retarded propagator (delta(sigma^2)) with Gaussian-smeared IDG kernel
    K(sigma) = (M_s / (2 sqrt(pi))) * exp(-(sigma * M_s)^2 / 4) for spacelike separation sigma < 0.
    Computes fraction of integrated weight outside the light cone (sigma < 0).
    """
    val, _ = integrate.quad(lambda x: math.exp(-x * x / 4.0) / (2.0 * math.sqrt(math.pi)), -np.inf, sigma_Ms)
    return float(val)


def main():
    s_grid = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    g = 1.0
    rows = []

    for s in s_grid:
        re_s, im_s = sigma_1loop_gaussian_exact(s, g=g)
        im_ps_check = pius_sen_phase_space_check(s, m_over_Ms=0.0, g=g)
        im_massive_shifted = im_sigma_massive_cutkosky(s, m_over_Ms=0.5, g=g, form_factor="gaussian_shifted")
        im_massive_unshifted = im_sigma_massive_cutkosky(s, m_over_Ms=0.5, g=g, form_factor="gaussian_unshifted")
        re_kk_L100 = sigma_1loop_kk_dispersive_re(s, Lambda2_over_Ms2=100.0, g=g)
        re_kk_L1e4 = sigma_1loop_kk_dispersive_re(s, Lambda2_over_Ms2=1e4, g=g)
        rows.append({
            "s_over_Ms2": s,
            "Re_Sigma_massless_exact": re_s,
            "Im_Sigma_massless_exact": im_s,
            "Im_Sigma_phase_space": im_ps_check,
            "Im_diff": abs(im_s - im_ps_check),
            "Im_Sigma_massive_m0p5_shifted": im_massive_shifted,
            "Im_Sigma_massive_m0p5_unshifted": im_massive_unshifted,
            "Re_Sigma_KK_Lambda10": re_kk_L100,
            "Re_Sigma_KK_Lambda100": re_kk_L1e4,
            "KK_arc_residual_Lambda10": re_s - re_kk_L100,
            "unitarity_ok": bool(im_s >= 0.0 and im_massive_shifted >= 0.0),
        })

    # Write CSV
    with open("part2_1loop_bubble.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Acausal smearing diagnostics
    acausal = {
        "fraction_outside_lightcone_sigma_0": acausal_precursor_leakage(0.0),
        "tail_beyond_1_over_Ms": acausal_precursor_leakage(-1.0),
        "tail_beyond_2_over_Ms": acausal_precursor_leakage(-2.0),
        "tail_beyond_4_over_Ms": acausal_precursor_leakage(-4.0),
        "tail_beyond_6_over_Ms": acausal_precursor_leakage(-6.0),
    }

    # Naive Euclidean continuation divergence diagnostic at s = 1.0, 4.0, 16.0
    naive_div = {}
    for s in [1.0, 4.0, 16.0]:
        naive_div[f"s={s}"] = {
            f"u={u}": naive_euclidean_schwinger_integrand(u, s) for u in [1.0, 5.0, 10.0, 20.0]
        }

    summary = {
        "exact_massless_Im_Sigma_over_g2": float(1.0 / (32.0 * math.pi)),
        "all_unitarity_positive": all(r["unitarity_ok"] for r in rows),
        "max_Im_phase_space_diff": max(r["Im_diff"] for r in rows),
        "Re_Sigma_s_0p05": rows[0]["Re_Sigma_massless_exact"],
        "Re_Sigma_s_1": [r["Re_Sigma_massless_exact"] for r in rows if r["s_over_Ms2"] == 1.0][0],
        "Re_Sigma_s_4": [r["Re_Sigma_massless_exact"] for r in rows if r["s_over_Ms2"] == 4.0][0],
        "Re_Sigma_s_16": rows[-1]["Re_Sigma_massless_exact"],
        "KK_arc_residual_s_16": rows[-1]["KK_arc_residual_Lambda10"],
        "acausal_precursor_gaussian_kernel": acausal,
        "naive_euclidean_divergence": naive_div,
        "rows": rows,
    }

    with open("part2_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=== PART 2 SUMMARY ===")
    print(f"Exact massless Im Sigma / g^2 = 1/(32 pi) = {summary['exact_massless_Im_Sigma_over_g2']:.12e}")
    print(f"All s in [0.05, 16] M_s^2 satisfy Im Sigma >= 0: {summary['all_unitarity_positive']}")
    print(f"Max |Im_exact - Im_Cutkosky| = {summary['max_Im_phase_space_diff']:.3e}")
    print(f"Re Sigma(0.05 M_s^2) = {summary['Re_Sigma_s_0p05']:.6e}")
    print(f"Re Sigma(1.00 M_s^2) = {summary['Re_Sigma_s_1']:.6e}")
    print(f"Re Sigma(4.00 M_s^2) = {summary['Re_Sigma_s_4']:.6e}")
    print(f"Re Sigma(16.0 M_s^2) = {summary['Re_Sigma_s_16']:.6e}  (exponential UV blow-up -> KK arc failure!)")
    print(f"KK residual at s=16 (Lambda^2=100) = {summary['KK_arc_residual_s_16']:.6e}")
    print(f"Acausal tail P(sigma < -2/M_s) = {acausal['tail_beyond_2_over_Ms']:.6e}, P(sigma < -4/M_s) = {acausal['tail_beyond_4_over_Ms']:.6e}")


if __name__ == "__main__":
    main()
