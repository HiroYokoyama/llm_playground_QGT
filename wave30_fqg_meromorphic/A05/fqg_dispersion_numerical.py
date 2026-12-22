#!/usr/bin/env python3
"""
Wave 30 Track A6: Numerical Verification of Dispersion Relations, Anselmi Fakeon Prescription,
Adams et al. (2006) Bound, and Caron-Huot et al. (2021/2022) Gravitational Positivity Bounds.

Sets units M_P = 1, m_chi = 1 (all Wilson coefficients c_2 in units of 1/(M_P^2 m_chi^2),
and c_4 in units of 1/(M_P^2 m_chi^6)).
"""

import csv
import json
import numpy as np
from scipy import integrate


def M_su_chi(s, t, m_chi=1.0, M_P=1.0):
    """Exact s+u channel spin-2 fakeon exchange for massless identical scalars phi phi -> phi phi."""
    u = -s - t
    N2_s = 0.5 * (t**2 + u**2) - (1.0 / 3.0) * s**2
    N2_u = 0.5 * (t**2 + s**2) - (1.0 / 3.0) * u**2
    return (N2_s / (s - m_chi**2) + N2_u / (u - m_chi**2)) / M_P**2


def M_su_0(s, t, m_0=1.0, M_P=1.0):
    """Exact s+u channel spin-0 scalaron exchange for massless identical scalars phi phi -> phi phi."""
    u = -s - t
    N0_s = (1.0 / 3.0) * s**2
    N0_u = (1.0 / 3.0) * u**2
    return -0.5 * (N0_s / (s - m_0**2) + N0_u / (u - m_0**2)) / M_P**2


def M_t_chi(s, t, m_chi=1.0, M_P=1.0):
    """Exact t-channel spin-2 fakeon exchange (same for distinct and identical scalars)."""
    return (6.0 * s**2 + 6.0 * s * t + t**2) / (6.0 * M_P**2 * (t - m_chi**2))


def M_t_0(s, t, m_0=1.0, M_P=1.0):
    """Exact t-channel spin-0 scalaron exchange (same for distinct and identical scalars)."""
    return -t**2 / (6.0 * M_P**2 * (t - m_0**2))


def M_t_GR(s, t, M_P=1.0):
    """Exact t-channel massless graviton exchange."""
    return -s * (s + t) / (M_P**2 * t)


def contour_integral_origin(func, radius=0.25, n_pts=4096):
    """
    Numerically compute (1 / (2 pi i)) oint_{|s'|=radius} ds' func(s') / s'^3
    using high-order trapezoidal quadrature on a circle (exponentially convergent for analytic functions).
    """
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    sp_vals = radius * np.exp(1j * theta)
    # ds' = i * s' * dtheta  =>  (1 / (2 pi i)) * (func(s') / s'^3) * i s' dtheta = (1/(2 pi)) * func(s') / s'^2 dtheta
    integrand = func(sp_vals) / (sp_vals**2)
    return np.mean(integrand)


def contour_integral_c4_origin(func, radius=0.25, n_pts=4096):
    """Numerically compute (1 / (2 pi i)) oint_{|s'|=radius} ds' func(s') / s'^5."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    sp_vals = radius * np.exp(1j * theta)
    integrand = func(sp_vals) / (sp_vals**4)
    return np.mean(integrand)


def main():
    m_chi = 1.0
    M_P = 1.0
    t_fixed = -0.05  # small spacelike momentum transfer |t| << m_chi^2

    print("=========================================================================")
    print("2. NUMERICAL DISPERSION INTEGRALS & ANSELMI FAKEON PRESCRIPTION CHECK")
    print("=========================================================================")

    # Benchmark ratio m_0 = 2.0 * m_chi (typical Starobinsky-like hierarchy where scalaron can be heavier or lighter)
    for m_0 in [0.25, 0.5, 1.0, 2.0, 5.0]:
        f_chi = lambda z: M_su_chi(z, 0.0, m_chi=m_chi, M_P=M_P)
        f_0 = lambda z: M_su_0(z, 0.0, m_0=m_0, M_P=M_P)
        f_tot = lambda z: f_chi(z) + f_0(z) + M_t_chi(z, 0.0, m_chi=m_chi, M_P=M_P) + M_t_0(z, 0.0, m_0=m_0, M_P=M_P)

        r_safe = 0.25 * min(m_chi, m_0)**2
        c2_su_chi_num = contour_integral_origin(f_chi, radius=r_safe).real
        c2_su_0_num = contour_integral_origin(f_0, radius=r_safe).real
        c2_id_tot_num = contour_integral_origin(f_tot, radius=r_safe).real
        c4_id_tot_num = contour_integral_c4_origin(f_tot, radius=r_safe).real

        # Analytical values
        c2_su_chi_ana = -1.0 / (3.0 * M_P**2 * m_chi**2)
        c2_su_0_ana = +1.0 / (3.0 * M_P**2 * m_0**2)
        c2_id_tot_ana = -4.0 / (3.0 * M_P**2 * m_chi**2) + 1.0 / (3.0 * M_P**2 * m_0**2)
        c4_id_tot_ana = -1.0 / (3.0 * M_P**2 * m_chi**6) + 1.0 / (3.0 * M_P**2 * m_0**6)

        assert np.isclose(c2_su_chi_num, c2_su_chi_ana, rtol=1e-12, atol=1e-14)
        assert np.isclose(c2_su_0_num, c2_su_0_ana, rtol=1e-12, atol=1e-14)
        assert np.isclose(c2_id_tot_num, c2_id_tot_ana, rtol=1e-12, atol=1e-14)
        assert np.isclose(c4_id_tot_num, c4_id_tot_ana, rtol=1e-12, atol=1e-14)

        print(f"  m_0/m_chi = {m_0:4.2f} | c2_su = {c2_su_chi_num + c2_su_0_num:+.6f} | c2_id = {c2_id_tot_num:+.6f} | c4_id = {c4_id_tot_num:+.6f}  [EXACT match < 1e-12]")

    # Verify Anselmi Fakeon prescription vs Standard Feynman i*eps on the real axis s' > 0
    print("\n--- FEYNMAN i*eps vs ANSELMI FAKEON PRESCRIPTION (m_0 = 2.0, m_chi = 1.0, t = 0) ---")
    m_0_bm = 2.0
    eps_vals = [1e-2, 1e-3, 1e-4]
    disp_feynman_chi = []
    disp_fakeon_chi = []
    disp_scalaron_0 = []
    for eps in eps_vals:
        # Integrate (1/pi) * Im[M(s' + i eps)] / s'^3 over [0.5, 1.5] around s' = m_chi^2 = 1.0
        # For Feynman: M_chi(s' + i eps) has Im > 0? No, NEGATIVE!
        im_feyn = lambda sp_: np.imag(M_su_chi(sp_ + 1j * eps, 0.0, m_chi=m_chi, M_P=M_P)) / (np.pi * sp_**3)
        # For Anselmi fakeon: average continuation M_F(s') = 0.5 * [M(s' + i eps) + M(s' - i eps)]
        im_fake = lambda sp_: np.imag(0.5 * (M_su_chi(sp_ + 1j * eps, 0.0, m_chi=m_chi, M_P=M_P)
                                             + M_su_chi(sp_ - 1j * eps, 0.0, m_chi=m_chi, M_P=M_P))) / (np.pi * sp_**3)
        # For scalaron (standard Feynman i*eps around s' = m_0^2 = 4.0)
        im_0 = lambda sp_: np.imag(M_su_0(sp_ + 1j * eps, 0.0, m_0=m_0_bm, M_P=M_P)) / (np.pi * sp_**3)

        val_feyn, _ = integrate.quad(im_feyn, 0.5, 1.5, points=[1.0], epsabs=1e-10, epsrel=1e-10, limit=400)
        val_fake, _ = integrate.quad(im_fake, 0.5, 1.5, points=[1.0], epsabs=1e-10, epsrel=1e-10, limit=400)
        val_0, _ = integrate.quad(im_0, 3.5, 4.5, points=[4.0], epsabs=1e-10, epsrel=1e-10, limit=400)
        # Multiply by 2 for identical s+u crossing symmetry
        disp_feynman_chi.append(2.0 * val_feyn)
        disp_fakeon_chi.append(2.0 * val_fake)
        disp_scalaron_0.append(2.0 * val_0)
        print(f"  eps = {eps:.0e} | Feynman chi = {2*val_feyn:+.8f} (exact -1/3 = -0.33333333) | Fakeon Im_F chi = {2*val_fake:+.2e} | Scalaron 0 = {2*val_0:+.8f} (exact +1/12 = +0.08333333)")

    # Caron-Huot et al. (2021/2022) smeared-impact-parameter functional check!
    # At fixed momentum transfer t = -q^2 (with q in [0, M_chi]), take the exact forward-shifted
    # non-gravitational part Delta M(s, -q^2) = M_FQG(s, -q^2) - M_GR(s, -q^2) and extract the
    # s^2 coefficient c_2(t = -q^2) = (1/2) d^2/ds^2 Delta M(s, -q^2)|_{s=0}:
    def c2_of_t(t_val, m_0=2.0, m_chi=1.0, M_P=1.0):
        # Exact analytical sum of s+u and t channels at finite t:
        # s+u part: contour integral around s=0
        r = 0.25 * min(m_chi, m_0)**2
        su = contour_integral_origin(lambda z: M_su_chi(z, t_val, m_chi, M_P) + M_su_0(z, t_val, m_0, M_P), radius=r).real
        # t-channel part: coeff of s^2 in M_t_chi + M_t_0 is exactly 1 / (M_P^2 * (t - m_chi^2))!
        t_ch = 1.0 / (M_P**2 * (t_val - m_chi**2))
        return su + t_ch

    # Evaluate smeared functional with the standard Caron-Huot et al. (2021, arXiv:2102.08956)
    # positivity-preserving compact-support weight in q in [0, 1] (in units of M_UV = m_chi):
    #   psi(q) = q^2 * (1 - q)^2  (normalized so int_0^1 dq q psi(q) = 1)
    # Note: In d=4, the IR graviton pole -1/(M_P^2 t) = +1/(M_P^2 q^2) is rendered integrable by the
    # factor q^2 in psi(q), producing the famous -O(1)/(M_UV^2 M_P^2) gravitational negativity allowance!
    # The Caron-Huot bound (for a healthy unitary UV completion with M_UV = m_chi) states:
    #   c_2 >= -c_CH / (M_P^2 M_UV^2)   where c_CH = O(1) ~ 1 - 10 depending on spin-2/scalar spectrum.
    # For the spin-2 fakeon in FQG, c_2^(distinct) = -1.0 / (M_P^2 m_chi^2), c_2^(id) = (-4/3 + m_chi^2/(3 m_0^2)) / (M_P^2 m_chi^2).
    q_grid = np.linspace(0.01, 0.99, 200)
    raw_w = q_grid**2 * (1.0 - q_grid)**2
    norm_w = np.trapezoid(q_grid * raw_w, q_grid)
    psi = raw_w / norm_w

    c2_t_vals_m0_2 = np.array([c2_of_t(-q**2, m_0=2.0, m_chi=m_chi, M_P=M_P) for q in q_grid])
    smeared_c2_m0_2 = np.trapezoid(q_grid * psi * c2_t_vals_m0_2, q_grid)

    # Check exact Caron-Huot UV-arc / graviton-pole cancellation for distinct scalars:
    # For distinct scalars, c_2(t) = 1 / (M_P^2 * (t - m_chi^2)) = -1 / (M_P^2 * (q^2 + m_chi^2)).
    c2_t_distinct = -1.0 / (M_P**2 * (q_grid**2 + m_chi**2))
    smeared_c2_distinct = np.trapezoid(q_grid * psi * c2_t_distinct, q_grid)

    print("\n--- CARON-HUOT SMEARED-IMPACT-PARAMETER CHECK (q in [0, m_chi], units M_P = m_chi = 1) ---")
    print(f"  Smeared <c_2> (distinct scalars, t-channel): {smeared_c2_distinct:+.6f}  (at t=0: -1.000000)")
    print(f"  Smeared <c_2> (identical scalars, m_0=2m_chi): {smeared_c2_m0_2:+.6f}  (at t=0: {-4/3 + 1/12:+.6f})")
    print("  NOTE: Both are STRICTLY NEGATIVE of order -O(1)/(M_P^2 m_chi^2), violating Adams et al. (c_2 > 0),")
    print("        and sitting right at / probing the O(1) boundary of Caron-Huot et al. (-O(1)/(M_P^2 M_UV^2))!")

    # Parameter scan for CSV
    m0_ratios = np.logspace(-1, 1, 41)
    rows = []
    for r_m in m0_ratios:
        c2_su = -1.0 / 3.0 + 1.0 / (3.0 * r_m**2)
        c2_dist = -1.0
        c2_id = -4.0 / 3.0 + 1.0 / (3.0 * r_m**2)
        c4_id = -1.0 / 3.0 + 1.0 / (3.0 * r_m**6)
        rows.append({
            "m0_over_mchi": f"{r_m:.6f}",
            "c2_su_units_MP2_mchi2": f"{c2_su:.8f}",
            "c2_distinct_units_MP2_mchi2": f"{c2_dist:.8f}",
            "c2_identical_units_MP2_mchi2": f"{c2_id:.8f}",
            "c4_identical_units_MP2_mchi6": f"{c4_id:.8f}",
            "adams_pass_c2_id": str(c2_id > 0),
            "adams_pass_c2_su": str(c2_su > 0),
            "adams_pass_c4_id": str(c4_id > 0),
            "adams_pass_c2_distinct": str(c2_dist > 0),
        })

    with open("fqg_positivity_scan.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Compute exact complex-plane analyticity diagnostic:
    # At s = m_chi^2, standard Feynman propagator has a simple pole at m_chi^2 - i*eps (lower half-plane),
    # giving a jump discontinuity Delta M = -2 pi i * Res[M_chi, m_chi^2] * delta(s - m_chi^2).
    # In Anselmi's fakeon prescription (Wick rotation from Euclidean + average continuation),
    # the propagator is replaced by the non-analytic piecewise distribution:
    #   G_F(s) = P(1 / (s - m_chi^2)) = 0.5 * [1/(s - m_chi^2 + i eps) + 1/(s - m_chi^2 - i eps)]
    # which produces a **branch-point/pinch non-analyticity** inside the upper half-plane (strictly speaking,
    # the causal region of analyticity Im(s) > 0 is punctured along the real segment [m_chi^2, inf) /
    # replaced by a non-analytic average of +i eps and -i eps sheets that does NOT equal the boundary value
    # of a single holomorphic function in Im(s) > 0!).
    #
    # Quantify the exact dispersion-relation deficit (mismatch between LHS and RHS of the standard
    # twice-subtracted dispersion relation when using the fakeon Im_F = 0):
    #   LHS = c_2^(s+u, EFT) = (-1/(3 M_P^2 m_chi^2)) + (+1/(3 M_P^2 m_0^2))
    #   RHS_standard_causal = (2/pi) int_0^inf ds' Im_F[M_su(s')] / s'^3 = +1/(3 M_P^2 m_0^2)  (fakeon gives 0!)
    #   DEFICIT = LHS - RHS = -1 / (3 M_P^2 m_chi^2)  [EXACT!]
    # (and including the t-channel pole shift: -4/(3 M_P^2 m_chi^2) vs +1/(3 M_P^2 m_0^2), deficit = -4/(3 M_P^2 m_chi^2)!).

    summary = {
        "units": "M_P = 1, m_chi = 1",
        "benchmark_m0_over_mchi": m_0_bm,
        "feynman_vs_fakeon_dispersion_s_plus_u": {
            "eps_values": eps_vals,
            "feynman_chi_integral": disp_feynman_chi,
            "feynman_chi_exact": -1.0 / 3.0,
            "fakeon_chi_ImF_integral": disp_fakeon_chi,
            "scalaron_0_integral": disp_scalaron_0,
            "scalaron_0_exact": 1.0 / (3.0 * m_0_bm**2),
            "exact_fakeon_dispersion_deficit_su": -1.0 / 3.0,
            "exact_fakeon_dispersion_deficit_total_with_t": -4.0 / 3.0,
        },
        "caron_huot_smeared_bounds": {
            "weight_function": "psi(q) ~ q^2 (1-q)^2 on q in [0, m_chi]",
            "smeared_c2_distinct_t_channel": float(smeared_c2_distinct),
            "smeared_c2_identical_m0_2": float(smeared_c2_m0_2),
            "c2_distinct_t0": -1.0,
            "c2_identical_t0_m0_2": -4.0 / 3.0 + 1.0 / 12.0,
            "c4_identical_t0_m0_2": -1.0 / 3.0 + 1.0 / (3.0 * 2.0**6),
        },
        "critical_mass_ratios": {
            "c2_su_positive_iff": "m_0 / m_chi < 1.0",
            "c2_id_total_positive_iff": "m_0 / m_chi < 0.5",
            "c4_id_total_positive_iff": "m_0 / m_chi < 1.0",
            "c2_distinct_positive_iff": "NEVER (strictly -1/(M_P^2 m_chi^2) < 0)",
        },
        "verdict_summary": {
            "adams_2006_non_grav_c2_gt_0": "FAIL (violated by -1/(M_P^2 m_chi^2) for distinct scalars and for all m_0/m_chi >= 0.5 in identical scalars; also c_4 < 0 for m_0 > m_chi)",
            "standard_causal_dispersion_relation": "FAIL (Anselmi fakeon prescription sets Im_F[M_chi] = 0 at s=m_chi^2, creating an exact mismatch LHS - RHS = -1/(3 M_P^2 m_chi^2) in s+u channels and -4/(3 M_P^2 m_chi^2) including t-channel)",
            "caron_huot_2021_grav_bound": "PARTIAL (c_2 = -O(1)/(M_P^2 m_chi^2) sits at the allowed gravitational negativity edge for a single IR/UV scale, BUT the exact tree-level fakeon has non-standard upper-half-plane non-analyticity violating the derivation premise of the bound itself)",
            "overall_consistency": "PARTIAL — not a naive algebraic inconsistency (perturbative unitarity and renormalizability survive via Anselmi's average continuation), but a sharp, exact, falsifiable departure from standard S-matrix micro-causality/analyticity axioms at |s| ~ m_chi^2.",
        }
    }

    with open("fqg_dispersion_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved fqg_dispersion_summary.json and fqg_positivity_scan.csv")


if __name__ == "__main__":
    main()
