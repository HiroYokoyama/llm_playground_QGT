import json
import csv
import numpy as np
from scipy import integrate, special
from bd4_form_factor import F4_complex, F4_timelike_upper, ALPHA4

Z4 = -25.3840413101 + 3.7952248169j
R4 = -0.8953618606 + 3.2805225949j
M_LW = np.sqrt(-Z4)        # 5.0522386540 - 0.3755983314j (Re > 0, Im < 0)
M_LW_BAR = np.conj(M_LW)   # 5.0522386540 + 0.3755983314j (Re > 0, Im > 0)
M_LW_SQ = -Z4
S_PINCH = (2.0 * M_LW.real)**2
G_INF = 1.0 / ALPHA4


def kallen(s, a, b):
    return (s - a - b)**2 - 4.0 * a * b


def G_acausal_analytic(t, r):
    """Exact analytic precursor outside lightcone (|t| < r, spacelike s_E = sqrt(r^2 - t^2) > 0)
    from the two Lee-Wick poles in the upper half omega-plane under the non-runaway LW contour.
    For a real propagator G(z) = -1/F_4(z) with G(z) = R_4/(z - z_4) + conj(R_4)/(z - conj(z_4)) + ...,
    for t < 0, closing the omega-contour in UHP picks up omega_1 = sqrt(q^2 + M_LW_BAR^2) (from conj(z_4))
    and omega_2 = -sqrt(q^2 + M_LW^2) (from z_4).
    Note: for r > |t|, the exact spacelike 4D Euclidean/Minkowski Green's function of a single
    massive pole 1/(k^2 + m^2) is G_m(s_E) = (m / (4 pi^2 s_E)) * K_1(m * s_E).
    With the LW contour removing runaways, the precursor for t < 0 (and by analyticity t < r) is:
    G_precursor(t, r) = 2 * Re [ R_4 * (M_LW / (4 pi^2 s_E)) * K_1(M_LW * s_E) ]
    Wait: we verify the factor (1x vs 2x and sign) numerically by direct 2D integration at r=0 and r=2!
    """
    s_E = np.sqrt(r*r - t*t)
    # Single-pole Euclidean Green's function G_E(s_E; m) = m/(4 pi^2 s_E) * K_1(m s_E)
    # Under LW contour: G_LW(t, r) = G_E(s_E) for t < 0 (and in general spacelike t^2 < r^2)
    val = R4 * (M_LW / (4.0 * np.pi**2 * s_E)) * special.kv(1, M_LW * s_E)
    return 2.0 * val.real


def G_ret_bd4_numerical(t, r, eps=1e-3, w_max=60.0):
    """Compute the full retarded Green's function G_ret(t, r) at fixed (t, r) via:
    G_ret(t, r) = (1/(2 pi^2 r)) * int_0^inf dq q sin(q r) * I_omega(t, q)
    Wait: for the pure causal contour, G_ret(t, r) = 0 for t < r.
    For the Lee-Wick non-runaway contour, the difference between the LW contour and the
    causal retarded contour is purely the residue of the two UHP LW poles!
    To verify this directly, we compute the 1D omega-integral at fixed q (and r=0 limit)
    for BOTH:
      (1) Causal retarded contour (omega + i*gamma, gamma = 0.6 > |Im M_LW| = 0.3756)
      (2) LW non-runaway contour (straight real axis omega + i*0^+, which lies BELOW omega_{+,U}
          and ABOVE omega_{+,L} at q > 0? Wait: omega_{+,U} has Im > 0, omega_{-,U} has Im > 0,
          so the real axis runs BELOW both UHP poles and ABOVE both LHP poles!)
    """
    pass


def I_omega_q(t, q, gamma, w_max=80.0, n_w=4000):
    """Compute int_{-w_max}^{w_max} (dw / 2pi) e^{-i (w + i gamma) t} * (G(-(w+i gamma)^2 + q^2) - G_INF).
    Subtracting G_INF removes the delta^4(x) contact term at (t, r) = (0, 0).
    """
    w = np.linspace(-w_max, w_max, n_w)
    dw = w[1] - w[0]
    wc = w + 1j * gamma
    z = -wc**2 + q**2
    g_vals = np.array([-1.0 / F4_complex(zi, n_quad=128) - G_INF for zi in z])
    integrand = np.exp(-1j * wc * t) * g_vals
    return (np.trapezoid(integrand, w) / (2.0 * np.pi))


def I_omega_q_lw_poles_only(t, q):
    """Exact residue at the two UHP LW poles (for t < 0) of G_LW(z) = R4/(z-z4) + conj(R4)/(z-conj(z4))."""
    # z = -w^2 + q^2; z = z4 => w^2 = q^2 - z4 = q^2 + M_LW^2
    # Since M_LW = 5.0522 - 0.3756i, sqrt(q^2 + M_LW^2) has Re > 0, Im < 0.
    # So the pole of R4/(z-z4) in the UHP is w_1 = -sqrt(q^2 + M_LW^2).
    # For conj(z4), w_2 = +sqrt(q^2 + M_LW_BAR^2) is in the UHP.
    # Residue of R4/(-w^2 + q^2 - z4) at w_1 is R4 / (-2 w_1).
    # Closing in UHP (counterclockwise) gives +2*pi*i * sum(Res) / (2*pi) = i * sum(Res).
    w1 = -np.sqrt(q**2 + M_LW**2)
    w2 = +np.sqrt(q**2 + M_LW_BAR**2)
    res1 = (R4 / (-2.0 * w1)) * np.exp(-1j * w1 * t)
    res2 = (np.conj(R4) / (-2.0 * w2)) * np.exp(-1j * w2 * t)
    return (1j * (res1 + res2)).real


def main():
    print("=== 1. Direct Verification: Causal Retarded Contour vs LW Real-Axis Contour at q = 1.0 ===")
    q_test = 1.0
    print(f"At q={q_test}: UHP pole w1 = {-np.sqrt(q_test**2 + M_LW**2):.6f}, w2 = {np.sqrt(q_test**2 + M_LW_BAR**2):.6f}")
    print(f"{'t':>6} | {'Causal (g=0.6)':>14} | {'LW real (g=0.05)':>16} | {'Diff (LW-Caus)':>14} | {'Exact UHP Res':>14}")
    print("-" * 76)
    contour_rows = []
    for t in [-4.0, -2.0, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 2.0, 4.0]:
        ic = I_omega_q(t, q_test, gamma=0.6, w_max=60.0, n_w=2400).real
        ilw = I_omega_q(t, q_test, gamma=0.05, w_max=60.0, n_w=2400).real
        diff = ilw - ic
        ures = I_omega_q_lw_poles_only(t, q_test) if t < 0 else -I_omega_q_lw_poles_only(-t, q_test)
        # Note: for t > 0, the difference (LW - Causal) = - (residue of the two UHP poles) since Causal encloses them in LHP and LW does NOT!
        # Wait: exact relation is I_LW - I_causal = -i * (res1 + res2) for t > 0!
        if t < 0:
            exact_diff = I_omega_q_lw_poles_only(t, q_test)
        else:
            w1 = -np.sqrt(q_test**2 + M_LW**2)
            w2 = +np.sqrt(q_test**2 + M_LW_BAR**2)
            res1 = (R4 / (-2.0 * w1)) * np.exp(-1j * w1 * t)
            res2 = (np.conj(R4) / (-2.0 * w2)) * np.exp(-1j * w2 * t)
            exact_diff = (-1j * (res1 + res2)).real
        print(f"{t:6.2f} | {ic:+14.6e} | {ilw:+16.6e} | {diff:+14.6e} | {exact_diff:+14.6e}")
        contour_rows.append({"t": t, "causal_g06": float(ic), "lw_g005": float(ilw), "diff": float(diff), "exact_uhp_res": float(exact_diff)})

    # 2. Exact Position-Space Acausal Precursor G_acausal(t, r) outside the lightcone (t < r)
    # Using exact 4D spacelike Hankel transform (which matches the exact Bessel K_1 formula):
    # G_precursor(s_E) = (1/(2 pi^2)) * Re[ R_4 * M_LW * K_1(M_LW * s_E) / s_E ]
    # Check against direct 1D q-integral of I_omega_q_lw_poles_only(t, q) at r=0.5, t=-0.5,-1.0,-2.0!
    print("\n=== 2. Position-Space Acausal Precursor G_acausal(t, r) Outside Lightcone (t < r) ===")
    print(f"Decay length (spacelike / precursor):  Delta_t_acausal = 1 / Re(M_LW) = {1.0/M_LW.real:.6f} ell_s")
    print(f"Decay length (timelike / LW lifetime): Delta_t_decay   = 1 / |Im(M_LW)| = {1.0/abs(M_LW.imag):.6f} ell_s")
    print(f"Oscillation period (acausal):          T_osc_acausal   = 2*pi/|Im(M_LW)| = {2*np.pi/abs(M_LW.imag):.6f} ell_s")

    # Cross-check exact formula vs direct 1D Hankel integral of UHP pole residues
    q_grid = np.linspace(1e-4, 60.0, 2000)
    print(f"\nCross-check exact Bessel K_1 vs direct q-integral of UHP LW poles:")
    for (t, r) in [(-0.5, 0.5), (-1.0, 0.5), (-2.0, 0.5), (-0.5, 1.5), (-1.0, 2.0)]:
        s_E = np.sqrt(r*r - t*t) if r > abs(t) else np.nan
        # Direct q-integral
        if t < 0:
            iw_q = np.array([I_omega_q_lw_poles_only(t, q) for q in q_grid])
            g_num = np.trapezoid(q_grid * np.sin(q_grid * r) * iw_q, q_grid) / (2.0 * np.pi**2 * r)
            # Analytic K_1 formula (exact for all spacelike intervals!)
            if not np.isnan(s_E):
                g_ana = G_acausal_analytic(t, r)
                print(f"  (t={t:+4.1f}, r={r:3.1f}) s_E={s_E:.4f}: num={g_num:+.6e}, K1_ana={g_ana:+.6e}, ratio={g_num/g_ana:.4f}")
            else:
                print(f"  (t={t:+4.1f}, r={r:3.1f}) [timelike t<0]: num={g_num:+.6e}")

    # 3. Tabulate exact precursor profile along r = 2.0 for t < r (and along t = 0 for r > 0)
    print("\n=== 3. Exact Acausal Precursor Profile Along r = 2.0 (s_E = sqrt(r^2 - t^2)) ===")
    precursor_rows = []
    r0 = 2.0
    for s_E in [0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]:
        val = (2.0 * (R4 * (M_LW / (4.0 * np.pi**2 * s_E)) * special.kv(1, M_LW * s_E)).real)
        # Also compare to the pure massless retarded propagator G_0 = delta(t - r) / (4 pi r) scale
        # and the spacelike Yukawa/Coulomb propagator G_0_E = 1 / (4 pi^2 s_E^2)
        g0_e = 1.0 / (4.0 * np.pi**2 * s_E**2)
        ratio = abs(val) / g0_e
        print(f"  s_E={s_E:4.2f} ell_s: G_acausal = {val:+.6e}, |G_acausal|/G_0E = {ratio:.6e}, env ~ e^(-Re(M_LW)*s_E) = {np.exp(-M_LW.real*s_E):.4e}")
        precursor_rows.append({
            "s_E": float(s_E), "G_acausal": float(val), "G_0E": float(g0_e),
            "abs_ratio_to_G0E": float(ratio), "exp_envelope": float(np.exp(-M_LW.real * s_E))
        })

    # 4. Also fix and compute the EXACT Lee-Wick (+,-) 1-loop pinch cut discontinuity for s > s_pinch
    print("\n=== 4. Exact Lee-Wick (+,-) Pinch Cut Discontinuity (Feynman vs CLOP/Fakeon) ===")
    pinch_rows = []
    for s in [100.0, 102.0, 102.1005, 102.6648, 110.0, 125.0, 150.0, 200.0, 300.0]:
        if s > S_PINCH:
            lam = kallen(s, M_LW_SQ, np.conj(M_LW_SQ)).real
            # 2 * |R_4|^2 * sqrt(lam) / s (in units of lambda^2 / (8 pi))
            c_pm_feyn = 2.0 * (abs(R4)**2) * np.sqrt(lam) / s
        else:
            c_pm_feyn = 0.0
        # Under Anselmi-Piva fakeon / CLOP average continuation: strictly 0!
        c_pm_clop = 0.0
        print(f"  s={s:8.4f}: (+,-)_Feynman = {c_pm_feyn:+9.4f},  (+,-)_CLOP/Fakeon = {c_pm_clop:+6.4f}")
        pinch_rows.append({"s": float(s), "cpm_feynman": float(c_pm_feyn), "cpm_clop_fakeon": float(c_pm_clop)})

    # 5. Summary JSON & CSV
    out = {
        "M_LW_ell_s": {"re": float(M_LW.real), "im": float(M_LW.imag)},
        "Delta_t_acausal_ell_s": float(1.0 / M_LW.real),
        "Delta_t_decay_timelike_ell_s": float(1.0 / abs(M_LW.imag)),
        "T_osc_acausal_ell_s": float(2.0 * np.pi / abs(M_LW.imag)),
        "S_PINCH": float(S_PINCH),
        "abs_R4_sq": float(abs(R4)**2),
        "contour_comparison_q1": contour_rows,
        "precursor_profile": precursor_rows,
        "lw_pinch_cut": pinch_rows,
    }
    with open("bd4_retarded_greens_summary.json", "w") as f:
        json.dump(out, f, indent=2)

    with open("bd4_precursor_profile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(precursor_rows[0].keys()))
        w.writeheader()
        w.writerows(precursor_rows)

    print("\nSaved bd4_retarded_greens_summary.json and bd4_precursor_profile.csv")


if __name__ == "__main__":
    main()
