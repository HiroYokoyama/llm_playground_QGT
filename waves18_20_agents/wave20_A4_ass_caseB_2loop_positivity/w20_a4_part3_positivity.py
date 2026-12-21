#!/usr/bin/env python3
"""
Wave 20 Agent 4 - Part 3:
2->2 graviton-scalar forward scattering amplitude dispersion relation under
on-shell Anselmi-Piva (AP) fakeon projection, and EFT positivity bounds
(Adams et al. 2006; Bellazzini et al. 2020; Caron-Huot & Van Duong 2020)
for the EXACT discrete M=6 ASS propagator G_6(z) = -1 / F_6(z).

Pure local Python (numpy/scipy/mpmath). No network calls.
"""

import numpy as np
from scipy import special
import mpmath as mp

C4 = (24.0 / np.pi) ** 0.25


def exact_ir_coeffs_case_b():
    """Exact 50-digit IR expansion of F_B(z) = -z + c_2 z^2 + c_3 z^3 + O(z^4 ln z)."""
    mp.mp.dps = 50
    b0 = mp.mpf(40) / mp.sqrt(6)
    b = [b0 * x for x in [1, -20, 85, -146, 112, -32]]

    def coeff_zm(m):
        c = 3 * (mp.sqrt(mp.mpf(6) / mp.pi) / 2) ** m / (mp.factorial(m) * mp.factorial(m + 1))
        s = sum(
            b[n] * mp.gamma(n + 1 + mp.mpf(m) / 2) / mp.factorial(n) * mp.digamma(n + 1 + mp.mpf(m) / 2)
            for n in range(6)
        )
        return c * s

    c2 = float(coeff_zm(2))
    c3 = float(coeff_zm(3))
    alpha_0 = c2
    alpha_1 = c2 ** 2 + c3
    return alpha_0, alpha_1


def analyze_positivity(npz_path, exact_alpha=None):
    d = np.load(npz_path)
    name = str(d["name"])
    a = float(d["a"])
    w = d["w"]
    t_g = d["t_grid"]
    poles = list(zip(d["pole_z"], d["pole_r"]))
    uv_G = -1.0 / a

    # Clean high-accuracy spectral quadrature (avoiding tiny-s float64 Y_1 cancellation)
    breaks = [
        1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0,
        40.0, 50.0, 65.0, 80.0, 95.0, 120.0, 160.0, 220.0, 320.0, 500.0, 1000.0, 2500.0,
    ]
    xg, wg = np.polynomial.legendre.leggauss(64)
    s_nodes, ds_w = [], []
    for s0, s1 in zip(breaks[:-1], breaks[1:]):
        la, lb = np.log(s0), np.log(s1)
        ln_s = 0.5 * (lb - la) * xg + 0.5 * (lb + la)
        s_seg = np.exp(ln_s)
        s_nodes.append(s_seg)
        ds_w.append(s_seg * 0.5 * (lb - la) * wg)
    s_nodes = np.concatenate(s_nodes)
    ds_w = np.concatenate(ds_w)

    F_re = np.empty_like(s_nodes)
    F_im = np.empty_like(s_nodes)
    for i in range(0, len(s_nodes), 400):
        sc = s_nodes[i : i + 400]
        x = C4 * np.sqrt(sc)[:, None] * t_g[None, :]
        F_re[i : i + 400] = a + ((np.pi / (2.0 * x)) * special.y1(x)) @ w
        F_im[i : i + 400] = ((np.pi / (2.0 * x)) * special.j1(x)) @ w
    rho = -(1.0 / np.pi) * F_im / (F_re ** 2 + F_im ** 2)

    # Exact decomposition of alpha_0 = G_reg(0) = -1/a + sum_p 2*Re(-R_p/z_p) + int rho(s)/s ds
    a0_uv = uv_G
    a0_poles = [2.0 * (-r / z).real for z, r in poles]
    a0_cut = float(np.dot(ds_w, rho / s_nodes))
    a0_sum = a0_uv + sum(a0_poles) + a0_cut

    # Forward crossing-symmetric amplitude: M(s, 0)/g^2 = s^2 [G(-s) + G(s)]
    # c_2 = (1/2) d^2/ds^2 M(s,0)/g^2 |_{s=0} = 2 * alpha_0
    c2_uv = 2.0 * a0_uv
    c2_poles = 2.0 * sum(a0_poles)
    c2_cut = 2.0 * a0_cut
    c2_total = 2.0 * a0_sum

    # AP-projected finite-s absorptive part on real s > 0:
    # Im M_AP(s, 0) / g^2 = pi * s^2 * rho_cut(s)  (fakeon poles projected out!)
    # Check positivity intervals of rho_cut(s) on s in [0.001, 500]
    mask_check = (s_nodes >= 1e-2) & (s_nodes <= 300.0)
    sc = s_nodes[mask_check]
    rc = rho[mask_check]
    signs = np.sign(rc)
    crossings = []
    for i in range(len(sc) - 1):
        if signs[i] * signs[i + 1] < 0:
            # Linear interpolation of zero crossing
            s_zero = sc[i] - rc[i] * (sc[i + 1] - sc[i]) / (rc[i + 1] - rc[i])
            crossings.append(s_zero)

    # Weight of s^2 * rho_cut(s) (which enters the c_2 dispersion integral as rho(s)/s!)
    I_c2_pos = 2.0 * float(np.dot(ds_w, np.maximum(rho, 0.0) / s_nodes))
    I_c2_neg = 2.0 * float(np.dot(ds_w, np.minimum(rho, 0.0) / s_nodes))
    c2_cut_neg_frac = (-I_c2_neg) / (I_c2_pos - I_c2_neg) if (I_c2_pos - I_c2_neg) > 0 else 0.0

    # Also compute exact Euclidean finite-difference alpha_1 if not analytically provided
    if exact_alpha is not None:
        a0_ex, a1_ex = exact_alpha
    else:
        a0_ex = a0_sum
        # Compute alpha_1 from G_reg(z) = G(z) - 1/z at tiny z via Richardson
        def G_reg(z):
            x = C4 * np.sqrt(z) * t_g
            F = a + np.dot(w, special.kv(1, x) / x)
            return -1.0 / F - 1.0 / z
        z1, z2 = 0.01, 0.02
        # G_reg(z) = a0 + a1*z + O(z^2 ln z)
        a1_ex = (G_reg(z2) - G_reg(z1)) / (z2 - z1)

    M2 = abs(poles[0][0]) if poles else np.nan
    # Single-channel (s-channel only) forward amplitude M_s(s)/g^2 = s^2 G(-s) = -s + alpha_0 s^2 - alpha_1 s^3 + ...
    # So c_2^(s) = alpha_0, c_3^(s) = -alpha_1
    c2_s = a0_ex
    c3_s = -a1_ex
    ratio_c3_c2 = (c3_s * M2) / c2_s if c2_s != 0 else np.nan

    print("=" * 84)
    print(f"2->2 FORWARD POSITIVITY & AP FAKEON DISPERSION: {name}")
    print(f"  UV plateau -1/a = {uv_G:.12f},  Lightest fakeon pole |z_1*| = {M2:.6f}")
    print("\n  [1] Exact decomposition of c_2 = (1/2) d^2/ds^2 [s^2(G(-s)+G(s))]_{s=0} = 2*alpha_0:")
    print(f"      Contact / UV term   (2/|a|)            = {c2_uv:+.12f}")
    for i, ap_i in enumerate(a0_poles, 1):
        print(f"      Fakeon pair {i}       (4*Re[-R_{i}/z_{i}])  = {2.0*ap_i:+.12f}")
    print(f"      Branch cut integral (2*int rho/s ds)   = {c2_cut:+.12f}")
    print(f"      Total c_2 (spectral sum)               = {c2_total:+.12f}")
    if exact_alpha is not None:
        print(f"      Total c_2 (exact 50-digit IR = 2*a_0)  = {2.0*a0_ex:+.12f}  (diff = {c2_total-2.0*a0_ex:+.2e})")
    print(f"      Adams et al. (2006) c_2 > 0 check      : {'PASS' if c2_total > 0 else 'FAIL'} (c_2 = {c2_total:+.6f})")

    print("\n  [2] AP-projected absorptive positivity: Im M_AP(s,0)/g^2 = pi*s^2*rho_cut(s):")
    print(f"      Branch-cut c_2^+ = {I_c2_pos:+.8f},  c_2^- = {I_c2_neg:+.8f}")
    print(f"      Negative-weight share in c_2 cut integral = {100.0 * c2_cut_neg_frac:.3f}%")
    print(f"      rho_cut(s) zero crossings in [0.01, 300]  = {[round(x, 4) for x in crossings]}")
    if len(crossings) > 0:
        print(f"      Strict pointwise optical positivity (rho_cut >= 0 for all s>0): FAIL (sign flips!)")
    else:
        print(f"      Strict pointwise optical positivity: PASS")

    print("\n  [3] Single-channel EFT positivity / Bellazzini-Caron-Huot-Van Duong c_3 bounds:")
    print(f"      alpha_0 (IR) = {a0_ex:+.12f},  alpha_1 (IR) = {a1_ex:+.12f}")
    print(f"      c_2^(s) = +alpha_0  = {c2_s:+.12f}")
    print(f"      c_3^(s) = -alpha_1  = {c3_s:+.12f}")
    print(f"      M^2 = |z_1*| = {M2:.6f}  ->  dimensionless ratio (c_3^(s) * M^2) / c_2^(s) = {ratio_c3_c2:+.6f}")
    in_bch = (-1.0 <= ratio_c3_c2 <= 2.0)
    in_unit = (0.0 <= ratio_c3_c2 <= 1.0)
    print(f"      Check -c_2/M^2 <= c_3 <= 2*c_2/M^2 (Bellazzini/CHVD): {'PASS' if in_bch else 'FAIL'}")
    print(f"      Check  0       <= c_3 <=   c_2/M^2 (1-ch positive)  : {'PASS' if in_unit else 'FAIL'}")

    # Check dispersive vs direct fakeon contribution to c_2^(AP):
    # Note: In full crossing-symmetric M(s,0)/g^2 = s^2(G(-s)+G(s)),
    # if one DROPS the fakeon poles AND contact term (pure cut dispersion), c_2^cut = 2*int rho/s ds!
    print(f"\n  [4] Pure-cut dispersive c_2^cut = {c2_cut:+.12f}  -> {'PASS' if c2_cut > 0 else 'FAIL'} (c_2^cut > 0)")
    print(f"      Contact + fakeons = c_2 - c_2^cut = {c2_uv + c2_poles:+.12f}")


def main():
    print("WAVE 20 AGENT 4 - PART 3: 2->2 FORWARD POSITIVITY & AP FAKEON DISPERSION")
    exact_b = exact_ir_coeffs_case_b()
    analyze_positivity("w20_a4_g6_exact.npz", exact_alpha=exact_b)
    analyze_positivity("w20_a4_g6_caseA_exact.npz", exact_alpha=None)
    analyze_positivity("w20_a4_bdg4_exact.npz", exact_alpha=None)


if __name__ == "__main__":
    main()
