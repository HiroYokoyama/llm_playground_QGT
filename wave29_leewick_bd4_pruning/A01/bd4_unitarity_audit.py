import json
import numpy as np
from scipy import integrate, special, optimize

# Reuse exact BD4 definitions from bd4_form_factor.py
from bd4_form_factor import F4_complex, F4_timelike_upper, G_timelike_upper, ALPHA4, f4_kernel, TAU_MAX

# Verified high-precision pole & residue from bd4_form_factor.py
Z4 = -25.3840413101 + 3.7952248169j
R4 = -0.8953618606 + 3.2805225949j
M_LW = np.sqrt(-Z4)
M_LW_SQ = -Z4
S_PINCH = (2.0 * M_LW.real)**2        # real-axis pinch threshold of (+,-) cut
S_THRESH_ABS = 4.0 * abs(M_LW)**2     # 4 |M_LW|^2
G_INF = 1.0 / ALPHA4                  # sqrt(6)/4 = 0.6123724357


def rho_cont(s):
    """Exact continuum spectral density rho(s) = -(1/pi) Im G(-s + i0^+) = -(1/pi) Im F_4 / |F_4|^2."""
    f = F4_timelike_upper(s, n_quad=600)
    return -(1.0 / np.pi) * f.imag / (f.real**2 + f.imag**2)


def kallen(s, a, b):
    return (s - a - b)**2 - 4.0 * a * b


def bubble_1loop_im_exact_complex(s, m1_sq, m2_sq, r1, r2, eps=1e-9):
    """Compute exact 1-loop scalar bubble imaginary part for arbitrary (possibly complex) masses:
    B(s) = (r1*r2 / (16 pi^2)) * int_0^1 dx ln(x m1^2 + (1-x) m2^2 - x(1-x) s - i eps)
    Returns 2 * Im B(s) in units where a single (0,0) cut gives +1/(8 pi).
    Note: for standard real m1, m2 >= 0 and real r1, r2,
      2 Im B(s) = -(r1*r2 / (8 pi)) * sqrt(kallen(s, m1^2, m2^2)) / s * theta(s - (m1+m2)^2)
      wait: ln(-A - i0) = ln A - i pi => Im ln = -pi => 2 Im B = 2 * (1/(16 pi^2)) * (-pi) * int_{x-}^{x+} dx
      With standard amplitude convention M = i * Sigma (T = -i(S-1)), optical theorem says:
      2 Im M(s) = +(r1*r2 / (8 pi)) * sqrt(kallen)/s > 0 for positive-norm r1*r2 > 0!
    We use the optical-theorem positive-norm sign convention:
      Delta_cut(s) = +(r1*r2 / (8 pi^2)) * Im [ -int_0^1 dx ln(x m1^2 + (1-x) m2^2 - x(1-x) s - i eps) ] * 2
    """
    # Use high-resolution Gauss-Legendre in x in [0, 1]
    # Better: evaluate the exact analytic antiderivative of ln(a x^2 + b x + c)
    # where a = s, b = m1^2 - m2^2 - s, c = m2^2 - i eps
    a = complex(s)
    b = complex(m1_sq - m2_sq - s)
    c = complex(m2_sq - 1j * eps)
    # Discriminant
    disc = b*b - 4.0*a*c
    sqd = np.sqrt(disc)
    # Roots x1, x2 of a x^2 + b x + c = 0
    # Use exact numerical integral with adaptive subdivision near real roots if any
    # Actually 2000-point trapezoidal/Gauss-Legendre on the smooth complex log is super accurate
    # when eps is small? Better: exact antiderivative!
    # int_0^1 ln(a(x-x1)(x-x2)) dx = ln(a) + [(1-x1)ln(1-x1) + x1 ln(-x1) - 1] + [(1-x2)ln(1-x2) + x2 ln(-x2) - 1]
    # To avoid branch-cut jumps of ln(a) + ln(x-x1) + ln(x-x2), integrate numerically with scipy.integrate.quad
    def ig_im(x):
        arg = x * m1_sq + (1.0 - x) * m2_sq - x * (1.0 - x) * s - 1j * eps
        return -np.angle(arg)  # -Im ln(arg)
    # For real m1,m2 use exact formula to avoid eps dependence
    if abs(m1_sq.imag) < 1e-14 and abs(m2_sq.imag) < 1e-14 and m1_sq.real >= 0 and m2_sq.real >= 0:
        m1 = np.sqrt(m1_sq.real)
        m2 = np.sqrt(m2_sq.real)
        if s <= (m1 + m2)**2:
            return 0.0
        return (r1 * r2 / (8.0 * np.pi) * np.sqrt(kallen(s, m1_sq.real, m2_sq.real)) / s).real
    val, _ = integrate.quad(ig_im, 0.0, 1.0, limit=200, epsabs=1e-10, epsrel=1e-10)
    return (r1 * r2 / (8.0 * np.pi**2)) * val


def main():
    # 1. Sample rho_cont(s) on a dense logarithmic+linear grid up to S_MAX = 300
    s_dense = np.unique(np.concatenate([
        np.geomspace(1e-4, 1.0, 40),
        np.linspace(1.0, 60.0, 240),
        np.linspace(60.0, 150.0, 180),
        np.linspace(150.0, 300.0, 100),
    ]))
    rho_vals = np.array([rho_cont(s) for s in s_dense])

    # Find exact zeros of rho_cont(s)
    zeros = []
    for i in range(len(s_dense) - 1):
        if rho_vals[i] * rho_vals[i + 1] < 0:
            z0 = optimize.brentq(rho_cont, s_dense[i], s_dense[i + 1], xtol=1e-8)
            zeros.append(float(z0))
    print("=== Continuum Spectral Density rho_cont(s) = -(1/pi) Im G(-s+i0^+) ===")
    print(f"rho_cont(1e-4) = {rho_vals[0]:.6f} (theory sqrt(6)/(2*pi) = {np.sqrt(6)/(2*np.pi):.6f})")
    print(f"rho_cont(1.0)  = {rho_cont(1.0):.6f}")
    print(f"rho_cont(15.0) = {rho_cont(15.0):.6f} (negative!)")
    print(f"rho_cont(25.4) = {rho_cont(25.4):.6f}")
    print(f"rho_cont(102.7)= {rho_cont(102.7):.6f}")
    print(f"min rho_cont   = {np.min(rho_vals):.6f} at s = {s_dense[np.argmin(rho_vals)]:.4f}")
    print(f"max rho_cont   = {np.max(rho_vals):.6f} at s = {s_dense[np.argmax(rho_vals)]:.4f}")
    print(f"Sign-change zeros on (0, 300]: {[round(z, 5) for z in zeros]}")

    # Integrated weight and dispersion relation verification
    I_rho = np.trapezoid(rho_vals, s_dense)
    I_rho_abs = np.trapezoid(np.abs(rho_vals), s_dense)
    I_rho_neg = np.trapezoid(np.minimum(rho_vals, 0.0), s_dense)
    print(f"\nIntegrated spectral weights on [0, 300]:")
    print(f"  Res(0) = +1.0")
    print(f"  R_4 + conj(R_4) = 2 Re(R_4) = {2*R4.real:.8f}")
    print(f"  int_0^300 rho_cont(s) ds    = {I_rho:.8f}")
    print(f"  int_0^300 |rho_cont(s)| ds  = {I_rho_abs:.8f}")
    print(f"  int_0^300 min(rho,0) ds     = {I_rho_neg:.8f} ({100*abs(I_rho_neg)/I_rho_abs:.2f}% negative-norm weight)")
    print(f"  SUM: 1 + 2 Re(R_4) + I_rho  = {1.0 + 2*R4.real + I_rho:.8f}")

    # 2. Verify exact Källén-Lehmann + LW dispersion relation at spacelike z > 0
    print("\n=== Dispersion Relation Check: G(z) vs (1/z + LW + int rho/(z+s) + G_inf) ===")
    disp_checks = []
    for z in [0.5, 2.0, 10.0, 50.0, 100.0]:
        G_exact = (-1.0 / F4_complex(z, n_quad=512)).real
        G_0 = 1.0 / z
        G_lw = (R4 / (z - Z4) + np.conj(R4) / (z - np.conj(Z4))).real
        G_cut = np.trapezoid(rho_vals / (z + s_dense), s_dense)
        G_disp = G_0 + G_lw + G_cut + G_INF
        rel_err = abs(G_exact - G_disp) / abs(G_exact)
        print(f"  z={z:5.1f}: exact={G_exact:.8f}, disp={G_disp:.8f}, diff={G_exact-G_disp:+.3e}, rel_err={rel_err:.3e}  [G_0={G_0:.4f}, G_lw={G_lw:+.4f}, G_cut={G_cut:+.4f}, G_inf={G_INF:.4f}]")
        disp_checks.append({
            "z": z, "G_exact": G_exact, "G_disp": G_disp, "rel_err": rel_err,
            "G_0": G_0, "G_lw": G_lw, "G_cut": G_cut, "G_inf": G_INF
        })

    # Also test WITH the pole z_4 vs WITHOUT the pole z_4 (pure naive cut) to verify z_4 IS on the physical sheet!
    G_exact_10 = (-1.0 / F4_complex(10.0, n_quad=512)).real
    G_no_lw_10 = 1.0 / 10.0 + np.trapezoid(rho_vals / (10.0 + s_dense), s_dense) + G_INF
    print(f"  Proof LW pair is on physical sheet (z=10): with LW err = {abs(G_exact_10 - (G_no_lw_10 + (R4/(10-Z4)+np.conj(R4)/(10-np.conj(Z4))).real)):.3e}, without LW err = {abs(G_exact_10 - G_no_lw_10):.3e}")

    # 3. Exact 1-loop bubble optical theorem audit across s = 0.5 .. 200
    # Use a clean interpolation of rho_cont(s) on [0, 200] for fast 2D phase-space convolution
    s_eval = np.array([0.5, 2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0, 80.0, 100.0, 102.1, 102.7, 110.0, 125.0, 150.0, 180.0, 200.0])
    # Fine grid for continuum convolution
    s_grid = np.linspace(0.0, 200.0, 401)
    rho_grid = np.interp(s_grid, s_dense, rho_vals)
    # Exact value at s=0
    rho_grid[0] = np.sqrt(6) / (2.0 * np.pi)
    ds = s_grid[1] - s_grid[0]

    print("\n=== 1-Loop Bubble Optical Theorem Audit (units: lambda^2 / (8*pi)) ===")
    print(f"Thresholds: s_pinch=(2 Re M_LW)^2 = {S_PINCH:.4f},  4|M_LW|^2 = {S_THRESH_ABS:.4f}")
    norm = 8.0 * np.pi  # so pure (0,0) cut = 1.0000
    rows = []
    header = f"{'s':>6} | {'(0,0)':>7} | {'(0,c)':>8} | {'(c,c)':>8} | {'Fakeon/CLOP':>11} | {'(0,+-)':>9} | {'(++,--)':>9} | {'(+,-)':>9} | {'Feynman tot':>11}"
    print(header)
    print("-" * len(header))

    for s in s_eval:
        c00 = 1.0
        # (0, c) cut: 2 * int_0^s ds' rho(s') * (1 - s'/s)
        mask = s_grid <= s
        sg = s_grid[mask]
        rg = rho_grid[mask]
        c0c = 2.0 * np.trapezoid(rg * (1.0 - sg / s), sg)

        # (c, c) cut: int_0^s ds1 rho(s1) int_0^{(sqrt(s)-sqrt(s1))^2} ds2 rho(s2) sqrt(lambda)/s
        # Vectorized inner integral on a moderate subgrid for speed and accuracy
        n_sub = min(len(sg), 101)
        s_sub = np.linspace(0.0, s, n_sub)
        r_sub = np.interp(s_sub, s_dense, rho_vals)
        r_sub[0] = np.sqrt(6) / (2.0 * np.pi)
        S1, S2 = np.meshgrid(s_sub, s_sub, indexing='ij')
        valid = (np.sqrt(S1) + np.sqrt(S2)) < np.sqrt(s)
        lam = np.where(valid, kallen(s, S1, S2), 0.0)
        integrand_2d = np.where(valid, np.outer(r_sub, r_sub) * np.sqrt(np.maximum(lam, 0.0)) / s, 0.0)
        # Trapezoid rule in 2D
        ccc = np.trapezoid(np.trapezoid(integrand_2d, s_sub, axis=1), s_sub)

        # Under Anselmi-Piva fakeon / CLOP projection (removing complex LW pair from asymptotic cuts):
        # The remaining cut is (0,0) + (0,c) + (c,c)
        fakeon_tot = c00 + c0c + ccc

        # Standard Feynman contour includes (0,+-), (++,--), (+,-) directly!
        c0p = bubble_1loop_im_exact_complex(s, 0.0, M_LW_SQ, 1.0, R4) * norm
        c0m = bubble_1loop_im_exact_complex(s, 0.0, np.conj(M_LW_SQ), 1.0, np.conj(R4)) * norm
        c0pm = (c0p + c0m).real

        cpp = bubble_1loop_im_exact_complex(s, M_LW_SQ, M_LW_SQ, R4, R4) * norm
        cmm = bubble_1loop_im_exact_complex(s, np.conj(M_LW_SQ), np.conj(M_LW_SQ), np.conj(R4), np.conj(R4)) * norm
        cppmm = (cpp + cmm).real

        cpm = 2.0 * bubble_1loop_im_exact_complex(s, M_LW_SQ, np.conj(M_LW_SQ), R4, np.conj(R4)).real * norm

        feyn_tot = fakeon_tot + c0pm + cppmm + cpm

        print(f"{s:6.1f} | {c00:7.4f} | {c0c:+8.4f} | {ccc:+8.4f} | {fakeon_tot:+11.4f} | {c0pm:+9.4f} | {cppmm:+9.4f} | {cpm:+9.4f} | {feyn_tot:+11.4f}")
        rows.append({
            "s": float(s), "c00": float(c00), "c0c": float(c0c), "ccc": float(ccc),
            "fakeon_clop_total": float(fakeon_tot),
            "c0pm": float(c0pm), "cppmm": float(cppmm), "cpm": float(cpm),
            "feynman_total": float(feyn_tot),
            "pos_norm_00_only": 1.0,
        })

    # Save CSV and JSON
    import csv
    with open("bd4_spectral_density.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["s", "rho_cont"])
        for s_v, r_v in zip(s_dense, rho_vals):
            w.writerow([f"{s_v:.8e}", f"{r_v:.8e}"])

    with open("bd4_unitarity_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "z4": {"re": float(Z4.real), "im": float(Z4.imag)},
        "R4": {"re": float(R4.real), "im": float(R4.imag)},
        "M_LW": {"re": float(M_LW.real), "im": float(M_LW.imag)},
        "s_pinch": float(S_PINCH),
        "s_thresh_4MLW2": float(S_THRESH_ABS),
        "G_inf": float(G_INF),
        "rho_cont_0": float(np.sqrt(6)/(2*np.pi)),
        "rho_sign_change_zeros": zeros,
        "I_rho_0_300": float(I_rho),
        "I_rho_abs_0_300": float(I_rho_abs),
        "I_rho_neg_0_300": float(I_rho_neg),
        "sum_rule_0_300": float(1.0 + 2*R4.real + I_rho),
        "dispersion_checks": disp_checks,
        "unitarity_rows": rows,
    }
    with open("bd4_unitarity_audit.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved bd4_spectral_density.csv, bd4_unitarity_audit.csv, bd4_unitarity_audit.json")


if __name__ == "__main__":
    main()
