#!/usr/bin/env python3
"""
Wave 12 Agent 2: Spin-2 Graviton 1-Loop Self-Energy & Non-Perturbative Eikonal CEMZ Causality Audit
For Form A n=2 Lee-Wick gravity:
    D(s) = 1 / [s * (1 - alpha * (s/k_UV^2) + (s/k_UV^2)^2)],   0 < alpha < 2
"""

import numpy as np
from scipy import integrate, special
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# PART 0: PROPAGATOR & POLE / RESIDUE VERIFICATION
# ==============================================================================

def lw_poles_and_residues(alpha):
    """
    Dimensionless poles u_pm = s_pm / k_UV^2 and residues R_pm for:
        D(u) = 1 / [u (1 - alpha*u + u^2)] = 1/u + R_+/(u - u_+) + R_-/(u - u_-)
    """
    disc = np.sqrt(4.0 - alpha**2)
    u_plus = 0.5 * (alpha + 1j * disc)
    u_minus = 0.5 * (alpha - 1j * disc)
    R_plus = 1.0 / (u_plus * (u_plus - u_minus))
    R_minus = 1.0 / (u_minus * (u_minus - u_plus))
    theta = np.arccos(alpha / 2.0)
    return u_plus, u_minus, R_plus, R_minus, theta

def D_inv(u, alpha):
    """Dimensionless inverse propagator D^-1(u) / k_UV^2."""
    return u * (1.0 - alpha * u + u**2)

def D_prop(u, alpha):
    """Dimensionless propagator k_UV^2 * D(u)."""
    return 1.0 / D_inv(u, alpha)

# ==============================================================================
# PART 1: EXACT 1-LOOP SCALAR BUBBLE & SPIN-2 TT SELF-ENERGY UNDER AP
# ==============================================================================

def B0_feynman(u, m1_sq, m2_sq, mu_sq=1.0, eps=1e-12):
    """
    Exact finite part of 1-loop scalar bubble in d=4 (MS-bar):
        B0_fin(u; m1^2, m2^2) = - int_0^1 dx ln((Delta(x) - i*eps) / mu^2)
    where Delta(x) = x*m1^2 + (1-x)*m2^2 - x*(1-x)*u.
    Convention: For m1=m2=0, u > 0:
        B0_fin(u; 0, 0) = 2 - ln(|u|/mu^2) + i*pi*theta(u)
    So Im B0_fin(u; 0, 0) = +pi * theta(u) >= 0 (matches optical theorem Im Pi >= 0).
    """
    # Use high-precision Gauss-Legendre / adaptive quadrature for general complex masses
    def integrand_real(x):
        delta = x * m1_sq + (1.0 - x) * m2_sq - x * (1.0 - x) * u - 1j * eps
        return -np.log(delta / mu_sq).real

    def integrand_imag(x):
        delta = x * m1_sq + (1.0 - x) * m2_sq - x * (1.0 - x) * u - 1j * eps
        return -np.log(delta / mu_sq).imag

    # For massless-massless exact analytical form
    if abs(m1_sq) == 0.0 and abs(m2_sq) == 0.0:
        if u > 0:
            return (2.0 - np.log(u / mu_sq)) + 1j * np.pi
        elif u < 0:
            return (2.0 - np.log(-u / mu_sq)) + 0j
        else:
            return np.nan + 0j

    re_val, _ = integrate.quad(integrand_real, 0.0, 1.0, epsabs=1e-10, epsrel=1e-9, limit=200)
    im_val, _ = integrate.quad(integrand_imag, 0.0, 1.0, epsabs=1e-10, epsrel=1e-9, limit=200)
    return re_val + 1j * im_val

def B0_AP_pinch(u, u_plus, u_minus, mu_sq=1.0, eps=1e-10):
    """
    Anselmi-Piva (AP) fakeon prescription for the Lee-Wick pinch bubble B_AP(u; u_+, u_-):
    Average of the +i*eps and -i*eps continuations (strictly removes the fakeon imaginary part
    while keeping the real dispersive part):
        B_AP(u) = 0.5 * [B_F(u; u_+, u_-; +eps) + B_F(u; u_+, u_-; -eps)]
    Notice that for complex conjugate poles u_+ = u_-^*, Delta(x) and Delta(1-x) are conjugates,
    so Re[B_F(u; u_+, u_-)] is finite away from u = u_pinch = (2 + alpha), and Im[B_AP] = 0 identically.
    """
    b_plus = B0_feynman(u, u_plus, u_minus, mu_sq=mu_sq, eps=+eps)
    b_minus = B0_feynman(u, u_plus, u_minus, mu_sq=mu_sq, eps=-eps)
    return 0.5 * (b_plus + b_minus)

def compute_Pi_TT(u, alpha, k_over_Mpl, c_TT=1.0, mu_sq=1.0, prescription='AP'):
    """
    Dimensionless spin-2 transverse-traceless (TT) 1-loop self-energy:
        Pi_TT(u) / k_UV^2 = [c_TT / (16*pi^2)] * (k_UV / M_Pl)^2 * u^2 * Sum_{i,j} R_i R_j B_{i,j}(u)
    """
    u_plus, u_minus, R_plus, R_minus, _ = lw_poles_and_residues(alpha)
    prefactor = (c_TT / (16.0 * np.pi**2)) * (k_over_Mpl**2) * (u**2)

    # (0, 0): physical massless graviton-graviton loop (ALWAYS Feynman i*eps)
    B_00 = B0_feynman(u, 0.0, 0.0, mu_sq=mu_sq)

    # (0, +) + (+, 0) and (0, -) + (-, 0): mixed loops (symmetry factor 2!)
    B_0p = B0_feynman(u, 0.0, u_plus, mu_sq=mu_sq)
    B_0m = B0_feynman(u, 0.0, u_minus, mu_sq=mu_sq)
    term_0pm = 2.0 * (R_plus * B_0p + R_minus * B_0m)  # strictly real because conjugate pair

    # (+, +) and (-, -): same-sign LW loops
    B_pp = B0_feynman(u, u_plus, u_plus, mu_sq=mu_sq)
    B_mm = B0_feynman(u, u_minus, u_minus, mu_sq=mu_sq)
    term_ppmm = (R_plus**2) * B_pp + (R_minus**2) * B_mm  # strictly real

    # (+, -) and (-, +): LW pinch bubble (2 * |R_+|^2 * B(u; u_+, u_-))
    if prescription == 'AP':
        B_pm = B0_AP_pinch(u, u_plus, u_minus, mu_sq=mu_sq)
    elif prescription == 'Feynman':
        B_pm = B0_feynman(u, u_plus, u_minus, mu_sq=mu_sq)
    else:
        raise ValueError("prescription must be 'AP' or 'Feynman'")

    term_pm = 2.0 * (abs(R_plus)**2) * B_pm
    if prescription == 'AP':
        # AP fakeon prescription also guarantees real part only for all fakeon-containing cuts
        term_0pm = term_0pm.real + 0j
        term_ppmm = term_ppmm.real + 0j
        term_pm = term_pm.real + 0j

    total_sum = B_00 + term_0pm + term_ppmm + term_pm
    pi_val = prefactor * total_sum
    return pi_val, B_00, term_0pm, term_ppmm, term_pm

def run_part1():
    print("=" * 95)
    print("PART 1: SPIN-2 TT GRAVITON 1-LOOP SELF-ENERGY & PERTURBATIVITY AUDIT (AP FAKEON)")
    print("=" * 95)

    alphas = [0.5, 1.0, 1.5, 1.8, 1.978014]
    ratios_k = [1e-4, 1e-2, 0.1, 0.5, 1.0]

    # 1A. Verify pole/residue identities & mu-independence
    print("\n[1A] Pole, Residue & UV-Cancellation Verification:")
    print(f"{'alpha':>10} | {'u_+':>22} | {'|R_+|^2':>10} | {'|sum R_i|':>10} | {'u_pinch':>10} | {'|D^-1(1)|':>10} | {'mu-dep err':>10}")
    print("-" * 95)
    for alpha in alphas:
        u_p, u_m, R_p, R_m, theta = lw_poles_and_residues(alpha)
        sum_R = abs(1.0 + R_p + R_m)
        R_sq = abs(R_p)**2
        u_pinch = 2.0 + alpha
        dinv_1 = abs(D_inv(1.0, alpha))
        # Check mu-independence at u = 1.5
        pi_mu1, *_ = compute_Pi_TT(1.5, alpha, 0.1, c_TT=1.0, mu_sq=1.0)
        pi_mu10, *_ = compute_Pi_TT(1.5, alpha, 0.1, c_TT=1.0, mu_sq=10.0)
        mu_err = abs(pi_mu1 - pi_mu10)
        print(f"{alpha:10.6f} | {u_p.real:.4f}+{u_p.imag:.4f}i | {R_sq:10.4f} | {sum_R:10.2e} | {u_pinch:10.4f} | {dinv_1:10.6f} | {mu_err:10.2e}")

    # 1B. Optical Theorem check Im Pi_TT(u) >= 0 across u in [0.1, 10]
    print("\n[1B] Optical Theorem Check (Im Pi_TT(u) >= 0 under AP vs Naive Feynman):")
    u_grid = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 3.978014, 4.5, 6.0, 10.0]
    for alpha in [1.0, 1.8, 1.978014]:
        ap_min_im = np.inf
        f_min_im = np.inf
        for u in u_grid:
            pi_ap, *_ = compute_Pi_TT(u, alpha, 0.1, c_TT=1.0, prescription='AP')
            pi_f, *_ = compute_Pi_TT(u, alpha, 0.1, c_TT=1.0, prescription='Feynman')
            ap_min_im = min(ap_min_im, pi_ap.imag)
            f_min_im = min(f_min_im, pi_f.imag)
        print(f"  alpha={alpha:.6f}: min Im(Pi_TT^AP) = {ap_min_im:+.3e} [{'PASS' if ap_min_im >= 0 else 'FAIL'}] | "
              f"min Im(Pi_TT^Feyn) = {f_min_im:+.3e} | Im(B_00(1))/16pi^2 = {np.pi/(16*np.pi**2):.5f}")

    # 1C. Full Perturbativity Table: |Pi_TT(u) / D^-1(u)| at u = 1 (k_UV^2) and u = u_pinch = 2+alpha
    # Baseline c_TT = 1.0
    print("\n[1C] Perturbativity Ratio P(u) = |Pi_TT(u) / D^-1(u)| at u = 1 (s = k_UV^2), c_TT = 1.0:")
    header = f"{'alpha':>10} | " + " | ".join([f"k/M_Pl={r:<6}" for r in ratios_k])
    print(header)
    print("-" * len(header))
    for alpha in alphas:
        row_vals = []
        for r in ratios_k:
            pi_val, *_ = compute_Pi_TT(1.0, alpha, r, c_TT=1.0, prescription='AP')
            P = abs(pi_val / D_inv(1.0, alpha))
            flag = "!" if P >= 1.0 else " "
            row_vals.append(f"{P:11.3e}{flag}")
        print(f"{alpha:10.6f} | " + " | ".join(row_vals))

    print("\n[1D] Perturbativity Ratio P(u) = |Pi_TT(u) / D^-1(u)| at u = u_pinch = (2 + alpha), c_TT = 1.0:")
    print(header)
    print("-" * len(header))
    for alpha in alphas:
        u_pinch = 2.0 + alpha
        row_vals = []
        for r in ratios_k:
            pi_val, *_ = compute_Pi_TT(u_pinch, alpha, r, c_TT=1.0, prescription='AP')
            P = abs(pi_val / D_inv(u_pinch, alpha))
            flag = "!" if P >= 1.0 else " "
            row_vals.append(f"{P:11.3e}{flag}")
        print(f"{alpha:10.6f} | " + " | ".join(row_vals))

    # 1E. Breakdown of individual bubble contributions at alpha_BD = 1.978014 vs alpha = 1.0
    print("\n[1E] Component Breakdown of Sum_{i,j} R_i R_j B_{i,j}(u) at u = 1.0 and u = u_pinch:")
    print(f"{'alpha':>10} | {'u':>8} | {'B_00 (re)':>10} | {'0+pm (re)':>10} | {'pp+mm (re)':>10} | {'2|R+|^2 B_AP':>12} | {'|Total|':>10} | {'|D^-1(u)|':>10}")
    print("-" * 100)
    for alpha in [0.5, 1.0, 1.5, 1.8, 1.978014]:
        for u in [1.0, 2.0 + alpha]:
            pi_v, b00, t0pm, tppmm, tpm = compute_Pi_TT(u, alpha, 1.0, c_TT=1.0, prescription='AP')
            tot = b00 + t0pm + tppmm + tpm
            print(f"{alpha:10.6f} | {u:8.4f} | {b00.real:10.3f} | {t0pm.real:10.3f} | {tppmm.real:10.3f} | {tpm.real:12.3f} | {abs(tot):10.3f} | {abs(D_inv(u, alpha)):10.4f}")

    # 1F. Critical k_UV / M_Pl where P(u) = 1 (for c_TT = 1.0 and c_TT = 7/20 = 0.35)
    print("\n[1F] Maximum Perturbative Scale (k_UV / M_Pl)_max where max(P(1), P(u_pinch)) = 1:")
    print(f"{'alpha':>10} | {'(k_UV/M_Pl)_max (c=1)':>22} | {'(k_UV/M_Pl)_max (c=0.35)':>25} | {'Controlling Point':>20}")
    print("-" * 85)
    for alpha in alphas:
        pi1, *_ = compute_Pi_TT(1.0, alpha, 1.0, c_TT=1.0, prescription='AP')
        P1_unit = abs(pi1 / D_inv(1.0, alpha))
        up = 2.0 + alpha
        pip, *_ = compute_Pi_TT(up, alpha, 1.0, c_TT=1.0, prescription='AP')
        Pp_unit = abs(pip / D_inv(up, alpha))
        if P1_unit >= Pp_unit:
            ctrl = "s = k_UV^2"
            Pmax = P1_unit
        else:
            ctrl = "s = s_pinch"
            Pmax = Pp_unit
        kmax_1 = 1.0 / np.sqrt(Pmax)
        kmax_035 = 1.0 / np.sqrt(0.35 * Pmax)
        print(f"{alpha:10.6f} | {kmax_1:22.4f} | {kmax_035:25.4f} | {ctrl:>20}")

    # 1G. Fine scan around s = k_UV^2 for alpha_BD = 1.978014
    print("\n[1G] Fine Scan of P(u) for alpha_BD = 1.978014 at k_UV / M_Pl = 1.0, 0.5, 0.1, 0.01:")
    alpha_bd = 1.978014
    u_scan = [0.8, 0.95, 0.99, 1.0, 1.01, 1.05, 1.5, 2.5, 3.5, 3.9, 3.978014, 4.0, 4.1, 5.0]
    print(f"{'u=s/k_UV^2':>10} | {'|D^-1(u)|':>10} | {'P(k/M=1.0)':>12} | {'P(k/M=0.5)':>12} | {'P(k/M=0.1)':>12} | {'P(k/M=0.01)':>12}")
    print("-" * 80)
    for u in u_scan:
        dinv = abs(D_inv(u, alpha_bd))
        vals = [abs(compute_Pi_TT(u, alpha_bd, r, c_TT=1.0, prescription='AP')[0] / dinv) for r in [1.0, 0.5, 0.1, 0.01]]
        print(f"{u:10.4f} | {dinv:10.4f} | {vals[0]:12.3e} | {vals[1]:12.3e} | {vals[2]:12.3e} | {vals[3]:12.3e}")

# ==============================================================================
# PART 2: MULTI-EXCHANGE CEMZ SHOCKWAVE CAUSALITY AUDIT
# ==============================================================================

def eikonal_profile(x, alpha, x_IR=100.0):
    """
    Dimensionless Lee-Wick shockwave profile function f(x) where x = b * k_UV:
        f(x) = ln(x_IR / x) + 2 * Re[ R_+ * K_0(sqrt(u_+) * x) ]
    And the exact dimensionless spin-2 tidal/quadrupole function:
        T(x) = k_UV^-2 * [f''(b) - f'(b)/b] = 2/x^2 + 2 * Re[ R_+ * u_+ * K_2(sqrt(u_+) * x) ]
    Also radial derivative:
        f'(x) = -1/x - 2 * Re[ R_+ * sqrt(u_+) * K_1(sqrt(u_+) * x) ]
    """
    u_p, u_m, R_p, R_m, theta = lw_poles_and_residues(alpha)
    m_p = np.sqrt(u_p)  # e^{i*theta/2}, Re(m_p) > 0
    z = m_p * x

    f_val = np.log(x_IR / x) + 2.0 * np.real(R_p * special.kv(0, z))
    fp_val = -1.0 / x - 2.0 * np.real(R_p * m_p * special.kv(1, z))
    T_val = 2.0 / (x**2) + 2.0 * np.real(R_p * u_p * special.kv(2, z))
    return f_val, fp_val, T_val

def run_part2():
    print("\n" + "=" * 95)
    print("PART 2: MULTI-EXCHANGE CEMZ SHOCKWAVE CAUSALITY AUDIT (SPIN-2 TIDAL / QUADRUPOLE)")
    print("=" * 95)

    alphas = [0.5, 1.0, 1.5, 1.978014]
    x_IR = 100.0  # IR box/horizon cutoff b_IR * k_UV = 100 (standard logarithmic baseline)

    # 2A. Verify UV finiteness & cancellation as x -> 0
    print("\n[2A] Short-Distance (x = b*k_UV -> 0) Regularization Verification (alpha = 1.978014):")
    print(f"{'x=b*k_UV':>10} | {'f(x)':>12} | {'f_GR(x)':>12} | {'fp(x)':>12} | {'T_LW(x)':>14} | {'T_GR(x)=2/x^2':>14}")
    print("-" * 88)
    for x in [1e-3, 1e-2, 0.05, 0.1, 0.5]:
        f_v, fp_v, T_v = eikonal_profile(x, 1.978014, x_IR=x_IR)
        print(f"{x:10.4f} | {f_v:12.5f} | {np.log(x_IR/x):12.5f} | {fp_v:12.5f} | {T_v:14.6f} | {2.0/x**2:14.2f}")

    # 2B. Sample table of f(x), T(x), and polarized time delays Delta t^(+/-) / (4 G E_sw)
    # Using both lambda_2 = 1.0 (universal O(1) CEMZ) and lambda_2 = alpha (Form-A derivative coupling)
    x_table = [0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]

    for alpha in alphas:
        print(f"\n[2B] Spin-2 Eikonal & CEMZ Time Delay Profile for alpha = {alpha:.6f} (x_IR = {x_IR:.0f}):")
        print(f"{'x=b*k_UV':>8} | {'f(x)':>8} | {'T(x)':>9} | {'dt+ (l=1)':>9} | {'dt- (l=1)':>9} | {'dt- (l=a)':>9} | {'dt- (xIR=1e4)':>13}")
        print("-" * 82)
        for x in x_table:
            f_v, fp_v, T_v = eikonal_profile(x, alpha, x_IR=x_IR)
            f_v_ir, _, _ = eikonal_profile(x, alpha, x_IR=1e4)
            dt_p_1 = f_v + 1.0 * T_v
            dt_m_1 = f_v - 1.0 * T_v
            dt_m_a = f_v - alpha * T_v
            dt_m_ir = f_v_ir - 1.0 * T_v
            print(f"{x:8.2f} | {f_v:8.4f} | {T_v:9.4f} | {dt_p_1:9.4f} | {dt_m_1:9.4f} | {dt_m_a:9.4f} | {dt_m_ir:13.4f}")

    # 2C. Fine scan over x in [0.05, 10] to find global minimum of dt-(x) and crossover
    # Also test sensitivity to IR cutoff x_IR = 10, 100, 1e6, 1e13 (cosmological horizon H_inf^-1 * k_UV)
    x_fine = np.logspace(np.log10(0.05), np.log10(10.0), 2000)

    print("\n[2C] Global Minimum of Polarized Time Delay dt-(x) / (4 G E_sw) across x in [0.05, 10]:")
    print(f"{'alpha':>10} | {'min f(x)':>9} | {'max T(x) @ x':>16} | {'min dt-(l=1,IR=100)':>19} | {'min dt-(l=a,IR=100)':>19} | {'min dt-(l=1,IR=1e13)':>20}")
    print("-" * 108)
    for alpha in alphas:
        fs, fps, Ts = np.array([eikonal_profile(x, alpha, x_IR=100.0) for x in x_fine]).T
        idx_Tmax = np.argmax(np.abs(Ts))
        min_f = np.min(fs)
        min_dtm_1 = np.min(fs - 1.0 * Ts)
        min_dtm_a = np.min(fs - alpha * Ts)
        # With physical IR cutoff H_inf = 1e13, k_UV ~ 1e15 => x_IR ~ 100; or k_UV ~ 1e18 => x_IR ~ 1e5
        fs_big = fs - np.log(100.0) + np.log(1e13)
        min_dtm_big = np.min(fs_big - 1.0 * Ts)
        print(f"{alpha:10.6f} | {min_f:9.4f} | {Ts[idx_Tmax]:8.4f} @ {x_fine[idx_Tmax]:5.2f} | {min_dtm_1:19.4f} | {min_dtm_a:19.4f} | {min_dtm_big:20.4f}")

    # 2D. Check PURE Lee-Wick subtraction (delta_LW = f(x) - f_GR(x)) and pure oscillation
    print("\n[2D] Pure Lee-Wick Deflection Force f'(x) (Repulsive Core Sign Flip Check, f'(x) > 0 => Repulsive):")
    print(f"{'alpha':>10} | {'max fp(x) @ x':>18} | {'Repulsive?':>10} | {'max |T_LW - T_GR|':>18} | {'min T_LW(x) @ x':>18}")
    print("-" * 88)
    for alpha in alphas:
        fs, fps, Ts = np.array([eikonal_profile(x, alpha, x_IR=100.0) for x in x_fine]).T
        T_gr = 2.0 / (x_fine**2)
        idx_fp = np.argmax(fps)
        idx_Tmin = np.argmin(Ts)
        rep = "YES" if fps[idx_fp] > 0 else "NO"
        print(f"{alpha:10.6f} | {fps[idx_fp]:10.5f} @ {x_fine[idx_fp]:5.2f} | {rep:>10} | {np.max(np.abs(Ts - T_gr)):18.4f} | {Ts[idx_Tmin]:10.5f} @ {x_fine[idx_Tmin]:5.2f}")

    # 2E. Critical CEMZ Causality Bound on (k_UV / M_Pl) if negative polarization exists
    # Compare with local EFT (pure Einstein + lambda_2/k_UV^2 R^3 / Riem^2) where T_GR = 2/x^2 diverges as x -> 0!
    print("\n[2E] Comparison: Lee-Wick UV-Regulated CEMZ vs Local EFT (GR + lambda_2/k_UV^2 Tidal Term):")
    print("  In Local EFT, dt-(x) = ln(x_IR/x) - 2*lambda_2/x^2 -> -infinity as x -> 0 (ALWAYS violates causality!).")
    print("  In Form A n=2 Lee-Wick, max T(x) is FINITE and O(1)! Check exact bound for x_IR = 100 and x_IR = 10:")
    print(f"{'alpha':>10} | {'x_IR=10: min dt-':>16} | {'x_IR=10: E*dt-<-1 at G*s>':>25} | {'x_IR=100: min dt-':>17} | {'x_IR=1e4: min dt-':>17}")
    print("-" * 98)
    for alpha in alphas:
        fs10, _, Ts = np.array([eikonal_profile(x, alpha, x_IR=10.0) for x in x_fine]).T
        fs100 = fs10 - np.log(10.0) + np.log(100.0)
        fs1e4 = fs10 - np.log(10.0) + np.log(1e4)
        m10 = np.min(fs10 - 1.0 * Ts)
        m100 = np.min(fs100 - 1.0 * Ts)
        m1e4 = np.min(fs1e4 - 1.0 * Ts)
        gs_crit = f"{1.0 / abs(m10):.3f}" if m10 < 0 else "NEVER (SAFE)"
        print(f"{alpha:10.6f} | {m10:16.4f} | {gs_crit:>25} | {m100:17.4f} | {m1e4:17.4f}")

if __name__ == "__main__":
    run_part1()
    run_part2()
    print("\n[DONE] Wave 12 Agent 2 Audit Complete.")
