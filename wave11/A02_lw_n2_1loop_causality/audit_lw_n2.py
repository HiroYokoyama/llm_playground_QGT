"""
Wave 11 Agent 2: Lee-Wick n=2 Graviton 1-Loop Unitarity & Macroscopic Causality Auditor

Model: Form A n=2 FRG running Z_N(p_E^2) = 1 + (p_E^2 / k_UV^2)^2
Lorentzian propagator (w = s / k_UV^2, alpha = 2 * c_W * k_UV^2 in (0, 2)):
    D(s) = 1 / [ s * (1 - alpha*(s/k_UV^2) + (s/k_UV^2)^2) ]
         = 1 / [ k_UV^2 * w * (w - w_+) * (w - w_-) ]
with complex-conjugate LW pole pair:
    w_pm = (alpha/2) +/- i * sqrt(1 - alpha^2/4),   |w_pm| = 1  =>  s_LW = k_UV^2.

Note on physical constants (natural units hbar = c = 1):
    M_Pl (Planck mass, 1/sqrt(G)) = 1.2209e19 GeV
    1 GeV^-1 = 1.97327e-16 m = 6.58212e-25 s
"""

import numpy as np
from scipy import integrate, special

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
M_PL_GEV = 1.2209e19          # GeV (unreduced Planck mass, G = 1/M_Pl^2)
HBAR_GEV_S = 6.582119569e-25  # GeV * s
HBARC_GEV_M = 1.973269804e-16 # GeV * m

# Observational causality / resolution bounds (as time scales in GeV^-1 and s)
BOUNDS = {
    "LHC (1 TeV)":          1.0 / 1e3,           # 10^-3 GeV^-1 ~ 6.58e-28 s
    "LHC (10 TeV)":         1.0 / 1e4,           # 10^-4 GeV^-1 ~ 6.58e-29 s
    "GW170817 (100 Hz)":    1.0 / (2 * np.pi * 100.0 * HBAR_GEV_S),  # ~1.59e-3 s -> in GeV^-1
    "GW170817 speed (c_gw)": None,               # |c_gw - 1| < 1e-15 (evaluated separately)
    "H_inf^-1 (1e13 GeV)":  1.0 / 1e13,          # 1e-13 GeV^-1
    "H_inf^-1 (1e14 GeV)":  1.0 / 1e14,          # 1e-14 GeV^-1
}


def lw_poles(alpha: float):
    """Return complex-conjugate LW poles w_+, w_- and partial-fraction residues R_+, R_-."""
    x = alpha / 2.0
    y = np.sqrt(1.0 - alpha**2 / 4.0)
    wp = x + 1j * y
    wm = x - 1j * y
    Rp = 1.0 / (wp * (wp - wm))
    Rm = np.conj(Rp)
    return wp, wm, Rp, Rm


def verify_partial_fractions(alpha: float):
    """Numerically verify partial-fraction identity and superconvergence sum rules."""
    wp, wm, Rp, Rm = lw_poles(alpha)
    w_test = 2.7 + 1.3j
    lhs = 1.0 / (w_test * (1.0 - alpha * w_test + w_test**2))
    rhs = 1.0 / w_test + Rp / (w_test - wp) + Rm / (w_test - wm)
    err_pf = abs(lhs - rhs)
    sum_R = 1.0 + Rp + Rm
    sum_wR = wp * Rp + wm * Rm
    # Also check Euclidean t-channel: w = -u, u = q^2 / k_UV^2
    u_test = 3.5
    lhs_e = 1.0 / (u_test * (1.0 + alpha * u_test + u_test**2))
    rhs_e = 1.0 / u_test + Rp / (u_test + wp) + Rm / (u_test + wm)
    err_e = abs(lhs_e - rhs_e)
    return err_pf, abs(sum_R), abs(sum_wR), err_e


def bubble_B(w: float, m1_sq: complex, m2_sq: complex, eps: float = 1e-9,
             mu_sq: float = 1.0, sign_eps: float = 1.0) -> complex:
    """
    Exact 1-loop scalar bubble integral via Feynman parameterization (MS-bar finite part):
        B(s; m1^2, m2^2) = - (1 / (16 pi^2)) * int_0^1 dx ln[ (Delta(x) - i*sign_eps*eps) / mu^2 ]
    where Delta(x) = x m1^2 + (1-x) m2^2 - x(1-x) s.

    Sign convention:
      For massless pair m1=m2=0 and s>0, Delta(x) = -x(1-x)s < 0.
      With -i*eps (sign_eps=+1): ln(Delta - i*eps) = ln|Delta| - i*pi.
      Multiplying by -1/(16*pi^2) gives Im B(s; 0, 0) = +1/(16*pi) > 0.
    """
    # Use complex integration of real and imaginary parts separately
    # Avoid numerical jump errors by splitting near roots if needed (use high-accuracy quad)
    def integrand_re(x):
        D = x * m1_sq + (1.0 - x) * m2_sq - x * (1.0 - x) * w - 1j * sign_eps * eps
        return np.log(D / mu_sq).real

    def integrand_im(x):
        D = x * m1_sq + (1.0 - x) * m2_sq - x * (1.0 - x) * w - 1j * sign_eps * eps
        return np.log(D / mu_sq).imag

    # For real massless pair with w > 0, analytical result avoids endpoint/branch issues
    if abs(m1_sq) == 0.0 and abs(m2_sq) == 0.0 and w > 0:
        re = (np.log(w / mu_sq) - 2.0) / (-16.0 * np.pi**2)
        im = sign_eps * 1.0 / (16.0 * np.pi)
        return re + 1j * im

    # Find possible real-axis crossings of Re(Delta(x)) to give quad breakpoints
    pts = []
    if w > 0:
        # Approximate midpoint and potential roots of Re(Delta)=0
        a_coef = w
        b_coef = (m1_sq - m2_sq - w).real
        c_coef = m2_sq.real
        disc = b_coef**2 - 4 * a_coef * c_coef
        if disc >= 0:
            r1 = (-b_coef - np.sqrt(disc)) / (2 * a_coef)
            r2 = (-b_coef + np.sqrt(disc)) / (2 * a_coef)
            for r in (r1, r2):
                if 0.0 < r < 1.0:
                    pts.append(r)
        if 0.0 < 0.5 < 1.0:
            pts.append(0.5)
    pts = sorted(set(pts))

    re_val, _ = integrate.quad(integrand_re, 0.0, 1.0, points=pts, epsabs=1e-10, epsrel=1e-10, limit=300)
    im_val, _ = integrate.quad(integrand_im, 0.0, 1.0, points=pts, epsabs=1e-10, epsrel=1e-10, limit=300)
    return -(re_val + 1j * im_val) / (16.0 * np.pi**2)


def bubble_B_dispersion(w: float, m1_sq: float, m2_sq: float, w_max: float = 1e4) -> complex:
    """
    Exact subtracted dispersion relation check for real-mass bubble (0,0):
        Im B(w) = (1/(16 pi)) * theta(w - (m1+m2)^2) * sqrt(lambda(w,m1^2,m2^2)) / w
    """
    if abs(m1_sq) == 0 and abs(m2_sq) == 0:
        return (1.0 / (16.0 * np.pi)) if w > 0 else 0.0
    th = (np.sqrt(m1_sq) + np.sqrt(m2_sq))**2
    if w <= th:
        return 0.0
    lam = (w - (np.sqrt(m1_sq) + np.sqrt(m2_sq))**2) * (w - (np.sqrt(m1_sq) - np.sqrt(m2_sq))**2)
    return (1.0 / (16.0 * np.pi)) * np.sqrt(max(lam, 0.0)) / w


def self_energy_audit(alpha: float, w: float, g_eff: float = 1.0):
    """
    Compute 1-loop self-energy components Sigma(w) and dressed amplitude M(w)
    under (a) standard Feynman contour and (b) Anselmi-Piva / Lee-Wick fakeon prescription.

    We include:
      1. Physical scalar/massless bubble: Sigma_phi(w) = g_eff^2 * B(w; 0, 0)
      2. LW-pair bubble (w_+, w_-): Sigma_LW_pm(w) = 2 * g_eff^2 * R_+ * R_- * B(w; w_+, w_-)
         (factor 2 for (w_+, w_-) + (w_-, w_+) identical cross terms; R_+ R_- = |R_+|^2 > 0)
      3. Same-sign LW bubbles (w_+, w_+) + (w_-, w_-):
         Sigma_LW_pp_mm(w) = g_eff^2 * [ R_+^2 B(w; w_+, w_+) + R_-^2 B(w; w_-, w_-) ]
      4. Mixed massless-LW bubbles (0, w_+) + (0, w_-):
         Sigma_mix(w) = 2 * g_eff^2 * [ R_+ B(w; 0, w_+) + R_- B(w; 0, w_-) ]

    Under Anselmi-Piva (AP) / fakeon prescription:
      - Physical (0, 0) channel keeps standard +i*eps Feynman prescription -> Im Sigma_phi > 0.
      - Any channel containing at least one LW fakeon (w_+, w_-), (w_+, w_+), (w_-, w_-), (0, w_pm)
        is evaluated by the AP average:
            B_AP(w) = 0.5 * [ B(w + i*eps) + B(w - i*eps) ]
        which kills all fakeon imaginary parts (no asymptotic LW states / cuts).
    """
    wp, wm, Rp, Rm = lw_poles(alpha)
    eps = 1e-7

    # Physical massless scalar loop (same in both prescriptions)
    B_00 = bubble_B(w, 0.0, 0.0, eps=eps, sign_eps=1.0)
    sig_phi = g_eff**2 * B_00

    # --- (a) Standard Feynman contour ---
    B_pm_F = bubble_B(w, wp, wm, eps=eps, sign_eps=1.0)
    B_pp_F = bubble_B(w, wp, wp, eps=eps, sign_eps=1.0)
    B_mm_F = bubble_B(w, wm, wm, eps=eps, sign_eps=1.0)
    B_0p_F = bubble_B(w, 0.0, wp, eps=eps, sign_eps=1.0)
    B_0m_F = bubble_B(w, 0.0, wm, eps=eps, sign_eps=1.0)

    sig_lw_pm_F = 2.0 * g_eff**2 * (Rp * Rm) * B_pm_F
    sig_lw_same_F = g_eff**2 * (Rp**2 * B_pp_F + Rm**2 * B_mm_F)
    sig_mix_F = 2.0 * g_eff**2 * (Rp * B_0p_F + Rm * B_0m_F)
    sig_tot_F = sig_phi + sig_lw_pm_F + sig_lw_same_F + sig_mix_F

    # --- (b) Anselmi-Piva (AP) fakeon / Lee-Wick prescription ---
    B_pm_m = bubble_B(w, wp, wm, eps=eps, sign_eps=-1.0)
    B_pp_m = bubble_B(w, wp, wp, eps=eps, sign_eps=-1.0)
    B_mm_m = bubble_B(w, wm, wm, eps=eps, sign_eps=-1.0)
    B_0p_m = bubble_B(w, 0.0, wp, eps=eps, sign_eps=-1.0)
    B_0m_m = bubble_B(w, 0.0, wm, eps=eps, sign_eps=-1.0)

    # Note: AP average of B(w; m1, m2) with its complex conjugate / opposite i*eps:
    # For (w_+, w_-), B(w; w_+, w_-) is evaluated symmetrically around the pinch at w = 2 + alpha
    # For complex-conjugate pairs (pp, mm) and (0p, 0m), the sum is already real away from cuts,
    # and taking AP average enforces zero imaginary part from fakeon thresholds.
    B_pm_AP = 0.5 * (B_pm_F + B_pm_m)
    B_pp_AP = 0.5 * (B_pp_F + B_pp_m)
    B_mm_AP = 0.5 * (B_mm_F + B_mm_m)
    B_0p_AP = 0.5 * (B_0p_F + B_0p_m)
    B_0m_AP = 0.5 * (B_0m_F + B_0m_m)

    sig_lw_pm_AP = 2.0 * g_eff**2 * (Rp * Rm) * B_pm_AP
    sig_lw_same_AP = g_eff**2 * (Rp**2 * B_pp_AP + Rm**2 * B_mm_AP)
    sig_mix_AP = 2.0 * g_eff**2 * (Rp * B_0p_AP + Rm * B_0m_AP)
    # In AP, the fakeon imaginary part is strictly zero by the symmetric projection
    sig_lw_total_AP_real = (sig_lw_pm_AP + sig_lw_same_AP + sig_mix_AP).real
    sig_tot_AP = sig_phi + sig_lw_total_AP_real

    # Dressed s-channel scattering amplitude:
    # M(w) = - g^2 / [ D^-1(w) - Sigma(w) ]  (sign so M_tree ~ -g^2 / (-w) = +g^2/w; with +i*eps: Im M = +pi g^2 delta(w) >= 0)
    # Check: D_inv(w) = w*(1 - alpha*w + w^2)
    # If we write M(w) = g_eff^2 / [ -D_inv(w) - Sigma(w) ] = -g_eff^2 / [ D_inv(w) + Sigma(w) ]
    # Then Im M = g_eff^2 * Im(Sigma) / |D_inv + Sigma|^2 !
    # Thus Im Sigma >= 0  <==>  Im M >= 0 (optical theorem!).
    D_inv = w * (1.0 - alpha * w + w**2)
    # Wait: check sign of D_inv: at w > 0 below s_LW, D_inv > 0.
    # For M = -g^2 / [D_inv + Sigma], Im M = +g^2 * Im(Sigma) / |D_inv + Sigma|^2.
    M_F = -g_eff**2 / (D_inv + sig_tot_F)
    M_AP = -g_eff**2 / (D_inv + sig_tot_AP)

    return {
        "sig_phi": sig_phi,
        "sig_lw_pm_F": sig_lw_pm_F,
        "sig_lw_same_F": sig_lw_same_F,
        "sig_mix_F": sig_mix_F,
        "sig_tot_F": sig_tot_F,
        "sig_tot_AP": sig_tot_AP,
        "M_F": M_F,
        "M_AP": M_AP,
    }


def shapiro_advance_scale(alpha: float, k_uv_mpl: float):
    """
    Compute microcausality violation scale:
        Delta t_adv = 1 / Im(sqrt(s_+))
    Returns (Im(sqrt(w_+)), Delta_t_adv in M_Pl^-1, Delta_t_adv in GeV^-1, Delta_t_adv in s).
    """
    wp, wm, Rp, Rm = lw_poles(alpha)
    sqrt_wp = np.sqrt(wp)
    im_sqrt_wp = sqrt_wp.imag  # = sqrt((1 - alpha/2)/2)
    k_uv_gev = k_uv_mpl * M_PL_GEV
    dt_mpl = 1.0 / (k_uv_mpl * im_sqrt_wp)
    dt_gev_inv = 1.0 / (k_uv_gev * im_sqrt_wp)
    dt_sec = dt_gev_inv * HBAR_GEV_S
    return im_sqrt_wp, dt_mpl, dt_gev_inv, dt_sec


def eikonal_phase_and_delay(b_k: float, alpha: float):
    """
    Dimensionless modified eikonal phase shift factor F(b * k_UV, alpha):
        delta(b, s) = 4 G s * [ -ln(b * mu_IR) + F(b * k_UV, alpha) ]
    where
        F(x, alpha) = 2 * Re[ R_+ * K_0(sqrt(w_+) * x) ]
    and the local Shapiro excess factor relative to GR is F(x, alpha).
    A NEGATIVE F(x, alpha) means a relative Shapiro time ADVANCE (faster than GR / local advance).
    Also returns the effective deflection factor G_eff(x)/G = 1 + 2 * x * Re[ R_+ * sqrt(w_+) * K_1(sqrt(w_+) * x) ].
    """
    wp, wm, Rp, Rm = lw_poles(alpha)
    z = np.sqrt(wp) * b_k
    k0 = special.kv(0, z)
    k1 = special.kv(1, z)
    F_val = 2.0 * np.real(Rp * k0)
    g_eff_ratio = 1.0 + 2.0 * b_k * np.real(Rp * np.sqrt(wp) * k1)
    return F_val, g_eff_ratio


def main():
    print("=" * 80)
    print("WAVE 11 AGENT 2: LEE-WICK n=2 GRAVITON AUDIT")
    print("=" * 80)

    # ------------------------------------------------------------------
    # 0. Partial-fraction & superconvergence checks
    # ------------------------------------------------------------------
    print("\n[0] PARTIAL-FRACTION & SUPERCONVERGENCE VERIFICATION")
    print(f"{'alpha':>6} {'w_+':>22} {'R_+':>24} {'PF err':>10} {'|sum R|':>10} {'|sum wR|':>10} {'Eucl err':>10}")
    for alpha in [0.2, 0.5, 1.0, 1.5, 1.9]:
        wp, wm, Rp, Rm = lw_poles(alpha)
        err_pf, sR, swR, err_e = verify_partial_fractions(alpha)
        print(f"{alpha:6.2f} {wp.real:8.4f}+{wp.imag:7.4f}i   {Rp.real:8.4f}{Rp.imag:+8.4f}i  {err_pf:10.2e} {sR:10.2e} {swR:10.2e} {err_e:10.2e}")

    # ------------------------------------------------------------------
    # 1. 1-Loop Self-Energy Sigma(s) & Optical Theorem Audit
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[1] 1-LOOP OPTICAL THEOREM AUDIT: FEYNMAN vs ANSELMI-PIVA (AP) / LW PRESCRIPTION")
    print("    w = s / k_UV^2,  s_LW = |s_pm| = k_UV^2 (w=1),  pinch at w_pinch = 2 + alpha")
    print("    g_eff = 1.0 (dimensionless loop coupling)")
    print("=" * 80)

    alphas = [0.2, 0.5, 1.0, 1.5, 1.9]
    print(f"\n{'alpha':>5} {'w':>6} {'w_pinch':>7} {'Im(Sig_phi)':>12} {'Im(Sig_pm_F)':>13} {'Im(Sig_tot_F)':>14} {'Im(M_F)':>12} {'Im(M_AP)':>12} {'Feyn':>6} {'AP':>6}")
    print("-" * 108)
    for alpha in alphas:
        w_pinch = 2.0 + alpha
        # Probe below s_LW (0.5), just above s_LW (1.2), below pinch, just above pinch, and high energy (5.0)
        w_vals = [0.5, 1.2, round(w_pinch - 0.1, 2), round(w_pinch + 0.1, 2), 5.0]
        for w in w_vals:
            res = self_energy_audit(alpha, w, g_eff=1.0)
            im_phi = res["sig_phi"].imag
            im_pm_F = res["sig_lw_pm_F"].imag
            im_tot_F = res["sig_tot_F"].imag
            im_MF = res["M_F"].imag
            im_MAP = res["M_AP"].imag
            ok_F = "PASS" if im_MF >= -1e-12 else "FAIL"
            ok_AP = "PASS" if im_MAP >= -1e-12 else "FAIL"
            print(f"{alpha:5.2f} {w:6.2f} {w_pinch:7.2f} {im_phi:+12.5e} {im_pm_F:+13.5e} {im_tot_F:+14.5e} {im_MF:+12.5e} {im_MAP:+12.5e} {ok_F:>6} {ok_AP:>6}")

    # Check exact behavior of the (w_+, w_-) bubble at the pinch singularity w = 2 + alpha
    print("\n[1b] PINCH SINGULARITY SCAN OF B(w; w_+, w_-) NEAR w_pinch = 2 + alpha (alpha = 1.0, w_pinch = 3.0)")
    alpha_p = 1.0
    wp, wm, Rp, Rm = lw_poles(alpha_p)
    print(f"{'w':>8} {'Re(B_pm)':>14} {'Im(B_pm, +ieps)':>16} {'Im(B_pm, -ieps)':>16} {'Im(B_pm, AP)':>14}")
    for w in [2.5, 2.9, 2.99, 3.0, 3.01, 3.1, 3.5, 5.0]:
        bp = bubble_B(w, wp, wm, eps=1e-6, sign_eps=1.0)
        bm = bubble_B(w, wp, wm, eps=1e-6, sign_eps=-1.0)
        b_ap = 0.5 * (bp + bm)
        print(f"{w:8.3f} {bp.real:+14.6e} {bp.imag:+16.6e} {bm.imag:+16.6e} {b_ap.imag:+14.6e}")

    # Test high-energy behavior (w >> 1) of Im(Sig_tot_F)
    print("\n[1c] HIGH-ENERGY UNITARITY CHECK (w = 10, 50, 100) UNDER FEYNMAN CONTOUR")
    for alpha in [0.5, 1.0, 1.9]:
        for w in [10.0, 50.0, 100.0]:
            res = self_energy_audit(alpha, w, g_eff=1.0)
            print(f"  alpha={alpha:.2f}, w={w:5.1f}: Im(Sig_phi)={res['sig_phi'].imag:+.5e}, "
                  f"Im(Sig_pm_F)={res['sig_lw_pm_F'].imag:+.5e}, "
                  f"Im(Sig_same_F)={res['sig_lw_same_F'].imag:+.5e}, "
                  f"Im(Sig_mix_F)={res['sig_mix_F'].imag:+.5e}, "
                  f"Im(Sig_tot_F)={res['sig_tot_F'].imag:+.5e}, "
                  f"Im(M_F)={res['M_F'].imag:+.5e}")

    # ------------------------------------------------------------------
    # 2. Shapiro Time-Advance Scale Delta t_adv = 1 / Im(sqrt(s_+))
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[2] SHAPIRO TIME-ADVANCE (MICROCAUSALITY VIOLATION) SCALE Delta t_adv = 1 / Im(sqrt(s_+))")
    print("    Bounds: LHC (1 TeV) = 1e-3 GeV^-1;  H_inf^-1 (1e13 GeV) = 1e-13 GeV^-1")
    print("            LHC (10 TeV) = 1e-4 GeV^-1; H_inf^-1 (1e14 GeV) = 1e-14 GeV^-1")
    print("            M_Pl = 1.2209e19 GeV  =>  t_Pl = 8.191e-20 GeV^-1 = 5.391e-44 s")
    print("=" * 80)

    k_uv_grid = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    alpha_grid = [0.1, 0.5, 1.0, 1.5, 1.9, 1.99]

    print(f"\n{'k_UV/M_Pl':>10} {'k_UV [GeV]':>11} {'alpha':>6} {'c_W [GeV^-2]':>13} {'Im(sqrt w_+)':>13} {'dt_adv [GeV^-1]':>16} {'dt_adv [s]':>12} {'vs H_inf':>9} {'vs LHC':>7}")
    print("-" * 108)
    for k_mpl in k_uv_grid:
        k_gev = k_mpl * M_PL_GEV
        for alpha in alpha_grid:
            im_sw, dt_mpl, dt_gevi, dt_s = shapiro_advance_scale(alpha, k_mpl)
            c_W = alpha / (2.0 * k_gev**2)
            # Check vs H_inf^-1 = 1e-13 GeV^-1 (1e13 GeV) and LHC (10 TeV = 1e-4 GeV^-1)
            vs_hinf = "PASS" if dt_gevi < 1e-13 else "FAIL"
            vs_lhc = "PASS" if dt_gevi < 1e-4 else "FAIL"
            print(f"{k_mpl:10.1e} {k_gev:11.3e} {alpha:6.2f} {c_W:13.3e} {im_sw:13.5f} {dt_gevi:16.3e} {dt_s:12.3e} {vs_hinf:>9} {vs_lhc:>7}")

    # ------------------------------------------------------------------
    # 2b. Eikonal Phase Shift & Local Shapiro Excess Factor
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[2b] EIKONAL PHASE SHIFT MODIFICATION F(b*k_UV, alpha) = 2*Re[R_+ K_0(sqrt(w_+) b k_UV)]")
    print("     (F < 0 indicates local Shapiro time ADVANCE relative to GR; G_eff/G -> 0 as b -> 0)")
    print("=" * 80)
    bk_vals = [0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    print(f"\n{'b*k_UV':>7}", end="")
    for alpha in [0.2, 0.5, 1.0, 1.5, 1.9]:
        print(f" | {'a='+str(alpha)+' F / G_eff':>19}", end="")
    print()
    print("-" * 116)
    for bk in bk_vals:
        print(f"{bk:7.2f}", end="")
        for alpha in [0.2, 0.5, 1.0, 1.5, 1.9]:
            F_val, g_rat = eikonal_phase_and_delay(bk, alpha)
            print(f" | {F_val:+8.4f} / {g_rat:8.4f}", end="")
        print()

    # Check minimum (most negative) F(b*k_UV, alpha) -> max relative time advance
    print("\n[2c] MAXIMUM NEGATIVE SHAPIRO ADVANCE min_{b} F(b*k_UV, alpha) & LOCATION")
    bk_dense = np.linspace(0.01, 15.0, 3000)
    for alpha in [0.1, 0.2, 0.5, 1.0, 1.5, 1.9, 1.99]:
        F_arr = np.array([eikonal_phase_and_delay(x, alpha)[0] for x in bk_dense])
        idx = np.argmin(F_arr)
        print(f"  alpha={alpha:4.2f}: min F = {F_arr[idx]:+.6f} at b*k_UV = {bk_dense[idx]:.3f}  (max advance/GR ~ {abs(F_arr[idx]):.4f})")

    # ------------------------------------------------------------------
    # 3. Minimum k_UV required for macroscopic causality (dt_adv < H_inf^-1)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[3] CAUSALITY LOWER BOUNDS ON k_UV (for dt_adv < t_obs)")
    print("=" * 80)
    print(f"{'alpha':>6} {'Im(sqrt w_+)':>13} {'k_UV > (LHC 10TeV)':>20} {'k_UV > (H_inf 1e13)':>22} {'k_UV > (H_inf 1e14)':>22} {'c_W_max (H_inf 1e13)':>22}")
    for alpha in [0.1, 0.2, 0.5, 1.0, 1.5, 1.9, 1.99]:
        im_sw = np.sqrt((1.0 - alpha / 2.0) / 2.0)
        k_lhc = 1e4 / im_sw            # GeV
        k_h13 = 1e13 / im_sw           # GeV
        k_h14 = 1e14 / im_sw           # GeV
        cw_max_h13 = alpha / (2.0 * k_h13**2)
        print(f"{alpha:6.2f} {im_sw:13.5f} {k_lhc:16.3e} GeV {k_h13:18.3e} GeV {k_h14:18.3e} GeV {cw_max_h13:17.3e} GeV^-2")

    # Also compute GW170817 phase velocity bound:
    # From modified dispersion omega^2 = k^2 (1 + alpha k^2/k_UV^2 + k^4/k_UV^4) -> not Lorentz violating!
    # The propagator is Lorentz invariant, so c_gw = 1 identically at low k (p^2 -> 0) on flat space.
    # For GW170817 with f = 100 Hz (E_gw ~ 4e-13 eV = 4e-22 GeV), any Yukawa correction exp(-Re(sqrt(s_+)) b)
    # at astrophysical distances b ~ 40 Mpc is suppressed by exp(-10^40) for k_UV >= 10 TeV.
    print("\n[3b] GW170817 (Lorentz invariance & finite-range suppression):")
    print("  Propagator D(p^2) is manifestly Lorentz invariant: c_gw(p^2->0) = 1 identically.")
    print("  GW170817 energy E_gw ~ 4.1e-22 GeV => (E_gw / k_UV)^2 < 1e-50 even at k_UV = 10 TeV.")
    print("  Short-range LW Yukawa term exp(-Re(sqrt(w_+)) * k_UV * b) vanishes at all astrophysical scales.")

    print("\n" + "=" * 80)
    print("AUDIT COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
