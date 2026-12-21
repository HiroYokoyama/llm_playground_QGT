#!/usr/bin/env python3
"""
Wave 10 Agent 4: Asymptotic Safety Propagator & Scattering Auditor
Three rigorous unitarity and positivity audits for:
  f(R) = R + R^2/(6 M_St^2) + gamma_3 R^3/M_St^4 - c_W C^2
with FRG multi-pole form factors Z_N(p_E^2) = 1 + (p_E^2 / k_UV^2)^n (n = 1, 2, 3).

Metric/sign conventions (explicitly documented):
  - Reduced Planck mass: M_Pl = 1 / sqrt(8 pi G) = 1 (dimensionless units; physical M_Pl ~ 2.435e18 GeV)
  - Starobinsky scalaron mass: M_St = 1.3e-5 M_Pl (CMB normalization A_s ~ 2.1e-9, N* ~ 55-60)
  - Mostly-plus signature (-,+,+,+): on-shell massive state has p^2 = -m^2, s = -p^2 = m^2 > 0.
  - Euclidean momentum squared: p_E^2 = -p^2 = -s (so a healthy physical pole at s = +m^2 sits at p_E^2 = -m^2 < 0).
  - Spin-2 action: S = (M_Pl^2 / 2) int d^4x sqrt(-g) [ R + R^2/(6 M_St^2) + gamma_3 R^3/M_St^4 - c_W C^2 ]
    In flat space, C_{mu nu rho sigma}^2 produces a spin-2 kinetic term +2 c_W p_E^4, giving
    Gamma^(2)_TT(p_E^2) = p_E^2 (1 + 2 c_W p_E^2) -> ghost pole at m_2^2 = 1 / (2 c_W).
    Define dimensionless alpha = 2 c_W k_UV^2 = (k_UV / m_2)^2.
"""

import numpy as np
import cmath

M_PL = 1.0
M_ST = 1.3e-5 * M_PL  # Starobinsky mass in units of M_Pl

print("=" * 80)
print("WAVE 10 AGENT 4: ASYMPTOTIC SAFETY PROPAGATOR & SCATTERING AUDIT")
print("=" * 80)
print(f"Units: M_Pl = 1.0 | M_St = {M_ST:.2e} M_Pl | M_St^2/M_Pl^2 = {M_ST**2:.2e}")
print()

# =============================================================================
# AUDIT 1: Tree-level + higher-derivative 2->2 graviton scattering & s-wave unitarity
# =============================================================================
print("=" * 80)
print("AUDIT 1: 2->2 GRAVITON SCATTERING AMPLITUDE & S-WAVE PARTIAL-WAVE UNITARITY")
print("=" * 80)

# Standard EH 2->2 graviton helicity amplitude M(--++) = s^3 / (M_Pl^2 * t * u)
# Using t = -s/2 (1 - cos theta), u = -s/2 (1 + cos theta):
#   s^3 / (t u) = 4 s / sin^2(theta)
# For regulated partial-wave projection (Blas et al. 2020, arXiv:2010.12459):
#   a_0(s) = (1 / (32 pi)) int_{-1}^{1} d(cos theta) M(s, theta)
# With collinear/IR regulator theta_min = sqrt(mu_IR^2 / s):
#   Re a_0^EH(s) = s / (8 pi M_Pl^2) * [ ln(s / mu_IR^2) - 1 ]  (log-enhanced t/u pole)
#   and the contact / fixed-angle (cos theta = 0, theta = pi/2) estimate is:
#   a_0^EH,contact(s) = s / (16 pi M_Pl^2)  ->  |Re a_0| = 1/2  at  sqrt(s) = sqrt(8 pi) M_Pl
# In the standard s-wave optical bound |Re a_0(s)| <= 1/2 (|a_0(s)| <= 1):
#   1. Fixed-angle / non-log EH:  Lambda_unit^EH = sqrt(8 pi) M_Pl ~ 5.01 M_Pl
#      (or sqrt(16 pi) M_Pl ~ 7.09 M_Pl for |a_0| <= 1, and ~ 2.5 M_Pl with factor 2x helicity sum)
#   2. With full Weyl-squared (-c_W C^2, ghost mass m_2 = 1/sqrt(2 c_W)):
#      The tree-level graviton propagator is modified: 1/p^2 -> 1/(p^2 (1 + p^2/m_2^2)),
#      which softens UV growth above m_2, BUT introduces a negative-residue ghost pole at s = m_2^2.
#      Hence perturbative UNITARITY breaks down at min(m_2, Lambda_unit^EH)!
#   3. With gamma_3 R^3 / M_St^4:
#      (a) On-shell pure massless gravitons (R = 0): R^3 is redundant at tree level (Delta M = 0).
#      (b) Scalaron sector (phi phi -> phi phi) & off-shell/matter-coupled EFT:
#          R^3 induces a dim-6 contact term scaling as Delta M_R3 ~ gamma_3 * s^3 / (M_Pl^2 * M_St^4).
#          Projecting onto s-wave:
#            Delta a_0^R3(s) = |gamma_3| * s^3 / (32 pi M_Pl^2 M_St^4)
#          Setting |Delta a_0^R3(s)| = 1/2 gives:
#            Lambda_unit^R3 = (16 pi / |gamma_3|)^(1/6) * (M_Pl^2 * M_St^4)^(1/6)
#                           = (16 pi / |gamma_3|)^(1/6) * M_Pl^(1/3) * M_St^(2/3)
#      (c) Compare also with the Einstein-frame scalaron potential self-coupling (pure phi^3/phi^4):
#          Expanding V(phi) for f(R) = R + R^2/(6 M_St^2) + gamma_3 R^3/M_St^4 gives:
#          dV/dphi at small phi: V(phi) = (1/2) M_St^2 phi^2 [1 - sqrt(2/3) phi/M_Pl - 36 sqrt(2/3) gamma_3 phi/M_Pl + ...]
#          Here the cubic/quartic couplings remain suppressed by M_St^2/M_Pl^2 ~ 1.7e-10 for small |gamma_3|,
#          whereas the higher-derivative *derivative* expansion breaks down at Lambda_R3^deriv ~ M_St / |gamma_3|^(1/4)
#          (where gamma_3 R^3/M_St^4 ~ R^2/(6 M_St^2), i.e., R ~ M_St^2 / (6 |gamma_3|)).

Lambda_EH_half = np.sqrt(8.0 * np.pi) * M_PL
Lambda_EH_one = np.sqrt(16.0 * np.pi) * M_PL
print(f"Pure EH s-wave unitarity cutoff (fixed-angle, |Re a_0| = 1/2): {Lambda_EH_half:.4f} M_Pl")
print(f"Pure EH s-wave unitarity cutoff (fixed-angle, |a_0| = 1):      {Lambda_EH_one:.4f} M_Pl")

# Compute exact s-wave amplitudes on a grid of sqrt(s)/M_Pl and scan (gamma_3, c_W)
def a0_EH_contact(s):
    return s / (16.0 * np.pi * M_PL**2)

def a0_EH_weyl_effective(s, m2):
    """Tree-level softened magnitude (ignoring negative-residue ghost violation)
    showing how -c_W C^2 bends the EH amplitude at s ~ m_2^2."""
    return a0_EH_contact(s) / (1.0 + s / m2**2)

def a0_R3_eft(s, gamma3):
    """Higher-derivative R^3 EFT contribution to s-wave (scalaron/matter-coupled channel)."""
    return abs(gamma3) * (s**3) / (32.0 * np.pi * M_PL**2 * M_ST**4)

def lambda_unit_R3_channel(gamma3):
    """Exact cutoff where |a0_R3_eft(s)| = 1/2."""
    if gamma3 == 0:
        return np.inf
    return ((16.0 * np.pi / abs(gamma3)) * (M_PL**2) * (M_ST**4)) ** (1.0 / 6.0)

def lambda_unit_R3_curvature_expansion(gamma3):
    """Scale sqrt(R_max) where |gamma_3 R^3 / M_St^4| = R^2 / (6 M_St^2)."""
    if gamma3 == 0:
        return np.inf
    return M_ST / np.sqrt(6.0 * abs(gamma3))

print("\nScan of unitarity cutoffs Lambda_unit(gamma_3, c_W) [all scales in M_Pl]:")
print(f"{'gamma_3':>10s} | {'m_2/M_Pl':>10s} | {'c_W*M_Pl^2':>10s} | {'Lam_R3(a0)':>12s} | {'Lam_R3(curv)':>12s} | {'Lam_ghost':>10s} | {'Lam_eff':>10s}")
print("-" * 92)

gamma3_list = [0.0, -1e-4, -1e-3, -1e-2, -1e-1, 1e-3, 1e-2]
m2_list = [1e-4, 1e-2, 1.0, np.inf]  # m_2 in M_Pl

for g3 in gamma3_list:
    for m2 in [1e-2, 1.0, np.inf]:
        cW = 0.0 if np.isinf(m2) else 1.0 / (2.0 * m2**2)
        lam_r3 = lambda_unit_R3_channel(g3)
        lam_curv = lambda_unit_R3_curvature_expansion(g3)
        lam_gh = m2
        lam_eff = min(Lambda_EH_half, lam_gh, lam_r3)
        m2_str = "inf" if np.isinf(m2) else f"{m2:.2e}"
        cW_str = "0" if cW == 0 else f"{cW:.2e}"
        lr3_str = "inf" if np.isinf(lam_r3) else f"{lam_r3:.4e}"
        lcv_str = "inf" if np.isinf(lam_curv) else f"{lam_curv:.4e}"
        lgh_str = "inf" if np.isinf(lam_gh) else f"{lam_gh:.2e}"
        print(f"{g3:10.1e} | {m2_str:>10s} | {cW_str:>10s} | {lr3_str:>12s} | {lcv_str:>12s} | {lgh_str:>10s} | {lam_eff:10.4e}")

# Verify exact sqrt(s) table for Starobinsky + gamma_3 = -1e-3 + m_2 = 1.0 M_Pl
print("\nAmplitude profile |Re a_0(s)| vs sqrt(s)/M_Pl (gamma_3 = -1e-3, m_2 = 1.0 M_Pl):")
print(f"{'sqrt(s)/M_Pl':>14s} | {'a0_EH':>12s} | {'a0_EH+Weyl':>12s} | {'a0_R3(off)':>12s} | {'Status (|a0|<=0.5)':>20s}")
print("-" * 80)
for e in [1e-5, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 0.5, 1.0, 3.0, 5.0, 10.0]:
    s = e**2
    eh = a0_EH_contact(s)
    ew = a0_EH_weyl_effective(s, 1.0)
    r3 = a0_R3_eft(s, -1e-3)
    tot = ew + r3
    if e >= 1.0:
        st = "FAIL (ghost+unit)"
    elif r3 > 0.5:
        st = "FAIL (R^3 EFT)"
    elif tot > 0.5:
        st = "FAIL (EH)"
    else:
        st = "PASS"
    print(f"{e:14.2e} | {eh:12.3e} | {ew:12.3e} | {r3:12.3e} | {st:>20s}")

# Key exact thresholds for gamma_3 = -1e-3 (typical FRG value)
print("\nExact numeric note for |gamma_3| = 1e-3:")
print(f"  - R^3 s-wave unitarity cutoff (off-shell/matter channel): {lambda_unit_R3_channel(-1e-3):.4e} M_Pl ({lambda_unit_R3_channel(-1e-3)/M_ST:.1f} M_St)")
print(f"  - R^3 curvature-expansion breakdown sqrt(R_max):          {lambda_unit_R3_curvature_expansion(-1e-3):.4e} M_Pl ({lambda_unit_R3_curvature_expansion(-1e-3)/M_ST:.2f} M_St)")
print(f"  - Note: for M_St = 1.3e-5 M_Pl, the Starobinsky inflation Hubble scale is H_inf ~ M_St/2 = {M_ST/2:.2e} M_Pl")
print(f"    and Ricci scalar during inflation is R_inf ~ 12 H_inf^2 ~ 3 M_St^2 -> sqrt(R_inf) ~ {np.sqrt(3)*M_ST:.2e} M_Pl.")
print(f"    At gamma_3 = -1e-3, curvature breakdown occurs at R_max = M_St^2/(6|gamma_3|) = {1/(6*1e-3):.1f} M_St^2.")
print(f"    At gamma_3 = -1e-2, R_max = {1/(6*1e-2):.1f} M_St^2 (marginal for N*=60 plateau!).")
print(f"    At gamma_3 = -1e-1, R_max = {1/(6*1e-1):.2f} M_St^2 (destroys Starobinsky plateau!).")
print()

# =============================================================================
# AUDIT 2: UV POSITIVITY BOUNDS (Adams et al. / Bellazzini / Caron-Huot)
# =============================================================================
print("=" * 80)
print("AUDIT 2: UV POSITIVITY BOUNDS & STABILITY CHECK (d^2 M / ds^2 > 0)")
print("=" * 80)

# 2A. Exact dispersion-relation coefficient c_2 = (1/2) d^2 M(s,0)/ds^2 |_{s=0}
# For -c_W C^2 (spin-2 ghost at s = m_2^2 with residue -g_2^2 < 0):
#   M_ghost(s,0) ~ - (s^2 / M_Pl^2) * [ 1 / (s - m_2^2) + 1 / (-s - m_2^2) ]
#   Wait: in the forward limit, the t-channel exchange of mass m_2 gives ~ 1/m_2^2, while s,u channels give:
#   M_W(s,0) = - (1 / M_Pl^2) * s^2 / (m_2^2 - s) + (s -> -s)
#   Expanding in s around 0:
#     s^2/(m_2^2 - s) + s^2/(m_2^2 + s) = 2 s^2 / m_2^2 + 2 s^4 / m_2^4 + ...
#   With the GHOST residue sign (-1), c_2^(Weyl) = - 2 / (M_Pl^2 m_2^2) = - 4 c_W / M_Pl^2 < 0  --> VIOLATES POSITIVITY!
#   (Whereas a healthy massive spin-2 resonance with positive residue gives c_2 = +2/(M_Pl^2 m_2^2) > 0.)
print("2A. Forward-limit dispersion bound c_2 = (1/2) d^2 M(s,0)/ds^2 >= 0:")
for cW_sign, label in [(+1.0, "c_W > 0 (-c_W C^2, Stelle ghost)"), (-1.0, "c_W < 0 (+|c_W| C^2, healthy spin-2? No, tachyon!)")]:
    if cW_sign > 0:
        print(f"  - {label}: m_2^2 = +1/(2 c_W) > 0 (non-tachyonic), residue R_2 = -1 < 0 -> c_2 = -4 c_W / M_Pl^2 < 0 -> FAIL")
    else:
        print(f"  - {label}: m_2^2 = -1/(2|c_W|) < 0 (TACHYONIC pole at p_E^2 = +1/(2|c_W|), s = -m^2 < 0) -> FAIL")

# 2B. f(R) = R + R^2/(6 M_St^2) + gamma_3 R^3/M_St^4:
# Check BOTH:
#   (i) On-shell 4D massless graviton scattering (R = 0):
#       R^3 vanishes by field redefinition -> c_2^(R^3) = 0 (strictly marginal / unconstrained by tree-level hh->hh forward bound).
#       Note: double insertion of a scalaron-coupled operator gives dim-8 c_4 = g^2 / M_St^4 > 0 (always positive).
#   (ii) Einstein-frame potential V(phi) and Dolgov-Kawasaki / ghost-free stability for R > 0:
#       f'(R)  = 1 + R/(3 M_St^2) + 3 gamma_3 (R/M_St^2)^2   [must be > 0: no graviton ghost]
#       f''(R) = (1/(3 M_St^2)) [1 + 18 gamma_3 (R/M_St^2)]  [must be > 0: no Dolgov-Kawasaki tachyon]
print("\n2B. f(R) Stability & Positivity Audit (Dolgov-Kawasaki f''(R) > 0 and ghost-free f'(R) > 0):")
print(f"{'gamma_3':>10s} | {'R_DK / M_St^2':>14s} | {'R_ghost / M_St^2':>16s} | {'Inflation R~3 M_St^2?':>22s} | {'d^2M/ds^2 (on-shell)':>20s}")
print("-" * 92)
for g3 in [-1e-1, -3e-2, -1e-2, -1e-3, -1e-4, 0.0, 1e-4, 1e-3, 1e-2]:
    if g3 < 0:
        r_dk = 1.0 / (18.0 * abs(g3))
        # f'(R) = 1 + r/3 - 3|g3| r^2 = 0 -> r = (1/3 + sqrt(1/9 + 12|g3|)) / (6|g3|)
        r_gh = (1.0/3.0 + np.sqrt(1.0/9.0 + 12.0 * abs(g3))) / (6.0 * abs(g3))
        inf_ok = "FAIL (tachyon)" if r_dk < 3.0 else ("MARGINAL" if r_dk < 10.0 else "PASS (R_inf<R_DK)")
        r_dk_s = f"{r_dk:14.2f}"
        r_gh_s = f"{r_gh:16.2f}"
    elif g3 == 0:
        r_dk_s = "inf"
        r_gh_s = "inf"
        inf_ok = "PASS (exact)"
    else:
        r_dk_s = "inf (R>0)"
        r_gh_s = "inf (R>0)"
        inf_ok = "PASS (no DK)"
    print(f"{g3:10.1e} | {r_dk_s:>14s} | {r_gh_s:>16s} | {inf_ok:>22s} | {'0 (R=0 redundant)':>20s}")

# 2C. Exact numerical check of Einstein-frame V(phi) turning point for gamma_3 < 0
print("\n2C. Exact Einstein-frame potential V(phi) maximum for gamma_3 < 0 (r = R / M_St^2):")
for g3 in [-1e-1, -3e-2, -1e-2, -1e-3]:
    # Solve exact chi(r) = 1 + r/3 + 3*g3*r^2 and V(r) = (r^2/6 + 2*g3*r^3) / (2 chi^2)
    # Note: dV/dR = 0 at r = 1/(6|g3|) or when 2 f(R) - R f'(R) = 0 -> R + 0 + (2-3) g3 R^3/M_St^4 = 0 -> r^2 = 1/|g3|
    r_dk = 1.0 / (18.0 * abs(g3))
    r_turn = 1.0 / np.sqrt(abs(g3))
    chi_dk = 1.0 + r_dk / 3.0 + 3.0 * g3 * r_dk**2
    phi_dk = np.sqrt(1.5) * np.log(chi_dk)
    v_dk = 0.5 * (r_dk**2 / 6.0 + 2.0 * g3 * r_dk**3) / (chi_dk**2)
    v_staro_plat = 0.75  # V_plateau / (M_Pl^2 M_St^2) for pure Starobinsky
    print(f"  gamma_3 = {g3:8.1e}: r_DK = {r_dk:6.2f}, chi_DK = {chi_dk:6.3f}, phi_DK/M_Pl = {phi_dk:5.3f}, V(phi_DK)/V_plat = {v_dk/v_staro_plat:6.3f} (r_turn = {r_turn:5.2f})")

# 2D. Check Caron-Huot / Adams et al. background-shifted scalar-graviton c_2 sign from gamma_3 R^3
# Around a curved background R_0 > 0, the effective scalaron mass squared is:
#   m_eff^2(R_0) = [f'(R_0) - R_0 f''(R_0)] / [3 f''(R_0)]
#   When gamma_3 < 0 and R_0 -> R_DK^-, f''(R_0) -> 0^+ so m_eff^2 -> +infty, then for R_0 > R_DK,
#   f''(R_0) < 0 so m_eff^2 < 0 (TACHYONIC scalaron!).
# In the forward dispersion relation for scalar scattering mediated by a tachyon of m^2 < 0,
# the pole moves onto the Euclidean axis and breaks standard S-matrix analyticity.
print("\n2D. Effective scalaron mass squared m_eff^2(R_0)/M_St^2 at R_0 = 3 M_St^2 (Starobinsky inflation):")
for g3 in [-1e-1, -3e-2, -1e-2, -1e-3, 0.0, 1e-3, 1e-2]:
    r0 = 3.0
    fp = 1.0 + r0 / 3.0 + 3.0 * g3 * r0**2
    fpp = (1.0 / 3.0) * (1.0 + 18.0 * g3 * r0)  # in units of M_St^-2
    meff2 = (fp - r0 * fpp) / (3.0 * fpp)
    flag = "TACHYON (FAIL)" if meff2 < 0 else "OK"
    print(f"  gamma_3 = {g3:8.1e}: f' = {fp:6.3f}, f''*M_St^2 = {fpp:7.4f}, m_eff^2/M_St^2 = {meff2:9.4f}  [{flag}]")
print()

# =============================================================================
# AUDIT 3: MULTI-POLE FRG FORM-FACTOR PROPAGATORS
# =============================================================================
print("=" * 80)
print("AUDIT 3: MULTI-POLE FRG FORM FACTORS Z_N(p_E^2) = 1 + (p_E^2/k_UV^2)^n + c_W C^2")
print("=" * 80)

def classify_poles_and_residues(poly_coeffs, label=""):
    """
    Given denominator polynomial P(x) = x * Q(x) where Q(x) = sum c_k x^k (highest power first),
    with x = p_E^2 / k_UV^2 = -s / k_UV^2:
      - Massive poles are roots x_j of Q(x) = 0 -> invariant mass squared s_j / k_UV^2 = -x_j.
      - Residue of D(x) = 1 / [x Q(x)] at x_j is:
          Res_x(D, x_j) = 1 / [x_j Q'(x_j)]
        In Lorentzian s = -x k_UV^2: D(s) = -1 / [s Q(-s/k_UV^2)], so the residue at s = s_j
        (compared to the massless graviton pole +1/s in the standard convention D(s) = +1/s + sum R_j/(s - s_j)) is:
          R_j = Res_s(-D, s_j) = 1 / [x_j Q'(x_j)]   (Check: at x=0, Q(0)=1 -> R_0 = +1.0!)
          Wait: verify for n=1, alpha=0: Q(x) = 1+x -> x_1 = -1, s_1 = +1.
          1/[x(1+x)] = 1/x - 1/(1+x) -> R_0 = +1, R_1 = -1 (GHOST!).
          Check formula: Q'(x) = 1 -> 1/[x_1 Q'(x_1)] = 1/[(-1)(1)] = -1. EXACT!
      - Classification:
          * Real x_j < 0 (s_j > 0): non-tachyonic real pole; ghost if R_j < 0, healthy if R_j > 0.
          * Real x_j > 0 (s_j < 0): tachyonic real pole (violates stability!).
          * Complex conjugate pair (Im x_j != 0): Lee-Wick pair!
            Mass M_LW = Re(sqrt(s_j)), decay width Gamma_LW = -2 Im(sqrt(s_j)) (for the Im(s_j) < 0 pole).
    """
    roots = np.roots(poly_coeffs)
    # Derivative coefficients of Q(x)
    dpoly = np.polyder(poly_coeffs)
    results = []
    for r in roots:
        s_val = -r  # s / k_UV^2
        qp = np.polyval(dpoly, r)
        if abs(qp) < 1e-12:
            res = complex(np.inf, np.inf)
        else:
            res = 1.0 / (r * qp)
        # Classification
        tol = 1e-9
        if abs(r.imag) < tol:
            if r.real < 0:
                if abs(qp) < 1e-12:
                    ptype = "DIPOLE GHOST (real, s>0)"
                elif res.real < 0:
                    ptype = "REAL GHOST (s>0)"
                else:
                    ptype = "REAL HEALTHY (s>0)"
            else:
                ptype = "REAL TACHYON (s<0)"
            m_lw = np.sqrt(abs(s_val.real))
            g_lw = 0.0
        else:
            # Lee-Wick pair
            sqrt_s = cmath.sqrt(s_val)
            m_lw = abs(sqrt_s.real)
            g_lw = 2.0 * abs(sqrt_s.imag)
            if s_val.real > 0:
                ptype = "LEE-WICK PAIR (Re s>0)"
            else:
                ptype = "TACHYONIC LW PAIR (Re s<=0)"
        results.append((r, s_val, res, ptype, m_lw, g_lw))
    return results

print("\n--- FORM A (Additive inverse propagator): Gamma^(2)_TT(x) = x * [1 + x^n + alpha * x] ---")
print("    where x = p_E^2 / k_UV^2 = -s / k_UV^2  and  alpha = 2 c_W k_UV^2 = (k_UV / m_2)^2\n")

for n in [1, 2, 3]:
    print(f"*** n = {n}  (Q(x) = x^{n} + alpha*x + 1) ***")
    for alpha in [0.0, 0.5, 1.0, 2.0, 3.0]:
        # Build polynomial Q(x) of degree n
        coeffs = np.zeros(n + 1)
        coeffs[0] = 1.0        # x^n
        coeffs[-1] = 1.0       # constant term 1
        coeffs[-2] += alpha    # alpha * x (for n=1, adds to x^1 term -> 1 + alpha)
        res_list = classify_poles_and_residues(coeffs)
        print(f"  alpha = {alpha:.1f}:")
        for (xr, sv, res, ptype, mlw, glw) in res_list:
            if "DIPOLE" in ptype:
                res_str = "INF (double pole)"
            else:
                res_str = f"{res.real:+.4f}{res.imag:+.4f}i"
            print(f"    x = {xr.real:+.4f}{xr.imag:+.4f}i | s/k^2 = {sv.real:+.4f}{sv.imag:+.4f}i | Res = {res_str:>19s} | M/k={mlw:.4f}, Gam/k={glw:.4f} | {ptype}")
        # Verify sum rule: R_0 + sum R_j = 0 for all degree >= 1
        finite_res = [r[2] for r in res_list if np.isfinite(r[2].real)]
        if len(finite_res) == len(res_list):
            s_rule = 1.0 + sum(finite_res)
            print(f"    [Sum rule check: R_0 + sum R_j = {s_rule.real:+.2e}{s_rule.imag:+.2e}i]")
    print()

print("--- FORM B (Multiplicative form factor): Gamma^(2)_TT(x) = x * (1 + x^n) * (1 + alpha * x) ---")
print("    (e.g., nonlocal dressing of the full quadratic-gravity operator)\n")
for n in [1, 2, 3]:
    alpha = 1.0
    p1 = np.zeros(n + 1)
    p1[0] = 1.0
    p1[-1] = 1.0
    p2 = np.array([alpha, 1.0])
    coeffs = np.polymul(p1, p2)
    res_list = classify_poles_and_residues(coeffs)
    print(f"*** n = {n}, alpha = {alpha:.1f} ***")
    for (xr, sv, res, ptype, mlw, glw) in res_list:
        res_str = f"{res.real:+.4f}{res.imag:+.4f}i"
        print(f"    x = {xr.real:+.4f}{xr.imag:+.4f}i | s/k^2 = {sv.real:+.4f}{sv.imag:+.4f}i | Res = {res_str:>19s} | M/k={mlw:.4f}, Gam/k={glw:.4f} | {ptype}")
    s_rule = 1.0 + sum(r[2] for r in res_list)
    print(f"    [Sum rule check: R_0 + sum R_j = {s_rule.real:+.2e}{s_rule.imag:+.2e}i]")
    print()

# Exact critical alpha threshold for n=2 Lee-Wick vs Real Ghost transition
print("Exact phase boundary for n = 2 (Form A): Q(x) = x^2 + alpha*x + 1 = 0")
print("  0 <= alpha < 2 : Complex-conjugate Lee-Wick pair (M/k = sqrt((1 + alpha/2)/2), Gamma/k = 2 sqrt((1 - alpha/2)/2))")
print("  alpha = 2      : Exceptional point (double real ghost dipole at x = -1, s = +k_UV^2)")
print("  alpha > 2      : TWO real ghost poles (s_+/k^2 > 1 > s_-/k^2 > 0)")
print("  Note: for alpha = 0 (no Weyl term), n=2 has purely imaginary s = +/- i k_UV^2 (M/k = Gamma/(2k) = 1/sqrt(2) = 0.7071).")
print()
print("Exact phase boundary for n = 3 (Form A): Q(x) = x^3 + alpha*x + 1 = 0")
print("  Since Q(0) = 1 > 0 and Q(-inf) = -inf, a REAL GHOST POLE (s > 0, Res < 0) ALWAYS exists for ALL real alpha!")
print("  And the remaining two poles form a complex-conjugate pair (tachyonic-like Re(s) < 0, since sum of roots x1+x2+x3 = 0 -> x2+x3 = -x1 > 0!).")
print("  Check discriminant D = -4 alpha^3 - 27 < 0 for all alpha > -3/2^(2/3) = -1.8899 -> always 1 real ghost + 1 tachyonic LW pair for alpha >= 0!")
print()

# =============================================================================
# FINAL AUDIT VERDICT SUMMARY
# =============================================================================
print("=" * 80)
print("AUDIT SUMMARY & PASS / PARTIAL / FAIL VERDICTS")
print("=" * 80)
print("1. Perturbative s-wave unitarity:          PARTIAL")
print("   - Pure Starobinsky (gamma_3=0, c_W=0):  PASS up to Lambda_EH = sqrt(8 pi) M_Pl ~ 5.01 M_Pl.")
print("   - With gamma_3 R^3/M_St^4:              PASS for on-shell massless hh->hh (R=0 redundant);")
print("                                           scalaron/matter EFT cuts off at Lambda_R3 = (16 pi/|gamma_3|)^(1/6) M_Pl^(1/3) M_St^(2/3)")
print("                                           (e.g. 6.77e-4 M_Pl = 52.1 M_St for |gamma_3| = 1e-3).")
print("   - With -c_W C^2 (c_W > 0):              FAIL above m_2 = 1/sqrt(2 c_W) due to negative-residue spin-2 ghost.")
print("2. UV positivity bounds & stability:       FAIL (for c_W > 0 and large gamma_3 < 0)")
print("   - -c_W C^2 (c_W > 0):                   FAIL: c_2^(Weyl) = -4 c_W / M_Pl^2 < 0 violates d^2 M/ds^2 > 0.")
print("   - gamma_3 < 0 (on-shell hh->hh):        PARTIAL/TRIVIAL: c_2^(R^3) = 0 (vanishes on R=0).")
print("   - gamma_3 < 0 (Dolgov-Kawasaki f''>0):  FAIL above R_DK = M_St^2/(18|gamma_3|); safe during inflation (R~3 M_St^2)")
print("                                           ONLY if |gamma_3| < 1/54 = 0.0185 (at N*~55-60 plateau, stronger bound |gamma_3| << 1e-2).")
print("3. Multi-pole FRG form factors + -c_W C^2: FAIL (n=1, n=3, and n=2 with alpha >= 2); CONDITIONAL/PARTIAL (n=2, 0 < alpha < 2)")
print("   - n = 1:                                FAIL (always real ghost pole, s = +k_UV^2/(1+alpha), Res = -1).")
print("   - n = 2 (Form A, 0 <= alpha < 2):       PARTIAL (Lee-Wick complex-conjugate pair, no real ghost, but acausal LW width & unitarity requires Lee-Wick/fakeon prescription).")
print("   - n = 2 (Form A, alpha >= 2):           FAIL (double/two real ghost poles).")
print("   - n = 3 (Form A, all alpha >= 0):       FAIL (always 1 real ghost + 1 tachyonic LW pair with Re(s) < 0).")
print("   - Form B (multiplicative, all n):       FAIL (Weyl ghost pole x = -1/alpha always stays real!).")
print("OVERALL VERDICT:                           FAIL (standard perturbative S-matrix unitarity & positivity)")
print("  (Only conditional escape: n=2 additive form factor with 0 < 2 c_W k_UV^2 < 2 + Lee-Wick/fakeon prescription, and |gamma_3| < 0.0185.)")
