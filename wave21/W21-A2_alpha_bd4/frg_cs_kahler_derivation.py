#!/usr/bin/env python3
"""
Wave 21 Agent 2 - Script 1:
Microscopic Derivation of Hyperbolic alpha-Attractor Parameter alpha (R_K = -2/(3*alpha))
from:
  (a) 4D Weyl-invariant / f(R) + C^2 FRG fixed-point scaling (g_W^* ~ 8.35-8.58, m_2 ~ 1.236-8.15 M_Pl)
      via conformal-mode kinetic mixing (Brans-Dicke / Einstein-frame transformation + 1-loop FRG beta terms).
  (b) 4D Causal-Set discrete volume/link-density fluctuation geometry (BD4 + M=6 ASS non-local scale).
  (c) Discrete geometric Poincare-disk targets alpha in {1/3, 2/3, 1, 4/3, 2, 7/3, 3}.

Pure local Python (numpy/scipy). No network calls.
"""

import numpy as np
from scipy import integrate, optimize

# =============================================================================
# 0. Fundamental conventions (reduced Planck units M_Pl = 1 unless noted)
# =============================================================================
M_PL_GEV = 2.435e18  # Reduced Planck mass in GeV

def kahler_curvature(alpha):
    """Ricci scalar of 2D Poincare disk K = -3*alpha*ln(1 - |Z|^2)."""
    return -2.0 / (3.0 * alpha)

def gaussian_curvature(alpha):
    """Gaussian curvature K_G = R_K / 2."""
    return -1.0 / (3.0 * alpha)

def brans_dicke_from_alpha(alpha):
    """
    Exact Einstein-frame equivalence for L = 0.5*[Phi R - (omega_BD/Phi)(dPhi)^2]:
      alpha = 1 + (2/3)*omega_BD  <=>  omega_BD = (3/2)*(alpha - 1)
    Note: pure f(R) (Starobinsky) has omega_BD = 0 => alpha = 1.
    """
    return 1.5 * (alpha - 1.0)

def alpha_from_brans_dicke(omega_bd):
    return 1.0 + (2.0 / 3.0) * omega_bd

def delta_mix_from_alpha(alpha):
    """
    Conformal-mode kinetic mixing shift delta_mix in:
      L = 0.5*(dchi)^2 - 0.5*(1 + delta_mix)*(dphi)^2 + (1/12)*(chi^2 - phi^2)*R
    => alpha = 1 / (1 + delta_mix)  <=>  delta_mix = 1/alpha - 1
    """
    return (1.0 / alpha) - 1.0

# =============================================================================
# 1. Part (a): 4D Weyl-invariant / f(R) + C^2 FRG Fixed-Point Scaling
# =============================================================================
def part_a_frg_analysis():
    print("=" * 80)
    print("PART (a): 4D WEYL-INVARIANT / f(R)+C^2 FRG FIXED-POINT KINETIC MIXING")
    print("=" * 80)

    gW_min, gW_max = 8.35, 8.58
    gW_mid = 0.5 * (gW_min + gW_max)
    m2_min, m2_max = 1.236, 8.15  # in M_Pl

    # Spin-2 mass relation in S = int sqrt(-g) [ (M_Pl^2/2) R - (1/(2 g_W^2)) C^2 ]
    # Linearized propagator: k^2 + k^4 / (g_W^2 M_Pl^2 / 2) => m_2 = g_W * M_Pl / sqrt(2)
    m2_from_gW_min = gW_min / np.sqrt(2.0)
    m2_from_gW_max = gW_max / np.sqrt(2.0)
    # Effective loop expansion parameter alpha_W / (4pi) = g_W^2 / (16 pi^2)
    eps_loop_min = gW_min**2 / (16.0 * np.pi**2)
    eps_loop_max = gW_max**2 / (16.0 * np.pi**2)
    alpha_W_min = gW_min**2 / (4.0 * np.pi)
    alpha_W_max = gW_max**2 / (4.0 * np.pi)

    print(f"Input FRG fixed-point Weyl coupling: g_W* in [{gW_min:.2f}, {gW_max:.2f}]")
    print(f"Input spin-2 mass range (Wave 20):   m_2  in [{m2_min:.3f}, {m2_max:.2f}] M_Pl")
    print(f"Tree-level m_2 = g_W*/sqrt(2) M_Pl:  [{m2_from_gW_min:.3f}, {m2_from_gW_max:.3f}] M_Pl (inside Wave 20 band)")
    print(f"Loop expansion param g_W*^2/(16pi^2): [{eps_loop_min:.4f}, {eps_loop_max:.4f}] (MARGINAL/NON-PERTURBATIVE!)")
    print(f"Fine-structure alpha_W = g_W*^2/(4pi): [{alpha_W_min:.3f}, {alpha_W_max:.3f}]")
    print()

    # Exact Tree-Level Theorem:
    # In 4D, sqrt(-g) C_{abcd} C^{abcd} is strictly Weyl-invariant under g_{ab} -> Omega^2 g_{ab}.
    # Therefore, tree-level conformal-mode kinetic mixing from C^2 is IDENTICALLY ZERO:
    #   omega_BD^(tree)(C^2) = 0  =>  alpha^(tree) = 1.000000,  R_K = -0.666667.
    print("Tree-level Weyl-invariance theorem in D=4:")
    print("  sqrt(-g) C_{abcd} C^{abcd} = sqrt(-g_tilde) C_tilde_{abcd} C_tilde^{abcd}")
    print("  => Exact tree-level C^2 contribution to omega_BD = 0 => alpha_tree = 1, R_K = -2/3.")
    print()

    # 1-Loop / FRG Quantum Corrections to Kinetic Mixing (Weyl Anomaly + Spin-2 Threshold):
    # In 4D quadratic gravity (Fradkin-Tseytlin 1982; Avramidi-Barvinsky 1985; Salvio-Strumia 2014):
    # 1-loop beta function for 1/g_W^2 (Weyl^2 coupling):
    #   d(g_W^2)/d(ln mu) = - (133/10) * g_W^4 / (16 pi^2)   [pure gravity]
    # Including N_s=1 real scalar (inflaton): delta b_W = +1/120:
    b_W_grav = 133.0 / 10.0
    b_W_scalar = 1.0 / 120.0
    b_W_tot = b_W_grav + b_W_scalar  # 1597/120 = 13.3083

    # Conformal (trace) anomaly coefficient 'c' (Weyl^2 anomaly) and 'a' (Euler/Gauss-Bonnet anomaly):
    # For pure graviton (spin-2) + 1 real scalar:
    #   c_scalar = 1/120, a_scalar = 1/360
    #   c_Weyl   = 199/30 (standard quadratic gravity), a_Weyl = 87/20 (Avramidi-Barvinsky / Fradkin-Tseytlin)
    # In the effective dilaton (Wess-Zumino) action for sigma = ln Omega:
    #   S_WZ = int d^4x sqrt(-g) [ - (a / (16pi^2)) ( (d sigma)^4 + ... ) + ... ]
    # At quadratic order in (d sigma), the anomaly contributes via running of the Planck mass / scalar wave-function
    # renormalization Z_phi. The quadratic gravity beta function for non-minimal coupling xi is (Salvio-Strumia 2014):
    #   (16 pi^2) d(xi)/d(ln mu) = (1 + 6 xi) * [ (lambda / 2) - (5/6) g_W^2 * ... ]
    # More specifically, in Salvio-Strumia (2014) Eq. (2.25), for pure gravity + 1 scalar with xi=0:
    #   (16 pi^2) beta_xi = (xi + 1/6) [ 6 lambda + ... ] - (10/3) (g_W^2 / ?) ...
    # Here we test three distinct, explicitly labeled FRG kinetic-mixing parameterizations:
    #   Model A1 (1-loop trace-anomaly / Z_phi dressing):
    #     delta_mix = (c_eff) * g_W^2 / (16 pi^2), with c_eff = 1 (unit benchmark) and c_eff = 1/6 (conformal)
    #     => alpha_A1 = 1 / (1 + c_eff * g_W^2 / (16 pi^2))
    #   Model A2 (Weyl-mode kinetic mixing via dimensionless ratio m_2 / M_Pl):
    #     Integrating out the spin-2 field at threshold m_2 induces a dim-6 operator
    #     c_6 (d phi)^2 R / m_2^2 => effective omega_BD_shift ~ (H_inf / m_2)^2
    #     (suppressed during inflation by (H_inf / m_2)^2 ~ 10^-11 to 10^-9!)
    #   Model A3 (Strong-coupling FRG fixed-point scaling, ansatz alpha = 1 / (1 + b_ratio)):
    #     Ratio of scalar anomalous dimension to Weyl beta function, or 3*alpha = 1 + 2*omega_BD.

    # Model A1:
    print("Model A1: 1-loop Weyl-squared dressing of scalar kinetic term (delta_mix = c_eff * g_W*^2 / (16 pi^2))")
    print(f"  {'c_eff':<14} {'g_W*':<6} {'delta_mix':<12} {'alpha':<10} {'3*alpha':<10} {'R_K':<10}")
    a1_rows = []
    for c_label, c_eff in [("1/6 (conf.)", 1.0/6.0), ("1/2", 0.5), ("1 (unit)", 1.0), ("133/10 (b_W)", 133.0/10.0)]:
        for gW in [gW_min, gW_mid, gW_max]:
            dmix = c_eff * gW**2 / (16.0 * np.pi**2)
            a_val = 1.0 / (1.0 + dmix)
            a1_rows.append((c_label, gW, dmix, a_val, 3.0*a_val, kahler_curvature(a_val)))
            print(f"  {c_label:<14} {gW:<6.2f} {dmix:<12.4f} {a_val:<10.4f} {3.0*a_val:<10.4f} {kahler_curvature(a_val):<10.4f}")
    print()

    # Check what c_eff is needed to hit exact alpha = 2/3, 1/3, 4/3, 2, 3 at g_W* = 8.465:
    print("Inverse test: required delta_mix (and c_eff at g_W* = 8.465) for discrete targets:")
    eps_mid = gW_mid**2 / (16.0 * np.pi**2)
    print(f"  g_W*^2/(16pi^2) = {eps_mid:.4f}")
    for a_t in [1.0/3.0, 2.0/3.0, 1.0, 4.0/3.0, 2.0, 7.0/3.0, 3.0]:
        dmix_t = delta_mix_from_alpha(a_t)
        c_req = dmix_t / eps_mid
        print(f"  alpha={a_t:.4f} (3a={3*a_t:.0f}): delta_mix={dmix_t:+.4f}, c_eff_req={c_req:+.4f}")
    print("  NOTE: c_eff = 1 at g_W*=8.465 gives alpha = {:.4f} (3a = {:.4f}), NOT an exact integer 3a!".format(
        1.0/(1.0+eps_mid), 3.0/(1.0+eps_mid)))
    print("  It lands closest to alpha = 2/3 (0.6667): {:.4f} vs 0.6667 (diff = {:.4f}, {:.2f}%).".format(
        1.0/(1.0+eps_mid), abs(1.0/(1.0+eps_mid) - 2.0/3.0), 100.0*abs(1.0/(1.0+eps_mid) - 2.0/3.0)/(2.0/3.0)))
    print()

    # Model A2: Heavy spin-2 EFT decoupling threshold (H_inf / m_2)^2
    H_inf_starobinsky = 5.5e-6  # in M_Pl (approx 1.34e13 GeV for alpha=1, N*=55)
    print("Model A2: Heavy spin-2 decoupling threshold shift |delta_alpha| ~ (H_inf / m_2)^2:")
    for m2 in [m2_min, m2_from_gW_min, m2_from_gW_max, m2_max]:
        shift = (H_inf_starobinsky / m2)**2
        print(f"  m_2 = {m2:.3f} M_Pl => (H_inf/m_2)^2 = {shift:.3e} (negligible; preserves alpha -> 1 to ~10^-11)")
    print()

    # Model A3: Effective R^2 + C^2 two-parameter FRG running (non-zero anomalous dimension eta_R)
    # In f(R) FRG (Reuter, Saueressig, Falls et al.), the dimensionless fixed-point coupling
    # g_2* of R^2 runs as f(R) ~ g_0* + g_1* R + g_2* R^2.
    # For pure R + (1/(6 m_0^2)) R^2, alpha = 1 independent of m_0!
    # Shifting alpha != 1 strictly requires a non-trivial kinetic term Z_phi != 0 or non-zero R^{3/2}/R^3 terms
    # or explicit conformal-mode mixing.
    print("Model A3: Pure f(R) scale-invariance check:")
    print("  For ANY quadratic R^2 coefficient beta > 0 in S = int sqrt(-g)[M_Pl^2 R/2 + beta R^2],")
    print("  alpha = 1 EXACTLY (independent of beta!). beta only sets the inflationary scale m_0 = M_Pl/sqrt(12 beta).")
    print("  To obtain alpha != 1 from 4D FRG, one MUST break the pure f(R) equivalence via:")
    print("    (i)  Conformal-mode kinetic mixing (omega_BD != 0 or delta_mix != 0),")
    print("    (ii) Non-perturbative R-anomalous dimension at the Weyl fixed point (g_W* ~ 8.35-8.58), OR")
    print("    (iii) Higher-order f(R) operators R^p with p != 2 (which alter the plateau shape, not just alpha).")
    print()

    return {
        "gW_range": (gW_min, gW_max),
        "m2_from_gW": (m2_from_gW_min, m2_from_gW_max),
        "eps_loop_range": (eps_loop_min, eps_loop_max),
        "alpha_A1_unit_mid": 1.0 / (1.0 + eps_mid),
        "alpha_A1_unit_range": (1.0 / (1.0 + eps_loop_max), 1.0 / (1.0 + eps_loop_min)),
        "a1_rows": a1_rows,
    }


# =============================================================================
# 2. Part (b): 4D Causal-Set Discrete Volume/Link-Density Fluctuation Geometry
# =============================================================================
def part_b_causal_set_analysis():
    print("=" * 80)
    print("PART (b): 4D CAUSAL-SET DISCRETE GEOMETRY (BD4 + M=6 ASS NON-LOCAL SCALE)")
    print("=" * 80)

    # Exact 4D Benincasa-Dowker (BD4) d'Alembertian coefficients (Benincasa & Dowker 2010, PRL 104, 181301):
    # B^(4) phi(x) = (4/sqrt(6)) l^-2 [ -phi(x) + sum_{k=0}^3 c_k sum_{y in L_k(x)} phi(y) ]
    # where c_0 = 1, c_1 = -9, c_2 = 16, c_3 = -8.
    bd4_prefactor = 4.0 / np.sqrt(6.0)
    c_bd4 = np.array([1.0, -9.0, 16.0, -8.0])
    # Verify zeroth-order sum rule: sum c_k = 0
    sum_c = np.sum(c_bd4)
    # L2 norm of BD4 coefficients governs Poisson fluctuation variance of B^(4):
    l2_norm_bd4 = np.sqrt(np.sum(c_bd4**2))
    # For the M=6 ASS (Aslan-Sorkin-Surya / Sorkin 2007 smeared BD4) scheme:
    # Smeared operator B_eps^(4) introduces a non-locality parameter epsilon = (l / l_k)^4 in d=4,
    # smearing over depth n_eff ~ 1/epsilon^(1/4).
    # In the ICSF-HTN notation M=6 refers to the 6-layer non-local truncation/smearing depth.
    M_ass = 6
    d_st = 4  # spacetime dimension

    print(f"BD4 operator prefactor (4/sqrt(6)): {bd4_prefactor:.6f}")
    print(f"BD4 layer coefficients c_k:         {c_bd4.tolist()}")
    print(f"BD4 zeroth-moment check sum(c_k):   {sum_c:.1f} (exact cancellation)")
    print(f"BD4 L2 noise-amplification norm:    ||c||_2 = {l2_norm_bd4:.4f} (sqrt(1+81+256+64) = sqrt(402))")
    print(f"ASS non-local depth M:              {M_ass}")
    print()

    # Discrete-continuum smeared BD4 Poisson variance reduction (Sorkin 2007):
    # For a causal set smeared over scale l_k = M * l_c, the volume inside a single smearing cell
    # scales as N_cell ~ M^4 (in d=4) and the fluctuation amplitude scales as:
    #   sigma(B_eps) / B_0 ~ ||c||_2 * sqrt(epsilon)  with epsilon = M^(-d) = 6^(-4) = 1/1296
    eps_ass = float(M_ass)**(-d_st)
    # Smeared variance per Planck volume (dimensionless fluctuation ratio):
    # Using standard Sorkin (2007) / Belenchia et al. (2015) variance scaling delta_B / M_Pl^2 ~ eps^(1/2) * ||c||_2
    sigma_B_rel = l2_norm_bd4 * np.sqrt(eps_ass)
    sigma_vol_M6 = 1.0 / np.sqrt(M_ass**d_st)  # 1/sqrt(6^4) = 1/36

    # Check effective non-locality scale l_k = M * l_c vs H_inf^-1:
    l_k_over_lPl = float(M_ass)  # if l_c = l_Pl
    H_inf = 5.5e-6  # M_Pl
    k_nl_ratio = H_inf * l_k_over_lPl

    print(f"ASS smearing parameter eps = M^(-4) = 6^(-4) = {eps_ass:.6e} (1/{M_ass**d_st})")
    print(f"Poisson volume fluctuation delta V / V = 1/sqrt(M^4) = {sigma_vol_M6:.6f} (1/{M_ass**2})")
    print(f"Smeared BD4 relative noise ||c||_2 * eps^(1/2) = {sigma_B_rel:.6f}")
    print(f"Non-local inflation suppression H_inf * l_NL (l_NL=6 l_Pl) = {k_nl_ratio:.3e}")
    print()

    # Exact Test of Candidate Causal-Set -> Kahler Curvature (alpha) Mappings:
    # In causal set theory, the continuum Kahler curvature R_K = -2/(3*alpha) is NOT fixed by
    # the BD4 action alone because BD4 only reproduces the Einstein-Hilbert action S_EH = (1/2) int sqrt(-g) R
    # (up to the discrete link density normalization).
    # However, several natural dimensionless ratios arise from (d=4, BD4, M=6):
    candidates = [
        ("1. Pure BD4 EH limit (omega_BD=0)",                  1.0,                                 "Exact continuum limit"),
        ("2. Volume-fluctuation dressing 1/(1 + dV/V)",        1.0 / (1.0 + sigma_vol_M6),          "dV/V = 1/36"),
        ("3. Link-density ratio 1/(1 + ||c||_2/M^2)",          1.0 / (1.0 + l2_norm_bd4 / M_ass**2),"||c||_2/36 = 0.5569"),
        ("4. ASS-to-spacetime dim ratio d/M = 4/6",            d_st / float(M_ass),                 "3*alpha = 2 (exact target!)"),
        ("5. Inverse ASS-to-spacetime dim M/d = 6/4",          float(M_ass) / d_st,                 "3*alpha = 4.5 (non-target)"),
        ("6. Bd4 layers / ASS depth = 3/6 = 1/2",              3.0 / float(M_ass),                  "3*alpha = 1.5 (non-target)"),
        ("7. Conformal/ASS ratio (1/3)*M = 2",                 float(M_ass) / 3.0,                  "3*alpha = 6 (exact target!)"),
        ("8. Smeared BD4 noise 1/(1 + ||c||_2*eps^1/2)",       1.0 / (1.0 + sigma_B_rel),           "sigma_B_rel = 0.5569"),
        ("9. Non-local F(Box/M^2) scaling 1/(1+(H*l_NL)^2)",   1.0 / (1.0 + k_nl_ratio**2),         "10^-9 shift (trivial)"),
    ]

    print("Candidate Causal-Set -> alpha mappings (exact evaluation):")
    print(f"  {'Mapping':<50} {'alpha':<9} {'3*alpha':<9} {'R_K':<9} {'Note'}")
    for name, a_val, note in candidates:
        print(f"  {name:<50} {a_val:<9.4f} {3*a_val:<9.4f} {kahler_curvature(a_val):<9.4f} {note}")

    print()
    print("Note on algebraic identity between candidates #3 and #8:")
    print(f"  ||c||_2 / M^2 = {l2_norm_bd4 / M_ass**2:.6f},  ||c||_2 * M^(-d/2) = {sigma_B_rel:.6f} (identical in d=4!).")
    print("  Resulting alpha = {:.4f} (3*alpha = {:.4f}, R_K = {:.4f}).".format(
        1.0/(1.0+sigma_B_rel), 3.0/(1.0+sigma_B_rel), kahler_curvature(1.0/(1.0+sigma_B_rel))))
    print("  Compare to FRG Model A1 (c_eff=1, g_W*=8.465): alpha = {:.4f}.".format(
        1.0/(1.0 + (8.465**2)/(16.0*np.pi**2))))
    print("  Compare to discrete target alpha = 2/3 = 0.6667: diff(CS #3/#8) = {:.4f} ({:.2f}%).".format(
        abs(1.0/(1.0+sigma_B_rel) - 2.0/3.0), 100*abs(1.0/(1.0+sigma_B_rel) - 2.0/3.0)/(2.0/3.0)))
    print()

    return {
        "bd4_l2_norm": l2_norm_bd4,
        "eps_ass": eps_ass,
        "sigma_vol_M6": sigma_vol_M6,
        "sigma_B_rel": sigma_B_rel,
        "alpha_cs_noise": 1.0 / (1.0 + sigma_B_rel),
        "alpha_cs_d_over_M": d_st / float(M_ass),
        "candidates": candidates,
    }


# =============================================================================
# 3. Part (c): Discrete Geometric Poincare-Disk Targets
# =============================================================================
def part_c_discrete_targets(frg_res, cs_res):
    print("=" * 80)
    print("PART (c): DISCRETE GEOMETRIC POINCARE-DISK TARGETS (7-DISK ATTRACTOR SET)")
    print("=" * 80)

    targets = [1.0/3.0, 2.0/3.0, 1.0, 4.0/3.0, 2.0, 7.0/3.0, 3.0]
    gW_mid = 0.5 * (frg_res["gW_range"][0] + frg_res["gW_range"][1])
    eps_mid = gW_mid**2 / (16.0 * np.pi**2)
    alpha_frg = frg_res["alpha_A1_unit_mid"]
    alpha_cs_n = cs_res["alpha_cs_noise"]

    print(f"  {'alpha':<8} {'3*alpha':<8} {'R_K':<9} {'K_G':<9} {'sqrt(6a)':<9} {'omega_BD':<9} {'delta_mix':<10} {'|a-a_FRG|':<10} {'|a-a_CS|'}")
    for a in targets:
        print(f"  {a:<8.4f} {3*a:<8.0f} {kahler_curvature(a):<9.4f} {gaussian_curvature(a):<9.4f} "
              f"{np.sqrt(6*a):<9.4f} {brans_dicke_from_alpha(a):<+9.4f} {delta_mix_from_alpha(a):<+10.4f} "
              f"{abs(a - alpha_frg):<10.4f} {abs(a - alpha_cs_n):<.4f}")
    print()

    # Check if FRG + CS noise benchmarks both cluster near alpha = 2/3!
    print("CROSS-SECTOR CONVERGENCE CHECK (non-exact, order-unity scaling):")
    print(f"  FRG Model A1 (c_eff=1, g_W* in [8.35, 8.58]): alpha in [{frg_res['alpha_A1_unit_range'][0]:.4f}, {frg_res['alpha_A1_unit_range'][1]:.4f}] (mid = {alpha_frg:.4f})")
    print(f"  Causal-Set BD4+M=6 noise (1/(1+||c||_2/M^2)): alpha = {alpha_cs_n:.4f}")
    print(f"  Discrete Poincare-disk target (3a=2, d/M=4/6): alpha = {2.0/3.0:.4f}")
    print(f"  Fractional spread between FRG_mid and CS_noise: {100*abs(alpha_frg - alpha_cs_n)/alpha_frg:.2f}%")
    print(f"  CRITICAL EPISTEMIC CAVEAT: Neither Model A1 (c_eff=1 is an ansatz) nor CS #3/#8 (factor-of-1")
    print(f"    dressing ansatz) is a parameter-free theorem. Pure tree-level 4D R+C^2 gives alpha = 1 exactly;")
    print(f"    the shift to alpha ~ 0.64-0.69 relies on an O(1) coupling/noise coefficient not yet derived")
    print(f"    from the full non-perturbative Wetterich equation or causal-set path sum.")
    print()

    return targets


if __name__ == "__main__":
    frg = part_a_frg_analysis()
    cs = part_b_causal_set_analysis()
    targets = part_c_discrete_targets(frg, cs)
