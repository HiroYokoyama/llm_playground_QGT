#!/usr/bin/env python3
"""
ICSF-HTN Wave 16 Agent 10:
Unified Effective Action & Cross-Sector Parameter Consistency Auditor v2
Pure local Python (numpy / scipy / sympy). No network calls.
"""

import json
import math
import numpy as np
import sympy as sp

# ==============================================================================
# 0. Fundamental constants & unit conversions (hbar = c = k_B = 1)
# ==============================================================================
# CODATA 2018/2022 standard values (for physical GeV / meter display)
M_P_GeV = 1.220910e19       # Unreduced Planck mass G^(-1/2) [GeV]
ell_P_m = 1.616255e-35      # Unreduced Planck length G^(1/2) [m]
sqrt_8pi = math.sqrt(8.0 * math.pi)
M_Pl_GeV = M_P_GeV / sqrt_8pi       # Reduced Planck mass (8 pi G)^(-1/2) [GeV]
ell_Pl_m = ell_P_m * sqrt_8pi       # Reduced Planck length (8 pi G)^(1/2) [m]

print("=" * 80)
print("0. UNIT NORMALIZATION: REDUCED M_Pl vs UNREDUCED M_P")
print("=" * 80)
print(f"sqrt(8*pi)        = {sqrt_8pi:.10f}")
print(f"8*pi              = {8.0*math.pi:.10f}")
print(f"M_P  = G^(-1/2)   = {M_P_GeV:.6e} GeV  = {sqrt_8pi:.6f} M_Pl")
print(f"M_Pl = (8piG)^-1/2= {M_Pl_GeV:.6e} GeV  = {1/sqrt_8pi:.6f} M_P")
print(f"ell_P  = G^(1/2)  = {ell_P_m:.6e} m    = {1/sqrt_8pi:.6f} ell_Pl")
print(f"ell_Pl = (8piG)^1/2= {ell_Pl_m:.6e} m   = {sqrt_8pi:.6f} ell_P")
print(f"G_N = ell_P^2     = ell_Pl^2 / (8*pi)  = {1.0/(8.0*math.pi):.10f} ell_Pl^2")

# ==============================================================================
# 1. Input Anchors (Waves 1-15)
# ==============================================================================
# UV FRG
a_1 = 0.1
c_p = 0.2686
M_eff_MPl = 1.2315e-5       # Starobinsky scalaron mass M_St = M_eff [M_Pl]
n_s = 0.964156
r_tensor = 0.003719
g_W_lo, g_W_hi = 8.35, 8.58
m2_lo_MPl, m2_hi_MPl = 8.0, 8.2
m2_mid_MPl = 0.5 * (m2_lo_MPl + m2_hi_MPl)
c_R_kinf = 1.2e-2
starobinsky_gap = 5.0e8
alpha_BD_6 = 1.7985
P_raw = 0.0797

# Causal Sets
km_ell_eps_lo, km_ell_eps_hi = 1.64, 1.70
km_ell_eps_mid = 0.5 * (km_ell_eps_lo + km_ell_eps_hi)
N_neg_gauss_tau = 0.18040
eps_opt = 0.040

# Lorentzian Cosmology
sigma_crit_MPl2 = 1.553655e10   # [M_Pl^-2]
delta_ns_1loop = 2.0e-14
beta_s = -2.2008e-5
delta_fNL_1f = 2.76e-6
delta_fNL_2f = 9.86e-4

# Regular Black Holes
r_core_MM = 1.31
m_core_MM = 0.66
K_core_MM = 4.07
# F_5^PF: M_crit = (5/4) ell_BH

# HTN / Baby Universe
chi_TN = 4
F_Petz = 0.99446

# 2026-2040 Forecasts
R0_pop_coh = 0.0201
R0_pop_incoh = 0.1279
lnB_echo_R0_005 = 99.55

# ==============================================================================
# 2. Five-Scale Mapping (ell_Pl, ell_CS, M_St^-1, m_2^-1, ell_BH)
# ==============================================================================
print("\n" + "=" * 80)
print("1. FIVE FUNDAMENTAL SCALES IN BOTH REDUCED (M_Pl, ell_Pl) & UNREDUCED (M_P, ell_P)")
print("=" * 80)

# M_St^-1
ell_St_ellPl = 1.0 / M_eff_MPl
M_St_MP = M_eff_MPl / sqrt_8pi
ell_St_ellP = 1.0 / M_St_MP

# m_2^-1 (using midpoint 8.1 M_Pl and range [8.0, 8.2])
ell_m2_mid_ellPl = 1.0 / m2_mid_MPl
ell_m2_lo_ellPl = 1.0 / m2_hi_MPl
ell_m2_hi_ellPl = 1.0 / m2_lo_MPl
m2_mid_MP = m2_mid_MPl / sqrt_8pi
ell_m2_mid_ellP = 1.0 / m2_mid_MP

# ell_CS via Bridge 3: k_match * ell_eps in [1.64, 1.70] matched to k_match = m_2
ell_CS_lo_ellPl = km_ell_eps_lo / m2_hi_MPl
ell_CS_hi_ellPl = km_ell_eps_hi / m2_lo_MPl
ell_CS_mid_ellPl = km_ell_eps_mid / m2_mid_MPl
ell_CS_lo_ellP = ell_CS_lo_ellPl * sqrt_8pi
ell_CS_hi_ellP = ell_CS_hi_ellPl * sqrt_8pi
ell_CS_mid_ellP = ell_CS_mid_ellPl * sqrt_8pi

# ell_BH from MM -> F_5^PF mapping (if ell_MM = ell_P vs ell_Pl)
ratio_ellBH_ellMM = (24.0 / K_core_MM) ** 0.25
# Also check alternative: if k_match = M_St
ell_CS_St_ellPl = km_ell_eps_mid / M_eff_MPl

# Lorentzian wavepacket scale sigma_crit^(-1/2)
M_wp_MPl = sigma_crit_MPl2 ** (-0.5)
ell_wp_ellPl = sigma_crit_MPl2 ** 0.5

scales = [
    ("ell_Pl (reduced)", 1.0, 1.0, 1.0 / sqrt_8pi, sqrt_8pi, M_Pl_GeV, ell_Pl_m),
    ("ell_P  (unreduced)", sqrt_8pi, 1.0 / sqrt_8pi, 1.0, 1.0, M_P_GeV, ell_P_m),
    ("m_2^-1 (SM FRG, 8.1 M_Pl)", m2_mid_MPl, ell_m2_mid_ellPl, m2_mid_MP, ell_m2_mid_ellP, m2_mid_MPl * M_Pl_GeV, ell_m2_mid_ellPl * ell_Pl_m),
    ("ell_CS (Bridge 3, k=m_2)", 1.0 / ell_CS_mid_ellPl, ell_CS_mid_ellPl, 1.0 / ell_CS_mid_ellP, ell_CS_mid_ellP, M_Pl_GeV / ell_CS_mid_ellPl, ell_CS_mid_ellPl * ell_Pl_m),
    ("ell_BH (F5^PF, ell_MM=ell_P)", 1.0 / (ratio_ellBH_ellMM / sqrt_8pi), ratio_ellBH_ellMM / sqrt_8pi, 1.0 / ratio_ellBH_ellMM, ratio_ellBH_ellMM, M_P_GeV / ratio_ellBH_ellMM, ratio_ellBH_ellMM * ell_P_m),
    ("ell_BH (F5^PF, ell_MM=ell_Pl)", 1.0 / ratio_ellBH_ellMM, ratio_ellBH_ellMM, 1.0 / (ratio_ellBH_ellMM * sqrt_8pi), ratio_ellBH_ellMM * sqrt_8pi, M_Pl_GeV / ratio_ellBH_ellMM, ratio_ellBH_ellMM * ell_Pl_m),
    ("M_St^-1 (Pade [1/1] M_eff)", M_eff_MPl, ell_St_ellPl, M_St_MP, ell_St_ellP, M_eff_MPl * M_Pl_GeV, ell_St_ellPl * ell_Pl_m),
    ("sigma_crit^(1/2) (Lor. cosmo)", M_wp_MPl, ell_wp_ellPl, M_wp_MPl / sqrt_8pi, ell_wp_ellPl / sqrt_8pi, M_wp_MPl * M_Pl_GeV, ell_wp_ellPl * ell_Pl_m),
]

header = f"{'Scale':<31} | {'M [M_Pl]':>11} | {'ell [ell_Pl]':>12} | {'M [M_P]':>11} | {'ell [ell_P]':>11} | {'M [GeV]':>11} | {'ell [m]':>11}"
print(header)
print("-" * len(header))
for name, mmpl, lmpl, mmp, lmp, mgev, lm in scales:
    print(f"{name:<31} | {mmpl:>11.4e} | {lmpl:>12.4e} | {mmp:>11.4e} | {lmp:>11.4e} | {mgev:>11.4e} | {lm:>11.4e}")

# Starobinsky R^2 coupling & gap check
c_R_St_12 = 1.0 / (12.0 * M_eff_MPl**2)  # S = int d^4x sqrt(-g) (M_Pl^2/2 R + c_R R^2) -> M_St^2 = M_Pl^2/(12 c_R)
c_R_St_6  = 1.0 / (6.0  * M_eff_MPl**2)  # Alternative convention S = int (M_Pl^2/2)(R + R^2/(6 M^2)) -> c_R = M_Pl^2/(12 M^2)
print("\n--- Starobinsky R^2 coupling & FRG gap check ---")
print(f"c_R(Starobinsky) = M_Pl^2 / (12 M_eff^2) = {c_R_St_12:.4e} (matches prompt's ~5e8 gap!)")
print(f"c_R(Starobinsky) / c_R(k_inf=1.2e-2)     = {c_R_St_12 / c_R_kinf:.4e} ({math.log10(c_R_St_12/c_R_kinf):.2f} decades)")
print(f"Check sigma_crit / M_eff^-2              = {sigma_crit_MPl2 * M_eff_MPl**2:.6f}")
print(f"Check sqrt(sigma_crit) * M_eff           = {math.sqrt(sigma_crit_MPl2) * M_eff_MPl:.6f}")
print(f"Check M_eff / (sigma_crit^-1/2)          = {M_eff_MPl / M_wp_MPl:.6f}")
print(f"Check Starobinsky N_e from r=0.003719    = {math.sqrt(12.0 / r_tensor):.4f} e-folds")
N_e_from_r = math.sqrt(12.0 / r_tensor)
print(f"Standard n_s(N_e={N_e_from_r:.2f}) = 1-2/N_e   = {1.0 - 2.0/N_e_from_r:.6f} vs Pade [1/1] n_s = {n_s:.6f} (delta = {n_s - (1-2/N_e_from_r):+.6f})")

# ==============================================================================
# 3. Symbolic & Numeric Bridge Audit
# ==============================================================================
print("\n" + "=" * 80)
print("2A. BRIDGE 3 (k_match * ell_eps) -> SM FRG m_2 -> ell_CS & LW POLE MASS M_LW")
print("=" * 80)

k_match, ell_eps, m_2, zeta_4 = sp.symbols('k_match ell_eps m_2 zeta_4', positive=True)
kappa = sp.symbols('kappa', positive=True)  # kappa = k_match * ell_eps
ell_eps_expr = kappa / k_match
M_LW_expr = sp.sqrt(zeta_4) / ell_eps_expr
print(f"Symbolic: ell_eps = {ell_eps_expr}")
print(f"Symbolic: M_LW = |zeta_4|^(1/2) / ell_eps = {sp.simplify(M_LW_expr)}")
zeta4_for_m2 = sp.solve(sp.Eq(M_LW_expr.subs(k_match, m_2), m_2), zeta_4)[0]
print(f"Symbolic: M_LW = m_2 requires |zeta_4| = {zeta4_for_m2}")

print(f"\nNumeric (k_match = m_2 in [{m2_lo_MPl}, {m2_hi_MPl}] M_Pl, kappa in [{km_ell_eps_lo}, {km_ell_eps_hi}]):")
print(f"  ell_eps [ell_Pl] = [{ell_CS_lo_ellPl:.5f}, {ell_CS_hi_ellPl:.5f}] (mid {ell_CS_mid_ellPl:.5f} ell_Pl)")
print(f"  ell_eps [ell_P]  = [{ell_CS_lo_ellP:.5f}, {ell_CS_hi_ellP:.5f}] (mid {ell_CS_mid_ellP:.5f} ell_P)  <-- EXACT O(1) ell_P!")
print(f"  Note: M_LW / m_2 = |zeta_4|^(1/2) / kappa = |zeta_4|^(1/2) / {km_ell_eps_mid:.2f}")
print(f"  Required |zeta_4| for M_LW = m_2: [{km_ell_eps_lo**2:.4f}, {km_ell_eps_hi**2:.4f}] (mid {km_ell_eps_mid**2:.4f})")

print("\n  M_LW benchmark table across candidate |zeta_4| values (at k_match=m_2=8.1 M_Pl, kappa=1.67):")
z4_candidates = [
    ("1.0 (unit benchmark)", 1.0),
    ("alpha_BD^(6) = 1.7985", alpha_BD_6),
    ("kappa^2 = 2.7889 (exact M_LW=m_2)", km_ell_eps_mid**2),
    ("4/pi^2 = 0.4053 (BD coeff scale)", 4.0 / math.pi**2),
    ("1/alpha_BD^(6) = 0.5560", 1.0 / alpha_BD_6),
    ("eps_opt = 0.040", eps_opt),
    ("P_raw = 0.0797", P_raw),
]
for label, z4 in z4_candidates:
    mlw_MPl = math.sqrt(z4) / ell_CS_mid_ellPl
    mlw_MP = mlw_MPl / sqrt_8pi
    ratio_m2 = mlw_MPl / m2_mid_MPl
    print(f"    |zeta_4|={label:<34} -> M_LW = {mlw_MPl:7.4f} M_Pl = {mlw_MP:6.4f} M_P  (M_LW/m_2 = {ratio_m2:.4f})")

# Check if SM FRG m_2 -> ell_CS works with M_St instead
print(f"\n  Alternative check: if k_match = M_St = {M_eff_MPl:.4e} M_Pl:")
print(f"    ell_eps = {ell_CS_St_ellPl:.4e} ell_Pl = {ell_CS_St_ellPl/sqrt_8pi:.4e} ell_P  ({math.log10(ell_CS_St_ellPl/sqrt_8pi):.2f} decades above ell_P!)")

# Check g_W* -> m_2^2 relation in quadratic gravity (m_2^2 = M_Pl^2 / (2 alpha_W) or similar)
print("\n--- SM FRG g_W* vs m_2 consistency note ---")
for gW in (g_W_lo, 0.5*(g_W_lo+g_W_hi), g_W_hi):
    # Standard quadratic gravity: m_2^2 = (16 pi G)^-1 * (1/c_2) = (M_Pl^2 / 2) * g_W or M_Pl^2 / g_W
    m2_from_gW_inv = math.sqrt(1.0 / (2.0 * gW))
    m2_from_gW_lin = math.sqrt(gW)
    print(f"  g_W* = {gW:.2f}: sqrt(g_W*) = {m2_from_gW_lin:.4f} M_Pl | (2 g_W*)^(-1/2) = {m2_from_gW_inv:.4f} M_Pl | m_2^2/g_W* = {m2_mid_MPl**2/gW:.4f}")

print("\n" + "=" * 80)
print("2B. MM EVAPORATING CORE <-> F_5^PF CORE CURVATURE (ell_BH / ell_MM)")
print("=" * 80)
K_core_s, ell_BH_s, ell_MM_s = sp.symbols('K_core ell_BH ell_MM', positive=True)
eq_K = sp.Eq(K_core_s / ell_MM_s**4, 24 / ell_BH_s**4)
ratio_expr = sp.solve(eq_K, ell_BH_s / ell_MM_s)
print(f"Symbolic: K_crit = K_core / ell_MM^4 = 24 / ell_BH^4")
print(f"Symbolic: ell_BH / ell_MM = (24 / K_core)^(1/4)")
print(f"Numeric (K_core = {K_core_MM}):")
print(f"  ell_BH / ell_MM = (24 / {K_core_MM})^(1/4) = {ratio_ellBH_ellMM:.6f}")
print(f"  Check: 24 / ({ratio_ellBH_ellMM:.6f})^4 = {24.0 / ratio_ellBH_ellMM**4:.6f}")
# Check MM geometric self-consistency
print(f"\nMM core self-consistency checks (dimensionless MM units):")
print(f"  r_core = {r_core_MM}, m_core = {m_core_MM}, 2*m_core/r_core = {2*m_core_MM/r_core_MM:.4f} (near extremal 1.0!)")
print(f"  If pure dS with ell_dS = r_core: K_dS = 24/r_core^4 = {24/r_core_MM**4:.4f} (vs K_core = {K_core_MM}, ratio = {(24/r_core_MM**4)/K_core_MM:.4f})")
print(f"  Implied dS radius ell_dS = (24/K_core)^(1/4) = {ratio_ellBH_ellMM:.4f} = ell_BH/ell_MM")
print(f"  If pure Hayward f(r) = 1 - 2m r^2 / (r^3 + 2 m ell^2): at extremality r_ext = sqrt(3)*ell? Wait:")
# Check Hayward extremality exactly with SymPy!
r_s, m_s, l_s = sp.symbols('r m l', positive=True)
f_Hay = 1 - 2*m_s*r_s**2 / (r_s**3 + 2*m_s*l_s**2)
sol_Hay = sp.solve([f_Hay, sp.diff(f_Hay, r_s)], [r_s, m_s], dict=True)
print(f"  Exact Hayward extremality: {sol_Hay}")
r_Hay_ext = float(sol_Hay[0][r_s].subs(l_s, 1))
m_Hay_ext = float(sol_Hay[0][m_s].subs(l_s, 1))
print(f"    Numeric (ell=1): r_ext = sqrt(3) = {r_Hay_ext:.6f}, m_ext = 3*sqrt(3)/4 = {m_Hay_ext:.6f}")
print(f"    Ratio r_core_MM / r_Hay_ext = {r_core_MM / r_Hay_ext:.4f}, m_core_MM / m_Hay_ext = {m_core_MM / m_Hay_ext:.4f}")
print(f"    Hayward K(0) = 24/ell^4 -> with ell = ell_BH/ell_MM = {ratio_ellBH_ellMM:.4f}, r_ext = {ratio_ellBH_ellMM*r_Hay_ext:.4f}")

# Check F_5^PF M_crit = 5/4 ell
print(f"\nF_5^PF M_crit = (5/4) * ell_BH:")
M_crit_ellBH = 5.0 / 4.0
print(f"  In unreduced Planck units (if ell_BH = ell_P):  M_crit = {M_crit_ellBH:.4f} M_P  = {M_crit_ellBH*sqrt_8pi:.4f} M_Pl")
print(f"  In unreduced Planck units (if ell_BH = {ratio_ellBH_ellMM:.4f} ell_P): M_crit = {M_crit_ellBH*ratio_ellBH_ellMM:.4f} M_P = {M_crit_ellBH*ratio_ellBH_ellMM*sqrt_8pi:.4f} M_Pl")
print(f"  In reduced Planck units   (if ell_BH = ell_Pl): M_crit = {M_crit_ellBH*sqrt_8pi:.4f} M_P  = {M_crit_ellBH*8*math.pi:.4f} M_Pl")
print(f"  Compare K_max drop: for 30 M_sun BH, K_Schw(r_s) ~ 48 G^2 M^2 / r_s^6 = 3/(4 G^4 M^4).")
M_30Msun_MP = 30.0 * 1.98847e30 / 2.176434e-8
K_Schw_rs = 0.75 / (M_30Msun_MP**4)
print(f"    M = 30 M_sun = {M_30Msun_MP:.4e} M_P -> K_Schw(r_s) = {K_Schw_rs:.4e} ell_P^-4")
print(f"    (Compare F_5^PF K(0)=24/ell_BH^4 = {24.0:.2f} ell_P^-4; ratio K_PF/K_Schw(r_s) = {24/K_Schw_rs:.4e})")
print(f"    Note: for K_max drop > 10^38x vs Schwarzschild singularity/cutoff, that compares finite K(0) ~ O(1) ell_BH^-4 to a sub-Planckian/classical singular scale.")

print("\n" + "=" * 80)
print("2C. REMNANT BEKENSTEIN ENTROPY vs chi=4 TN CAPACITY & ECHO FLOOR R_0 >= 0.0201")
print("=" * 80)
ln_chi = math.log(chi_TN)
print(f"chi = {chi_TN} -> ln(chi) = {ln_chi:.6f} nats/bond = {math.log2(chi_TN):.1f} bits/bond")
print(f"S_BH(M_crit) = pi * r_crit^2 / G_N = pi * (r_crit/ell_P)^2 = 8*pi^2 * (r_crit/ell_Pl)^2")

cases_S = [
    ("r_crit = ell_BH = ell_P", 1.0),
    ("r_crit = 1.25 ell_P (M_crit=5/4)", 1.25),
    ("r_crit = 1.31 ell_P (MM r_core)", 1.31),
    ("r_crit = 1.558 ell_P (MM->F5^PF ell_BH)", ratio_ellBH_ellMM),
    ("r_crit = 1.732 ell_P (Hayward sqrt(3) ell_P)", math.sqrt(3.0)),
    ("r_crit = 2.50 ell_P (2 M_crit = 5/2 ell_P)", 2.50),
    ("r_crit = ell_Pl = sqrt(8pi) ell_P", sqrt_8pi),
    ("r_crit = 1.558 ell_Pl", ratio_ellBH_ellMM * sqrt_8pi),
    ("r_crit = 2.50 ell_Pl", 2.50 * sqrt_8pi),
]
print(f"\n  {'Case':<44} | {'r_crit/ell_P':>12} | {'S_BH [nats]':>11} | {'S_BH [bits]':>11} | {'N_bonds(chi=4)':>14}")
print("  " + "-" * 104)
for label, rc_ellP in cases_S:
    S_nat = math.pi * rc_ellP**2
    S_bit = S_nat / math.log(2.0)
    N_bonds = S_nat / ln_chi
    print(f"  {label:<44} | {rc_ellP:>12.4f} | {S_nat:>11.4f} | {S_bit:>11.4f} | {N_bonds:>14.4f}")

print(f"\n  Check Petz fidelity F_Petz = {F_Petz}: deficit 1 - F_Petz = {1-F_Petz:.5f}")
print(f"  Wait: for a single chi=4 bond (S=ln4=1.386), error ~ exp(-S) = 0.25; for N=4 bonds (S=5.55), exp(-S) = {math.exp(-4*ln_chi):.5f} ~ 1-F_Petz = {1-F_Petz:.5f}!")
N_for_Petz = -math.log(1.0 - F_Petz) / ln_chi
S_for_Petz = -math.log(1.0 - F_Petz)
r_crit_for_Petz_ellP = math.sqrt(S_for_Petz / math.pi)
print(f"  Exact S_Petz = -ln(1 - F_Petz) = {S_for_Petz:.4f} nats -> N_bonds(chi=4) = {N_for_Petz:.4f} -> r_crit = {r_crit_for_Petz_ellP:.4f} ell_P = {r_crit_for_Petz_ellP/sqrt_8pi:.4f} ell_Pl")
print(f"  REMARKABLE: r_crit ~ 1.285 ell_P matches MM r_core = 1.31 ell_P & M_crit = 1.25 ell_P to within ~2-3%!")

print(f"\n--- Boltzmann echo floor R_0 >= {R0_pop_coh} (coherent 5-yr ET+CE) vs ell_BH / ell_Pl ---")
print("  Note: Prompt does not supply the Wave 14/15 exact formula R_0(ell_BH/M). Testing standard ansatze:")
M_30_ellP = M_30Msun_MP
M_30_ellPl = M_30_ellP / sqrt_8pi
r_s_30_ellP = 2.0 * M_30_ellP
r_s_30_ellPl = 2.0 * M_30_ellPl
print(f"  Reference astrophysical BBH: M = 30 M_sun = {M_30_ellP:.3e} M_P = {M_30_ellPl:.3e} M_Pl")
print(f"    r_s = 2 G M = {r_s_30_ellP:.3e} ell_P = {r_s_30_ellPl:.3e} ell_Pl")

print(f"\n  (i) Power-law horizon-shift ansatz R_0 = (ell_BH / r_s)^p for M = 30 M_sun:")
for p in (1, 2):
    ell_req_ellP = (R0_pop_coh ** (1.0 / p)) * r_s_30_ellP
    ell_req_ellPl = ell_req_ellP / sqrt_8pi
    R0_if_Planck = (1.0 / r_s_30_ellP) ** p
    print(f"    p={p}: requires ell_BH/ell_Pl = {ell_req_ellPl:.3e} ({math.log10(ell_req_ellPl):.2f} decades above ell_Pl!) | if ell_BH=ell_P: R_0 = {R0_if_Planck:.3e}")

print(f"\n  (ii) Boltzmann-factor ansatz R_0 = exp(-alpha * M / ell_BH) (or exp(-c * r_s / ell_BH)):")
for alpha_label, alpha_val in [("alpha=1", 1.0), ("alpha=2", 2.0)]:
    ell_req_ellPl = alpha_val * M_30_ellPl / (-math.log(R0_pop_coh))
    print(f"    {alpha_label}: requires ell_BH/ell_Pl = {ell_req_ellPl:.3e} ({math.log10(ell_req_ellPl):.2f} decades above ell_Pl!)")

print(f"\n  (iii) Purely quantum-horizon Boltzmann reflectivity R(w) = R_0 * exp(-|w| / (2 T_H)):")
print(f"    Here R_0 = O(1) is independent of ell_BH/r_s (only log-suppression in echo delay time Delta t ~ 2 M ln(r_s/ell_BH))!")
dt_echo_ratio = 2.0 * math.log(r_s_30_ellP / 1.0)
dt_echo_ratio_Pl = 2.0 * math.log(r_s_30_ellPl / 1.0)
print(f"    Echo delay factor 2 ln(r_s/ell_P)  = {dt_echo_ratio:.2f} (for ell_BH = ell_P)")
print(f"    Echo delay factor 2 ln(r_s/ell_Pl) = {dt_echo_ratio_Pl:.2f} (for ell_BH = ell_Pl)")
print(f"    For M = 30 M_sun (GM/c^3 = 1.477e-4 s), Delta t ~ {dt_echo_ratio * 2 * 1.477e-4 * 1000:.1f} ms")

print(f"\n  (iv) If R_0 = exp(-S_remnant / k) or (ell_BH / ell_Pl)^(-1) at remnant scale:")
print(f"    exp(-ln(1/R_0)) = {R0_pop_coh} -> ln(1/R_0) = {math.log(1/R0_pop_coh):.4f}")
print(f"    If R_0 = (ell_Pl / ell_BH) at Planck scale: ell_BH/ell_Pl = {1/R0_pop_coh:.2f}")
print(f"    If R_0 = (ell_BH / ell_Pl)^2 (for R_0 = 0.0201): ell_BH/ell_Pl = {math.sqrt(R0_pop_coh):.4f}")

# Save summary JSON
summary = {
    "unit_conversions": {
        "sqrt_8pi": sqrt_8pi,
        "M_Pl_GeV": M_Pl_GeV,
        "M_P_GeV": M_P_GeV,
        "ell_Pl_m": ell_Pl_m,
        "ell_P_m": ell_P_m,
    },
    "bridge_3_SM_FRG": {
        "ell_eps_ellPl_range": [ell_CS_lo_ellPl, ell_CS_hi_ellPl],
        "ell_eps_ellP_range": [ell_CS_lo_ellP, ell_CS_hi_ellP],
        "ell_eps_ellP_mid": ell_CS_mid_ellP,
        "zeta4_for_MLW_eq_m2": [km_ell_eps_lo**2, km_ell_eps_hi**2],
    },
    "MM_to_F5PF": {
        "ell_BH_over_ell_MM": ratio_ellBH_ellMM,
        "two_m_over_r_MM": 2 * m_core_MM / r_core_MM,
    },
    "TN_capacity": {
        "ln_chi": ln_chi,
        "S_Petz_effective": S_for_Petz,
        "N_bonds_Petz": N_for_Petz,
        "r_crit_for_Petz_ellP": r_crit_for_Petz_ellP,
    },
    "starobinsky_gap": {
        "c_R_Starobinsky": c_R_St_12,
        "c_R_kinf": c_R_kinf,
        "gap_factor": c_R_St_12 / c_R_kinf,
        "gap_decades": math.log10(c_R_St_12 / c_R_kinf),
    },
    "echo_tension_decades_power_law_p1": math.log10(R0_pop_coh * r_s_30_ellPl),
    "echo_tension_decades_power_law_p2": math.log10(math.sqrt(R0_pop_coh) * r_s_30_ellPl),
}
with open("audit_summary_v2.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSaved audit_summary_v2.json")
