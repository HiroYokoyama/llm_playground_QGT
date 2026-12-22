#!/usr/bin/env python3
"""
Wave 27 Track A4: Hostile First-Principles Referee Audit of ICSF-HTN (post-Wave 26)
Quantitatively verifies every audit claim with exact physical constants (SI & Planck units).
"""
import math
import json

# Fundamental constants (CODATA 2018/2022)
c = 2.99792458e8            # m/s
G = 6.67430e-11             # m^3 kg^-1 s^-2
hbar = 1.054571817e-34      # J s
M_sun = 1.98847e30          # kg
eV = 1.602176634e-19        # J
GeV = 1e9 * eV

# Planck units (unreduced)
l_P = math.sqrt(hbar * G / c**3)
t_P = l_P / c
M_P = math.sqrt(hbar * c / G)
E_P_GeV = M_P * c**2 / GeV

# Reduced Planck units
M_P_red = M_P / math.sqrt(8 * math.pi)
E_P_red_GeV = M_P_red * c**2 / GeV
l_P_red = math.sqrt(8 * math.pi) * l_P

print("=" * 72)
print("1. NOVELTY & PATCHWORK AUDIT (STAROBINSKY vs BD4, SJ vs HaPPY)")
print("=" * 72)

# Starobinsky R^2 inflation: S = int sqrt(-g) [ (M_P_red^2 / 2) R + alpha_R R^2 ]
# Equivalently S = (M_P_red^2 / 2) int sqrt(-g) [ R + R^2 / (6 M_s^2) ]
# So alpha_R = M_P_red^2 / (12 M_s^2)
A_s = 2.1e-9  # Planck 2018 scalar amplitude
for N in [50, 55, 60]:
    n_s = 1.0 - 2.0 / N
    r = 12.0 / (N**2)
    # A_s = N^2 / (24 pi^2) * (M_s / M_P_red)^2
    M_s_over_MPred = math.sqrt(A_s * 24 * math.pi**2 / (N**2))
    alpha_R_red = 1.0 / (12.0 * M_s_over_MPred**2)
    # If defined with M_P^2 / (16 pi) instead of M_P_red^2 / 2: same! Because M_P_red^2 / 2 = 1 / (16 pi G)
    # If defined with unreduced M_P^2 * R^2 vs R^2/(6M^2) coefficient 1/(6M^2) = 2 alpha_R:
    M_s_GeV = M_s_over_MPred * E_P_red_GeV
    print(f"N={N}: n_s={n_s:.5f}, r={r:.5f}, M_s/M_P_red={M_s_over_MPred:.3e} "
          f"(M_s={M_s_GeV:.3e} GeV), alpha_R={alpha_R_red:.3e}")

# Compare Wave 26 stated alpha_R = 9.86e8 vs BD4 alpha_{R^2} = 0.1720
alpha_R_w26 = 9.86e8
alpha_BD4 = 0.1720
ratio = alpha_R_w26 / alpha_BD4
log10_ratio = math.log10(ratio)
print(f"\nRatio alpha_R(W26) / alpha_R2(BD4) = {ratio:.4e}")
print(f"log10(ratio) = {log10_ratio:.4f} orders of magnitude")
print(f"Wave 26 claim: 9.47 orders (discrepancy = {log10_ratio - 9.47:.4f} dex; note log10(2) = {math.log10(2):.4f})")
# Check what N corresponds to alpha_R = 9.86e8
M_s_over_MPred_w26 = 1.0 / math.sqrt(12.0 * alpha_R_w26)
N_implied = math.sqrt(A_s * 24 * math.pi**2) / M_s_over_MPred_w26
print(f"alpha_R=9.86e8 implies M_s = {M_s_over_MPred_w26 * E_P_red_GeV:.3e} GeV, "
      f"N={N_implied:.2f} (for A_s=2.1e-9), r={12.0/N_implied**2:.5f}")
# If alpha_R = 1/(12 (M/M_P_red)^2) vs 1/(6 (M/M_P_red)^2):
M_s_alt = 1.0 / math.sqrt(6.0 * alpha_R_w26)
N_alt = math.sqrt(A_s * 24 * math.pi**2) / M_s_alt
print(f"  [Check factor-of-2 convention alpha_R=M_P_red^2/(6M^2)]: "
      f"M_s={M_s_alt * E_P_red_GeV:.3e} GeV, N={N_alt:.2f}, r={12.0/N_alt**2:.5f}")

# SJ vacuum / HaPPY HTN bridge (W26-A2)
ln_chi_eff = 0.014
ln_2 = math.log(2.0)
chi_eff = math.exp(ln_chi_eff)
print(f"\nSJ Vacuum / HaPPY HTN Bridge (W26-A2):")
print(f"  ln(chi_eff) <= {ln_chi_eff:.4f} vs ln(2) = {ln_2:.6f}")
print(f"  chi_eff <= {chi_eff:.6f} (vs minimal qubit bond dim chi=2)")
print(f"  Entanglement fraction per link: {ln_chi_eff / ln_2 * 100:.2f}% of 1 qubit")
print(f"  Shortfall factor: {ln_2 / ln_chi_eff:.1f}x below minimal HaPPY tensor")
gamma_sj = 0.850
print(f"  Scaling exponent gamma = {gamma_sj:.3f} (area-law deficit = {1.0 - gamma_sj:.3f})")
print(f"  At R/l_0 = 1e10: (R/l_0)^(2*gamma) / (R/l_0)^2 = {(1e10)**(2*(gamma_sj-1)):.3e}")

print("\n" + "=" * 72)
print("2. HIDDEN ASSUMPTIONS & SCALE-SMUGGLING AUDIT (GW ECHOES & BR BH)")
print("=" * 72)

def echo_delay_ms(M_solar, chi=0.0, use_proper_lP=True, kerr_factor=False):
    """
    Compute GW echo delay time in ms.
    If use_proper_lP=True: coordinate distance delta_r ~ l_P^2 / (4 r_s),
      so ln(r_s / delta_r) ~ 2 ln(2 r_s / l_P) ~ 2 ln(M / M_P).
    If use_proper_lP=False: coordinate distance delta_r ~ l_P,
      so ln(r_s / delta_r) ~ ln(r_s / l_P).
    """
    M = M_solar * M_sun
    r_g = G * M / c**2
    t_g = G * M / c**3
    r_plus = r_g * (1.0 + math.sqrt(max(0.0, 1.0 - chi**2)))
    if use_proper_lP:
        # Proper distance delta = l_P => delta_r = delta^2 / (4 * r_plus) (Schwarzschild approx)
        ln_term = 2.0 * math.log(2.0 * r_plus / l_P)
    else:
        ln_term = math.log(r_plus / l_P)
    if kerr_factor and chi > 0:
        pref = 2.0 * t_g * (1.0 + 1.0 / math.sqrt(1.0 - chi**2))
    else:
        pref = 4.0 * t_g
    return pref * ln_term * 1e3

print("Echo delay predictions (ms) under different conventions:")
for name, M_s, chi in [
    ("GW150914-like (62 Msun, chi=0.67)", 62.0, 0.67),
    ("GW150914-like (62 Msun, chi=0.0)",  62.0, 0.0),
    ("65 Msun, chi=0.67",                 65.0, 0.67),
    ("65 Msun, chi=0.0",                  65.0, 0.0),
    ("30 Msun, chi=0.0",                  30.0, 0.0),
    ("10 Msun, chi=0.0",                  10.0, 0.0),
]:
    dt_schw_coord = echo_delay_ms(M_s, chi=0.0, use_proper_lP=False, kerr_factor=False)
    dt_schw_prop  = echo_delay_ms(M_s, chi=0.0, use_proper_lP=True,  kerr_factor=False)
    dt_kerr_coord = echo_delay_ms(M_s, chi=chi, use_proper_lP=False, kerr_factor=True)
    dt_kerr_prop  = echo_delay_ms(M_s, chi=chi, use_proper_lP=True,  kerr_factor=True)
    print(f"  {name}:")
    print(f"    Schw (coord l_P): {dt_schw_coord:.2f} ms | Schw (proper l_P): {dt_schw_prop:.2f} ms")
    if chi > 0:
        print(f"    Kerr (coord l_P): {dt_kerr_coord:.2f} ms | Kerr (proper l_P): {dt_kerr_prop:.2f} ms")

# Check exact mass that gives 108.99 ms and 127.90 ms under Schw proper l_P and coord l_P
print("\nReverse-engineering M_sun for 108.99 ms and 127.90 ms:")
for target_ms in [108.99, 127.90]:
    for label, prop, kerr, chi in [
        ("Schw coord l_P", False, False, 0.0),
        ("Schw proper l_P", True, False, 0.0),
        ("Kerr(0.67) coord l_P", False, True, 0.67),
        ("Kerr(0.67) proper l_P", True, True, 0.67),
    ]:
        # Bisection search for M_solar in [1, 200]
        lo, hi = 1.0, 200.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if echo_delay_ms(mid, chi=chi, use_proper_lP=prop, kerr_factor=kerr) < target_ms:
                lo = mid
            else:
                hi = mid
        print(f"  {target_ms:.2f} ms <- {label:22s}: M = {0.5*(lo+hi):.2f} M_sun")

# Bonanno-Reuter RG-improved BH audit
print("\nBonanno-Reuter RG-Improved BH Quantitative Audit (G(r) = G0 r^3 / [r^3 + w_tilde G0 (r + gamma G0 M)]):")
w_tilde = 118.0 / (15.0 * math.pi)  # standard Bonanno-Reuter (2000) value
gamma_br = 9.0 / 2.0               # standard Bonanno-Reuter (2000) value
print(f"  Standard BR parameters: omega_tilde = {w_tilde:.4f}, gamma = {gamma_br:.2f}")

for M_s in [10.0, 62.0, 65.0]:
    M = M_s * M_sun
    r_s = 2.0 * G * M / c**2
    ratio_lP_rs = l_P / r_s
    qnm_shift = ratio_lP_rs**2
    # Relative metric modification at r = r_s + delta_r (exterior)
    # delta G / G0 ~ - omega_tilde * l_P^2 * (r_s + gamma*r_s/2) / r_s^3 ~ - omega_tilde * (1 + gamma/2) * (l_P / r_s)^2
    rel_dG_ext = w_tilde * (1.0 + 0.5 * gamma_br) * (l_P / r_s)**2
    # Inner Cauchy horizon radius (for M >> M_P):
    # f(r) = 0 => r^3 + w_tilde*l_P^2*(r + gamma*G0*M/c^2) = (2 G0 M / c^2) * r^2
    # For r << r_s: r^2 ~ (w_tilde * gamma / 2) * l_P^2
    r_minus_lP = math.sqrt(w_tilde * gamma_br / 2.0)
    r_minus_m = r_minus_lP * l_P
    # Derivative f'(r) at r_minus:
    # Near r_minus, G(r) ~ r^3 / (w_tilde * gamma * l_P^2 * r_s/2)
    # so f(r) ~ 1 - (2 r^2) / (w_tilde * gamma * l_P^2)
    # Wait: that's the de Sitter core (r -> 0), so at r_minus:
    # f'(r_minus) ~ - 4 r_minus / (w_tilde * gamma * l_P^2) = - 2 / r_minus
    kappa_minus = 1.0 / r_minus_m  # in m^-1 (geometric units)
    tau_MI_s = 1.0 / (kappa_minus * c)
    # Exact check of f(r) at r = r_minus:
    x = r_minus_lP * l_P
    G_over_G0 = x**3 / (x**3 + w_tilde * l_P**2 * (x + 0.5 * gamma_br * r_s))
    f_at_rminus = 1.0 - G_over_G0 * r_s / x
    print(f"  M = {M_s:.0f} M_sun: r_s = {r_s/1e3:.2f} km, (l_P/r_s)^2 = {qnm_shift:.3e}")
    print(f"    Exterior |dG/G0| at r_s: {rel_dG_ext:.3e} (NO exterior barrier/mirror!)")
    print(f"    Inner horizon r_- ~ {r_minus_lP:.3f} l_P ({r_minus_m:.3e} m), f(r_-) check = {f_at_rminus:.3e}")
    print(f"    Inner surface gravity kappa_- ~ 1/r_- => mass-inflation timescale tau_MI ~ {tau_MI_s:.3e} s "
          f"(ratio tau_MI / 109ms = {tau_MI_s / 0.10899:.3e})")

# Note also the critical mass M_crit below which BR BH has NO horizon (remnant)
# From Bonanno-Reuter (2000), M_crit ~ 3.5 M_P
M_crit_BR = 3.5 * M_P / M_sun
print(f"  BR extremal remnant mass M_crit ~ 3.5 M_P ({3.5*M_P:.3e} kg = {M_crit_BR:.3e} M_sun)")

print("\n" + "=" * 72)
print("3. ACTION-LEVEL CONSISTENCY AUDIT (STAROBINSKY R^2 vs BR CORE vs BD4)")
print("=" * 72)

# Scalaron mass and Compton wavelength from alpha_R = 9.86e8
# S = int sqrt(-g) [ (M_P_red^2 / 2) R + alpha_R R^2 ], m_s^2 = M_P_red^2 / (12 alpha_R)
m_s_over_MPred = 1.0 / math.sqrt(12.0 * alpha_R_w26)
m_s_GeV = m_s_over_MPred * E_P_red_GeV
lambda_s_m = hbar * c / (m_s_GeV * GeV)
lambda_s_in_lP = lambda_s_m / l_P
lambda_s_in_lPred = lambda_s_m / l_P_red

print(f"Starobinsky alpha_R = {alpha_R_w26:.3e}:")
print(f"  Scalaron mass m_s = {m_s_GeV:.3e} GeV ({m_s_over_MPred:.3e} M_P_red)")
print(f"  Scalaron Compton wavelength lambda_s = {lambda_s_m:.3e} m = {lambda_s_in_lP:.3e} l_P ({lambda_s_in_lPred:.3e} l_P_red)")

# Where does R^2 dominate over Einstein-Hilbert R in a BH interior?
# alpha_R * R^2 >= (M_P_red^2 / 2) * R  =>  R >= M_P_red^2 / (2 alpha_R) = 6 m_s^2
# In curvature radius terms: r_curv ~ R^(-1/2) <= sqrt(2 alpha_R) * l_P_red
r_R2_dom_lP = math.sqrt(2.0 * alpha_R_w26) * math.sqrt(8.0 * math.pi)
r_BR_core_lP = math.sqrt(w_tilde * gamma_br / 2.0)
print(f"\nScale hierarchy inside a black hole:")
print(f"  Starobinsky R^2 dominance curvature radius: r_curv ~ {r_R2_dom_lP:.3e} l_P")
print(f"  Bonanno-Reuter running-G core radius:       r_core ~ {r_BR_core_lP:.3f} l_P")
print(f"  Scale separation (R^2 turns on BEFORE BR):  {r_R2_dom_lP / r_BR_core_lP:.3e}x")

# Check at what radius the Kretschmann scalar sqrt(K) = sqrt(48) G M / (c^2 r^3) reaches R_crit = 1 / r_R2_dom^2
for M_s in [10.0, 62.0]:
    r_s_lP = (2.0 * G * M_s * M_sun / c**2) / l_P
    # sqrt(48) * (r_s / 2) / r^3 = 1 / r_R2_dom_lP^2
    r_dom_BH_lP = (math.sqrt(12.0) * r_s_lP * (r_R2_dom_lP**2))**(1.0 / 3.0)
    r_dom_BH_m = r_dom_BH_lP * l_P
    print(f"  For M = {M_s:.0f} M_sun: sqrt(K) hits R^2 threshold at r ~ {r_dom_BH_lP:.3e} l_P "
          f"({r_dom_BH_m:.3e} m), vs BR r_- ~ {r_BR_core_lP:.2f} l_P")

# Double-counting check: BD4 vs FRG G(k)
print("\nDouble-counting / Action mismatch summary:")
print(f"  BD4 action alone produces alpha_R2 = {alpha_BD4:.4f} (order-1 Planckian)")
print(f"  Required Starobinsky alpha_R       = {alpha_R_w26:.3e}")
print(f"  Deficit: factor {alpha_R_w26/alpha_BD4:.3e} ({math.log10(alpha_R_w26/alpha_BD4):.2f} dex)")
print(f"  Inserting FRG G(k) into discrete Lorentzian BD4 path integral double-counts UV metric modes.")

# Save JSON summary
summary = {
    "starobinsky_alpha_R": alpha_R_w26,
    "bd4_alpha_R2": alpha_BD4,
    "ratio_alpha_R_to_bd4": ratio,
    "log10_ratio": log10_ratio,
    "w26_stated_log10_ratio": 9.47,
    "sj_ln_chi_eff": ln_chi_eff,
    "ln_2": ln_2,
    "sj_qubit_fraction": ln_chi_eff / ln_2,
    "sj_gamma": gamma_sj,
    "gw150914_echo_schw_coord_ms": echo_delay_ms(62.0, 0.0, False, False),
    "gw150914_echo_schw_proper_ms": echo_delay_ms(62.0, 0.0, True, False),
    "gw150914_echo_kerr_coord_ms": echo_delay_ms(62.0, 0.67, False, True),
    "gw150914_echo_kerr_proper_ms": echo_delay_ms(62.0, 0.67, True, True),
    "br_qnm_shift_62Msun": (l_P / (2.0 * G * 62.0 * M_sun / c**2))**2,
    "br_r_minus_lP": math.sqrt(w_tilde * gamma_br / 2.0),
    "br_tau_MI_s": 1.0 / (c / (math.sqrt(w_tilde * gamma_br / 2.0) * l_P)),
    "scalaron_m_GeV": m_s_GeV,
    "scalaron_lambda_lP": lambda_s_in_lP,
    "R2_dom_radius_lP": r_R2_dom_lP,
}
with open("/working_dir/c_0caf4582c73a540f/wave27_a4_metrics.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSaved metrics to /working_dir/c_0caf4582c73a540f/wave27_a4_metrics.json")
