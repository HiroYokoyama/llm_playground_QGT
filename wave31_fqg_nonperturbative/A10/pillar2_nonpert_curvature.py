#!/usr/bin/env python3
"""
Wave 31 Track A10 - Pillar 2 Verification Script:
Non-Perturbative Quantization & Continuum / Strong-Curvature Breakdown
Explicit numerical toy tests of:
1. Fakeon micro-acausality (G_fakeon(t) = 1/2 [G_ret(t) + G_adv(t)]) for t < 0.
2. Non-holomorphicity / branch-cut derivative divergence of the 1-loop bubble
   integral B_0(s; m, m) under Anselmi-Piva average continuation across s = 4m^2.
3. Curvature breakdown criterion sqrt(K) ~ m_chi^2 for inflation, astrophysical
   BHs, and primordial black holes (PBHs).
"""
import json
import numpy as np

M_P_GEV = 2.435e18
M_SUN_KG = 1.98847e30
M_P_KG = 2.176434e-8
GEV_PER_M_INV = 1.9732698e-16  # hbar*c in GeV*m

# ---------------------------------------------------------------------------
# 1. Fakeon Micro-Acausality in Time Domain (0+1D / Fixed-k 3+1D Mode)
# ---------------------------------------------------------------------------
# For a scalar/tensor mode of energy omega = sqrt(k^2 + m_chi^2) with effective
# fakeon damping/width gamma (from interactions, gamma > 0):
# Retarded: G_ret(t) = theta(t) * sin(omega t) / omega * exp(-gamma t)
# Advanced: G_adv(t) = -theta(-t) * sin(omega t) / omega * exp(+gamma t)
# Wait: for the symmetric Green's function (principal value / half-retarded + half-advanced):
# G_F_sym(t) = (1/2)[G_ret(t) + G_adv(t)] = (1/2) * sgn(t) * sin(omega t)/omega * exp(-gamma |t|)
# Crucially, for t < 0, G_F_sym(t) != 0! The acausal precursor persists on timescale ~ 1/m_chi (free)
# or ~ 1/gamma (interacting narrow resonance).
def acausal_precursor_test(m_chi=1.0, k=0.0, gamma_over_m=0.05):
    omega = np.sqrt(k**2 + m_chi**2)
    gamma = gamma_over_m * m_chi
    # Evaluate for t < 0 in units of 1/m_chi
    t_neg = np.array([-0.1, -0.5, -1.0, -2.0, -5.0, -10.0, -20.0, -50.0]) / m_chi
    # Normalized to max causal amplitude at t > 0 (1 / (2*omega))
    g_ret_neg = np.zeros_like(t_neg)
    g_fakeon_neg = 0.5 * np.sign(t_neg) * (np.sin(omega * t_neg) / omega) * np.exp(-gamma * np.abs(t_neg))
    envelope_ratio = np.exp(-gamma * np.abs(t_neg))
    return [
        {
            "t_times_mchi": float(t * m_chi),
            "G_ret_t_lt_0": float(gr),
            "G_fakeon_t_lt_0": float(gf),
            "acausal_envelope_ratio_to_peak": float(er),
        }
        for t, gr, gf, er in zip(t_neg, g_ret_neg, g_fakeon_neg, envelope_ratio)
    ]

# ---------------------------------------------------------------------------
# 2. Non-Holomorphicity of Anselmi-Piva Average Continuation of B_0(s; m, m)
# ---------------------------------------------------------------------------
# Finite part of 1-loop scalar bubble integral with equal masses m:
# B_0^fin(s) = - integral_0^1 dx ln(1 - x(1-x) s/m^2 - i eps)
# For s < 4m^2: real, analytic, equals 2 - 2 sqrt(4m^2/s - 1) arctan(1/sqrt(4m^2/s - 1))
# For s > 4m^2:
#   Feynman (s + i eps): Re = 2 - sqrt(1 - 4m^2/s) ln((1+beta)/(1-beta)), Im = +pi beta
#   Average continuation (fakeon): Re = same, Im = 0!
# Consequence: the function is NOT holomorphic across s = 4m^2 (violates Cauchy-Riemann
# & standard dispersion relations; derivative diverges as (s - 4m^2)^(-1/2)).
def B0_feynman(s, m=1.0, eps=1e-9):
    z = (s + 1j * eps) / (m**2)
    x = np.linspace(0.0, 1.0, 4000)
    integrand = -np.log(1.0 - x * (1.0 - x) * z)
    return np.trapezoid(integrand, x)

def B0_fakeon_avg(s, m=1.0, eps=1e-9):
    return 0.5 * (B0_feynman(s, m, +eps) + B0_feynman(s, m, -eps))

s_grid = [3.5, 3.8, 3.95, 3.99, 3.999, 4.001, 4.01, 4.05, 4.2, 4.5, 5.0]
b0_table = []
ds = 1e-4
for s in s_grid:
    bf = B0_feynman(s, 1.0, 1e-8)
    ba = B0_fakeon_avg(s, 1.0, 1e-8)
    # Numerical derivative of Re(B0)
    dRe_ds = (B0_fakeon_avg(s + ds, 1.0, 1e-8).real - B0_fakeon_avg(s - ds, 1.0, 1e-8).real) / (2.0 * ds)
    dIm_ds_feyn = (B0_feynman(s + ds, 1.0, 1e-8).imag - B0_feynman(s - ds, 1.0, 1e-8).imag) / (2.0 * ds)
    b0_table.append({
        "s_over_m2": s,
        "Re_B0_Feyn": round(float(bf.real), 6),
        "Im_B0_Feyn": round(float(bf.imag), 6),
        "Im_B0_Fakeon_Avg": round(float(ba.imag), 10),
        "dRe_ds": round(float(dRe_ds), 4),
        "dIm_ds_Feyn": round(float(dIm_ds_feyn), 4),
    })

# ---------------------------------------------------------------------------
# 3. Dispersion Relation Violation Check (Kramers-Kronig)
# ---------------------------------------------------------------------------
# Standard subtracted dispersion relation for Feynman B_0:
# Re B_0(s) - Re B_0(0) = (s / pi) * P int_{4m^2}^{Lambda^2} ds' Im B_0(s') / (s'(s' - s))
# For the Fakeon average continuation, Im B_0_fakeon(s') == 0 EVERYWHERE, so the KK integral gives 0!
# Yet Re B_0_fakeon(s) - Re B_0_fakeon(0) != 0! This proves exact breakdown of standard KK analyticity.
s_test = 2.0
re_diff_exact = B0_fakeon_avg(s_test, 1.0).real - B0_fakeon_avg(0.0, 1.0).real
# Verify Feynman satisfies KK
sp = np.linspace(4.0001, 2000.0, 20000)
beta_p = np.sqrt(1.0 - 4.0 / sp)
im_feyn_p = np.pi * beta_p
kk_feyn = (s_test / np.pi) * np.trapezoid(im_feyn_p / (sp * (sp - s_test)), sp)
kk_fakeon = 0.0  # since Im_fakeon == 0 identically

# ---------------------------------------------------------------------------
# 4. Strong-Curvature Breakdown (R ~ m_chi^2 and sqrt(K) ~ m_chi^2)
# ---------------------------------------------------------------------------
# Inflation benchmark: m_phi ~ 1.3e-5 M_P ~ 3.16e13 GeV
m_phi_GeV = 1.3e-5 * M_P_GEV
# Consider two representative m_chi choices: m_chi = m_phi (xi=0.5) and m_chi = 0.1*m_phi (xi=50)
curvature_checks = []
for m_chi_label, m_chi_GeV in [("m_chi = m_phi (3.2e13 GeV)", m_phi_GeV),
                               ("m_chi = 0.1 m_phi (3.2e12 GeV)", 0.1 * m_phi_GeV),
                               ("m_chi = 10 m_phi (3.2e14 GeV)", 10.0 * m_phi_GeV)]:
    # Inflation: H_inf ~ m_phi/sqrt(2), R = 12 H^2 = 6 m_phi^2
    H_inf = m_phi_GeV / np.sqrt(2.0)
    R_over_mchi2_inf = 12.0 * H_inf**2 / (m_chi_GeV**2)

    # Schwarzschild BH horizon: K = 48 G^2 M^2 / r_s^6 = 3 / (4 G^4 M^4)
    # In natural units where G = 1/(8 pi M_P^2):
    # sqrt(K) = sqrt(3)/2 * (8 pi M_P^2 / M)^2 = m_chi^2
    # => M_crit = sqrt(sqrt(3)/2) * 8 pi * M_P^2 / m_chi
    M_crit_GeV = np.sqrt(np.sqrt(3.0) / 2.0) * 8.0 * np.pi * (M_P_GEV**2) / m_chi_GeV
    M_crit_kg = M_crit_GeV * 1.78266192e-27
    M_crit_grams = M_crit_kg * 1e3
    # Hawking temperature at M_crit: T_H = M_P^2 / (M_crit) * (1 / (8 pi)) -> wait: T_H = 1/(8 pi G M) = M_P^2 / M
    # (using M_P = 1/sqrt(8 pi G) => 8 pi G = 1/M_P^2 => T_H = M_P^2 / M!)
    # Let's double check: T_H = 1/(8 pi G M) = M_P_red^2 / M.
    T_H_crit_GeV = M_P_GEV**2 / M_crit_GeV

    curvature_checks.append({
        "case": m_chi_label,
        "m_chi_GeV": float(f"{m_chi_GeV:.3e}"),
        "inflation_R_over_mchi2": round(float(R_over_mchi2_inf), 3),
        "BH_crit_mass_GeV": float(f"{M_crit_GeV:.3e}"),
        "BH_crit_mass_grams": float(f"{M_crit_grams:.3e}"),
        "Hawking_T_at_M_crit_over_mchi": round(float(T_H_crit_GeV / m_chi_GeV), 4),
    })

output = {
    "acausal_precursor_free_like_gamma_0.05m": acausal_precursor_test(1.0, 0.0, 0.05),
    "b0_average_continuation_across_threshold": b0_table,
    "kramers_kronig_check_at_s_2m2": {
        "Re_B0_s_minus_Re_B0_0_exact": round(float(re_diff_exact), 6),
        "KK_integral_Feynman_cutoff_2000m2": round(float(kk_feyn), 6),
        "KK_integral_Fakeon_average": kk_fakeon,
        "KK_violation_magnitude": round(float(abs(re_diff_exact - kk_fakeon)), 6),
    },
    "curvature_breakdown": curvature_checks,
}

with open("pillar2_results.json", "w") as f:
    json.dump(output, f, indent=2)

print("=== PILLAR 2 SUMMARY ===")
print("Acausal precursor at t = -1/m_chi (gamma=0.05 m_chi):",
      acausal_precursor_test(1.0, 0.0, 0.05)[2])
print("Acausal precursor at t = -10/m_chi (gamma=0.05 m_chi):",
      acausal_precursor_test(1.0, 0.0, 0.05)[5])
print(f"B_0 derivative jump across 4m^2: s=3.999 dRe/ds={b0_table[4]['dRe_ds']}, s=4.001 dRe/ds={b0_table[5]['dRe_ds']}")
print(f"KK check at s=2m^2: exact Re(B0(2)-B0(0))={re_diff_exact:.4f}, Feynman KK={kk_feyn:.4f}, Fakeon KK={kk_fakeon:.4f}")
for c in curvature_checks:
    print(f"Curvature [{c['case']}]: inf R/m_chi^2={c['inflation_R_over_mchi2']}, PBH M_crit={c['BH_crit_mass_grams']:.2e} g, T_H/m_chi={c['Hawking_T_at_M_crit_over_mchi']}")
