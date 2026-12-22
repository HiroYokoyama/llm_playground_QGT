#!/usr/bin/env python3
"""
Wave 31 Track A10 - Pillar 3 Verification Script:
Classical GR & SM Limit Hidden Assumptions
Checks:
1. BBN / CMB Delta N_eff bound on kination-enhanced primordial GW spectrum.
2. Eot-Wash torsion balance vs inflationary m_chi hierarchy (~24 orders of magnitude)
   and dimensionless Weyl^2 coupling alpha_C gap.
3. SM conformal anomaly coefficient and non-minimal Higgs coupling xi_H deviation.
4. Weyl^2 backreaction estimate during preheating / radiation domination.
"""
import json
import numpy as np

M_P_GEV = 2.435e18
EV_TO_M_INV = 1.0 / 1.9732698e-7  # 1 eV = 5.0677e6 m^-1

# ---------------------------------------------------------------------------
# 1. BBN / CMB Delta N_eff Bound on Kination-Enhanced SGWB
# ---------------------------------------------------------------------------
# During inflation, tensor power spectrum at scale k is P_T = r * A_s.
# In radiation domination (RD), Omega_GW,RD(f) * h^2 ≈ 1.4e-16 * (r / 0.003).
# During kination (w = 1), modes re-entering between T_reh and T_end get enhanced as:
#   Omega_GW(f) ≈ Omega_GW,RD * (f / f_reh)   for f_reh < f < f_end
# Using Figueroa & Tanin (2019, JCAP 08 (2019) 011):
#   f_reh ≈ 0.027 Hz * (T_reh / 1e6 GeV)   (roughly, for g_* = 106.75)
#   f_end / f_reh = (H_end / H_reh)^{2/3} = (rho_end / rho_reh)^{1/3} = exp(2 N_kin)
# Wait: check scaling of f = a H / (2 pi a_0)!
# During kination (w=1): a ~ t^{1/3}, H ~ a^{-3}, so a H ~ a^{-2}.
# Between end of inflation and end of kination (reh):
#   a_reh / a_end = exp(N_kin)
#   (a_end H_end) / (a_reh H_reh) = (a_reh / a_end)^2 = exp(2 N_kin)
#   So f_end / f_reh = exp(2 N_kin) = (rho_end / rho_reh)^{1/3} = (T_end / T_reh)^{4/3}!
# Integrating Omega_GW h^2 * d(ln f) from f_reh to f_end:
#   I = int_{f_reh}^{f_end} Omega_GW,RD h^2 * (f / f_reh) d(ln f)
#     = Omega_GW,RD h^2 * (f_end / f_reh - 1)
# Note: actually in exact calculation there is a logarithmic/O(1) factor ~ 1/pi or 64/(9 pi) from
# matching at horizon crossing; standard Figueroa-Tanin gives:
#   Omega_GW,peak h^2 ≈ 3.8e-16 * (r / 0.01) * (f_end / f_reh)  [for w=1]
# And the BBN/CMB radiation bound is:
#   Delta N_eff = (1 / 5.6e-6) * int Omega_GW h^2 d(ln f) <= 0.28 (Planck 2018 95% CL)
#   (CMB-S4 sensitivity ~ 0.06).
OMEGA_GW_RD_PER_R = 4.6e-14  # h^2 Omega_GW,RD / r  (for r=0.003 => 1.38e-16)
INT_GW_BOUND_PLANCK = 5.6e-6 * 0.28   # 1.568e-6
INT_GW_BOUND_CMBS4 = 5.6e-6 * 0.06    # 3.36e-7

T_end_eff = 6.0e15  # GeV (Starobinsky V_end^{1/4})
kination_bbn_table = []
for r_val in [0.0035, 0.001, 0.0003]:
    # Max f_end / f_reh allowed by Planck 95% CL Delta N_eff <= 0.28
    # Using exact integral = Omega_RD * (f_end / f_reh)
    omega_rd = OMEGA_GW_RD_PER_R * r_val
    max_ratio_planck = INT_GW_BOUND_PLANCK / omega_rd
    max_N_kin_planck = 0.5 * np.log(max_ratio_planck)
    min_Treh_planck_GeV = T_end_eff * np.exp(-1.5 * max_N_kin_planck)

    max_ratio_cmbs4 = INT_GW_BOUND_CMBS4 / omega_rd
    max_N_kin_cmbs4 = 0.5 * np.log(max_ratio_cmbs4)
    min_Treh_cmbs4_GeV = T_end_eff * np.exp(-1.5 * max_N_kin_cmbs4)

    # Check Delta N_eff at the P-ACT-LB -1sigma kination point (N_kin ~ 16.0 from Pillar 1)
    # Wait: let's compute for N_kin = 10, 15, 20 as well
    dNeff_at_Nkin_16 = (omega_rd * np.exp(2.0 * 16.0)) / 5.6e-6

    kination_bbn_table.append({
        "r": r_val,
        "Omega_GW_RD_h2": float(f"{omega_rd:.2e}"),
        "max_N_kin_Planck_0.28": round(float(max_N_kin_planck), 2),
        "min_T_reh_Planck_GeV": float(f"{min_Treh_planck_GeV:.2e}"),
        "max_N_kin_CMBS4_0.06": round(float(max_N_kin_cmbs4), 2),
        "min_T_reh_CMBS4_GeV": float(f"{min_Treh_cmbs4_GeV:.2e}"),
        "Delta_N_eff_if_Nkin_16": float(f"{dNeff_at_Nkin_16:.2e}"),
    })

# Note also the standard perturbative reheating + kination check:
# If kination lasts N_kin = 16 e-folds, (f_end/f_reh) = exp(32) = 7.9e13!
# Then Omega_GW h^2 peak ~ 1.6e-16 * 7.9e13 ~ 1.3e-2 >> 1.57e-6 (MASSIVE BBN VIOLATION by ~4 orders of magnitude!)

# ---------------------------------------------------------------------------
# 2. Eot-Wash vs Inflationary m_chi Hierarchy
# ---------------------------------------------------------------------------
# Eot-Wash inverse-square law constraint (Lee et al. 2020, PRL 124, 101101):
# Yukawa range lambda <= ~38.6 um (95% CL for alpha=1) => m_chi >= hbar*c / lambda
lambda_ew_m = 38.6e-6  # meters
m_chi_eotwash_eV = 1.9732698e-7 / lambda_ew_m  # eV
m_chi_eotwash_GeV = m_chi_eotwash_eV * 1e-9

m_phi_inf_GeV = 1.3e-5 * M_P_GEV  # ~ 3.16e13 GeV
m_chi_inf_GeV = m_phi_inf_GeV     # typical FQG inflation benchmark (xi = 0.5)

hierarchy_mchi = m_chi_inf_GeV / m_chi_eotwash_GeV
log10_hierarchy_mchi = np.log10(hierarchy_mchi)

# Dimensionless Weyl^2 coefficient: S = - (1/(2 f_2^2)) int C^2 => m_chi^2 = f_2^2 M_P^2 / 2
# alpha_C = 1 / (2 f_2^2) = (M_P / m_chi)^2 / 4
alpha_C_eotwash = 0.25 * (M_P_GEV / m_chi_eotwash_GeV)**2
alpha_C_inf = 0.25 * (M_P_GEV / m_chi_inf_GeV)**2

# ---------------------------------------------------------------------------
# 3. SM Conformal Coupling & Trace Anomaly
# ---------------------------------------------------------------------------
# SM field content: N_s = 4 real scalars (Higgs doublet), N_f = 45 Weyl fermions (3 gen x 15),
# N_v = 12 gauge bosons (8 gluons + 3 W + 1 B).
# Standard 1-loop Weyl^2 beta / c-anomaly coefficient:
#   c_SM = (N_s + 6*(N_f/2) + 12*N_v) / 120   [note: N_f Dirac = N_f_Weyl / 2]
N_s, N_f_weyl, N_v = 4, 45, 12
c_SM = (N_s + 3 * N_f_weyl + 12 * N_v) / 120.0
# Wait: for Weyl fermions contribution to c: each Weyl fermion is (1/2) Dirac = 3/120 = 1/40.
# Check: (4 + 3*45 + 12*12)/120 = (4 + 135 + 144)/120 = 283/120 = 2.3583.
# For R^2 coefficient beta_R: proportional to sum (xi_i - 1/6)^2 for scalars!
# Minimal Higgs (xi_H = 0) gives (0 - 1/6)^2 = 1/36 != 0 => breaks conformal invariance
# and induces RG running of beta_R (Starobinsky coupling) AND non-zero mixing with scalaron.
xi_H_min = 0.0
xi_H_conf = 1.0 / 6.0
delta_xi_H = xi_H_min - xi_H_conf

# ---------------------------------------------------------------------------
# 4. Weyl^2 Backreaction Ratio Estimate During Preheating
# ---------------------------------------------------------------------------
# In pure FRW, C_{mu nu rho sigma} = 0 identically (conformal flatness).
# Deviations arise strictly from tensor/scalar perturbations: C ~ k^2 h / a^2 (or anisotropic stress Pi).
# Ratio rho_Weyl / rho_FRW ~ (1 / m_chi^2) * (k / a)^4 * <h^2> / H^2
# At preheating with horizon-scale modes k/a ~ H_end ~ m_phi and parametric resonance amplification <h^2> ~ delta_h^2:
backreaction_est = []
for m_chi_over_m_phi in [0.1, 0.5, 1.0, 5.0]:
    # Perturbative vacuum: <h^2> ~ (H/(2 pi M_P))^2
    h_vac2 = (m_phi_inf_GeV / (2.0 * np.pi * M_P_GEV))**2
    ratio_vac = (1.0 / m_chi_over_m_phi**2) * h_vac2
    # Resonant/non-perturbative preheating (anisotropic stress Pi ~ 0.1 rho => h_res ~ 0.01)
    ratio_res = (1.0 / m_chi_over_m_phi**2) * (1e-2)**2
    backreaction_est.append({
        "m_chi_over_m_phi": m_chi_over_m_phi,
        "rho_Weyl_over_rho_vac": float(f"{ratio_vac:.2e}"),
        "rho_Weyl_over_rho_preheat_res": float(f"{ratio_res:.2e}"),
    })

output = {
    "kination_bbn_delta_neff": kination_bbn_table,
    "eotwash_vs_inflation_hierarchy": {
        "lambda_eotwash_m": lambda_ew_m,
        "m_chi_eotwash_eV": round(float(m_chi_eotwash_eV), 6),
        "m_chi_eotwash_GeV": float(f"{m_chi_eotwash_GeV:.3e}"),
        "m_chi_inf_GeV": float(f"{m_chi_inf_GeV:.3e}"),
        "mass_hierarchy_ratio": float(f"{hierarchy_mchi:.3e}"),
        "log10_mass_hierarchy": round(float(log10_hierarchy_mchi), 2),
        "alpha_C_eotwash_upper_bound": float(f"{alpha_C_eotwash:.3e}"),
        "alpha_C_inflation_benchmark": float(f"{alpha_C_inf:.3e}"),
    },
    "sm_conformal_coupling": {
        "N_s": N_s,
        "N_f_weyl": N_f_weyl,
        "N_v": N_v,
        "c_SM_weyl_anomaly": round(float(c_SM), 4),
        "xi_H_conformal": round(float(xi_H_conf), 6),
        "minimal_higgs_deviation_sq": round(float(delta_xi_H**2), 6),
    },
    "weyl_backreaction_preheating": backreaction_est,
}

with open("pillar3_results.json", "w") as f:
    json.dump(output, f, indent=2)

print("=== PILLAR 3 SUMMARY ===")
for row in kination_bbn_table:
    print(f"Kination BBN (r={row['r']}): max N_kin={row['max_N_kin_Planck_0.28']} (T_reh>={row['min_T_reh_Planck_GeV']:.2e} GeV), Delta N_eff(N_kin=16)={row['Delta_N_eff_if_Nkin_16']:.2e}")
print(f"Eot-Wash vs inf m_chi: {m_chi_eotwash_eV*1e3:.2f} meV vs {m_chi_inf_GeV:.2e} GeV -> hierarchy = 10^{log10_hierarchy_mchi:.2f}")
print(f"alpha_C: Eot-Wash <= {alpha_C_eotwash:.2e} vs inflation ~ {alpha_C_inf:.2e}")
print(f"SM c-anomaly coeff: {c_SM:.4f}")
