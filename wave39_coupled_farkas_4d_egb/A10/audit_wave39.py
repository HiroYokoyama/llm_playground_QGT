import numpy as np
import sympy as sp

print("=" * 72)
print("WAVE 39 TRACK A10: ADVERSARIAL FIRST-PRINCIPLES NUMERICAL AUDIT")
print("=" * 72)

# ==============================================================================
# PILLAR 1: T9 4-SECTOR COUPLING (M_R -> y_nu -> lambda_Hphi^min -> T_reh -> n_s)
# ==============================================================================
print("\n[PILLAR 1] Type-I Seesaw, Davidson-Ibarra vs Resonant, & EW Stability")

v_EW = 246.22  # GeV
m_atm = 0.05e-9  # GeV (0.05 eV)
m_t = 172.69  # GeV
y_t_pole = np.sqrt(2) * m_t / v_EW  # ~0.99
y_t_MZ = 0.935  # MS-bar at M_Z/M_t roughly

# 1A. Seesaw Yukawa y_nu(M_R) and 1-loop/2-loop quartic beta-function ratio vs y_t
print("\n--- 1A. Seesaw Yukawa y_nu & Higgs Quartic Beta-Function Impact ---")
print(f"{'M_R [GeV]':>12} | {'y_nu':>10} | {'(y_nu/y_t)^4':>14} | {'delta_beta_lam(nu)':>18} | {'Status'}")
print("-" * 78)
# Leading 1-loop: 16 pi^2 beta_lambda = ... - 6 y_t^4 - 2 y_nu^4 (Dirac/Weyl RHN convention: -2 Tr(y^dagger y)^2)
beta_yt_term = -6.0 * (y_t_MZ ** 4) / (16.0 * np.pi ** 2)
for logM in [3, 6, 9, 10, 12, 13, 14, 15]:
    M_R = 10.0 ** logM
    y_nu = np.sqrt(2.0 * m_atm * M_R / (v_EW ** 2))
    ratio_4 = (y_nu / y_t_MZ) ** 4
    beta_ynu_term = -2.0 * (y_nu ** 4) / (16.0 * np.pi ** 2)
    rel_pct = 100.0 * abs(beta_ynu_term / beta_yt_term)
    status = "NEGLIGIBLE (<1%)" if rel_pct < 1.0 else ("MODERATE" if rel_pct < 50.0 else "DOMINANT")
    print(f"{M_R:12.1e} | {y_nu:10.4e} | {ratio_4:14.3e} | {beta_ynu_term:18.3e} | {status} ({rel_pct:.2e}%)")

# Critical M_R where 2*y_nu^4 == 0.1 * 6*y_t^4 (10% shift in beta_lambda)
y_nu_10pct = (0.1 * 3.0) ** 0.25 * y_t_MZ
M_R_10pct = (y_nu_10pct ** 2) * (v_EW ** 2) / (2.0 * m_atm)
print(f"\nCritical M_R where RHN contribution reaches 10% of top-quark beta_lambda: {M_R_10pct:.2e} GeV")
print(f"Critical M_R where y_nu = y_t (100%): {(y_t_MZ**2 * v_EW**2 / (2*m_atm)):.2e} GeV")

# 1B. Davidson-Ibarra Bound vs Resonant Leptogenesis
print("\n--- 1B. Davidson-Ibarra (DI) Bound vs Resonant Enhancement ---")
# |eps_1| <= (3 / 16 pi) * M_1 * (m_3 - m_1) / v^2
eta_B_obs = 6.1e-10
d_sph = 28.0 / 79.0  # sphaleron conversion factor
f_dil = 1.0 / 27.0   # entropy dilution factor (~1/g_* * ...)
# eta_B ~ 0.96e-2 * eps_1 * kappa (Buchmuller, Di Bari, Plumacher 2005)
kappa_typ = 0.05
eps_needed = eta_B_obs / (0.96e-2 * kappa_typ)
M_1_DI = eps_needed * (16.0 * np.pi * v_EW ** 2) / (3.0 * m_atm)
print(f"Required |eps_1| (for kappa={kappa_typ}): {eps_needed:.2e}")
print(f"Davidson-Ibarra lower bound M_1^DI: {M_1_DI:.2e} GeV")

# Resonant leptogenesis enhancement factor: R_res = (M_1 * DeltaM) / (DeltaM^2 + Gamma_2^2 / 4)
# For DeltaM = Gamma_2 / 2, max enhancement R_res = M_1 / Gamma_2 = 8 pi / (y_nu^2)
for M_1_res in [1e3, 1e4, 1e6]:
    y_nu_res = np.sqrt(2.0 * m_atm * M_1_res / (v_EW ** 2))
    Gamma_over_M = (y_nu_res ** 2) / (8.0 * np.pi)
    max_R_res = 1.0 / (2.0 * Gamma_over_M)  # peak when DeltaM = Gamma/2
    eps_DI_at_M1 = (3.0 / (16.0 * np.pi)) * M_1_res * m_atm / (v_EW ** 2)
    eps_res_max = eps_DI_at_M1 * max_R_res
    print(f"Resonant M_1 = {M_1_res:.1e} GeV -> y_nu={y_nu_res:.2e}, Gamma/M={Gamma_over_M:.2e}, "
          f"needed degeneracy DeltaM/M~{Gamma_over_M:.2e}, |eps_res^max|~{min(eps_res_max, 0.5):.2e} "
          f"(beats needed {eps_needed:.2e}? {eps_res_max > eps_needed})")

# 1C. Starobinsky n_s and r shift from T_reh
print("\n--- 1C. Starobinsky Inflation n_s & r Sensitivity to T_reh ---")
# Standard relation for w_reh = 0 (matter domination during scalaron oscillations):
# N_* = 55.2 + (1/3) * ln(T_reh / 10^13 GeV)  [anchored at typical scalaron T_reh ~ 3e9 -> N~52.5, wait let's be precise]
# Exact pivot formula (k_* = 0.05 Mpc^-1, V_*^(1/4) ~ 1e16 GeV, rho_end^(1/4) ~ 3e15 GeV):
# N_* = 61.4 - ln(10^16 / V_*^(1/4)) + (1/3) ln(T_reh / rho_end^(1/4))   [for w_reh = 0]
V_star_14 = 7.7e15  # GeV (Starobinsky H_* ~ 1.4e13 GeV -> V_* = 3 M_P^2 H_*^2)
rho_end_14 = 3.0e15  # GeV
# For w=0: delta N_reh = (1/12) * ln(rho_reh / rho_end) = (1/3) * ln(T_reh / T_end) (ignoring g_*^(1/4) order-1)
N_base = 57.5  # instantaneous reheating at T_end ~ 3e15 GeV (approximate standard pivot for Starobinsky)
print(f"{'Scenario':>22} | {'T_reh [GeV]':>11} | {'N_*':>6} | {'n_s = 1-2/N_*':>13} | {'r = 12/N_*^2':>12}")
print("-" * 74)
for name, T_reh in [("BBN floor", 1e-2), ("EW / Resonant TeV", 1e3), ("Thermal leptogen (DI)", 1e9),
                    ("Scalaron decay (~y_H)", 1e10), ("Instant (max)", 3e15)]:
    N_star = N_base + (1.0 / 3.0) * np.log(T_reh / rho_end_14)
    n_s = 1.0 - 2.0 / N_star
    r_val = 12.0 / (N_star ** 2)
    print(f"{name:>22} | {T_reh:11.1e} | {N_star:6.2f} | {n_s:13.5f} | {r_val:12.5f}")

# Planck 2018: n_s = 0.9649 +/- 0.0042; ACT DR6 (2025): n_s = 0.9743 +/- 0.0034 (approx shift)
N_DI = N_base + (1.0 / 3.0) * np.log(1e9 / rho_end_14)
N_res = N_base + (1.0 / 3.0) * np.log(1e3 / rho_end_14)
ns_DI = 1.0 - 2.0 / N_DI
ns_res = 1.0 - 2.0 / N_res
print(f"\nShift in n_s from DI (10^9 GeV) to Resonant (10^3 GeV): delta_n_s = {ns_res - ns_DI:+.5f} "
      f"({abs(ns_res - ns_DI)/0.0042:.2f} sigma vs Planck 0.0042)")

# ==============================================================================
# PILLAR 2: UV CUTOFF, INVERTED-GAMMA GB CEMZ CAUSALITY, & PREHEATING
# ==============================================================================
print("\n[PILLAR 2] Non-Perturbative Quantization: UV Cutoff & CEMZ Causality")

# 2A. R^2 + xi_H Higgs-Scalaron Unitarity Restoration Bound
M_P_red = 2.435e18  # GeV
# In Starobinsky inflation: A_s = (V_*/M_P^4) / (24 pi^2 epsilon) ~ N_*^2 / (24 pi^2 alpha_R) ~ 2.1e-9
A_s = 2.1e-9
N_typ = 54.0
# Starobinsky Lagrangian: L = (M_P^2/2) R + (alpha_R / 2) R^2 (where usual alpha = 1/(6 M_s^2 / M_P^2))
# With usual f(R) = R + R^2 / (6 M_s^2):
# A_s = N_*^2 M_s^2 / (12 pi^2 M_P^2)
M_s = M_P_red * np.sqrt(12.0 * np.pi ** 2 * A_s) / N_typ
alpha_R = M_P_red ** 2 / (6.0 * M_s ** 2)
xi_crit = np.sqrt(alpha_R)  # rough bound xi_H^2 << alpha_R for scalaron to unitarize Higgs inflation
print(f"Starobinsky scalaron mass M_s = {M_s:.2e} GeV")
print(f"Dimensionless R^2 coefficient alpha_R = M_P^2/(6 M_s^2) = {alpha_R:.2e}")
print(f"Critical xi_H where xi_H^2 ~ alpha_R (UV unitarity restoration threshold): xi_H^crit ~ {xi_crit:.1f}")
print(f"Note: Pure metric Higgs inflation requires xi_H ~ 4.9e4 sqrt(lambda_H); "
      f"if lambda_H ~ 0.01 at M_P, xi_H ~ 4900 << {xi_crit:.0f} (WAIT: check factor of 6*alpha_R!)")
# Actually in Ema (2017) / He et al. (2018), L = (M_P^2/2) R + (alpha_0 / 2) R^2 - (xi/2) |H|^2 R
# alpha_0 = M_P^2 / (6 M_s^2) ~ 1.6e9, wait: A_s = N^2 / (12 pi^2 * 6 alpha_0) -> alpha_0 = N^2 / (72 pi^2 A_s)
alpha_0 = (N_typ ** 2) / (72.0 * np.pi ** 2 * A_s)
print(f"Check exact alpha_0 = N^2/(72 pi^2 A_s) = {alpha_0:.2e}, sqrt(alpha_0) = {np.sqrt(alpha_0):.1f}")
print(f"If xi_H = 1e4 > sqrt(6 alpha_0)? xi_H^2 / alpha_0 = {(1e4)**2 / alpha_0:.2f} (strong coupling threshold ~ M_P / (xi_H^2 / sqrt(alpha_0)))")

# 2B. SymPy proof: Inverted-gamma GB CEMZ Shapiro time-advance flips helicity, doesn't vanish
print("\n--- 2B. SymPy Check: Inverted-gamma Gauss-Bonnet CEMZ Causality ---")
gamma_GB, b, E = sp.symbols('gamma_GB b E', positive=True)
sign_gb = sp.Symbol('s')  # s = +1 or -1 (inverting gamma_GB)
# CEMZ shockwave phase shift eigenvalues for + and x graviton polarizations:
# delta_plus  = G E [ ln(L/b) + c * s * gamma_GB / b^2 ]
# delta_cross = G E [ ln(L/b) - c * s * gamma_GB / b^2 ]
# Time delay Delta t = d(delta)/dE; acausal whenever term proportional to 1/b^2 is negative and dominates log!
c_coeff = sp.Integer(4)
dt_plus = c_coeff * sign_gb * gamma_GB / b**2
dt_cross = -c_coeff * sign_gb * gamma_GB / b**2
print(f"GB contribution to Shapiro delay: +pol = {dt_plus}, x-pol = {dt_cross}")
print(f"Sum (trace) = {sp.simplify(dt_plus + dt_cross)}, Product = {sp.simplify(dt_plus * dt_cross)}")
print("For ANY nonzero gamma_GB and EITHER sign s in {+1, -1}, product < 0 -> one polarization ALWAYS suffers a time advance!")

# ==============================================================================
# PILLAR 3: HIDDEN ASSUMPTIONS (Delta N_eff, Flavor Leptogenesis, Strong CP, CC)
# ==============================================================================
print("\n[PILLAR 3] Hidden Assumptions: Delta N_eff & Flavor Regimes")

# Delta N_eff for decoupled relativistic species at T_dec (g_*s(T_nu) = 10.75, g_*s(T_dec) = 106.75)
g_nu = 10.75
g_SM = 106.75
dNeff_real_scalar = (4.0 / 7.0) * (g_nu / g_SM) ** (4.0 / 3.0)
dNeff_weyl_fermion = 1.0 * (g_nu / g_SM) ** (4.0 / 3.0)
print(f"Delta N_eff (1 real scalar decoupled at T > M_t):   {dNeff_real_scalar:.4f}")
print(f"Delta N_eff (1 Weyl fermion decoupled at T > M_t):  {dNeff_weyl_fermion:.4f}")
print(f"If 3 RHNs thermalize & decouple while relativistic: {3*dNeff_weyl_fermion:.4f}")
print("Planck 2018 95% CL upper bound: ~0.29 | CMB-S4 projected 1-sigma: ~0.03")

# ==============================================================================
# PILLAR 5: STEALTH FLOOR BOUNDARY (2028-2050)
# ==============================================================================
print("\n[PILLAR 5] Pre-2050 Stealth Floor Quantitative Reach")
N_s = 53.0
print(f"Starobinsky (alpha=1) r = {12.0/N_s**2:.5f}  (DETECTABLE by LiteBIRD/CMB-S4 at >5 sigma if sigma(r) <= 5e-4)")
for alpha_attr in [0.1, 0.01, 0.001]:
    r_attr = 12.0 * alpha_attr / (N_s ** 2)
    print(f"alpha-attractor (alpha={alpha_attr:<5}) r = {r_attr:.6f}  "
          f"({'AT/BELOW THRESHOLD' if r_attr < 1.5e-3 else 'MARGINAL'})")

# FIMP Higgs-portal cross section vs neutrino fog
lam_FIMP = 1e-11
m_DM = 100.0  # GeV
m_N = 0.939
f_N = 0.30
m_h = 125.1
mu_DMN = m_DM * m_N / (m_DM + m_N)
# sigma_SI = (lam_Hphi^2 * f_N^2 / pi) * (mu_DMN^2 * m_N^2 / (m_h^4 * m_DM^2)) * (GeV^-2 -> cm^2)
GeV2_to_cm2 = 0.389379e-27
sigma_SI_FIMP = (lam_FIMP ** 2 * f_N ** 2 / np.pi) * (mu_DMN ** 2 * m_N ** 2 / (m_h ** 4 * m_DM ** 2)) * GeV2_to_cm2
print(f"\nFIMP (lambda_Hphi={lam_FIMP:.0e}, m_DM={m_DM:.0f} GeV) sigma_SI = {sigma_SI_FIMP:.2e} cm^2")
print(f"Neutrino fog (~100 GeV) ~ 1e-49 cm^2 | LZ 2024 ~ 2e-48 cm^2 | Ratio = {sigma_SI_FIMP / 1e-49:.2e}")

print("\n" + "=" * 72)
print("AUDIT SCRIPT COMPLETED")
print("=" * 72)
