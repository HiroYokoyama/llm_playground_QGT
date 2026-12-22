import numpy as np

# Fundamental constants (PDG)
M_P_red_GeV = 2.435363e18   # reduced Planck mass sqrt(hbar c / 8 pi G) in GeV
M_Pl_GeV    = 1.220890e19   # unreduced Planck mass sqrt(hbar c / G) in GeV
M_sun_kg    = 1.98841e30
M_Pl_kg     = 2.176434e-8
ell_P_m     = 1.616255e-35
G_M_sun_m   = 1.476625e3    # GM_sun/c^2 in meters

# Check parameter relations
alpha_R  = 9.86e8
alpha_R2 = 5.068e8
m_s_prompt_GeV = 2.24e13

print("=== Parameter Reconciliation ===")
for name, a, mp in [
    ("alpha_R  in ell_P^2 (M_Pl=1)",  alpha_R,  M_Pl_GeV),
    ("alpha_R  in M_P^-2 (M_P=1)",    alpha_R,  M_P_red_GeV),
    ("alpha_R2 in ell_P^2 (M_Pl=1)",  alpha_R2, M_Pl_GeV),
    ("alpha_R2 in M_P^-2 (M_P=1)",    alpha_R2, M_P_red_GeV),
]:
    m_s_dimless = 1.0 / np.sqrt(6.0 * a)
    m_s_GeV = m_s_dimless * mp
    lam_dimless = np.sqrt(6.0 * a)
    # Also in terms of ell_P if unit is M_P^-1 = sqrt(8 pi) ell_P
    lam_ellP = lam_dimless * (M_Pl_GeV / mp)
    print(f"{name:32s}: m_s = {m_s_dimless:.4e} (unit), {m_s_GeV:.4e} GeV, lambda_s = {lam_dimless:.4e} (unit) = {lam_ellP:.4e} ell_P")

# What alpha_R2 corresponds to m_s = 2.24e13 GeV?
a_from_ms_Pl = (M_Pl_GeV / m_s_prompt_GeV)**2 / 6.0
a_from_ms_red = (M_P_red_GeV / m_s_prompt_GeV)**2 / 6.0
print(f"\nFrom m_s = 2.24e13 GeV:")
print(f"  alpha_R2 (in ell_P^2) = {a_from_ms_Pl:.4e}  (lambda_s = {M_Pl_GeV/m_s_prompt_GeV:.4e} ell_P)")
print(f"  alpha_R2 (in M_P^-2)  = {a_from_ms_red:.4e}  (lambda_s = {M_P_red_GeV/m_s_prompt_GeV:.4e} M_P^-1)")
print(f"  Ratio M_Pl/M_P_red = sqrt(8*pi) = {np.sqrt(8*np.pi):.6f}")
print(f"  Ratio 1/(6*alpha_R2) vs 1/(2*alpha_R2):")
print(f"    alpha_R / alpha_R2 = {alpha_R/alpha_R2:.4f}")
# Notice sqrt(alpha_R / (1/1)) etc
print(f"  (M_P_red / 2.24e13)^2 / 6 = {a_from_ms_red:.4e}")
print(f"  (M_Pl / 2.24e13)^2 / 6 = {a_from_ms_Pl:.4e}")
print(f"  Notice 1 / (6 * 9.86e8) in ell_P^-2 -> lambda_s = {np.sqrt(6*9.86e8):.3e} ell_P")
print(f"  Check m_s for 1 / (2 * 5.068e8): m_s/M_P = {1/np.sqrt(2*5.068e8):.4e} -> {M_P_red_GeV/np.sqrt(2*5.068e8):.3e} GeV")

# Black hole masses in Planck units
print("\n=== Black Hole Horizon Radii ===")
for M_label, M_Pl_units in [
    ("10 M_P", 10.0),
    ("1e2 M_P", 1e2),
    ("1e3 M_P", 1e3),
    ("1e4 M_P", 1e4),
    ("1e5 M_P", 1e5),
    ("1e6 M_P", 1e6),
    ("10 M_sun", 10.0 * M_sun_kg / M_Pl_kg),
    ("30 M_sun", 30.0 * M_sun_kg / M_Pl_kg),
]:
    r_h_ellP = 2.0 * M_Pl_units
    # For Schwarzschild, K = R_{abcd} R^{abcd} = 48 M^2 / r^6 = 12 r_h^2 / r^6
    # Curvature radius r_curv = K^(-1/4) = (r^6 / (48 M^2))^(1/4)
    # Set r_curv = 2.226e5 ell_P -> r = (48 M^2 * r_curv^4)^(1/6)
    r_curv_target = 2.226e5
    r_at_curv = (48.0 * M_Pl_units**2 * r_curv_target**4)**(1.0/6.0)
    # Also where K * alpha_R2^2 = 1 -> r = (48 M^2 * alpha_R2^2)^(1/6)
    r_at_alpha_K = (48.0 * M_Pl_units**2 * (5.068e8)**2)**(1.0/6.0)
    # In units of r_h
    print(f"{M_label:10s}: r_h = {r_h_ellP:.3e} ell_P | r(K=r_curv^-4) = {r_at_curv:.3e} ell_P ({r_at_curv/r_h_ellP:.3e} r_h) | r(alpha^2 K=1) = {r_at_alpha_K:.3e} ell_P")
