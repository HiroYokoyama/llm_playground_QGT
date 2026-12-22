#!/usr/bin/env python3
"""Quick sanity check of LZ 2024 Goldstone-equivalence thermal singlet WIMP wall."""
import numpy as np

# Constants (PDG 2024)
v = 246.22          # GeV
m_h = 125.20        # GeV
m_N = 0.9389        # GeV (average nucleon mass)
m_t = 172.57        # GeV (pole mass)
f_N = 0.30          # Higgs-nucleon coupling
GeV2_to_cm2 = 3.89379e-28
c_cm_s = 2.99792458e10
GeV2_to_cm3s = GeV2_to_cm2 * c_cm_s

# Thermal relic cross section (canonical real scalar singlet WIMP, Omega h^2 = 0.120)
sv_th_cm3s = 2.2e-26
sv_th_GeV2 = sv_th_cm3s / GeV2_to_cm3s

# Goldstone-equivalence ratio lambda_HS / m_S (in GeV^-1)
ratio_GeV = np.sqrt(16.0 * np.pi * sv_th_GeV2)
ratio_TeV = ratio_GeV * 1e3

print(f"sv_th = {sv_th_GeV2:.4e} GeV^-2")
print(f"Goldstone-eq lambda_HS / m_S = {ratio_TeV:.4f} TeV^-1")

# Thermal-relic direct detection SI cross section (heavy m_S limit)
mu_N = m_N  # heavy limit
sigma_SI_heavy = (ratio_GeV**2 * f_N**2 / (4.0 * np.pi)) * (mu_N**2 * m_N**2 / m_h**4) * GeV2_to_cm2
print(f"sigma_SI (thermal, heavy limit, f_N=0.30) = {sigma_SI_heavy:.3e} cm^2")
for fn in [0.26, 0.28, 0.30, 0.32]:
    s = (ratio_GeV**2 * fn**2 / (4.0 * np.pi)) * (mu_N**2 * m_N**2 / m_h**4) * GeV2_to_cm2
    print(f"  f_N={fn:.2f}: sigma_SI = {s:.3e} cm^2")

# Compare with digitized LZ 2024 (arXiv:2410.17036, 90% CL median/observed)
# At 1 TeV, LZ 2024 observed limit ~ 2.9e-46 cm^2 -> linear scaling at high m_S: 2.9e-46 * (m_S / 1 TeV)
for s1TeV in [2.6e-46, 2.8e-46, 2.9e-46, 3.0e-46]:
    m_wall = sigma_SI_heavy / s1TeV  # in TeV
    lam_wall = ratio_TeV * m_wall
    print(f"  LZ24(1 TeV)={s1TeV:.2e} => m_S >= {m_wall:.2f} TeV, lambda_HS(m_S) >= {lam_wall:.3f}")

# Check m_S corresponding to lambda_HS = 0.66 (Planck no-LP) and 4*pi/sqrt(2) (tree unitarity)
for label, lam_max in [("Planck no-LP (0.66)", 0.66), ("Tree unitarity (4pi/sqrt2)", 4*np.pi/np.sqrt(2))]:
    print(f"  {label}: lambda_max={lam_max:.4f} => m_S_max = {lam_max / ratio_TeV:.2f} TeV")
