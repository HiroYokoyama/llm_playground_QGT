"""
Supplementary verification script for Wave 8 Agent 1:
1. Check exact UV coefficient of F_BD(k) - 4/sqrt(6) and verify sign/power.
2. Check EMS / BBMM modified return probability P_mod(sigma) using regulated propagator
   G(k^2) = 1 / F_BD(k^2) (Wait: for constant UV plateau, G(k^2) -> const!).
3. Check discrete B_eps spectral dimension in the relevant intermediate sigma window
   and verify 2*sigma*lambda_min asymptote vs shifted (lambda - lambda_min).
"""

import numpy as np
from scipy import integrate, special, linalg
from wave8_bd_spectral_dim import F_BD_4D_exact, f4_kernel

# 1. Exact UV tail check: F_BD(k) - 4/sqrt(6)
plateau = 4.0 / np.sqrt(6.0)
print("=== UV Tail Exact Sign & Coefficient ===")
for k in [10.0, 20.0, 30.0, 50.0, 80.0, 100.0]:
    f = F_BD_4D_exact(k)
    diff = f - plateau
    print(f"  k={k:6.1f}  F_BD={f:.10f}  F_BD - |a0| = {diff:+.6e}  (F_BD-|a0|)*k^4 = {diff*k**4:+.6f}")

# 2. Check integral of e^{-sigma * F_BD} for small/intermediate sigma with UV cutoff Lambda
# Compare P_Lambda(sigma) vs P_flat(sigma) = int_0^Lambda k^3 e^{-sigma k^2} dk
# and vs P_FRG(sigma) for a simple 4D AS FRG dispersion F_FRG(k^2) = k^2 * (1 + k^2)^1
# (in AS gravity near UV fixed point, anomalous dimension eta_N = -2 => Z_k ~ k^2 => F(k^2) ~ k^4 -> d_S = 2!)
k_grid = np.geomspace(1e-3, 100.0, 500)
F_bd = np.array([F_BD_4D_exact(k) for k in k_grid])
F_frg = k_grid**2 + k_grid**4  # exact toy model of 4D -> 2D crossover (d_S = 4 in IR, d_S = 2 in UV)
F_std = k_grid**2              # free 4D scalar (d_S = 4 everywhere)

sigma_grid = np.geomspace(1e-2, 1e3, 250)
log_s = np.log(sigma_grid)
lk = np.log(k_grid)

P_bd  = np.array([np.trapezoid(k_grid**4 * np.exp(-s * F_bd), lk)  for s in sigma_grid])
P_frg = np.array([np.trapezoid(k_grid**4 * np.exp(-s * F_frg), lk) for s in sigma_grid])
P_std = np.array([np.trapezoid(k_grid**4 * np.exp(-s * F_std), lk) for s in sigma_grid])

dS_bd  = -2.0 * np.gradient(np.log(P_bd), log_s)
dS_frg = -2.0 * np.gradient(np.log(P_frg), log_s)
dS_std = -2.0 * np.gradient(np.log(P_std), log_s)

print("\n=== Side-by-Side Comparison (Lambda * l_eps = 100) ===")
print(f"  {'sigma/l_eps^2':>14s}  {'d_S^BD':>10s}  {'d_S^FRG(k2+k4)':>15s}  {'d_S^free(k2)':>13s}  {'diff(BD-FRG)':>13s}")
for s_t in [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 300.0, 500.0]:
    i = np.argmin(np.abs(sigma_grid - s_t))
    print(f"  {sigma_grid[i]:14.4f}  {dS_bd[i]:10.4f}  {dS_frg[i]:15.4f}  {dS_std[i]:13.4f}  {dS_bd[i]-dS_frg[i]:+13.4f}")

# 3. Check 1D-momentum regulated EMS/BBMM propagator:
# If we use the *inverse* operator / return probability with IR-to-UV cutoff at Lambda = 1/l_eps:
m_l = k_grid <= 1.0
print("\n=== Regime k*l_eps <= 1.0 Only (below non-locality scale) ===")
lk1 = np.log(k_grid[m_l])
P_bd1 = np.array([np.trapezoid(k_grid[m_l]**4 * np.exp(-s * F_bd[m_l]), lk1) for s in sigma_grid])
dS_bd1 = -2.0 * np.gradient(np.log(P_bd1), log_s)
for s_t in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 500.0]:
    i = np.argmin(np.abs(sigma_grid - s_t))
    print(f"  sigma/l_eps^2 = {sigma_grid[i]:8.3f}  d_S^BD(Lambda*l=1) = {dS_bd1[i]:8.4f}")
