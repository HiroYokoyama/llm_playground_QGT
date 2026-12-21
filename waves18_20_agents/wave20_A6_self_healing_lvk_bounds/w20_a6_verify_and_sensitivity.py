#!/usr/bin/env python3
"""
Wave 20 Agent 6 verification & sensitivity check script.
Pure local Python (numpy/scipy only). Zero network calls.
"""

import numpy as np
from w20_a6_population_sgwb import (
    horizon_euclidean_gpc,
    horizon_redshift,
    dL_of_z_gpc,
    omega_gw_spectrum,
    annual_detection_rate,
    snr_squared_at_z,
)

print("=" * 78)
print("W20-A6 VERIFICATION & SENSITIVITY CHECKS")
print("=" * 78)

# 1. Fixed ET-D triangular optimal Euclidean horizon check
print("\n[1] Optimal Euclidean Horizon (mode='opt' includes ET-D 3-IFO triangular factor):")
for det, M, lbl in [
    ("ET-D-1L", 60.0, "ET-D (1L)"),
    ("ET-D",    60.0, "ET-D (3-IFO tri)"),
    ("CE",      60.0, "CE (40km)"),
    ("LISA",    1e6,  "LISA"),
]:
    d_lo = horizon_euclidean_gpc(M, 0.001, det, snr_thr=8.0, mode="opt")
    d_hi = horizon_euclidean_gpc(M, 0.043, det, snr_thr=8.0, mode="opt")
    print(f"  {lbl:18s} | M={M:7.0e} | D_L^opt = {d_lo:7.2f} - {d_hi:7.2f} Gpc")

# 2. Sky-averaged SNR at z=10, 15, 20 for CE (60 Msun) and LISA (10^6 Msun)
print("\n[2] High-z SNR Check (sky+pol+inc averaged) for CE & LISA:")
for det, M, eps in [("CE", 60.0, 0.005), ("CE", 60.0, 0.043),
                    ("LISA", 1e6, 0.001), ("LISA", 1e6, 0.043)]:
    snrs = [np.sqrt(snr_squared_at_z(M, eps, z, det, mode="sky_inc_avg")) for z in [1.0, 5.0, 10.0, 15.0, 20.0]]
    print(f"  {det:5s} M={M:6.0e} eps={eps*100:3.1f}% | SNR(z=1,5,10,15,20) = " +
          ", ".join(f"{s:6.1f}" for s in snrs))

# 3. Stellar SGWB bound at peak (219 Hz) and check redshift contribution at 25 Hz
print("\n[3] Peak vs 25 Hz SGWB Bound (comparing to flat Omega_GW < 3.4e-9):")
f_arr = np.geomspace(10.0, 2000.0, 200)
om = omega_gw_spectrum(f_arr, eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0, pop="stellar", R0_stellar=24.0)
idx_pk = np.argmax(om)
f_pk = f_arr[idx_pk]
om_pk = om[idx_pk]
om_25 = omega_gw_spectrum([25.0], eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0, pop="stellar", R0_stellar=24.0)[0]
print(f"  f_peak = {f_pk:.1f} Hz | Omega_GW(f_peak) = {om_pk:.3e} (at f_ov*eps = 1e-3)")
print(f"  Bound if flat 3.4e-9 held at f_peak: f_ov*(E_rad/M) < {1e-3 * 3.4e-9 / om_pk:.4f}")
print(f"  Bound at 25 Hz (3.4e-9):             f_ov*(E_rad/M) < {1e-3 * 3.4e-9 / om_25:.1f}")
print(f"  Ratio Omega_GW(f_peak)/Omega_GW(25Hz) = {om_pk / om_25:.1f}x")

# 4. Compare to actual stellar BBH inspiral-merger-ringdown SGWB benchmark (~5e-10 at 25 Hz)
print("\n[4] Check Maximum Physical F5^PF SGWB (f_overspin = 1.0, eps = 4.3%):")
max_scale = 0.043 / 1e-3
print(f"  Max Omega_GW(25 Hz)   = {om_25 * max_scale:.3e}  (ratio to 3.4e-9 limit: {om_25 * max_scale / 3.4e-9:.3e})")
print(f"  Max Omega_GW(219 Hz)  = {om_pk * max_scale:.3e}  (ratio to 3.4e-9 limit: {om_pk * max_scale / 3.4e-9:.3e})")

# 5. SMBBH bracket check (3 to 100 yr^-1) for LISA N_det and SGWB peak
print("\n[5] SMBBH Rate Bracket Check (Heavy-seed 3/yr vs Light-seed 100/yr):")
for rate in [3.0, 15.0, 100.0]:
    nd_lo = annual_detection_rate(0.001, 1.0, "LISA", ell_over_ellmax=1.0, pop="smbbh", smbbh_total_rate=rate)
    nd_hi = annual_detection_rate(0.043, 1.0, "LISA", ell_over_ellmax=1.0, pop="smbbh", smbbh_total_rate=rate)
    om_sm = omega_gw_spectrum([3e-3], eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0,
                              pop="smbbh", smbbh_total_rate=rate)[0]
    print(f"  R_SMBBH={rate:5.1f}/yr | LISA N_det(f=1) = {nd_lo:5.2f}-{nd_hi:5.2f}/yr | "
          f"Om_GW(3 mHz)@1e-3 = {om_sm:.3e}")

# 6. Check sensitivity of Omega_GW(25 Hz) to lower-edge f_lo (ell/ell_max) and R0
print("\n[6] Check exact spectral scaling of Omega_GW(f) between 25 Hz and 50 Hz:")
for f_test in [20.0, 25.0, 35.0, 50.0, 100.0, 200.0, 300.0]:
    v = omega_gw_spectrum([f_test], eps_rad=1e-3, f_overspin=1.0, ell_over_ellmax=1.0, pop="stellar")[0]
    print(f"  f = {f_test:5.0f} Hz -> Omega_GW = {v:.3e} (at f_ov*eps = 1e-3)")
