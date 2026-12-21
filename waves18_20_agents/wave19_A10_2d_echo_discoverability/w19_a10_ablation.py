#!/usr/bin/env python3
"""Supplementary sensitivity check: ngEHT ablation & kappa_rad slice table."""
import numpy as np
import json
from w19_a10_bayesian_posterior import (
    compute_evidences, r0_eff_chaotic_stretched, r0_eff_chaotic_rational,
    r0_eff_thermal_coupled, r0_crit_a099, gw_echo_snr_5sigma_scaled,
    COH_CHI4_MID, COH_INCOH, R0_OBS_5SIG_UNIMODAL, R0_OBS_5SIG_HIERARCH,
    SIGMA_LOGRG_MID, R_BASE_STRETCHED,
)

print("=== ngEHT ABLATION (S1 NullEcho & S7 Detect R0=0.30, Unimodal, FLAT) ===")
for inc in [False, True]:
    e1 = compute_evidences(0.00, R0_OBS_5SIG_UNIMODAL, SIGMA_LOGRG_MID, R_BASE_STRETCHED, include_ngeht=inc, prior_type="FLAT")
    e7 = compute_evidences(0.30, R0_OBS_5SIG_UNIMODAL, SIGMA_LOGRG_MID, R_BASE_STRETCHED, include_ngeht=inc, prior_type="FLAT")
    tag = "GW+Cosmo+ngEHT" if inc else "GW+Cosmo only "
    print(f"{tag} | S1: H2/H1={e1['lnB_H2_H1']:+6.2f}, H3/H1={e1['lnB_H3_H1']:+6.2f}, H3/H2={e1['lnB_H3_H2']:+6.2f} | S7: H2/H1={e7['lnB_H2_H1']:+7.2f}, H3/H1={e7['lnB_H3_H1']:+7.2f}, H3/H2={e7['lnB_H3_H2']:+6.2f}")

print("\n=== POINTWISE SLICE AT T_eff/T_H = 1.0 (Canonical OWA, R0_crit(a=0.99)=1.1162) ===")
k_pts = [0.05, 0.25, 0.50, 0.75, 0.88, 1.00, 1.50, 2.00]
hdr = f"{'kappa_rad':9s} | {'R0_str':7s} | {'R0_rat':7s} | {'R_obs(c4)':9s} | {'R_obs(inc)':10s} | {'SNR_uni':7s} | {'SNR_hie':7s} | {'Status(uni)'}"
print(hdr)
print("-" * len(hdr))
for k in k_pts:
    rs = float(r0_eff_chaotic_stretched(k))
    rr = float(r0_eff_chaotic_rational(k))
    ro_c4 = rs * COH_CHI4_MID
    ro_inc = rs * COH_INCOH
    snr_u = float(gw_echo_snr_5sigma_scaled(ro_c4, R0_OBS_5SIG_UNIMODAL))
    snr_h = float(gw_echo_snr_5sigma_scaled(ro_c4, R0_OBS_5SIG_HIERARCH))
    st = "5sig DISC/FALS" if ro_c4 >= R0_OBS_5SIG_UNIMODAL else "HIDDEN (<5sig)"
    print(f"{k:9.2f} | {rs:7.4f} | {rr:7.4f} | {ro_c4:9.4f} | {ro_inc:10.4f} | {snr_u:7.2f} | {snr_h:7.2f} | {st}")

print("\n=== EXACT 5-SIGMA THRESHOLD CHECK AT T_eff/T_H = 1, 5, 10 ===")
for t in [1.0, 5.0, 10.0]:
    rc = float(r0_crit_a099(t))
    print(f"T_eff/T_H={t:4.1f}: R0_crit(a=0.99)={rc:.4f} | R_coupled(k=0.05)={float(r0_eff_thermal_coupled(0.05, t)):.4f} | R_coupled(k=0.25)={float(r0_eff_thermal_coupled(0.25, t)):.4f} | R_coupled(k=1.0)={float(r0_eff_thermal_coupled(1.0, t)):.4f}")
