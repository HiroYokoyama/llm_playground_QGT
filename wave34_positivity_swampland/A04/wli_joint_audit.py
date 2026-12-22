#!/usr/bin/env python3
"""
Follow-up exact joint intersection audit:
Intersects W33-A5 dissipation target (C_T in [2.31e-3, 2.90e-2]) with
symmetric residual thermal mass & P-ACT-LB 1-sigma (|Delta n_s| <= 0.0034)
at BOTH generic renormalization scale (mu = T) and tuned scale (mu = 1.764 T
where the O(m^4) log vanishes identically at T_*).
"""

import csv
import json
import os
import numpy as np
from wli_microphysics_audit import (
    wli_potential_components, A_F, OUT_DIR
)

ToH_star = 48.0
Q_star = 0.15
sigma_ns = 0.0034
dns_deta = 2.0 / (1.0 + Q_star)
mu_tuned = np.sqrt(A_F) * np.exp(-0.75)  # ~1.76389 T, zeroes [ln(a_F T^2/mu^2) - 3/2]
print(f"Tuned MS-bar scale mu_tuned / T = {mu_tuned:.5f}")

thetas = np.linspace(0, np.pi/2, 9)

with open(os.path.join(OUT_DIR, "ct_microphysics_scan.csv")) as f:
    ct_rows = list(csv.DictReader(f))

viable = [r for r in ct_rows if r["in_W33_target"] == "True" and r["perturbative_and_light"] == "True"]
print(f"Loaded {len(viable)} viable dissipation points from ct_microphysics_scan.csv")

joint_rows = []
pass_mu_T_sr = 0
pass_mu_T_1sig = 0
pass_mu_tuned_sr = 0
pass_mu_tuned_1sig = 0

for r in viable:
    g = float(r["g"])
    h = float(r["h"])
    gmT = float(r["gM_over_T"])
    M_over_T = gmT / g
    ct = float(r["C_T_exact"])

    d2_muT = max(abs(wli_potential_components(th, 1.0, g, g, h, h, M_over_T, mu=1.0)["d2V_1loop"]) for th in thetas)
    d2_mut = max(abs(wli_potential_components(th, 1.0, g, g, h, h, M_over_T, mu=mu_tuned)["d2V_1loop"]) for th in thetas)

    mT2_H2_muT = d2_muT * ToH_star**2
    mT2_H2_mut = d2_mut * ToH_star**2
    keff_muT = mT2_H2_muT / 3.0
    keff_mut = mT2_H2_mut / 3.0
    dns_muT = dns_deta * keff_muT
    dns_mut = dns_deta * keff_mut

    if keff_muT < 0.1: pass_mu_T_sr += 1
    if dns_muT <= sigma_ns: pass_mu_T_1sig += 1
    if keff_mut < 0.1: pass_mu_tuned_sr += 1
    if dns_mut <= sigma_ns: pass_mu_tuned_1sig += 1

    joint_rows.append({
        "g": g, "h": h, "M_over_T": M_over_T, "gM_over_T": gmT, "C_T_exact": ct,
        "Q_at_48": ct * 48.0 / 3.0,
        "keff_muT": keff_muT, "dns_muT": dns_muT,
        "keff_mu_tuned": keff_mut, "dns_mu_tuned": dns_mut,
        "pass_muT_1sig": bool(dns_muT <= sigma_ns),
        "pass_mutuned_1sig": bool(dns_mut <= sigma_ns),
    })

print(f"\nJoint survival counts out of {len(viable)} W33-A5 dissipation-viable points (at T*/H*=48, Q*=0.15):")
print(f"  Generic mu = T:            slow-roll (k_eff < 0.1) = {pass_mu_T_sr}/{len(viable)},  P-ACT-LB 1-sig (|Dn_s|<=0.0034) = {pass_mu_T_1sig}/{len(viable)}")
print(f"  Tuned   mu = 1.7639 T:     slow-roll (k_eff < 0.1) = {pass_mu_tuned_sr}/{len(viable)},  P-ACT-LB 1-sig (|Dn_s|<=0.0034) = {pass_mu_tuned_1sig}/{len(viable)}")

print("\nBest joint survivors (sorted by dns_muT):")
for jr in sorted(joint_rows, key=lambda x: x["dns_muT"])[:10]:
    print(f"  g={jr['g']:.2f}, h={jr['h']:.2f}, M/T={jr['M_over_T']:4.1f} (m/T={jr['gM_over_T']:.2f}) | "
          f"C_T={jr['C_T_exact']:.5f} (Q48={jr['Q_at_48']:.3f}) | "
          f"mu=T: k_eff={jr['keff_muT']:.2e}, Dn_s={jr['dns_muT']:.2e} | "
          f"mu=1.76T: k_eff={jr['keff_mu_tuned']:.2e}, Dn_s={jr['dns_mu_tuned']:.2e}")

with open(os.path.join(OUT_DIR, "joint_survival_audit.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(joint_rows[0].keys()))
    w.writeheader()
    w.writerows(joint_rows)

with open(os.path.join(OUT_DIR, "joint_survival_summary.json"), "w") as f:
    json.dump({
        "mu_tuned_over_T": float(mu_tuned),
        "total_viable_dissipation": len(viable),
        "pass_mu_T_slow_roll": pass_mu_T_sr,
        "pass_mu_T_1sigma_ns": pass_mu_T_1sig,
        "pass_mu_tuned_slow_roll": pass_mu_tuned_sr,
        "pass_mu_tuned_1sigma_ns": pass_mu_tuned_1sig,
        "top10_survivors": sorted(joint_rows, key=lambda x: x["dns_muT"])[:10],
    }, f, indent=2)
