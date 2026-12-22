#!/usr/bin/env python3
"""
Wave 29 Track A7 — Script 4:
Master synthesis combining all Branch I (pure causal-set BD4 EFT) bounds on ell_s and M_LW
across fifth-force torsion balance, GW dispersion/dephasing, and BH static tidal Love numbers.
"""

import json
import csv

L_pl_m = 1.616255e-35
hbar_c_eV_m = 1.973269804e-7
RE_MLW_DIM = 5.05224

with open("fifth_force_bounds.json") as f:
    ff = json.load(f)
with open("gw_dispersion_bounds.json") as f:
    gw = json.load(f)
with open("bh_tidal_love_bounds.json") as f:
    tl = json.load(f)

rows = []

def add_row(channel, observable, status, ell_s_max_m, notes):
    M_lw_min_eV = (RE_MLW_DIM * hbar_c_eV_m) / ell_s_max_m
    rows.append({
        "channel": channel,
        "observable": observable,
        "status": status,
        "ell_s_max_m": ell_s_max_m,
        "ell_s_max_um": ell_s_max_m * 1e6,
        "ell_s_over_L_pl": ell_s_max_m / L_pl_m,
        "Re_M_LW_min_eV": M_lw_min_eV,
        "notes": notes,
    })

# 1. Fifth-force (Eot-Wash)
add_row(
    "Fifth-Force (Current)",
    "Eot-Wash Yukawa pole (lambda<=50 um, alpha=1 benchmark)",
    "Active bound",
    ff["yukawa_lw_bounds"]["EW_50um_phi0"]["ell_s_direct_um"] * 1e-6,
    "Direct range lambda_LW = ell_s / 5.05224 <= 50 um",
)
add_row(
    "Fifth-Force (Current)",
    "Eot-Wash Yukawa pole (lambda<=38 um, alpha=4/3, phi=0)",
    "Active bound",
    ff["yukawa_lw_bounds"]["EW_38um_phi0"]["ell_s_amp_matched_um"] * 1e-6,
    "Amplitude-matched at r=52 um; slow oscillation (Im/Re = -0.0743)",
)
add_row(
    "Fifth-Force (Current)",
    "Eot-Wash combined (LW pole + c_{2,log} ell_s^2/r^3 tail at 52 um)",
    "Active bound",
    ff["combined_EW_52um_bound"]["dim2_tail_ell_s_um"] * 1e-6,
    "Dominated by non-analytic power-law tail (eps=exp(-52/38)=0.2545)",
)
add_row(
    "Fifth-Force (Current)",
    "Eot-Wash power-law tail (beta_2(1mm) <= 1e-3)",
    "Active bound",
    ff["beta2_1mm_benchmark_bounds"]["beta2_0.001_at_1mm"]["ell_s_m"],
    "From c_{2,log}*(ell_s/r)^2; non-exponential tail dominates at large r",
)
add_row(
    "Fifth-Force (Current)",
    "Eot-Wash dim-2 log tail (r=52 um, |dV/V_N| <= 0.01)",
    "Active bound (model-dep)",
    ff["log_dim2_ell_s2_over_r3_bounds"]["r_52um_eps_0.01"]["ell_s_m"],
    "Tightest lab bound if fractional 1/r^3 deviation constrained to 1% at 52 um",
)

# 2. GW Dispersion (Current & Future)
add_row(
    "GW Speed (Current)",
    "GW170817 + GRB170817A (|dv_g/c| <= 3e-15, k^4+k^4 ln k)",
    "Active bound",
    gw["bounds"]["GW170817_speed"]["power_4_k4"]["dvg_bound_at_f_ref_tot"]["ell_s_m"],
    "Phenomenological dispersion w^2=k^2 F_4(k^2 ell_s^2); vanishes in pure Lorentz-invariant vacuum",
)
add_row(
    "GW Dephasing (Current)",
    "GW170817 phase shift (f=500 Hz, dPsi=0.5 rad, k^4+k^4 ln k)",
    "Active bound (if LIV)",
    gw["bounds"]["GW170817_speed"]["power_4_k4"]["dpsi_at_f_high_tot"]["ell_s_m"],
    "Huge baseline amplification k*D_4 ~ 10^20; dominated by k^4 ln k",
)
add_row(
    "GW Dephasing (Current/Near)",
    "LIGO O4/O5 30+30 M_sun 400 Mpc (dPsi=0.1 rad, k^4+k^4 ln k)",
    "Current/Near-term",
    gw["bounds"]["LIGO_O4_O5_30Msun_400Mpc"]["power_4_k4"]["dpsi_at_f_high_tot"]["ell_s_m"],
    "Falsifies ell_s > 2.48 um if BD4 dispersion applies",
)
add_row(
    "GW Dephasing (Future)",
    "ET/CE 30+30 M_sun 400 Mpc (dPsi=0.01 rad, k^4+k^4 ln k)",
    "Next-gen future",
    gw["bounds"]["ET_CE_30Msun_400Mpc"]["power_4_k4"]["dpsi_at_f_high_tot"]["ell_s_m"],
    "Tightest GW dispersion reach: 0.77 um (M_LW >= 1.30 eV)",
)
add_row(
    "GW Dephasing (Future)",
    "ET/CE 30+30 M_sun 400 Mpc (dPsi=0.01 rad, k^6+k^6 ln k)",
    "Next-gen future (alt)",
    gw["bounds"]["ET_CE_30Msun_400Mpc"]["power_6_k6"]["dpsi_at_f_high_tot"]["ell_s_m"],
    "Weaker if F_4 enters at O(k^4 ell_s^4): 0.41 m",
)
add_row(
    "GW Dephasing (Future)",
    "LISA 1e6+1e6 M_sun 1 Gpc (dPsi=0.001 rad, k^4+k^4 ln k)",
    "Next-gen future",
    gw["bounds"]["LISA_1e6Msun_1Gpc"]["power_4_k4"]["dpsi_at_f_high_tot"]["ell_s_m"],
    "Low frequency (0.01 Hz) limits k^4 dispersion reach to 0.82 m",
)

# 3. BH Static Tidal Love Numbers (Future)
add_row(
    "BH Love Number (Future)",
    "ET/CE M=10 M_sun, O((ell_s/r_s)^2) BD4, sigma_k2=1e-4",
    "Next-gen future",
    tl["mass_bounds"]["M_10Msun"]["O_ell2"]["sigma_1e-04"]["BD4_c2log_ell_s_m"],
    "Uncompetitive vs Eot-Wash by ~7 orders of magnitude",
)
add_row(
    "BH Love Number (Future)",
    "ET/CE M=30 M_sun, O((ell_s/r_s)^2) BD4, sigma_k2=1e-4",
    "Next-gen future",
    tl["mass_bounds"]["M_30Msun"]["O_ell2"]["sigma_1e-04"]["BD4_c2log_ell_s_m"],
    "Uncompetitive vs Eot-Wash by ~7.5 orders of magnitude",
)
add_row(
    "BH Love Number (Future)",
    "ET/CE M=10 M_sun, O((ell_s/r_s)^4) O(1) EFT, sigma_k2=1e-4",
    "Next-gen future",
    tl["mass_bounds"]["M_10Msun"]["O_ell4"]["sigma_1e-04"]["O1_EFT_ell_s_m"],
    "Requires macroscopic ell_s ~ 3 km (excluded by Eot-Wash & GW)",
)
add_row(
    "BH Love Number (Future)",
    "LISA M=1e6 M_sun, O((ell_s/r_s)^2) BD4, sigma_k2=1e-4",
    "Next-gen future",
    tl["mass_bounds"]["M_1e6Msun"]["O_ell2"]["sigma_1e-04"]["BD4_c2log_ell_s_m"],
    "Completely uncompetitive (~2.6e8 m)",
)

with open("master_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

summary = {
    "track": "Wave 29 Track A7 (ICSF-HTN)",
    "branch": "Branch I (pure causal-set BD4 EFT)",
    "bounds_table": rows,
    "falsifiable_windows": {
        "if_phenomenological_k4_dispersion_applies": {
            "current_best_ell_s_um": 2.4842,
            "current_best_source": "LIGO O4/O5 dephasing (or 8.37 um GW170817 dephasing)",
            "future_best_ell_s_um": 0.7677,
            "future_best_source": "ET/CE 30+30 M_sun at 400 Mpc (dPsi=0.01 rad)",
            "window_ell_s_um": [0.7677, 2.4842],
            "window_Re_M_LW_eV": [0.4013, 1.2986],
            "width_decades": 0.51,
        },
        "if_strictly_lorentz_invariant_vacuum_dispersion_zero": {
            "current_best_ell_s_um": 42.21,
            "current_best_source": "Eot-Wash combined (LW Yukawa + dim-2 log tail at 52 um, eps=0.2545); or 8.33-50.65 um depending on power-law eps/beta_2",
            "future_best_source": "Next-gen sub-10-micron torsion/Casimir/optomechanical fifth-force experiments (NOT GW detectors or BH Love numbers)",
            "BH_Love_numbers_detectable_at_allowed_ell_s": False,
        },
    },
}

with open("master_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("=== MASTER SUMMARY TABLE ===")
for r in rows:
    print(f"{r['channel']:28s} | {r['ell_s_max_m']:.3e} m ({r['ell_s_max_um']:.3e} um) | M_LW >= {r['Re_M_LW_min_eV']:.3e} eV | {r['observable']}")
