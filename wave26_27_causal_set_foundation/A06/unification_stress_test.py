"""
Wave 26 Agent 6: Zero-Free-Parameter Unification Stress Test
& Parameter-Economy / Falsifiability Comparison.

Pure-local Python computation (numpy + matplotlib only).
Tests strict single-scale unification l_0 = c_0 * l_P (k_eff = 0 or 1)
against Minimal Unified ICSF-HTN (k_eff = 2: l_0, alpha_R)
and Extended Macroscopic-Core ICSF-HTN v12 (k_eff = 4: l_0, alpha_R, l_macro, eta_abs).
"""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/working_dir/c_ee8ee21bc24d20bd"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Fundamental physical constants (CODATA 2018/2022, SI exact)
# ---------------------------------------------------------------------------
G = 6.67430e-11          # m^3 kg^-1 s^-2
HBAR = 1.054571817e-34   # J s
C = 2.99792458e8         # m s^-1
EV_TO_J = 1.602176634e-19
GEV_TO_J = EV_TO_J * 1e9
M_SUN = 1.98841e30       # kg

L_P = math.sqrt(HBAR * G / C**3)                # 1.616255e-35 m
T_P = L_P / C                                    # 5.391247e-44 s
M_P_KG = math.sqrt(HBAR * C / G)                 # 2.176434e-8 kg
M_P_GEV = (M_P_KG * C**2) / GEV_TO_J             # 1.220890e19 GeV
M_PL_RED_GEV = M_P_GEV / math.sqrt(8.0 * math.pi) # 2.435363e18 GeV
M_PL_RED_KG = M_P_KG / math.sqrt(8.0 * math.pi)

# Observed CMB / BH benchmarks
A_S_OBS = 2.10e-9        # Planck 2018 scalar amplitude at k_* = 0.05 Mpc^-1
N_STAR_LIST = [50.0, 55.0, 60.0]
G_STAR_AS = 0.707        # Canonical AS fixed point (EH truncation)
LAMBDA_STAR_AS = 0.193
OMEGA_BR = 118.0 / (15.0 * math.pi)  # Bonanno-Reuter canonical ~2.504
GAMMA_BR = 9.0 / 2.0

def r_s(mass_kg):
    return 2.0 * G * mass_kg / C**2

def echo_delay_proper_wall(mass_solar, l_0=L_P, spin_a=0.0):
    """
    Round-trip GW echo delay from photon sphere to a wall at proper distance l_0
    outside the horizon.
    Schwarzschild (a=0): delta_r = l_0^2 / (4 r_s), |r_*| = r_s ln(4 r_s^2 / l_0^2)
      => Delta t_echo = 2 |r_*| / c = 4 (r_s / c) ln(2 r_s / l_0).
    Kerr (0 < a < 1): horizon radius r_+ = M (1 + sqrt(1-a^2)),
      Delta t_echo ~ 2 r_s_eff ln(2 r_s / l_0) where
      r_s_eff = (2 G M / c^2) * [1 + 1 / sqrt(1 - a^2)] / 2 * 2
      (Cardoso et al. 2016: t_echo ~ 2 M (1 + (1-a^2)^(-1/2)) ln(M / l_P) for proper l_P).
    """
    M = mass_solar * M_SUN
    rs = r_s(M)
    r_geo = rs / 2.0  # GM/c^2
    if spin_a == 0.0:
        return 4.0 * (rs / C) * math.log(2.0 * rs / l_0)
    else:
        factor = 1.0 + 1.0 / math.sqrt(1.0 - spin_a**2)
        return 2.0 * (r_geo / C) * factor * math.log((2.0 * rs / l_0)**2)

def echo_delay_coord_wall(mass_solar, l_0=L_P):
    """Naive coordinate cutoff delta_r = l_0: Delta t_echo = 2 (r_s / c) ln(r_s / l_0)."""
    rs = r_s(mass_solar * M_SUN)
    return 2.0 * (rs / C) * math.log(rs / l_0)

# ---------------------------------------------------------------------------
# 2. Strict Single-Scale Unification (l_0 = c_0 * l_P)
# ---------------------------------------------------------------------------
c0_values = [0.1, 1.0, 10.0, 100.0]

# Starobinsky required parameters to match Planck 2018 A_s = 2.10e-9
starobinsky_benchmarks = {}
for N_star in N_STAR_LIST:
    # A_s = N_*^2 / (24 pi^2 (M_Pl_red / M_inf)^2)
    ratio_sq = (N_star**2) / (24.0 * math.pi**2 * A_S_OBS)  # (M_Pl_red / M_inf)^2
    alpha_R_req = ratio_sq / 6.0  # alpha_R = M_Pl_red^2 / (6 M_inf^2)
    M_inf_GeV = M_PL_RED_GEV / math.sqrt(ratio_sq)
    l_inf_m = (HBAR * C) / (M_inf_GeV * GEV_TO_J)
    n_s = 1.0 - 2.0 / N_star
    r_tensor = 12.0 / (N_star**2)
    starobinsky_benchmarks[f"N={int(N_star)}"] = {
        "N_star": N_star,
        "M_Pl_red_over_M_inf": round(math.sqrt(ratio_sq), 2),
        "alpha_R_required": float(f"{alpha_R_req:.4e}"),
        "M_inf_GeV": float(f"{M_inf_GeV:.4e}"),
        "l_inf_over_l_P": float(f"{l_inf_m / L_P:.4e}"),
        "n_s": round(n_s, 5),
        "r": round(r_tensor, 5),
    }

# Exact N_* yielding alpha_R = 9.86e8 (referenced in prompt)
alpha_R_prompt = 9.86e8
ratio_sq_prompt = 6.0 * alpha_R_prompt
M_inf_prompt_GeV = M_PL_RED_GEV / math.sqrt(ratio_sq_prompt)
N_star_prompt = math.sqrt(24.0 * math.pi**2 * A_S_OBS * ratio_sq_prompt)

# Single-scale prediction for Inflation when alpha_R is FORCED to O(1) (M_inf = M_Pl_red / c_0)
single_scale_inflation = {}
for c0 in c0_values:
    # M_inf = M_Pl_red / c_0 => alpha_R = c_0^2 / 6
    alpha_R_forced = (c0**2) / 6.0
    N_ref = 55.0
    A_s_pred = (N_ref**2) / (24.0 * math.pi**2 * (c0**2))
    mismatch_factor = A_s_pred / A_S_OBS
    alpha_mismatch = alpha_R_prompt / alpha_R_forced
    single_scale_inflation[f"c0={c0}"] = {
        "c0": c0,
        "M_f_over_m_P": 1.0 / c0,
        "alpha_R_forced": float(f"{alpha_R_forced:.4e}"),
        "A_s_predicted_N55": float(f"{A_s_pred:.4e}"),
        "A_s_mismatch_factor": float(f"{mismatch_factor:.4e}"),
        "alpha_R_mismatch_factor": float(f"{alpha_mismatch:.4e}"),
        "status": "FAIL" if mismatch_factor > 10.0 else "PASS",
    }

# ---------------------------------------------------------------------------
# 3. Astrophysical BH QNM Shifts vs GW Echoes
# ---------------------------------------------------------------------------
bh_masses_solar = [30.0, 62.0, 1.0e6, 4.3e6]  # 30 M_sun, GW150914 remnant, MBH, Sgr A*
bh_results = {}
for M_sol in bh_masses_solar:
    M_kg = M_sol * M_SUN
    rs = r_s(M_kg)
    # Bonanno-Reuter metric correction at photon sphere r ~ 1.5 r_s:
    # delta G / G ~ -omega_BR * l_0^2 * gamma_BR * (r_s/2) / r^3
    r_ph = 1.5 * rs
    qnm_shift_lP = OMEGA_BR * GAMMA_BR * (L_P**2) * (0.5 * rs) / (r_ph**3)
    # Simple scaling O(l_P^2 / r_s^2)
    scaling_lP2_rs2 = (L_P / rs)**2
    # Critical mass for Bonanno-Reuter horizon existence: M_cr ~ 3.5 m_P
    # Macroscopic core needed for 1% QNM shift: l_macro / r_s ~ sqrt(0.01) = 0.1
    l_macro_1pct_m = 0.1 * rs
    l_macro_over_lP = l_macro_1pct_m / L_P

    dt_proper_ms = echo_delay_proper_wall(M_sol, L_P, spin_a=0.0) * 1e3
    dt_coord_ms = echo_delay_coord_wall(M_sol, L_P) * 1e3
    dt_kerr067_ms = echo_delay_proper_wall(M_sol, L_P, spin_a=0.67) * 1e3

    bh_results[f"{M_sol:g}_Msun"] = {
        "mass_solar": M_sol,
        "r_s_m": float(f"{rs:.5e}"),
        "l_P_over_r_s": float(f"{L_P / rs:.4e}"),
        "l_P2_over_r_s2": float(f"{scaling_lP2_rs2:.4e}"),
        "BR_delta_omega_over_omega_lP": float(f"{qnm_shift_lP:.4e}"),
        "observable_by_ET_CE_LISA": False,
        "ET_CE_LISA_approx_floor": 1.0e-3,
        "shortfall_orders_of_mag": round(math.log10(1.0e-3 / qnm_shift_lP), 1),
        "echo_delay_proper_wall_Schw_ms": round(dt_proper_ms, 2),
        "echo_delay_coord_wall_Schw_ms": round(dt_coord_ms, 2),
        "echo_delay_proper_wall_Kerr067_ms": round(dt_kerr067_ms, 2),
        "l_macro_for_1pct_QNM_m": float(f"{l_macro_1pct_m:.4e}"),
        "l_macro_over_l_P_for_1pct_QNM": float(f"{l_macro_over_lP:.4e}"),
    }

# ---------------------------------------------------------------------------
# 4. Sector-by-Sector Rigid Predictions under Single-Scale (l_0 = l_P)
# ---------------------------------------------------------------------------
sector_audit = {
    "causal_set_BD4": {
        "observable_or_quantity": "UV discreteness / nonlocality scale M_f",
        "single_scale_prediction": f"M_f = 1.00 M_P = {M_P_GEV:.3e} GeV",
        "empirical_or_consistency_bound": "M_f ~ 1 M_P (consistent; no Lorentz-violation violation for causal set)",
        "epistemic_tag": "PASS",
        "free_params_needed": 0,
    },
    "SJ_HTN_entanglement": {
        "observable_or_quantity": "Entanglement entropy area law S_ent = c_A A / (4 l_0^2)",
        "single_scale_prediction": "S_ent = A / (4 l_P^2) (requires c_A = 1 or l_0 = sqrt(c_A) l_P)",
        "empirical_or_consistency_bound": "Matches Bekenstein-Hawking scaling; O(1) coefficient c_A depends on UV regulator/cutoff",
        "epistemic_tag": "PARTIAL",
        "free_params_needed": 1,
    },
    "asymptotic_safety_UV_fp": {
        "observable_or_quantity": "Transition scale k_tr and dimensionless fixed point g_*",
        "single_scale_prediction": f"k_tr ~ m_P, g_* = {G_STAR_AS}, lambda_* = {LAMBDA_STAR_AS} (SM-dependent)",
        "empirical_or_consistency_bound": "g_* is fixed-point output (not free), but truncation-dependent (O(20-50%) scheme spread)",
        "epistemic_tag": "PARTIAL",
        "free_params_needed": 0,
    },
    "RG_improved_regular_BH": {
        "observable_or_quantity": "Astrophysical BH QNM shift delta omega / omega (30 M_sun)",
        "single_scale_prediction": f"{bh_results['30_Msun']['BR_delta_omega_over_omega_lP']:.2e} (pure O(l_P^2 / r_s^2))",
        "empirical_or_consistency_bound": "ET/CE/LISA sensitivity ~ 1e-3; shortfall ~ 75 orders of magnitude (exact GR ringdown)",
        "epistemic_tag": "FAIL (for O(1%) QNM) / PASS (as GR consistency)",
        "free_params_needed": 2,  # needs l_macro ~ O(M) and eta_abs to get O(1%) shifts
    },
    "starobinsky_inflation": {
        "observable_or_quantity": "CMB scalar amplitude A_s (via alpha_R = M_Pl_red^2 / (6 M_inf^2))",
        "single_scale_prediction": f"alpha_R = 1/6 -> A_s ~ {single_scale_inflation['c0=1.0']['A_s_predicted_N55']:.2e}",
        "empirical_or_consistency_bound": f"Planck 2018 A_s = {A_S_OBS:.2e} requires alpha_R ~ {alpha_R_prompt:.2e} (factor ~5.9e9 mismatch)",
        "epistemic_tag": "FAIL",
        "free_params_needed": 1,  # alpha_R
    },
    "gw_echoes": {
        "observable_or_quantity": "Echo delay Delta t_echo (30 M_sun)",
        "single_scale_prediction": f"{bh_results['30_Msun']['echo_delay_proper_wall_Schw_ms']:.1f} ms (proper l_P wall) / {bh_results['30_Msun']['echo_delay_coord_wall_Schw_ms']:.1f} ms (coord l_P wall)",
        "empirical_or_consistency_bound": "Observable in LVK O4/O5/ET/CE if reflectivity R != 0; logarithmic sensitivity survives l_0 = l_P",
        "epistemic_tag": "PASS (timing prediction) / PARTIAL (reflectivity model-dependent)",
        "free_params_needed": 0,
    },
}

# ---------------------------------------------------------------------------
# 5. Parameter Economy & Falsifiability Trade-Off Matrix
# ---------------------------------------------------------------------------
models = {
    "M0_Strict_Single_Scale_Fixed": {
        "name": "Strict Single-Scale (l_0 = l_P)",
        "k_eff": 0,
        "parameters": [],
        "action_closure": "Exact (1 scale fixed to l_P)",
        "CMB_A_s_status": "FAIL (off by ~6e9)",
        "CMB_r_prediction": "Invalid (A_s violated)",
        "QNM_shift_30Msun": f"{bh_results['30_Msun']['l_P2_over_r_s2']:.2e} (unobservable)",
        "GW_echo_30Msun_proper_ms": bh_results["30_Msun"]["echo_delay_proper_wall_Schw_ms"],
        "GW_echo_30Msun_coord_ms": bh_results["30_Msun"]["echo_delay_coord_wall_Schw_ms"],
        "hierarchies_required": 0,
        "falsifiable_observables": ["GW echoes at ~109 ms (proper l_P)", "Exact GR ringdown"],
        "overall_tag": "FAIL (CMB A_s kills strict single-scale)",
    },
    "M1_Single_Scale_Free_c0": {
        "name": "Single-Scale Floating (l_0 = c_0 l_P)",
        "k_eff": 1,
        "parameters": ["l_0 = c_0 l_P"],
        "action_closure": "Exact (1 scale)",
        "CMB_A_s_status": "FAIL (cannot simultaneously fix l_0 ~ l_P for area law and l_0 ~ 7.7e4 l_P for inflation)",
        "CMB_r_prediction": "r = 0.0033-0.0040 only if l_0 ~ 7.7e4 l_P (breaks UV/BH area law by ~6e9)",
        "QNM_shift_30Msun": f"O(c_0^2 * 10^-79) — still unobservable even at c_0 = 1e5 (~10^-69)",
        "GW_echo_30Msun_proper_ms": bh_results["30_Msun"]["echo_delay_proper_wall_Schw_ms"],
        "GW_echo_30Msun_coord_ms": bh_results["30_Msun"]["echo_delay_coord_wall_Schw_ms"],
        "hierarchies_required": 1,
        "falsifiable_observables": ["GW echoes", "Area law tension if c_0 >> 1"],
        "overall_tag": "FAIL (sector collision: inflation vs Planck scale)",
    },
    "M2_Minimal_Unified_ICSF_HTN": {
        "name": "Minimal Unified ICSF-HTN",
        "k_eff": 2,
        "parameters": ["l_0", "alpha_R"],
        "action_closure": "Derived from single R + alpha_R R^2 effective action with UV cutoff l_0",
        "CMB_A_s_status": "PASS (fixes alpha_R ~ 9.86e8)",
        "CMB_r_prediction": "r = 0.0033-0.0040 (N_* = 55-60; LiteBIRD/CMB-S4 testable)",
        "QNM_shift_30Msun": f"{bh_results['30_Msun']['BR_delta_omega_over_omega_lP']:.2e} (predicts EXACT GR Kerr ringdown)",
        "GW_echo_30Msun_proper_ms": bh_results["30_Msun"]["echo_delay_proper_wall_Schw_ms"],
        "GW_echo_30Msun_coord_ms": bh_results["30_Msun"]["echo_delay_coord_wall_Schw_ms"],
        "hierarchies_required": 1,
        "falsifiable_observables": [
            "CMB r = 0.0033-0.0040 (LiteBIRD/CMB-S4)",
            "GW echoes at ~109 ms (proper l_P wall, 30 M_sun)",
            "NULL astrophysical QNM ringdown shift (falsified if ET/CE/LISA sees >1e-3 shift!)",
        ],
        "overall_tag": "PARTIAL (best parsimony; 1 unexplained hierarchy alpha_R ~ 10^9)",
    },
    "M3_Extended_Macro_Core_v12": {
        "name": "Extended Macroscopic-Core ICSF-HTN v12",
        "k_eff": 4,
        "parameters": ["l_0", "alpha_R", "l_macro", "eta_abs"],
        "action_closure": "Phenomenological extension (l_macro ~ O(M) NOT derived from l_P alone)",
        "CMB_A_s_status": "PASS (via alpha_R ~ 9.86e8)",
        "CMB_r_prediction": "r = 0.0033-0.0040 (N_* = 55-60)",
        "QNM_shift_30Msun": "O(1%) if l_macro ~ 0.1 r_s (~5.5e38 l_P)",
        "GW_echo_30Msun_proper_ms": "Modified/suppressed depending on l_macro and eta_abs",
        "GW_echo_30Msun_coord_ms": "Modified/suppressed depending on l_macro and eta_abs",
        "hierarchies_required": 2,
        "falsifiable_observables": [
            "CMB r = 0.0033-0.0040",
            "O(1%) QNM shifts in ET/CE/LISA (requires fine-tuned l_macro ~ O(M))",
            "Echo amplitude controlled by eta_abs",
        ],
        "overall_tag": "PARTIAL (accommodates QNM shifts at cost of 2 un-derived scales & 2x k_eff)",
    },
}

# ---------------------------------------------------------------------------
# 6. Export JSON Matrix
# ---------------------------------------------------------------------------
output = {
    "constants": {
        "l_P_m": L_P,
        "t_P_s": T_P,
        "m_P_kg": M_P_KG,
        "m_P_GeV": M_P_GEV,
        "M_Pl_red_GeV": M_PL_RED_GEV,
        "A_s_obs_Planck2018": A_S_OBS,
        "omega_BR": OMEGA_BR,
        "gamma_BR": GAMMA_BR,
    },
    "prompt_benchmark_check": {
        "alpha_R_prompt": alpha_R_prompt,
        "M_inf_GeV_from_prompt_alpha_R": float(f"{M_inf_prompt_GeV:.4e}"),
        "N_star_consistent_with_Planck_As": round(N_star_prompt, 2),
        "r_at_prompt_N_star": round(12.0 / N_star_prompt**2, 5),
        "echo_30Msun_proper_wall_ms": bh_results["30_Msun"]["echo_delay_proper_wall_Schw_ms"],
        "echo_30Msun_coord_wall_ms": bh_results["30_Msun"]["echo_delay_coord_wall_Schw_ms"],
    },
    "starobinsky_benchmarks": starobinsky_benchmarks,
    "single_scale_inflation_sweep": single_scale_inflation,
    "astrophysical_BH_results": bh_results,
    "sector_audit_single_scale": sector_audit,
    "model_comparison": models,
}

json_path = os.path.join(OUT_DIR, "unification_stress_test_matrix.json")
with open(json_path, "w") as f:
    json.dump(output, f, indent=2)

# ---------------------------------------------------------------------------
# 7. Generate Unification-Tradeoff Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
plt.subplots_adjust(wspace=0.30, top=0.84, bottom=0.16, left=0.06, right=0.97)

# Panel A: Scale hierarchy across sectors (log10(l / l_P))
ax = axes[0]
labels_a = [
    "UV / Causal Set\n(l_0 = l_P)",
    "Starobinsky\n(1/M_inf)",
    "r_s (30 M_sun)",
    "l_macro for\n1% QNM shift",
]
l_inf_prompt_m = (HBAR * C) / (M_inf_prompt_GeV * GEV_TO_J)
vals_a = [
    0.0,
    math.log10(l_inf_prompt_m / L_P),
    math.log10(r_s(30.0 * M_SUN) / L_P),
    math.log10(0.1 * r_s(30.0 * M_SUN) / L_P),
]
colors_a = ["#2e7d32", "#f57c00", "#1976d2", "#c62828"]
bars = ax.bar(range(len(labels_a)), vals_a, color=colors_a, width=0.62, edgecolor="black", linewidth=0.6)
ax.set_xticks(range(len(labels_a)))
ax.set_xticklabels(labels_a, fontsize=8.5)
ax.set_ylabel(r"$\log_{10}(l \,/\, l_P)$", fontsize=10)
ax.set_title("A. Scale Hierarchy Across Sectors", fontsize=11, fontweight="bold")
ax.set_ylim(-2, 46)
ax.grid(axis="y", alpha=0.3, linestyle="--")
for b, v in zip(bars, vals_a):
    ax.text(b.get_x() + b.get_width()/2, max(v, 0) + 1.0, f"$10^{{{v:.1f}}}$", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.annotate("Inflation gap:\n$\\alpha_R \\sim 9.9\\times 10^8$", xy=(1, vals_a[1]), xytext=(0.45, 17),
            arrowprops=dict(arrowstyle="->", color="#e65100", lw=1.2), fontsize=7.8, color="#bf360c", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
ax.annotate("Macro-core gap:\n$\\sim 5.5\\times 10^{38}\\,l_P$", xy=(3, vals_a[3]), xytext=(1.35, 31),
            arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.2), fontsize=7.8, color="#b71c1c", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))

# Panel B: Astrophysical 30 M_sun BH Observables vs l_core / r_s
ax = axes[1]
log_ratio = np.linspace(-40, -0.5, 200)
ratio = 10.0**log_ratio
qnm_shift = ratio**2  # O(l_core^2 / r_s^2)
dt_echo_ms = 4.0 * (r_s(30.0 * M_SUN) / C) * np.log(2.0 / ratio) * 1e3  # proper wall

ax.loglog(ratio, qnm_shift, color="#c62828", lw=2.2, label=r"QNM shift $\sim (l_{\rm core}/r_s)^2$")
ax.axhline(1e-3, color="#424242", ls="--", lw=1.2, label="ET/CE/LISA floor (~0.1%)")
ax.axvline(L_P / r_s(30.0 * M_SUN), color="#2e7d32", ls=":", lw=1.5, label=r"$l_{\rm core}=l_P$")
ax.axvline(0.1, color="#1976d2", ls=":", lw=1.5, label=r"$l_{\rm macro}=0.1\,r_s$ (1% QNM)")
ax.set_xlabel(r"Core / wall scale ratio $l_{\rm core} / r_s$ ($30\,M_\odot$)", fontsize=9.5)
ax.set_ylabel(r"Fractional QNM shift $|\delta\omega/\omega|$", fontsize=9.5, color="#c62828")
ax.set_ylim(1e-82, 1e1)
ax.set_title("B. Power-Law QNM vs Log GW Echoes", fontsize=11, fontweight="bold")
ax.grid(True, which="major", alpha=0.25, linestyle="--")

ax2 = ax.twinx()
ax2.semilogx(ratio, dt_echo_ms, color="#1565c0", lw=2.0, ls="-.", label=r"Echo $\Delta t_{\rm echo}$ (ms)")
ax2.set_ylabel(r"Proper-wall Echo Delay $\Delta t_{\rm echo}$ (ms)", fontsize=9.5, color="#1565c0")
ax2.set_ylim(0, 140)
ax2.tick_params(axis="y", labelcolor="#1565c0")
ax.tick_params(axis="y", labelcolor="#c62828")

# Combined legend
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.9, framealpha=0.92)

# Panel C: Parameter Economy & Falsifiability Trade-off
ax = axes[2]
model_names = ["M0: Fixed\n$l_0=l_P$\n($k_{\\rm eff}=0$)",
               "M1: Float\n$l_0=c_0 l_P$\n($k_{\\rm eff}=1$)",
               "M2: Minimal\nICSF-HTN\n($k_{\\rm eff}=2$)",
               "M3: Macro\nv12\n($k_{\\rm eff}=4$)"]
k_vals = [0, 1, 2, 4]
sectors_passed = [2, 2, 5, 6]  # Out of 6 gates: BD4, SJ/HTN, AS, Inflation, Echoes, O(1%) QNM
x_pos = np.arange(len(model_names))
width = 0.36
b1 = ax.bar(x_pos - width/2, k_vals, width, color="#78909c", edgecolor="black", linewidth=0.6, label=r"Fitted params $k_{\rm eff}$")
b2 = ax.bar(x_pos + width/2, sectors_passed, width, color="#00897b", edgecolor="black", linewidth=0.6, label="Sectors compatible (of 6)")
ax.set_xticks(x_pos)
ax.set_xticklabels(model_names, fontsize=8.0)
ax.set_ylabel("Count", fontsize=10)
ax.set_ylim(0, 7.5)
ax.set_title("C. Parameter Economy vs Coverage", fontsize=11, fontweight="bold")
ax.grid(axis="y", alpha=0.3, linestyle="--")
ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
for b in b1:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.15, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
for b in b2:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.15, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

fig.suptitle("Wave 26 Agent 6: Zero-Free-Parameter Unification Stress Test & Trade-Off Analysis",
             fontsize=13, fontweight="bold", y=0.95)
plot_path = os.path.join(OUT_DIR, "unification_tradeoff.png")
fig.savefig(plot_path, dpi=180)
plt.close(fig)

print(f"Saved JSON: {json_path}")
print(f"Saved plot: {plot_path}")
print("\n--- KEY NUMERICAL VERIFICATION ---")
print(f"l_P = {L_P:.6e} m, m_P = {M_P_GEV:.6e} GeV, M_Pl_red = {M_PL_RED_GEV:.6e} GeV")
print(f"Prompt alpha_R = {alpha_R_prompt:.4e} -> M_inf = {M_inf_prompt_GeV:.4e} GeV, N_* = {N_star_prompt:.2f}, r = {12/N_star_prompt**2:.5f}")
print(f"Single-scale (c0=1) A_s (N=55) = {single_scale_inflation['c0=1.0']['A_s_predicted_N55']:.4e} (mismatch = {single_scale_inflation['c0=1.0']['A_s_mismatch_factor']:.2e}x)")
print(f"30 M_sun: r_s = {bh_results['30_Msun']['r_s_m']:.4e} m, l_P^2/r_s^2 = {bh_results['30_Msun']['l_P2_over_r_s2']:.4e}")
print(f"30 M_sun BR QNM shift = {bh_results['30_Msun']['BR_delta_omega_over_omega_lP']:.4e} (shortfall = {bh_results['30_Msun']['shortfall_orders_of_mag']} orders of mag below 1e-3)")
print(f"30 M_sun GW echo delay: proper l_P wall = {bh_results['30_Msun']['echo_delay_proper_wall_Schw_ms']:.2f} ms, coord l_P wall = {bh_results['30_Msun']['echo_delay_coord_wall_Schw_ms']:.2f} ms, Kerr a=0.67 = {bh_results['30_Msun']['echo_delay_proper_wall_Kerr067_ms']:.2f} ms")
print(f"l_macro for 1% QNM shift (30 M_sun) = {bh_results['30_Msun']['l_macro_for_1pct_QNM_m']:.4e} m = {bh_results['30_Msun']['l_macro_over_l_P_for_1pct_QNM']:.4e} l_P")
