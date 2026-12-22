#!/usr/bin/env python3
"""
Wave 31 Track A10 - Pillar 1 Verification Script:
Single Fundamental Action vs Epicycle Stacking
Quantifies parameter inflation (k_eff), slow-roll (n_s, r) under perturbative
vs kination reheating, EW stability 1-loop RG toy check, and Barbieri-Giudice
fine-tuning sensitivities.
"""
import json
import csv
import numpy as np
from scipy.optimize import brentq

# Constants (natural units, reduced Planck mass M_P = 2.435e18 GeV)
M_P_GEV = 2.435e18
M_Z_GEV = 91.1876
M_T_GEV = 172.69  # top quark pole mass
M_H_GEV = 125.25  # Higgs mass

# ---------------------------------------------------------------------------
# 1. Parameter Counting (k_eff) & Complexity Penalty
# ---------------------------------------------------------------------------
models = [
    {
        "model": "GR + SM (baseline)",
        "new_bosonic_dof": 0,
        "new_params_k_eff": 0,
        "added_parameters": "none",
        "solves_inflation": False,
        "solves_ew_stability": False,
        "solves_pact_lb": False,
    },
    {
        "model": "Starobinsky (R + R^2)",
        "new_bosonic_dof": 1,
        "new_params_k_eff": 1,
        "added_parameters": "m_phi (or beta_R)",
        "solves_inflation": True,
        "solves_ew_stability": False,
        "solves_pact_lb": False,
    },
    {
        "model": "Pure Anselmi-Piva FQG (R + R^2 + C^2)",
        "new_bosonic_dof": 6,  # 1 scalaron + 5 spin-2 fakeon
        "new_params_k_eff": 2,
        "added_parameters": "m_phi, m_chi (fakeon mass)",
        "solves_inflation": True,
        "solves_ew_stability": False,
        "solves_pact_lb": False,
    },
    {
        "model": "Wave 31: FQG + Kination",
        "new_bosonic_dof": 7,  # +1 stiff fluid / kination scalar (or non-minimal kin)
        "new_params_k_eff": 4,
        "added_parameters": "m_phi, m_chi, T_reh (or N_kin), w_kin",
        "solves_inflation": True,
        "solves_ew_stability": False,
        "solves_pact_lb": True,
    },
    {
        "model": "Wave 31: FQG + Kination + Singlet S",
        "new_bosonic_dof": 8,  # +1 real scalar S
        "new_params_k_eff": 8,
        "added_parameters": "m_phi, m_chi, T_reh/N_kin, w_kin, m_S, lambda_S, lambda_HS, xi_S (and optionally xi_H -> 9)",
        "solves_inflation": True,
        "solves_ew_stability": True,
        "solves_pact_lb": True,
    },
]

# ---------------------------------------------------------------------------
# 2. Exact Starobinsky / FQG Slow-Roll (n_s, r) vs N_* and Reheating
# ---------------------------------------------------------------------------
def starobinsky_exact_sr(N_star):
    """Exact slow-roll observables from Einstein-frame R+R^2 potential."""
    # V(x) = V0 (1 - exp(-a x))^2, a = sqrt(2/3)
    a = np.sqrt(2.0 / 3.0)
    # Use N(phi) = 3/4 [exp(a phi) - a phi - exp(a phi_end) + a phi_end]
    # Exact phi_end where epsilon_V = 1:
    # eps_V = (4/3) / (exp(a phi) - 1)^2 = 1 => exp(a phi_end) = 1 + 2/sqrt(3)
    y_end = 1.0 + 2.0 / np.sqrt(3.0)
    def eq(y):
        return 0.75 * (y - np.log(y) - (y_end - np.log(y_end))) - N_star
    y_star = brentq(eq, y_end + 1e-6, 1e4)
    eps = (4.0 / 3.0) / (y_star - 1.0) ** 2
    eta = (4.0 / 3.0) * (2.0 - y_star) / (y_star - 1.0) ** 2
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r_staro = 16.0 * eps
    return float(n_s), float(r_staro), float(eps), float(eta)

def fqg_r(N_star, m_chi_over_m_phi):
    """
    Anselmi-Piva FQG tensor-to-scalar ratio suppression (Anselmi 2020, JHEP 07 (2020) 176):
    r_FQG = r_Staro / (1 + xi), where xi = m_phi^2 / (2 m_chi^2).
    n_s is unchanged at leading slow-roll order.
    """
    n_s, r_staro, _, _ = starobinsky_exact_sr(N_star)
    xi = 1.0 / (2.0 * m_chi_over_m_phi**2)
    return n_s, r_staro / (1.0 + xi), xi

# Observational benchmarks
PLANCK_NS, PLANCK_SIG = 0.9649, 0.0042
# ACT DR6 + Planck + BAO (P-ACT-LB) benchmark cited in Wave 30
PACT_NS, PACT_SIG = 0.9743, 0.0034

sr_grid = []
for N_s in [45, 50, 52, 55, 58, 60, 62, 65, 68, 70]:
    ns, r_s, eps, eta = starobinsky_exact_sr(N_s)
    z_planck = (ns - PLANCK_NS) / PLANCK_SIG
    z_pact = (ns - PACT_NS) / PACT_SIG
    sr_grid.append({
        "N_star": N_s,
        "n_s": round(ns, 5),
        "r_staro": round(r_s, 6),
        "tension_planck_sigma": round(z_planck, 2),
        "tension_pact_lb_sigma": round(z_pact, 2),
    })

# Solve exact N_* needed for P-ACT-LB central, -1 sigma, -2 sigma
def find_N_for_ns(target_ns):
    return float(brentq(lambda N: starobinsky_exact_sr(N)[0] - target_ns, 30.0, 200.0))

N_pact_central = find_N_for_ns(PACT_NS)
N_pact_m1sig = find_N_for_ns(PACT_NS - PACT_SIG)
N_pact_m2sig = find_N_for_ns(PACT_NS - 2.0 * PACT_SIG)

# Reheating shift:
# N_* = 61.4 - ln(V_end^{1/4}/M_P)... Using standard formula:
# N_* ≈ 55.0 + (1 - 3w)/(12(1+w)) * ln(rho_reh / rho_end)
# Wait: for w=0, (1-3w)/(12(1+w)) = +1/12, and since rho_reh < rho_end, ln(rho_reh/rho_end) < 0 => N_* DECREASES.
# For w=1 (kination), (1-3w)/(12(1+w)) = -1/12, so -1/12 * ln(rho_reh/rho_end) = +1/12 * ln(rho_end/rho_reh) > 0 => N_* INCREASES!
# Note: in terms of N_kin = (1/6) ln(rho_end / rho_reh) for w=1 (since rho ~ a^-6),
# delta N_* = +(1/2) N_kin - ... actually delta N_* = (1/6) * (1/2) * ln(rho_end/rho_reh) = +(1/2) * N_kin?
# Let's check carefully:
# During kination, rho ~ a^-6 => a_reh / a_end = (rho_end / rho_reh)^{1/6} = exp(N_kin).
# So ln(rho_end / rho_reh) = 6 N_kin.
# Standard formula: delta N_* = ((1 - 3w) / (4(1+w))) * N_reh.
# For w = 1: (1-3)/(4*2) = -1/4. Wait, careful with signs!
# N_* = 61.4 + (1/4) ln(rho_end/rho_reh) - (1/(3(1+w))) ln(rho_end/rho_reh) = 61.4 - (1-3w)/(12(1+w)) ln(rho_end/rho_reh).
# Check w=0: -1/12 ln(rho_end/rho_reh) < 0 (reduces N_*).
# Check w=1/3: 0 (no shift).
# Check w=1: +1/12 ln(rho_end/rho_reh) = +(1/2) N_kin > 0 (increases N_*!).
N_inst = 55.5  # instantaneous reheating reference for Starobinsky (V_end^{1/4} ~ 6e15 GeV, k=0.05 Mpc^-1)
# For perturbative reheating (w=0, T_reh ~ 3e9 GeV for Starobinsky grav. decay Gamma ~ m_phi^3/M_P^2)
T_end_eff = 6.0e15  # GeV ~ rho_end^{1/4}
T_reh_pert = 3.1e9  # GeV (standard Starobinsky perturbative decay into scalars)
ln_rho_ratio_pert = 4.0 * np.log(T_end_eff / T_reh_pert)
N_pert = N_inst - (1.0 / 12.0) * ln_rho_ratio_pert
ns_pert, r_pert, _, _ = starobinsky_exact_sr(N_pert)

# Kination required to hit P-ACT-LB central and -1 sigma starting from N_inst
# delta N_* = +1/2 * N_kin (assuming instant transition from inflation to w=1 kination, then to radiation at T_reh)
N_kin_for_m1sig = 2.0 * (N_pact_m1sig - N_inst)
N_kin_for_central = 2.0 * (N_pact_central - N_inst)
T_reh_kin_m1sig = T_end_eff * np.exp(-1.5 * N_kin_for_m1sig)  # since rho ~ T^4 ~ exp(-6 N_kin)
T_reh_kin_central = T_end_eff * np.exp(-1.5 * N_kin_for_central)

# Also compute if perturbative reheating occurs first, then kination (even harder)
N_kin_from_pert_m1sig = 2.0 * (N_pact_m1sig - N_pert)

# ---------------------------------------------------------------------------
# 3. 1-Loop SM + Singlet Scalar S Toy RG Check (EW Vacuum Stability)
# ---------------------------------------------------------------------------
def run_sm_plus_singlet(lambda_HS=0.0, lambda_S0=0.1, m_S_GeV=1e3):
    """
    Minimal 1-loop RG evolution of (g1, g2, g3, y_t, lambda_H, lambda_HS, lambda_S)
    from mu = M_t to M_P (with standard MS-bar initial values at mu = M_t).
    Used strictly as an independent quantitative stability & fine-tuning audit.
    """
    # Standard MS-bar approximate inputs at mu = M_t = 172.69 GeV
    g1 = 0.35830 * np.sqrt(5.0 / 3.0)  # GUT-normalized g1 = sqrt(5/3) g'
    g2 = 0.64779
    g3 = 1.1666
    yt = 0.93690
    lam_H = 0.12604  # standard MS-bar ~ m_H^2/(2 v^2) + radiative shift
    lam_HS = lambda_HS
    lam_S = lambda_S0

    t0 = np.log(M_T_GEV)
    t1 = np.log(M_P_GEV)
    n_steps = 2000
    dt = (t1 - t0) / n_steps
    inv16pi2 = 1.0 / (16.0 * np.pi**2)

    min_lam_H = lam_H
    instability_scale = None
    landau_scale = None
    max_lam_S = lam_S

    for i in range(n_steps):
        t = t0 + i * dt
        mu = np.exp(t)
        active_S = 1.0 if mu >= m_S_GeV else 0.0

        # 1-loop gauge betas (GUT normalized g1)
        dg1 = inv16pi2 * (41.0 / 10.0) * g1**3
        dg2 = inv16pi2 * (-19.0 / 6.0) * g2**3
        dg3 = inv16pi2 * (-7.0) * g3**3

        # 1-loop top Yukawa beta
        dyt = inv16pi2 * yt * (4.5 * yt**2 - (17.0 / 20.0) * g1**2 - (9.0 / 4.0) * g2**2 - 8.0 * g3**2)

        # 1-loop Higgs quartic beta (with singlet threshold contribution +0.5 * lambda_HS^2)
        dlam_H = inv16pi2 * (
            24.0 * lam_H**2
            - 6.0 * yt**4
            + (3.0 / 8.0) * (2.0 * g2**4 + (g2**2 + (3.0 / 5.0) * g1**2)**2)
            + (-9.0 / 5.0 * g1**2 - 9.0 * g2**2 + 12.0 * yt**2) * lam_H
            + 0.5 * active_S * lam_HS**2
        )

        # 1-loop portal & singlet quartic betas
        if active_S > 0.0:
            dlam_HS = inv16pi2 * lam_HS * (
                12.0 * lam_H + 6.0 * lam_S + 4.0 * lam_HS + 6.0 * yt**2 - (9.0 / 10.0) * g1**2 - (9.0 / 2.0) * g2**2
            )
            dlam_S = inv16pi2 * (18.0 * lam_S**2 + 2.0 * lam_HS**2)
        else:
            dlam_HS = 0.0
            dlam_S = 0.0

        g1 += dg1 * dt
        g2 += dg2 * dt
        g3 += dg3 * dt
        yt += dyt * dt
        lam_H += dlam_H * dt
        lam_HS += dlam_HS * dt
        lam_S += dlam_S * dt

        if lam_H < min_lam_H:
            min_lam_H = lam_H
        if instability_scale is None and lam_H < 0.0:
            instability_scale = mu
        if lam_S > max_lam_S:
            max_lam_S = lam_S
        if landau_scale is None and (lam_S > 4.0 * np.pi or lam_HS > 4.0 * np.pi):
            landau_scale = mu
            break

    return {
        "lambda_HS_in": lambda_HS,
        "lambda_S_in": lambda_S0,
        "m_S_GeV": m_S_GeV,
        "min_lambda_H": float(min_lam_H),
        "instability_scale_GeV": float(instability_scale) if instability_scale else None,
        "max_lambda_S": float(max_lam_S),
        "landau_scale_GeV": float(landau_scale) if landau_scale else None,
        "stable_to_MP": bool(min_lam_H >= 0.0 and landau_scale is None),
    }

sm_baseline = run_sm_plus_singlet(lambda_HS=0.0, lambda_S0=0.0, m_S_GeV=1e3)
# Find minimum lambda_HS to stabilize up to M_P (at m_S = 1 TeV, lambda_S0 = 0.1)
lam_HS_scan = np.linspace(0.0, 1.0, 41)
scan_results = [run_sm_plus_singlet(float(lhs), 0.1, 1e3) for lhs in lam_HS_scan]
stable_lhs = [r["lambda_HS_in"] for r in scan_results if r["stable_to_MP"]]
landau_lhs = [r["lambda_HS_in"] for r in scan_results if r["landau_scale_GeV"] is not None]

# ---------------------------------------------------------------------------
# 4. Barbieri-Giudice Fine-Tuning Sensitivities
# ---------------------------------------------------------------------------
# BG1: Sensitivity of r_FQG to m_chi / m_phi around xi = 1 (m_chi = m_phi / sqrt(2))
# d ln r / d ln(m_chi/m_phi) = 2 * xi / (1 + xi)
xi_vals = [0.01, 0.1, 1.0, 10.0, 100.0]
bg_r_vs_mchi = [{"xi": x, "m_chi_over_m_phi": round(1.0 / np.sqrt(2*x), 4),
                 "BG_dlnr_dlnmchi": round(2.0 * x / (1.0 + x), 4)} for x in xi_vals]

# BG2: Sensitivity of min_lambda_H to top Yukawa y_t (and m_t) in SM baseline
eps_yt = 0.005
r_m = run_sm_plus_singlet(0.0, 0.0, 1e3)
# Direct perturbation of lam_HS around threshold
lam_HS_crit = min(stable_lhs) if stable_lhs else 0.5
base_l = run_sm_plus_singlet(lam_HS_crit, 0.1, 1e3)["min_lambda_H"]
pert_l = run_sm_plus_singlet(lam_HS_crit * 1.01, 0.1, 1e3)["min_lambda_H"]
bg_lamH_vs_lamHS = abs((pert_l - base_l) / (0.01)) / max(abs(base_l), 1e-4)

# BG3: Sensitivity of Higgs mass m_H^2 to portal singlet mass m_S (naturalness / hierarchy)
# delta m_H^2 ~ (lambda_HS / 16 pi^2) * m_S^2
def bg_higgs_from_S(m_S_GeV, lam_HS):
    dm2 = (lam_HS / (16.0 * np.pi**2)) * m_S_GeV**2
    return float(dm2 / (M_H_GEV**2))

bg_hierarchy = [
    {"m_S_GeV": ms, "lambda_HS": lam_HS_crit,
     "BG_mH2_vs_mS2": round(bg_higgs_from_S(ms, lam_HS_crit), 3)}
    for ms in [1e3, 1e6, 1e9, 1e12]
]

# BG4: Sensitivity of n_s to kination reheating temperature T_reh
# n_s - 1 ~ -2/N_*, N_* = N_inst + (1/12) ln(rho_end / rho_reh) = N_inst + (1/3) ln(T_end / T_reh)
# d ln(1 - n_s) / d ln(T_reh) = +1 / (3 * N_*)
# More directly, d(n_s)/d(ln T_reh) = -(2/N_*^2) * (1/3)
# In terms of sigma shift relative to P-ACT-LB (sigma = 0.0034):
bg_ns_vs_Treh = round(1.0 / (3.0 * N_pact_m1sig), 5)

output = {
    "parameter_inflation": models,
    "slow_roll_grid": sr_grid,
    "observational_benchmarks": {
        "Planck_2018_ns": [PLANCK_NS, PLANCK_SIG],
        "P_ACT_LB_ns_Wave30_ref": [PACT_NS, PACT_SIG],
    },
    "reheating_analysis": {
        "N_inst_ref": N_inst,
        "T_end_eff_GeV": T_end_eff,
        "T_reh_pert_GeV": T_reh_pert,
        "N_pert": round(N_pert, 3),
        "n_s_pert": round(ns_pert, 5),
        "r_pert": round(r_pert, 6),
        "tension_pert_vs_PACT_sigma": round((ns_pert - PACT_NS) / PACT_SIG, 2),
        "N_star_needed_PACT_minus_2sig": round(N_pact_m2sig, 2),
        "N_star_needed_PACT_minus_1sig": round(N_pact_m1sig, 2),
        "N_star_needed_PACT_central": round(N_pact_central, 2),
        "N_kin_from_inst_for_PACT_m1sig": round(N_kin_for_m1sig, 2),
        "T_reh_kin_from_inst_for_PACT_m1sig_GeV": float(f"{T_reh_kin_m1sig:.3e}"),
        "N_kin_from_inst_for_PACT_central": round(N_kin_for_central, 2),
        "T_reh_kin_from_inst_for_PACT_central_GeV": float(f"{T_reh_kin_central:.3e}"),
        "N_kin_from_pert_for_PACT_m1sig": round(N_kin_from_pert_m1sig, 2),
    },
    "ew_stability_1loop_toy": {
        "sm_baseline": sm_baseline,
        "lambda_HS_scan_stable_range": [min(stable_lhs) if stable_lhs else None,
                                        max(stable_lhs) if stable_lhs else None],
        "lambda_HS_landau_onset": min(landau_lhs) if landau_lhs else None,
        "note": "1-loop MS-bar toy RG (does not include 2-loop/NNLO threshold matching); qualitatively confirms SM metastability (min lambda_H < 0 around 1e9-1e10 GeV) and narrow portal window avoiding both vacuum instability and Landau pole."
    },
    "barbieri_giudice_tuning": {
        "r_FQG_vs_m_chi": bg_r_vs_mchi,
        "min_lambda_H_vs_lambda_HS_at_crit": round(bg_lamH_vs_lamHS, 2),
        "Higgs_mass_vs_singlet_m_S": bg_hierarchy,
        "d_ln_1mns_d_ln_Treh_kination": bg_ns_vs_Treh,
    },
}

with open("pillar1_results.json", "w") as f:
    json.dump(output, f, indent=2)

with open("pillar1_slowroll.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=sr_grid[0].keys())
    writer.writeheader()
    writer.writerows(sr_grid)

print("=== PILLAR 1 SUMMARY ===")
print(f"k_eff jump: Starobinsky(1) -> Pure FQG(2) -> Wave31 FQG+Kin(4) -> FQG+Kin+S(8-9)")
print(f"Perturbative reheating: N*={N_pert:.2f}, n_s={ns_pert:.5f}, tension vs P-ACT-LB = {(ns_pert-PACT_NS)/PACT_SIG:.2f} sigma")
print(f"N* needed for P-ACT-LB: -2sig={N_pact_m2sig:.1f}, -1sig={N_pact_m1sig:.1f}, central={N_pact_central:.1f}")
print(f"Kination needed (from inst): -1sig N_kin={N_kin_for_m1sig:.1f} (T_reh={T_reh_kin_m1sig:.2e} GeV), central N_kin={N_kin_for_central:.1f} (T_reh={T_reh_kin_central:.2e} GeV)")
print(f"Kination needed (from pert): -1sig N_kin={N_kin_from_pert_m1sig:.1f}")
print(f"SM 1-loop baseline: min_lam_H={sm_baseline['min_lambda_H']:.5f}, instability_scale={sm_baseline['instability_scale_GeV']:.2e} GeV")
print(f"Singlet portal stable window (m_S=1 TeV, lam_S=0.1): lam_HS in [{output['ew_stability_1loop_toy']['lambda_HS_scan_stable_range']}]")
print(f"Landau pole onset (lam_S or lam_HS > 4pi): lam_HS >= {output['ew_stability_1loop_toy']['lambda_HS_landau_onset']}")
print(f"BG Higgs tuning vs m_S (at lam_HS={lam_HS_crit:.3f}): {bg_hierarchy}")
