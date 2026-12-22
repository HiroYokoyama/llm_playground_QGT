import csv
import json
import math

# Fundamental constants
M_P_GeV = 2.43536e18          # Reduced Planck mass (8 pi G)^(-1/2) in GeV
G_N_inv_sqrt = 1.22089e19     # Full Planck mass in GeV
ell_P_m = 1.616255e-35        # Planck length sqrt(hbar G / c^3) in meters
ell_P_bar_m = 1.0 / (M_P_GeV * 5.0677307e15)  # hbar c / M_P in meters (1 GeV^-1 = 1.9732698e-16 m)
hbar_c_GeV_m = 1.9732698e-16
ell_P_bar_m = hbar_c_GeV_m / M_P_GeV

# Observational benchmarks (Planck + ACT DR6, Eot-Wash, GW170817)
A_s = 2.10e-9
alpha_R_prompt = 9.86e8
alpha_R2_prompt = 5.068e8
alpha_R2_BD4_W26 = 0.1720
eotwash_limit_m = 50.0e-6      # 50 micron prompt reference (Lee et al. 2020 ~ 38.6 um)
gw170817_cT_bound = 3.0e-15    # |c_T/c - 1|
gw170817_freq_Hz = 100.0
gw170817_E_GeV = 4.135667e-15 * gw170817_freq_Hz / 1e9  # h*f in GeV

print("=== 0. STAROBINSKY CMB NORMALIZATION CHECK ===")
print(f"M_P (reduced)      = {M_P_GeV:.5e} GeV")
print(f"ell_P (full)       = {ell_P_m:.6e} m")
print(f"ell_P_bar (1/M_P)  = {ell_P_bar_m:.6e} m")
print(f"W26-A1 BD4 alpha   = {alpha_R2_BD4_W26:.4f}")
deficit_ratio = alpha_R2_prompt / alpha_R2_BD4_W26
print(f"Deficit ratio      = {deficit_ratio:.4e} (log10 = {math.log10(deficit_ratio):.3f} orders of magnitude)")

staro_rows = []
print(f"\n{'N*':>5} {'M/M_P':>12} {'M (GeV)':>12} {'alpha_R2':>12} {'2*alpha_R2':>12} {'n_s':>8} {'r':>9} {'lambda_S (m)':>13}")
for N_star in [50.0, 54.3, 55.0, 60.0, 70.0, 77.0]:
    M_over_MP = math.sqrt(24.0 * math.pi**2 * A_s) / N_star
    M_GeV = M_over_MP * M_P_GeV
    alpha_r2 = N_star**2 / (288.0 * math.pi**2 * A_s)
    n_s = 1.0 - 2.0 / N_star
    r = 12.0 / (N_star**2)
    lambda_S_m = hbar_c_GeV_m / M_GeV
    print(f"{N_star:5.1f} {M_over_MP:12.4e} {M_GeV:12.4e} {alpha_r2:12.4e} {2*alpha_r2:12.4e} {n_s:8.5f} {r:9.5f} {lambda_S_m:13.4e}")
    staro_rows.append({
        "N_star": N_star,
        "M_over_MP": M_over_MP,
        "M_GeV": M_GeV,
        "alpha_R2": alpha_r2,
        "two_alpha_R2": 2.0 * alpha_r2,
        "n_s": n_s,
        "r": r,
        "lambda_S_m": lambda_S_m,
    })

# ==============================================================================
# MECHANISM (a): Non-minimal Higgs-curvature coupling xi * R * (H^dag H)
# ==============================================================================
print("\n=== 2(a). NON-MINIMAL HIGGS-CURVATURE COUPLING (BEZRUKOV-SHAPOSHNIKOV / HIGGS-R^2) ===")
# Exact valley matching in S = int sqrt(-g) [ (M_P^2/2) R + alpha_R2 R^2 + (xi/2) R h^2 - (lambda/4) h^4 ]:
# Varying w.r.t. h^2: (xi/2) R - (lambda/2) h^2 = 0 => h^2 = (xi/lambda) R.
# Substituting back into Lagrangian:
#   (xi/2)(xi/lambda) R^2 - (lambda/4)(xi^2/lambda^2) R^2 = (xi^2 / (4 lambda)) R^2.
# Therefore: alpha_eff = alpha_R2 + xi^2 / (4 * lambda)!
# Pure Higgs inflation (alpha_R2 = 0): xi = 2 * sqrt(lambda * alpha_eff).
# Check against standard Bezrukov-Shaposhnikov: xi / sqrt(lambda) = N_* / sqrt(72 pi^2 A_s)
N_ref = 55.0
alpha_ref = N_ref**2 / (288.0 * math.pi**2 * A_s)  # 5.068e8 (wait: let's check exact digits!)
xi_over_sqrt_lam = 2.0 * math.sqrt(alpha_ref)
print(f"At N* = {N_ref:.1f}, alpha_R2_req = {alpha_ref:.4e}, xi / sqrt(lambda) = {xi_over_sqrt_lam:.4e}")

higgs_rows = []
print(f"{'lambda(inf)':>12} {'xi_req':>11} {'Lambda_unit (GeV)':>18} {'Lambda_unit/M_P':>16} {'alpha_R2_UV':>13} {'M_S_UV (GeV)':>13}")
for lam in [0.129, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6]:
    xi_req = xi_over_sqrt_lam * math.sqrt(lam)
    Lambda_unit_GeV = M_P_GeV / xi_req
    # Higgs-R^2 UV completion (Gorbunov & Tokareva 2018): requires alpha_R2 >= xi^2 / 12 (scalaron mass M_S <= M_P / xi)
    alpha_uv = (xi_req**2) / 12.0
    M_S_uv = M_P_GeV / math.sqrt(12.0 * alpha_uv)
    print(f"{lam:12.3e} {xi_req:11.2f} {Lambda_unit_GeV:18.4e} {1.0/xi_req:16.4e} {alpha_uv:13.4e} {M_S_uv:13.4e}")
    higgs_rows.append({
        "lambda_inf": lam,
        "xi_req": xi_req,
        "Lambda_unit_GeV": Lambda_unit_GeV,
        "Lambda_unit_over_MP": 1.0 / xi_req,
        "alpha_R2_UV_min": alpha_uv,
        "M_scalaron_UV_GeV": M_S_uv,
    })

# ==============================================================================
# MECHANISM (b): Large-N_s / SM-matter 1-loop induced R^2 running
# ==============================================================================
print("\n=== 2(b). SM-MATTER / LARGE-N_s 1-LOOP INDUCED R^2 RUNNING ===")
# Exact check of c_SM = (N_s + 6 N_f + 12 N_v) / 120 for SM (N_s=4, N_f=45 Weyl = 22.5 Dirac, N_v=12):
c_SM_check = (4 + 6 * 22.5 + 12 * 12) / 120.0
print(f"SM Weyl-squared c-coeff check: (4 + 6*22.5 + 12*12)/120 = {c_SM_check:.6f} (283/120 = {283/120:.6f})")

# Pure R^2 1-loop beta function coefficient per real scalar: b_R2 = (1/2) * (xi - 1/6)^2 / (16 pi^2)
# For minimal coupling (xi = 0): (1/2)*(1/36) = 1/72 per real scalar; for SM Higgs doublet (N_s = 4): 4/72 = 1/18.
# Fermions and gauge bosons are classically conformal in 4D => ZERO 1-loop contribution to R^2!
b_R2_scalar_min = 1.0 / 72.0
b_R2_SM_Higgs = 4.0 / 72.0
ln_planck_to_inf = math.log(M_P_GeV / (M_P_GeV * math.sqrt(24.0 * math.pi**2 * A_s) / 55.0))  # ln(M_P / M_S)
ln_planck_to_EW = math.log(M_P_GeV / 246.0)

def analyze_1loop(label, coeff_per_unit, ln_val, target_alpha):
    delta_alpha_1 = (coeff_per_unit / (16.0 * math.pi**2)) * ln_val
    N_eff_req = target_alpha / delta_alpha_1
    ln_req_for_1 = target_alpha * (16.0 * math.pi**2) / coeff_per_unit
    return {
        "label": label,
        "coeff": coeff_per_unit,
        "ln_Lambda_mu": ln_val,
        "delta_alpha_N1": delta_alpha_1,
        "N_eff_req": N_eff_req,
        "ln_req_if_N1": ln_req_for_1,
    }

loop_cases = [
    analyze_1loop("SM c_SM=283/120 (Weyl proxy), ln(M_P/M_S)", c_SM_check, ln_planck_to_inf, alpha_ref),
    analyze_1loop("SM c_SM=283/120 (Weyl proxy), ln(M_P/v_EW)", c_SM_check, ln_planck_to_EW, alpha_ref),
    analyze_1loop("SM Higgs only (4 min. scalars, b=1/18), ln(M_P/M_S)", b_R2_SM_Higgs, ln_planck_to_inf, alpha_ref),
    analyze_1loop("Per min. scalar (b=1/72), ln(M_P/M_S)", b_R2_scalar_min, ln_planck_to_inf, alpha_ref),
    analyze_1loop("Per min. scalar (b=1/72), ln(M_P/v_EW)", b_R2_scalar_min, ln_planck_to_EW, alpha_ref),
    analyze_1loop("SM c_SM=283/120 vs alpha_R=9.86e8, ln(M_P/M_S)", c_SM_check, ln_planck_to_inf, alpha_R_prompt),
]

print(f"ln(M_P / M_S) = {ln_planck_to_inf:.3f}, ln(M_P / v_EW) = {ln_planck_to_EW:.3f}")
for c in loop_cases:
    print(f"  {c['label']}:")
    print(f"    delta_alpha(N=1) = {c['delta_alpha_N1']:.4e} | N_eff_req = {c['N_eff_req']:.4e} | ln_req(N=1) = {c['ln_req_if_N1']:.4e}")

# ==============================================================================
# MECHANISM (c): Causal-set non-local form factor / smearing scale ratio
# ==============================================================================
print("\n=== 2(c). CAUSAL-SET NON-LOCAL FORM FACTOR / SMEARING SCALE RATIO ===")
# From W26-A1: alpha_R2^{BD4} = 0.1720 at baseline (ell_smear ~ ell_P)
smear_rows = []
for target_name, target_val in [("alpha_R2 = 5.068e8 (N*=55)", alpha_R2_prompt), ("alpha_R = 9.86e8", alpha_R_prompt)]:
    ratio = target_val / alpha_R2_BD4_W26
    for power, desc in [(2, "Canonical R + ell_smear^2 R^2 scaling"), (4, "Quartic (ell_smear/ell_P)^4 scaling")]:
        ell_ratio = ratio ** (1.0 / power)
        ell_m = ell_ratio * ell_P_m
        ell_bar_m = ell_ratio * ell_P_bar_m
        E_smear_GeV = M_P_GeV / ell_ratio
        # BD4 smearing parameter epsilon = (ell_0 / ell_smear)^4 assuming ell_0 = ell_P
        eps_req = ell_ratio ** (-4)
        # GW170817 dispersion suppression (E_GW / E_smear)^2
        gw_disp = (gw170817_E_GeV / E_smear_GeV) ** 2
        eotwash_margin = eotwash_limit_m / ell_m
        print(f"  [{target_name}] {desc}:")
        print(f"    ell_smear/ell_P = {ell_ratio:.4e} | ell_smear = {ell_m:.4e} m | E_smear = {E_smear_GeV:.4e} GeV")
        print(f"    required BD4 eps = {eps_req:.4e} | Eot-Wash margin = {eotwash_margin:.2e}x | GW170817 (E/E_s)^2 = {gw_disp:.2e}")
        smear_rows.append({
            "target": target_name,
            "target_val": target_val,
            "scaling_power": power,
            "ell_smear_over_ell_P": ell_ratio,
            "ell_smear_m": ell_m,
            "E_smear_GeV": E_smear_GeV,
            "epsilon_BD4_req": eps_req,
            "eotwash_margin_x": eotwash_margin,
            "gw170817_suppression": gw_disp,
        })

# Save JSON summary and CSV table
out = {
    "constants": {
        "M_P_GeV": M_P_GeV,
        "ell_P_m": ell_P_m,
        "ell_P_bar_m": ell_P_bar_m,
        "A_s": A_s,
        "alpha_R_prompt": alpha_R_prompt,
        "alpha_R2_prompt": alpha_R2_prompt,
        "alpha_R2_BD4_W26": alpha_R2_BD4_W26,
        "deficit_ratio_R2": deficit_ratio,
        "deficit_log10_R2": math.log10(deficit_ratio),
    },
    "starobinsky_cmb": staro_rows,
    "mechanism_a_higgs_xi": higgs_rows,
    "mechanism_b_1loop": loop_cases,
    "mechanism_c_bd4_smearing": smear_rows,
}
with open("starobinsky_hierarchy_summary.json", "w") as fp:
    json.dump(out, fp, indent=2)

# Feasibility matrix CSV
matrix = [
    {
        "mechanism": "Pure BD4 non-locality (no tuning, W26-A1)",
        "k_eff": 0,
        "CMB_As": "FAIL (alpha=0.172, 9.47 dex short)",
        "CMB_ns_r": "FAIL (no Starobinsky plateau)",
        "unitarity": "PASS (cutoff ~ M_P)",
        "EotWash_50um": "PASS",
        "GW170817": "PASS (c_T = c)",
        "verdict": "FAIL",
    },
    {
        "mechanism": "2(a) Pure Higgs xi R H^dag H (lambda=0.129)",
        "k_eff": 1,
        "CMB_As": "PASS (xi=1.62e4)",
        "CMB_ns_r": "PARTIAL (n_s=0.964 at N*=55 vs ACT DR6 ~0.974)",
        "unitarity": "FAIL (Lambda=M_P/xi=1.51e14 GeV < H_inf? ~ M_inf)",
        "EotWash_50um": "PASS (sub-micron)",
        "GW170817": "PASS (c_T = c)",
        "verdict": "PARTIAL (unitarity tension)",
    },
    {
        "mechanism": "2(a') Higgs-R^2 mixed (xi + alpha_R2 >= xi^2/12)",
        "k_eff": 2,
        "CMB_As": "PASS (alpha_eff = alpha_R2 + xi^2/(4*lambda))",
        "CMB_ns_r": "PARTIAL (ACT DR6 n_s shift possible)",
        "unitarity": "PASS (scalaron restores unitarity to M_P)",
        "EotWash_50um": "PASS (lambda_S ~ 6.3e-30 m)",
        "GW170817": "PASS (c_T = c)",
        "verdict": "PASS (minimal UV-complete)",
    },
    {
        "mechanism": "2(b) SM 1-loop R^2 running (c_SM=283/120 proxy)",
        "k_eff": 1,
        "CMB_As": "FAIL (needs N_eff ~ 3.0e9 or ln ~ 3.4e10)",
        "CMB_ns_r": "FAIL (without huge N_eff)",
        "unitarity": "FAIL (species bound Lambda_sp=M_P/sqrt(N_eff)~4.4e13 GeV)",
        "EotWash_50um": "PASS",
        "GW170817": "PASS",
        "verdict": "FAIL (10^9 species / conformal trap)",
    },
    {
        "mechanism": "2(c) Tuned BD4 smearing scale ell_smear/ell_P",
        "k_eff": 1,
        "CMB_As": "PASS if ell_smear/ell_P = 5.43e4 (n=2) or 233 (n=4)",
        "CMB_ns_r": "PARTIAL (n_s~0.964, ACT DR6 tension)",
        "unitarity": "PASS (E_smear ~ 4.5e13-1.0e16 GeV)",
        "EotWash_50um": "PASS (margin ~ 1e25-1e27x)",
        "GW170817": "PASS ((E/E_s)^2 ~ 1e-72-1e-77)",
        "verdict": "PARTIAL (relocates tuning to eps ~ 1e-19 or 3e-10)",
    },
]
with open("feasibility_matrix.csv", "w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=list(matrix[0].keys()))
    writer.writeheader()
    writer.writerows(matrix)

print("\nSaved starobinsky_hierarchy_summary.json and feasibility_matrix.csv")
