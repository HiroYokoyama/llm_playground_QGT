import json
import csv
import math

def compute_aic_bic(chi2, k_eff, n_data):
    aic = chi2 + 2.0 * k_eff
    bic = chi2 + k_eff * math.log(n_data)
    return aic, bic

# Representative model comparison for P-ACT-LB + SM EW stability + BH regularity + UV unitarity
# Target reference: Baseline LambdaCDM + Starobinsky R^2 + Standard Model (no regular BH, no UV tower)
# Note: chi2 values below are ILLUSTRATIVE benchmark values anchored to P-ACT-LB 1-sigma tension
# (Delta_chi2 ~ 0 for models hitting n_s ~ 0.974, r < 0.036; penalty only if model cannot fit all sectors).
# Parameter counts k_eff count ONLY new free continuous parameters beyond SM + GR (LambdaCDM 6 params).

models = [
    {
        "name": "Baseline: GR + SM + Starobinsky R^2",
        "single_action": True,
        "covers_gravity_uv": False,
        "covers_ew_stability": False,
        "covers_inflation_pactlb": True,
        "covers_regular_bh": False,
        "new_dofs": 1,  # scalaron
        "k_eff_new": 1,  # M (scalaron mass / alpha)
        "k_eff_details": "1 (alpha R^2); fails SM vacuum stability without portal & keeps GR BH singularity",
        "delta_chi2_cmb_benchmark": 0.0,
    },
    {
        "name": "Metric mu=phi Higgs-Inflation (pure, no R^2)",
        "single_action": True,
        "covers_gravity_uv": False,
        "covers_ew_stability": False,  # without extra portal, top mass drives lambda < 0 at ~10^10 GeV
        "covers_inflation_pactlb": False,  # n_s ~ 0.965 at N=55 (2-3 sigma low vs P-ACT-LB ~0.974)
        "covers_regular_bh": False,
        "new_dofs": 0,  # Higgs itself
        "k_eff_new": 1,  # xi
        "k_eff_details": "1 (xi); n_s~0.965 tension, lambda<0 instability, unitarity cutoff M_Pl/xi",
        "delta_chi2_cmb_benchmark": 9.0,  # ~3-sigma tension in n_s alone
    },
    {
        "name": "Metric mu=phi + R^2 Portal (Higgs-R^2)",
        "single_action": True,
        "covers_gravity_uv": False,
        "covers_ew_stability": True,  # if xi_s/lambda_portal or R^2 threshold shift included
        "covers_inflation_pactlb": True,  # mixed valley/plateau can reach n_s ~ 0.968-0.974
        "covers_regular_bh": False,
        "new_dofs": 1,  # scalaron
        "k_eff_new": 3,  # xi, alpha (R^2), + threshold/portal coupling or c_6
        "k_eff_details": "3 (xi, alpha_R2, delta_lambda/threshold); still singular BH, no UV completion",
        "delta_chi2_cmb_benchmark": 0.5,
    },
    {
        "name": "IPL Hilltop (q=1 or 2) standalone",
        "single_action": True,
        "covers_gravity_uv": False,
        "covers_ew_stability": False,
        "covers_inflation_pactlb": True,  # q=1 gives n_s~0.976, q=2 gives n_s~0.973 at N=55
        "covers_regular_bh": False,
        "new_dofs": 1,  # inflaton phi
        "k_eff_new": 3,  # V_0, mu, q (or 2 if q discrete + c_H tuned)
        "k_eff_details": "3 (V_0, mu, q) + uncounted tuned c_H; disconnected from SM EW & BH",
        "delta_chi2_cmb_benchmark": 0.2,
    },
    {
        "name": "Linear Warm Little Inflaton (c=1)",
        "single_action": True,
        "covers_gravity_uv": False,
        "covers_ew_stability": False,
        "covers_inflation_pactlb": True,
        "covers_regular_bh": False,
        "new_dofs": 5,  # inflaton + 2 complex fermions + 2 complex scalars (minimal WLI symmetry sector)
        "k_eff_new": 4,  # lambda_phi, g (Yukawa), h (fermion-scalar), m_psi/sigma (or Q_0, V_0, g, h)
        "k_eff_details": "4 (lambda_phi, g, h, M_sigma/T_ratio); discrete Z_2 exchange symmetry required",
        "delta_chi2_cmb_benchmark": 0.3,
    },
    {
        "name": "Wave 34 Full Patchwork (Stacked Modules)",
        "single_action": False,
        "covers_gravity_uv": True,   # via Regge/string tower assumption
        "covers_ew_stability": True, # via EW-inflation portal
        "covers_inflation_pactlb": True, # via IPL Hilltop or WLI
        "covers_regular_bh": True,   # via Simpson-Visser / inner-extremal ansatz
        "new_dofs": 1000,  # infinite Regge tower + inflaton/WLI sector + exotic BH NEC-violating matter
        "k_eff_new": 15,
        # Exact breakdown:
        #   - Positivity EFT (4): c_2, c_3, alpha_3, g_2^+ (or g_2^-)
        #   - IPL Hilltop (3): V_0, mu, q (or WLI 4 params)
        #   - Metric mu=phi / EW portal (2): xi, delta_lambda_portal (if unified, subtract 0-1)
        #   - Warm Little Inflaton c=1 (4): g, h, m_psi, m_sigma (if parallel branch)
        #   - Regular BH ansatz (2): a (bounce scale) or l (regulator), p (inner-horizon exponent)
        #   - String/Regge tower (2): M_s (string scale), g_s (string coupling)
        #   Total conservative non-redundant stack = 15 (even dropping WLI or EFT overlap -> 11-13)
        "k_eff_details": "4 (EFT: c2,c3,a3,g2) + 3 (IPL: V0,mu,q) + 2 (EW portal: xi,dl) + 4 (WLI: g,h,M,c) + 2 (BH: a,p/l) + 2 (Regge: Ms,gs) - 2 overlap = 15",
        "delta_chi2_cmb_benchmark": 0.0,
    },
    {
        "name": "Wave 34 Lean Patchwork (IPL + BH + EFT, no WLI)",
        "single_action": False,
        "covers_gravity_uv": True,
        "covers_ew_stability": False,
        "covers_inflation_pactlb": True,
        "covers_regular_bh": True,
        "new_dofs": 1000,  # infinite Regge tower + NEC-violating fluid
        "k_eff_new": 11,
        "k_eff_details": "4 (EFT) + 3 (IPL) + 2 (BH: a,l) + 2 (Regge: Ms,gs) = 11",
        "delta_chi2_cmb_benchmark": 0.2,
    },
    {
        "name": "Ideal Wave 35 Target (k_eff <= 5 Single Action)",
        "single_action": True,
        "covers_gravity_uv": True,
        "covers_ew_stability": True,
        "covers_inflation_pactlb": True,
        "covers_regular_bh": True,
        "new_dofs": 1,
        "k_eff_new": 5,
        "k_eff_details": "Target upper bound k_eff <= 5 from one covariant action",
        "delta_chi2_cmb_benchmark": 0.0,
    },
]

# Compute AIC / BIC across three representative effective dataset sizes N_data
n_data_list = [100, 1000, 3000]
base_aic_ref = {}
base_bic_ref = {}

for n in n_data_list:
    a, b = compute_aic_bic(models[0]["delta_chi2_cmb_benchmark"], models[0]["k_eff_new"], n)
    base_aic_ref[n] = a
    base_bic_ref[n] = b

results = []
for m in models:
    row = dict(m)
    row["metrics_by_N"] = {}
    for n in n_data_list:
        aic, bic = compute_aic_bic(m["delta_chi2_cmb_benchmark"], m["k_eff_new"], n)
        row["metrics_by_N"][str(n)] = {
            "AIC": round(aic, 2),
            "Delta_AIC_vs_R2": round(aic - base_aic_ref[n], 2),
            "BIC": round(bic, 2),
            "Delta_BIC_vs_R2": round(bic - base_bic_ref[n], 2),
        }
    row["passes_k_eff_le_5"] = (m["k_eff_new"] <= 5) and m["single_action"]
    results.append(row)

# Output JSON and CSV
with open("pillar1_action_parsimony.json", "w") as f:
    json.dump({"n_data_sensitivity": n_data_list, "models": results}, f, indent=2)

with open("pillar1_action_parsimony.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Model", "SingleAction", "k_eff_new", "NewDoFs",
        "DeltaAIC_N1000", "DeltaBIC_N100", "DeltaBIC_N1000", "DeltaBIC_N3000",
        "Pass_keff_le_5"
    ])
    for r in results:
        writer.writerow([
            r["name"], r["single_action"], r["k_eff_new"], r["new_dofs"],
            r["metrics_by_N"]["1000"]["Delta_AIC_vs_R2"],
            r["metrics_by_N"]["100"]["Delta_BIC_vs_R2"],
            r["metrics_by_N"]["1000"]["Delta_BIC_vs_R2"],
            r["metrics_by_N"]["3000"]["Delta_BIC_vs_R2"],
            r["passes_k_eff_le_5"],
        ])

print("=== PILLAR 1: ACTION PARSIMONY & AIC/BIC BENCHMARK ===")
print(f"{'Model':<44} | {'1-Act':<5} | {'k':>2} | {'dAIC':>6} | {'dBIC(100)':>9} | {'dBIC(1k)':>8} | {'dBIC(3k)':>8}")
print("-" * 100)
for r in results:
    m100 = r["metrics_by_N"]["100"]
    m1k = r["metrics_by_N"]["1000"]
    m3k = r["metrics_by_N"]["3000"]
    print(f"{r['name']:<44} | {str(r['single_action']):<5} | {r['k_eff_new']:>2} | {m1k['Delta_AIC_vs_R2']:>+6.2f} | {m100['Delta_BIC_vs_R2']:>+9.2f} | {m1k['Delta_BIC_vs_R2']:>+8.2f} | {m3k['Delta_BIC_vs_R2']:>+8.2f}")

# Check Kass-Raftery strong/decisive evidence thresholds (Delta_BIC > 10 = decisive against)
print("\nKey Finding: Wave 34 Full Patchwork (k_eff=15) vs R^2 baseline (k_eff=1):")
for n in n_data_list:
    db = results[5]["metrics_by_N"][str(n)]["Delta_BIC_vs_R2"]
    print(f"  N_data={n}: Delta_BIC = +{db:.2f} (decisive penalty >> 10 threshold)")
