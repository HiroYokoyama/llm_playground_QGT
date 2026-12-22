import json
import csv
import math
import numpy as np
from scipy.integrate import solve_ivp

M_PL = 2.435e18  # reduced Planck mass in GeV

# ==============================================================================
# PART A: Metric mu=phi Higgs-Inflation + 1-Loop SM-like RG Running
# Standard 1-loop SM beta functions (Buttazzo et al. 2013 conventions, t = ln(mu/mu0)):
#   (16 pi^2) d(g1)/dt = (41/10) g1^3   (GUT norm: g1^2 = 5/3 g'^2)
#   (16 pi^2) d(g2)/dt = -(19/6) g2^3
#   (16 pi^2) d(g3)/dt = -7 g3^3
#   (16 pi^2) d(yt)/dt = yt * (9/2 yt^2 - 8 g3^2 - 9/4 g2^2 - 17/20 g1^2)
#   (16 pi^2) d(lam)/dt = 24 lam^2 - 6 yt^4 + 12 lam yt^2 - (9/5 g1^2 + 9 g2^2) lam
#                         + (27/200) g1^4 + (9/20) g1^2 g2^2 + (9/8) g2^4
# Note: V_Higgs = (lam/4) * phi^4 in Einstein/Jordan matching, so m_h^2 = 2 lam v^2
#       => lam(m_t) ~ m_h^2 / (2 v^2) ~ 0.129 (with small finite corrections ~ 0.126 at m_t)
# ==============================================================================
def sm_beta(t, y, s_supp=1.0):
    g1, g2, g3, yt, lam = y
    inv = 1.0 / (16.0 * math.pi**2)
    dg1 = inv * (41.0 / 10.0) * g1**3
    dg2 = inv * (-19.0 / 6.0) * g2**3
    dg3 = inv * (-7.0) * g3**3
    dyt = inv * yt * ((1.5 + 3.0 * s_supp) * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - 0.85 * g1**2)
    dlam = inv * (
        (6.0 + 18.0 * s_supp**2) * lam**2
        - 6.0 * yt**4
        + 12.0 * lam * yt**2
        - (1.8 * g1**2 + 9.0 * g2**2) * lam
        + 0.135 * g1**4 + 0.45 * g1**2 * g2**2 + 1.125 * g2**4
    )
    return [dg1, dg2, dg3, dyt, dlam]

def run_sm_rg(mt_GeV=172.7, mh_GeV=125.2, alpha_s_MZ=0.1180, mu_max_GeV=1e18):
    # Initial MS-bar values at mu0 = m_t (approximate matching from pole masses)
    v = 246.22
    g2_0 = 0.648
    g1_0 = math.sqrt(5.0/3.0) * 0.358
    # Approximate 1-loop QCD running from MZ=91.19 to m_t
    b0 = 11.0 - 2.0 * 5.0 / 3.0
    as_mt = alpha_s_MZ / (1.0 + (b0 / (2.0 * math.pi)) * alpha_s_MZ * math.log(mt_GeV / 91.1876))
    g3_0 = math.sqrt(4.0 * math.pi * as_mt)
    # Approximate MS-bar top Yukawa from pole mass (y_t(m_t) ~ sqrt(2)*m_t/v * (1 - 4/3 * alpha_s/pi))
    yt_0 = (math.sqrt(2.0) * mt_GeV / v) * (1.0 - (4.0 / 3.0) * as_mt / math.pi)
    lam_0 = (mh_GeV**2) / (2.0 * v**2) * 0.975  # small negative electroweak/top threshold shift at m_t

    t_max = math.log(mu_max_GeV / mt_GeV)
    sol = solve_ivp(sm_beta, [0.0, t_max], [g1_0, g2_0, g3_0, yt_0, lam_0],
                    t_eval=np.linspace(0.0, t_max, 500), rtol=1e-8, atol=1e-10)
    mu_vals = mt_GeV * np.exp(sol.t)
    lam_vals = sol.y[4]
    # Find instability scale where lambda crosses 0
    mu_inst = None
    for i in range(len(lam_vals) - 1):
        if lam_vals[i] > 0 and lam_vals[i+1] <= 0:
            # Linear interpolation in t
            frac = lam_vals[i] / (lam_vals[i] - lam_vals[i+1])
            mu_inst = float(mu_vals[i] * math.exp(frac * (sol.t[i+1] - sol.t[i])))
            break
    return {
        "m_t_GeV": mt_GeV,
        "alpha_s_MZ": alpha_s_MZ,
        "lambda_at_mt": round(float(lam_0), 5),
        "yt_at_mt": round(float(yt_0), 5),
        "instability_scale_GeV": mu_inst,
        "lambda_at_1e16_GeV": round(float(np.interp(math.log(1e16/mt_GeV), sol.t, lam_vals)), 5),
        "lambda_at_MPl": round(float(lam_vals[-1]), 5),
        "EW_vacuum_stable_to_MPl": mu_inst is None,
    }

rg_results = [
    run_sm_rg(mt_GeV=171.0),
    run_sm_rg(mt_GeV=172.7),
    run_sm_rg(mt_GeV=174.0),
]

# ==============================================================================
# PART B: Metric Higgs Inflation Unitarity Cutoff vs Inflationary Scale
# In metric formalism: A_s = (lam / (72 pi^2 xi^2)) * N^2 => xi ~ sqrt(lam / (72 pi^2 A_s)) * N
# Note: in Einstein frame plateau U(chi) = (lam M_Pl^4 / (4 xi^2)) * (1 - exp(-sqrt(2/3) chi/M_Pl))^2
#       eps_V ~ 3 / (4 N^2), r ~ 12 / N^2, n_s ~ 1 - 2/N
#       V_*^(1/4) = (lam / (4 xi^2))^(1/4) * M_Pl
#       phi_* (Jordan frame) ~ sqrt(4 N / (3 xi)) * M_Pl
#       Tree-level unitarity cutoff (Burgess-Lee-Trott / Barbon-Espinosa 2009):
#         Lambda_UV (small field, EW vacuum) = M_Pl / xi
# ==============================================================================
def metric_higgs_inflation_audit(lam_inf, N=55.0, A_s=2.1e-9):
    # Exact plateau normalization:
    # A_s = U / (24 pi^2 M_Pl^4 eps) = (lam / (4 xi^2)) / (24 pi^2 * 3 / (4 N^2)) = lam N^2 / (72 pi^2 xi^2)
    xi = math.sqrt(lam_inf / (72.0 * math.pi**2 * A_s)) * N
    ns = 1.0 - 2.0 / N
    r = 12.0 / (N**2)
    V_star_Mpl4 = lam_inf / (4.0 * xi**2)
    V_quarter_GeV = (V_star_Mpl4 ** 0.25) * M_PL
    H_star_GeV = math.sqrt(V_star_Mpl4 / 3.0) * M_PL
    phi_star_GeV = math.sqrt(4.0 * N / (3.0 * xi)) * M_PL
    Lambda_UV_EW_GeV = M_PL / xi
    # Field-dependent cutoff in Jordan frame during inflation: Lambda_UV(phi_*) ~ M_Pl / sqrt(xi)
    # Wait: Bezrukov et al. (2010) field-dependent cutoff at large field xi*phi^2 >> M_Pl^2 is M_Pl / sqrt(xi) * (sqrt(xi) phi/M_Pl) ~ phi_*?
    # Actually at large field in Einstein frame, the leading dim-5/6 operators are suppressed by M_Pl,
    # whereas in the EW vacuum (phi << M_Pl/xi) the cutoff is M_Pl / xi.
    return {
        "lambda_at_inf": lam_inf,
        "N": N,
        "xi_required": round(xi, 1),
        "n_s": round(ns, 5),
        "r": round(r, 6),
        "V_star_quarter_GeV": V_quarter_GeV,
        "H_star_GeV": H_star_GeV,
        "phi_star_Jordan_GeV": phi_star_GeV,
        "Lambda_UV_EW_MPl_over_xi_GeV": Lambda_UV_EW_GeV,
        "ratio_V_quarter_to_Lambda_EW": round(V_quarter_GeV / Lambda_UV_EW_GeV, 4),
        "ratio_phi_star_to_Lambda_EW": round(phi_star_GeV / Lambda_UV_EW_GeV, 2),
        "ratio_H_star_to_Lambda_EW": round(H_star_GeV / Lambda_UV_EW_GeV, 5),
        "EW_cutoff_violated_by_V_quarter": V_quarter_GeV > Lambda_UV_EW_GeV,
        "EW_cutoff_violated_by_phi_star": phi_star_GeV > Lambda_UV_EW_GeV,
    }

hi_audit = [
    metric_higgs_inflation_audit(lam_inf=0.01, N=55.0),
    metric_higgs_inflation_audit(lam_inf=1e-3, N=55.0),
    metric_higgs_inflation_audit(lam_inf=1e-5, N=55.0),  # near-critical tuned Higgs
    metric_higgs_inflation_audit(lam_inf=1e-8, N=55.0),  # ultra-tuned near-critical
]

# ==============================================================================
# PART C: Flat-Space S-Matrix Positivity Bootstrap vs Curved-Space / BH Regimes
# Caron-Huot et al. (2021-2024) 4D gravity/EFT bounds on Wilson coefficients:
#   g_2 >= 0,  -g_2 / M^2 <= ... (typically g_3 / g_2 ~ O(1) / Lambda_UV^2)
# Check curvature expansion parameter (H_* / Lambda_UV)^2 and BH Kretschmann (R_BH / Lambda_UV^2)
# ==============================================================================
A_s = 2.1e-9
positivity_tests = []
for r_target in [0.036, 0.01, 0.004, 0.001, 1e-4]:
    V_star_Mpl4 = (3.0 / 2.0) * math.pi**2 * r_target * A_s
    V_quarter_GeV = (V_star_Mpl4 ** 0.25) * M_PL
    H_star_GeV = math.sqrt(V_star_Mpl4 / 3.0) * M_PL
    # Minimum Lambda_UV required so that EFT expansion (H_*/Lambda)^2 < 0.01 is valid
    Lambda_min_for_H_pert = 10.0 * H_star_GeV
    # Minimum Lambda_UV required so that V_*^(1/4) < Lambda_UV
    Lambda_min_for_V = V_quarter_GeV
    # If c_2 = 1/Lambda^4 (in M_Pl=1 or GeV^-4), max |c_2| allowed before V_*^(1/4) hits cutoff
    c2_upper_bound_Mpl4 = (M_PL / Lambda_min_for_V) ** 4
    positivity_tests.append({
        "r_tensor": r_target,
        "V_star_quarter_GeV": V_quarter_GeV,
        "H_star_GeV": H_star_GeV,
        "Lambda_min_V_GeV": Lambda_min_for_V,
        "Lambda_min_H_pert_GeV": Lambda_min_for_H_pert,
        "H_over_MPl": H_star_GeV / M_PL,
        "max_c2_Mpl_units_if_Lambda_eq_Vquarter": round(c2_upper_bound_Mpl4, 2),
        "flat_space_Smatrix_valid_in_dS": False,
        "reason": "Quasi-de Sitter has R=12 H^2 > 0, no asymptotic Minkowski S-matrix, IR graviton t-channel pole 1/t diverges in exact 4D"
    })

# Also check BH core curvature vs positivity EFT cutoff
# For Schwarzschild BH of mass M_BH, Kretschmann K = 48 G^2 M^2 / r^6;
# For regular BH with bounce scale a = l_Pl (or a = 10 l_Pl), K_max ~ 1/a^4 -> curvature scale ~ 1/a ~ 0.1-1 M_Pl
bh_curv_scales = []
for a_in_lPl in [1.0, 10.0, 100.0, 1e6]:
    curv_scale_GeV = M_PL / a_in_lPl
    bh_curv_scales.append({
        "bounce_scale_a_in_lPl": a_in_lPl,
        "core_curvature_scale_GeV": curv_scale_GeV,
        "perturbative_EFT_valid_if_Lambda_eq_0.01_MPl": curv_scale_GeV < 0.01 * M_PL,
    })

output = {
    "sm_1loop_rg": rg_results,
    "metric_higgs_inflation_audit": hi_audit,
    "positivity_curved_space_audit": positivity_tests,
    "bh_core_curvature_vs_eft": bh_curv_scales,
}

with open("pillar3_positivity_and_portal.json", "w") as f:
    json.dump(output, f, indent=2)

print("=== PILLAR 3A: 1-LOOP SM-LIKE RG RUNNING (EW VACUUM STABILITY) ===")
for r in rg_results:
    print(f"  m_t={r['m_t_GeV']} GeV: lam(m_t)={r['lambda_at_mt']}, y_t(m_t)={r['yt_at_mt']}, instability={r['instability_scale_GeV']}, lam(1e16)={r['lambda_at_1e16_GeV']}, stable={r['EW_vacuum_stable_to_MPl']}")

print("\n=== PILLAR 3B: METRIC HIGGS INFLATION (mu=phi, NO R^2) UNITARITY & P-ACT-LB ===")
print(f"{'lambda':>8} | {'xi':>7} | {'n_s':>7} | {'r':>8} | {'V*^(1/4)':>10} | {'phi*':>10} | {'Lam=MPl/xi':>10} | {'V/Lam':>6} | {'phi/Lam':>7}")
print("-" * 92)
for h in hi_audit:
    print(f"{h['lambda_at_inf']:>8.1e} | {h['xi_required']:>7.1f} | {h['n_s']:>7.5f} | {h['r']:>8.6f} | {h['V_star_quarter_GeV']:>10.2e} | {h['phi_star_Jordan_GeV']:>10.2e} | {h['Lambda_UV_EW_MPl_over_xi_GeV']:>10.2e} | {h['ratio_V_quarter_to_Lambda_EW']:>6.3f} | {h['ratio_phi_star_to_Lambda_EW']:>7.1f}")

print("\n=== PILLAR 3C: POSITIVITY BOOTSTRAP VS INFLATIONARY ENERGY SCALE ===")
for p in positivity_tests:
    print(f"  r={p['r_tensor']:<6}: V*^(1/4)={p['V_star_quarter_GeV']:.2e} GeV, H_*={p['H_star_GeV']:.2e} GeV, Lam_min(V)={p['Lambda_min_V_GeV']:.2e} GeV")
