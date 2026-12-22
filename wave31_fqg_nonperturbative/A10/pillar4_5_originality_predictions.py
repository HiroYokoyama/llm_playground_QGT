#!/usr/bin/env python3
"""
Wave 31 Track A10 - Pillars 4 & 5 Verification Script:
Originality Audit vs Literature Patchwork +
Surviving Falsifiable Non-Degenerate Predictions (before 2050).
"""
import json
import csv
import numpy as np

# ---------------------------------------------------------------------------
# Pillar 4: Literature Originality Audit Matrix (0 = known, 1 = minor variant, 2 = novel)
# ---------------------------------------------------------------------------
components = [
    {
        "component": "Meromorphic Fakeon Quadratic Gravity (R + R^2 + C^2)",
        "prior_literature": "Anselmi & Piva (2017-2024); Salvio & Strumia (2014-2018)",
        "score_0_to_2": 0,
        "max_score": 2,
        "verdict": "Direct textbook reuse of Anselmi-Piva FQG"
    },
    {
        "component": "Fakeon suppression of tensor-to-scalar ratio r",
        "prior_literature": "Anselmi (2020), JHEP 07 (2020) 176; Anselmi, Bianchi & Piva (2020)",
        "score_0_to_2": 0,
        "max_score": 2,
        "verdict": "Exact published formula r = r_Staro / (1 + m_phi^2/(2 m_chi^2))"
    },
    {
        "component": "Kination phase (w = 1) shifting N_* upward toward P-ACT-LB",
        "prior_literature": "Spokoiny (1993); Joyce (1997); Figueroa & Tanin (2019); ACT DR6 follow-ups",
        "score_0_to_2": 0,
        "max_score": 2,
        "verdict": "Standard stiff-epoch reheating kinematics"
    },
    {
        "component": "Real singlet scalar S portal for EW vacuum stability",
        "prior_literature": "Elias-Miro et al. (2012); Lebedev (2012); Salvio & Strumia (2014) agravity+S",
        "score_0_to_2": 0,
        "max_score": 2,
        "verdict": "Textbook SM stabilization patch"
    },
    {
        "component": "Joint numerical scan FQG + kination + singlet S vs P-ACT-LB / BBN",
        "prior_literature": "Combination of known modules; no new fundamental symmetry/mechanism",
        "score_0_to_2": 1,
        "max_score": 2,
        "verdict": "Incremental phenomenological combination only"
    },
]

novelty_score = sum(c["score_0_to_2"] for c in components)
novelty_max = sum(c["max_score"] for c in components)

# ---------------------------------------------------------------------------
# Pillar 5: Exact Degeneracy Analysis (FQG vs Starobinsky vs alpha-attractors)
# ---------------------------------------------------------------------------
# Compare leading-order observables at fixed N_* in [50, 70]:
#   Starobinsky:      n_s = 1 - 2/N_*,   r = 12 / N_*^2,              n_t = -r / 8
#   alpha-attractors: n_s = 1 - 2/N_*,   r = 12 * alpha / N_*^2,      n_t = -r / 8
#   FQG:              n_s = 1 - 2/N_*,   r = (12 / N_*^2) / (1 + xi), n_t = -r / 8
# Exact algebraic map:
#   alpha_eff(xi) = 1 / (1 + xi) = 1 / (1 + m_phi^2 / (2 m_chi^2)) in (0, 1)
# Therefore, in the (n_s, r, n_t) subspace, FQG is 100% MATHEMATICALLY DEGENERATE
# with the sub-region 0 < alpha < 1 of Kallosh-Linde alpha-attractors!

N_ref = 60.0
r_staro_60 = 12.0 / N_ref**2  # 0.003333
sigma_r_litebird = 0.0010     # LiteBIRD target sigma(r)
sigma_r_cmbs4 = 0.0005        # CMB-S4 / next-gen target sigma(r)

degeneracy_grid = []
for m_chi_over_m_phi in [0.1, 0.3, 0.5, 0.7071, 1.0, 2.0, 5.0, 10.0]:
    xi = 1.0 / (2.0 * m_chi_over_m_phi**2)
    alpha_eff = 1.0 / (1.0 + xi)
    r_fqg = r_staro_60 * alpha_eff
    n_t = -r_fqg / 8.0
    # Distinguishability vs Starobinsky (alpha = 1)
    snr_vs_staro_lb = abs(r_staro_60 - r_fqg) / sigma_r_litebird
    snr_vs_staro_s4 = abs(r_staro_60 - r_fqg) / sigma_r_cmbs4
    # Distinguishability vs alpha-attractor with alpha = alpha_eff
    snr_vs_alpha_matched = 0.0  # exact leading-order degeneracy!
    degeneracy_grid.append({
        "m_chi_over_m_phi": m_chi_over_m_phi,
        "xi": round(xi, 4),
        "alpha_eff_matched": round(alpha_eff, 4),
        "r_FQG_N60": round(r_fqg, 6),
        "n_t_FQG_N60": round(n_t, 7),
        "SNR_vs_Staro_LiteBIRD": round(snr_vs_staro_lb, 2),
        "SNR_vs_Staro_CMBS4": round(snr_vs_staro_s4, 2),
        "SNR_vs_alpha_attractor_matched": snr_vs_alpha_matched,
    })

output = {
    "pillar4_originality_audit": {
        "components": components,
        "total_novelty_score": f"{novelty_score} / {novelty_max}",
        "normalized_score_out_of_10": round(10.0 * novelty_score / novelty_max, 1),
    },
    "pillar5_degeneracy_matrix_N60": {
        "r_Starobinsky_N60": round(r_staro_60, 6),
        "sigma_r_LiteBIRD_assumed": sigma_r_litebird,
        "sigma_r_CMBS4_assumed": sigma_r_cmbs4,
        "exact_degeneracy_identity": "alpha_eff = 1 / (1 + m_phi^2 / (2 m_chi^2)) in (0, 1)",
        "rows": degeneracy_grid,
        "pre_2050_non_degenerate_survivor_vs_BOTH_Staro_and_alpha": False,
        "reason": "Any r_FQG < r_Staro is exactly mimicked by alpha-attractor with alpha = alpha_eff; consistency relation r = -8 n_t holds identically in both at leading slow-roll; non-Gaussianity f_NL ~ O(eps, eta) ~ 0.02 is unobservable by 2050; kination SGWB peak sits at MHz-GHz (far above LISA/ET/CE) or violates BBN Delta N_eff."
    }
}

with open("pillar4_5_results.json", "w") as f:
    json.dump(output, f, indent=2)

with open("pillar5_degeneracy.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=degeneracy_grid[0].keys())
    writer.writeheader()
    writer.writerows(degeneracy_grid)

print("=== PILLAR 4 & 5 SUMMARY ===")
print(f"Originality score: {novelty_score} / {novelty_max} ({10*novelty_score/novelty_max:.1f} / 10)")
print(f"r_Staro(N=60) = {r_staro_60:.5f}")
for row in degeneracy_grid:
    print(f"m_chi/m_phi={row['m_chi_over_m_phi']:<6} -> alpha_eff={row['alpha_eff_matched']:.4f}, r={row['r_FQG_N60']:.5f}, SNR vs Staro(S4)={row['SNR_vs_Staro_CMBS4']:.2f}, SNR vs matched alpha-attr={row['SNR_vs_alpha_attractor_matched']:.2f}")
