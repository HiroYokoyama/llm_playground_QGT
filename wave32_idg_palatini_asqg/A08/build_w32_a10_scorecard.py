import csv
import json

rows = [
    {
        "candidate": "1. IDG (Non-Local Infinite-Derivative Gravity)",
        "k_eff": "infinity (arbitrary F_i(Box)); 4 if restricted to exp(-Box/M_s^2)",
        "pillar1_single_action": "FAIL",
        "pillar2_ghost_free_quant": "FAIL",
        "pillar3_GR_SM_P_ACT_LB": "PARTIAL",
        "pillar4_novelty_score_10": 1.5,
        "pillar5_pre2050_falsifiable": "FAIL",
        "overall_verdict": "FAIL — ABANDON IMMEDIATELY",
        "key_metric": "50.0% complex k^2 plane diverges; log10|P(R=100,theta=180)|=41.43; log10(arc int)=42.53; N=30 trunc has 15 spurious complex pairs",
    },
    {
        "candidate": "2. Palatini R + alpha R^2 + xi H^2 R",
        "k_eff": "2 (action-level: alpha, xi); infinity as UV EFT",
        "pillar1_single_action": "PARTIAL",
        "pillar2_ghost_free_quant": "FAIL",
        "pillar3_GR_SM_P_ACT_LB": "PARTIAL",
        "pillar4_novelty_score_10": 2.0,
        "pillar5_pre2050_falsifiable": "FAIL",
        "overall_verdict": "FAIL (as UV QG) — DEMOTE TO IR/INFLATION EFT ONLY",
        "key_metric": "Lambda_UV = M_P/sqrt(xi) = 2.21e14 GeV (N=55, xi=1.22e8); r = 5.44e-12 (unobservable pre-2050); n_s(N=55)=0.9636 (3.14 sigma low vs P-ACT-LB)",
    },
    {
        "candidate": "3. Scale-Invariant Quadratic Gravity (Agravity/Weyl)",
        "k_eff": "4 (minimal) to 6 (with Planckion + EW portal)",
        "pillar1_single_action": "PARTIAL",
        "pillar2_ghost_free_quant": "FAIL",
        "pillar3_GR_SM_P_ACT_LB": "PARTIAL",
        "pillar4_novelty_score_10": 2.5,
        "pillar5_pre2050_falsifiable": "PARTIAL",
        "overall_verdict": "FAIL — ABANDON IMMEDIATELY (inherits W31-A7 ghost)",
        "key_metric": "OS functional F[f] = -0.01980 < 0; S''(0+) = -0.4099 < 0 (Bernstein violation); f_0 Landau pole at t = ln(mu/M_P) = 67.05 (f_0=1.0)",
    },
    {
        "candidate": "4. Asymptotic Safety (FRG)",
        "k_eff": "3 UV-relevant (G, Lambda, R^2); unlimited regulator/truncation DOF",
        "pillar1_single_action": "PARTIAL",
        "pillar2_ghost_free_quant": "PARTIAL",
        "pillar3_GR_SM_P_ACT_LB": "PARTIAL",
        "pillar4_novelty_score_10": 3.0,
        "pillar5_pre2050_falsifiable": "PARTIAL",
        "overall_verdict": "PARTIAL — ONLY SURVIVOR FOR W33 (Lorentzian/Positivity Audit ONLY)",
        "key_metric": "g_* lam_* scheme spread = 172.1% (0.0115-0.0720); N=6 Euclidean truncation spawns 6 spurious poles (1 real + 2 complex pairs); m_H=126+/-3 GeV conditional on f_lambda>0",
    },
]

with open("w32_a10_scorecard.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

with open("w32_a10_summary.json", "w") as f:
    json.dump({
        "wave": "Wave 32 Track A10",
        "date": "2026-12-22",
        "role": "Adversarial First-Principles Referee",
        "candidates_screened": 4,
        "overall_wave32_verdict": "FAIL (0/4 satisfy all 5 first-principles pillars; only Asymptotic Safety FRG warrants narrow, mathematically targeted survival to W33 focusing strictly on Lorentzian Wick rotation / positivity bounds)",
        "scorecard": rows,
        "artifacts": [
            "idg_falsification.py",
            "idg_falsification.json",
            "palatini_falsification.py",
            "palatini_falsification.json",
            "agrav_falsification.py",
            "agrav_falsification.json",
            "asymptotic_safety_falsification.py",
            "asymptotic_safety_falsification.json",
            "w32_a10_scorecard.csv",
            "w32_a10_summary.json",
        ],
    }, f, indent=2)

print("Wrote w32_a10_scorecard.csv and w32_a10_summary.json")
