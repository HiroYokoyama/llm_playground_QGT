import json
from pathlib import Path

raw = json.loads(Path("/working_dir/c_95ade33abed7cdfa/audit_raw.json").read_text(encoding="utf-8"))

payload = {
    "audit_metadata": {
        "agent": "Wave 25 Agent 4",
        "task": "Preprint-Ready Convention Unification, dof=8 Accounting, & v11->v12 Errata Audit",
        "source_file": "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/output/quantum_gravity_icsf_htn_v11.tex",
        "source_lines": 436,
        "source_bytes": 54932,
        "epistemic_tag": "PASS",
        "epistemic_rationale": (
            "All 4 W24-A10 preprint-polish items numerically verified from first principles "
            "(25.1327x A_s ratio, alpha_R=9.8619e8 vs M_f~1 M_P, 2.015x-2.031x Kerr proper-distance "
            "echo delay ratio with exact 2.02x at a*=0.90, and exact chi^2/dof=0.639 [p=0.7455] / "
            "0.665 [p=0.7229] at dof=8, k_eff=4). Drop-in v12 LaTeX tables and exact line-level "
            "patches generated. Minor v10->v11 carryover editorial errata also cataloged."
        ),
        "generated_artifacts": [
            "/working_dir/c_95ade33abed7cdfa/v12_errata_and_patches.json",
            "/working_dir/c_95ade33abed7cdfa/v12_convention_table.tex",
        ],
    },
    "token_scan_summary": {
        k: {"count": v["count"], "lines": v["lines"]}
        for k, v in raw["scan_results"].items()
    },
    "metadata_consistency_scan": raw["meta_results"],
    "verified_numerics": {
        "planck_units": raw["planck_units"],
        "starobinsky_inflation": raw["starobinsky"],
        "echo_delays_30_and_60_Msun": raw["echo_table"],
        "chi2_dof_sensitivity": raw["chi2_sensitivity"],
    },
    "errata_and_patches": [
        {
            "id": "E1",
            "priority": "P0_CRITICAL",
            "category": "Unit Convention / CMB A_s Trap",
            "source_lines": [233, 260],
            "issue": (
                "Reduced Planck mass m_P = M_P / sqrt(8*pi) is only defined inside W24-A10 bullet "
                "(line 233), while M_P is used 27 times elsewhere without a global notation table. "
                "Using M_inf = 1.3e-5 M_P instead of m_P inflates A_s(N_*=55) by 8*pi = 25.1327x "
                "(5.424e-8 vs 2.158e-9; exact Planck 2018 A_s=2.10e-9 requires M_inf=1.2823e-5 m_P)."
            ),
            "target_action": "Insert \\input{v12_convention_table.tex} (Table tab:v12_conventions) immediately after Section 1 header and add explicit m_P definition at first mention.",
            "latex_find": "\\section{UV Completion: Canonical Starobinsky $\\alpha=1$ Resolution and Five-Gate Analytic Unitarity}\n\\label{sec:uv}",
            "latex_replace": (
                "\\section{UV Completion: Canonical Starobinsky $\\alpha=1$ Resolution and Five-Gate Analytic Unitarity}\n"
                "\\label{sec:uv}\n"
                "% v12 Patch E1-E4: Insert unified convention & dof=8 accounting tables here.\n"
                "\\input{v12_convention_table}"
            ),
        },
        {
            "id": "E2",
            "priority": "P0_CRITICAL",
            "category": "Scale Separation (alpha_R vs M_f)",
            "source_lines": [85, 91, 92, 93, 215, 233],
            "issue": (
                "Starobinsky R^2 coupling alpha_R = m_P^2 / (6 M_inf^2) = 9.8619e8 (or 1.0135e9 for "
                "exact A_s=2.10e-9) is only distinguished from the UV dispersion scale M_f ~ 1 M_P "
                "in W24-A10 (line 233), not in Sections 1.1-1.2 where both appear. Also clarify the "
                "factor-of-2 action convention: S = int (m_P^2/2)(R + R^2/6M_inf^2) = int [m_P^2/2 R + (alpha_R/2) R^2]."
            ),
            "target_action": "Append explicit scale-hierarchy clause to Section 1.1 canonical Branch A bullet (line 85).",
            "latex_find": "Canonically adopts \\textbf{UV-minimal Starobinsky $\\alpha=1$}",
            "latex_replace": "canonically adopts \\textbf{UV-minimal Starobinsky $\\alpha=1$} (with $M_{\\mathrm{inf}}=1.3\\times 10^{-5}\\,m_P$, $\\alpha_R=m_P^2/(6M_{\\mathrm{inf}}^2)\\approx 9.86\\times 10^8$, strictly separated from the UV dispersion cutoff $M_f\\sim 1\\,M_P$ by $M_{\\mathrm{inf}}/M_f=2.59\\times 10^{-6}$)",
        },
        {
            "id": "E3",
            "priority": "P0_CRITICAL",
            "category": "Echo Wall Proper-Distance Regularization",
            "source_lines": [157, 230, 233],
            "issue": (
                "Proper-distance wall regularization delta_r = l_P^2 / (4 r_s) (Schwarzschild; "
                "Kerr equatorial delta_r_Kerr = l_P^2 * 2 r_g sqrt(1-a*^2)/(4 r_+^2)) is absent from "
                "Section 4 (line 157) and Section 6.3 (line 230). Omitting it yields a 2.015x-2.031x "
                "(2.02x at a*=0.90) underestimate of Delta t_echo."
            ),
            "target_action": "Explicitly state proper-distance regularization and reference Table tab:v12_echo_delays in Section 4 (line 157).",
            "latex_find": "continuous Stage-2 delay+phase optimizer}",
            "latex_replace": "continuous Stage-2 delay+phase optimizer} (using proper-distance wall regularization $\\delta r=\\ell_P^2/(4r_s)$ in Schwarzschild and Table~\\ref{tab:v12_echo_delays} for Kerr, avoiding the $2.02\\times$ naive coordinate-offset underestimate)",
        },
        {
            "id": "E4",
            "priority": "P0_CRITICAL",
            "category": "dof=8 & k_eff=4 Parameter Accounting",
            "source_lines": [169, 233],
            "issue": (
                "Line 169 reports chi^2/dof = 0.639 (p=0.746) / 0.665 (p=0.723) without stating "
                "dof=8 (k_eff=4, 12 gates) or providing the fixed-vs-fitted breakdown and k_eff=5,6,7 sensitivity."
            ),
            "target_action": "Clarify dof=8 (12 gates, k_eff=4) inline at line 169 and reference Tables tab:v12_dof_accounting and tab:v12_chi2_sens.",
            "latex_find": "\\textbf{$\\chi^2/\\mathrm{dof}=0.639$ ($p=0.746$, half-width) / $0.665$ ($p=0.723$, uniform)}",
            "latex_replace": "\\textbf{$\\chi^2/\\mathrm{dof}=0.639$ ($p=0.746$, half-width) / $0.665$ ($p=0.723$, uniform; $\\mathrm{dof}=8$, $k_{\\mathrm{eff}}=4$ across 12 gates; see Tables~\\ref{tab:v12_dof_accounting}--\\ref{tab:v12_chi2_sens})}",
        },
        {
            "id": "E5",
            "priority": "P2_EDITORIAL",
            "category": "v10 -> v11/v12 Version & Agent-Count Carryover",
            "source_lines": [62, 63, 85, 165, 169, 174, 178, 190, 195],
            "issue": (
                "Abstract (lines 62-63), Section 1.1 (line 85), Section 5 heading/table (lines 165, 169, 174, 178, 190) "
                "still say 'v10' and 'Waves 1--23 (193 specialist agents: 190 completed)' while the title (lines 52-54) "
                "and Section 6 (lines 193, 195, 263) report 'v11 / Waves 1--24 / 200/203 completed'. "
                "In addition, Table tab:w24_summary (lines 251-259) uses 4-bridge labels B1-B4 whereas Table tab:bridges_v10 "
                "uses 6-bridge labels B1-B6."
            ),
            "target_action": "Globally update stale 'v10' / '193' / '190/193' strings in abstract and Section 5 to 'v12' / current wave counts, and harmonize B1-B6 labels in Table tab:w24_summary.",
            "latex_find": "We present the \\textbf{v10} monograph",
            "latex_replace": "We present the \\textbf{v12} monograph",
        },
    ],
}

out_path = Path("/working_dir/c_95ade33abed7cdfa/v12_errata_and_patches.json")
out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
