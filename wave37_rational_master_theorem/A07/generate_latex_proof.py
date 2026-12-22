#!/usr/bin/env python3
"""
Generate publication-ready LaTeX Theorem/Lemma/Proof package from
the independently verified master_farkas_certificates.json.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
JSON_PATH = OUT_DIR / "master_farkas_certificates.json"
TEX_PATH = OUT_DIR / "master_theorem_w37_a7.tex"


def tex_frac(s: str) -> str:
    num, den = s.split("/")
    if den == "1":
        return num
    return rf"\frac{{{num}}}{{{den}}}"


def tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("^", r"\^{}")
    )


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    summary = data["summary"]
    rows = data["farkas_6of6_table"]
    classes = data["classes"]
    part = data["trichotomy_partition"]

    lines = []
    lines.append(r"% Wave 37 Track A7 — Exact Rational-Arithmetic Master No-Go / Trichotomy Theorem")
    lines.append(r"% Auto-generated from master_farkas_certificates.json (verified via sympy.Rational)")
    lines.append(r"\documentclass[11pt]{article}")
    lines.append(r"\usepackage{amsmath,amssymb,amsthm,booktabs,geometry,hyperref}")
    lines.append(r"\geometry{margin=0.8in}")
    lines.append(r"\newtheorem{theorem}{Theorem}")
    lines.append(r"\newtheorem{lemma}{Lemma}")
    lines.append(r"\newtheorem{corollary}{Corollary}")
    lines.append(r"\newtheorem{definition}{Definition}")
    lines.append(r"\title{Wave 37 Track A7: Exact Rational-Arithmetic Master No-Go / Trichotomy Theorem\\Zero-Roundoff Farkas Dual Certificates and Complete 64-Subset Relaxation Lattice}")
    lines.append(r"\date{December 22, 2026}")
    lines.append(r"\begin{document}")
    lines.append(r"\maketitle")
    lines.append("")
    lines.append(r"\section{Axiom System and Exact Rational Encoding}")
    lines.append(r"Let $\mathcal{C} = \{C_1, \dots, C_{12}\}$ be the twelve scalar-tensor, quadratic-gravity, Higgs-portal, Weyl-invariant, Regge-matched, and higher-curvature theory sub-classes encoded over the unified 10-dimensional rational coordinate space")
    lines.append(r"\[ x = \bigl(\log_{10}\xi,\;\lambda_{HS},\;\Delta\lambda_H,\;c_2,\;c_W,\;\beta_{c_W},\;\delta n_s,\;\log_{10}(T_{\rm reh}/\mathrm{GeV}),\;\log_{10}(\Lambda_{\rm UV}/M_{\rm Pl}),\;k_{\rm eff}\bigr)^T \in \mathbb{R}^{10}. \]")
    lines.append(r"Each theory class $C_k$ is associated with a finite system of exact rational linear inequalities $A^{(k)} x \le b^{(k)}$ with $A^{(k)} \in \mathbb{Q}^{m_k \times 10}$ and $b^{(k)} \in \mathbb{Q}^{m_k}$, partitioned across the six axioms $\mathcal{A} = \{A_1, A_2, A_3, A_4, A_5, A_6\}$:")
    lines.append(r"\begin{itemize}")
    for ak, atitle in data["axioms"].items():
        lines.append(rf"  \item \textbf{{{ak}:}} {tex_escape(atitle)}.")
    lines.append(r"\end{itemize}")
    lines.append("")
    lines.append(r"\section{Main Results}")
    lines.append(r"\begin{lemma}[Exact Rational Farkas Certificate Criterion]")
    lines.append(r"For any class $C_k$ and axiom subset $S \subseteq \mathcal{A}$, let $A_S x \le b_S$ denote the corresponding subsystem. If there exists $y \in \mathbb{Q}_{\ge 0}^{|S|}$ such that")
    lines.append(r"\[ A_S^T y = \mathbf{0} \in \mathbb{Q}^{10} \qquad\text{and}\qquad \Delta_S := -b_S^T y > 0, \]")
    lines.append(r"then $A_S x \le b_S$ has no real solution $x \in \mathbb{R}^{10}$. In particular, this conclusion holds unconditionally with zero floating-point roundoff error.")
    lines.append(r"\end{lemma}")
    lines.append(r"\begin{proof}")
    lines.append(r"Suppose for contradiction that there exists $x \in \mathbb{R}^{10}$ satisfying $A_S x \le b_S$. Since $y_i \ge 0$ for all $i$, taking the inner product preserves the inequality:")
    lines.append(r"\[ 0 = (A_S^T y)^T x = y^T (A_S x) \le y^T b_S = -\Delta_S < 0, \]")
    lines.append(r"a contradiction. \qedhere")
    lines.append(r"\end{proof}")
    lines.append("")
    lines.append(r"\begin{theorem}[Exact Master No-Go and $K_{\max} = 5/6$ Theorem]")
    lines.append(r"Across all twelve theory sub-classes $C_1, \dots, C_{12}$ under the exact rational surrogate encoding of $\mathcal{A} = \{A_1, \dots, A_6\}$:")
    lines.append(r"\begin{enumerate}")
    lines.append(r"  \item \textbf{Total Exclusion (0/12):} For every $k \in \{1,\dots,12\}$, the full 6-axiom system $A_{\mathcal{A}}^{(k)} x \le b_{\mathcal{A}}^{(k)}$ is strictly infeasible, certified by an exact rational Farkas vector $y^{(k)} \in \mathbb{Q}_{\ge 0}^{m_k}$ with $(A_{\mathcal{A}}^{(k)})^T y^{(k)} = \mathbf{0}$ identically and $\Delta_{\mathcal{A}}^{(k)} = -(b_{\mathcal{A}}^{(k)})^T y^{(k)} > 0$.")
    lines.append(r"  \item \textbf{Sharpness ($K_{\max} = 5/6$):} Every class $C_k$ admits at least one feasible 5-axiom subset $S \subset \mathcal{A}$ ($|S| = 5$) witnessed by an explicit exact rational point $x^* \in \mathbb{Q}^{10}$ satisfying $A_S^{(k)} x^* \le b_S^{(k)}$ identically.")
    lines.append(r"  \item \textbf{Complete 64-Subset Lattice:} Of the $12 \times 2^6 = 768$ class--subset problems, exactly $560$ are feasible (exact rational primal witness) and $208$ are infeasible (exact rational Farkas dual certificate, all independently re-verified in \texttt{sympy.Rational}).")
    lines.append(r"\end{enumerate}")
    lines.append(r"\end{theorem}")
    lines.append(r"\begin{proof}")
    lines.append(r"Each of the 768 subsystems was solved via a pure \texttt{fractions.Fraction} Phase-I Simplex algorithm with Bland's anti-cycling rule, tracking the exact basis inverse $B^{-1}$ to extract dual multipliers $y$. Every primal witness and every dual Farkas certificate was then independently verified from \texttt{master\_farkas\_certificates.json} using \texttt{sympy.Rational}. Table~\ref{tab:farkas} lists the exact 6/6 infeasibility gap $\Delta_{\mathcal{A}}^{(k)}$, support size, minimal infeasible core(s), and minimal relaxation set(s) for all 12 classes. \qedhere")
    lines.append(r"\end{proof}")
    lines.append("")
    lines.append(r"\begin{corollary}[Exact Master Trichotomy]")
    lines.append(r"Every class $C_k \in \mathcal{C}$ falls into exactly one of three mutually exclusive structural obstruction pillars determined by its inclusion-minimal infeasible axiom core(s):")
    lines.append(r"\begin{itemize}")
    lines.append(rf"  \item \textbf{{Pillar I (UV Positivity, Unitarity, Ghost Freedom \& Cosmology; 5 classes):}} {', '.join(part['Pillar_I_UV_Positivity_Cosmology'])}.")
    lines.append(rf"  \item \textbf{{Pillar II (2-Loop EW Stability vs.\ LZ 2024 DM Portal; 5 classes):}} {', '.join(part['Pillar_II_EW_Stability_DM_Portal'])}.")
    lines.append(rf"  \item \textbf{{Pillar III (Minimal Closure vs.\ Parsimony $k_{{\rm eff}} \le 5$; 2 classes):}} {', '.join(part['Pillar_III_Closure_Parsimony'])}.")
    lines.append(r"\end{itemize}")
    lines.append(r"Furthermore, a subset $R \subseteq \mathcal{A}$ restores feasibility of $C_k$ if and only if $R$ is a hitting set of the collection of inclusion-minimal infeasible cores of $C_k$. In particular, Weyl/Scale-Invariant Gravity + Singlet ($C_8$) possesses two intersecting minimal cores ($A_1{+}A_2$ and $A_1{+}A_3$), yielding minimal relaxations $\{A_1\}$ and $\{A_2, A_3\}$.")
    lines.append(r"\end{corollary}")
    lines.append("")
    lines.append(r"\section{Exact 6/6 Farkas Certificates and Minimal Relaxations}")
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering\small")
    lines.append(r"\caption{Exact rational 6/6 Farkas certificates across all 12 theory sub-classes ($A^T y = \mathbf{0}$ identically in $\mathbb{Q}^{10}$, $\Delta = -b^T y > 0$).}")
    lines.append(r"\label{tab:farkas}")
    lines.append(r"\begin{tabular}{llccccp{2.3cm}p{2.2cm}}")
    lines.append(r"\toprule")
    lines.append(r"Class & Pillar & $K_{\max}$ & Exact Gap $\Delta$ & $|\mathrm{supp}(y)|$ & Feas./Inf. & Minimal Core(s) & Min. Relax. \\")
    lines.append(r"\midrule")
    for row in rows:
        pillar_short = row["pillar"].split(" (")[0]
        cores = tex_escape(row["minimal_cores"])
        rel = tex_escape(row["minimal_relaxations"])
        lines.append(
            f"{row['class']} & {pillar_short} & {row['k_max']}/6 & ${tex_frac(row['gap_6of6'])}$ & "
            f"{row['support_size']} & {row['n_feasible_subsets']}/{row['n_infeasible_subsets']} & "
            f"{cores} & {rel} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")
    lines.append(r"\section{Explicit Support Multipliers for New Wave 37 Classes ($C_8$, $C_9$)}")
    for code in ["C8", "C9"]:
        cmeta = classes[code]["meta"]
        full_entry = classes[code]["subsets"]["A1+A2+A3+A4+A5+A6"]
        lines.append(rf"\subsection{{{code}: {tex_escape(cmeta['name'])}}}")
        lines.append(rf"Exact gap: $\Delta = {tex_frac(full_entry['gap'])}$. Non-zero Farkas dual multipliers:")
        lines.append(r"\begin{itemize}")
        for cid, ystr in full_entry["dual_y"].items():
            lines.append(rf"  \item $y_{{{tex_escape(cid)}}} = {tex_frac(ystr)}$")
        lines.append(r"\end{itemize}")
    lines.append(r"\end{document}")

    TEX_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {TEX_PATH.name} ({len(lines)} lines).")


if __name__ == "__main__":
    main()
