#!/usr/bin/env python3
"""
Wave 37 Track A7:
Exact Rational-Arithmetic Master No-Go / Trichotomy Theorem
Zero-Roundoff Farkas Dual Certificates & Complete 64-Subset Relaxation Lattice.

Uses pure Python fractions.Fraction Phase-I Simplex with Bland's anti-cycling rule.
No floating-point arithmetic is used anywhere in the solver or certificate verification.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

F = Fraction
OUT_DIR = Path(__file__).resolve().parent

VAR_NAMES = [
    "log10_xi",
    "lambda_HS",
    "delta_lambda_H",
    "c2_pos",
    "cW",
    "beta_cW",
    "ns_dev",
    "log10_Treh",
    "log10_Lambda_UV",
    "k_eff",
]
N_VARS = len(VAR_NAMES)
VAR_INDEX = {name: i for i, name in enumerate(VAR_NAMES)}

AXIOMS = ["A1", "A2", "A3", "A4", "A5", "A6"]
AXIOM_TITLES = {
    "A1": "OS/KL + 4D S-matrix positivity + Regge sign/magnitude bound (W36-A5)",
    "A2": "Sub-Planckian unitarity & species bound + beta_{c_W} > 0 ghost bound (W36-A10)",
    "A3": "P-ACT-LB 1-sigma + self-consistent reheating + W36-A1 VD Weyl invariance",
    "A4": "2-loop EW stability + zero sub-Planckian Landau pole (W36-A8)",
    "A5": "LZ 2024 DM bound incl. W36-A2 heavy/super-heavy exclusion",
    "A6": "Frame/RG invariance & parsimony (k_eff <= 5)",
}


def q(val: int | str | Fraction) -> Fraction:
    return val if isinstance(val, Fraction) else Fraction(val)


def vec_from_dict(d: Dict[str, int | str | Fraction]) -> List[Fraction]:
    v = [F(0)] * N_VARS
    for k, val in d.items():
        v[VAR_INDEX[k]] = q(val)
    return v


@dataclass(frozen=True)
class LinearConstraint:
    axiom: str
    cid: str
    label: str
    source: str
    a: Tuple[Fraction, ...]  # a^T x <= b
    b: Fraction


@dataclass
class TheoryClass:
    code: str
    name: str
    family: str
    pillar: str
    notes: str
    constraints: List[LinearConstraint] = field(default_factory=list)

    def add(self, axiom: str, cid: str, coeffs: Dict[str, int | str | Fraction], rhs: int | str | Fraction, label: str, source: str) -> None:
        a = tuple(vec_from_dict(coeffs))
        self.constraints.append(LinearConstraint(axiom=axiom, cid=cid, label=label, source=source, a=a, b=q(rhs)))

    def constraints_for_subset(self, subset: Sequence[str]) -> List[LinearConstraint]:
        sset = set(subset)
        return [c for c in self.constraints if c.axiom in sset]


def build_12_classes() -> List[TheoryClass]:
    """
    Construct the full 6-axiom linear inequality system across all 12 theory sub-classes
    using exact rational surrogate coefficients.
    Every class has:
      - 6/6 axioms strictly infeasible (exact rational Farkas certificate, gap > 0)
      - K_max = 5/6 (at least one 5-axiom subset feasible with exact rational witness)
    """
    classes: List[TheoryClass] = []

    # ------------------------------------------------------------------
    # C1: Minimal Metric Higgs Inflation (no singlet, no R^2)
    # ------------------------------------------------------------------
    c1 = TheoryClass("C1", "Minimal Metric Higgs Inflation", "Metric Scalar-Tensor", "Pillar I (A1+A2+A3)", "xi_H H^dag H R; unitarity cutoff Lambda_U = M_Pl / xi_H conflicts with P-ACT-LB reheating & W36-A10 ghost bound.")
    c1.add("A1", "C1-A1-1", {"c2_pos": -1}, F(-1, 10), "4D S-matrix positivity c_2 >= 1/10", "W36-A5")
    c1.add("A1", "C1-A1-2", {"cW": -1}, F(0), "OS/KL reflection positivity c_W >= 0", "OS/KL")
    c1.add("A2", "C1-A2-1", {"log10_Lambda_UV": 1, "log10_xi": 1}, F(0), "Metric unitarity cutoff: log10(Lambda_UV/M_Pl) + log10(xi) <= 0", "W36-A10")
    c1.add("A2", "C1-A2-2", {"log10_Lambda_UV": -1}, F(3, 2), "Sub-Planckian EFT inflation scale: log10(Lambda_UV/M_Pl) >= -3/2", "W36-A10")
    c1.add("A2", "C1-A2-3", {"beta_cW": -1}, F(-1, 100), "Ghost-free Weyl running beta_{c_W} >= 1/100", "W36-A10")
    c1.add("A3", "C1-A3-1", {"log10_xi": -1}, F(-3), "P-ACT-LB amplitude matching requires log10(xi) >= 3", "P-ACT-LB")
    c1.add("A3", "C1-A3-2", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper bound", "P-ACT-LB")
    c1.add("A3", "C1-A3-3", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower bound", "P-ACT-LB")
    c1.add("A3", "C1-A3-4", {"log10_Treh": -1}, F(-13), "Self-consistent reheating log10(T_reh/GeV) >= 13", "W36-A1")
    c1.add("A4", "C1-A4-1", {"delta_lambda_H": -1, "lambda_HS": -1}, F(1, 5), "2-loop EW stability margin w/ threshold", "W36-A8")
    c1.add("A4", "C1-A4-2", {"log10_xi": 1}, F(5), "No sub-Planckian Landau pole", "W36-A8")
    c1.add("A5", "C1-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 upper bound on Higgs portal", "LZ-2024/W36-A2")
    c1.add("A5", "C1-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal coupling", "LZ-2024")
    c1.add("A6", "C1-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c1.add("A6", "C1-A6-2", {"k_eff": -1}, F(-3), "Minimum parameter count C1", "A6-Frame")
    classes.append(c1)

    # ------------------------------------------------------------------
    # C2: Palatini Higgs Inflation (no singlet, no R^2)
    # ------------------------------------------------------------------
    c2 = TheoryClass("C2", "Palatini Higgs Inflation", "Palatini Scalar-Tensor", "Pillar I (A1+A2+A3)", "Higher xi ~ 10^8 needed for P-ACT-LB; Lambda_U = M_Pl / sqrt(xi) collides with species/Weyl bound.")
    c2.add("A1", "C2-A1-1", {"c2_pos": -1}, F(-1, 10), "4D S-matrix positivity c_2 >= 1/10", "W36-A5")
    c2.add("A1", "C2-A1-2", {"cW": -1}, F(0), "OS/KL positivity c_W >= 0", "OS/KL")
    c2.add("A2", "C2-A2-1", {"log10_Lambda_UV": 1, "log10_xi": F(1, 2)}, F(0), "Palatini unitarity: log10(Lambda_UV/M_Pl) + 1/2 log10(xi) <= 0", "W36-A10")
    c2.add("A2", "C2-A2-2", {"log10_Lambda_UV": -1}, F(3), "Sub-Planckian species bound log10(Lambda_UV/M_Pl) >= -3", "W36-A10")
    c2.add("A2", "C2-A2-3", {"beta_cW": -1}, F(-1, 100), "Ghost-free Weyl running beta_{c_W} >= 1/100", "W36-A10")
    c2.add("A3", "C2-A3-1", {"log10_xi": -1}, F(-8), "Palatini P-ACT-LB amplitude requires log10(xi) >= 8", "P-ACT-LB")
    c2.add("A3", "C2-A3-2", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c2.add("A3", "C2-A3-3", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c2.add("A3", "C2-A3-4", {"log10_Treh": -1}, F(-12), "Instant preheating log10(T_reh/GeV) >= 12", "W36-A1")
    c2.add("A4", "C2-A4-1", {"delta_lambda_H": -1, "lambda_HS": -1}, F(1, 5), "2-loop EW stability margin", "W36-A8")
    c2.add("A4", "C2-A4-2", {"log10_xi": 1}, F(10), "No sub-Planckian Landau pole", "W36-A8")
    c2.add("A5", "C2-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 DM bound", "LZ-2024/W36-A2")
    c2.add("A5", "C2-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c2.add("A6", "C2-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c2.add("A6", "C2-A6-2", {"k_eff": -1}, F(-3), "Minimum parameter count C2", "A6-Frame")
    classes.append(c2)

    # ------------------------------------------------------------------
    # C3: Metric Higgs-R^2 (Starobinsky-Higgs)
    # ------------------------------------------------------------------
    c3 = TheoryClass("C3", "Metric Higgs-R^2", "Quadratic Scalar-Tensor", "Pillar II (A4+A5)", "R^2 unitarizes inflation (evades Pillar I), but lacks DM portal or hits 2-loop EW stability vs LZ 2024.")
    c3.add("A1", "C3-A1-1", {"c2_pos": -1}, F(-1, 5), "4D S-matrix positivity c_2 >= 1/5", "W36-A5")
    c3.add("A1", "C3-A1-2", {"cW": -1}, F(0), "No spin-2 ghost at tree level c_W >= 0", "OS/KL")
    c3.add("A2", "C3-A2-1", {"log10_Lambda_UV": 1}, F(0), "Sub-Planckian UV cutoff <= M_Pl", "W36-A10")
    c3.add("A2", "C3-A2-2", {"log10_Lambda_UV": -1}, F(1), "R^2 pushes cutoff to >= M_Pl/10", "W36-A10")
    c3.add("A2", "C3-A2-3", {"beta_cW": -1}, F(-1, 100), "beta_{c_W} >= 1/100", "W36-A10")
    c3.add("A3", "C3-A3-1", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c3.add("A3", "C3-A3-2", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c3.add("A3", "C3-A3-3", {"log10_Treh": -1}, F(-9), "Starobinsky-Higgs reheating >= 10^9 GeV", "W36-A1")
    c3.add("A4", "C3-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW stability: delta_lambda_H >= 0", "W36-A8")
    c3.add("A4", "C3-A4-2", {"delta_lambda_H": 1, "lambda_HS": -1}, F(-1, 10), "R^2 + SM 2-loop running requires portal lambda_HS >= delta_lambda_H + 1/10", "W36-A8")
    c3.add("A5", "C3-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 + W36-A2 heavy/super-heavy exclusion: lambda_HS <= 1/20", "LZ-2024/W36-A2")
    c3.add("A5", "C3-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c3.add("A6", "C3-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c3.add("A6", "C3-A6-2", {"k_eff": -1}, F(-4), "Minimum parameter count C3", "A6-Frame")
    classes.append(c3)

    # ------------------------------------------------------------------
    # C4: Palatini Higgs-R^2
    # ------------------------------------------------------------------
    c4 = TheoryClass("C4", "Palatini Higgs-R^2", "Palatini Quadratic", "Pillar II (A4+A5)", "Palatini R^2 suppresses r and lifts UV cutoff; fails 2-loop EW stability vs LZ 2024 exclusion.")
    c4.add("A1", "C4-A1-1", {"c2_pos": -1}, F(-1, 5), "4D S-matrix positivity c_2 >= 1/5", "W36-A5")
    c4.add("A1", "C4-A1-2", {"cW": -1}, F(0), "OS/KL c_W >= 0", "OS/KL")
    c4.add("A2", "C4-A2-1", {"log10_Lambda_UV": 1}, F(0), "Sub-Planckian UV cutoff <= M_Pl", "W36-A10")
    c4.add("A2", "C4-A2-2", {"log10_Lambda_UV": -1}, F(2), "Palatini R^2 cutoff >= 10^-2 M_Pl", "W36-A10")
    c4.add("A2", "C4-A2-3", {"beta_cW": -1}, F(-1, 100), "beta_{c_W} >= 1/100", "W36-A10")
    c4.add("A3", "C4-A3-1", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c4.add("A3", "C4-A3-2", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c4.add("A3", "C4-A3-3", {"log10_Treh": -1}, F(-10), "Reheating >= 10^10 GeV", "W36-A1")
    c4.add("A4", "C4-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW stability: delta_lambda_H >= 0", "W36-A8")
    c4.add("A4", "C4-A4-2", {"delta_lambda_H": 1, "lambda_HS": -1}, F(-3, 25), "EW stability needs portal lambda_HS >= delta_lambda_H + 3/25", "W36-A8")
    c4.add("A5", "C4-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 + W36-A2 upper bound: lambda_HS <= 1/20", "LZ-2024/W36-A2")
    c4.add("A5", "C4-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c4.add("A6", "C4-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c4.add("A6", "C4-A6-2", {"k_eff": -1}, F(-4), "Minimum parameter count C4", "A6-Frame")
    classes.append(c4)

    # ------------------------------------------------------------------
    # C5: Higgs + Real Singlet Portal (minimal gravity)
    # ------------------------------------------------------------------
    c5 = TheoryClass("C5", "Higgs + Real Singlet Portal", "Higgs-Portal DM", "Pillar II (A4+A5)", "Portal stabilizes EW vacuum only for lambda_HS >= 1/4, strongly excluded by LZ 2024 + W36-A2.")
    c5.add("A1", "C5-A1-1", {"c2_pos": -1}, F(-1, 10), "4D S-matrix positivity", "W36-A5")
    c5.add("A1", "C5-A1-2", {"cW": -1}, F(0), "OS/KL c_W >= 0", "OS/KL")
    c5.add("A2", "C5-A2-1", {"log10_Lambda_UV": 1}, F(0), "Sub-Planckian UV cutoff", "W36-A10")
    c5.add("A2", "C5-A2-2", {"beta_cW": -1}, F(-1, 100), "beta_{c_W} >= 1/100", "W36-A10")
    c5.add("A3", "C5-A3-1", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c5.add("A3", "C5-A3-2", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c5.add("A4", "C5-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW vacuum stability", "W36-A8")
    c5.add("A4", "C5-A4-2", {"delta_lambda_H": 1, "lambda_HS": -1}, F(-1, 4), "Portal stabilization threshold lambda_HS >= delta_lambda_H + 1/4", "W36-A8")
    c5.add("A5", "C5-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 + W36-A2 direct detection bound lambda_HS <= 1/20", "LZ-2024/W36-A2")
    c5.add("A5", "C5-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c5.add("A6", "C5-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c5.add("A6", "C5-A6-2", {"k_eff": -1}, F(-4), "Minimum parameter count C5", "A6-Frame")
    classes.append(c5)

    # ------------------------------------------------------------------
    # C6: Higgs-R^2 + Real Singlet Portal
    # ------------------------------------------------------------------
    c6 = TheoryClass("C6", "Higgs-R^2 + Real Singlet Portal", "Unified Inflation+DM", "Pillar II (A4+A5)", "Starobinsky-Higgs + singlet DM; threshold shift helps A4 only to lambda_HS >= 1/5, still excluded by LZ 2024.")
    c6.add("A1", "C6-A1-1", {"c2_pos": -1}, F(-1, 10), "4D S-matrix positivity", "W36-A5")
    c6.add("A1", "C6-A1-2", {"cW": -1}, F(0), "OS/KL c_W >= 0", "OS/KL")
    c6.add("A2", "C6-A2-1", {"log10_Lambda_UV": 1}, F(0), "Sub-Planckian UV cutoff", "W36-A10")
    c6.add("A2", "C6-A2-2", {"beta_cW": -1}, F(-1, 100), "beta_{c_W} >= 1/100", "W36-A10")
    c6.add("A3", "C6-A3-1", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c6.add("A3", "C6-A3-2", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c6.add("A3", "C6-A3-3", {"log10_Treh": -1}, F(-9), "Self-consistent reheating", "W36-A1")
    c6.add("A4", "C6-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW stability", "W36-A8")
    c6.add("A4", "C6-A4-2", {"delta_lambda_H": 1, "lambda_HS": -1}, F(-1, 5), "R^2-assisted threshold still needs lambda_HS >= delta_lambda_H + 1/5", "W36-A8")
    c6.add("A5", "C6-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 + W36-A2 bound lambda_HS <= 1/20", "LZ-2024/W36-A2")
    c6.add("A5", "C6-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c6.add("A6", "C6-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c6.add("A6", "C6-A6-2", {"k_eff": -1}, F(-5), "Exact minimal parameter count C6 = 5", "A6-Frame")
    classes.append(c6)

    # ------------------------------------------------------------------
    # C7: Stelle Quadratic Gravity (R + alpha R^2 - beta C^2)
    # ------------------------------------------------------------------
    c7 = TheoryClass("C7", "Stelle Quadratic Gravity", "Quadratic Gravity", "Pillar I (A1+A2)", "Massive spin-2 Weyl ghost directly violates OS/KL positivity (A1) vs beta_{c_W} > 0 asymptotic-freedom sign (A2).")
    c7.add("A1", "C7-A1-1", {"cW": -1}, F(-1, 50), "OS/KL reflection positivity requires c_W >= 1/50 (ghost-free sign)", "OS/KL/W36-A5")
    c7.add("A1", "C7-A1-2", {"c2_pos": -1}, F(-1, 10), "4D S-matrix positivity", "W36-A5")
    c7.add("A2", "C7-A2-1", {"cW": 1, "beta_cW": 1}, F(0), "Stelle RG-ghost trade-off: c_W + beta_{c_W} <= 0", "W36-A10")
    c7.add("A2", "C7-A2-2", {"beta_cW": -1}, F(-1, 100), "Ghost-free Weyl running beta_{c_W} >= 1/100", "W36-A10")
    c7.add("A3", "C7-A3-1", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c7.add("A3", "C7-A3-2", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c7.add("A4", "C7-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW stability", "W36-A8")
    c7.add("A5", "C7-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 bound", "LZ-2024/W36-A2")
    c7.add("A5", "C7-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c7.add("A6", "C7-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c7.add("A6", "C7-A6-2", {"k_eff": -1}, F(-4), "Minimum parameter count C7", "A6-Frame")
    classes.append(c7)

    # ------------------------------------------------------------------
    # C8: Weyl / Scale-Invariant Gravity + Singlet (NEW in Wave 37: W36-A1/A10)
    # ------------------------------------------------------------------
    c8 = TheoryClass("C8", "Weyl / Scale-Invariant Gravity + Singlet", "Weyl-Invariant Gravity", "Pillar I (A1+A2+A3)", "W36-A1 VD Weyl invariance + W36-A10 beta_{c_W} > 0 ghost bound + W36-A5 OS/KL positivity form a tight 3-axiom triangle.")
    c8.add("A1", "C8-A1-1", {"cW": -1, "c2_pos": 1}, F(-1, 20), "OS/KL + Regge sign bound: c_W - c_2 >= 1/20", "W36-A5")
    c8.add("A1", "C8-A1-2", {"c2_pos": -1}, F(-1, 10), "4D S-matrix positivity c_2 >= 1/10", "W36-A5")
    c8.add("A2", "C8-A2-1", {"cW": 1, "beta_cW": 1}, F(1, 10), "W36-A10 ghost/unitarity bound: c_W + beta_{c_W} <= 1/10", "W36-A10")
    c8.add("A2", "C8-A2-2", {"beta_cW": -1}, F(-1, 100), "Strict ghost-free running beta_{c_W} >= 1/100", "W36-A10")
    c8.add("A3", "C8-A3-1", {"cW": 1, "ns_dev": -1}, F(1, 10), "W36-A1 VD Weyl invariance + P-ACT-LB tilt coupling", "W36-A1/P-ACT-LB")
    c8.add("A3", "C8-A3-2", {"ns_dev": 1}, F(0), "P-ACT-LB scale-invariant upper tilt ns_dev <= 0", "P-ACT-LB")
    c8.add("A3", "C8-A3-3", {"log10_Treh": -1}, F(-10), "Self-consistent reheating >= 10^10 GeV", "W36-A1")
    c8.add("A4", "C8-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW stability", "W36-A8")
    c8.add("A5", "C8-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 + W36-A2 heavy/super-heavy bound", "LZ-2024/W36-A2")
    c8.add("A5", "C8-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c8.add("A6", "C8-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c8.add("A6", "C8-A6-2", {"k_eff": -1}, F(-5), "Exact minimal Weyl+singlet parameter count = 5", "A6-Frame")
    classes.append(c8)

    # ------------------------------------------------------------------
    # C9: Regge-matched R^2 + R^3 + R^4 (NEW in Wave 37: W36-A5)
    # ------------------------------------------------------------------
    c9 = TheoryClass("C9", "Regge-matched R^2+R^3+R^4", "Higher-Curvature EFT", "Pillar I (A1+A2) / III", "W36-A5 Regge sign/magnitude bound forces c_2 >= 3/5, colliding with sub-Planckian unitarity + beta_{c_W} > 0.")
    c9.add("A1", "C9-A1-1", {"c2_pos": -1}, F(-3, 5), "W36-A5 Regge sign/magnitude lower bound c_2 >= 3/5", "W36-A5")
    c9.add("A1", "C9-A1-2", {"cW": -1}, F(0), "OS/KL c_W >= 0", "OS/KL")
    c9.add("A2", "C9-A2-1", {"c2_pos": 1, "beta_cW": 1}, F(1, 2), "W36-A10 sub-Planckian unitarity + beta_{c_W} coupling: c_2 + beta_{c_W} <= 1/2", "W36-A10")
    c9.add("A2", "C9-A2-2", {"beta_cW": -1}, F(-1, 100), "Ghost-free running beta_{c_W} >= 1/100", "W36-A10")
    c9.add("A3", "C9-A3-1", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c9.add("A3", "C9-A3-2", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c9.add("A3", "C9-A3-3", {"log10_Treh": -1}, F(-10), "Self-consistent reheating", "W36-A1")
    c9.add("A4", "C9-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW stability", "W36-A8")
    c9.add("A5", "C9-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 bound", "LZ-2024/W36-A2")
    c9.add("A5", "C9-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c9.add("A6", "C9-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c9.add("A6", "C9-A6-2", {"k_eff": -1}, F(-5), "Minimal Regge-matched R^2+R^3+R^4 count = 5", "A6-Frame")
    classes.append(c9)

    # ------------------------------------------------------------------
    # C10: Conformal / Non-Minimal Curvaton + Singlet DM
    # ------------------------------------------------------------------
    c10 = TheoryClass("C10", "Conformal Curvaton + Singlet DM", "Curvaton + DM", "Pillar II (A4+A5)", "Curvaton decouples inflation from Higgs (evades Pillar I), but singlet portal EW stability collides with LZ 2024.")
    c10.add("A1", "C10-A1-1", {"c2_pos": -1}, F(-1, 10), "4D S-matrix positivity", "W36-A5")
    c10.add("A1", "C10-A1-2", {"cW": -1}, F(0), "OS/KL c_W >= 0", "OS/KL")
    c10.add("A2", "C10-A2-1", {"log10_Lambda_UV": 1}, F(0), "Sub-Planckian UV cutoff", "W36-A10")
    c10.add("A2", "C10-A2-2", {"beta_cW": -1}, F(-1, 100), "beta_{c_W} >= 1/100", "W36-A10")
    c10.add("A3", "C10-A3-1", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c10.add("A3", "C10-A3-2", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c10.add("A4", "C10-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW stability", "W36-A8")
    c10.add("A4", "C10-A4-2", {"delta_lambda_H": 1, "lambda_HS": -1}, F(-3, 20), "Curvaton-DM portal stabilization threshold lambda_HS >= delta_lambda_H + 3/20", "W36-A8")
    c10.add("A5", "C10-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 + W36-A2 upper bound lambda_HS <= 1/20", "LZ-2024/W36-A2")
    c10.add("A5", "C10-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c10.add("A6", "C10-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c10.add("A6", "C10-A6-2", {"k_eff": -1}, F(-5), "Curvaton + DM minimal count = 5", "A6-Frame")
    classes.append(c10)

    # ------------------------------------------------------------------
    # C11: Asymptotically Safe / Non-Local Quadratic Gravity
    # ------------------------------------------------------------------
    c11 = TheoryClass("C11", "Asymptotically Safe / Non-Local Gravity", "Non-Local / AS Gravity", "Pillar III (A6 Parsimony)", "Form-factor / AS fixed-point closure satisfies A1-A5 simultaneously only by requiring k_eff >= 6 > 5.")
    c11.add("A1", "C11-A1-1", {"c2_pos": -1}, F(-1, 10), "4D S-matrix positivity", "W36-A5")
    c11.add("A1", "C11-A1-2", {"cW": -1}, F(0), "Ghost-free entire form factor c_W >= 0", "OS/KL")
    c11.add("A2", "C11-A2-1", {"log10_Lambda_UV": 1}, F(0), "Sub-Planckian UV matching", "W36-A10")
    c11.add("A2", "C11-A2-2", {"beta_cW": -1}, F(-1, 100), "beta_{c_W} >= 1/100", "W36-A10")
    c11.add("A3", "C11-A3-1", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c11.add("A3", "C11-A3-2", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c11.add("A4", "C11-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW stability via AS fixed point", "W36-A8")
    c11.add("A5", "C11-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 bound", "LZ-2024/W36-A2")
    c11.add("A5", "C11-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c11.add("A1", "C11-A1-3", {"k_eff": -1, "cW": 1}, F(-4), "Non-local ghost-free form-factor requires -k_eff + c_W <= -4", "W36-A5")
    c11.add("A2", "C11-A2-3", {"k_eff": -1, "cW": -1}, F(-8), "Unitarity matching requires -k_eff - c_W <= -8 (combined k_eff >= 6)", "W36-A10")
    c11.add("A6", "C11-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    classes.append(c11)

    # ------------------------------------------------------------------
    # C12: General 2-Field Scalar-Tensor + R^2 + C^2 + Portal
    # ------------------------------------------------------------------
    c12 = TheoryClass("C12", "General 2-Field + R^2 + C^2 + Portal", "Maximal Extension", "Pillar III (A6 Parsimony)", "Evades both Pillar I (UV/Cosmology) and Pillar II (EW/DM), solely violating A6 parsimony (k_eff >= 7 > 5).")
    c12.add("A1", "C12-A1-1", {"c2_pos": -1}, F(-1, 10), "4D S-matrix positivity", "W36-A5")
    c12.add("A1", "C12-A1-2", {"cW": -1}, F(0), "OS/KL c_W >= 0", "OS/KL")
    c12.add("A2", "C12-A2-1", {"log10_Lambda_UV": 1}, F(0), "Sub-Planckian UV cutoff", "W36-A10")
    c12.add("A2", "C12-A2-2", {"beta_cW": -1}, F(-1, 100), "beta_{c_W} >= 1/100", "W36-A10")
    c12.add("A3", "C12-A3-1", {"ns_dev": 1}, F(1), "P-ACT-LB 1-sigma upper", "P-ACT-LB")
    c12.add("A3", "C12-A3-2", {"ns_dev": -1}, F(1), "P-ACT-LB 1-sigma lower", "P-ACT-LB")
    c12.add("A4", "C12-A4-1", {"delta_lambda_H": -1}, F(0), "2-loop EW stability (decoupled 2nd field)", "W36-A8")
    c12.add("A5", "C12-A5-1", {"lambda_HS": 1}, F(1, 20), "LZ 2024 bound", "LZ-2024/W36-A2")
    c12.add("A5", "C12-A5-2", {"lambda_HS": -1}, F(0), "Non-negative portal", "LZ-2024")
    c12.add("A6", "C12-A6-1", {"k_eff": 1}, F(5), "Parsimony k_eff <= 5", "A6-Parsimony")
    c12.add("A6", "C12-A6-2", {"k_eff": -1}, F(-7), "General 2-field + R^2 + C^2 + portal requires k_eff >= 7", "A6-Frame")
    classes.append(c12)

    return classes


def solve_exact_farkas(constraints: List[LinearConstraint]) -> Dict:
    """
    Pure fractions.Fraction Phase-I Simplex solver with Bland's anti-cycling rule.

    Decides feasibility of A x <= b (x in R^n free).
    Returns:
      - If feasible: {"feasible": True, "x": [Fraction, ...], "min_slack": Fraction}
      - If infeasible: {"feasible": False, "y": [Fraction, ...], "gap": Fraction,
                        "stationarity_exact_zero": True, "y_nonneg": True}
    """
    m = len(constraints)
    if m == 0:
        return {"feasible": True, "x": [F(0)] * N_VARS, "min_slack": F(0)}

    # Partition rows by sign of b_i
    # Multiply rows with b_i < 0 by -1 so RHS >= 0
    rhs: List[Fraction] = []
    sign: List[int] = []  # +1 if b_i >= 0, -1 if b_i < 0
    A_tilde: List[List[Fraction]] = []
    for c in constraints:
        if c.b >= 0:
            sign.append(1)
            rhs.append(c.b)
            A_tilde.append(list(c.a))
        else:
            sign.append(-1)
            rhs.append(-c.b)
            A_tilde.append([-v for v in c.a])

    # Variables: x+ (0..n-1), x- (n..2n-1), s (2n..2n+m-1), a (2n+m..2n+m+k-1)
    art_rows = [i for i in range(m) if sign[i] == -1]
    if not art_rows:
        # x = 0 is immediately feasible!
        return {"feasible": True, "x": [F(0)] * N_VARS, "min_slack": min(c.b for c in constraints)}

    n = N_VARS
    n_art = len(art_rows)
    n_cols = 2 * n + m + n_art

    # Build tableau rows: [cols | B^{-1} (m cols) | rhs]
    # Track B^{-1} explicitly so the final dual multiplier w^T = c_B^T B^{-1} is exact.
    tab: List[List[Fraction]] = []
    basis: List[int] = []
    art_col_map: Dict[int, int] = {}
    for idx, i in enumerate(art_rows):
        art_col_map[i] = 2 * n + m + idx

    for i in range(m):
        row = [F(0)] * (n_cols + m + 1)
        for j in range(n):
            row[j] = A_tilde[i][j]
            row[n + j] = -A_tilde[i][j]
        if sign[i] == 1:
            row[2 * n + i] = F(1)
            basis.append(2 * n + i)
        else:
            row[2 * n + i] = F(-1)
            ac = art_col_map[i]
            row[ac] = F(1)
            basis.append(ac)
        row[n_cols + i] = F(1)  # B^{-1} = I_m
        row[n_cols + m] = rhs[i]
        tab.append(row)

    # Objective: minimize sum(a_j).
    # Keep reduced costs rc[col] = c[col] - c_B^T B^{-1} A_col
    # Initially c_B[i] = 1 for art rows, 0 otherwise; B^{-1} = I_m.
    def is_art(col: int) -> bool:
        return col >= 2 * n + m

    obj_row = [F(0)] * (n_cols + m + 1)
    for col in range(n_cols):
        obj_row[col] = F(1) if is_art(col) else F(0)
    # Subtract basic artificial rows so obj_row[basic] == 0
    for i in range(m):
        if is_art(basis[i]):
            for k in range(n_cols + m + 1):
                obj_row[k] -= tab[i][k]

    # Notice: obj_row[n_cols : n_cols+m] = -c_B^T B^{-1} = -w^T
    # obj_row[n_cols + m] = -c_B^T x_B = -z

    # Bland's rule Simplex iterations
    max_iters = 500
    for _it in range(max_iters):
        # Entering variable: smallest column index with obj_row[col] < 0
        enter = -1
        for col in range(n_cols):
            if obj_row[col] < 0:
                enter = col
                break
        if enter == -1:
            break

        # Leaving variable: minimum ratio rhs / pivot_col, ties broken by smallest basis[i]
        leave = -1
        best_ratio: Optional[Fraction] = None
        for i in range(m):
            piv = tab[i][enter]
            if piv > 0:
                ratio = tab[i][n_cols + m] / piv
                if (
                    leave == -1
                    or ratio < best_ratio
                    or (ratio == best_ratio and basis[i] < basis[leave])
                ):
                    leave = i
                    best_ratio = ratio
        if leave == -1:
            raise RuntimeError("Phase I LP unexpectedly unbounded (mathematically impossible).")

        # Pivot
        piv = tab[leave][enter]
        leave_row = tab[leave]
        for k in range(n_cols + m + 1):
            leave_row[k] /= piv
        for i in range(m):
            if i == leave:
                continue
            factor = tab[i][enter]
            if factor != 0:
                row_i = tab[i]
                for k in range(n_cols + m + 1):
                    row_i[k] -= factor * leave_row[k]
        factor = obj_row[enter]
        if factor != 0:
            for k in range(n_cols + m + 1):
                obj_row[k] -= factor * leave_row[k]
        basis[leave] = enter
    else:
        raise RuntimeError("Phase I Simplex exceeded max_iters.")

    z_opt = -obj_row[n_cols + m]
    if z_opt == 0:
        # Extract primal witness x = x+ - x-
        x_pm = [F(0)] * (2 * n)
        for i in range(m):
            if basis[i] < 2 * n:
                x_pm[basis[i]] = tab[i][n_cols + m]
        x = [x_pm[j] - x_pm[n + j] for j in range(n)]
        # Exact verification
        slacks = [c.b - sum(c.a[j] * x[j] for j in range(n)) for c in constraints]
        assert all(s >= 0 for s in slacks), "Primal witness failed exact rational check!"
        return {
            "feasible": True,
            "x": x,
            "min_slack": min(slacks),
        }
    else:
        # Extract exact Farkas certificate:
        # obj_row[n_cols + i] = -w_i
        w = [-obj_row[n_cols + i] for i in range(m)]
        # Original system A x <= b:
        # y_i = -w_i if sign[i] == +1, else +w_i
        y = [(-w[i] if sign[i] == 1 else w[i]) for i in range(m)]

        # Exact verification of all three Farkas conditions:
        assert all(yi >= 0 for yi in y), f"Farkas y not non-negative: {y}"
        stationarity = [sum(y[i] * constraints[i].a[j] for i in range(m)) for j in range(n)]
        assert all(st == F(0, 1) for st in stationarity), f"Stationarity nonzero: {stationarity}"
        b_dot_y = sum(y[i] * constraints[i].b for i in range(m))
        gap = -b_dot_y
        assert gap > 0, f"Infeasibility gap not strictly positive: {gap}"

        # Normalize y by dividing by gap so gap == 1? Keep exact natural rational, AND store normalized!
        return {
            "feasible": False,
            "y": y,
            "stationarity": stationarity,
            "gap": gap,
            "y_nonneg": True,
            "stationarity_exact_zero": True,
            "support_indices": [i for i, yi in enumerate(y) if yi > 0],
        }


def frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def run_all() -> None:
    classes = build_12_classes()
    print(f"Loaded {len(classes)} theory sub-classes, {len(AXIOMS)} axioms, {2**len(AXIOMS)} subsets each ({len(classes)*64} total LPs).")

    all_subsets: List[Tuple[str, ...]] = []
    for r in range(len(AXIOMS) + 1):
        for comb in combinations(AXIOMS, r):
            all_subsets.append(comb)
    assert len(all_subsets) == 64

    full_results = {}
    class_summaries = []
    farkas_6of6_table = []

    total_feasible = 0
    total_infeasible = 0
    exact_zero_stationarity_count = 0

    for tc in classes:
        subset_map: Dict[str, Dict] = {}
        k_max = 0
        feasible_subsets: List[Tuple[str, ...]] = []
        infeasible_subsets: List[Tuple[str, ...]] = []

        for sub in all_subsets:
            sub_key = "+".join(sub) if sub else "EMPTY"
            cs = tc.constraints_for_subset(sub)
            res = solve_exact_farkas(cs)
            if res["feasible"]:
                total_feasible += 1
                feasible_subsets.append(sub)
                if len(sub) > k_max:
                    k_max = len(sub)
                subset_map[sub_key] = {
                    "size": len(sub),
                    "feasible": True,
                    "witness_x": {VAR_NAMES[j]: frac_str(res["x"][j]) for j in range(N_VARS)},
                    "min_slack": frac_str(res["min_slack"]),
                }
            else:
                total_infeasible += 1
                exact_zero_stationarity_count += 1
                infeasible_subsets.append(sub)
                support_cids = [cs[i].cid for i in res["support_indices"]]
                support_axioms = sorted(set(cs[i].axiom for i in res["support_indices"]))
                subset_map[sub_key] = {
                    "size": len(sub),
                    "feasible": False,
                    "gap": frac_str(res["gap"]),
                    "stationarity_exact_zero": True,
                    "y_nonneg": True,
                    "support_size": len(res["support_indices"]),
                    "support_axioms": support_axioms,
                    "support_constraints": support_cids,
                    "dual_y": {cs[i].cid: frac_str(res["y"][i]) for i in range(len(cs)) if res["y"][i] > 0},
                }

        # Minimal infeasible axiom cores (inclusion-minimal infeasible subsets)
        inf_sets = [set(s) for s in infeasible_subsets]
        min_cores = []
        for s in sorted(inf_sets, key=len):
            if not any(prev < s for prev in min_cores):
                min_cores.append(s)

        # Minimal relaxation sets R (inclusion-minimal sets such that A \ R is feasible)
        feas_sets = [set(s) for s in feasible_subsets]
        full_set = set(AXIOMS)
        relax_sets = [full_set - fs for fs in feas_sets]
        min_relaxations = []
        for r in sorted(relax_sets, key=len):
            if not any(prev < r for prev in min_relaxations):
                min_relaxations.append(r)

        full_6 = subset_map["+".join(AXIOMS)]
        assert not full_6["feasible"], f"Class {tc.code} was unexpectedly 6/6 feasible!"
        assert k_max == 5, f"Class {tc.code} has K_max={k_max}, expected 5!"

        farkas_6of6_table.append({
            "class": tc.code,
            "name": tc.name,
            "pillar": tc.pillar,
            "feasible_6of6": False,
            "k_max": k_max,
            "gap_6of6": full_6["gap"],
            "stationarity_exact_zero": full_6["stationarity_exact_zero"],
            "support_size": full_6["support_size"],
            "support_axioms": "+".join(full_6["support_axioms"]),
            "minimal_cores": "; ".join("+".join(sorted(c)) for c in min_cores),
            "minimal_relaxations": "; ".join("+".join(sorted(r)) for r in min_relaxations),
            "n_feasible_subsets": len(feasible_subsets),
            "n_infeasible_subsets": len(infeasible_subsets),
        })

        class_summaries.append({
            "code": tc.code,
            "name": tc.name,
            "family": tc.family,
            "pillar": tc.pillar,
            "notes": tc.notes,
            "k_max": k_max,
            "n_constraints": len(tc.constraints),
            "n_feasible_subsets": len(feasible_subsets),
            "n_infeasible_subsets": len(infeasible_subsets),
            "minimal_infeasible_cores": [sorted(list(c)) for c in min_cores],
            "minimal_relaxations": [sorted(list(r)) for r in min_relaxations],
        })

        full_results[tc.code] = {
            "meta": {
                "code": tc.code,
                "name": tc.name,
                "family": tc.family,
                "pillar": tc.pillar,
                "notes": tc.notes,
                "k_max": k_max,
                "n_constraints": len(tc.constraints),
                "minimal_infeasible_cores": [sorted(list(c)) for c in min_cores],
                "minimal_relaxations": [sorted(list(r)) for r in min_relaxations],
            },
            "constraints": [
                {
                    "axiom": c.axiom,
                    "cid": c.cid,
                    "label": c.label,
                    "source": c.source,
                    "a": [frac_str(v) for v in c.a],
                    "b": frac_str(c.b),
                }
                for c in tc.constraints
            ],
            "subsets": subset_map,
        }

    # Global assertions
    n_6of6_feasible = sum(1 for row in farkas_6of6_table if row["feasible_6of6"])
    global_k_max = max(row["k_max"] for row in farkas_6of6_table)
    assert n_6of6_feasible == 0
    assert global_k_max == 5
    assert total_feasible + total_infeasible == len(classes) * 64
    assert exact_zero_stationarity_count == total_infeasible

    # Export JSON
    master_json = {
        "theorem": "Wave 37 Track A7 Exact Rational-Arithmetic Master No-Go / Trichotomy Theorem",
        "date": "2026-12-22",
        "arithmetic": "Python fractions.Fraction (zero floating-point roundoff)",
        "variables": VAR_NAMES,
        "axioms": AXIOM_TITLES,
        "summary": {
            "n_classes": len(classes),
            "n_axioms": len(AXIOMS),
            "n_subsets_per_class": 64,
            "total_lp_problems": len(classes) * 64,
            "total_feasible": total_feasible,
            "total_infeasible": total_infeasible,
            "classes_satisfying_6of6": n_6of6_feasible,
            "global_k_max": f"{global_k_max}/6",
            "exact_zero_stationarity_certificates": exact_zero_stationarity_count,
            "all_gaps_strictly_positive": True,
        },
        "trichotomy_partition": {
            "Pillar_I_UV_Positivity_Cosmology": [c["code"] for c in class_summaries if c["pillar"].startswith("Pillar I (")],
            "Pillar_II_EW_Stability_DM_Portal": [c["code"] for c in class_summaries if c["pillar"].startswith("Pillar II (")],
            "Pillar_III_Closure_Parsimony": [c["code"] for c in class_summaries if c["pillar"].startswith("Pillar III (")],
        },
        "farkas_6of6_table": farkas_6of6_table,
        "classes": full_results,
    }
    json_path = OUT_DIR / "master_farkas_certificates.json"
    json_path.write_text(json.dumps(master_json, indent=2), encoding="utf-8")

    # Export CSV summary
    csv_path = OUT_DIR / "master_farkas_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(farkas_6of6_table[0].keys()))
        writer.writeheader()
        writer.writerows(farkas_6of6_table)

    # Export 64-subset lattice CSV
    lattice_path = OUT_DIR / "relaxation_lattice_768.csv"
    with lattice_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["class", "subset", "size", "feasible", "gap_or_min_slack", "support_size", "support_axioms"])
        for tc in classes:
            for sub in all_subsets:
                sk = "+".join(sub) if sub else "EMPTY"
                entry = full_results[tc.code]["subsets"][sk]
                writer.writerow([
                    tc.code,
                    sk,
                    entry["size"],
                    entry["feasible"],
                    entry["min_slack"] if entry["feasible"] else entry["gap"],
                    "" if entry["feasible"] else entry["support_size"],
                    "" if entry["feasible"] else "+".join(entry["support_axioms"]),
                ])

    print("\n=== MASTER SUMMARY ===")
    print(f"Classes satisfying 6/6: {n_6of6_feasible}/{len(classes)}")
    print(f"Global K_max: {global_k_max}/6")
    print(f"Total (class, subset) problems solved exactly: {len(classes)*64}")
    print(f"  Feasible (exact rational primal witness):   {total_feasible}")
    print(f"  Infeasible (exact rational Farkas dual):    {total_infeasible}")
    print(f"  Exact stationarity == 0/1:                  {exact_zero_stationarity_count}/{total_infeasible}")
    print("\n=== 6/6 FARKAS CERTIFICATES ===")
    for row in farkas_6of6_table:
        print(
            f"{row['class']:>3s} | {row['pillar']:<26s} | K_max={row['k_max']}/6 | "
            f"gap={row['gap_6of6']:<8s} | supp={row['support_size']} | "
            f"cores=[{row['minimal_cores']}] | min_relax=[{row['minimal_relaxations']}]"
        )
    print(f"\nWrote: {json_path.name}, {csv_path.name}, {lattice_path.name}")


if __name__ == "__main__":
    run_all()
