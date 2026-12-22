#!/usr/bin/env python3
"""
Wave 29 Track A9: ICSF-HTN Minimal Single-Action Parameter-Reduction & Model-Selection Audit
Date: 2026-12-22

Local, self-contained quantitative script evaluating three pruned single-action
candidate theories (k_eff <= 3 extra gravitational parameters beyond GR+SM)
against GR + Starobinsky R^2 (k_eff = 1 baseline) and the ruled-out Wave 28
composite ("New Patchwork", k_eff = 6).

Outputs saved to sandbox workspace:
  - w29_a9_results.json
  - w29_a9_consistency_matrix.csv
  - w29_a9_model_selection.csv
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

OUT_DIR = Path("/working_dir/c_10e36386ae719a9a")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Fundamental constants (natural units where noted; SI for Eot-Wash scale)
# ---------------------------------------------------------------------------
M_P_GEV = 2.435e18          # Reduced Planck mass (GeV)
HBAR_C_GEV_M = 1.9732698e-16  # hbar*c in GeV*m
ELL_P_M = HBAR_C_GEV_M / M_P_GEV  # Reduced Planck length ~ 8.10e-35 m

# ---------------------------------------------------------------------------
# Observational constraints (compressed summary vector; see UNVERIFIED/GAPS
# note regarding absence of pre-staged Wave 26-28 workspace files)
# ---------------------------------------------------------------------------
# CMB inflationary observables:
#   Planck 2018 (TT,TE,EE+lowE+lensing): n_s = 0.9649 +/- 0.0042
#   ACT DR6 + Planck (+DESI-like pull):  n_s = 0.9740 +/- 0.0034 (illustrative high-l shift)
#   BICEP/Keck BK18:                     r_0.05 < 0.036 (95% CL -> sigma_r ~ 0.018 one-sided)
#   Planck A_s:                          ln(10^10 A_s) = 3.044 +/- 0.014
# GW speed (GW170817 + GRB170817A):      |c_T/c - 1| <= 1e-15
# Eot-Wash (Lee et al. 2020):            lambda <= 5.2e-5 m at |alpha_Yuk| = 1

OBS = {
    "planck_ns": (0.9649, 0.0042),
    "act_dr6_ns": (0.9740, 0.0034),
    "bk18_r_upper95": 0.036,
    "bk18_r_sigma1": 0.018,  # half-width Gaussian approximation for r >= 0
    "planck_ln10As": (3.044, 0.014),
    "gw170817_cT_bound": 1.0e-15,
    "eotwash_lambda_max_m": 5.2e-5,
}

# Exact Starobinsky slow-roll predictions for N_e e-folds (leading + R^2 exact)
def starobinsky_ns_r(N_e: float) -> Tuple[float, float]:
    n_s = 1.0 - 2.0 / N_e
    r = 12.0 / (N_e ** 2)
    return n_s, r

def chi2_gaussian(val: float, mean: float, sigma: float) -> float:
    return ((val - mean) / sigma) ** 2

def chi2_upper_bound(val: float, sigma1_onesided: float) -> float:
    """One-sided Gaussian penalty for non-negative observable constrained by 95% CL ~ 2*sigma."""
    return (max(0.0, val) / sigma1_onesided) ** 2

# ---------------------------------------------------------------------------
# Gate rubric (6 hard physical gates, each scored 0.0=FAIL, 0.5=PARTIAL, 1.0=PASS)
# ---------------------------------------------------------------------------
GATE_NAMES = [
    "G1_single_action",
    "G2_unitarity_to_MP",
    "G3_classical_GR_SM",
    "G4_CMB_inflation",
    "G5_nonpert_continuum",
    "G6_falsifiable_vs_Star",
]

SCORE_LABEL = {1.0: "PASS", 0.5: "PARTIAL", 0.0: "FAIL"}

@dataclass
class ExtraParam:
    name: str
    log10_prior_width: float   # decades spanned by prior (uninformative log-uniform)
    log10_post_width: float    # decades spanned by constrained posterior (or allowed band)
    note: str

    @property
    def occam_ln_factor(self) -> float:
        """ln(sigma_post / Delta_prior) <= 0 under log-uniform prior."""
        return math.log(10.0) * (self.log10_post_width - self.log10_prior_width)

@dataclass
class ModelSpec:
    id: str
    name: str
    action_latex: str
    k_eff: int
    k_eff_variant: str
    gates: Dict[str, float]
    gate_notes: Dict[str, str]
    # Inflationary predictions (n_s, r, can_fit_As)
    N_e: float
    pred_ns: float
    pred_r: float
    fits_As: bool
    # Extra-parameter chi2 penalties from non-CMB probes (GW, Eot-Wash, theoretical tension)
    chi2_gw: float
    chi2_eotwash: float
    chi2_As_penalty: float
    extra_params: List[ExtraParam]
    verdict: str

    def delta_chi2_breakdown(self, baseline_ns: float, baseline_r: float, ns_obs: Tuple[float, float]) -> Dict[str, float]:
        ns_mean, ns_sig = ns_obs
        dchi2_ns = chi2_gaussian(self.pred_ns, ns_mean, ns_sig) - chi2_gaussian(baseline_ns, ns_mean, ns_sig)
        dchi2_r = chi2_upper_bound(self.pred_r, OBS["bk18_r_sigma1"]) - chi2_upper_bound(baseline_r, OBS["bk18_r_sigma1"])
        dchi2_As = self.chi2_As_penalty
        dchi2_gw = self.chi2_gw
        dchi2_ew = self.chi2_eotwash
        total = dchi2_ns + dchi2_r + dchi2_As + dchi2_gw + dchi2_ew
        return {
            "dchi2_ns": round(dchi2_ns, 4),
            "dchi2_r": round(dchi2_r, 4),
            "dchi2_As": round(dchi2_As, 4),
            "dchi2_gw": round(dchi2_gw, 4),
            "dchi2_eotwash": round(dchi2_ew, 4),
            "dchi2_total": round(total, 4),
        }

    def occam_ln(self) -> float:
        return sum(p.occam_ln_factor for p in self.extra_params)

# Baseline Starobinsky R^2 at N_e = 55
NS_STAR_55, R_STAR_55 = starobinsky_ns_r(55.0)
NS_STAR_60, R_STAR_60 = starobinsky_ns_r(60.0)

# Prior/posterior widths in log10 decades for Occam-factor calculation:
#   ell_0:     prior [ell_P, 52 um] ~ 30 decades; allowed band if causal-set UV ~ [ell_P, 10^-19 m (LHC)] -> 15 decades
#   eps_BD:    prior [10^-3, 1] -> 3 decades; allowed band [0.05, 1] -> 1.3 decades
#   xi:        prior [1, 10^5] -> 5 decades; fixed by A_s to xi ~ 1.7e4 (Delta log10 ~ 0.15)
#   M_LW:      prior [M_EW (~3.8 meV), M_P] ~ 30 decades; constrained by BK18/Planck+Eot-Wash -> [10^13, 10^16] GeV (3 decades) if doing inflation, else 15 decades
#   alpha_C:   prior [1, 10^10] -> 10 decades; unconstrained below M_LW/Eot-Wash (~6 decades)
#   alpha_R:   prior [1, 10^10] -> 10 decades; fixed by A_s to ~5e8 (0.15 decades)

P_ELL0 = ExtraParam("ell_0", 30.0, 15.0, "Nonlocality scale ell_0 in [ell_P, 52 um]; LHC/dispersion leaves ~15 dec")
P_EPS_BD = ExtraParam("eps_BD", 3.0, 1.3, "BD4 smearing parameter eps_BD in [1e-3, 1]")
P_XI = ExtraParam("xi", 5.0, 0.15, "Non-minimal Higgs coupling xi fixed by Planck A_s to ~O(10^4)")
P_MLW = ExtraParam("M_LW", 30.0, 3.0, "Lee-Wick / Fakeon mass scale M_LW; scalaron-scale band ~3 dec")
P_ALPHAC = ExtraParam("alpha_C", 10.0, 6.0, "Weyl-squared coefficient alpha_C; bounded by Eot-Wash/LIGO")
P_ALPHAR = ExtraParam("alpha_R", 10.0, 0.15, "R F_R(Box) R coefficient alpha_R; fixed by Planck A_s")
# Decoupled extra params for W28 patchwork reference
P_SJ = ExtraParam("Lambda_SJ", 30.0, 15.0, "Sorkin-Johnston global cutoff (killed in W28)")
P_EP_LAMBDA = ExtraParam("c_EP", 4.0, 1.0, "Everpresent Lambda fluctuation coefficient (killed in W28)")

MODELS: List[ModelSpec] = [
    ModelSpec(
        id="B0_STAR",
        name="GR + Starobinsky R^2 (Baseline)",
        action_latex=r"S = \int\sqrt{-g}\left[\frac{M_P^2}{2}R + \alpha R^2\right] + S_{\rm SM}",
        k_eff=1,
        k_eff_variant="minimal (alpha = M_P^2 / 12 M^2)",
        gates={
            "G1_single_action": 1.0,
            "G2_unitarity_to_MP": 1.0,
            "G3_classical_GR_SM": 1.0,
            "G4_CMB_inflation": 1.0,
            "G5_nonpert_continuum": 0.5,
            "G6_falsifiable_vs_Star": 0.0,  # By definition it IS the baseline
        },
        gate_notes={
            "G1_single_action": "Single local diffeomorphism-invariant action; 1 parameter M ~ 1.3e-5 M_P.",
            "G2_unitarity_to_MP": "Exact Einstein-frame scalaron; no ghosts/tachyons; tree-level unitary up to M_P.",
            "G3_classical_GR_SM": "Exact GR+SM for E << M; Eot-Wash trivially satisfied (lambda ~ hbar/Mc ~ 6e-30 m).",
            "G4_CMB_inflation": "N_e=55 gives n_s=0.9636, r=0.00397; matches Planck 2018 at 0.3 sigma (ACT DR6 pull ~2.5-3.0 sigma).",
            "G5_nonpert_continuum": "UV-incomplete at M_P (non-renormalizable graviton loops above M_P).",
            "G6_falsifiable_vs_Star": "Baseline reference model (0 distinct deviations from itself).",
        },
        N_e=55.0,
        pred_ns=NS_STAR_55,
        pred_r=R_STAR_55,
        fits_As=True,
        chi2_gw=0.0,
        chi2_eotwash=0.0,
        chi2_As_penalty=0.0,
        extra_params=[],
        verdict="PASS (Baseline Reference, 4.5/6.0; 4.5/5.0 non-circular)",
    ),
    ModelSpec(
        id="A1_BD4_MIN",
        name="Cand A (min): Pure Causal-Set BD4 (eps_BD fixed)",
        action_latex=r"S = S_{\rm BD4}(\ell_0; \varepsilon_{\rm BD}\text{ fixed}) + S_{\rm SM}",
        k_eff=1,
        k_eff_variant="k_eff=1 (eps_BD fixed to canonical 4D value)",
        gates={
            "G1_single_action": 1.0,
            "G2_unitarity_to_MP": 0.5,
            "G3_classical_GR_SM": 1.0,
            "G4_CMB_inflation": 0.0,
            "G5_nonpert_continuum": 0.5,
            "G6_falsifiable_vs_Star": 0.5,
        },
        gate_notes={
            "G1_single_action": "Strictly single causal-set action + SM; no auxiliary sector.",
            "G2_unitarity_to_MP": "Non-local retarded BD4 kernel avoids Ostrogradsky ghosts at low E, but Lorentz-invariant smearing scale and matter-loop unitarity at ell_0^-1 remain partially established.",
            "G3_classical_GR_SM": "Recovers EH action as ell_0 -> 0; satisfies Eot-Wash & GW170817 for ell_0 <= 1e-19 m.",
            "G4_CMB_inflation": "FAIL: No inflaton/scalaron degree of freedom in pure BD4 + SM (cannot generate A_s=2.1e-9, n_s~0.965, r<0.036 without adding R^2 or Higgs xi).",
            "G5_nonpert_continuum": "Discrete-to-continuum limit holds in the mean, but large fluctuations (non-locality) without full non-perturbative sprinkling proof.",
            "G6_falsifiable_vs_Star": "Predicts nonlocal Box_BD4 dispersion / GW damping at E ~ ell_0^-1, but undetectable if ell_0 ~ ell_P.",
        },
        N_e=0.0,
        pred_ns=1.0,       # No slow-roll tilt without inflaton
        pred_r=0.0,
        fits_As=False,
        chi2_gw=0.0,
        chi2_eotwash=0.0,
        chi2_As_penalty=25.0,  # Hard >5-sigma failure to explain primordial A_s without an inflaton sector
        extra_params=[],       # Same k_eff=1 as baseline (swaps M for ell_0)
        verdict="FAIL (3.5/6.0 — fails G4 inflation; cannot replace Starobinsky)",
    ),
    ModelSpec(
        id="A2_BD4_FULL",
        name="Cand A (full): Pure Causal-Set BD4 (ell_0, eps_BD)",
        action_latex=r"S = S_{\rm BD4}(\ell_0, \varepsilon_{\rm BD}) + S_{\rm SM}",
        k_eff=2,
        k_eff_variant="k_eff=2 (free ell_0, eps_BD)",
        gates={
            "G1_single_action": 1.0,
            "G2_unitarity_to_MP": 0.5,
            "G3_classical_GR_SM": 1.0,
            "G4_CMB_inflation": 0.0,
            "G5_nonpert_continuum": 0.5,
            "G6_falsifiable_vs_Star": 0.5,
        },
        gate_notes={
            "G1_single_action": "Single action S_BD4(ell_0, eps_BD) + S_SM.",
            "G2_unitarity_to_MP": "Same partial unitarity status as A1; eps_BD softens variance of discrete d'Alembertian.",
            "G3_classical_GR_SM": "Recovers GR+SM as ell_0 -> 0 for ell_0 <= 1e-19 m.",
            "G4_CMB_inflation": "FAIL: Still lacks an inflationary scalar/slow-roll plateau.",
            "G5_nonpert_continuum": "eps_BD << 1 suppresses sprinkling fluctuations at the cost of intermediate nonlocality scale ell_k = ell_0 / eps_BD^(1/4).",
            "G6_falsifiable_vs_Star": "Predicts nonlocal scale ell_k = ell_0 eps_BD^(-1/4) potentially larger than ell_P.",
        },
        N_e=0.0,
        pred_ns=1.0,
        pred_r=0.0,
        fits_As=False,
        chi2_gw=0.0,
        chi2_eotwash=0.0,
        chi2_As_penalty=25.0,
        extra_params=[P_EPS_BD],
        verdict="FAIL (3.5/6.0 — fails G4 inflation + pays extra k=2 penalty)",
    ),
    ModelSpec(
        id="B1_BD4_HIGGS_MIN",
        name="Cand B (min): BD4 + Non-Minimal Higgs (eps_BD fixed)",
        action_latex=r"S = S_{\rm BD4}(\ell_0) + S_{\rm SM}(\xi H^\dagger H R)",
        k_eff=2,
        k_eff_variant="k_eff=2 (ell_0, xi; eps_BD fixed)",
        gates={
            "G1_single_action": 1.0,
            "G2_unitarity_to_MP": 0.5,
            "G3_classical_GR_SM": 1.0,
            "G4_CMB_inflation": 1.0,
            "G5_nonpert_continuum": 0.5,
            "G6_falsifiable_vs_Star": 0.5,
        },
        gate_notes={
            "G1_single_action": "Single action unifying causal-set gravity with SM Higgs via xi H^dagger H R (no separate R^2 or SJ/EP sectors).",
            "G2_unitarity_to_MP": "PARTIAL: Standard Higgs inflation loses tree-level unitarity at Lambda_U ~ M_P/xi ~ 1.4e14 GeV << M_P unless UV-completed (e.g. by R^2 scalaron or ell_0^-1 < Lambda_U).",
            "G3_classical_GR_SM": "Exact GR+SM at low energies; Higgs-induced shift negligible at solar-system / Eot-Wash scales.",
            "G4_CMB_inflation": "PASS: Einstein-frame Higgs plateau matches Starobinsky (n_s ~ 0.9636-0.9667, r ~ 0.0033-0.0040); A_s fixes xi ~ 1.7e4 * sqrt(lambda_H/0.13).",
            "G5_nonpert_continuum": "Inherits causal-set mean continuum limit + Higgs RG metastability/running caveat near inflation scale.",
            "G6_falsifiable_vs_Star": "PARTIAL: Slightly different reheating temperature T_reh -> small Delta N_e shift in (n_s, r) vs Starobinsky + possible nonlocal ell_0 effect.",
        },
        N_e=55.0,
        pred_ns=NS_STAR_55,
        pred_r=R_STAR_55,
        fits_As=True,
        chi2_gw=0.0,
        chi2_eotwash=0.0,
        chi2_As_penalty=0.0,
        extra_params=[P_ELL0],  # Relative to Starobinsky (xi replaces M -> 1 extra param ell_0)
        verdict="PARTIAL (4.5/6.0 — matches Starobinsky physics but fails parsimony & Lambda_U < M_P)",
    ),
    ModelSpec(
        id="B2_BD4_HIGGS_FULL",
        name="Cand B (full): BD4 + Non-Minimal Higgs (ell_0, eps_BD, xi)",
        action_latex=r"S = S_{\rm BD4}(\ell_0, \varepsilon_{\rm BD}) + S_{\rm SM}(\xi H^\dagger H R)",
        k_eff=3,
        k_eff_variant="k_eff=3 (ell_0, eps_BD, xi)",
        gates={
            "G1_single_action": 1.0,
            "G2_unitarity_to_MP": 0.5,
            "G3_classical_GR_SM": 1.0,
            "G4_CMB_inflation": 1.0,
            "G5_nonpert_continuum": 0.5,
            "G6_falsifiable_vs_Star": 0.5,
        },
        gate_notes={
            "G1_single_action": "Single action; drops SJ and Everpresent Lambda completely.",
            "G2_unitarity_to_MP": "PARTIAL: Lambda_U ~ M_P/xi ~ 1.4e14 GeV < M_P (unless ell_k^-1 cuts off strong coupling).",
            "G3_classical_GR_SM": "Exact GR+SM at low energies.",
            "G4_CMB_inflation": "PASS: Identical plateau to Starobinsky at leading order; A_s fixes xi.",
            "G5_nonpert_continuum": "Mean continuum limit + Higgs RG running caveat.",
            "G6_falsifiable_vs_Star": "PARTIAL: Reheating-driven Delta N_e shift and ell_k = ell_0 eps_BD^(-1/4) dispersion.",
        },
        N_e=55.0,
        pred_ns=NS_STAR_55,
        pred_r=R_STAR_55,
        fits_As=True,
        chi2_gw=0.0,
        chi2_eotwash=0.0,
        chi2_As_penalty=0.0,
        extra_params=[P_ELL0, P_EPS_BD],
        verdict="PARTIAL (4.5/6.0 — k_eff=3 exceeds parsimony target vs Starobinsky)",
    ),
    ModelSpec(
        id="C1_LW_FAKEON_MIN",
        name="Cand C (min): Non-Local Lee-Wick / Fakeon (alpha_R fixed by A_s)",
        action_latex=r"S = \int\sqrt{-g}\left[\frac{M_P^2}{2}R + \alpha_R R F_R(\Box/M_{\rm LW}^2)R + \alpha_C C F_C(\Box/M_{\rm LW}^2)C\right]",
        k_eff=2,
        k_eff_variant="k_eff=2 (M_LW, alpha_C; alpha_R fixed by A_s, fixed form factors)",
        gates={
            "G1_single_action": 1.0,
            "G2_unitarity_to_MP": 1.0,
            "G3_classical_GR_SM": 1.0,
            "G4_CMB_inflation": 1.0,
            "G5_nonpert_continuum": 0.5,
            "G6_falsifiable_vs_Star": 1.0,
        },
        gate_notes={
            "G1_single_action": "Strictly single covariant continuum action (no causal-set bridge, no auxiliary fields).",
            "G2_unitarity_to_MP": "PASS (perturbative): Fakeon / Anselmi-Piva or Lee-Wick prescription removes physical spin-2 ghost pole while preserving optical theorem & super-renormalizability up to M_P.",
            "G3_classical_GR_SM": "Exact GR+SM for E << M_LW; satisfies Eot-Wash (M_LW >> 3.8 meV) and GW170817 (c_T = c identically in low-E limit).",
            "G4_CMB_inflation": "PASS: Reduces to Starobinsky+Weyl inflation (Anselmi-Piva-Bianchi); n_s ~ 0.9636-0.9667, and Weyl-squared / Fakeon suppresses r smoothly below 0.004.",
            "G5_nonpert_continuum": "PARTIAL: Continuum theory by construction, but non-perturbative definition of Fakeon prescription & entire-function form factors F_R, F_C remains open.",
            "G6_falsifiable_vs_Star": "PASS: Sharp distinct predictions — modified r = r_Star / (1 + 2 M^2 / m_chi^2) via spin-2 Fakeon mass m_chi, plus non-Gaussianity/tensor-tilt shift.",
        },
        N_e=55.0,
        pred_ns=NS_STAR_55,
        # Representative spin-2 Fakeon suppression (m_chi ~ M -> r ~ r_Star / 3 ~ 0.0013)
        pred_r=R_STAR_55 / 3.0,
        fits_As=True,
        chi2_gw=0.0,
        chi2_eotwash=0.0,
        chi2_As_penalty=0.0,
        extra_params=[P_ALPHAC],  # Relative to Starobinsky (M_LW/alpha_R maps to M -> 1 extra param alpha_C)
        verdict="PASS-PHYSICS / PARTIAL-PARSIMONY (5.5/6.0 — strongest pruned candidate)",
    ),
    ModelSpec(
        id="C2_LW_FAKEON_FULL",
        name="Cand C (full): Non-Local Lee-Wick / Fakeon (alpha_R, alpha_C, M_LW)",
        action_latex=r"S = \int\sqrt{-g}\left[\frac{M_P^2}{2}R + \alpha_R R F_R(\Box/M_{\rm LW}^2)R + \alpha_C C F_C(\Box/M_{\rm LW}^2)C\right]",
        k_eff=3,
        k_eff_variant="k_eff=3 (alpha_R, alpha_C, M_LW free)",
        gates={
            "G1_single_action": 1.0,
            "G2_unitarity_to_MP": 1.0,
            "G3_classical_GR_SM": 1.0,
            "G4_CMB_inflation": 1.0,
            "G5_nonpert_continuum": 0.5,
            "G6_falsifiable_vs_Star": 1.0,
        },
        gate_notes={
            "G1_single_action": "Single covariant continuum action.",
            "G2_unitarity_to_MP": "PASS (perturbative): Fakeon / LW prescription preserves unitarity to M_P.",
            "G3_classical_GR_SM": "Exact GR+SM for E << M_LW.",
            "G4_CMB_inflation": "PASS: Matches Planck A_s, n_s, and suppresses r < r_Star.",
            "G5_nonpert_continuum": "PARTIAL: Non-perturbative prescription for Fakeon & choice of F_R, F_C open.",
            "G6_falsifiable_vs_Star": "PASS: Spin-2 Fakeon suppresses r & alters tensor tilt n_t / consistency relation r = -8 n_t.",
        },
        N_e=55.0,
        pred_ns=NS_STAR_55,
        pred_r=R_STAR_55 / 3.0,
        fits_As=True,
        chi2_gw=0.0,
        chi2_eotwash=0.0,
        chi2_As_penalty=0.0,
        extra_params=[P_ALPHAC, P_MLW],
        verdict="PASS-PHYSICS / FAIL-PARSIMONY (5.5/6.0 — k_eff=3 penalized by BIC/Occam)",
    ),
    ModelSpec(
        id="W28_PATCHWORK",
        name="W28 Composite Ref: BD4 + Higgs-R^2 + SJ + EP-Lambda",
        action_latex=r"S_{\rm BD4} + S_{\rm Higgs-R^2} + S_{\rm SJ} + S_{\Lambda(\rm EP)}",
        k_eff=6,
        k_eff_variant="k_eff=6 decoupled (W28-A10 indicted patchwork)",
        gates={
            "G1_single_action": 0.0,
            "G2_unitarity_to_MP": 0.5,
            "G3_classical_GR_SM": 0.5,
            "G4_CMB_inflation": 1.0,
            "G5_nonpert_continuum": 0.0,
            "G6_falsifiable_vs_Star": 0.5,
        },
        gate_notes={
            "G1_single_action": "FAIL: 4 decoupled sectors with ad-hoc bridges (indicted in W28-A10).",
            "G2_unitarity_to_MP": "PARTIAL: Mixed cutoffs across Higgs-R^2, BD4, and SJ.",
            "G3_classical_GR_SM": "PARTIAL: Pure Everpresent Lambda tension with late-time expansion/w(z) & killed in W28.",
            "G4_CMB_inflation": "PASS: Inherited from Higgs-R^2 sector.",
            "G5_nonpert_continuum": "FAIL: Global-cutoff SJ-HTN & FRG+BD4 hybrid killed in W28.",
            "G6_falsifiable_vs_Star": "PARTIAL: Everpresent Lambda fluctuations ruled out/severely constrained.",
        },
        N_e=55.0,
        pred_ns=NS_STAR_55,
        pred_r=R_STAR_55,
        fits_As=True,
        chi2_gw=0.0,
        chi2_eotwash=0.0,
        chi2_As_penalty=0.0,
        extra_params=[P_ELL0, P_EPS_BD, P_XI, P_SJ, P_EP_LAMBDA],
        verdict="FAIL (2.5/6.0 — W28 'New Patchwork' baseline to beat)",
    ),
]

def jeffreys_label(dlnB: float) -> str:
    """Jeffreys scale for ln(B_{M/Star}) relative to Starobinsky baseline."""
    if dlnB >= 5.0:
        return "Decisive FOR model"
    if dlnB >= 2.5:
        return "Strong FOR model"
    if dlnB >= 1.0:
        return "Moderate FOR model"
    if dlnB > -1.0:
        return "Inconclusive"
    if dlnB > -2.5:
        return "Moderate AGAINST (favors Starobinsky)"
    if dlnB > -5.0:
        return "Strong AGAINST (favors Starobinsky)"
    return "Decisive AGAINST (favors Starobinsky)"

def run_audit() -> Dict:
    # Effective dataset sizes N_obs for BIC sensitivity across combined
    # Planck + ACT DR6 + LIGO + Eot-Wash probes:
    #   N=6:    compressed summary observables (A_s, n_s^P, n_s^ACT, r, c_T, lambda_EW)
    #   N=20:   multi-probe binned summary
    #   N=100:  marginalized cosmological + GW likelihood effective points
    #   N=2500: full high-l CMB multipole scale (Planck + ACT DR6)
    N_SCENARIOS = [6, 20, 100, 2500]

    # Run model selection under two CMB n_s anchors:
    #   (1) Planck 2018: n_s = 0.9649 +/- 0.0042
    #   (2) ACT DR6 + Planck: n_s = 0.9740 +/- 0.0034
    results = {
        "metadata": {
            "track": "Wave 29 Track A9 (ICSF-HTN Minimal Single-Action Parameter-Reduction & Model-Selection Audit)",
            "date": "2026-12-22",
            "baseline_model": "GR + Starobinsky R^2 (k_eff = 1, N_e = 55)",
            "baseline_ns_Ne55": round(NS_STAR_55, 6),
            "baseline_r_Ne55": round(R_STAR_55, 6),
            "baseline_ns_Ne60": round(NS_STAR_60, 6),
            "baseline_r_Ne60": round(R_STAR_60, 6),
            "starobinsky_chi2_planck_ns_Ne55": round(chi2_gaussian(NS_STAR_55, *OBS["planck_ns"]), 4),
            "starobinsky_chi2_act_ns_Ne55": round(chi2_gaussian(NS_STAR_55, *OBS["act_dr6_ns"]), 4),
            "starobinsky_chi2_act_ns_Ne60": round(chi2_gaussian(NS_STAR_60, *OBS["act_dr6_ns"]), 4),
            "observations_used": OBS,
            "N_scenarios": N_SCENARIOS,
        },
        "models": [],
    }

    matrix_rows = []
    sel_rows = []

    for m in MODELS:
        total_score = sum(m.gates.values())
        non_circ_score = sum(v for k, v in m.gates.items() if k != "G6_falsifiable_vs_Star")
        dk = m.k_eff - 1  # relative to Starobinsky k_eff = 1

        dchi2_planck = m.delta_chi2_breakdown(NS_STAR_55, R_STAR_55, OBS["planck_ns"])
        dchi2_act = m.delta_chi2_breakdown(NS_STAR_55, R_STAR_55, OBS["act_dr6_ns"])
        occam_ln = m.occam_ln()

        # AIC / AICc / BIC / lnB relative to Starobinsky baseline
        aic_planck = dchi2_planck["dchi2_total"] + 2.0 * dk
        aic_act = dchi2_act["dchi2_total"] + 2.0 * dk

        bic_planck = {str(N): round(dchi2_planck["dchi2_total"] + dk * math.log(N), 3) for N in N_SCENARIOS}
        bic_act = {str(N): round(dchi2_act["dchi2_total"] + dk * math.log(N), 3) for N in N_SCENARIOS}

        lnB_planck = -0.5 * dchi2_planck["dchi2_total"] + occam_ln
        lnB_act = -0.5 * dchi2_act["dchi2_total"] + occam_ln

        entry = {
            "id": m.id,
            "name": m.name,
            "k_eff": m.k_eff,
            "delta_k": dk,
            "k_eff_variant": m.k_eff_variant,
            "gates": m.gates,
            "gate_labels": {k: SCORE_LABEL[v] for k, v in m.gates.items()},
            "gate_notes": m.gate_notes,
            "score_total_6": total_score,
            "score_non_circ_5": non_circ_score,
            "pred_ns": round(m.pred_ns, 6),
            "pred_r": round(m.pred_r, 6),
            "fits_As": m.fits_As,
            "dchi2_planck": dchi2_planck,
            "dchi2_act_dr6": dchi2_act,
            "dAIC_planck": round(aic_planck, 3),
            "dAIC_act_dr6": round(aic_act, 3),
            "dBIC_planck": bic_planck,
            "dBIC_act_dr6": bic_act,
            "occam_ln_factor": round(occam_ln, 3),
            "lnB_planck": round(lnB_planck, 3),
            "lnB_act_dr6": round(lnB_act, 3),
            "jeffreys_planck": jeffreys_label(lnB_planck),
            "jeffreys_act_dr6": jeffreys_label(lnB_act),
            "extra_params": [asdict(p) | {"occam_ln": round(p.occam_ln_factor, 3)} for p in m.extra_params],
            "verdict": m.verdict,
        }
        results["models"].append(entry)

        # CSV row for consistency matrix
        row_m = {"id": m.id, "name": m.name, "k_eff": m.k_eff, "score_total_6": total_score}
        for g in GATE_NAMES:
            row_m[g] = SCORE_LABEL[m.gates[g]]
        row_m["verdict"] = m.verdict
        matrix_rows.append(row_m)

        # CSV row for model selection
        sel_rows.append({
            "id": m.id,
            "k_eff": m.k_eff,
            "delta_k": dk,
            "dchi2_planck": dchi2_planck["dchi2_total"],
            "dchi2_act_dr6": dchi2_act["dchi2_total"],
            "dAIC_planck": round(aic_planck, 3),
            "dAIC_act_dr6": round(aic_act, 3),
            "dBIC_N6_planck": bic_planck["6"],
            "dBIC_N100_planck": bic_planck["100"],
            "dBIC_N2500_planck": bic_planck["2500"],
            "occam_ln": round(occam_ln, 3),
            "lnB_planck": round(lnB_planck, 3),
            "jeffreys_planck": jeffreys_label(lnB_planck),
        })

    # Write JSON
    json_path = OUT_DIR / "w29_a9_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Write consistency matrix CSV
    mat_path = OUT_DIR / "w29_a9_consistency_matrix.csv"
    with open(mat_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "name", "k_eff"] + GATE_NAMES + ["score_total_6", "verdict"])
        writer.writeheader()
        writer.writerows(matrix_rows)

    # Write model selection CSV
    sel_path = OUT_DIR / "w29_a9_model_selection.csv"
    with open(sel_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sel_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sel_rows)

    # Print dense summary to stdout
    print("=== W29-A9 MODEL SELECTION AUDIT (Baseline: GR + Starobinsky R^2, k_eff=1, N_e=55) ===")
    print(f"Starobinsky N_e=55: n_s={NS_STAR_55:.5f}, r={R_STAR_55:.5f} | chi2(Planck n_s)={results['metadata']['starobinsky_chi2_planck_ns_Ne55']:.3f}, chi2(ACT n_s)={results['metadata']['starobinsky_chi2_act_ns_Ne55']:.3f}")
    print(f"Starobinsky N_e=60: n_s={NS_STAR_60:.5f}, r={R_STAR_60:.5f} | chi2(ACT n_s)={results['metadata']['starobinsky_chi2_act_ns_Ne60']:.3f}")
    print("\n--- 6-Gate Consistency Matrix (PASS=1.0, PARTIAL=0.5, FAIL=0.0) ---")
    header = f"{'ID':<19} {'k':>2} {'G1':>7} {'G2':>7} {'G3':>7} {'G4':>7} {'G5':>7} {'G6':>7} {'Tot':>5}"
    print(header)
    for m in results["models"]:
        gl = m["gate_labels"]
        print(
            f"{m['id']:<19} {m['k_eff']:>2} "
            f"{gl['G1_single_action']:>7} {gl['G2_unitarity_to_MP']:>7} {gl['G3_classical_GR_SM']:>7} "
            f"{gl['G4_CMB_inflation']:>7} {gl['G5_nonpert_continuum']:>7} {gl['G6_falsifiable_vs_Star']:>7} "
            f"{m['score_total_6']:>4.1f}"
        )

    print("\n--- AIC / BIC / Occam Factor Relative to Starobinsky (Planck 2018 n_s + BK18 + GW170817 + Eot-Wash) ---")
    shead = f"{'ID':<19} {'dk':>2} {'dchi2':>7} {'dAIC':>7} {'dBIC(6)':>8} {'dBIC(20)':>9} {'dBIC(100)':>10} {'dBIC(2500)':>11} {'lnO':>8} {'lnB':>8}  Jeffreys"
    print(shead)
    for m in results["models"]:
        print(
            f"{m['id']:<19} {m['delta_k']:>2} {m['dchi2_planck']['dchi2_total']:>7.3f} "
            f"{m['dAIC_planck']:>7.3f} {m['dBIC_planck']['6']:>8.3f} {m['dBIC_planck']['20']:>9.3f} "
            f"{m['dBIC_planck']['100']:>10.3f} {m['dBIC_planck']['2500']:>11.3f} "
            f"{m['occam_ln_factor']:>8.3f} {m['lnB_planck']:>8.3f}  {m['jeffreys_planck']}"
        )

    print(f"\nSaved: {json_path}, {mat_path}, {sel_path}")
    return results


if __name__ == "__main__":
    run_audit()
