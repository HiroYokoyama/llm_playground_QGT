#!/usr/bin/env python3
"""
Wave 29 Track A10: Mandatory Adversarial First-Principles Referee Audit
for the ICSF-HTN Quantum Gravity Program (Date: 2026-12-22).

Produces:
  - audit_summary.json
  - falsifiability_matrix.csv
  - nonperturbative_scaling.csv
  - bd4_eft_audit.csv
"""

import csv
import json
import math
import os

OUT_DIR = "/working_dir/c_883f72f01cbc2590"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. FUNDAMENTAL ACTION & PATCHWORK AUDIT
# ---------------------------------------------------------------------------
def audit_patchwork():
    branches = [
        # (name, half, status_w29, coupling_to_other_half, notes)
        ("Bonanno-Reuter BH interior", "ICSF/FRG", "DEAD_W28", False,
         "Destroyed 7.5e12x outside Planck core by R^2 + SM trace anomaly Kasner-scalar singularity"),
        ("Covariant BH echoes", "ICSF/HTN", "DEAD_W28", False,
         "Reflectivity |R| <= 1e-80; no first-principles reflective wall"),
        ("Global-cutoff 4D SJ-HTN", "HTN", "DEAD_W28", False,
         "Breaks SSA up to -23.35; untruncated fails MMI & area law"),
        ("Pure Everpresent Lambda", "ICSF", "DEAD_W28", False,
         "Excluded at >380 sigma by CMB"),
        ("Causal-set swerves", "ICSF", "DEAD_W28", False,
         "Signal 10^-31 to 10^-98, unobservable"),
        ("BD4 tensor tilt", "ICSF", "DEAD_W28", False,
         "Delta n_T = 2.2e-14, 12+ orders below LiteBIRD/CMB-S4"),
        ("FRG+BD4 hybrid", "ICSF/FRG", "DEAD_W28", False,
         "-11% to -50% loop double-counting"),
        ("Local R_loc^2 2D-order 2nd-order criticality", "ICSF", "DEAD_W28", False,
         "Jumps to Gaussian crossover; no interacting UV fixed point"),
        # Surviving / candidate pillars entering W29
        ("Branch I: Pure Causal-Set BD4 EFT (F_4(z))", "ICSF", "SURVIVING_WITH_DEFECTS", False,
         "Log cut c_{2,log}=-sqrt(6)/(2*pi), 1 LW pole pair M_LW=5.05224/ell_s, Re(R_n)=-0.895<0"),
        ("Higgs-R^2 mixed inflation", "Standard_EFT", "SURVIVING_WITH_TENSIONS", False,
         "k_eff=2; fails raw SM EW vacuum stability (m_t=172.69+/-0.30 GeV); -2.92 sigma P-ACT-LB; |Delta r|=0.00053"),
        ("Sorkin-Yazdi local UV regulator for 4D SJ", "HTN_CANDIDATE", "UNPROVEN_CANDIDATE", False,
         "Candidate regulator only; no proven SSA/MMI/area-law restoration in 4D interacting theory"),
        ("Exact Kerr SN barrier (|T_BH|=0.7093)", "GR_KERR", "MATHEMATICALLY_CLEAN_ORPHAN", False,
         "Clean GR scattering calculation; physically orphaned without reflective wall"),
    ]

    total = len(branches)
    dead = sum(1 for b in branches if b[2] == "DEAD_W28")
    surviving = total - dead

    icsf_total = sum(1 for b in branches if "ICSF" in b[1])
    icsf_dead = sum(1 for b in branches if "ICSF" in b[1] and b[2] == "DEAD_W28")
    htn_total = sum(1 for b in branches if "HTN" in b[1])
    htn_dead = sum(1 for b in branches if "HTN" in b[1] and b[2] == "DEAD_W28")

    # Cross-half verified bridges (ICSF <-> HTN)
    verified_icsf_htn_bridges = sum(1 for b in branches if b[3] and b[2] != "DEAD_W28")

    # Original pillars vs surviving genuine quantum-gravity pillars
    # Note: Higgs-R^2 is generic classical/EFT inflation; Kerr SN barrier is classical GR.
    genuinely_qg_surviving = [b[0] for b in branches if b[2] in ("SURVIVING_WITH_DEFECTS", "UNPROVEN_CANDIDATE")]

    # Patchwork coupling matrix (4 surviving pillars)
    # Nodes: [BD4_EFT, Higgs_R2, SY_SJ, Kerr_SN]
    # Value 1 = rigorous derivation from same action, 0 = decoupled/patchwork
    coupling_matrix = {
        "nodes": ["BD4_EFT", "Higgs_R2", "Sorkin_Yazdi_SJ", "Kerr_SN"],
        "edges": [
            [1, 0, 0, 0],  # BD4_EFT derives neither Higgs-R2 nor SY-SJ nor Kerr wall
            [0, 1, 0, 0],  # Higgs-R2 is generic EFT, not derived from BD4
            [0, 0, 1, 0],  # SY-SJ has no derivation of BD4 F_4(z) or Higgs-R2
            [0, 0, 0, 1],  # Kerr SN barrier is pure classical GR
        ],
        "off_diagonal_sum": 0,
        "connected_components": 4,
    }

    return {
        "total_branches_audited": total,
        "dead_branches_w28": dead,
        "surviving_or_candidate_pillars": surviving,
        "overall_attrition_rate_pct": round(100.0 * dead / total, 2),
        "icsf_branches_dead": f"{icsf_dead}/{icsf_total}",
        "htn_branches_dead": f"{htn_dead}/{htn_total}",
        "verified_icsf_htn_bridges": verified_icsf_htn_bridges,
        "genuinely_qg_surviving": genuinely_qg_surviving,
        "decoupled_classical_or_generic_eft_pillars": [
            "Higgs-R^2 mixed inflation",
            "Exact Kerr SN barrier (|T_BH|=0.7093)",
        ],
        "coupling_matrix": coupling_matrix,
        "branches": [
            {"name": b[0], "sector": b[1], "status": b[2], "icsf_htn_bridge": b[3], "notes": b[4]}
            for b in branches
        ],
    }


# ---------------------------------------------------------------------------
# 2. NON-PERTURBATIVE & CONTINUUM-LIMIT BREAKDOWN AUDIT
# ---------------------------------------------------------------------------
def audit_nonperturbative():
    """
    Compare Kleitman-Rothschild (KR) entropic dominance against BD4 action scaling,
    and quantify the Lorentzian sign problem in 4D causal-set path integrals.

    Key exact theorem (Kleitman & Rothschild 1975):
      ln_2 |P_N| = N^2 / 4 + 3N/2 + O(ln N)
      => ln |P_N| = (ln 2 / 4) * N^2 + O(N)
    BD4 action scaling (4D Benincasa-Dowker):
      - Manifold-like (fixed macroscopic curvature R ~ V^{-1/2}):
            |S_BD4| ~ c_man * N^{1/2}
      - Maximally fluctuating / KR 3-layer poset upper bound on order-interval count:
            |S_BD4| <= c_max * N   (typical cancellation gives O(N^{3/2}) worst-case uncancelled,
                                    or O(N) with layer symmetry; we tabulate BOTH N^{1/2}, N, and N^{3/2}!)
    """
    rows = []
    ln2 = math.log(2.0)
    for N in [100, 1000, 10_000, 100_000, 1_000_000]:
        # Leading KR entropy ln|P_KR(N)|
        S_KR = (ln2 / 4.0) * (N ** 2)
        # Config space log size (labeled posets <= 2^{N(N-1)/2})
        ln_poset_space = ln2 * N * (N - 1) / 2.0
        # BD4 action magnitudes (setting dimensionless prefactors O(1))
        S_bd_manifold = N ** 0.5
        S_bd_linear = float(N)
        S_bd_worst = N ** 1.5
        # Critical inverse coupling beta_c = S_KR / |S_BD| needed for action to compete with entropy
        beta_c_manifold = S_KR / S_bd_manifold
        beta_c_linear = S_KR / S_bd_linear
        beta_c_worst = S_KR / S_bd_worst
        # Typical Lorentzian average phase suppression in naive MC reweighting:
        #   |<e^{i S}>| ~ exp(-Delta F) where Delta F ~ S_KR (assuming random phases over KR ensemble)
        log10_sign_suppression = -S_KR / math.log(10.0)
        rows.append({
            "N": N,
            "S_KR_nats": S_KR,
            "log10_KR_states": S_KR / math.log(10.0),
            "ln_total_labeled_poset_bound": ln_poset_space,
            "S_BD4_manifold_N_0p5": S_bd_manifold,
            "S_BD4_linear_N": S_bd_linear,
            "S_BD4_worst_N_1p5": S_bd_worst,
            "beta_c_manifold": beta_c_manifold,
            "beta_c_linear": beta_c_linear,
            "beta_c_worst": beta_c_worst,
            "log10_phase_suppression_naive_MC": log10_sign_suppression,
        })

    csv_path = os.path.join(OUT_DIR, "nonperturbative_scaling.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Check exact threshold for N=1000
    r1k = rows[1]
    return {
        "kr_leading_formula": "ln|P_KR(N)| = (ln(2)/4) * N^2 + O(N)",
        "kr_coefficient_nats": round(ln2 / 4.0, 6),
        "N_1000_summary": r1k,
        "entropy_beats_action_for_all_fixed_beta": True,
        "scaling_law_beta_c_manifold": "beta_c ~ (ln(2)/4) * N^{3/2} -> infinity as N -> infinity",
        "scaling_law_beta_c_worst_N32": "beta_c ~ (ln(2)/4) * N^{1/2} -> infinity as N -> infinity",
        "lorentzian_sign_problem_at_N_100": f"10^{rows[0]['log10_phase_suppression_naive_MC']:.2f}",
        "lorentzian_sign_problem_at_N_1000": f"10^{rows[1]['log10_phase_suppression_naive_MC']:.2f}",
        "local_R2_2D_failure_mechanism": (
            "In W28-A1, adding local R_loc^2 in 2D orders eliminates the sought-after 2nd-order "
            "interacting critical point and collapses the flow to a Gaussian crossover (trivial/free UV limit), "
            "leaving zero non-perturbative continuum limit even in the 2D toy sector."
        ),
        "csv_path": csv_path,
    }


# ---------------------------------------------------------------------------
# 3. CLASSICAL GR + STANDARD MODEL LIMIT & BD4 EFT AUDIT
# ---------------------------------------------------------------------------
def audit_bd4_eft_and_sm():
    """
    Quantitative audit of the surviving Branch I BD4 EFT form factor F_4(z):
      - c_{2,log} = -sqrt(6) / (2*pi)
      - 1 Lee-Wick complex pole pair at M_LW = 5.05224 / ell_s
      - Re(R_n) = -0.895 < 0 (wrong-sign / ghost-like real residue)
    Plus Lorentzian link divergence in 4D Minkowski space.
    """
    c2_log = -math.sqrt(6.0) / (2.0 * math.pi)
    M_LW_ell = 5.05224
    Re_Rn = -0.895

    # Compare log-nonlocal term c_{2,log} * (k*ell_s)^4 * ln(k*ell_s) vs EH term (k*ell_s)^2
    # Ratio = |c_{2,log}| * x^2 * |ln(x)| where x = k * ell_s
    scan_x = [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, M_LW_ell, 10.0]
    eft_rows = []
    for x in scan_x:
        eh = x ** 2
        log_term = c2_log * (x ** 4) * math.log(x) if x > 0 else 0.0
        ratio = abs(log_term) / eh if eh > 0 else 0.0
        # Exact Kallen-Lehmann / tree-level propagator modification proxy:
        #   D(k^2) ~ 1/k^2 + Re(R_n) / (k^2 + M_LW^2)  (Euclidean, showing wrong-sign shift)
        # Note: at k >> M_LW, residue sum (1 + Re(R_n)) = 0.105 (89.5% cancellation!)
        D_eucl_ratio = 1.0 + Re_Rn * (x ** 2) / (x ** 2 + M_LW_ell ** 2)
        eft_rows.append({
            "k_ell_s": x,
            "EH_term_x2": eh,
            "log_term_c2log_x4_lnx": log_term,
            "abs_ratio_log_to_EH": ratio,
            "effective_uv_damping_proxy_1_plus_ReRn_x2_over_x2_plus_M2": D_eucl_ratio,
        })

    # Find exact breakdown scale x_break where |c_{2,log}| * x^2 * ln(x) = 1 (for x > 1)
    lo, hi = 1.0001, 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = abs(c2_log) * (mid ** 2) * math.log(mid)
        if val < 1.0:
            lo = mid
        else:
            hi = mid
    x_break = 0.5 * (lo + hi)

    # Also find 10% EFT correction threshold (|c_{2,log}| * x^2 * |ln(x)| = 0.1)
    # Check both x < 1 (IR log enhancement peak!) and x > 1
    # Peak of x^2 * |ln(x)| for x in (0, 1) is at x = e^{-1/2} = 0.60653
    x_ir_peak = math.exp(-0.5)
    ratio_ir_peak = abs(c2_log) * (x_ir_peak ** 2) * abs(math.log(x_ir_peak))

    lo_10, hi_10 = 1.0001, 3.0
    for _ in range(100):
        mid = 0.5 * (lo_10 + hi_10)
        val = abs(c2_log) * (mid ** 2) * math.log(mid)
        if val < 0.1:
            lo_10 = mid
        else:
            hi_10 = mid
    x_10pct = 0.5 * (lo_10 + hi_10)

    # Numerical check of 4D Minkowski nearest-neighbor link divergence
    # Expected number of links from origin to past lightcone up to proper time / coord time T:
    #   <N_links(T)> = rho * int_{t=0}^T dt int_{r=0}^t 4*pi*r^2 dr * exp(-rho * V_4(tau))
    # where V_4(tau) = (pi/24) * tau^4 and tau = sqrt(t^2 - r^2).
    # In dimensionless units (rho = 1): change variables to tau in (0, T) and rapidity eta in (0, eta_max(tau))
    # d^4x = 4*pi * tau^3 * sinh^2(eta) dtau d(eta), with cosh(eta) <= T / tau.
    # This integral diverges as T^2 (specifically: ~ int_0^T tau^3 e^{-(pi/24)tau^4} (T/tau)^2 dtau ~ const * T^2)!
    def expected_links_4d(T):
        # Simpson integration over tau in (0, T) using analytical integral of sinh^2(eta)
        # int_0^E sinh^2(eta) d(eta) = (sinh(2E) - 2E)/4
        n_steps = 2000
        dtau = T / n_steps
        total = 0.0
        for i in range(1, n_steps):
            tau = i * dtau
            ratio_t = T / tau
            if ratio_t <= 1.0:
                continue
            E = math.acosh(ratio_t)
            # Avoid overflow in sinh(2E) using exact algebraic identity:
            # sinh(2E) = 2*sinh(E)*cosh(E) = 2*sqrt(ratio_t^2 - 1)*ratio_t
            int_sinh2 = 0.25 * (2.0 * ratio_t * math.sqrt(ratio_t ** 2 - 1.0) - 2.0 * E)
            integrand = 4.0 * math.pi * (tau ** 3) * math.exp(-(math.pi / 24.0) * (tau ** 4)) * int_sinh2
            w = 4.0 if (i % 2 == 1) else 2.0
            total += w * integrand
        return (dtau / 3.0) * total

    link_counts = {f"T={T}": round(expected_links_4d(T), 2) for T in [1.0, 5.0, 10.0, 50.0, 100.0]}

    # Check scaling exponent of <N_links(T)> between T=50 and T=100
    n50 = expected_links_4d(50.0)
    n100 = expected_links_4d(100.0)
    link_scaling_exp = math.log(n100 / n50) / math.log(2.0)

    # Analytical asymptotic coefficient:
    # 4*pi * (1/2) * T^2 * int_0^inf tau * exp(-(pi/24)*tau^4) dtau
    # Let u = (pi/24)*tau^4 => tau^2 = sqrt(24/pi) u^{1/2}, tau dtau = (1/4) sqrt(24/pi) u^{-1/2} du
    # int_0^inf tau e^{-a tau^4} dtau = (1/(4 sqrt(a))) Gamma(1/2) = sqrt(pi)/(4 sqrt(pi/24)) = sqrt(24)/4 = sqrt(6)/2
    # So <N_links(T)> ~ pi * sqrt(6) * T^2 !
    asymp_coeff = math.pi * math.sqrt(6.0)
    n100_asymp = asymp_coeff * (100.0 ** 2)

    csv_path = os.path.join(OUT_DIR, "bd4_eft_audit.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(eft_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eft_rows)

    return {
        "c2_log_exact": c2_log,
        "M_LW_ell_s": M_LW_ell,
        "Re_Rn": Re_Rn,
        "eft_10pct_correction_scale_k_ell_s": round(x_10pct, 4),
        "eft_O1_breakdown_scale_k_ell_s": round(x_break, 4),
        "ratio_x_break_to_M_LW": round(x_break / M_LW_ell, 4),
        "ir_sub_planck_log_bump_peak_x": round(x_ir_peak, 5),
        "ir_sub_planck_log_bump_ratio_to_EH": round(ratio_ir_peak, 5),
        "high_k_uv_residue_sum_1_plus_ReRn": round(1.0 + Re_Rn, 4),
        "kallen_lehmann_positivity_violated": Re_Rn < 0,
        "microcausality_note": (
            f"Log branch cut c_{{2,log}} = {c2_log:.6f} reaches |O(1)| of the EH term at "
            f"k*ell_s = {x_break:.4f}, which is {x_break/M_LW_ell:.2f}x BELOW the Lee-Wick pole "
            f"M_LW*ell_s = {M_LW_ell}. Thus the Lee-Wick pole sits strictly outside the perturbative "
            "EFT radius of convergence, AND its negative real residue Re(R_n) = -0.895 violates "
            "Kallen-Lehmann spectral positivity and produces Lee-Wick acausality of order ell_s."
        ),
        "minkowski_4d_link_divergence": {
            "counts_rho_eq_1": link_counts,
            "measured_scaling_exponent_50_to_100": round(link_scaling_exp, 4),
            "exact_asymptotic_formula": "<N_links(T)> ~ pi * sqrt(6) * (rho^{1/2} * T)^2 -> infinity",
            "asymp_coeff_pi_sqrt6": round(asymp_coeff, 4),
            "asymp_prediction_at_T100": round(n100_asymp, 2),
        },
        "sm_discretization_obstructions": [
            "Infinite Lorentzian link degree (<N_links> ~ pi*sqrt(6)*T^2) destroys local finite-stencil gauge/fermion discretizations.",
            "No proven non-Abelian Yang-Mills lattice-style gauge invariance preserving Lorentz invariance on a random Poisson poset.",
            "No proven chiral fermion construction (SM Weyl fermions with exact SU(2)_L x U(1)_Y anomaly cancellation) free of doubling/non-locality on 4D causal sets.",
            "Higgs-R^2 fails raw SM EW vacuum stability at m_t = 172.69 +/- 0.30 GeV unless BSM stabilizing fields are bolted on.",
        ],
        "csv_path": csv_path,
    }


# ---------------------------------------------------------------------------
# 4. FALSIFIABLE UNIQUE PREDICTIONS AUDIT (2026-2045)
# ---------------------------------------------------------------------------
def audit_falsifiability():
    """
    Exact numerical comparison of every surviving/pruned ICSF-HTN signal
    against 2026-2045 experimental sensitivities.
    """
    M_P_GeV = 2.435e18  # reduced Planck mass
    M_LW_ell = 5.05224
    M_LW_GeV_planck = M_LW_ell * M_P_GeV
    FCC_hh_reach_GeV = 1.0e5  # 100 TeV CoM (optimistic direct reach)
    FCC_hh_EFT_reach_GeV = 1.0e5  # ~100 TeV

    # Higgs-R^2 vs pure R^2
    delta_r_higgs_r2 = 0.00053
    sigma_r_litebird = 0.001
    sigma_r_cmbs4 = 0.0005
    p_act_lb_tension_sigma = -2.92

    # BD4 tensor tilt
    delta_nT_bd4 = 2.2e-14
    sigma_nT_litebird = 0.05

    # Kerr echoes (W28 |R| <= 1e-80, |T_BH| = 0.7093)
    R_echo = 1e-80
    T_BH = 0.7093
    echo_amp_ratio = R_echo * (T_BH ** 2)
    snr_et_ce_peak = 1000.0
    echo_snr = snr_et_ce_peak * echo_amp_ratio

    # Sorkin-Yazdi SJ UV regulator suppression for LHC (14 TeV) & Hubble (1e-42 GeV)
    k_lhc_over_MP = 1.4e4 / M_P_GeV
    k_hubble_over_MP = 1.5e-42 / M_P_GeV

    observables = [
        {
            "pillar": "BD4 Lee-Wick pole (ell_s = ell_P)",
            "observable": "Direct pole / resonance mass M_LW",
            "predicted_value": f"{M_LW_GeV_planck:.3e} GeV",
            "experiment_2026_2045": "FCC-hh (100 TeV)",
            "exp_sensitivity": "1.0e5 GeV",
            "ratio_signal_to_threshold": f"{FCC_hh_reach_GeV / M_LW_GeV_planck:.2e}",
            "log10_gap_orders": round(math.log10(M_LW_GeV_planck / FCC_hh_reach_GeV), 2),
            "distinguishes_from_GR_plus_EFT": "NO",
        },
        {
            "pillar": "BD4 c_{2,log} non-locality (ell_s = ell_P)",
            "observable": "Dimension-6/8 curvature correction at LHC/FCC",
            "predicted_value": f"~{(1.0e5 / M_P_GeV)**2:.2e}",
            "experiment_2026_2045": "FCC-hh / GW170817-like",
            "exp_sensitivity": "1e-15 (|c_GW-1|)",
            "ratio_signal_to_threshold": f"{((1.0e5 / M_P_GeV)**2) / 1e-15:.2e}",
            "log10_gap_orders": round(math.log10(1e-15 / ((1.0e5 / M_P_GeV)**2)), 2),
            "distinguishes_from_GR_plus_EFT": "NO",
        },
        {
            "pillar": "BD4 tensor tilt (pruned W28)",
            "observable": "Delta n_T",
            "predicted_value": f"{delta_nT_bd4:.1e}",
            "experiment_2026_2045": "LiteBIRD / CMB-S4",
            "exp_sensitivity": f"{sigma_nT_litebird:.2f}",
            "ratio_signal_to_threshold": f"{delta_nT_bd4 / sigma_nT_litebird:.2e}",
            "log10_gap_orders": round(math.log10(sigma_nT_litebird / delta_nT_bd4), 2),
            "distinguishes_from_GR_plus_EFT": "NO",
        },
        {
            "pillar": "Higgs-R^2 mixed inflation vs pure R^2",
            "observable": "|Delta r|",
            "predicted_value": f"{delta_r_higgs_r2:.5f}",
            "experiment_2026_2045": "LiteBIRD (sigma_r~0.001)",
            "exp_sensitivity": f"{sigma_r_litebird:.4f}",
            "ratio_signal_to_threshold": f"{delta_r_higgs_r2 / sigma_r_litebird:.2f} sigma",
            "log10_gap_orders": 0.28,
            "distinguishes_from_GR_plus_EFT": "NO (generic Higgs-R^2 EFT, indistinguishable from Starobinsky at 0.53 sigma)",
        },
        {
            "pillar": "Higgs-R^2 mixed inflation vs pure R^2",
            "observable": "|Delta r|",
            "predicted_value": f"{delta_r_higgs_r2:.5f}",
            "experiment_2026_2045": "CMB-S4 (sigma_r~0.0005)",
            "exp_sensitivity": f"{sigma_r_cmbs4:.4f}",
            "ratio_signal_to_threshold": f"{delta_r_higgs_r2 / sigma_r_cmbs4:.2f} sigma",
            "log10_gap_orders": -0.03,
            "distinguishes_from_GR_plus_EFT": "NO (1.06 sigma, and NOT unique to causal sets)",
        },
        {
            "pillar": "Sorkin-Yazdi 4D SJ UV regulator",
            "observable": "UV-cutoff shift (k/M_P)^2 at LHC",
            "predicted_value": f"~{k_lhc_over_MP**2:.2e}",
            "experiment_2026_2045": "HL-LHC / FCC-hh",
            "exp_sensitivity": "1e-4",
            "ratio_signal_to_threshold": f"{(k_lhc_over_MP**2) / 1e-4:.2e}",
            "log10_gap_orders": round(math.log10(1e-4 / (k_lhc_over_MP**2)), 2),
            "distinguishes_from_GR_plus_EFT": "NO",
        },
        {
            "pillar": "Sorkin-Yazdi 4D SJ UV regulator",
            "observable": "UV-cutoff shift (k/M_P)^2 at Hubble",
            "predicted_value": f"~{k_hubble_over_MP**2:.2e}",
            "experiment_2026_2045": "CMB / LSS surveys",
            "exp_sensitivity": "1e-3",
            "ratio_signal_to_threshold": f"{(k_hubble_over_MP**2) / 1e-3:.2e}",
            "log10_gap_orders": round(math.log10(1e-3 / (k_hubble_over_MP**2)), 2),
            "distinguishes_from_GR_plus_EFT": "NO",
        },
        {
            "pillar": "Kerr SN barrier + covariant echoes",
            "observable": "First GW echo SNR = SNR_peak * |R| * |T_BH|^2",
            "predicted_value": f"<= {echo_snr:.2e}",
            "experiment_2026_2045": "ET / CE / LISA (SNR_peak~1000)",
            "exp_sensitivity": "SNR ~ 8",
            "ratio_signal_to_threshold": f"{echo_snr / 8.0:.2e}",
            "log10_gap_orders": round(math.log10(8.0 / echo_snr), 2),
            "distinguishes_from_GR_plus_EFT": "NO",
        },
    ]

    csv_path = os.path.join(OUT_DIR, "falsifiability_matrix.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(observables[0].keys()))
        writer.writeheader()
        writer.writerows(observables)

    return {
        "unique_falsifiable_predictions_2026_2045": 0,
        "p_act_lb_tension_sigma": p_act_lb_tension_sigma,
        "higgs_r2_vs_starobinsky_litebird_sigma": round(delta_r_higgs_r2 / sigma_r_litebird, 2),
        "higgs_r2_vs_starobinsky_cmbs4_sigma": round(delta_r_higgs_r2 / sigma_r_cmbs4, 2),
        "kerr_echo_snr_upper_bound": echo_snr,
        "observables": observables,
        "csv_path": csv_path,
    }


def main():
    p1 = audit_patchwork()
    p2 = audit_nonperturbative()
    p3 = audit_bd4_eft_and_sm()
    p4 = audit_falsifiability()

    # Brutal PASS-1..PASS-4 scorecard
    scorecard = {
        "PASS-1_Fundamental_Action_and_Unification": "FAIL",
        "PASS-2_NonPerturbative_Continuum_Limit": "FAIL",
        "PASS-3_Classical_GR_and_SM_Limit": "PARTIAL/FAIL (GR IR ok; BD4 EFT breaks at 1.98/ell_s < M_LW; SM chiral/gauge unproven; raw Higgs EW unstable)",
        "PASS-4_Falsifiable_Unique_Predictions_2026_2045": "FAIL",
        "OVERALL_VERDICT": "FAIL (composite ICSF-HTN label falsified/decoupled; only isolated BD4 EFT study remains viable)",
    }

    summary = {
        "track": "Wave 29 Track A10 - Mandatory Adversarial First-Principles Referee",
        "date": "2026-12-22",
        "scorecard": scorecard,
        "audit_1_patchwork": p1,
        "audit_2_nonperturbative": p2,
        "audit_3_bd4_eft_and_sm": p3,
        "audit_4_falsifiability": p4,
    }

    json_path = os.path.join(OUT_DIR, "audit_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "status": "OK",
        "json_path": json_path,
        "scorecard": scorecard,
        "attrition_pct": p1["overall_attrition_rate_pct"],
        "verified_bridges": p1["verified_icsf_htn_bridges"],
        "x_10pct": p3["eft_10pct_correction_scale_k_ell_s"],
        "x_break": p3["eft_O1_breakdown_scale_k_ell_s"],
        "ratio_x_break_to_M_LW": p3["ratio_x_break_to_M_LW"],
        "link_scaling_exp": p3["minkowski_4d_link_divergence"]["measured_scaling_exponent_50_to_100"],
        "unique_predictions": p4["unique_falsifiable_predictions_2026_2045"],
        "echo_snr_ub": f"{p4['kerr_echo_snr_upper_bound']:.2e}",
    }, indent=2))


if __name__ == "__main__":
    main()
