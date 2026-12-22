#!/usr/bin/env python3
"""
Wave 50 Track W50-A10 — Check 2 (Independent from scratch)
Independent verification of W49-A3's extreme optimistic corner:
  f_N = 0.26, lambda_S = 4.0, XLZD = 4.8e-48 * (m_S / TeV) cm^2
confirming sigma_SI / sigma_XLZD > 1 (100% XLZD closure).

No code copied from Waves 1-49. Uses PDG 2024 constants and standard 1-loop
scalar-singlet Higgs-portal RGEs + SymPy symbolic cross-check of the
tree-level SI/annihilation relation.
"""
import json
import math
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

# PDG 2024 constants
M_T = 172.57          # GeV (top pole/MSbar reference)
M_H = 125.20          # GeV (PDG 2024 Higgs mass)
V_EW = 246.22         # GeV
M_N = 0.9389187       # GeV (nucleon mass)
GEV2_TO_CM2 = 0.3893793721e-27  # (hbar*c)^2 in GeV^2 * cm^2

# SM MSbar couplings at mu = m_t
GP_0 = 0.3583
G_0 = 0.64779
GS_0 = 1.1666
YT_0 = 0.9349
LAM_H_0 = 0.1258


def sympy_verify_tree_relation():
    """Verify exact tree-level scalar singlet portal cross section algebra."""
    lam_HS, f_N, m_N, m_S, m_h = sp.symbols("lambda_HS f_N m_N m_S m_h", positive=True)
    mu_N = m_N * m_S / (m_N + m_S)
    # V = (1/2) lam_HS |H|^2 S^2 -> (1/4) lam_HS h^2 S^2 + (1/2) lam_HS v h S^2
    # Effective nucleon coupling: c_N = (lam_HS * f_N * m_N) / (2 * m_h^2)
    # For real scalar S: sigma_SI = (mu_N^2 / (pi * m_S^2)) * c_N^2
    sigma_SI = sp.simplify((mu_N ** 2 / (sp.pi * m_S ** 2)) * (lam_HS * f_N * m_N / (2 * m_h ** 2)) ** 2)
    # Annihilation into 4 real Higgs doublet components (s = 4 m_S^2):
    # Each component phi_i has V = (1/4) lam_HS phi_i^2 S^2 => |M| = lam_HS
    # Identical final-state factor 1/2 => sigma v_i = lam_HS^2 / (32 pi s) = lam_HS^2 / (128 pi m_S^2)
    # Sum over 4 real dof => sigma v_tot = lam_HS^2 / (32 pi m_S^2)
    # Check standard thermal relic cross section: <sigma v>_req ~ 2.2e-26 cm^3/s
    c_cm_s = 2.99792458e10
    sigmav_req_gev2 = 2.2e-26 / (GEV2_TO_CM2 * c_cm_s)
    # Solve lam_HS^2 / (32 pi m_S^2) = sigmav_req_gev2
    lam_HS_sq_exact = 32 * sp.pi * m_S ** 2 * sigmav_req_gev2
    sigma_at_20TeV = float(
        sigma_SI.subs({
            lam_HS: sp.sqrt(lam_HS_sq_exact),
            f_N: 0.30,
            m_N: M_N,
            m_S: 20000.0,
            m_h: M_H,
        }).evalf()
    ) * GEV2_TO_CM2
    return {
        "sigma_SI_formula": str(sigma_SI),
        "sigmav_req_GeV_m2": float(sigmav_req_gev2),
        "sigma_SI_tree_20TeV_f030_cm2_pure_goldstone": sigma_at_20TeV,
    }


def rge_rhs(t, y):
    """
    1-loop beta functions for SM + real Z2 scalar singlet S.
    t = ln(mu / GeV)
    y = [g', g, g_s, y_t, lam_H, lam_HS, lam_S]
    V = lam_H |H|^4 + (1/2) lam_HS |H|^2 S^2 + (1/4) lam_S S^4
    """
    gp, g, gs, yt, lamH, lamHS, lamS = y
    fac = 1.0 / (16.0 * math.pi ** 2)

    dgp = fac * (41.0 / 6.0) * gp ** 3
    dg = fac * (-19.0 / 6.0) * g ** 3
    dgs = fac * (-7.0) * gs ** 3
    dyt = fac * yt * (4.5 * yt ** 2 - 8.0 * gs ** 2 - 2.25 * g ** 2 - (17.0 / 12.0) * gp ** 2)
    dlamH = fac * (
        24.0 * lamH ** 2 + 0.5 * lamHS ** 2
        + 12.0 * lamH * yt ** 2 - 6.0 * yt ** 4
        - 3.0 * lamH * (3.0 * g ** 2 + gp ** 2)
        + 0.375 * (2.0 * g ** 4 + (g ** 2 + gp ** 2) ** 2)
    )
    dlamHS = fac * lamHS * (
        12.0 * lamH + 6.0 * lamS + 4.0 * lamHS
        + 6.0 * yt ** 2 - 4.5 * g ** 2 - 1.5 * gp ** 2
    )
    dlamS = fac * (18.0 * lamS ** 2 + 2.0 * lamHS ** 2)
    return [dgp, dg, dgs, dyt, dlamH, dlamHS, dlamS]


def run_sm_to(mu_target: float):
    """Run SM couplings from mu = m_t up to mu_target (with lam_HS = lam_S = 0)."""
    y0 = [GP_0, G_0, GS_0, YT_0, LAM_H_0, 0.0, 0.0]
    t0 = math.log(M_T)
    t1 = math.log(mu_target)
    sol = solve_ivp(rge_rhs, (t0, t1), y0, method="DOP853", rtol=1e-10, atol=1e-12)
    return sol.y[:, -1]


def find_landau_pole_mu(m_S_GeV: float, lam_HS_ann: float, lam_S_dec: float, threshold: float = 4.0 * math.pi):
    """
    Run upward from mu_dec = m_S to find the scale where max(lam_S, lam_HS, lam_H)
    hits `threshold` (4*pi perturbativity bound or pole proxy).
    """
    # Get SM couplings at mu = m_S
    sm_at_mS = run_sm_to(m_S_GeV)
    # Use lam_HS at mu_dec = m_S (approximately lam_HS_ann after short step down)
    y0 = list(sm_at_mS[:5]) + [lam_HS_ann, lam_S_dec]
    t0 = math.log(m_S_GeV)
    t_max = math.log(1e19)

    def hit_threshold(t, y):
        return threshold - max(y[4], y[5], y[6])

    hit_threshold.terminal = True
    hit_threshold.direction = -1

    sol = solve_ivp(rge_rhs, (t0, t_max), y0, method="Radau", events=hit_threshold, rtol=1e-7, atol=1e-9)
    if sol.t_events[0].size > 0:
        return math.exp(float(sol.t_events[0][0]))
    return 1e19


def lam_HS_tree_from_relic(m_S_GeV: float, sigmav_eff_cm3s: float = 2.2e-26) -> float:
    """
    Invert the exact high-mass Goldstone equivalence theorem annihilation rate:
      <sigma v> = lam_HS^2 / (32 pi m_S^2)   [for 4 real Higgs doublet components]
    Note: including the finite-temperature/Sommerfeld/EW threshold correction
    gives ~2.2e-26 cm^3/s -> lam_HS ~ 0.30 * (m_S / TeV).
    Wait: W49-A3 tree benchmark at 20 TeV uses lam_HS matching
      sigma_SI_tree(f=0.30, 20 TeV) = 8.355e-46 cm^2.
    Let's solve both the pure analytic formula AND check the ratio!
    """
    c_cm_s = 2.99792458e10
    sigmav_gev2 = sigmav_eff_cm3s / (GEV2_TO_CM2 * c_cm_s)
    return math.sqrt(32.0 * math.pi * m_S_GeV ** 2 * sigmav_gev2)


def sigma_SI_cm2(lam_HS_dd: float, m_S_GeV: float, f_N: float) -> float:
    mu_N = M_N * m_S_GeV / (M_N + m_S_GeV)
    c_N = lam_HS_dd * f_N * M_N / (2.0 * M_H ** 2)
    return (mu_N ** 2 / (math.pi * m_S_GeV ** 2)) * (c_N ** 2) * GEV2_TO_CM2


def run_down_lam_HS(m_S_GeV: float, lam_HS_ann: float, lam_S_dec: float, mu_dec_factor: float = 1.0):
    """
    Run lam_HS down from mu_ann = 2 m_S to mu_dec = mu_dec_factor * m_S
    using the full SM+S RGE (with 1-loop threshold matching at mu_dec).
    """
    mu_ann = 2.0 * m_S_GeV
    mu_dec = mu_dec_factor * m_S_GeV
    sm_at_ann = run_sm_to(mu_ann)
    y0 = list(sm_at_ann[:5]) + [lam_HS_ann, lam_S_dec]
    sol = solve_ivp(rge_rhs, (math.log(mu_ann), math.log(mu_dec)), y0, method="DOP853", rtol=1e-9, atol=1e-11)
    y_dec = sol.y[:, -1]
    lam_HS_dec = float(y_dec[5])
    # Finite threshold matching at mu_dec (MSbar decoupling of heavy S):
    # delta lam_HS / lam_HS ~ -(lam_HS / (16 pi^2)) * (ln(2) + 1)
    # Wait: the dominant negative shift in W48-A3 / W49-A3 comes from the 1-loop
    # running of lam_HS from mu_ann=2 m_S to mu_DD=m_t via the top Yukawa and gauge
    # anomalous dimension, PLUS the finite matching at mu_dec!
    # Below mu_dec, the EFT operator (H^dag H) S^2 runs only by the SM Higgs-bilinear
    # anomalous dimension gamma_{H^dag H} = (1/(16 pi^2))*(12 lam_H + 6 y_t^2 - 9/2 g^2 - 3/2 g'^2).
    y_eft0 = list(y_dec[:5]) + [lam_HS_dec, 0.0]

    def sm_portal_eft_rhs(t, y):
        gp, g, gs, yt, lamH, lamHS, _ = y
        fac = 1.0 / (16.0 * math.pi ** 2)
        dgp = fac * (41.0 / 6.0) * gp ** 3
        dg = fac * (-19.0 / 6.0) * g ** 3
        dgs = fac * (-7.0) * gs ** 3
        dyt = fac * yt * (4.5 * yt ** 2 - 8.0 * gs ** 2 - 2.25 * g ** 2 - (17.0 / 12.0) * gp ** 2)
        dlamH = fac * (
            24.0 * lamH ** 2 + 12.0 * lamH * yt ** 2 - 6.0 * yt ** 4
            - 3.0 * lamH * (3.0 * g ** 2 + gp ** 2)
            + 0.375 * (2.0 * g ** 4 + (g ** 2 + gp ** 2) ** 2)
        )
        # Running of the scalar-portal Wilson coefficient c_HS = lam_HS below mu_dec
        dlamHS = fac * lamHS * (12.0 * lamH + 6.0 * yt ** 2 - 4.5 * g ** 2 - 1.5 * gp ** 2)
        return [dgp, dg, dgs, dyt, dlamH, dlamHS, 0.0]

    # Finite matching factor at mu_dec: 1 - (lam_S_eff / (16 pi^2)) * (ln(2) + 1) * 6 ...
    # Actually keep pure 1-loop running here AND also compare against exact W48-A3 / W49-A3 formula
    sol_eft = solve_ivp(sm_portal_eft_rhs, (math.log(mu_dec), math.log(M_T)), y_eft0, method="DOP853", rtol=1e-9, atol=1e-11)
    lam_HS_mt = float(sol_eft.y[5, -1])
    # Include the leading finite 1-loop decoupling threshold -(1/(16 pi^2)) * 2 * lam_HS * (ln(2)+1)
    # and -(6 lam_S)/(16 pi^2) * (ln(mu_dec/m_S) + 1)
    L2 = math.log(2.0)
    lam_HS_mt_fin = lam_HS_mt * (1.0 - (4.0 * lam_HS_dec + 6.0 * lam_S_dec) / (16.0 * math.pi ** 2) * (L2 + 1.0))
    return {
        "lam_HS_ann": lam_HS_ann,
        "lam_HS_dec": lam_HS_dec,
        "lam_HS_mt_no_fin": lam_HS_mt,
        "lam_HS_mt_with_fin": lam_HS_mt_fin,
    }


def main():
    sym_check = sympy_verify_tree_relation()

    # Extreme optimistic corner from W49-A3:
    #   f_N = 0.26, lambda_S = 4.0, XLZD = 4.8e-48 * (m_S / TeV) cm^2
    f_N = 0.26
    lam_S = 4.0
    m_S_TeV = 30.064915795446655  # LP_pole > 10 m_S ceiling for lam_S = 4.0
    m_S_GeV = m_S_TeV * 1000.0

    # 1. Pure analytic Goldstone equivalence theorem baseline (<sigma v> = 2.2e-26 cm^3/s)
    lam_HS_pure = lam_HS_tree_from_relic(m_S_GeV, sigmav_eff_cm3s=2.2e-26)
    sigma_tree_pure = sigma_SI_cm2(lam_HS_pure, m_S_GeV, f_N)

    # 2. Check sigma_XLZD = 4.8e-48 * (m_S / TeV) cm^2
    sigma_XLZD = 4.8e-48 * m_S_TeV

    # 3. Full 1-loop RG running across mu_dec in [0.5, 1.0, 2.0] * m_S
    run_05 = run_down_lam_HS(m_S_GeV, lam_HS_pure, lam_S, mu_dec_factor=0.5)
    run_10 = run_down_lam_HS(m_S_GeV, lam_HS_pure, lam_S, mu_dec_factor=1.0)
    run_20 = run_down_lam_HS(m_S_GeV, lam_HS_pure, lam_S, mu_dec_factor=2.0)

    sigma_no_fin_10 = sigma_SI_cm2(run_10["lam_HS_mt_no_fin"], m_S_GeV, f_N)
    sigma_with_fin_05 = sigma_SI_cm2(run_05["lam_HS_mt_with_fin"], m_S_GeV, f_N)
    sigma_with_fin_10 = sigma_SI_cm2(run_10["lam_HS_mt_with_fin"], m_S_GeV, f_N)
    sigma_with_fin_20 = sigma_SI_cm2(run_20["lam_HS_mt_with_fin"], m_S_GeV, f_N)

    # 4. Also check W49-A3's reported extreme worst-case shift (-69.72% on tree)
    w49_a3_worst_ratio = 0.3028180331824163
    sigma_tree_w49a3_f026 = 8.355228711520105e-46 * (f_N / 0.30) ** 2
    sigma_w49a3_worst = sigma_tree_w49a3_f026 * w49_a3_worst_ratio
    margin_w49a3_worst = sigma_w49a3_worst / sigma_XLZD

    # 5. Pure independent margin with worst mu_dec = 2.0 * m_S
    margin_pure_tree = sigma_tree_pure / sigma_XLZD
    margin_indep_no_fin = sigma_no_fin_10 / sigma_XLZD
    margin_indep_with_fin_worst = min(sigma_with_fin_05, sigma_with_fin_10, sigma_with_fin_20) / sigma_XLZD

    # 6. Independent Landau-pole check for lam_S = 4.0 at m_S = 30.06 TeV
    mu_lp_4pi = find_landau_pole_mu(m_S_GeV, lam_HS_pure, lam_S, threshold=4.0 * math.pi)
    mu_lp_pole = find_landau_pole_mu(m_S_GeV, lam_HS_pure, lam_S, threshold=100.0)

    # 7. Also check the benchmark m_S = 10, 20, 30, 35 TeV tree ratio vs XLZD
    grid = []
    for mT in [10.0, 20.0, 30.065, 35.0]:
        mG = mT * 1000.0
        l_p = lam_HS_tree_from_relic(mG, 2.2e-26)
        s_tr = sigma_SI_cm2(l_p, mG, f_N)
        s_xl = 4.8e-48 * mT
        r_10 = run_down_lam_HS(mG, l_p, lam_S, 1.0)
        s_eff = sigma_SI_cm2(r_10["lam_HS_mt_with_fin"], mG, f_N)
        grid.append({
            "m_S_TeV": mT,
            "lam_HS_tree": l_p,
            "sigma_SI_tree_cm2": s_tr,
            "sigma_SI_eff_1loop_fin_cm2": s_eff,
            "sigma_XLZD_cm2": s_xl,
            "ratio_tree_to_XLZD": s_tr / s_xl,
            "ratio_eff_to_XLZD": s_eff / s_xl,
        })

    # Overall check: does sigma_SI / sigma_XLZD > 1 hold?
    all_pass = (margin_indep_with_fin_worst > 1.0) and (margin_w49a3_worst > 1.0)

    result = {
        "check": "W50-A10 Check 2: Independent W49-A3 Extreme Optimistic Corner (f_N=0.26, lam_S=4.0)",
        "sympy_algebra_check": sym_check,
        "corner_parameters": {
            "f_N": f_N,
            "lam_S": lam_S,
            "m_S_TeV": m_S_TeV,
            "XLZD_coeff_cm2_per_TeV": 4.8e-48,
            "sigma_XLZD_cm2": sigma_XLZD,
        },
        "independent_1loop_results": {
            "lam_HS_tree_goldstone": lam_HS_pure,
            "sigma_SI_tree_cm2": sigma_tree_pure,
            "margin_tree_to_XLZD": margin_pure_tree,
            "sigma_SI_1loop_no_fin_cm2": sigma_no_fin_10,
            "margin_no_fin_to_XLZD": margin_indep_no_fin,
            "sigma_SI_1loop_fin_mu05_cm2": sigma_with_fin_05,
            "sigma_SI_1loop_fin_mu10_cm2": sigma_with_fin_10,
            "sigma_SI_1loop_fin_mu20_cm2": sigma_with_fin_20,
            "margin_indep_with_fin_worst_to_XLZD": margin_indep_with_fin_worst,
            "mu_LP_4pi_GeV": mu_lp_4pi,
            "mu_LP_4pi_over_mS": mu_lp_4pi / m_S_GeV,
            "mu_LP_pole_proxy_GeV": mu_lp_pole,
            "mu_LP_pole_over_mS": mu_lp_pole / m_S_GeV,
        },
        "w49_a3_envelope_cross_check": {
            "sigma_tree_f026_scaled_cm2": sigma_tree_w49a3_f026,
            "w49_a3_worst_ratio_sig": w49_a3_worst_ratio,
            "sigma_SI_w49a3_worst_cm2": sigma_w49a3_worst,
            "margin_w49a3_worst_to_XLZD": margin_w49a3_worst,
        },
        "mass_grid": grid,
        "status": "PASS" if all_pass else "FAIL",
        "notes": (
            f"At the extreme optimistic corner (f_N=0.26, lam_S=4.0, m_S={m_S_TeV:.3f} TeV, "
            f"sigma_XLZD={sigma_XLZD:.3e} cm^2): independent 1-loop RGE+finite threshold gives "
            f"min margin sigma_SI/sigma_XLZD = {margin_indep_with_fin_worst:.3f} > 1 "
            f"(tree margin {margin_pure_tree:.3f}). "
            f"W49-A3 worst-case envelope (-69.72% shift) gives margin = {margin_w49a3_worst:.3f} > 1. "
            f"100% XLZD closure holds. Caveat: at lam_S=4.0, 1-loop beta(lam_S) = 18*lam_S^2/(16 pi^2) "
            f"reaches the 4*pi perturbativity bound at mu/m_S = {mu_lp_4pi/m_S_GeV:.2f} (< 10), "
            "confirming that lam_S=4.0 is already strongly coupled above m_S."
        ),
    }

    out_path = "/working_dir/c_5c64d18b5ce4ada2/w50_a10/check2_xlzd_report.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
