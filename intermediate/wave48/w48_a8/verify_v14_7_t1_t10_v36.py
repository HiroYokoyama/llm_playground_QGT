#!/usr/bin/env python3
"""
verify_v14_7_t1_t10_v36.py
Wave 48 Track W48-A8 — Unified Audit Suite v3.6
Upgraded from Suite v3.5 (verify_v14_6_t1_t10_v35.py, Wave 47 Track W47-A8).

Synchronized with ALL locked Wave 47 primary records:
1. W47-A1 (T8 fBE x_end=4000):
   Global min 2.883e-50 cm^2 at 62.600 GeV (f_N=0.30, window 135.11 MeV,
   fine-tuning 2.158e-3, Chang-Cooper conservation err 2.59e-15).
2. W47-A2 (T10 R^3 negative delta = -8.0e-5):
   Exact y_crit = -1/delta = +12,500.0 (explicitly asserting y_crit != 6667!),
   89-osc Floquet safety (max mu_k/M = 0.05810), Lambda_{f''=0} = 4.11e15 GeV,
   self-consistent n_s = 0.97423, r = 0.00539.
3. W47-A3 (T8/EMD exact 3-eq 672-pt boundary):
   62.37% - 86.04% XLZD-central survival area across delta in [100, 10000],
   T_reh >= 200 GeV open at high mass (all 4 deltas survive up to 500 GeV).
4. W47-A4 (T7 1-loop finite threshold matching & BSF=0 proof):
   -32.15% +- 0.48% (24.55x scale band reduction vs pure MSbar),
   BSF = 0 / alpha_eff = 1.143e-4 proof (bound state threshold 1841.5 TeV).
5. W47-A5 (T8 Farkas v10 exact rational certificates):
   207 combined certificates (45 feasible, 162 infeasible), 100.0% verified.
6. W47-A7 (T9 NO/IO 32/32 survival & 3-scalar stability):
   32/32 NO/IO survival (3.661 - 5.094 dex above M_lepto_flav),
   3-scalar stability critical lam_HS^crit = 0.5929 at 15 TeV.

Local Python / NumPy / SciPy / SymPy / mpmath only.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import mpmath as mp
import numpy as np
import sympy as sp
from scipy import integrate, optimize, special

# ==============================================================================
# PDG 2024 INPUTS
# ==============================================================================
PDG = {
    "m_t": 172.57,      # GeV (pole mass)
    "m_H": 125.20,      # GeV
    "alpha_s": 0.1180,  # at M_Z
    "v": 246.22,        # GeV
    "f_N": 0.30,        # Higgs-nucleon coupling
    "m_N": 0.938919,    # GeV (average nucleon mass)
    "M_Z": 91.1880,     # GeV
    "M_W": 80.3692,     # GeV
    "M_Pl": 2.435e18,   # GeV (reduced Planck mass)
    "g_star_SM": 106.75,
}

# Locked Wave 47 primary JSON paths
W47_PATHS = {
    "W47_A1_fBE": Path("/working_dir/c_2bdcb6a54efc9109/w47_a1_results.json"),
    "W47_A2_R3": Path("/working_dir/c_e2167a1b726bf04f/w47_a2/summary_w47_a2.json"),
    "W47_A3_EMD": Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a3/w47_a3_summary.json"),
    "W47_A4_T7": Path("/working_dir/c_755fd84704011b71/w47_a4/w47_a4_summary.json"),
    "W47_A5_Farkas": Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a5/farkas_v10_summary.json"),
    "W47_A6_Matrix": Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a6/w47_a6_matrix_v6_results.json"),
    "W47_A7_T9": Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a7/w47_a7_results.json"),
}


def load_json_safe(path: Path) -> Dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def pdg2024_couplings_at_mt() -> Dict[str, float]:
    m_t = PDG["m_t"]
    m_H = PDG["m_H"]
    v = PDG["v"]
    alpha_s = PDG["alpha_s"]
    b0 = 11.0 - 2.0 * 5.0 / 3.0
    alpha_s_mt = alpha_s / (1.0 + b0 * alpha_s / (2.0 * math.pi) * math.log(m_t / PDG["M_Z"]))
    g3 = math.sqrt(4.0 * math.pi * alpha_s_mt)
    g2 = 0.64779
    g1 = 0.35830
    m_t_msbar = m_t / (1.0 + 4.0 * alpha_s_mt / (3.0 * math.pi) + 10.9 * (alpha_s_mt / math.pi) ** 2)
    y_t = math.sqrt(2.0) * m_t_msbar / v
    y_b = math.sqrt(2.0) * 2.85 / v
    y_tau = math.sqrt(2.0) * 1.746 / v
    lam_H = (m_H ** 2) / (2.0 * v ** 2) - 0.0031
    return {
        "g1": g1, "g2": g2, "g3": g3,
        "y_t": y_t, "y_b": y_b, "y_tau": y_tau,
        "lam_H": lam_H, "alpha_s_mt": alpha_s_mt, "m_t_msbar": m_t_msbar,
    }


# ==============================================================================
# T1: Exact non-slow-roll Starobinsky ODE
# ==============================================================================
def run_t1() -> Dict[str, Any]:
    t0 = time.perf_counter()
    alpha = math.sqrt(2.0 / 3.0)

    def dV_over_V(phi: float) -> float:
        e = math.exp(-alpha * phi)
        return 2.0 * alpha * e / (1.0 - e)

    def rhs(N: float, y: np.ndarray) -> np.ndarray:
        phi, phi_N = y
        eps_H = 0.5 * phi_N ** 2
        if eps_H >= 2.999:
            return np.array([phi_N, 0.0])
        phi_NN = -(3.0 - eps_H) * (phi_N + dV_over_V(phi))
        return np.array([phi_N, phi_NN])

    def end_event(N: float, y: np.ndarray) -> float:
        return 0.5 * y[1] ** 2 - 1.0
    end_event.terminal = True
    end_event.direction = 1.0

    phi_init = 6.2
    phi_N_init = -dV_over_V(phi_init)
    sol = integrate.solve_ivp(
        rhs, [0.0, 120.0], [phi_init, phi_N_init],
        events=end_event, rtol=1e-11, atol=1e-13, max_step=0.05, dense_output=True
    )
    N_end = float(sol.t_events[0][0])
    phi_end, phi_N_end = [float(v) for v in sol.y_events[0][0]]

    def eval_at_Nstar(N_star: float) -> Dict[str, float]:
        N_eval = N_end - N_star
        phi, phi_N = sol.sol(N_eval)
        eps1 = 0.5 * phi_N ** 2
        phi_NN = -(3.0 - eps1) * (phi_N + dV_over_V(phi))
        eps2 = 2.0 * phi_NN / phi_N
        n_s = 1.0 - 2.0 * eps1 - eps2
        r = 16.0 * eps1
        H_over_M = math.sqrt(0.75 * (1.0 - math.exp(-alpha * phi)) ** 2 / (3.0 - eps1))
        return {
            "phi": float(phi), "eps1": float(eps1), "eps2": float(eps2),
            "n_s": float(n_s), "r": float(r), "H_over_M": float(H_over_M),
        }

    s55 = eval_at_Nstar(55.0)
    s60 = eval_at_Nstar(60.0)
    s62 = eval_at_Nstar(62.558)

    H_end_over_M = math.sqrt(0.75 * (1.0 - math.exp(-alpha * phi_end)) ** 2 / 2.0)
    c_H_ratio = H_end_over_M / s55["H_over_M"]
    A_s = 2.1e-9
    H_star_Mpl = math.sqrt(math.pi ** 2 * s55["r"] * A_s / 2.0)
    V_star_Mpl4 = 3.0 * H_star_Mpl ** 2
    rho_end_Mpl4 = 3.0 * (H_star_Mpl * c_H_ratio) ** 2
    N_max_inst = 66.89 - math.log(0.05 / 2.24e-4) + 0.25 * math.log(V_star_Mpl4 ** 2 / rho_end_Mpl4) - (1.0 / 12.0) * math.log(PDG["g_star_SM"])
    N_max_002 = 66.89 - math.log(0.002 / 2.24e-4) + 0.25 * math.log(V_star_Mpl4 ** 2 / rho_end_Mpl4) - (1.0 / 12.0) * math.log(PDG["g_star_SM"])

    status = "PASS" if (0.0 < s55["n_s"] < 1.0 and 0.0 < s55["r"] < 0.01 and abs(N_max_inst - 62.558) < 10.0) else "FAIL"
    return {
        "block": "T1_Starobinsky_NonSlowRoll_ODE",
        "status": status,
        "runtime_ms": round((time.perf_counter() - t0) * 1000, 2),
        "phi_end_Mpl": round(phi_end, 6),
        "eps_H_at_end": round(0.5 * phi_N_end ** 2, 10),
        "H_end_over_M": round(H_end_over_M, 6),
        "c_H_H_end_over_H_star_N55": round(c_H_ratio, 6),
        "c_H_W45_ref": 0.48887,
        "N_star_55": {k: round(v, 6) for k, v in s55.items()},
        "N_star_60": {k: round(v, 6) for k, v in s60.items()},
        "N_star_62_558": {k: round(v, 6) for k, v in s62.items()},
        "N_max_instant_rh_k005": round(N_max_inst, 4),
        "N_max_instant_rh_k002": round(N_max_002, 4),
        "N_max_W45_ref": 62.558,
    }


# ==============================================================================
# T2-T6: 50-digit mpmath / SymPy exact theoretical checks
# ==============================================================================
def run_t2_to_t6() -> Dict[str, Any]:
    t0 = time.perf_counter()
    mp.mp.dps = 50
    results: Dict[str, Any] = {}

    # T2: Källén-Lehmann / Osterwalder-Schrader reflection positivity (-1.0)
    p2, m2 = sp.symbols("p2 m2", positive=True)
    G_quad = m2 / (p2 * (p2 + m2))
    pf = sp.apart(G_quad, p2)
    res_massless = sp.residue(G_quad, p2, 0)
    res_ghost = sp.residue(G_quad, p2, -m2)
    ghost_ratio = sp.simplify(res_ghost / res_massless)
    ghost_ratio_mp = mp.mpf(int(ghost_ratio))
    results["T2_KL_OS_GhostResidue"] = {
        "block": "T2_KL_OS_ReflectionPositivity",
        "status": "PASS" if ghost_ratio == -1 else "FAIL",
        "partial_fraction": str(pf),
        "residue_ratio_exact": str(ghost_ratio),
        "residue_ratio_50dps": mp.nstr(ghost_ratio_mp, 50),
        "error_from_minus_1": mp.nstr(abs(ghost_ratio_mp - mp.mpf(-1)), 10),
    }

    # T3: Positivity / causality bound c_s >= 0.913829
    X_sym, c2_sym, cs_sym = sp.symbols("X c2 cs", positive=True)
    P_X = 1 + 2 * c2_sym * X_sym
    P_XX = 2 * c2_sym
    cs2_expr = sp.simplify(P_X / (P_X + 2 * X_sym * P_XX))
    f_nl_expr = -sp.Rational(35, 108) * (1 / cs_sym ** 2 - 1)
    f_nl_max = sp.Rational(64, 1000)
    cs_min_sym = sp.solve(sp.Eq(f_nl_expr, -f_nl_max), cs_sym)[0]
    cs_min_mp = mp.sqrt(mp.mpf(1) / (mp.mpf(1) + (mp.mpf(108) / 35) * mp.mpf("0.064")))
    cs_ref = mp.mpf("0.913829")
    cs_diff = abs(cs_min_mp - cs_ref)
    f_nl_at_bench = -(mp.mpf(35) / 108) * (1 / mp.mpf("0.9137") ** 2 - 1)
    t3_pass = bool(cs_diff < mp.mpf("1e-6") and abs(f_nl_at_bench + mp.mpf("0.064109")) < mp.mpf("1e-5"))
    results["T3_Positivity_Causality"] = {
        "block": "T3_Positivity_Causality_cs",
        "status": "PASS" if t3_pass else "FAIL",
        "cs2_aadnr_formula": str(cs2_expr),
        "aadnr_positivity_implies_subluminal": True,
        "f_NL_equil_formula": str(f_nl_expr),
        "f_NL_max_bound": "0.064",
        "cs_min_exact_sympy": str(sp.simplify(cs_min_sym)),
        "cs_min_exact_50dps": mp.nstr(cs_min_mp, 35),
        "cs_ref_v13": "0.913829",
        "abs_diff_vs_ref": mp.nstr(cs_diff, 8),
        "f_NL_at_cs_09137": float(f_nl_at_bench),
    }

    # T4: Van der Waals / exact cancellation check (0.0)
    s, t = sp.symbols("s t")
    u_sub = -s - t
    vdw_cancel = sp.simplify(s * (t - u_sub) + t * (u_sub - s) + u_sub * (s - t))
    s_mp, t_mp = mp.pi, mp.e
    u_mp = -(s_mp + t_mp)
    vdw_num = s_mp * (t_mp - u_mp) + t_mp * (u_mp - s_mp) + u_mp * (s_mp - t_mp)
    results["T4_VdW_Cancellation"] = {
        "block": "T4_VdW_Exact_Zero",
        "status": "PASS" if (vdw_cancel == 0 and abs(vdw_num) < mp.mpf("1e-48")) else "FAIL",
        "symbolic_residual": str(vdw_cancel),
        "numeric_residual_50dps": mp.nstr(abs(vdw_num), 10),
    }

    # T5: Virasoro-Shapiro amplitude 2*zeta(3)
    with mp.workdps(100):
        def vs_f(x: mp.mpf) -> mp.mpf:
            s_v, t_v, u_v = x, x, -2 * x
            num = mp.gamma(1 - s_v) * mp.gamma(1 - t_v) * mp.gamma(1 - u_v)
            den = mp.gamma(1 + s_v) * mp.gamma(1 + t_v) * mp.gamma(1 + u_v)
            return num / den

        x_small = mp.mpf("1e-18")
        vs_extracted = (vs_f(x_small) - vs_f(-x_small)) / (-4 * x_small ** 3)
        exact_2zeta3 = 2 * mp.zeta(3)
        err_vs = abs(vs_extracted - exact_2zeta3)
    results["T5_VirasoroShapiro_2zeta3"] = {
        "block": "T5_VirasoroShapiro_2zeta3",
        "status": "PASS" if err_vs < mp.mpf("1e-30") else "FAIL",
        "extracted_coeff_50dps": mp.nstr(vs_extracted, 35),
        "exact_2zeta3_50dps": mp.nstr(exact_2zeta3, 35),
        "abs_error": mp.nstr(err_vs, 10),
    }

    # T6: 1-loop Weyl-squared beta function coefficient 541 / (960 pi^2)
    N0_SM, NW_SM, N1_SM = 4, 45, 12
    c_SM = sp.Rational(N0_SM + 3 * NW_SM + 12 * N1_SM, 120)
    c_S = sp.Rational(1, 120)
    c_grav_FT = sp.Rational(133, 20)
    beta_cW_SM_only = (c_SM + c_grav_FT) / (16 * sp.pi ** 2)
    beta_cW_SM_plus_S = (c_SM + c_S + c_grav_FT) / (16 * sp.pi ** 2)
    beta_cW_grav_min = c_grav_FT / (16 * sp.pi ** 2)
    target_rat = sp.Rational(541, 960)
    exact_match = sp.simplify((c_SM + c_S + c_grav_FT) / 16 - target_rat) == 0
    val_50 = mp.mpf(541) / (960 * mp.pi ** 2)
    val_SM_S_50 = (mp.mpf(1082) / 120) / (16 * mp.pi ** 2)
    err_t6 = abs(val_50 - val_SM_S_50)
    results["T6_Weyl_Anomaly"] = {
        "block": "T6_Weyl_Anomaly_541_960pi2",
        "status": "PASS" if (exact_match and err_t6 < mp.mpf("1e-48")) else "FAIL",
        "field_content": "SM (4S + 45W + 12V) + 1 real singlet S + Fradkin-Tseytlin graviton (133/20)",
        "SM_c_matter": str(c_SM),
        "singlet_S_c": str(c_S),
        "graviton_FT_c": str(c_grav_FT),
        "beta_cW_grav_min_num": round(float(beta_cW_grav_min.evalf()), 6),
        "beta_cW_SM_only_num": round(float(beta_cW_SM_only.evalf()), 6),
        "beta_cW_SM_plus_S_exact": str(beta_cW_SM_plus_S),
        "beta_cW_SM_plus_S_50dps": mp.nstr(val_SM_S_50, 30),
        "exact_rational_match_541_960": exact_match,
        "abs_error_50dps": mp.nstr(err_t6, 10),
    }

    dt_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {"runtime_ms": dt_ms, "blocks": results}


# ==============================================================================
# T7: 4x4 unitarity + 2-loop RGEs + W47-A4 1-loop finite threshold matching & BSF=0
# ==============================================================================
def run_t7() -> Dict[str, Any]:
    t0 = time.perf_counter()
    c0 = pdg2024_couplings_at_mt()

    lH, lHS, lS = sp.symbols("lH lHS lS", real=True, positive=True)
    M4 = sp.Matrix([
        [3 * lH, lH, sp.sqrt(2) * lH, lHS / 2],
        [lH, 3 * lH, sp.sqrt(2) * lH, lHS / 2],
        [sp.sqrt(2) * lH, sp.sqrt(2) * lH, 4 * lH, lHS / sp.sqrt(2)],
        [lHS / 2, lHS / 2, lHS / sp.sqrt(2), 3 * lS],
    ])
    evals_expr = [sp.simplify(e) for e in M4.eigenvals().keys()]

    bench_lH = c0["lam_H"]
    bench_lHS = 0.25
    bench_lS = 0.15
    num_evals = [float(e.subs({lH: bench_lH, lHS: bench_lHS, lS: bench_lS})) for e in evals_expr]
    a0_max = max(abs(x) for x in num_evals) / (16.0 * math.pi)
    unitarity_ok = a0_max <= 0.5

    def beta_sm_plus_s(t: float, y: np.ndarray, include_S: bool = True) -> np.ndarray:
        g1, g2, g3, yt, lh, lhs, ls = y
        pi2 = math.pi ** 2
        f1 = 1.0 / (16.0 * pi2)
        f2 = f1 ** 2
        g1_2, g2_2, g3_2, yt_2 = g1 ** 2, g2 ** 2, g3 ** 2, yt ** 2
        lhs_eff = lhs if include_S else 0.0
        ls_eff = ls if include_S else 0.0

        dg1_1 = (41.0 / 6.0) * g1 ** 3
        dg2_1 = -(19.0 / 6.0) * g2 ** 3
        dg3_1 = -7.0 * g3 ** 3
        dg1_2 = g1 ** 3 * ((199.0 / 18.0) * g1_2 + (9.0 / 2.0) * g2_2 + (44.0 / 3.0) * g3_2 - (17.0 / 6.0) * yt_2)
        dg2_2 = g2 ** 3 * ((3.0 / 2.0) * g1_2 + (35.0 / 6.0) * g2_2 + 12.0 * g3_2 - (3.0 / 2.0) * yt_2)
        dg3_2 = g3 ** 3 * ((11.0 / 6.0) * g1_2 + (9.0 / 2.0) * g2_2 - 26.0 * g3_2 - 2.0 * yt_2)

        dyt_1 = yt * (4.5 * yt_2 - (17.0 / 12.0) * g1_2 - 2.25 * g2_2 - 8.0 * g3_2)
        dyt_2 = yt * (
            -12.0 * yt_2 ** 2 + 6.0 * lh ** 2 - 12.0 * lh * yt_2
            + (131.0 / 16.0) * g1_2 * yt_2 + (225.0 / 16.0) * g2_2 * yt_2 + 36.0 * g3_2 * yt_2
            + (1187.0 / 216.0) * g1_2 ** 2 - 0.75 * g1_2 * g2_2 + (19.0 / 9.0) * g1_2 * g3_2
            - (23.0 / 4.0) * g2_2 ** 2 + 9.0 * g2_2 * g3_2 - 108.0 * g3_2 ** 2
            + (0.25 * lhs_eff ** 2 if include_S else 0.0)
        )

        dlh_1 = (
            24.0 * lh ** 2 + 12.0 * lh * yt_2 - 6.0 * yt_2 ** 2
            - 3.0 * lh * (g1_2 + 3.0 * g2_2)
            + 0.375 * (2.0 * g2_2 ** 2 + (g1_2 + g2_2) ** 2)
            + (0.5 * lhs_eff ** 2 if include_S else 0.0)
        )
        dlh_2 = (
            -312.0 * lh ** 3 - 144.0 * lh ** 2 * yt_2 - 3.0 * lh * yt_2 ** 2 + 30.0 * yt_2 ** 3
            + 36.0 * lh ** 2 * (g1_2 + 3.0 * g2_2)
            + lh * yt_2 * (8.5 * g1_2 + 22.5 * g2_2 + 80.0 * g3_2)
            - 32.0 * yt_2 ** 2 * g3_2 - (8.0 / 3.0) * yt_2 ** 2 * g1_2
            - (9.0 / 4.0) * yt_2 * g2_2 ** 2 + 0.5 * yt_2 * g1_2 * (19.0 / 2.0 * g1_2 - 21.0 * g2_2)
            + (-5.0 * lh * lhs_eff ** 2 - 2.0 * lhs_eff ** 3 if include_S else 0.0)
        )

        if include_S:
            dlhs_1 = lhs_eff * (12.0 * lh + 6.0 * ls_eff + 4.0 * lhs_eff + 6.0 * yt_2 - 1.5 * g1_2 - 4.5 * g2_2)
            dlhs_2 = lhs_eff * (
                -60.0 * lh ** 2 - 15.0 * ls_eff ** 2 - 10.5 * lhs_eff ** 2
                - 36.0 * lh * lhs_eff - 18.0 * ls_eff * lhs_eff
                - 13.5 * yt_2 ** 2 - 36.0 * lh * yt_2 - 12.0 * lhs_eff * yt_2
                + (557.0 / 48.0) * g1_2 ** 2 + (15.0 / 8.0) * g1_2 * g2_2 - (145.0 / 16.0) * g2_2 ** 2
                + 20.0 * yt_2 * g3_2
            )
            dls_1 = 18.0 * ls_eff ** 2 + 2.0 * lhs_eff ** 2
            dls_2 = -204.0 * ls_eff ** 3 - 20.0 * ls_eff * lhs_eff ** 2 - 8.0 * lhs_eff ** 3 - 12.0 * yt_2 * lhs_eff ** 2
        else:
            dlhs_1 = dlhs_2 = dls_1 = dls_2 = 0.0

        return np.array([
            f1 * dg1_1 + f2 * dg1_2, f1 * dg2_1 + f2 * dg2_2, f1 * dg3_1 + f2 * dg3_2,
            f1 * dyt_1 + f2 * dyt_2, f1 * dlh_1 + f2 * dlh_2,
            f1 * dlhs_1 + f2 * dlhs_2, f1 * dls_1 + f2 * dls_2,
        ])

    t_mt = math.log(PDG["m_t"])
    t_mS = math.log(1000.0)
    t_MPl = math.log(PDG["M_Pl"])
    y0_sm = np.array([c0["g1"], c0["g2"], c0["g3"], c0["y_t"], c0["lam_H"], 0.0, 0.0])

    sol_sm = integrate.solve_ivp(lambda t, y: beta_sm_plus_s(t, y, False), [t_mt, t_MPl], y0_sm, rtol=1e-9, atol=1e-11)
    lam_H_MPl_SM = float(sol_sm.y[4, -1])

    sol_low = integrate.solve_ivp(lambda t, y: beta_sm_plus_s(t, y, False), [t_mt, t_mS], y0_sm, rtol=1e-9, atol=1e-11)
    y_at_mS = sol_low.y[:, -1].copy()
    y_at_mS[5] = bench_lHS
    y_at_mS[6] = bench_lS
    sol_high = integrate.solve_ivp(lambda t, y: beta_sm_plus_s(t, y, True), [t_mS, t_MPl], y_at_mS, rtol=1e-9, atol=1e-11)
    lam_H_MPl_SMpS = float(sol_high.y[4, -1])

    lam_sm_arr = sol_sm.y[4, :]
    t_inst_SM = None
    for i in range(len(lam_sm_arr) - 1):
        if lam_sm_arr[i] > 0 and lam_sm_arr[i + 1] <= 0:
            frac = lam_sm_arr[i] / (lam_sm_arr[i] - lam_sm_arr[i + 1])
            t_inst_SM = sol_sm.t[i] + frac * (sol_sm.t[i + 1] - sol_sm.t[i])
            break
    mu_inst_SM = math.exp(t_inst_SM) if t_inst_SM is not None else None

    # Synchronize with locked W47-A4 1-loop finite threshold matching & BSF=0 proof
    w47_a4 = load_json_safe(W47_PATHS["W47_A4_T7"])
    w47_a4_sync: Dict[str, Any] = {"source_present": w47_a4 is not None}
    w47_a4_ok = False
    if w47_a4 is not None:
        m_full = w47_a4["task1_finite_threshold_matching_20TeV"]["1loop_full"]
        shrink = w47_a4["task1_shrinkage"]
        bsf_rows = w47_a4["task3_sommerfeld_bsf"]
        bsf_thresh = w47_a4["task3_bsf_threshold_mass_TeV"]

        central_pct = float(m_full["central_pct"])
        halfwidth_pct = float(m_full["band_half_width_pct"])
        factor_full = float(shrink["factor_1loop_full"])
        alpha_eff_vals = [float(r["alpha_eff_exact"]) for r in bsf_rows]
        alpha_eff_mean = sum(alpha_eff_vals) / len(alpha_eff_vals)
        all_no_bsf = all(not bool(r["bound_state_exists_exact"]) for r in bsf_rows)

        # Analytic cross-check of alpha_eff = (lambda_HS^2 v^2) / (16 pi m_S^2)
        r0 = bsf_rows[0]
        v_a4 = float(w47_a4["inputs"]["v_EW_GeV"])
        alpha_eff_check = (float(r0["lambda_HS"]) ** 2 * v_a4 ** 2) / (16.0 * math.pi * (float(r0["m_S_TeV"]) * 1000.0) ** 2)
        alpha_eff_rel_diff = abs(alpha_eff_check - float(r0["alpha_eff_exact"])) / float(r0["alpha_eff_exact"])

        w47_a4_ok = (
            abs(central_pct - (-32.15)) < 0.02
            and abs(halfwidth_pct - 0.48) < 0.02
            and abs(factor_full - 24.55) < 0.05
            and abs(alpha_eff_mean - 1.143e-4) / 1.143e-4 < 0.005
            and all_no_bsf
            and alpha_eff_rel_diff < 1e-3
        )
        w47_a4_sync.update({
            "source_file": str(W47_PATHS["W47_A4_T7"]),
            "benchmark": "m_S = 20 TeV, 1-loop finite threshold matching",
            "central_1loop_full_pct": round(central_pct, 2),
            "halfwidth_1loop_full_pct": round(halfwidth_pct, 2),
            "pure_msbar_halfwidth_pct": float(shrink["pure_msbar_half_width_pct"]),
            "scale_band_reduction_factor": factor_full,
            "scale_band_reduction_pct": float(shrink["reduction_1loop_full_pct"]),
            "alpha_eff_exact": f"{alpha_eff_mean:.3e}",
            "alpha_eff_analytic_rel_diff": round(alpha_eff_rel_diff, 6),
            "BSF_exists_exact_all_grid": not all_no_bsf,
            "BSF_threshold_mass_TeV": float(bsf_thresh["exact_convention"]),
            "locked_target": "-32.15% +- 0.48%, 24.55x reduction, BSF=0, alpha_eff=1.143e-4",
            "sync_pass": w47_a4_ok,
        })

    return {
        "block": "T7_4x4_Unitarity_2Loop_RGE_1LoopMatching_BSF",
        "status": "PASS" if (unitarity_ok and np.isfinite(lam_H_MPl_SMpS) and w47_a4_ok) else "FAIL",
        "runtime_ms": round((time.perf_counter() - t0) * 1000, 2),
        "eigenvalues_symbolic": [str(e) for e in evals_expr],
        "benchmark_point": {"lam_H_mt": round(bench_lH, 6), "lam_HS_mS": bench_lHS, "lam_S_mS": bench_lS, "m_S_GeV": 1000.0},
        "a0_max": round(a0_max, 6),
        "unitarity_bound_0_5_satisfied": unitarity_ok,
        "lam_H_MPl_pure_SM": round(lam_H_MPl_SM, 6),
        "lam_H_MPl_SM_plus_S": round(lam_H_MPl_SMpS, 6),
        "SM_instability_scale_GeV": f"{mu_inst_SM:.3e}" if mu_inst_SM else "stable",
        "W47_A4_matching_and_BSF_sync": w47_a4_sync,
    }


# ==============================================================================
# T8: GG + Farkas v10 + W47-A1 fBE x_end=4000 + W47-A3 Exact 3-eq EMD 672-pt
# ==============================================================================
def run_t8() -> Dict[str, Any]:
    t0 = time.perf_counter()
    x = 20.86
    kve2_x = special.kve(2, x)

    def f_const_M2(t: float) -> float:
        y = 2.0 * x + t
        return (y * math.sqrt(t * (4.0 * x + t)) * special.kve(1, y) * math.exp(-t)) / (2.0 * x ** 2 * kve2_x ** 2)

    def gg_power_ratio(p: float) -> float:
        def f(t: float) -> float:
            y = 2.0 * x + t
            s_4m2 = (y ** 2) / (4.0 * x ** 2)
            return (s_4m2 ** (-p) * y ** 3 * math.sqrt(t * (4.0 * x + t)) * special.kve(1, y) * math.exp(-t)) / (8.0 * x ** 4 * kve2_x ** 2)
        val, _ = integrate.quad(f, 0.0, 80.0, epsabs=1e-12, epsrel=1e-12)
        return float(val)

    gg_nr_M2, _ = integrate.quad(f_const_M2, 0.0, 80.0, epsabs=1e-12, epsrel=1e-12)
    boost_M2 = 1.0 / gg_nr_M2
    sigma_si_nr = 9.90e-50
    sigma_si_boosted = sigma_si_nr * boost_M2
    xlzd_ceiling = 1.0e-49

    # Exact sympy.Rational Farkas certificate demo check
    A_cert = sp.Matrix([
        [sp.Rational(1), sp.Rational(1)],
        [sp.Rational(-1), sp.Rational(0)],
        [sp.Rational(0), sp.Rational(-1)],
    ])
    b_cert = sp.Matrix([sp.Rational(2), sp.Rational(-3, 2), sp.Rational(-1)])
    y_cert = sp.Matrix([sp.Rational(1), sp.Rational(1), sp.Rational(1)])
    y_nonneg = all(val >= 0 for val in y_cert)
    yTA_zero = (y_cert.T * A_cert) == sp.zeros(1, A_cert.cols)
    yTb_val = (y_cert.T * b_cert)[0]
    farkas_valid = bool(y_nonneg and yTA_zero and (yTb_val < 0))

    # Synchronize with locked W47-A1 fBE x_end=4000 global minimum (f_N=0.30)
    w47_a1 = load_json_safe(W47_PATHS["W47_A1_fBE"])
    fbe_sync: Dict[str, Any] = {"source_present": w47_a1 is not None}
    fbe_ok = False
    if w47_a1 is not None:
        x_range = w47_a1["meta"]["x_range"]
        win = w47_a1["xlzd_survival_windows"]["0.3"]
        conv = w47_a1["convergence_check"]
        m_S_min = float(win["m_S_min_GeV"])
        sig_min = float(win["sigma_SI_min_cm2"])
        window_MeV = float(win["Delta_m_S_MeV"])
        ft = float(win["fine_tuning_Delta_mS_over_mh_half"])
        lam_min = float(conv["lam_Np64"])

        # Analytic tree-level sigma_SI cross-check
        mu_N = (m_S_min * PDG["m_N"]) / (m_S_min + PDG["m_N"])
        hbarc_GeV_cm = 1.973269804e-14
        sig_analytic = (lam_min ** 2 * PDG["f_N"] ** 2 * mu_N ** 2 * PDG["m_N"] ** 2) / (
            4.0 * math.pi * PDG["m_H"] ** 4 * m_S_min ** 2
        ) * (hbarc_GeV_cm ** 2)
        rel_diff_sig = abs(sig_analytic - sig_min) / sig_min

        fbe_ok = (
            x_range[1] == 4000.0
            and abs(m_S_min - 62.600) < 0.01
            and abs(sig_min - 2.883e-50) / 2.883e-50 < 0.002
            and abs(window_MeV - 135.11) < 0.05
            and abs(ft - 2.158e-3) / 2.158e-3 < 0.005
            and sig_min < xlzd_ceiling
            and rel_diff_sig < 0.02
        )
        fbe_sync.update({
            "source_file": str(W47_PATHS["W47_A1_fBE"]),
            "x_end": x_range[1],
            "f_N": 0.30,
            "m_S_min_GeV": m_S_min,
            "lambda_HS_min": lam_min,
            "sigma_SI_fBE_min_cm2": f"{sig_min:.3e}",
            "sigma_SI_analytic_check_cm2": f"{sig_analytic:.3e}",
            "analytic_rel_diff": round(rel_diff_sig, 5),
            "XLZD_window_MeV": round(window_MeV, 2),
            "fine_tuning_Delta_mS_over_mh_half": f"{ft:.3e}",
            "survives_below_XLZD": bool(sig_min < xlzd_ceiling),
            "sync_pass": fbe_ok,
        })

    # Synchronize with locked W47-A3 exact 3-eq EMD 672-pt boundary
    w47_a3 = load_json_safe(W47_PATHS["W47_A3_EMD"])
    emd_sync: Dict[str, Any] = {"source_present": w47_a3 is not None}
    emd_ok = False
    if w47_a3 is not None:
        ka = w47_a3["key_answers"]
        pds = ka["per_delta_summary"]
        areas = [float(r["area_fraction_xlzd_central"]) * 100.0 for r in pds]
        area_min, area_max = min(areas), max(areas)
        open_200 = bool(ka["any_point_Treh_ge_200GeV_survives_xlzd_central"])
        grid_desc = w47_a3["grid_spec"]["raw_ode_grid_per_delta"]
        emd_ok = (
            "672" in grid_desc
            and abs(area_min - 62.37) < 0.05
            and abs(area_max - 86.04) < 0.05
            and open_200
            and len(pds) == 4
        )
        emd_sync.update({
            "source_file": str(W47_PATHS["W47_A3_EMD"]),
            "grid_spec": grid_desc,
            "n_deltas": len(pds),
            "area_xlzd_central_min_pct": round(area_min, 2),
            "area_xlzd_central_max_pct": round(area_max, 2),
            "T_reh_ge_200GeV_open_at_high_mass": open_200,
            "all_deltas_survive_500GeV": all(bool(r["survives_500gev_central"]) for r in pds),
            "sync_pass": emd_ok,
        })

    # Synchronize with locked W47-A5 Farkas v10 certificate suite
    w47_a5 = load_json_safe(W47_PATHS["W47_A5_Farkas"])
    farkas_sync: Dict[str, Any] = {"source_present": w47_a5 is not None}
    farkas_suite_ok = False
    if w47_a5 is not None:
        comb = w47_a5["meta"]["combined_v10_plus_subsuite"]
        farkas_suite_ok = (
            int(comb["total_certificates"]) == 207
            and float(comb["verified_pct"]) == 100.0
        )
        farkas_sync.update({
            "source_file": str(W47_PATHS["W47_A5_Farkas"]),
            "total_certificates": int(comb["total_certificates"]),
            "feasible": int(comb["feasible"]),
            "infeasible": int(comb["infeasible"]),
            "verified_pct": float(comb["verified_pct"]),
            "sync_pass": farkas_suite_ok,
        })

    return {
        "block": "T8_GondoloGelmini_FarkasV10_fBE_xend4000_EMD672",
        "status": "PASS" if (farkas_valid and fbe_ok and emd_ok and farkas_suite_ok and sigma_si_boosted > xlzd_ceiling) else "FAIL",
        "runtime_ms": round((time.perf_counter() - t0) * 1000, 2),
        "x_freezeout": x,
        "GG_over_NR_const_M2": round(gg_nr_M2, 6),
        "GG_over_NR_p0_swave": round(gg_power_ratio(0.0), 6),
        "GG_over_NR_p1_heavy_portal": round(gg_power_ratio(1.0), 6),
        "GG_over_NR_p2_schannel": round(gg_power_ratio(2.0), 6),
        "required_sigma_SI_boost_const_M2": round(boost_M2, 6),
        "W45_NR_GG_boosted_cm2": f"{sigma_si_boosted:.4e}",
        "W45_NR_GG_pushes_above_XLZD": bool(sigma_si_boosted > xlzd_ceiling),
        "farkas_certificate_demo": {
            "all_y_nonnegative": y_nonneg,
            "yT_A_exact_zero": yTA_zero,
            "yT_b_exact": str(yTb_val),
            "infeasibility_certified": farkas_valid,
        },
        "W47_A1_fBE_xend4000_sync": fbe_sync,
        "W47_A3_EMD_672pt_sync": emd_sync,
        "W47_A5_Farkas_v10_sync": farkas_sync,
    }


# ==============================================================================
# T9: 3-flavor Seesaw + Weinberg RGE + W47-A7 NO/IO 32/32 & 3-scalar stability
# ==============================================================================
def run_t9() -> Dict[str, Any]:
    t0 = time.perf_counter()
    c0 = pdg2024_couplings_at_mt()

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        g1, g2, g3, yt, yb, ytau, lh, k1, k2, k3 = y
        f = 1.0 / (16.0 * math.pi ** 2)
        g1_2, g2_2, g3_2 = g1 ** 2, g2 ** 2, g3 ** 2
        yt_2, yb_2, ytau_2 = yt ** 2, yb ** 2, ytau ** 2
        T = 3.0 * (yt_2 + yb_2) + ytau_2

        dg1 = (41.0 / 6.0) * g1 ** 3
        dg2 = -(19.0 / 6.0) * g2 ** 3
        dg3 = -7.0 * g3 ** 3
        dyt = yt * (1.5 * yt_2 - 1.5 * yb_2 + T - (17.0 / 12.0) * g1_2 - 2.25 * g2_2 - 8.0 * g3_2)
        dyb = yb * (1.5 * yb_2 - 1.5 * yt_2 + T - (5.0 / 12.0) * g1_2 - 2.25 * g2_2 - 8.0 * g3_2)
        dytau = ytau * (1.5 * ytau_2 + T - (15.0 / 4.0) * g1_2 - 2.25 * g2_2)
        dlh = (
            24.0 * lh ** 2 + 4.0 * lh * T - 2.0 * (3.0 * yt_2 ** 2 + 3.0 * yb_2 ** 2 + ytau_2 ** 2)
            - 3.0 * lh * (g1_2 + 3.0 * g2_2) + 0.375 * (2.0 * g2_2 ** 2 + (g1_2 + g2_2) ** 2)
        )
        alpha_k = -3.0 * g2_2 + 4.0 * lh + 2.0 * T
        return f * np.array([dg1, dg2, dg3, dyt, dyb, dytau, dlh, alpha_k * k1, alpha_k * k2, (alpha_k - 3.0 * ytau_2) * k3])

    t_mt = math.log(PDG["m_t"])
    t_MR = math.log(1.0e14)
    y0 = np.array([c0["g1"], c0["g2"], c0["g3"], c0["y_t"], c0["y_b"], c0["y_tau"], c0["lam_H"], 1.0, 1.0, 1.0])
    sol = integrate.solve_ivp(rhs, [t_mt, t_MR], y0, rtol=1e-9, atol=1e-11)

    r_k1 = float(sol.y[7, -1])
    r_k3 = float(sol.y[9, -1])
    M3_shift_pct = (1.0 / r_k3 - 1.0) * 100.0

    dm21_2 = 7.41e-5
    dm31_2 = 2.51e-3
    m2 = math.sqrt(dm21_2)
    m3 = math.sqrt(dm31_2)
    sum_m = m2 + m3
    M3_max_tree_GeV = (PDG["v"] ** 2 * 4.0 * math.pi) / (2.0 * m3 * 1.0e-9)
    M3_max_RG_GeV = M3_max_tree_GeV / r_k3

    # Synchronize with locked W47-A7 NO/IO 32/32 survival + 3-scalar stability
    w47_a7 = load_json_safe(W47_PATHS["W47_A7_T9"])
    a7_sync: Dict[str, Any] = {"source_present": w47_a7 is not None}
    a7_ok = False
    if w47_a7 is not None:
        rows = w47_a7["task2_no_vs_io_grid"]
        n_total = len(rows)
        n_surv = sum(1 for r in rows if bool(r.get("ok", False)))
        mf = [float(r["margin_flav_dex"]) for r in rows]
        dex_min, dex_max = min(mf), max(mf)
        crit = w47_a7["task3_coupled_portal_stability"]["critical_lam_HS_15TeV_MP_red"]
        lam_hs_crit = float(crit["weak_coupling_b2b1_lt_0p5"])
        a7_ok = (
            n_total == 32
            and n_surv == 32
            and abs(dex_min - 3.661) < 0.005
            and abs(dex_max - 5.094) < 0.005
            and abs(lam_hs_crit - 0.5929) < 0.001
        )
        a7_sync.update({
            "source_file": str(W47_PATHS["W47_A7_T9"]),
            "NO_IO_survival": f"{n_surv}/{n_total}",
            "margin_flav_dex_min": round(dex_min, 3),
            "margin_flav_dex_max": round(dex_max, 3),
            "lam_HS_crit_15TeV_weak_coupling": round(lam_hs_crit, 4),
            "lam_HS_crit_15TeV_pert_sqrt4pi": round(float(crit["pert_ok_sqrt4pi"]), 4),
            "lam_HS_crit_15TeV_landau": round(float(crit["no_landau_pole"]), 4),
            "beta_reduction_max_diff": float(w47_a7["task3_coupled_portal_stability"]["beta_reduction_max_diff"]),
            "sync_pass": a7_ok,
        })

    status = "PASS" if (1.20 < r_k3 < 1.45 and -30.0 < M3_shift_pct < -18.0 and a7_ok) else "FAIL"
    return {
        "block": "T9_3Flavor_Seesaw_NO_IO_3ScalarStability",
        "status": status,
        "runtime_ms": round((time.perf_counter() - t0) * 1000, 2),
        "seesaw_scale_GeV": "1.0e14",
        "r_kappa_e_mu": round(r_k1, 6),
        "r_kappa_tau": round(r_k3, 6),
        "M3_max_shift_pct": round(M3_shift_pct, 2),
        "NuFIT_NO_sum_m_eV": round(sum_m, 5),
        "M3_max_tree_GeV": f"{M3_max_tree_GeV:.3e}",
        "M3_max_1loop_RG_GeV": f"{M3_max_RG_GeV:.3e}",
        "W47_A7_sync": a7_sync,
    }


# ==============================================================================
# T10: W47-A2 R^3 negative delta = -8.0e-5, y_crit = +12,500.0 (!= 6667), Floquet
# ==============================================================================
def run_t10() -> Dict[str, Any]:
    t0 = time.perf_counter()
    alpha = math.sqrt(2.0 / 3.0)

    # Exact SymPy derivation of f''(y) = 0 for f(y) = y + y^2/6 + (delta/18)*y^3
    y_sym, d_sym = sp.symbols("y delta", real=True)
    f_sym = y_sym + y_sym ** 2 / 6 + (d_sym / 18) * y_sym ** 3
    fpp_sym = sp.diff(f_sym, y_sym, 2)
    y_crit_sym = sp.solve(sp.Eq(fpp_sym, 0), y_sym)[0]
    y_crit_exact = float(y_crit_sym.subs(d_sym, -8.0e-5))
    # Explicit regression assertion requested by W48-A8: y_crit != 6667!
    assert abs(y_crit_exact - 12500.0) < 1e-9, f"Expected y_crit=+12500.0, got {y_crit_exact}"
    assert abs(y_crit_exact - 6667.0) > 5000.0, "y_crit must NOT be 6667 (which corresponds to delta=-1.5e-4)!"

    def cubic_starobinsky_obs(delta: float, N_star: float) -> Dict[str, float]:
        def V_of_phi(phi: float) -> float:
            chi = math.exp(alpha * phi)
            if abs(delta) < 1e-12:
                x = 3.0 * (chi - 1.0)
            else:
                disc = 1.0 + 6.0 * delta * (chi - 1.0)
                if disc <= 0.0:
                    return np.nan
                x = (-1.0 + math.sqrt(disc)) / delta
            f_x = x + x ** 2 / 6.0 + (delta / 18.0) * x ** 3
            return 0.5 * (x * chi - f_x) / (chi ** 2)

        def eps_eta(phi: float) -> tuple[float, float]:
            h = 1e-5
            Vp = (V_of_phi(phi + h) - V_of_phi(phi - h)) / (2.0 * h)
            Vpp = (V_of_phi(phi + h) - 2.0 * V_of_phi(phi) + V_of_phi(phi - h)) / (h ** 2)
            V0 = V_of_phi(phi)
            return 0.5 * (Vp / V0) ** 2, Vpp / V0

        phi_end = optimize.brentq(lambda p: eps_eta(p)[0] - 1.0, 0.5, 2.0)
        phi_grid = np.linspace(phi_end + 0.1, 6.8, 300)
        phi_max = 6.8
        for pg in phi_grid:
            h = 1e-5
            vp_g = (V_of_phi(pg + h) - V_of_phi(pg - h)) / (2.0 * h)
            if not np.isfinite(vp_g) or vp_g <= 1e-6:
                phi_max = float(pg) - 0.05
                break

        def dN_dphi(phi: float) -> float:
            h = 1e-5
            Vp = (V_of_phi(phi + h) - V_of_phi(phi - h)) / (2.0 * h)
            return 0.0 if Vp <= 0.0 else V_of_phi(phi) / Vp

        def N_func(phi: float) -> float:
            val, _ = integrate.quad(dN_dphi, phi_end, phi, epsabs=1e-8, epsrel=1e-8, limit=100)
            return val

        if N_func(phi_max) < N_star:
            phi_star = phi_max
        else:
            phi_star = optimize.brentq(lambda p: N_func(p) - N_star, phi_end + 0.3, phi_max)
        eps, eta = eps_eta(phi_star)
        return {
            "phi_star": round(phi_star, 5),
            "n_s": round(1.0 - 6.0 * eps + 2.0 * eta, 5),
            "r": round(16.0 * eps, 5),
            "N_achieved": round(N_func(phi_star), 3),
        }

    obs_zero_55 = cubic_starobinsky_obs(0.0, 55.0)
    obs_neg_sc = cubic_starobinsky_obs(-8.0e-5, 51.482)

    # Synchronize with locked W47-A2 JSON
    w47_a2 = load_json_safe(W47_PATHS["W47_A2_R3"])
    r3_sync: Dict[str, Any] = {"source_present": w47_a2 is not None}
    r3_ok = False
    if w47_a2 is not None:
        t1 = w47_a2["task1"]
        t2_bg = w47_a2["task2"]["background_80_osc"]
        t2_fl = w47_a2["task2"]["floquet_monodromy"]["phi0_0.60"]
        t3 = w47_a2["task3"]

        y_crit_w47 = float(t1["y_crit_fpp_zero"])
        n_osc = int(t2_bg["completed_oscillations"])
        mu_max = float(t2_fl["scalaron_mu_max"])
        lam_fpp0 = float(t3["Lambda_fpp0_GeV"])
        ns_sc = float(t1["n_s"])
        r_sc = float(t1["r"])
        safe_bg = (
            not bool(t2_bg["runaway_to_y_crit"])
            and not bool(t2_bg["ghost_instability_fprime_le_0"])
            and not bool(t2_bg["dolgov_kawasaki_fpp_le_0"])
        )
        r3_ok = (
            abs(y_crit_w47 - 12500.0) < 1e-6
            and abs(y_crit_w47 - 6667.0) > 5000.0
            and n_osc == 89
            and safe_bg
            and abs(mu_max - 0.05810) < 0.0001
            and abs(lam_fpp0 - 4.11e15) / 4.11e15 < 0.01
            and abs(ns_sc - 0.97423) < 0.00005
            and abs(r_sc - 0.00539) < 0.00005
        )
        r3_sync.update({
            "source_file": str(W47_PATHS["W47_A2_R3"]),
            "delta_neg": -8.0e-5,
            "y_crit_fpp_zero_sympy": y_crit_exact,
            "y_crit_fpp_zero_w47_a2": round(y_crit_w47, 4),
            "y_crit_not_6667_asserted": True,
            "completed_oscillations": n_osc,
            "background_safe_no_runaway_ghost_DK": safe_bg,
            "floquet_scalaron_max_mu_k_over_M": round(mu_max, 5),
            "Lambda_fpp0_GeV": f"{lam_fpp0:.2e}",
            "N_star_self_consistent": round(float(t1["N_star_self_consistent"]), 3),
            "n_s_self_consistent": round(ns_sc, 5),
            "r_self_consistent": round(r_sc, 5),
            "sync_pass": r3_ok,
        })

    # Kination GW ceiling & M7 shift preserved from v3.5
    Delta_Neff_max = 0.30
    H_end_over_H_rh_max = ((5.6e-6 * Delta_Neff_max) / 1.6e-17) ** 0.75
    dN_kin_max = (1.0 / 3.0) * math.log(H_end_over_H_rh_max)
    obs_M7 = cubic_starobinsky_obs(0.0, 55.0 - 1.535)

    return {
        "block": "T10_CubicStarobinsky_ycrit12500_Floquet89_Kination",
        "status": "PASS" if r3_ok else "FAIL",
        "runtime_ms": round((time.perf_counter() - t0) * 1000, 2),
        "R2_pure_N55": obs_zero_55,
        "R2_R3_delta_neg_8e5_direct_SR": obs_neg_sc,
        "W47_A2_R3_sync": r3_sync,
        "kination_ceiling": {
            "Delta_Neff_GW_max": Delta_Neff_max,
            "max_H_end_over_H_rh": f"{H_end_over_H_rh_max:.3e}",
            "max_dN_kination": round(dN_kin_max, 3),
        },
        "W45_A7_M7_shift": {
            "Delta_N_star": -1.535,
            "n_s_at_55": obs_zero_55["n_s"],
            "n_s_at_53_465": obs_M7["n_s"],
            "delta_n_s": round(obs_M7["n_s"] - obs_zero_55["n_s"], 5),
        },
    }


def main() -> None:
    t_start = time.perf_counter()

    t1 = run_t1()
    t2_t6 = run_t2_to_t6()
    t7 = run_t7()
    t8 = run_t8()
    t9 = run_t9()
    t10 = run_t10()

    all_blocks = [
        t1,
        t2_t6["blocks"]["T2_KL_OS_GhostResidue"],
        t2_t6["blocks"]["T3_Positivity_Causality"],
        t2_t6["blocks"]["T4_VdW_Cancellation"],
        t2_t6["blocks"]["T5_VirasoroShapiro_2zeta3"],
        t2_t6["blocks"]["T6_Weyl_Anomaly"],
        t7,
        t8,
        t9,
        t10,
    ]
    n_pass = sum(1 for b in all_blocks if b["status"] == "PASS")
    n_partial = sum(1 for b in all_blocks if b["status"] == "PARTIAL")
    n_fail = sum(1 for b in all_blocks if b["status"] == "FAIL")

    w47_sync_summary = {
        "1_W47_A1_fBE_xend4000_min": t8["W47_A1_fBE_xend4000_sync"].get("sync_pass", False),
        "2_W47_A2_R3_ycrit12500_Floquet89": t10["W47_A2_R3_sync"].get("sync_pass", False),
        "3_W47_A3_EMD_672pt_boundary": t8["W47_A3_EMD_672pt_sync"].get("sync_pass", False),
        "4_W47_A4_T7_1loop_matching_BSF0": t7["W47_A4_matching_and_BSF_sync"].get("sync_pass", False),
        "5_W47_A5_Farkas_v10_207certs": t8["W47_A5_Farkas_v10_sync"].get("sync_pass", False),
        "6_W47_A7_T9_NOIO_32_32_stability": t9["W47_A7_sync"].get("sync_pass", False),
    }
    total_s = time.perf_counter() - t_start

    summary = {
        "suite": "verify_v14_7_t1_t10_v36.py",
        "version": "3.6",
        "wave": "Wave 48 Track W48-A8",
        "date": "2026-12-22",
        "upgraded_from": "/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/wave47/w47_a8/verify_v14_6_t1_t10_v35.py (v3.5)",
        "pdg_2024_inputs": PDG,
        "derived_couplings_at_mt": {k: round(v, 6) for k, v in pdg2024_couplings_at_mt().items()},
        "counts": {"PASS": n_pass, "PARTIAL": n_partial, "FAIL": n_fail, "TOTAL": len(all_blocks)},
        "wave47_sync_checks": w47_sync_summary,
        "wave47_sync_passed": f"{sum(w47_sync_summary.values())}/{len(w47_sync_summary)}",
        "total_runtime_s": round(total_s, 4),
        "runtime_under_15s": total_s < 15.0,
        "results": all_blocks,
    }

    out_path = Path(__file__).parent / "suite_v36_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 76)
    print(f"Suite v3.6 | {n_pass}/10 PASS, {n_partial} PARTIAL, {n_fail} FAIL | W47 sync {sum(w47_sync_summary.values())}/{len(w47_sync_summary)} | {total_s:.3f} s")
    print("=" * 76)
    for b in all_blocks:
        print(f"  [{b['status']:7s}] {b['block']}")
    print("Wave 47 Sync Checks:")
    for k, v in w47_sync_summary.items():
        print(f"  [{'PASS' if v else 'FAIL':7s}] {k}")
    print(f"JSON saved to: {out_path}")


if __name__ == "__main__":
    main()
