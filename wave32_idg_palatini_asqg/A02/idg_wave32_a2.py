"""
Wave 32 Track A2: Non-Local Infinite-Derivative Gravity (IDG) Inflationary Observables
Exact numerical analysis of KKS (Koshelev-Kumar-Starobinsky) perturbations,
P-ACT-LB Gate 1, and Degeneracy Breaking (vs Starobinsky & alpha-attractors) Gate 2.
"""

import json
import math
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize

# ---------------------------------------------------------------------------
# Constants and Observational Targets
# ---------------------------------------------------------------------------
P_ACT_LB_NS_MEAN = 0.9743
P_ACT_LB_NS_SIGMA = 0.0034
P_ACT_LB_1P5SIG_LOW = P_ACT_LB_NS_MEAN - 1.5 * P_ACT_LB_NS_SIGMA  # 0.9692

# BICEP/Keck 2018+ bound (95% CL)
R_BK_UPPER = 0.036

# LiteBIRD + CMB-S4 forecast uncertainties
SIGMA_R_FUT = 0.0005
SIGMA_NS_FUT = 0.0015

# Planck 2018 running of spectral index
ALPHA_S_PLANCK_MEAN = -0.0045
ALPHA_S_PLANCK_SIGMA = 0.0067

# Pivot & SGWB frequency conversion
K_PIVOT_MPC = 0.05  # Mpc^-1
F_PIVOT_HZ = 7.73e-17  # Hz corresponding to k_* = 0.05 Mpc^-1
F_DECIGO_HZ = 0.1  # Hz
F_LVK_HZ = 25.0  # Hz
OMEGA_RAD_H2 = 4.18e-5  # radiation energy density (photons + 3 neutrinos)
# Standard transfer-function prefactor for modes re-entering during RD (with g_*/g_*0 suppression ~ 0.39)
G_STAR_SUPPRESSION = 0.39
OMEGA_GW_PREFACTOR = OMEGA_RAD_H2 * G_STAR_SUPPRESSION / 24.0
OMEGA_GW_DECIGO_SENS = 1.0e-16  # approximate 3-yr DECIGO/BBO threshold (conservative ~1e-16; BBO ~1e-17)
OMEGA_GW_BBO_SENS = 1.0e-17
OMEGA_GW_LVK_UPPER = 1.0e-8  # O3 isotropic bound at 25 Hz
OMEGA_GW_BBN_INT_UPPER = 1.2e-6  # Delta N_eff <= 0.2 equivalent

# Planck amplitude
A_S_OBS = 2.1e-9

# ---------------------------------------------------------------------------
# 1. Exact Starobinsky Background (in reduced Planck units M_P = 1)
#    V(phi) = (3/4) M^2 (1 - exp(-sqrt(2/3) phi))^2
# ---------------------------------------------------------------------------
SQRT_2_3 = math.sqrt(2.0 / 3.0)


def V_st(phi):
    return 0.75 * (1.0 - np.exp(-SQRT_2_3 * phi)) ** 2


def dV_st(phi):
    e = np.exp(-SQRT_2_3 * phi)
    return 0.75 * 2.0 * (1.0 - e) * SQRT_2_3 * e


def ddV_st(phi):
    e = np.exp(-SQRT_2_3 * phi)
    return 0.75 * 2.0 * (2.0 / 3.0) * e * (2.0 * e - 1.0)


def compute_exact_starobinsky_table(N_values):
    """
    Solve exact Klein-Gordon + Friedmann equations with e-fold N as time variable
    (dN = H dt, N counts backward from end of inflation eps_1 = 1).
    In N-time: phi'' + (3 - eps_1) phi' + (3 - eps_1) (V'/V) = 0,
    where eps_1 = 0.5 * (phi')^2.
    """
    # Start deep in slow roll at phi_0 = 6.0 (gives > 80 e-folds)
    phi0 = 6.0
    dphi0 = -dV_st(phi0) / V_st(phi0)

    def rhs(N, y):
        phi, dphi = y
        eps1 = 0.5 * dphi * dphi
        v = V_st(phi)
        dv = dV_st(phi)
        ddphi = -(3.0 - eps1) * (dphi + dv / v)
        return [dphi, ddphi]

    def eps1_event(N, y):
        return 0.5 * y[1] * y[1] - 1.0

    eps1_event.terminal = True
    eps1_event.direction = 1

    sol = solve_ivp(
        rhs, [0.0, 120.0], [phi0, dphi0],
        events=eps1_event, rtol=1e-12, atol=1e-14, dense_output=True
    )
    N_end = sol.t_events[0][0]

    rows = []
    for N_star in N_values:
        N_eval = N_end - N_star
        phi, dphi = sol.sol(N_eval)
        eps1 = 0.5 * dphi * dphi
        v = V_st(phi)
        dv = dV_st(phi)
        ddv = ddV_st(phi)
        ddphi = -(3.0 - eps1) * (dphi + dv / v)
        # Hubble-flow parameters:
        # eps_1 = 0.5 phi'^2
        # eps_2 = eps_1' / eps_1 = 2 phi'' / phi'
        # eps_3 = eps_2' / eps_2
        eps2 = 2.0 * ddphi / dphi
        # Finite-difference for eps3 for high precision
        h = 1e-5
        eps_vals = []
        for sgn in [-1, 1]:
            p_s, dp_s = sol.sol(N_eval + sgn * h)
            e1_s = 0.5 * dp_s * dp_s
            ddp_s = -(3.0 - e1_s) * (dp_s + dV_st(p_s) / V_st(p_s))
            e2_s = 2.0 * ddp_s / dp_s
            eps_vals.append(e2_s)
        deps2_dN = (eps_vals[1] - eps_vals[0]) / (2.0 * h)
        eps3 = deps2_dN / eps2

        # Exact-to-second-order Hubble-flow observables for local Starobinsky
        n_s_st = 1.0 - 2.0 * eps1 - eps2
        r_st = 16.0 * eps1
        n_T_st = -2.0 * eps1
        alpha_s_st = -2.0 * eps1 * eps2 - eps2 * eps3
        alpha_T_st = -2.0 * eps1 * eps2

        # Exact Starobinsky H_*^2 / M^2 = V / (3 - eps_1)
        H2_over_M2 = v / (3.0 - eps1)

        rows.append({
            "N_star": float(N_star),
            "phi_star": float(phi),
            "eps1": float(eps1),
            "eps2": float(eps2),
            "eps3": float(eps3),
            "H2_over_M2": float(H2_over_M2),
            "n_s_st": float(n_s_st),
            "r_st": float(r_st),
            "n_T_st": float(n_T_st),
            "alpha_s_st": float(alpha_s_st),
            "alpha_T_st": float(alpha_T_st),
            "R_cons_st": float(-r_st / (8.0 * n_T_st)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Form-Factor Parameterizations gamma_S(x) and gamma_T(x)
#    In KKS (Koshelev-Kumar-Starobinsky) IDG:
#      F_1(Box) -> scalar propagator residue mod: P_R(k) = P_R^St(k) * exp(-gamma_S(x_S))
#      F_2(Box) -> tensor propagator residue mod: P_T(k) = P_T^St(k) * exp(-2*gamma_T(x_T))
#    where x_i = c_i * (H_* / M_s)^2.
#    Since d(ln k) ~ H dt = dN, and dx/dN = -2 eps_1 x:
#      d/d(ln k) [ -gamma_S(x_S) ] = +2 eps_1 x_S gamma_S'(x_S)
#      d/d(ln k) [ -2 gamma_T(x_T) ] = +4 eps_1 x_T gamma_T'(x_T)
# ---------------------------------------------------------------------------
def eval_gamma_family(x, form_name):
    """Return (gamma(x), gamma'(x), gamma''(x)) for the specified form factor."""
    if form_name == "exp_plus":
        # gamma(x) = +x  (suppresses power for x > 0; pushes n_s UP, n_T BLUE for x_T > 0.5)
        return x, 1.0, 0.0
    elif form_name == "exp_minus":
        # gamma(x) = -x  (enhances power for x > 0; pushes n_s DOWN, n_T more RED)
        return -x, -1.0, 0.0
    elif form_name == "shifted_poly_exp_plus":
        # KKS shifted quadratic-exponential: gamma(x) = x - 0.5 + 0.5*(x - 0.5)^2 - 0.125?
        # Use clean normalized shifted polynomial-exponential: gamma(x) = x + 0.5 * x^2
        # (ensures gamma(0) = 0, exact GR/Starobinsky IR limit)
        return x + 0.5 * x * x, 1.0 + x, 1.0
    elif form_name == "shifted_poly_exp_minus":
        # gamma(x) = -x - 0.5 * x^2 (gamma(0) = 0)
        return -x - 0.5 * x * x, -1.0 - x, -1.0
    elif form_name == "kks_quad_plus":
        # KKS-type Box_s^2 (zero first derivative at IR): gamma(x) = +x^2
        return x * x, 2.0 * x, 2.0
    elif form_name == "kks_quad_minus":
        # gamma(x) = -x^2
        return -x * x, -2.0 * x, -2.0
    else:
        raise ValueError(f"Unknown form_name: {form_name}")


def compute_idg_observables(st_row, Ms_over_H, form_S, form_T, c_S=12.0, c_T=2.0,
                            scalar_mode="running_Rbar"):
    """
    Compute IDG inflationary observables for one point in parameter space.
    scalar_mode:
      - 'strict_KKS_r1': F_1 evaluated at fixed pole r_1 = M^2 -> Delta n_s = 0 identically.
      - 'running_Rbar': F_1 evaluated at running quasi-dS curvature Rbar = 12 H^2 (c_S = 12).
      - 'running_H2': F_1 evaluated at H^2 (c_S = 1).
    """
    eps1 = st_row["eps1"]
    eps2 = st_row["eps2"]
    eps3 = st_row["eps3"]
    H2_over_Ms2 = 1.0 / (Ms_over_H ** 2)

    # Scalar sector
    if scalar_mode == "strict_KKS_r1":
        # x_S is constant on the background solution Box Rbar = r_1 Rbar (r_1 = M^2)
        gS, gpS, gppS = 0.0, 0.0, 0.0
        x_S = 0.0
        delta_ns = 0.0
        delta_alpha_s = 0.0
        PR_ratio = 1.0
    else:
        x_S = c_S * H2_over_Ms2
        gS, gpS, gppS = eval_gamma_family(x_S, form_S)
        PR_ratio = float(np.exp(-np.clip(gS, -50.0, 50.0)))
        delta_ns = 2.0 * eps1 * x_S * gpS
        # d/d(ln k) [2 eps1 x_S gpS] = 2 eps1 eps2 x_S gpS - 4 eps1^2 x_S (gpS + x_S gppS)
        delta_alpha_s = (
            2.0 * eps1 * eps2 * x_S * gpS
            - 4.0 * eps1 * eps1 * x_S * (gpS + x_S * gppS)
        )

    # Tensor sector
    x_T = c_T * H2_over_Ms2
    gT, gpT, gppT = eval_gamma_family(x_T, form_T)
    PT_ratio = float(np.exp(-np.clip(2.0 * gT, -50.0, 50.0)))
    delta_nT = 4.0 * eps1 * x_T * gpT
    delta_alpha_T = (
        4.0 * eps1 * eps2 * x_T * gpT
        - 8.0 * eps1 * eps1 * x_T * (gpT + x_T * gppT)
    )

    n_s = st_row["n_s_st"] + delta_ns
    alpha_s = st_row["alpha_s_st"] + delta_alpha_s
    n_T = st_row["n_T_st"] + delta_nT
    alpha_T = st_row["alpha_T_st"] + delta_alpha_T
    r = st_row["r_st"] * (PT_ratio / PR_ratio)

    # Consistency ratio R_cons = -r / (8 n_T)
    if abs(n_T) > 1e-12:
        R_cons = -r / (8.0 * n_T)
    else:
        R_cons = np.nan

    # SGWB at DECIGO (0.1 Hz) and LVK (25 Hz)
    ln_f_dec = math.log(F_DECIGO_HZ / F_PIVOT_HZ)
    ln_f_lvk = math.log(F_LVK_HZ / F_PIVOT_HZ)
    P_T_pivot = r * A_S_OBS
    exp_dec = np.clip(n_T * ln_f_dec + 0.5 * alpha_T * ln_f_dec ** 2, -200.0, 200.0)
    exp_lvk = np.clip(n_T * ln_f_lvk + 0.5 * alpha_T * ln_f_lvk ** 2, -200.0, 200.0)
    omega_gw_dec = float(OMEGA_GW_PREFACTOR * P_T_pivot * np.exp(exp_dec))
    omega_gw_lvk = float(OMEGA_GW_PREFACTOR * P_T_pivot * np.exp(exp_lvk))

    # Gate 1: P-ACT-LB tension
    z_pact = (P_ACT_LB_NS_MEAN - n_s) / P_ACT_LB_NS_SIGMA
    passes_g1_ns = n_s >= P_ACT_LB_1P5SIG_LOW
    passes_bk = r < R_BK_UPPER
    passes_alpha_s = abs(alpha_s - ALPHA_S_PLANCK_MEAN) < 2.0 * ALPHA_S_PLANCK_SIGMA
    passes_lvk = omega_gw_lvk < OMEGA_GW_LVK_UPPER

    # Gate 2: Degeneracy breaking vs Starobinsky & alpha-attractors in (n_s, r)
    # (a) vs Starobinsky at SAME N_*
    sigma_vs_st_same = math.sqrt(
        ((n_s - st_row["n_s_st"]) / SIGMA_NS_FUT) ** 2
        + ((r - st_row["r_st"]) / SIGMA_R_FUT) ** 2
    )

    return {
        "N_star": st_row["N_star"],
        "Ms_over_H": float(Ms_over_H),
        "form_S": form_S,
        "form_T": form_T,
        "scalar_mode": scalar_mode,
        "c_S": float(c_S),
        "c_T": float(c_T),
        "x_S": float(x_S),
        "x_T": float(x_T),
        "n_s": float(n_s),
        "delta_ns": float(delta_ns),
        "r": float(r),
        "alpha_s": float(alpha_s),
        "n_T": float(n_T),
        "alpha_T": float(alpha_T),
        "R_cons": float(R_cons) if np.isfinite(R_cons) else None,
        "omega_gw_decigo": omega_gw_dec,
        "omega_gw_lvk": omega_gw_lvk,
        "z_pact_lb": float(z_pact),
        "passes_g1_ns": bool(passes_g1_ns),
        "passes_bk": bool(passes_bk),
        "passes_alpha_s": bool(passes_alpha_s),
        "passes_lvk": bool(passes_lvk),
        "sigma_vs_st_same_N": float(sigma_vs_st_same),
    }


def min_sigma_vs_alpha_attractor(n_s, r, N_grid=None):
    """
    Minimum sigma-separation in (n_s, r) between (n_s, r) and the entire
    alpha-attractor family (n_s = 1 - 2/N_*, r = 12*alpha/N_*^2, alpha in [1e-4, 100], N_* in [50, 58]).
    Also returns the minimum against exact Starobinsky (alpha = 1) profiled over N_* in [50, 58].
    """
    if N_grid is None:
        N_grid = np.linspace(50.0, 58.0, 161)
    ns_aa = 1.0 - 2.0 / N_grid
    # For any N_*, alpha can be freely chosen to match r (within 1e-4 <= alpha <= 100)
    r_min_aa = 12.0 * 1e-4 / (N_grid ** 2)
    r_max_aa = 12.0 * 100.0 / (N_grid ** 2)
    r_proj = np.clip(r, r_min_aa, r_max_aa)
    sig_aa = np.sqrt(((n_s - ns_aa) / SIGMA_NS_FUT) ** 2 + ((r - r_proj) / SIGMA_R_FUT) ** 2)
    # Exact Starobinsky (alpha = 1) profiled over N_*
    r_st = 12.0 / (N_grid ** 2)
    sig_st = np.sqrt(((n_s - ns_aa) / SIGMA_NS_FUT) ** 2 + ((r - r_st) / SIGMA_R_FUT) ** 2)
    return float(np.min(sig_aa)), float(np.min(sig_st))


# ---------------------------------------------------------------------------
# 3. Main Execution & Grid Scans
# ---------------------------------------------------------------------------
def main():
    N_values = [50, 52, 54, 55, 56, 58]
    st_df = compute_exact_starobinsky_table(N_values)
    print("=== Exact Starobinsky Background Baseline ===")
    print(st_df[["N_star", "eps1", "eps2", "n_s_st", "r_st", "n_T_st", "alpha_s_st"]].to_string(index=False))
    st_df.to_csv("starobinsky_baseline.csv", index=False)

    Ms_grid = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0])
    form_names = [
        "exp_plus", "exp_minus",
        "shifted_poly_exp_plus", "shifted_poly_exp_minus",
        "kks_quad_plus", "kks_quad_minus"
    ]

    # Run full grid for the 3 scalar modes (with matched F_1 = F_2 and independent F_1, F_2)
    all_rows = []
    # (A) Strict KKS theorem (r_1 = M^2 -> Delta n_s = 0), varying F_2 with c_T = 2 and c_T = 6
    for _, st_row in st_df.iterrows():
        for Ms in Ms_grid:
            for form_T in form_names:
                for c_T in [2.0, 6.0]:
                    row = compute_idg_observables(
                        st_row, Ms, form_S="exp_plus", form_T=form_T,
                        c_S=0.0, c_T=c_T, scalar_mode="strict_KKS_r1"
                    )
                    sig_aa, sig_st_prof = min_sigma_vs_alpha_attractor(row["n_s"], row["r"])
                    row["sigma_vs_aa_prof"] = sig_aa
                    row["sigma_vs_st_prof"] = sig_st_prof
                    all_rows.append(row)

    # (B) Running Rbar = 12 H^2 in F_1(Box) (c_S = 12.0), matched form factor F_1 = F_2, c_T = 2.0
    for _, st_row in st_df.iterrows():
        for Ms in Ms_grid:
            for form_name in form_names:
                row = compute_idg_observables(
                    st_row, Ms, form_S=form_name, form_T=form_name,
                    c_S=12.0, c_T=2.0, scalar_mode="running_Rbar"
                )
                sig_aa, sig_st_prof = min_sigma_vs_alpha_attractor(row["n_s"], row["r"])
                row["sigma_vs_aa_prof"] = sig_aa
                row["sigma_vs_st_prof"] = sig_st_prof
                all_rows.append(row)

    # (C) Running H^2 in F_1(Box) (c_S = 1.0), matched form factor F_1 = F_2, c_T = 2.0
    for _, st_row in st_df.iterrows():
        for Ms in Ms_grid:
            for form_name in form_names:
                row = compute_idg_observables(
                    st_row, Ms, form_S=form_name, form_T=form_name,
                    c_S=1.0, c_T=2.0, scalar_mode="running_H2"
                )
                sig_aa, sig_st_prof = min_sigma_vs_alpha_attractor(row["n_s"], row["r"])
                row["sigma_vs_aa_prof"] = sig_aa
                row["sigma_vs_st_prof"] = sig_st_prof
                all_rows.append(row)

    df = pd.DataFrame(all_rows)
    df.to_csv("idg_scan_results.csv", index=False)

    # ---------------------------------------------------------------------------
    # Summarize Gate 1 (P-ACT-LB, N_* <= 56, perturbative reheating)
    # ---------------------------------------------------------------------------
    print("\n=== GATE 1: P-ACT-LB (n_s >= 0.9692, N_* <= 56, NO kination) ===")
    g1_df = df[(df["N_star"] <= 56.0)].copy()

    summary_g1 = {}
    for smode in ["strict_KKS_r1", "running_H2", "running_Rbar"]:
        sub = g1_df[g1_df["scalar_mode"] == smode]
        sub_pass_ns = sub[sub["passes_g1_ns"]]
        sub_pass_all = sub[sub["passes_g1_ns"] & sub["passes_bk"] & sub["passes_alpha_s"]]
        # Also report best z_pact among physically viable (r < 0.036, alpha_s ok, lvk ok)
        sub_viable = sub[sub["passes_bk"] & sub["passes_alpha_s"] & sub["passes_lvk"]]
        best_idx = sub_viable["z_pact_lb"].abs().idxmin() if len(sub_viable) > 0 else None
        best_row = sub_viable.loc[best_idx].to_dict() if best_idx is not None else None
        summary_g1[smode] = {
            "total_points": int(len(sub)),
            "pass_ns_count": int(len(sub_pass_ns)),
            "pass_ns_bk_alphas_count": int(len(sub_pass_all)),
            "max_ns_viable": float(sub_viable["n_s"].max()) if len(sub_viable) > 0 else None,
            "best_viable_point": best_row,
        }
        print(f"\nMode = {smode}: pass n_s = {len(sub_pass_ns)}/{len(sub)}, pass (n_s + BK + alpha_s) = {len(sub_pass_all)}/{len(sub)}")
        if best_row:
            print(f"  Best viable: N*={best_row['N_star']}, M_s/H*={best_row['Ms_over_H']}, "
                  f"form_S={best_row['form_S']}, n_s={best_row['n_s']:.5f} (Δn_s={best_row['delta_ns']:+.5f}), "
                  f"r={best_row['r']:.5e}, n_T={best_row['n_T']:+.5e}, z_PACT={best_row['z_pact_lb']:+.2f}σ")

    # ---------------------------------------------------------------------------
    # Summarize Gate 2 (Degeneracy breaking: R_cons != 1, LiteBIRD+CMB-S4, DECIGO)
    # ---------------------------------------------------------------------------
    print("\n=== GATE 2: DEGENERACY BREAKING (vs Starobinsky & alpha-attractors) ===")
    # Check strict_KKS_r1 (isolates F_2(Box) tensor sector) at N_* = 55, c_T = 2.0
    sub_g2 = df[(df["scalar_mode"] == "strict_KKS_r1") & (df["N_star"] == 55.0) & (df["c_T"] == 2.0)].copy()
    print("\n--- Pure F_2(Box) Slice (N_*=55, c_T=2.0, n_s=0.96494 fixed) ---")
    for fname in ["exp_plus", "exp_minus", "shifted_poly_exp_plus", "kks_quad_plus"]:
        ss = sub_g2[sub_g2["form_T"] == fname].sort_values("Ms_over_H")
        print(f"\nForm_T = {fname}:")
        cols = ["Ms_over_H", "x_T", "r", "n_T", "alpha_T", "R_cons", "omega_gw_decigo", "sigma_vs_st_same_N", "passes_bk"]
        print(ss[cols].to_string(index=False))

    # Find DECIGO-detectable viable points (r < 0.036, Omega_GW(0.1 Hz) >= 1e-16, LVK < 1e-8)
    dec_viable = df[
        df["passes_bk"] & df["passes_lvk"] & (df["omega_gw_decigo"] >= OMEGA_GW_DECIGO_SENS)
    ]
    bbo_viable = df[
        df["passes_bk"] & df["passes_lvk"] & (df["omega_gw_decigo"] >= OMEGA_GW_BBO_SENS)
    ]
    # Points with >= 3 sigma vs Starobinsky (same N_*) in (n_s, r)
    sep_st_3sig = df[df["passes_bk"] & (df["sigma_vs_st_same_N"] >= 3.0)]
    # Points with >= 3 sigma vs ENTIRE alpha-attractor family in (n_s, r)
    sep_aa_3sig = df[df["passes_bk"] & (df["sigma_vs_aa_prof"] >= 3.0)]
    # Points with BOTH Gate 1 (P-ACT-LB 1.5 sigma, N*<=56) AND DECIGO/BBO OR 3-sigma vs AA
    joint_pass_dec = df[
        (df["N_star"] <= 56.0) & df["passes_g1_ns"] & df["passes_bk"] & df["passes_lvk"]
        & (df["omega_gw_decigo"] >= OMEGA_GW_DECIGO_SENS)
    ]
    joint_pass_aa = df[
        (df["N_star"] <= 56.0) & df["passes_g1_ns"] & df["passes_bk"] & (df["sigma_vs_aa_prof"] >= 3.0)
    ]

    print("\n--- Gate 2 Aggregate Counts (across entire scan, viable r < 0.036) ---")
    print(f"Total grid points: {len(df)}")
    print(f"Viable & >= 3σ vs Starobinsky (same N_*) in (n_s, r): {len(sep_st_3sig)}")
    print(f"Viable & >= 3σ vs ENTIRE alpha-attractor family in (n_s, r): {len(sep_aa_3sig)}")
    print(f"Viable (BK + LVK) & DECIGO detectable (Ω_GW >= 1e-16): {len(dec_viable)}")
    print(f"Viable (BK + LVK) & BBO detectable (Ω_GW >= 1e-17): {len(bbo_viable)}")
    print(f"Joint (G1 P-ACT-LB 1.5σ, N*<=56) & DECIGO >= 1e-16: {len(joint_pass_dec)}")
    print(f"Joint (G1 P-ACT-LB 1.5σ, N*<=56) & >= 3σ vs alpha-attractor: {len(joint_pass_aa)}")

    # Find minimum M_s/H_* where R_cons flips sign (blue tensor tilt n_T > 0) for exp_plus
    # Analytical: n_T = -2 eps1 (1 - 2 x_T) = 0 => x_T = 0.5 => c_T (H_*/M_s)^2 = 0.5 => M_s/H_* = sqrt(2 c_T)
    Ms_blue_c2 = math.sqrt(2.0 * 2.0)  # = 2.0
    Ms_blue_c6 = math.sqrt(2.0 * 6.0)  # = 3.464

    # Also find exact M_s/H_* where r >= 0.0015 (3σ detectability of r at LiteBIRD+CMB-S4, sigma_r=0.0005)
    # for exp_plus at N_* = 55: r = r_st * exp(-2 c_T / (M_s/H_*)^2)
    r_st_55 = float(st_df[st_df["N_star"] == 55]["r_st"].values[0])
    # r >= 0.0015 -> exp(-2 c_T / y^2) >= 0.0015 / r_st_55
    Ms_r_3sig_c2 = math.sqrt(-2.0 * 2.0 / math.log(0.0015 / r_st_55))
    Ms_r_3sig_c6 = math.sqrt(-2.0 * 6.0 / math.log(0.0015 / r_st_55))

    # Critical trade-off: when n_T > 0 (x_T > 0.5), r is suppressed by exp(-2 x_T) < e^-1 = 0.368!
    r_at_blue_onset_55 = r_st_55 * math.exp(-1.0)
    # Required x_T for DECIGO detection at Omega_GW = 1e-16 for exp_plus (N_*=55):
    # ln(Omega_GW) = ln(pref * A_s * r_st) - 2 x_T + 2 eps1 (2 x_T - 1) * ln_f_dec
    eps1_55 = float(st_df[st_df["N_star"] == 55]["eps1"].values[0])
    ln_f_dec = math.log(F_DECIGO_HZ / F_PIVOT_HZ)
    # Notice coefficient of x_T in exponent: -2 + 4 eps1 ln_f_dec ~ -2 + 0.036 = -1.964 < 0 !!
    coeff_xT_dec = -2.0 + 4.0 * eps1_55 * ln_f_dec

    print("\n=== CRITICAL ANALYTICAL / NUMERICAL TRADE-OFF (exp_plus, N_*=55) ===")
    print(f"Blue-tilt onset (n_T = 0, x_T = 0.5): M_s/H* = {Ms_blue_c2:.3f} (c_T=2), {Ms_blue_c6:.3f} (c_T=6)")
    print(f"r at blue-tilt onset (x_T = 0.5): r = {r_at_blue_onset_55:.5f} (vs r_St = {r_st_55:.5f})")
    print(f"Min M_s/H* for r >= 3σ_r (0.0015): {Ms_r_3sig_c2:.3f} (c_T=2), {Ms_r_3sig_c6:.3f} (c_T=6)")
    print(f"d[ln Ω_GW(0.1 Hz)] / d[x_T] = -2 + 4 ε₁ ln(f_DEC/f_*) = {coeff_xT_dec:.5f} (< 0!)")
    print("  => Suppressing F_2(Box) to get blue n_T > 0 ACTUALLY LOWERS Ω_GW(0.1 Hz) for exp_plus!")

    # Check if shifted polynomial-exponential or kks_quad_plus can beat the -2 exponent
    # For gamma(x) = x^n: d[ln Ω_GW]/dx = -2 n x^(n-1) + 4 eps1 n x^(n-1) ln_f_dec
    # = n x^(n-1) (-2 + 4 eps1 ln_f_dec) < 0 FOR ALL POSITIVE MONOTONIC gamma(x)!
    # ONLY if gamma'(x) >> 0 while gamma(x) <= 0 (non-monotonic / shifted around a minimum) can Ω_GW grow!
    # Check non-monotonic shifted form: gamma_T(x) = a * (x - x_0)^2 - a * x_0^2 -> gamma(0)=0,
    # Wait: near x ~ 2 x_0, gamma(x) ~ 0 (no r suppression!), while gamma'(x) = 2 a x_0 > 0 (large blue n_T!).
    print("\n=== BONUS CHECK: Non-Monotonic Shifted Form Factor gamma_T(x) = a*(x - x_0)^2 - a*x_0^2 ===")
    bonus_rows = []
    st55 = st_df[st_df["N_star"] == 55].iloc[0]
    for a in [0.5, 1.0, 2.0, 5.0]:
        for x0 in [0.5, 1.0, 1.5, 2.0]:
            x_T = 2.0 * x0  # evaluate right at zero-suppression point gamma(x_T) = 0!
            gT = 0.0
            gpT = 2.0 * a * x0
            gppT = 2.0 * a
            eps1 = st55["eps1"]
            eps2 = st55["eps2"]
            n_T = -2.0 * eps1 + 4.0 * eps1 * x_T * gpT
            alpha_T = -2.0 * eps1 * eps2 + 4.0 * eps1 * eps2 * x_T * gpT - 8.0 * eps1 ** 2 * x_T * (gpT + x_T * gppT)
            r = st55["r_st"]
            P_T_pivot = r * A_S_OBS
            omega_dec = float(OMEGA_GW_PREFACTOR * P_T_pivot * np.exp(np.clip(n_T * ln_f_dec + 0.5 * alpha_T * ln_f_dec**2, -200, 200)))
            ln_f_lvk = math.log(F_LVK_HZ / F_PIVOT_HZ)
            omega_lvk = float(OMEGA_GW_PREFACTOR * P_T_pivot * np.exp(np.clip(n_T * ln_f_lvk + 0.5 * alpha_T * ln_f_lvk**2, -200, 200)))
            R_cons = -r / (8.0 * n_T) if abs(n_T) > 1e-12 else None
            bonus_rows.append({
                "a": a, "x0": x0, "x_T": x_T, "Ms_over_H_c2": math.sqrt(2.0 / x_T),
                "r": r, "n_T": n_T, "alpha_T": alpha_T, "R_cons": R_cons,
                "omega_gw_decigo": omega_dec, "omega_gw_lvk": omega_lvk,
                "decigo_detect": omega_dec >= OMEGA_GW_DECIGO_SENS,
                "lvk_ok": omega_lvk < OMEGA_GW_LVK_UPPER,
            })
    bonus_df = pd.DataFrame(bonus_rows)
    print(bonus_df.to_string(index=False))
    bonus_df.to_csv("idg_nonmonotonic_bonus.csv", index=False)

    summary = {
        "constants": {
            "P_ACT_LB_NS_MEAN": P_ACT_LB_NS_MEAN,
            "P_ACT_LB_NS_SIGMA": P_ACT_LB_NS_SIGMA,
            "P_ACT_LB_1P5SIG_LOW": P_ACT_LB_1P5SIG_LOW,
            "R_BK_UPPER": R_BK_UPPER,
            "SIGMA_R_FUT": SIGMA_R_FUT,
            "SIGMA_NS_FUT": SIGMA_NS_FUT,
            "OMEGA_GW_DECIGO_SENS": OMEGA_GW_DECIGO_SENS,
            "OMEGA_GW_BBO_SENS": OMEGA_GW_BBO_SENS,
        },
        "gate1_summary": summary_g1,
        "gate2_counts": {
            "total_points": int(len(df)),
            "sep_st_3sig_same_N": int(len(sep_st_3sig)),
            "sep_aa_3sig_prof": int(len(sep_aa_3sig)),
            "decigo_viable": int(len(dec_viable)),
            "bbo_viable": int(len(bbo_viable)),
            "joint_g1_and_decigo": int(len(joint_pass_dec)),
            "joint_g1_and_aa_3sig": int(len(joint_pass_aa)),
        },
        "critical_tradeoff_exp_plus_N55": {
            "Ms_blue_onset_c2": Ms_blue_c2,
            "Ms_blue_onset_c6": Ms_blue_c6,
            "r_st_55": r_st_55,
            "r_at_blue_onset_55": r_at_blue_onset_55,
            "Ms_r_3sig_c2": Ms_r_3sig_c2,
            "Ms_r_3sig_c6": Ms_r_3sig_c6,
            "d_ln_omega_decigo_d_xT": coeff_xT_dec,
        },
        "nonmonotonic_bonus_decigo_viable_count": int(
            len(bonus_df[bonus_df["decigo_detect"] & bonus_df["lvk_ok"]])
        ),
    }

    with open("idg_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved: starobinsky_baseline.csv, idg_scan_results.csv, idg_nonmonotonic_bonus.csv, idg_summary.json")


if __name__ == "__main__":
    main()
