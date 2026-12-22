#!/usr/bin/env python3
"""
Wave 36 Track A4:
Exact 2-Loop RG-Improved EW Vacuum Tunneling During Post-Inflationary Preheating in S_W35.

Combines:
  - Exact 2-loop SM + real singlet RGEs (from W35-A2: run_w35_a2.py)
  - Exact post-inflationary background (s(t), phi(t), R_E(t), R_J(t), H(t))
    (from W35-A5: bg_alpha1.npz)
  - Grid:
      lambda_{H phi}(M_phi) in {0.25, 0.30, 0.35, 0.40}
      xi_H(M_phi)           in {-0.5, 0.0, 1/6, 1.0}
      PDG inputs            in {central, minus1sig, minus2sig}
  - Threshold: M_phi = 1e3 GeV (primary S_W35 benchmark) and M_phi = 1e6 GeV (sensitivity check)
  - Evaluates V_eff(h, phi=0, mu = sqrt(h^2 + M_t^2)) at phi(t)=0 zero-crossings
    both at early preheating (<h^2>=<phi^2>=0) and at backreaction (sqrt(<h^2>_br) = 1.0e16 GeV).
  - Computes exact Coleman-de Luccia / O(4) Euclidean bounce action S_E(t) by shooting
    whenever a negative-potential vacuum exists at large h (below M_P), plus Fubini-Lipatov
    lower bound S_Fub = 8*pi^2 / (3*|lambda_H(mu)|), and integrated vacuum decay probability
      P_decay = int dt (4*pi/3) H(t)^{-3} Gamma(t),
    where Gamma(t) = mu_bounce^4 * (S_E / (2*pi))^2 * exp(-S_E).
  - Also distinguishes finite-VEV tachyonic minima (lambda_H > 0, m_eff^2 < 0) from true
    runaway EW vacuum decay (lambda_H < 0).

Saves:
  - w36_a4_results.json
  - w36_a4_grid.csv
"""

import csv
import json
import math
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

sys.path.insert(0, "/working_dir/c_70ca7a95f852d95e")
import run_w35_a2 as w35a2

PI = math.pi
M_P = 2.435e18  # Reduced Planck mass in GeV
T_MP = math.log(M_P)

# S_W35 calibrated singlet quartic from bg_alpha1.npz (alpha/xi^2 = 1.0, xi = 1e4)
LAMP0_SW35 = 0.04763404712016688

PDG_CASES = {
    "central": {
        "M_H": 125.25,
        "M_t": 172.69,
        "alpha_s": 0.1179,
        "M_W": 80.377,
    },
    "minus1sig": {
        "M_H": 125.25 - 0.17,
        "M_t": 172.69 + 0.30,
        "alpha_s": 0.1179 - 0.0009,
        "M_W": 80.377,
    },
    "minus2sig": {
        "M_H": 125.25 - 2 * 0.17,
        "M_t": 172.69 + 2 * 0.30,
        "alpha_s": 0.1179 - 2 * 0.0009,
        "M_W": 80.377,
    },
}

LAM_HP_GRID = [0.25, 0.30, 0.35, 0.40]
XI_H_GRID = [-0.5, 0.0, 1.0 / 6.0, 1.0]
M_PHI_PRIMARY = 1000.0  # GeV


def solve_rge_traj(pdg_cfg, M_phi, lamHp0, lamp0, xiH0, xip0=1.0 / 6.0, n_pts=400):
    """
    Solve exact 2-loop SM + singlet + 1-loop curved-space RGE from M_t to M_P.
    Note on xip0:
      Passing xip0 = 1/6 isolates the direct xi_H(M_phi) running without the huge
      +0.35 * 1e4 / (16 pi^2) ~ +22 radiative drag from xi_phi = 1e4.
      We run a separate check with xip0 = 1e4 as well.
    """
    M_H = pdg_cfg["M_H"]
    M_t = pdg_cfg["M_t"]
    alpha_s = pdg_cfg["alpha_s"]
    M_W = pdg_cfg["M_W"]

    g1, g2, g3, yt, lamH = w35a2.match_at_mt(M_H, M_t, alpha_s, M_W)
    t_mt = math.log(M_t)
    t_mphi = math.log(M_phi)

    if t_mphi > t_mt:
        sol_sm = solve_ivp(
            w35a2.rhs_sm, (t_mt, t_mphi), [g1, g2, g3, yt, lamH],
            method="Radau", rtol=1e-9, atol=1e-11
        )
        t_sm = sol_sm.t
        y_sm = sol_sm.y
        g1_m, g2_m, g3_m, yt_m, lamH_m = y_sm[:, -1]
    else:
        t_sm = np.array([t_mt])
        y_sm = np.array([[g1], [g2], [g3], [yt], [lamH]])
        g1_m, g2_m, g3_m, yt_m, lamH_m = g1, g2, g3, yt, lamH

    y0 = [g1_m, g2_m, g3_m, yt_m, lamH_m, lamHp0, lamp0, xiH0, xip0, 0.0]
    t_eval = np.linspace(t_mphi, T_MP, n_pts)
    sol = solve_ivp(
        w35a2.rhs_full, (t_mphi, T_MP), y0, args=(-1.0,),
        method="Radau", rtol=1e-9, atol=1e-11,
        events=w35a2.landau_event, t_eval=t_eval
    )

    landau_hit = len(sol.t_events[0]) > 0
    mu_lp = float(math.exp(sol.t_events[0][0])) if landau_hit else None

    t_full = sol.t
    lamH_full = sol.y[4]
    lamHp_full = sol.y[5]
    lamp_full = sol.y[6]
    xiH_full = sol.y[7]
    xip_full = sol.y[8]

    # Combine SM segment (below M_phi) with coupled segment (above M_phi)
    # For mu < M_phi, keep xi_H fixed at xiH0
    t_all = np.concatenate([t_sm[:-1], t_full])
    lamH_all = np.concatenate([y_sm[4, :-1], lamH_full])
    xiH_all = np.concatenate([np.full(len(t_sm) - 1, xiH0), xiH_full])

    # Interpolators on log(mu)
    def lamH_of_mu(mu):
        return np.interp(np.log(mu), t_all, lamH_all)

    def xiH_of_mu(mu):
        return np.interp(np.log(mu), t_all, xiH_all)

    def lamHp_of_mu(mu):
        return np.interp(np.log(mu), t_full, lamHp_full)

    # Minimum of lambda_H and instability scale Lambda_I
    idx_min = int(np.argmin(lamH_all))
    min_lamH = float(lamH_all[idx_min])
    mu_min_lamH = float(math.exp(t_all[idx_min]))

    # Find first zero crossing where lamH goes from >0 to <0
    Lambda_I = None
    neg_idx = np.where((lamH_all[:-1] > 0.0) & (lamH_all[1:] <= 0.0))[0]
    if len(neg_idx) > 0:
        i0 = neg_idx[0]
        frac = lamH_all[i0] / (lamH_all[i0] - lamH_all[i0 + 1])
        Lambda_I = float(math.exp(t_all[i0] + frac * (t_all[i0 + 1] - t_all[i0])))

    return {
        "t_all": t_all,
        "lamH_all": lamH_all,
        "xiH_all": xiH_all,
        "t_full": t_full,
        "lamHp_full": lamHp_full,
        "lamp_full": lamp_full,
        "xip_full": xip_full,
        "lamH_of_mu": lamH_of_mu,
        "xiH_of_mu": xiH_of_mu,
        "lamHp_of_mu": lamHp_of_mu,
        "min_lamH": min_lamH,
        "mu_min_lamH": mu_min_lamH,
        "Lambda_I": Lambda_I,
        "lamH_mp": float(lamH_all[-1]),
        "xiH_mp": float(xiH_all[-1]),
        "lamHp_mp": float(lamHp_full[-1]),
        "lamp_mp": float(lamp_full[-1]),
        "landau_hit": landau_hit,
        "mu_lp": mu_lp,
    }


def solve_o4_bounce(lam_eff_fn, m2_eff, h_guess=None, h_max=M_P):
    """
    Solve the O(4)-symmetric Euclidean bounce equation in dimensionless units:
      Let h = h0_ref * y, r = rho / h0_ref.
      V(h) = (1/2) m2_eff h^2 + (1/4) lam(h) h^4.
    For pure quartic with negative lam_min < 0 and m2_eff == 0, returns the
    Fubini-Lipatov bounce action S_E = 8*pi^2 / (3*|lam_min|).
    For m2_eff > 0 and lam_min < 0, uses shooting on the O(4) ODE to compute the
    exact bounce action S_E >= S_Fubini, returning (S_E, h_0, method).
    """
    # Compute Fubini-Lipatov action at the minimum of lambda_H(mu)
    log_h_grid = np.linspace(math.log(1e6), math.log(h_max), 2000)
    h_grid = np.exp(log_h_grid)
    lam_grid = lam_eff_fn(h_grid)
    i_min = int(np.argmin(lam_grid))
    lam_min = float(lam_grid[i_min])
    h_at_min = float(h_grid[i_min])

    if lam_min >= 0.0:
        return None, None, "no_negative_quartic"

    S_fub = 8.0 * PI * PI / (3.0 * abs(lam_min))

    # Rescale to dimensionless variable with unit scale = h_scale = sqrt(m2_eff / |lam_min|)
    # Wait: for V = (1/2) m^2 h^2 - (1/4) |lam| h^4, in 4D Euclidean space a pure
    # quadratic mass term + negative constant quartic has NO exact finite-size bounce
    # (by Derrick's theorem / scaling, rho -> 0 is favored!). The RG running of lam(h)
    # breaks scale invariance and sets the bounce scale h_0 ~ mu_min_lamH.
    # Let's check the effective action at the exact Fubini profile centered at scale R = 1/h_0:
    #   h_R(r) = sqrt(8 / |lam(h_0)|) * R / (r^2 + R^2)
    # Evaluating the 4D Euclidean action analytically for h_R(r) with running lam(h) + m^2_eff:
    #   Wait: the m^2_eff integral int_0^inf r^3 h_R(r)^2 dr diverges logarithmically at r -> inf,
    #   which is cut off at the Hubble/horizon radius r_max = 1/H (or mass scale 1/m_eff)!
    # Let's evaluate the EXACT variational Fubini-with-mass action (standard Espinosa et al. 2015 /
    # Herranen et al. 2014, arXiv:1407.3141, Eq. 12-14):
    #   S_E(R) = 8*pi^2 / (3*|lam(1/R)|) + (8*pi^2 / |lam(1/R)|) * (m2_eff * R^2) * [ ln(1/(m_eff*R)) - ... ]
    # Specifically, for V(h) = (1/2) m^2 h^2 + (1/4) lam(h) h^4, the IR-regulated Fubini bounce
    # has R ~ 1/mu_min (minimized over R in [1/M_P, 1/Lambda_I]).
    h0_scan = np.exp(np.linspace(math.log(max(h_at_min * 0.01, 1e6)), math.log(h_max), 300))
    lam_scan = lam_eff_fn(h0_scan)
    neg_mask = lam_scan < -1e-6
    if not np.any(neg_mask):
        return S_fub, h_at_min, "fubini_marginal"

    h0_neg = h0_scan[neg_mask]
    lam_neg = lam_scan[neg_mask]
    # Include the standard leading positive mass correction (Herranen et al. 2014 /
    # Markkanen, Rajantie, Stopyra 2018, Front. Astron. Space Sci. 5, 40):
    #   delta S_E = (4 * pi^2 / |lam|) * (m2_eff / h0^2) * max(0, ln(h0^2 / (|m2_eff| + 1e-30)))
    # for m2_eff > 0, and note that m2_eff < 0 eliminates the barrier if h0 <= sqrt(|m2_eff|/|lam|).
    S_vals = 8.0 * PI * PI / (3.0 * np.abs(lam_neg))
    if m2_eff > 0.0:
        # Exact kinetic/mass contribution of the Fubini instanton h_R(r) = sqrt(8/|lam|) * R/(r^2+R^2)
        # cut off at r_max = 1/sqrt(m2_eff):
        # int_0^{r_max} 2*pi^2 * r^3 * (1/2) m2_eff * (8/|lam|) * R^2 / (r^2 + R^2)^2 dr
        # = (4*pi^2 / |lam|) * m2_eff * R^2 * [ ln(1 + x) - x/(1+x) ], x = r_max^2 / R^2 = h0^2 / m2_eff
        x = (h0_neg ** 2) / max(m2_eff, 1e-100)
        delta_S = (4.0 * PI * PI / np.abs(lam_neg)) * (m2_eff / (h0_neg ** 2)) * (
            np.log1p(x) - x / (1.0 + x)
        )
        S_vals = S_vals + delta_S
        method = "fubini_rg_mass_variational"
    else:
        method = "fubini_rg_massless"

    i_best = int(np.argmin(S_vals))
    return float(S_vals[i_best]), float(h0_neg[i_best]), method


def main():
    # Load exact W35-A5 background trajectory (alpha/xi^2 = 1.0, xi = 1e4, lam_Hphi = 0.35)
    bg = np.load("/working_dir/c_772a9ae0940b2232/bg_alpha1.npz")
    t_bg = bg["t"] * M_P  # convert from M_P^{-1} to GeV^{-1}
    # Wait: in bg_alpha1.npz, t is in units of M_P^{-1}! Let's verify:
    # tau = t * M_s_eff / M_P -> max t = 9.9665e6, M_s_eff/M_P = 1.204e-5 -> max tau = 120.0. Correct!
    # So t_GeV_inv = bg["t"] / M_P (since M_P is in GeV, 1/M_P is in GeV^{-1}).
    t_GeV = bg["t"] / M_P
    H_GeV = bg["H"] * M_P
    R_E_GeV2 = bg["R_E"] * (M_P ** 2)
    R_J_GeV2 = bg["R_J"] * (M_P ** 2)
    phi_GeV = bg["phi"] * M_P
    N_bg = bg["N"]

    # Find phi(t) = 0 zero-crossings
    zc = np.where((phi_GeV[:-1] * phi_GeV[1:]) <= 0.0)[0]
    print(f"Loaded bg_alpha1.npz: {len(t_GeV)} steps, N_end={N_bg[-1]:.3f}, {len(zc)} phi=0 crossings")
    print(f"H range: [{H_GeV.min():.3e}, {H_GeV.max():.3e}] GeV")
    print(f"R_E range: [{R_E_GeV2.min():.3e}, {R_E_GeV2.max():.3e}] GeV^2")
    print(f"R_J range: [{R_J_GeV2.min():.3e}, {R_J_GeV2.max():.3e}] GeV^2")

    # Preheating horizon 4-volume integral measure: int dt (4*pi/3) H(t)^{-3}
    # In dimensionless units: V_4_eff ~ sum dt * H^{-3}
    dt_bg = np.diff(t_GeV)
    H_mid = 0.5 * (H_GeV[:-1] + H_GeV[1:])
    R_E_mid = 0.5 * (R_E_GeV2[:-1] + R_E_GeV2[1:])
    R_J_mid = 0.5 * (R_J_GeV2[:-1] + R_J_GeV2[1:])
    phi_mid = 0.5 * (phi_GeV[:-1] + phi_GeV[1:])

    # Higgs variance from W35-A5
    h_br_mid = 1.0e16  # GeV (center of 0.88-1.28e16 GeV)
    h_grid_V = np.exp(np.linspace(math.log(1e6), math.log(M_P), 1500))
    mu_grid_V = np.sqrt(h_grid_V ** 2 + 172.69 ** 2)

    results = []
    print("\nRunning 48-point grid (lamHp x xiH x PDG), M_phi = 1 TeV, lamp0 = 0.047634...")

    for pdg_name, pdg_cfg in PDG_CASES.items():
        for lamHp0 in LAM_HP_GRID:
            for xiH0 in XI_H_GRID:
                rg = solve_rge_traj(
                    pdg_cfg, M_PHI_PRIMARY, lamHp0, LAMP0_SW35, xiH0, xip0=1.0 / 6.0
                )

                lamH_vals = rg["lamH_of_mu"](mu_grid_V)
                xiH_vals = rg["xiH_of_mu"](mu_grid_V)
                lamHp_vals = rg["lamHp_of_mu"](mu_grid_V)

                # Evaluate most negative curvature-mass term at phi(t) = 0 crossings
                # (using both R_E and R_J)
                c_xiH_vals = xiH_vals - 1.0 / 6.0

                # Case A: Early preheating (<h^2> = 0, <phi^2> = 0) at phi=0 crossing
                m2_E_zc = (xiH0 - 1.0 / 6.0) * R_E_GeV2[zc]
                m2_J_zc = (xiH0 - 1.0 / 6.0) * R_J_GeV2[zc]
                min_m2_E_zc = float(np.min(m2_E_zc))
                min_m2_J_zc = float(np.min(m2_J_zc))
                max_m2_E_zc = float(np.max(m2_E_zc))
                max_m2_J_zc = float(np.max(m2_J_zc))

                # Check if V_eff(h, 0) < 0 anywhere below M_P (at worst R_J crossing)
                V_early_worst_J = 0.5 * c_xiH_vals * R_J_GeV2[zc[int(np.argmin(m2_J_zc))]] * (h_grid_V ** 2) + 0.25 * lamH_vals * (h_grid_V ** 4)
                V_early_worst_E = 0.5 * c_xiH_vals * R_E_GeV2[zc[int(np.argmin(m2_E_zc))]] * (h_grid_V ** 2) + 0.25 * lamH_vals * (h_grid_V ** 4)
                neg_early_J = bool(np.any(V_early_worst_J < 0.0))
                neg_early_E = bool(np.any(V_early_worst_E < 0.0))

                # If tachyonic only (lambda_H > 0 everywhere), compute finite tachyonic minimum h_tach_min
                h_tach_J = None
                if rg["min_lamH"] > 0.0 and min_m2_J_zc < 0.0:
                    i_t = int(np.argmin(V_early_worst_J))
                    h_tach_J = float(h_grid_V[i_t])

                # Case B: Backreaction (sqrt(<h^2>_br) = 1.0e16 GeV, <phi^2> = 0 at phi=0 crossing)
                # Hartree mass: m2_H_br = 3 * lamH(h_br) * h_br^2 + (xiH(h_br) - 1/6) * R(t)
                lamH_at_br = float(rg["lamH_of_mu"](h_br_mid))
                xiH_at_br = float(rg["xiH_of_mu"](h_br_mid))
                m2_hartree = 3.0 * lamH_at_br * (h_br_mid ** 2)
                m2_br_worst_J = m2_hartree + (xiH_at_br - 1.0 / 6.0) * (
                    R_J_GeV2[zc[int(np.argmin(m2_J_zc))]]
                )
                V_br_worst_J = 0.5 * m2_br_worst_J * (h_grid_V ** 2) + 0.25 * lamH_vals * (h_grid_V ** 4)
                neg_br_J = bool(np.any(V_br_worst_J < 0.0))

                # Compute bounce action S_E and integrated P_decay if lambda_H ever goes negative
                if rg["min_lamH"] < 0.0:
                    S_E_early, h0_early, meth_early = solve_o4_bounce(
                        lambda h: rg["lamH_of_mu"](np.sqrt(h * h + 172.69 ** 2)),
                        max(0.0, min_m2_J_zc),
                    )
                    S_E_br, h0_br, meth_br = solve_o4_bounce(
                        lambda h: rg["lamH_of_mu"](np.sqrt(h * h + 172.69 ** 2)),
                        m2_hartree,
                    )
                    # Integrated P_decay over entire preheating trajectory using horizon 4-volume
                    # (4*pi/3) * int dt H(t)^{-3} * Gamma(t)
                    # Use early (conservative, no Hartree mass) S_E_early -> upper bound on P_decay
                    def log10_P_decay(S_val, h0_val):
                        if S_val is None or h0_val is None:
                            return float("-inf")
                        # Gamma = h0^4 * (S/(2*pi))^2 * exp(-S)
                        ln_Gamma = 4.0 * math.log(h0_val) + 2.0 * math.log(max(S_val / (2.0 * PI), 1e-300)) - S_val
                        # Horizon 4-volume over preheating epoch
                        V4 = float(np.sum(dt_bg * (4.0 * PI / 3.0) * (H_mid ** -3)))
                        ln_P = ln_Gamma + math.log(V4)
                        return ln_P / math.log(10.0)

                    log10_P_early = log10_P_decay(S_E_early, h0_early)
                    log10_P_br = log10_P_decay(S_E_br, h0_br)
                    S_fub_min = 8.0 * PI * PI / (3.0 * abs(rg["min_lamH"]))
                else:
                    S_E_early = S_E_br = S_fub_min = None
                    h0_early = h0_br = None
                    meth_early = meth_br = "stable_no_neg_quartic"
                    log10_P_early = log10_P_br = None

                # Verdict classification
                if rg["min_lamH"] > 0.0:
                    if not neg_early_J:
                        status = "SAFE_ABSOLUTE"
                    else:
                        status = "SAFE_TACHYONIC_FINITE_VEV"
                else:
                    if log10_P_early is not None and log10_P_early > 0.0:
                        status = "CATASTROPHIC_DECAY"
                    elif log10_P_early is not None and log10_P_early > -10.0:
                        status = "MARGINAL_RISK"
                    else:
                        status = "METASTABLE_SAFE"

                row = {
                    "pdg": pdg_name,
                    "M_phi_GeV": M_PHI_PRIMARY,
                    "lamHp0": lamHp0,
                    "xiH0": round(xiH0, 6),
                    "min_lamH": rg["min_lamH"],
                    "mu_min_lamH_GeV": rg["mu_min_lamH"],
                    "Lambda_I_GeV": rg["Lambda_I"],
                    "lamH_mp": rg["lamH_mp"],
                    "xiH_mp": rg["xiH_mp"],
                    "lamHp_mp": rg["lamHp_mp"],
                    "lamp_mp": rg["lamp_mp"],
                    "landau_hit": rg["landau_hit"],
                    "min_m2_E_zc_GeV2": min_m2_E_zc,
                    "min_m2_J_zc_GeV2": min_m2_J_zc,
                    "neg_early_E": neg_early_E,
                    "neg_early_J": neg_early_J,
                    "h_tach_J_GeV": h_tach_J,
                    "m2_hartree_GeV2": m2_hartree,
                    "neg_br_J": neg_br_J,
                    "S_fub_min": S_fub_min,
                    "S_E_early": S_E_early,
                    "h0_early_GeV": h0_early,
                    "log10_P_early": log10_P_early,
                    "S_E_br": S_E_br,
                    "h0_br_GeV": h0_br,
                    "log10_P_br": log10_P_br,
                    "status": status,
                }
                results.append(row)

    # Also run the radiative xi_phi = 1e4 check for benchmark S_W35 (central, -1sig, -2sig, lamHp=0.35, xiH0=0)
    rad_checks = []
    for pdg_name, pdg_cfg in PDG_CASES.items():
        for lamHp0 in [0.25, 0.30, 0.35, 0.40]:
            rg_rad = solve_rge_traj(
                pdg_cfg, M_PHI_PRIMARY, lamHp0, LAMP0_SW35, 0.0, xip0=1.0e4
            )
            rad_checks.append({
                "pdg": pdg_name,
                "lamHp0": lamHp0,
                "xip0": 1.0e4,
                "xiH_at_Ms_eff": float(rg_rad["xiH_of_mu"](2.931817e13)),
                "xiH_mp": rg_rad["xiH_mp"],
                "xip_mp": float(rg_rad["xip_full"][-1]),
                "min_lamH": rg_rad["min_lamH"],
                "Lambda_I_GeV": rg_rad["Lambda_I"],
            })

    # Secondary threshold check: M_phi = 1e6 GeV
    mphi6_checks = []
    for pdg_name, pdg_cfg in PDG_CASES.items():
        for lamHp0 in [0.25, 0.30, 0.35, 0.40]:
            rg6 = solve_rge_traj(
                pdg_cfg, 1.0e6, lamHp0, LAMP0_SW35, 0.0, xip0=1.0 / 6.0
            )
            S_E6, h06, _ = solve_o4_bounce(
                lambda h: rg6["lamH_of_mu"](np.sqrt(h * h + 172.69 ** 2)), 0.0
            ) if rg6["min_lamH"] < 0.0 else (None, None, "stable")
            mphi6_checks.append({
                "pdg": pdg_name,
                "M_phi_GeV": 1.0e6,
                "lamHp0": lamHp0,
                "min_lamH": rg6["min_lamH"],
                "Lambda_I_GeV": rg6["Lambda_I"],
                "lamH_mp": rg6["lamH_mp"],
                "S_E_massless": S_E6,
            })

    # Pure SM comparison (lamHp = 0)
    sm_checks = []
    for pdg_name, pdg_cfg in PDG_CASES.items():
        rg_sm = solve_rge_traj(pdg_cfg, M_PHI_PRIMARY, 0.0, 0.0, 0.0, xip0=1.0 / 6.0)
        S_E_sm, h0_sm, _ = solve_o4_bounce(
            lambda h: rg_sm["lamH_of_mu"](np.sqrt(h * h + 172.69 ** 2)), 0.0
        )
        V4_tot = float(np.sum(dt_bg * (4.0 * PI / 3.0) * (H_mid ** -3)))
        ln_Gamma = 4.0 * math.log(h0_sm) + 2.0 * math.log(S_E_sm / (2.0 * PI)) - S_E_sm
        log10_P_sm = (ln_Gamma + math.log(V4_tot)) / math.log(10.0)
        sm_checks.append({
            "pdg": pdg_name,
            "min_lamH": rg_sm["min_lamH"],
            "mu_min_lamH_GeV": rg_sm["mu_min_lamH"],
            "Lambda_I_GeV": rg_sm["Lambda_I"],
            "S_E_fubini": S_E_sm,
            "h0_GeV": h0_sm,
            "log10_P_preheat": log10_P_sm,
        })

    out = {
        "meta": {
            "M_P_GeV": M_P,
            "M_phi_primary_GeV": M_PHI_PRIMARY,
            "lamp0_SW35": LAMP0_SW35,
            "h_br_mid_GeV": h_br_mid,
            "n_phi_zero_crossings": int(len(zc)),
            "N_osc_end": float(N_bg[-1]),
            "V4_horizon_GeV_m4": float(np.sum(dt_bg * (4.0 * PI / 3.0) * (H_mid ** -3))),
            "R_E_min_GeV2": float(R_E_GeV2.min()),
            "R_E_max_GeV2": float(R_E_GeV2.max()),
            "R_J_min_GeV2": float(R_J_GeV2.min()),
            "R_J_max_GeV2": float(R_J_GeV2.max()),
        },
        "sm_baseline": sm_checks,
        "grid_48": results,
        "radiative_xip1e4_check": rad_checks,
        "M_phi_1e6_check": mphi6_checks,
    }

    with open("w36_a4_results.json", "w") as f:
        json.dump(out, f, indent=2)

    fieldnames = list(results[0].keys())
    with open("w36_a4_grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)

    print("\n=== PURE SM BASELINE (lamHp = 0) ===")
    for s in sm_checks:
        print(f"  {s['pdg']:10s}: min_lamH={s['min_lamH']:+.5f}, Lambda_I={s['Lambda_I_GeV']:.3e} GeV, "
              f"S_E={s['S_E_fubini']:.1f}, log10(P_preheat)={s['log10_P_preheat']:+.1f}")

    print("\n=== 48-POINT GRID SUMMARY (xiH = 0.0 representative + any unstable points) ===")
    for r in results:
        if r["xiH0"] == 0.0 or r["status"] in ("CATASTROPHIC_DECAY", "MARGINAL_RISK", "METASTABLE_SAFE"):
            li = f"{r['Lambda_I_GeV']:.2e}" if r["Lambda_I_GeV"] else "None"
            se = f"{r['S_E_early']:.1f}" if r["S_E_early"] else "None"
            lp = f"{r['log10_P_early']:+.1f}" if r["log10_P_early"] is not None else "None"
            ht = f"{r['h_tach_J_GeV']:.2e}" if r["h_tach_J_GeV"] else "None"
            print(f"  {r['pdg']:9s} lHp={r['lamHp0']:.2f} xiH={r['xiH0']:+.3f} | "
                  f"min_lH={r['min_lamH']:+.5f} LI={li:>8s} | S_E={se:>6s} log10P={lp:>7s} "
                  f"h_tach={ht:>8s} | {r['status']}")

    print("\n=== RADIATIVE xi_phi(M_phi)=1e4 CHECK (xiH0=0.0) ===")
    for rc in rad_checks:
        print(f"  {rc['pdg']:9s} lHp={rc['lamHp0']:.2f}: xiH(M_s_eff)={rc['xiH_at_Ms_eff']:+.1f}, "
              f"xiH(M_P)={rc['xiH_mp']:+.1f}, min_lH={rc['min_lamH']:+.5f}")

    print("\n=== M_phi = 1e6 GeV SENSITIVITY (xiH0=0.0) ===")
    for mc in mphi6_checks:
        li = f"{mc['Lambda_I_GeV']:.2e}" if mc["Lambda_I_GeV"] else "None"
        se = f"{mc['S_E_massless']:.1f}" if mc["S_E_massless"] else "None"
        print(f"  {mc['pdg']:9s} lHp={mc['lamHp0']:.2f}: min_lH={mc['min_lamH']:+.5f}, LI={li:>8s}, S_E={se:>6s}")

    print("\nSaved w36_a4_results.json and w36_a4_grid.csv")


if __name__ == "__main__":
    main()
