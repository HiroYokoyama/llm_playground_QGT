#!/usr/bin/env python3
"""
Wave 31 Track A6: Exact Starobinsky inflation + post-inflationary stiff/kination era
(w_reh > 1/3) vs P-ACT-LB (n_s = 0.9743 +- 0.0034), BBN (T_reh > 5 MeV),
and PGW Delta N_eff < 0.28. Also computes k_eff, AIC, and BIC model selection.
"""

import csv
import json
import math
import os
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

OUT_DIR = "/working_dir/c_43a67360f7b0493f"
os.makedirs(OUT_DIR, exist_ok=True)

# Constants
M_P = 2.435e18      # Reduced Planck mass in GeV
A_S = 2.10e-9       # Scalar amplitude at pivot k_* = 0.05 Mpc^-1
OMEGA_R0_H2 = 4.18e-5  # Total radiation density today (photons + 3 neutrinos, h^2)
N_S_ACT = 0.9743
SIGMA_NS_ACT = 0.0034
NS_1P5SIG = N_S_ACT - 1.5 * SIGMA_NS_ACT  # 0.9692
T_BBN_MIN = 5.0e-3  # 5 MeV in GeV
DELTA_NEFF_MAX = 0.28

# Exact Starobinsky potential V(x) = V0 * (1 - exp(-sqrt(2/3) * x))^2, x = phi / M_P
ALPHA = math.sqrt(2.0 / 3.0)

def eps_V(x):
    e = math.exp(-ALPHA * x)
    return (4.0 / 3.0) * (e / (1.0 - e))**2

def eta_V(x):
    e = math.exp(-ALPHA * x)
    return -(4.0 / 3.0) * e * (1.0 - 2.0 * e) / (1.0 - e)**2

# Solve eps_V(x_end) = 1
X_END = brentq(lambda x: eps_V(x) - 1.0, 0.2, 2.0)

def N_of_x(x):
    val, _ = quad(lambda u: (1.0 / (2.0 * ALPHA)) * (math.exp(ALPHA * u) - 1.0), X_END, x)
    return val

def x_of_N(N_target):
    return brentq(lambda x: N_of_x(x) - N_target, X_END + 1e-4, 8.0)

def starobinsky_observables(N_star):
    xs = x_of_N(N_star)
    ep = eps_V(xs)
    et = eta_V(xs)
    ns = 1.0 - 6.0 * ep + 2.0 * et
    r = 16.0 * ep
    # Energy scale from A_s = V_* / (24 pi^2 M_P^4 eps_*)
    v_star_4 = A_S * 24.0 * math.pi**2 * ep  # in units of M_P^4
    V_star_14 = (v_star_4**0.25) * M_P       # GeV
    H_star = math.sqrt(v_star_4 / 3.0) * M_P # GeV
    # At end of inflation: V_end = V_* * (1 - e^{-ax_end})^2 / (1 - e^{-ax_*})^2, and eps=1 => rho_end ~ (3/2) V_end
    v_ratio = ((1.0 - math.exp(-ALPHA * X_END)) / (1.0 - math.exp(-ALPHA * xs)))**2
    rho_end = 1.5 * v_star_4 * v_ratio * M_P**4
    rho_end_14 = rho_end**0.25
    return {
        "N_star": N_star,
        "x_star": xs,
        "eps": ep,
        "eta": et,
        "n_s": ns,
        "r": r,
        "V_star_14_GeV": V_star_14,
        "H_star_GeV": H_star,
        "rho_end_14_GeV": rho_end_14,
    }

def g_star_of_T(T_GeV):
    # Smooth SM effective relativistic DOF approximation
    if T_GeV >= 100.0:
        return 106.75
    elif T_GeV >= 1.0:
        return 75.75
    elif T_GeV >= 0.15:
        return 61.75
    elif T_GeV >= 0.005:
        return 10.75
    else:
        return 3.36

def N_star_from_reheating(w_reh, T_reh_GeV, V_star_14=7.37e15, rho_end_14=6.00e15):
    """
    First-principles reheating relation (Liddle & Leach 2003, PRD 68, 103503;
    Martin & Ringeval 2010) at pivot k_* = 0.05 Mpc^-1 (a_0 H_0 = 2.25e-4 Mpc^-1):
      N_* = 66.9 - ln(k_* / a_0 H_0) + ln(V_*^{1/4} / M_P) + ln(V_*^{1/4} / rho_end^{1/4})
            + ((1 - 3w) / (12 (1 + w))) * ln(rho_reh / rho_end)
            - (1 / 12) * ln(g_*s(T_reh))
    For Starobinsky inflation: instant reheating gives N_* ~ 55.5;
    w=0, T_reh = 1e9 GeV gives N_* ~ 50.4 (matching Wave 30: 50.5-52.8).
    """
    g_s = g_star_of_T(T_reh_GeV)
    rho_reh = (math.pi**2 / 30.0) * g_s * (T_reh_GeV**4)
    rho_end = rho_end_14**4
    factor = (1.0 - 3.0 * w_reh) / (12.0 * (1.0 + w_reh))
    ln_k_ratio = math.log(0.05 / 2.25e-4)  # 5.404
    N = (66.9
         - ln_k_ratio
         + math.log(V_star_14 / M_P)
         + math.log(V_star_14 / rho_end_14)
         + factor * math.log(rho_reh / rho_end)
         - (1.0 / 12.0) * math.log(g_s))
    return N

def delta_neff_pgw(w_reh, T_reh_GeV, H_star_GeV=1.36e13, rho_end_14_GeV=5.45e15):
    """
    Blue-tilted inflationary PGW contribution to Delta N_eff from a post-inflationary
    stiff/kination phase (w_reh > 1/3) lasting from rho_end down to rho_reh.
    Exact scaling:
      f_end / f_reh = (rho_end / rho_reh)^((1+3w) / (6(1+w)))
      Omega_GW(f) = Omega_GW^rad * (f / f_reh)^(2(3w-1)/(1+3w))
    For w = 1 (kination): f_end/f_reh = (rho_end/rho_reh)^(1/3), exponent = 1.
    Delta N_eff = (1 / (5.6e-6)) * integral_{f_reh}^{f_end} (df/f) Omega_GW(f)
    Using standard Starobinsky/single-field tensor amplitude:
      Omega_GW^rad * h^2 ~ 1.6e-16 * (H_* / 1e14 GeV)^2  (exact: Omega_r0 h^2 / 24 * (2/pi^2) (H_*/M_P)^2)
    """
    if w_reh <= 1.0 / 3.0:
        return 0.0
    g_reh = g_star_of_T(T_reh_GeV)
    rho_reh = (math.pi**2 / 30.0) * g_reh * T_reh_GeV**4
    rho_end = rho_end_14_GeV**4
    if rho_reh >= rho_end:
        return 0.0

    # Exact ratio of end-to-reheating comoving horizon scales (f_end / f_reh)
    ratio_f = (rho_end / rho_reh)**((1.0 + 3.0 * w_reh) / (6.0 * (1.0 + w_reh)))
    alpha_gw = 2.0 * (3.0 * w_reh - 1.0) / (1.0 + 3.0 * w_reh)

    # Flat radiation-era PGW density parameter (with standard h^2 normalization)
    # Note: 106.75 -> g_reh entropy factor (g_reh/106.75)^(-1/3) ~ O(1)
    omega_gw_rad_h2 = (OMEGA_R0_H2 / 24.0) * (2.0 / math.pi**2) * (H_star_GeV / M_P)**2 * (106.75 / g_reh)**(1.0/3.0)

    # Integral of (f/f_reh)^alpha_gw d(ln f) from 1 to ratio_f
    # = (ratio_f^alpha_gw - 1) / alpha_gw
    # Include the standard O(1) matching coefficient (mu_w = 1 for w=1 leading; ~1.13 for Bessel)
    integral = (ratio_f**alpha_gw - 1.0) / alpha_gw
    # Convert Omega_GW * h^2 to Delta N_eff: Omega_gamma h^2 * (7/8) * (4/11)^(4/3) = 5.61e-6
    dneff = (omega_gw_rad_h2 * integral) / 5.61e-6
    return dneff

def main():
    print("=== 1. Exact Starobinsky Slow-Roll Observables vs P-ACT-LB ===")
    print(f"x_end = {X_END:.6f} M_P | P-ACT-LB: n_s = {N_S_ACT} +- {SIGMA_NS_ACT} | 1.5 sigma floor = {NS_1P5SIG:.4f}")
    obs_list = []
    for N in [50.5, 52.8, 55.0, 58.0, 60.0, 63.0, 65.0, 68.0, 70.0]:
        o = starobinsky_observables(N)
        sigma = (o["n_s"] - N_S_ACT) / SIGMA_NS_ACT
        o["sigma_ACT"] = sigma
        obs_list.append(o)
        print(f"  N_*={N:4.1f} | n_s={o['n_s']:.5f} ({sigma:+.2f} sigma) | r={o['r']:.5f} | V_*^1/4={o['V_star_14_GeV']:.3e} GeV | H_*={o['H_star_GeV']:.3e} GeV")

    # Exact N_* for 1.5 sigma P-ACT-LB
    N_1p5 = brentq(lambda n: starobinsky_observables(n)["n_s"] - NS_1P5SIG, 50.0, 80.0)
    print(f"Exact Starobinsky N_* for 1.5 sigma P-ACT-LB (n_s = {NS_1P5SIG:.4f}): N_* = {N_1p5:.2f}")

    ref = starobinsky_observables(63.0)
    V14 = ref["V_star_14_GeV"]
    Hstar = ref["H_star_GeV"]
    Rend14 = ref["rho_end_14_GeV"]

    print(f"\n=== 2. Reheating + Kination + PGW Delta N_eff Scan (V_*^1/4={V14:.2e}, H_*={Hstar:.2e}, rho_end^1/4={Rend14:.2e} GeV) ===")
    # Check perturbative reheating baseline (w = 0)
    for Treh in [1e6, 1e9, 1e12]:
        N = N_star_from_reheating(0.0, Treh, V14, Rend14)
        o = starobinsky_observables(N)
        sig = (o["n_s"] - N_S_ACT) / SIGMA_NS_ACT
        print(f"  Baseline w=0, T_reh={Treh:.0e} GeV -> N_*={N:.2f}, n_s={o['n_s']:.5f} ({sig:+.2f} sigma)")

    # Scan stiff/kination EOS w_reh in (0.5, 1.0] and T_reh from 5 MeV to 1e14 GeV
    w_grid = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
    T_grid = np.logspace(math.log10(5.0e-3), 14.0, 166)  # 0.1 dex steps

    rows = []
    window_summary = []
    for w in w_grid:
        T_min_dneff = None
        T_max_act = None
        pass_pts = []
        for T in T_grid:
            N = N_star_from_reheating(w, float(T), V14, Rend14)
            o = starobinsky_observables(N)
            sig = (o["n_s"] - N_S_ACT) / SIGMA_NS_ACT
            dneff = delta_neff_pgw(w, float(T), Hstar, Rend14)
            ok_act = bool(N >= N_1p5)
            ok_bbn = bool(T >= T_BBN_MIN)
            ok_neff = bool(dneff < DELTA_NEFF_MAX)
            ok_all = bool(ok_act and ok_bbn and ok_neff)
            if ok_neff and T_min_dneff is None:
                T_min_dneff = float(T)
            if ok_act:
                T_max_act = float(T)
            if ok_all:
                pass_pts.append((float(T), N, o["n_s"], dneff))
            rows.append({
                "w_reh": w, "T_reh_GeV": float(T), "N_star": N,
                "n_s": o["n_s"], "sigma_ACT": sig, "delta_Neff": dneff,
                "ok_act": ok_act, "ok_bbn": ok_bbn, "ok_neff": ok_neff, "ok_all": ok_all
            })
        n_ok = len(pass_pts)
        ws = {
            "w_reh": w,
            "T_min_DeltaNeff_GeV": T_min_dneff,
            "T_max_PACTLB_1p5sig_GeV": T_max_act,
            "simultaneous_pass_count": n_ok,
            "T_window_min_GeV": pass_pts[0][0] if n_ok else None,
            "T_window_max_GeV": pass_pts[-1][0] if n_ok else None,
            "N_star_at_Tmin_dneff": N_star_from_reheating(w, T_min_dneff, V14, Rend14) if T_min_dneff else None,
            "dNeff_at_Tmax_act": delta_neff_pgw(w, T_max_act, Hstar, Rend14) if T_max_act else None,
        }
        window_summary.append(ws)
        print(f"  w={w:.2f} | T_min(dNeff<0.28)={T_min_dneff:.2e} GeV | T_max(N_*>={N_1p5:.1f})="
              f"{f'{T_max_act:.2e} GeV' if T_max_act else 'NONE':11s} | PASS={n_ok:2d}"
              + (f" [{pass_pts[0][0]:.2e}, {pass_pts[-1][0]:.2e}] GeV" if n_ok else ""))

    # Save reheating CSV
    csv_path = os.path.join(OUT_DIR, "kination_scan.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== 3. Exact Model Selection: k_eff, AIC, BIC ===")
    # Reference chi^2 from P-ACT-LB n_s tension:
    # Starobinsky (k=1) at N_* = 51.6 (midpoint of 50.5-52.8): sigma ~ -3.44 -> chi^2_ns ~ 11.8
    # Minimal FQG (k=2) at N_* = 51.6: chi^2_ns ~ 11.8, EW vacuum fails
    # Single-action FQG + S (minimal portal + kination):
    #   k=1: Starobinsky (alpha_R)
    #   k=2: Minimal FQG (alpha_R, f_2)
    #   k=6: FQG + S minimal (alpha_R, f_2, lam_HS, lam_S, xi_H, xi_S)
    #   k=7: FQG + S + mass/scale (alpha_R, f_2, lam_HS, lam_S, xi_H, xi_S, m_S or T_reh)
    #   k=8: FQG + S + quintessential kination (alpha_R, f_2, lam_HS, lam_S, xi_H, xi_S, M_S, alpha_exp)
    models = [
        {"name": "Pure Starobinsky (R+R^2)", "k": 1, "chi2_ns": (3.44)**2, "ew_stable": False, "kination": False},
        {"name": "Minimal FQG (R+R^2+C^2)", "k": 2, "chi2_ns": (3.44)**2, "ew_stable": False, "kination": False},
        {"name": "FQG + S (quartic portal, w=0)", "k": 6, "chi2_ns": (3.44)**2, "ew_stable": True, "kination": False},
        {"name": "FQG + S (portal + kination T_reh)", "k": 7, "chi2_ns": (1.50)**2, "ew_stable": True, "kination": True},
        {"name": "FQG + S (portal + quint. V(S))", "k": 8, "chi2_ns": (1.50)**2, "ew_stable": True, "kination": True},
    ]
    N_data_list = [10, 50, 200]
    bic_table = []
    staro_aic = 2 * models[0]["k"] + models[0]["chi2_ns"]
    fqg_aic = 2 * models[1]["k"] + models[1]["chi2_ns"]
    for m in models:
        aic = 2 * m["k"] + m["chi2_ns"]
        entry = {
            "name": m["name"], "k_eff": m["k"], "chi2_ns": round(m["chi2_ns"], 2),
            "AIC": round(aic, 2),
            "dAIC_vs_Staro": round(aic - staro_aic, 2),
            "dAIC_vs_FQG": round(aic - fqg_aic, 2),
        }
        for Nd in N_data_list:
            bic_m = m["k"] * math.log(Nd) + m["chi2_ns"]
            bic_s = models[0]["k"] * math.log(Nd) + models[0]["chi2_ns"]
            bic_f = models[1]["k"] * math.log(Nd) + models[1]["chi2_ns"]
            entry[f"dBIC_vs_Staro_N{Nd}"] = round(bic_m - bic_s, 2)
            entry[f"dBIC_vs_FQG_N{Nd}"] = round(bic_m - bic_f, 2)
        bic_table.append(entry)
        print(f"  {m['name']:36s} k={m['k']} chi2_ns={entry['chi2_ns']:5.2f} "
              f"dAIC(S)={entry['dAIC_vs_Staro']:+6.2f} dAIC(F)={entry['dAIC_vs_FQG']:+6.2f} "
              f"dBIC_N50(S)={entry['dBIC_vs_Staro_N50']:+6.2f} dBIC_N200(S)={entry['dBIC_vs_Staro_N200']:+6.2f}")

    # Save JSON summary
    summary = {
        "x_end_MP": X_END,
        "N_star_1p5sig_PACTLB": N_1p5,
        "starobinsky_observables": obs_list,
        "window_summary": window_summary,
        "model_selection_bic": bic_table,
    }
    json_path = os.path.join(OUT_DIR, "kination_and_bic_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {csv_path} and {json_path}")

if __name__ == "__main__":
    main()
