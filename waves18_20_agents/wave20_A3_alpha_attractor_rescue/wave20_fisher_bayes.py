"""
Wave 20 Agent 3 - Fisher & Bayesian Distinguishability Analysis (2026-2040)
Compares:
  - Standard Starobinsky R + R^2 (N_* in [50, 60])
  - Mechanism A: s-regulated AS R + R^2 Starobinsky (gamma = 1e-4, 5e-4)
  - Mechanism B: Minimal-coupling hyperbolic T-model alpha-attractor (alpha in {0.1, 1/3, 1.0, 3.0, 10.0})

Also runs a quick verification of the exact Mukhanov-Sasaki solver with corrected
de Sitter Bunch-Davies initial condition (1 + i/x_i) e^{i x_i}.
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from wave20_mech_b_alpha import solve_background, A_S_PLANCK


def verify_ms_corrected(alpha=1.0, N_star=55):
    bg = solve_background(alpha, n=1)
    N_arr, eps_arr, eta_arr, H_arr = bg["N"], bg["eps_arr"], bg["eta_arr"], bg["H_norm_arr"]
    N_exit = -N_star
    H_exit = float(np.interp(N_exit, N_arr, H_arr))

    def run_k(lnk):
        k_val = np.exp(lnk) * H_exit
        N_i = max(N_exit - np.log(40.0), bg["N_min"] + 0.2)
        N_f = min(N_exit + np.log(120.0), -0.5)
        eps_i = float(np.interp(N_i, N_arr, eps_arr))
        eta_i = float(np.interp(N_i, N_arr, eta_arr))
        H_i = float(np.interp(N_i, N_arr, H_arr))
        a_i = np.exp(N_i - N_exit)
        x_i = k_val / (a_i * H_i)

        # Exact de Sitter BD mode: u(x) = (1 + i/x) e^{i x} / sqrt(2 k)
        # du/dN = -x du/dx = (-i x + 1 + i/x) e^{i x} / sqrt(2 k)
        # R = u / z, dR/dN = (du/dN)/z - (z'/z) R, z'/z = 1 + 0.5*eta
        fac = 1.0 / (a_i * np.sqrt(4.0 * k_val * eps_i))
        R0 = (1.0 + 1j / x_i) * fac
        dR0 = ((-1j * x_i + 1.0 + 1j / x_i) - (1.0 + 0.5 * eta_i) * (1.0 + 1j / x_i)) * fac

        h_fac = 2.0 / (a_i * np.sqrt(2.0 * k_val))
        h0 = (1.0 + 1j / x_i) * h_fac
        dh0 = ((-1j * x_i + 1.0 + 1j / x_i) - (1.0 + 1j / x_i)) * h_fac

        y0 = np.array([R0.real, R0.imag, dR0.real, dR0.imag, h0.real, h0.imag, dh0.real, dh0.imag])

        def rhs(N, y):
            eps = float(np.interp(N, N_arr, eps_arr))
            eta = float(np.interp(N, N_arr, eta_arr))
            H_n = float(np.interp(N, N_arr, H_arr))
            x2 = (k_val * np.exp(N_exit - N) / H_n) ** 2
            Rr, Ri, dRr, dRi, hr, hi, dhr, dhi = y
            return [dRr, dRi, -(3 - eps + eta) * dRr - x2 * Rr, -(3 - eps + eta) * dRi - x2 * Ri,
                    dhr, dhi, -(3 - eps) * dhr - x2 * hr, -(3 - eps) * dhi - x2 * hi]

        sol = solve_ivp(rhs, (N_i, N_f), y0, method="RK45", rtol=1e-8, atol=1e-10)
        Rr, Ri, _, _, hr, hi, _, _ = sol.y[:, -1]
        PR = (k_val ** 3 / (2.0 * np.pi ** 2)) * (Rr ** 2 + Ri ** 2)
        PT = (k_val ** 3 / (np.pi ** 2)) * (hr ** 2 + hi ** 2)
        return PR, PT

    dlk = 0.25
    xs = np.array([-2, -1, 0, 1, 2]) * dlk
    lnPR = []
    for x in xs:
        pr, pt = run_k(x)
        lnPR.append(np.log(pr))
        if x == 0:
            PR_c, PT_c = pr, pt
    c = np.polyfit(xs, lnPR, 2)
    ns_ms = 1.0 + c[1]
    as_ms = 2.0 * c[0]
    r_ms = PT_c / PR_c

    eps = float(np.interp(N_exit, N_arr, eps_arr))
    eta = float(np.interp(N_exit, N_arr, eta_arr))
    dN = 0.2
    deta = (float(np.interp(N_exit + dN, N_arr, eta_arr)) - float(np.interp(N_exit - dN, N_arr, eta_arr))) / (2 * dN)
    ns_sr = 1.0 - 2.0 * eps - eta
    r_sr = 16.0 * eps
    as_sr = -2.0 * eps * eta - deta
    return {
        "n_s_MS": float(ns_ms), "n_s_SR": float(ns_sr),
        "r_MS": float(r_ms), "r_SR": float(r_sr),
        "alpha_s_MS": float(as_ms), "alpha_s_SR": float(as_sr),
    }


def main():
    print("=" * 86)
    print("0. CORRECTED EXACT MUKHANOV-SASAKI VERIFICATION (alpha=1.0, N_*=55)")
    print("=" * 86)
    chk = verify_ms_corrected(alpha=1.0, N_star=55)
    print(f"  n_s:     MS={chk['n_s_MS']:.6f} vs SR={chk['n_s_SR']:.6f} (diff={chk['n_s_MS']-chk['n_s_SR']:+.6f})")
    print(f"  r:       MS={chk['r_MS']:.6f} vs SR={chk['r_SR']:.6f} (rel={(chk['r_MS']/chk['r_SR']-1)*100:+.2f}%)")
    print(f"  alpha_s: MS={chk['alpha_s_MS']:.6f} vs SR={chk['alpha_s_SR']:.6f}")
    print()

    # Load Mechanism A observables
    with open("/working_dir/c_857885402c9fb04b/mech_a_results.json") as f:
        mech_a = json.load(f)

    # Exact background interpolators for Mechanism B (T-model n=1)
    alphas = [0.1, 1.0 / 3.0, 1.0, 3.0, 10.0]
    bgs = {a: solve_background(a, n=1) for a in alphas}

    def mech_b_obs(alpha, N_star):
        bg = bgs[alpha]
        eps = float(bg["eps"](-N_star))
        eta = float(bg["eta"](-N_star))
        dN = 0.2
        deta = (float(bg["eta"](-N_star + dN)) - float(bg["eta"](-N_star - dN))) / (2 * dN)
        ns = 1.0 - 2.0 * eps - eta
        r = 16.0 * eps
        as_ = -2.0 * eps * eta - deta
        return ns, r, as_

    # Reference fiducial: Pure Starobinsky N_* = 55
    ref = [row for row in mech_a["observables"] if row["model"] == "Pure Starobinsky" and row["N_star"] == 55][0]
    ns_ref, r_ref, as_ref = ref["n_s"], ref["r"], ref["alpha_s"]
    print(f"Fiducial Reference: Pure Starobinsky (N_* = 55) -> n_s={ns_ref:.5f}, r={r_ref:.6f}, alpha_s={as_ref:.6f}")
    print()

    # Experimental configurations (1-sigma uncertainties)
    configs = [
        ("LiteBIRD", 0.0035, 1.0e-3),
        ("CMB-S4+LB (base)", 0.0020, 5.0e-4),
        ("S4+LB+LSS (2040)", 0.0010, 5.0e-4),
    ]

    # Candidate models to test against Pure Starobinsky (N_* = 55)
    candidates = [
        ("AS-R2 (gam=1e-4)", "A", 1e-4),
        ("AS-R2 (gam=5e-4)", "A", 5e-4),
        ("Alpha (a=0.100)", "B", 0.1),
        ("Alpha (a=0.333)", "B", 1.0 / 3.0),
        ("Alpha (a=1.000)", "B", 1.0),
        ("Alpha (a=3.000)", "B", 3.0),
        ("Alpha (a=10.00)", "B", 10.0),
    ]

    print("=" * 98)
    print("1. FIXED N_* = 55 PAIRWISE DISTINGUISHABILITY vs PURE STAROBINSKY (sigma = sqrt(Delta chi^2))")
    print("=" * 98)
    print(f"{'Model':>18} | {'n_s':>8} | {'r':>8} | {'d_ns':>8} | {'d_r':>9} | {'LB sig':>7} | {'S4+LB':>7} | {'2040 sig':>8} | {'ln B(S4+LB)':>11}")
    print("-" * 102)

    fixed_rows = []
    for name, kind, param in candidates:
        if kind == "A":
            row = [x for x in mech_a["observables"] if x["gamma"] == param and x["N_star"] == 55][0]
            ns, r, alphas_val = row["n_s"], row["r"], row["alpha_s"]
        else:
            ns, r, alphas_val = mech_b_obs(param, 55)

        dns, dr = ns - ns_ref, r - r_ref
        sigs = []
        dchi2_s4lb = 0.0
        for cname, s_ns, s_r in configs:
            dchi2 = (dns / s_ns) ** 2 + (dr / s_r) ** 2
            sigs.append(np.sqrt(dchi2))
            if "base" in cname:
                dchi2_s4lb = dchi2
        lnB = -0.5 * dchi2_s4lb  # equal-complexity log Bayes factor (evidence ratio vs Starobinsky)
        print(f"{name:>18} | {ns:8.5f} | {r:8.5f} | {dns:+8.5f} | {dr:+9.6f} | {sigs[0]:6.2f}s | {sigs[1]:6.2f}s | {sigs[2]:7.2f}s | {lnB:+11.2f}")
        fixed_rows.append({
            "model": name, "n_s": ns, "r": r, "alpha_s": alphas_val,
            "delta_n_s": dns, "delta_r": dr,
            "sigma_LB": sigs[0], "sigma_S4_LB": sigs[1], "sigma_2040": sigs[2],
            "lnB_S4_LB_vs_Starobinsky": lnB,
        })

    print()
    print("=" * 98)
    print("2. REHEATING-MARGINALIZED DISTINGUISHABILITY (N_* free in [50, 60] for Candidate, Starobinsky N*=55)")
    print("=" * 98)
    print(f"{'Model':>18} | {'best N*':>7} | {'S4+LB marg sig':>14} | {'2040 marg sig':>13} | {'Verdict (S4+LB)'}")
    print("-" * 82)
    marg_rows = []
    for name, kind, param in candidates:
        if kind == "B":
            res_s4 = minimize_scalar(
                lambda N: ((mech_b_obs(param, N)[0] - ns_ref) / 0.0020) ** 2 +
                          ((mech_b_obs(param, N)[1] - r_ref) / 5.0e-4) ** 2,
                bounds=(50.0, 60.0), method="bounded"
            )
            res_40 = minimize_scalar(
                lambda N: ((mech_b_obs(param, N)[0] - ns_ref) / 0.0010) ** 2 +
                          ((mech_b_obs(param, N)[1] - r_ref) / 5.0e-4) ** 2,
                bounds=(50.0, 60.0), method="bounded"
            )
            sig_s4, sig_40, best_N = np.sqrt(res_s4.fun), np.sqrt(res_40.fun), float(res_s4.x)
        else:
            # For AS-R2 running gamma, evaluate discrete N* grid [50, 55, 60] via linear interp
            rows_a = [x for x in mech_a["observables"] if x["gamma"] == param]
            Ns_a = np.array([x["N_star"] for x in rows_a])
            nss_a = np.array([x["n_s"] for x in rows_a])
            rs_a = np.array([x["r"] for x in rows_a])
            res_s4 = minimize_scalar(
                lambda N: ((np.interp(N, Ns_a, nss_a) - ns_ref) / 0.0020) ** 2 +
                          ((np.interp(N, Ns_a, rs_a) - r_ref) / 5.0e-4) ** 2,
                bounds=(50.0, 60.0), method="bounded"
            )
            res_40 = minimize_scalar(
                lambda N: ((np.interp(N, Ns_a, nss_a) - ns_ref) / 0.0010) ** 2 +
                          ((np.interp(N, Ns_a, rs_a) - r_ref) / 5.0e-4) ** 2,
                bounds=(50.0, 60.0), method="bounded"
            )
            sig_s4, sig_40, best_N = np.sqrt(res_s4.fun), np.sqrt(res_40.fun), float(res_s4.x)

        if sig_s4 >= 5.0:
            verd = ">5 sigma DISCOVERY/EXCLUSION"
        elif sig_s4 >= 3.0:
            verd = "3-5 sigma DISTINGUISHABLE"
        elif sig_s4 >= 2.0:
            verd = "2-3 sigma HINT"
        else:
            verd = "<2 sigma DEGENERATE"
        print(f"{name:>18} | {best_N:7.2f} | {sig_s4:13.2f}s | {sig_40:12.2f}s | {verd}")
        marg_rows.append({
            "model": name, "best_N_star": best_N,
            "marg_sigma_S4_LB": float(sig_s4), "marg_sigma_2040": float(sig_40),
            "verdict": verd,
        })

    # Also compute f_NL^local and f_NL^eq indistinguishability note
    print()
    print("=" * 86)
    print("3. NON-GAUSSIANITY (f_NL) DISTINGUISHABILITY CHECK")
    print("=" * 86)
    print("  All single-field canonical models predict:")
    print("    f_NL^local ~ (5/12)(1 - n_s) ~ 0.015 (far below SPHEREx sigma(f_NL^loc) ~ 0.5)")
    print("    f_NL^eq    ~ 0.005           (far below CMB-S4 sigma(f_NL^eq) ~ 20)")
    print("  => f_NL cannot distinguish Mech A, Mech B, or Starobinsky in 2026-2040;")
    print("     any detection of |f_NL^local| > 1 would falsify ALL single-field non-xi* candidates.")

    out = {
        "ms_verification_alpha1_N55": chk,
        "fiducial_starobinsky_N55": ref,
        "fixed_N55_table": fixed_rows,
        "marginalized_Nstar_table": marg_rows,
    }
    with open("/working_dir/c_857885402c9fb04b/fisher_bayes_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results to /working_dir/c_857885402c9fb04b/fisher_bayes_results.json")


if __name__ == "__main__":
    main()
