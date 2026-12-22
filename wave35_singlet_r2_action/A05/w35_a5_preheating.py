#!/usr/bin/env python3
"""
Wave 35 Track A5 - Step 2: Linearized Mode Equations (Floquet / Mathieu Resonance),
Particle Production Timescale N_preheat, and Higgs Variance <h^2> EW-Stability Check.
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

M_P_GEV = 2.435e18
BETA = 1.0 / np.sqrt(6.0)


def compute_floquet_spectrum(data, species="higgs", xi_H=0.0, k_vals=None, t_max_factor=1.0):
    """
    Solve linearized mode equations on the exact numerical background from bg_alpha*.npz.
    Uses Bunch-Davies vacuum initial conditions at t = t_0 (end of inflation, a=1).
    Returns dict with k_vals, mu_k (in units of M_s_eff), n_k_final, variance_h2, etc.
    """
    t = data["t"]
    s = data["s"]
    ds = data["ds"]
    phi = data["phi"]
    dphi = data["dphi"]
    N = data["N"]
    H = data["H"]
    rho = data["rho"]
    R_E = data["R_E"]
    R_J = data["R_J"]
    M_s_eff = float(data["M_s_eff"])
    alpha = float(data["alpha"])
    xi = float(data["xi"])
    lam_phi = float(data["lam_phi"])
    lam_Hphi = float(data["lam_Hphi"])

    # Work in dimensionless time tau = M_s_eff * t
    tau = t * M_s_eff
    tau_end = tau[-1] * t_max_factor
    mask = tau <= tau_end
    tau_m = tau[mask]

    # Build splines for background quantities
    a_m = np.exp(N[mask])
    H_m = H[mask] / M_s_eff
    # dH/dtau = -(1/2)(ds^2 + e^{-2*beta*s}*dphi^2) / M_s_eff^2
    dH_m = -0.5 * (ds[mask]**2 + np.exp(-2.0 * BETA * s[mask]) * dphi[mask]**2) / (M_s_eff**2)
    s_m = s[mask]
    ds_m = ds[mask] / M_s_eff
    phi_m = phi[mask]
    R_E_m = R_E[mask] / (M_s_eff**2)

    if species == "higgs":
        # m_h,eff^2 = lambda_Hphi * phi^2 + (xi_H - 1/6) * R_E
        m2_m = lam_Hphi * phi_m**2 / (M_s_eff**2) + (xi_H - 1.0 / 6.0) * R_E_m
        # Effective frequency squared for u_k = a^{3/2} delta h_k:
        # u'' + [ (k/a)^2 + m2_eff - (3/4)*(3*H^2 + 2*dH) ] u = 0
        # Wait: (3/4)*(3*H^2 + 2*dH) = (9/4)*H^2 + (3/2)*dH = R_E/4 - (3/4)*H^2
        damp_m = 0.0 * tau_m
        m2_eff_m = m2_m - (2.25 * H_m**2 + 1.5 * dH_m)
    elif species == "singlet":
        # delta phi EOM: ddphi + (3H - 2*beta*ds)*dphi + [(k/a)^2 + e^{2*beta*s} U_phiphi] dphi = 0
        eb = np.exp(2.0 * BETA * s_m)
        F_m = eb - 1.0 - xi * phi_m**2
        e2s_Upp = np.exp(-2.0 * BETA * s_m) * (
            -xi * F_m / (2.0 * alpha) + (xi * xi * phi_m**2) / alpha + 3.0 * lam_phi * phi_m**2
        ) / (M_s_eff**2)
        m2_m = e2s_Upp
        damp_m = 3.0 * H_m - 2.0 * BETA * ds_m
        m2_eff_m = m2_m
    else:
        raise ValueError(f"Unknown species: {species}")

    # Linear interpolation is much faster and avoids spline overshoot at sharp spikes
    # tau_m is uniformly spaced!
    dtau_grid = tau_m[1] - tau_m[0]
    n_grid = len(tau_m)

    def interp_arr(arr, x):
        idx = x / dtau_grid
        i = int(idx)
        if i >= n_grid - 1:
            return arr[-1]
        if i < 0:
            return arr[0]
        frac = idx - i
        return arr[i] + frac * (arr[i + 1] - arr[i])

    # Vectorized integration of all k modes simultaneously!
    k_arr = np.asarray(k_vals, dtype=float)
    nk = len(k_arr)

    # Initial condition at tau = 0 (a = 1): Bunch-Davies vacuum
    # u_k = 1 / sqrt(2 * w0), u_k' = -i * w0 * u_k
    w0_sq = k_arr**2 + max(float(m2_eff_m[0]), 0.01)
    w0 = np.sqrt(np.maximum(w0_sq, 1e-4))
    u0_re = 1.0 / np.sqrt(2.0 * w0)
    u0_im = np.zeros(nk)
    du0_re = np.zeros(nk)
    du0_im = -w0 * u0_re
    y0 = np.concatenate([u0_re, u0_im, du0_re, du0_im])

    def rhs(x, y):
        u_re = y[:nk]
        u_im = y[nk:2*nk]
        du_re = y[2*nk:3*nk]
        du_im = y[3*nk:4*nk]

        a = interp_arr(a_m, x)
        m2e = interp_arr(m2_eff_m, x)
        dmp = interp_arr(damp_m, x)
        wk2 = (k_arr / a) ** 2 + m2e
        ddu_re = -dmp * du_re - wk2 * u_re
        ddu_im = -dmp * du_im - wk2 * u_im
        return np.concatenate([du_re, du_im, ddu_re, ddu_im])

    # Sample at checkpoints to measure Floquet growth rate and variance
    n_chk = 200
    tau_chk = np.linspace(0.0, tau_m[-1], n_chk)
    sol = solve_ivp(
        rhs,
        (0.0, tau_m[-1]),
        y0,
        method="RK45",
        t_eval=tau_chk,
        rtol=1e-6,
        atol=1e-8,
        max_step=0.05 if species == "singlet" else 0.02,
    )
    if not sol.success:
        raise RuntimeError(f"Mode integration failed ({species}): {sol.message}")

    # Compute occupation number n_k(tau) and mode amplitude |u_k|^2 / a^3
    u_re = sol.y[:nk, :]
    u_im = sol.y[nk:2*nk, :]
    du_re = sol.y[2*nk:3*nk, :]
    du_im = sol.y[3*nk:4*nk, :]

    u2 = u_re**2 + u_im**2
    du2 = du_re**2 + du_im**2

    # Compute adiabatic frequency at each checkpoint
    n_k_hist = np.zeros((nk, n_chk))
    amp2_hist = np.zeros((nk, n_chk))
    a_chk = np.interp(tau_chk, tau_m, a_m)
    m2_chk = np.interp(tau_chk, tau_m, np.maximum(m2_eff_m, 0.0))

    for j in range(n_chk):
        wk = np.sqrt((k_arr / a_chk[j]) ** 2 + m2_chk[j] + 1e-12)
        if species == "higgs":
            # u_k = a^{3/2} delta h_k
            n_k_hist[:, j] = np.maximum(0.5 * wk * (u2[:, j] + du2[:, j] / (wk**2)) - 0.5, 0.0)
            amp2_hist[:, j] = u2[:, j] / (a_chk[j] ** 3)
        else:
            # delta phi_k directly, physical field has a^{-3/2} factor in canonical norm
            n_k_hist[:, j] = np.maximum(0.5 * wk * (a_chk[j] ** 3) * (u2[:, j] + du2[:, j] / (wk**2)) - 0.5, 0.0)
            amp2_hist[:, j] = u2[:, j]

    # Effective Floquet exponent mu_k (in units of M_s_eff):
    # n_k ~ exp(2 * mu_k * tau) => mu_k = (1 / (2 * (tau2 - tau1))) * ln((n_k(tau2)+0.5)/(n_k(tau1)+0.5))
    j1 = int(0.15 * n_chk)
    j2 = n_chk - 1
    dt_fit = tau_chk[j2] - tau_chk[j1]
    # Use log-envelope max over windows for robustness against oscillation nodes
    mu_k = np.zeros(nk)
    for ik in range(nk):
        y_log = np.log(n_k_hist[ik, j1:j2+1] + 0.5)
        slope, _ = np.polyfit(tau_chk[j1:j2+1], y_log, 1)
        mu_k[ik] = max(0.5 * slope, 0.0)

    # Also record peak n_k at final checkpoint window (last 10%)
    n_k_late = np.mean(n_k_hist[:, int(0.9 * n_chk):], axis=1)
    n_k_max_final = float(np.max(n_k_late))
    ik_max = int(np.argmax(mu_k))
    mu_max = float(mu_k[ik_max])
    k_max = float(k_arr[ik_max])

    # Estimate field variance <delta h^2> = int (d^3 k / (2*pi)^3) (n_k / (a^3 * omega_k))
    # Integrate in log(k) over simulated k grid (in M_s_eff^2 units, then convert to GeV^2)
    wk_late = np.sqrt((k_arr / a_chk[-1]) ** 2 + m2_chk[-1] + 1e-12)
    integrand_var = (k_arr**3) / (2.0 * np.pi**2) * (n_k_late / (a_chk[-1] ** 3 * wk_late))
    ln_k = np.log(k_arr)
    var_final_Ms2 = float(np.trapezoid(integrand_var, ln_k))
    var_final_GeV2 = var_final_Ms2 * (M_s_eff * M_P_GEV) ** 2

    # Compute particle energy density rho_chi / rho_bg at end of simulation
    integrand_rho = (k_arr**3) / (2.0 * np.pi**2) * (wk_late * n_k_late / (a_chk[-1] ** 3))
    rho_chi_final_Ms4 = float(np.trapezoid(integrand_rho, ln_k))
    rho_bg_final_Ms4 = float(rho[mask][-1] / (M_s_eff**4))
    rho_frac_final = rho_chi_final_Ms4 / max(rho_bg_final_Ms4, 1e-300)

    return {
        "species": species,
        "xi_H": float(xi_H),
        "k_grid_Ms_eff": [float(x) for x in k_arr],
        "mu_k_Ms_eff": [float(x) for x in mu_k],
        "n_k_late": [float(x) for x in n_k_late],
        "mu_max_Ms_eff": mu_max,
        "k_max_Ms_eff": k_max,
        "n_k_max_late": n_k_max_final,
        "N_end_sim": float(N[mask][-1]),
        "tau_end_sim": float(tau_m[-1]),
        "var_final_Ms2": var_final_Ms2,
        "sqrt_var_final_GeV": float(np.sqrt(max(var_final_GeV2, 0.0))),
        "rho_chi_over_rho_bg_final": float(rho_frac_final),
    }


def estimate_preheat_completion(res, rho_end_Ms4, H_end_Ms, w_eff):
    """
    Estimate N_preheat (e-folds after eps_H=1 when rho_chi / rho_bg = 1)
    by extrapolating the dominant Floquet growth rho_chi ~ rho_0 * exp(2 * mu_max * t)
    with rho_0 ~ k_max^4 / (8*pi^2) and rho_bg ~ rho_end * exp(-3*(1+w_eff)*N).
    In matter/near-matter expansion, H(N) = H_end * exp(-1.5*(1+w_eff)*N), so
    t(N) = (2 / (3*(1+w_eff)*H_end)) * (exp(1.5*(1+w_eff)*N) - 1).
    """
    mu = res["mu_max_Ms_eff"]
    k_max = res["k_max_Ms_eff"]
    if mu <= 1e-3:
        return {
            "completed_by_resonance": False,
            "N_preheat_est": None,
            "reason": "Floquet exponent too small (weak/narrow resonance quenched by expansion)",
        }

    # If already backreacted inside simulation
    if res["rho_chi_over_rho_bg_final"] >= 1.0:
        return {
            "completed_by_resonance": True,
            "N_preheat_est": float(res["N_end_sim"]),
            "note": "Backreaction reached within simulated window",
        }

    # Extrapolate from end of simulation with constant effective mu_eff
    f_now = max(res["rho_chi_over_rho_bg_final"], 1e-300)
    ln_needed = np.log(1.0 / f_now)
    # 2 * mu * dtau = ln_needed => dtau = ln_needed / (2 * mu)
    # Neglecting redshift dilution of mu for an optimistic lower bound on N_preheat
    N_now = res["N_end_sim"]
    c = 1.5 * (1.0 + w_eff)
    H_now = H_end_Ms * np.exp(-c * N_now)
    # If growth is fast (dtau * H_now is O(1)), solve exact relation:
    # exp(c*(N - N_now)) - 1 = c * H_now * dtau
    dtau_needed = ln_needed / (2.0 * mu)
    arg = 1.0 + c * H_now * dtau_needed
    N_extra = np.log(arg) / c
    N_preheat = N_now + N_extra
    return {
        "completed_by_resonance": True,
        "N_preheat_est": float(N_preheat),
        "N_extra_needed": float(N_extra),
        "dtau_needed_Ms_eff": float(dtau_needed),
        "note": "Extrapolated using fixed mu_max (conservative lower bound ignoring redshift shutting off q)",
    }


def main():
    with open("w35_a5_background_summary.json") as f:
        bg_summary = json.load(f)

    # Logarithmic k grid covering IR to broad-resonance UV (k ~ sqrt(lambda_Hphi * Phi * M_s))
    # Since m_h_phi/M_s_eff peaks around 300-380, we cover k/M_s_eff in [0.1, 400]
    k_higgs = np.geomspace(0.2, 400.0, 48)
    k_singlet = np.geomspace(0.1, 150.0, 36)

    all_results = []
    for bm in bg_summary["benchmarks"]:
        ratio = bm["alpha_over_xi2"]
        print(f"\n=== Preheating & Floquet Analysis: alpha/xi^2 = {ratio} ===")
        data = np.load(f"bg_alpha{int(ratio)}.npz")
        M_s_eff = float(data["M_s_eff"])
        rho_end_Ms4 = float(data["rho"][0] / (M_s_eff**4))
        H_end_Ms = float(data["H"][0] / M_s_eff)
        w_eff = bm["w_eff_mean"]

        # 1. Minimal Higgs (xi_H = 0)
        res_h0 = compute_floquet_spectrum(data, species="higgs", xi_H=0.0, k_vals=k_higgs)
        ph_h0 = estimate_preheat_completion(res_h0, rho_end_Ms4, H_end_Ms, w_eff)
        print(
            f"Higgs (xi_H=0): mu_max/M_s={res_h0['mu_max_Ms_eff']:.4f} at k/M_s={res_h0['k_max_Ms_eff']:.2f}, "
            f"n_k_max={res_h0['n_k_max_late']:.2e}, sqrt(<h^2>)={res_h0['sqrt_var_final_GeV']:.2e} GeV, "
            f"rho_h/rho_bg={res_h0['rho_chi_over_rho_bg_final']:.2e}, N_pre={ph_h0['N_preheat_est']}"
        )

        # 2. Conformal Higgs (xi_H = 1/6)
        res_hc = compute_floquet_spectrum(data, species="higgs", xi_H=1.0 / 6.0, k_vals=k_higgs)
        ph_hc = estimate_preheat_completion(res_hc, rho_end_Ms4, H_end_Ms, w_eff)
        print(
            f"Higgs (xi_H=1/6): mu_max/M_s={res_hc['mu_max_Ms_eff']:.4f} at k/M_s={res_hc['k_max_Ms_eff']:.2f}, "
            f"n_k_max={res_hc['n_k_max_late']:.2e}, sqrt(<h^2>)={res_hc['sqrt_var_final_GeV']:.2e} GeV, "
            f"rho_h/rho_bg={res_hc['rho_chi_over_rho_bg_final']:.2e}, N_pre={ph_hc['N_preheat_est']}"
        )

        # 3. Non-minimal Higgs (xi_H = 10) for sensitivity check on tachyonic R spike
        res_h10 = compute_floquet_spectrum(data, species="higgs", xi_H=10.0, k_vals=k_higgs)
        ph_h10 = estimate_preheat_completion(res_h10, rho_end_Ms4, H_end_Ms, w_eff)
        print(
            f"Higgs (xi_H=10): mu_max/M_s={res_h10['mu_max_Ms_eff']:.4f} at k/M_s={res_h10['k_max_Ms_eff']:.2f}, "
            f"n_k_max={res_h10['n_k_max_late']:.2e}, sqrt(<h^2>)={res_h10['sqrt_var_final_GeV']:.2e} GeV, "
            f"rho_h/rho_bg={res_h10['rho_chi_over_rho_bg_final']:.2e}, N_pre={ph_h10['N_preheat_est']}"
        )

        # 4. Singlet self-resonance (delta phi_k)
        res_phi = compute_floquet_spectrum(data, species="singlet", k_vals=k_singlet)
        ph_phi = estimate_preheat_completion(res_phi, rho_end_Ms4, H_end_Ms, w_eff)
        print(
            f"Singlet (delta phi): mu_max/M_s={res_phi['mu_max_Ms_eff']:.4f} at k/M_s={res_phi['k_max_Ms_eff']:.2f}, "
            f"n_k_max={res_phi['n_k_max_late']:.2e}, sqrt(<dphi^2>)={res_phi['sqrt_var_final_GeV']:.2e} GeV, "
            f"rho_dphi/rho_bg={res_phi['rho_chi_over_rho_bg_final']:.2e}, N_pre={ph_phi['N_preheat_est']}"
        )

        # Analytical Mathieu q-parameter at peak oscillation (end of inflation & late sim)
        phi_peak_early = float(np.max(np.abs(data["phi"][:5000])))
        phi_peak_late = float(np.max(np.abs(data["phi"][-5000:])))
        omega = bm["omega_over_Ms_eff"]
        q_h_early = float(bm["lambda_Hphi"] * phi_peak_early**2 / (4.0 * (omega * M_s_eff)**2))
        q_h_late = float(bm["lambda_Hphi"] * phi_peak_late**2 / (4.0 * (omega * M_s_eff)**2))

        # EW stability threshold check:
        # Standard SM instability scale Lambda_I ~ 1e10 - 1e11 GeV (for m_t ~ 173 GeV),
        # Portal stabilization during oscillations raises effective barrier whenever phi != 0:
        # m_h,eff^2 = lambda_Hphi * phi^2 > 0
        # Compare sqrt(<h^2>) against BOTH bare SM Lambda_I = 1e10 GeV and Hubble H_end
        ew_check = {
            "Lambda_I_SM_bare_GeV": 1.0e10,
            "sqrt_h2_xiH0_GeV": res_h0["sqrt_var_final_GeV"],
            "sqrt_h2_xiH0_over_Lambda_I": float(res_h0["sqrt_var_final_GeV"] / 1.0e10),
            "exceeds_bare_SM_Lambda_I": bool(res_h0["sqrt_var_final_GeV"] > 1.0e10),
            "portal_mass_rms_GeV": float(np.sqrt(bm["lambda_Hphi"]) * phi_peak_late * M_P_GEV),
            "portal_stabilized": bool(
                np.sqrt(bm["lambda_Hphi"]) * phi_peak_late * M_P_GEV > res_h0["sqrt_var_final_GeV"]
            ),
        }

        all_results.append({
            "alpha_over_xi2": ratio,
            "q_h_early": q_h_early,
            "q_h_late": q_h_late,
            "higgs_xiH0": {**res_h0, "preheat_est": ph_h0},
            "higgs_xiH_conformal": {**res_hc, "preheat_est": ph_hc},
            "higgs_xiH10": {**res_h10, "preheat_est": ph_h10},
            "singlet": {**res_phi, "preheat_est": ph_phi},
            "ew_stability_check": ew_check,
        })

    with open("w35_a5_preheating_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved w35_a5_preheating_summary.json")


if __name__ == "__main__":
    main()
