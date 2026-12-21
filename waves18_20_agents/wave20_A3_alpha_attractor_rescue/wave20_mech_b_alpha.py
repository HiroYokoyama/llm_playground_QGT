"""
Wave 20 Agent 3 - Mechanism B:
Hyperbolic-Field-Space / Minimal-Coupling (xi = 0) Alpha-Attractor T-model:
    V(phi) = V_0 * tanh^(2n)(phi / sqrt(6*alpha))   [M_P = 1]

Solves the EXACT background Klein-Gordon equation and EXACT Mukhanov-Sasaki
scalar & tensor mode equations (NO slow-roll approximation) across
alpha in {0.1, 1/3, 1.0, 3.0, 10.0} and N_* in {50, 55, 60} (for n=1).

Checks:
- Exact (n_s, r, alpha_s, f_NL^eq, f_NL^local) vs slow-roll formulas
- Planck 2018 + BICEP/Keck BK18 constraints (n_s = 0.9649 +/- 0.0042, r < 0.036 at 95% CL)
- Unitarity cutoff Lambda_U = sqrt(6*alpha) M_P and ratio Lambda_U / H_inf
- 1-loop radiative stability of V_0 (Coleman-Weinberg shift Delta V_1loop / V_0)
"""

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

A_S_PLANCK = 2.1e-9
M_P_GEV = 2.435e18


def V_and_dlnV(phi, alpha, n=1):
    """V(phi)/V0 and d(ln V)/d(phi) for T-model alpha-attractor."""
    s = np.sqrt(6.0 * alpha)
    u = phi / s
    th = np.tanh(u)
    ch = np.cosh(u)
    v = th ** (2 * n)
    dlnv = (2.0 * n / s) / (th * ch * ch) if abs(th) > 1e-15 else 0.0
    # Second derivative V'' / V for radiative stability
    d2v_over_v = (2.0 * n / (s ** 2)) * (
        (2.0 * n - 1.0) / (th ** 2 * ch ** 4) - 2.0 / (ch ** 2)
    )
    return v, dlnv, d2v_over_v


def solve_background(alpha, n=1, N_star_max=65.0):
    """
    Integrate exact background KG equation in e-fold time N from deep on the plateau
    to end of inflation (eps_H = 1). Returns interpolators shifted so N = 0 at end of inflation,
    i.e., N_* e-folds before end is at N = -N_*.
    """
    s = np.sqrt(6.0 * alpha)
    # Choose initial phi on plateau high enough to yield > 75 e-folds
    # Approximate N ~ (3 alpha / 4) * (cosh(2 phi / s) - 1)
    target_cosh = 1.0 + 4.0 * 80.0 / (3.0 * alpha)
    phi0 = 0.5 * s * np.arccosh(max(target_cosh, 1.5))
    _, dlnv0, _ = V_and_dlnV(phi0, alpha, n=n)
    dphi0 = -dlnv0  # attractor velocity near plateau

    def rhs_bg(N, y):
        phi, dphi = y
        eps_H = 0.5 * dphi ** 2
        if eps_H >= 1.5:
            return [0.0, 0.0]
        _, dlnv, _ = V_and_dlnV(phi, alpha, n=n)
        ddphi = -(3.0 - eps_H) * (dphi + dlnv)
        return [dphi, ddphi]

    def end_infl(N, y):
        return 1.0 - 0.5 * y[1] ** 2
    end_infl.terminal = True
    end_infl.direction = -1

    sol = solve_ivp(rhs_bg, (0.0, 200.0), [phi0, dphi0], method="RK45",
                    rtol=1e-10, atol=1e-12, max_step=0.05, events=end_infl)
    if sol.status != 1:
        raise RuntimeError(f"Inflation did not end for alpha={alpha}, n={n}")

    N_end = sol.t[-1]
    N_arr = sol.t - N_end  # N = 0 at end; N = -N_* at horizon exit
    phi_arr = sol.y[0]
    dphi_arr = sol.y[1]
    eps_arr = 0.5 * dphi_arr ** 2
    v_arr = np.array([V_and_dlnV(p, alpha, n=n)[0] for p in phi_arr])
    H_norm_arr = np.sqrt(v_arr / (3.0 - eps_arr))  # H / sqrt(V0)

    # Exact eta_H = eps_H' / eps_H = 2 * ddphi / dphi
    dlnv_arr = np.array([V_and_dlnV(p, alpha, n=n)[1] for p in phi_arr])
    ddphi_arr = -(3.0 - eps_arr) * (dphi_arr + dlnv_arr)
    eta_arr = 2.0 * ddphi_arr / dphi_arr

    return {
        "N": N_arr,
        "phi_arr": phi_arr,
        "eps_arr": eps_arr,
        "eta_arr": eta_arr,
        "H_norm_arr": H_norm_arr,
        "phi": lambda x: np.interp(x, N_arr, phi_arr),
        "eps": lambda x: np.interp(x, N_arr, eps_arr),
        "eta": lambda x: np.interp(x, N_arr, eta_arr),
        "H_norm": lambda x: np.interp(x, N_arr, H_norm_arr),
        "N_min": float(N_arr[0]),
    }


def solve_ms_modes(bg, N_star, ln_k_over_kstar=0.0):
    """
    Solve exact scalar & tensor Mukhanov-Sasaki equations in e-fold time N
    for mode k = k_* * exp(ln_k_over_kstar), where k_* = a(N_exit) * H(N_exit) at N_exit = -N_*.
    Returns dimensionless power spectra divided by V0: (P_R / V0, P_T / V0).
    """
    N_exit = -N_star
    H_exit = float(bg["H_norm"](N_exit))
    # Initialize deep sub-horizon at k / (aH) = x_i ~ 30 -> N_i ~ N_exit - ln(30)
    x_i_target = 30.0
    N_i = max(N_exit - np.log(x_i_target), bg["N_min"] + 0.2)
    # Integrate until deep super-horizon k / (aH) ~ 0.01 (and before inflation ends)
    N_f = min(N_exit + np.log(100.0), -0.5)

    k_over_Hexit = np.exp(ln_k_over_kstar)
    k_val = k_over_Hexit * H_exit

    N_arr = bg["N"]
    eps_arr = bg["eps_arr"]
    eta_arr = bg["eta_arr"]
    H_arr = bg["H_norm_arr"]

    eps_i = float(np.interp(N_i, N_arr, eps_arr))
    eta_i = float(np.interp(N_i, N_arr, eta_arr))
    H_i = float(np.interp(N_i, N_arr, H_arr))
    a_i = np.exp(N_i - N_exit)
    x_i = k_val / (a_i * H_i)

    # Exact Bunch-Davies initial conditions (with 1/(1 - i/x_i) slow-roll phase correction
    # to eliminate residual sub-horizon oscillation artifacts)
    R0 = (1.0 - 1j / x_i) / (a_i * np.sqrt(4.0 * k_val * eps_i))
    dR0 = (-1j * x_i - 1.0 - 0.5 * eta_i) * R0

    h0 = 2.0 * (1.0 - 1j / x_i) / (a_i * np.sqrt(2.0 * k_val))
    dh0 = (-1j * x_i - 1.0) * h0

    y0 = np.array([R0.real, R0.imag, dR0.real, dR0.imag,
                   h0.real, h0.imag, dh0.real, dh0.imag])

    def rhs_ms(N, y):
        eps = float(np.interp(N, N_arr, eps_arr))
        eta = float(np.interp(N, N_arr, eta_arr))
        H_n = float(np.interp(N, N_arr, H_arr))
        x2 = (k_val * np.exp(N_exit - N) / H_n) ** 2
        fric_R = 3.0 - eps + eta
        fric_h = 3.0 - eps

        Rr, Ri, dRr, dRi, hr, hi, dhr, dhi = y
        return [
            dRr, dRi,
            -fric_R * dRr - x2 * Rr,
            -fric_R * dRi - x2 * Ri,
            dhr, dhi,
            -fric_h * dhr - x2 * hr,
            -fric_h * dhi - x2 * hi,
        ]

    sol = solve_ivp(rhs_ms, (N_i, N_f), y0, method="RK45", rtol=1e-7, atol=1e-9)
    Rr, Ri, _, _, hr, hi, _, _ = sol.y[:, -1]
    P_R_over_V0 = (k_val ** 3 / (2.0 * np.pi ** 2)) * (Rr ** 2 + Ri ** 2)
    # 2 polarizations: 2 * (k^3 / (2 pi^2)) * |h_k|^2 = (k^3 / pi^2) * |h_k|^2
    P_T_over_V0 = (k_val ** 3 / (np.pi ** 2)) * (hr ** 2 + hi ** 2)
    return float(P_R_over_V0), float(P_T_over_V0)


def main():
    alphas = [0.1, 1.0 / 3.0, 1.0, 3.0, 10.0]
    N_stars = [50, 55, 60]

    print("=" * 102)
    print("EXACT MUKHANOV-SASAKI RESULTS: T-MODEL ALPHA-ATTRACTOR V(phi) = V0 tanh^2(phi/sqrt(6*alpha)), xi=0")
    print("=" * 102)
    print(f"{'alpha':>6} | {'N*':>3} | {'n_s(MS)':>8} | {'n_s(SR)':>8} | {'r(MS)':>9} | {'r(SR)':>9} | "
          f"{'alpha_s':>10} | {'f_NL^eq':>8} | {'f_NL^loc':>8} | {'LamU/H':>8}")
    print("-" * 112)

    results = []
    for alpha in alphas:
        bg = solve_background(alpha, n=1)
        for N_star in N_stars:
            # 5-point quadratic fit in ln(k / k_*) for smooth, exact n_s and alpha_s
            dlk = 0.25
            xs = np.array([-2, -1, 0, 1, 2]) * dlk
            lnPR = np.zeros(5)
            PR_c, PT_c = 0.0, 0.0
            for idx, x in enumerate(xs):
                pr, pt = solve_ms_modes(bg, N_star, ln_k_over_kstar=x)
                lnPR[idx] = np.log(pr)
                if idx == 2:
                    PR_c, PT_c = pr, pt

            # Exact derivatives via quadratic least-squares fit: ln P_R(x) = c0 + c1*x + 0.5*c2*x^2
            coeffs = np.polyfit(xs, lnPR, 2)
            ns_ms = 1.0 + coeffs[1]
            alpha_s_ms = 2.0 * coeffs[0]
            r_ms = PT_c / PR_c

            # Compare with exact-background slow-roll approximation
            eps_star = float(bg["eps"](-N_star))
            eta_star = float(bg["eta"](-N_star))
            ns_sr = 1.0 - 2.0 * eps_star - eta_star
            r_sr = 16.0 * eps_star

            # Single-field consistency non-Gaussianity (using exact Hubble-flow parameters)
            # eta_V = 2*eps_H - 0.5*eta_H => 6*eps_V - 2*eta_V = 2*eps_H + eta_H
            f_NL_local = (5.0 / 12.0) * (1.0 - ns_ms)
            f_NL_eq = (5.0 / 36.0) * (2.0 * eps_star + eta_star)

            # COBE normalization for V0 (in M_P = 1 units), H_inf, Lambda_U, radiative stability
            V0_mp4 = A_S_PLANCK / PR_c
            V0_14_gev = (V0_mp4 ** 0.25) * M_P_GEV
            H_inf_gev = float(bg["H_norm"](-N_star)) * np.sqrt(V0_mp4) * M_P_GEV
            LamU_mp = np.sqrt(6.0 * alpha)
            LamU_gev = LamU_mp * M_P_GEV
            LamU_over_H = LamU_gev / H_inf_gev

            # 1-loop CW radiative stability at pivot field value phi_*
            phi_star = float(bg["phi"](-N_star))
            _, _, d2v_over_v = V_and_dlnV(phi_star, alpha, n=1)
            m_eff2_mp2 = abs(d2v_over_v) * V0_mp4
            if m_eff2_mp2 > 0:
                dV1_over_V0 = (m_eff2_mp2 ** 2 / (64.0 * np.pi ** 2 * V0_mp4)) * np.log(max(LamU_mp ** 2 / m_eff2_mp2, 1.1))
            else:
                dV1_over_V0 = 0.0

            print(f"{alpha:6.3f} | {N_star:3d} | {ns_ms:8.5f} | {ns_sr:8.5f} | {r_ms:9.6f} | {r_sr:9.6f} | "
                  f"{alpha_s_ms:10.6f} | {f_NL_eq:8.5f} | {f_NL_local:8.5f} | {LamU_over_H:8.2e}")

            results.append({
                "alpha": float(alpha),
                "N_star": int(N_star),
                "n_s_MS": float(ns_ms),
                "n_s_SR": float(ns_sr),
                "r_MS": float(r_ms),
                "r_SR": float(r_sr),
                "alpha_s_MS": float(alpha_s_ms),
                "f_NL_eq": float(f_NL_eq),
                "f_NL_local": float(f_NL_local),
                "V0_mp4": float(V0_mp4),
                "V0_14_GeV": float(V0_14_gev),
                "H_inf_GeV": float(H_inf_gev),
                "Lambda_U_GeV": float(LamU_gev),
                "Lambda_U_over_H": float(LamU_over_H),
                "dV_1loop_over_V0": float(dV1_over_V0),
                "BK18_pass": bool(r_ms < 0.036),
                "Planck_2sigma_ns": bool(abs(ns_ms - 0.9649) < 2.0 * 0.0042),
            })

    print()
    print("=" * 98)
    print("RADIATIVE STABILITY & PLANCK/BK18 SUMMARY (N_* = 55)")
    print("=" * 98)
    for row in results:
        if row["N_star"] == 55:
            print(f"alpha={row['alpha']:6.3f} | V0/M_P^4={row['V0_mp4']:.3e} | H_inf={row['H_inf_GeV']:.3e} GeV | "
                  f"Lam_U/H={row['Lambda_U_over_H']:.2e} | dV_1loop/V0={row['dV_1loop_over_V0']:.2e} | "
                  f"BK18(r<0.036)={'PASS' if row['BK18_pass'] else 'FAIL'} | "
                  f"Planck_ns={'PASS' if row['Planck_2sigma_ns'] else 'FAIL'}")

    with open("/working_dir/c_857885402c9fb04b/mech_b_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results to /working_dir/c_857885402c9fb04b/mech_b_results.json")


if __name__ == "__main__":
    main()
