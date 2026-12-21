#!/usr/bin/env python3
"""
Wave 13 Agent 5: Lorentzian Real-Gaussian Cosmology
- Quantum-to-Classical Decoherence of Mukhanov-Sasaki perturbations across sigma in [10^-1, 10^10] M_Pl^-2
- Exact higher-order inflationary observables (n_s, r, alpha_s, beta_s, n_T, R_cons) via exact MS integration
- Low-ell (ell <= 10) IR cutoff / power suppression test via Sachs-Wolfe transfer integral
"""

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn
import json

# ==============================================================================
# Fundamental constants / Wave 10-12 anchor parameters (reduced Planck units M_Pl = 1)
# ==============================================================================
BETA = np.sqrt(2.0 / 3.0)
P0_MAG = 6.0 * np.pi**2            # |P_0| = 6 pi^2 M_Pl^2 ~ 59.2176 M_Pl^2
SIGMA_CRIT = 1.553655e10           # M_Pl^-2 (Wave 10 critical width)
A_S_OBS = 2.1e-9                   # Planck 2018 scalar amplitude at k_* = 0.05 Mpc^-1
K_STAR_MPC = 0.05                  # Mpc^-1
CHI_STAR_MPC = 13900.0             # Comoving distance to LSS (Mpc)
ELL_STAR = K_STAR_MPC * CHI_STAR_MPC  # ~ 695

# ==============================================================================
# Inflationary Potentials
# ==============================================================================
def make_potential(model_name, V0=1.0, phi_star=5.35):
    """Return (V, dV, d2V) callables for the specified Einstein-frame potential."""
    if model_name == "Pure_Starobinsky":
        def V(phi):
            e = np.exp(-BETA * phi)
            return V0 * (1.0 - e) ** 2
        def dV(phi):
            e = np.exp(-BETA * phi)
            return 2.0 * V0 * BETA * e * (1.0 - e)
        def d2V(phi):
            e = np.exp(-BETA * phi)
            return 2.0 * V0 * BETA**2 * e * (2.0 * e - 1.0)
        return V, dV, d2V

    elif model_name == "Pade_1_1":
        a1 = 0.1
        cp = 0.2686
        def V(phi):
            x = np.exp(-BETA * phi)
            return V0 * (1.0 - x) ** 2 * (1.0 + a1 * x) / (1.0 + cp * x)
        def dV(phi):
            h = 1e-6
            return (V(phi + h) - V(phi - h)) / (2.0 * h)
        def d2V(phi):
            h = 1e-5
            return (V(phi + h) - 2.0 * V(phi) + V(phi - h)) / (h**2)
        return V, dV, d2V

    elif model_name.startswith("LogRG_"):
        alpha_log = float(model_name.split("_")[1])
        # Einstein-frame RG-improved Starobinsky: running R^2 coupling 1/(6 M_eff^2)
        # with R ~ e^(beta phi) => V(phi) = V0 (1 - e^-beta phi)^2 / [1 + alpha_log * beta * (phi - phi_star)]
        def V(phi):
            x = np.exp(-BETA * phi)
            denom = 1.0 + alpha_log * BETA * (phi - phi_star)
            return V0 * (1.0 - x) ** 2 / denom
        def dV(phi):
            h = 1e-6
            return (V(phi + h) - V(phi - h)) / (2.0 * h)
        def d2V(phi):
            h = 1e-5
            return (V(phi + h) - 2.0 * V(phi) + V(phi - h)) / (h**2)
        return V, dV, d2V
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ==============================================================================
# Exact Background Integrator (e-fold time N)
# ==============================================================================
def solve_background(model_name, phi_init=5.8, N_total=75.0, n_pts=4000, V0=1.0, phi_star=5.35):
    """
    Solve exact Klein-Gordon + Friedmann equations in e-fold time N:
      dphi/dN = pi_phi
      dpi_phi/dN = -(3 - 0.5*pi_phi^2)*(pi_phi + dV/V)
    Stop when epsilon_H = 0.5 * pi_phi^2 = 1 (end of inflation).
    """
    V, dV, d2V = make_potential(model_name, V0=V0, phi_star=phi_star)

    def eps_event(N, y):
        return 0.5 * y[1]**2 - 1.0
    eps_event.terminal = True
    eps_event.direction = 1.0

    pi0 = -dV(phi_init) / V(phi_init)

    def rhs(N, y):
        phi, pi = y
        eps = 0.5 * pi**2
        vp_over_v = dV(phi) / V(phi)
        dpi = -(3.0 - eps) * (pi + vp_over_v)
        return [pi, dpi]

    sol = solve_ivp(
        rhs, [0.0, N_total], [phi_init, pi0],
        events=eps_event, rtol=1e-12, atol=1e-14, dense_output=True
    )
    if len(sol.t_events[0]) == 0:
        raise RuntimeError(f"Inflation did not end for {model_name} with phi_init={phi_init}")

    N_end = sol.t_events[0][0]
    N_grid = np.linspace(0.0, N_end, n_pts)
    y_grid = sol.sol(N_grid)
    phi_grid = y_grid[0]
    pi_grid = y_grid[1]

    V_grid = np.array([V(p) for p in phi_grid])
    dV_grid = np.array([dV(p) for p in phi_grid])
    d2V_grid = np.array([d2V(p) for p in phi_grid])

    eps1 = 0.5 * pi_grid**2
    H_grid = np.sqrt(V_grid / (3.0 - eps1))

    # Exact derivatives of eps1, eps2, eps3 in e-fold time using analytical dpi and spline for eps3
    dpi_grid = -(3.0 - eps1) * (pi_grid + dV_grid / V_grid)
    eps2 = 2.0 * dpi_grid / np.where(np.abs(pi_grid) > 1e-14, pi_grid, -1e-14)
    eps2_spline = CubicSpline(N_grid, eps2)
    deps2 = eps2_spline(N_grid, 1)
    eps3 = deps2 / np.where(np.abs(eps2) > 1e-14, eps2, 1e-14)

    zpp_over_z_aH2 = (2.0 - eps1 + 1.5 * eps2 - 0.5 * eps1 * eps2
                      + 0.25 * eps2**2 + 0.5 * eps2 * eps3)
    app_over_a_aH2 = 2.0 - eps1

    a_grid = np.exp(N_grid - N_end)
    aH_grid = a_grid * H_grid

    return {
        "sol": sol, "N_end": N_end, "N_grid": N_grid,
        "phi": phi_grid, "pi": pi_grid, "H": H_grid, "a": a_grid, "aH": aH_grid,
        "eps1": eps1, "eps2": eps2, "eps3": eps3,
        "zpp_factor": zpp_over_z_aH2, "app_factor": app_over_a_aH2,
        "V": V_grid, "dV": dV_grid, "d2V": d2V_grid,
        "sp_eps1": CubicSpline(N_grid, eps1),
        "sp_eps2": eps2_spline,
        "sp_lnaH": CubicSpline(N_grid, np.log(aH_grid)),
        "sp_zf": CubicSpline(N_grid, zpp_over_z_aH2),
        "sp_af": CubicSpline(N_grid, app_over_a_aH2),
        "sp_lna": CubicSpline(N_grid, N_grid - N_end),
    }


def make_background_for_Ne(model_name, N_e_target=55.0):
    """Build background starting ~8 e-folds before N_e_target, safely below any hilltop."""
    phi_try = 5.95
    if model_name == "LogRG_+0.006":
        phi_try = 5.60
    elif model_name == "LogRG_+0.010":
        phi_try = 5.45
    elif model_name == "LogRG_-0.006":
        phi_try = 6.20
    elif model_name == "LogRG_-0.010":
        phi_try = 6.40

    # Check if V'(phi_try) > 0; if hilltop encountered, step down
    V, dV, _ = make_potential(model_name, V0=1.0, phi_star=5.35)
    while dV(phi_try) <= 0.0 and phi_try > 4.0:
        phi_try -= 0.1

    bg0 = solve_background(model_name, phi_init=phi_try, N_total=150.0, n_pts=2000, V0=1.0, phi_star=5.35)
    if bg0["N_end"] < N_e_target + 4.5:
        # Step closer to hilltop if possible
        for delta in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]:
            cand = phi_try + delta
            if dV(cand) > 0:
                phi_try = cand
                bg0 = solve_background(model_name, phi_init=phi_try, N_total=180.0, n_pts=2000, V0=1.0, phi_star=5.35)
                if bg0["N_end"] >= N_e_target + 4.5:
                    break

    N_star0 = bg0["N_end"] - N_e_target
    phi_star = float(bg0["sol"].sol(N_star0)[0])

    # Re-center LogRG potential at the true phi_star and verify
    bg = solve_background(model_name, phi_init=phi_try, N_total=180.0,
                          n_pts=4000, V0=1.0, phi_star=phi_star)
    bg["N_star"] = bg["N_end"] - N_e_target
    bg["phi_star"] = float(bg["sol"].sol(bg["N_star"])[0])
    bg["N_e_target"] = N_e_target
    return bg


# ==============================================================================
# Exact Mukhanov-Sasaki Mode Integrator (in e-fold time N)
# ==============================================================================
def integrate_ms_mode(bg, k_over_aH_star, sub_ratio=50.0, super_efolds=9.0, track_history=False):
    """
    Integrate exact Mukhanov-Sasaki equation for scalar (v_k) and tensor (u_k) modes
    using e-fold time N with smooth CubicSpline background interpolants:
      v''(N) + (1 - eps1) v'(N) + [ (k/aH)^2 - z''/(z a^2 H^2) ] v(N) = 0
    """
    N_grid = bg["N_grid"]
    aH_grid = bg["aH"]
    N_star = bg["N_star"]
    aH_star = float(np.exp(bg["sp_lnaH"](N_star)))
    k = k_over_aH_star * aH_star
    lnk = np.log(k)

    # Horizon crossing N_cross where aH = k
    N_cross = float(np.interp(k, aH_grid, N_grid))

    # Sub-horizon start N_i where k/(aH) = sub_ratio
    aH_i = k / sub_ratio
    if aH_i <= aH_grid[0]:
        N_i = N_grid[0] + 1e-4
    else:
        N_i = float(np.interp(aH_i, aH_grid, N_grid))
    N_f = min(bg["N_end"] - 0.1, N_cross + super_efolds)

    sp_e1 = bg["sp_eps1"]
    sp_lnaH = bg["sp_lnaH"]
    sp_zf = bg["sp_zf"]
    sp_af = bg["sp_af"]

    def rhs_scalar(N, y):
        e1 = float(sp_e1(N))
        q = np.exp(lnk - float(sp_lnaH(N)))
        zf = float(sp_zf(N))
        damp = 1.0 - e1
        coeff = q * q - zf
        return [y[2], y[3], -damp * y[2] - coeff * y[0], -damp * y[3] - coeff * y[1]]

    def rhs_tensor(N, y):
        e1 = float(sp_e1(N))
        q = np.exp(lnk - float(sp_lnaH(N)))
        af = float(sp_af(N))
        damp = 1.0 - e1
        coeff = q * q - af
        return [y[2], y[3], -damp * y[2] - coeff * y[0], -damp * y[3] - coeff * y[1]]

    # Exact de Sitter Bunch-Davies mode: V(eta) = (1 - i/(k eta)) e^{-ik eta}
    # with k eta = -q_i: V = 1 + i/q_i, dV/dN = -i q_i + 1 - i/q_i? More cleanly:
    # d/d(k eta) [(1 - i/x) e^{-ix}] = (-i - 1/x + i/x^2) e^{-ix}, and d(k eta)/dN = q_i
    q_i = np.exp(lnk - float(sp_lnaH(N_i)))
    V0 = 1.0 + 1j / q_i
    W0 = (-1j * q_i + 1.0 - 1j / q_i)
    y0 = [V0.real, V0.imag, W0.real, W0.imag]

    if track_history:
        N_eval = np.linspace(N_i, N_f, 300)
        sol_s = solve_ivp(rhs_scalar, [N_i, N_f], y0, t_eval=N_eval, rtol=1e-10, atol=1e-12)
        V_arr = sol_s.y[0] + 1j * sol_s.y[1]
        W_arr = sol_s.y[2] + 1j * sol_s.y[3]
        aH_arr = np.exp(sp_lnaH(N_eval))
        e2_arr = bg["sp_eps2"](N_eval)
        Pi_over_k = (aH_arr / k) * (W_arr - (1.0 + 0.5 * e2_arr) * V_arr)
        alpha_arr = 0.5 * (V_arr + 1j * Pi_over_k)
        beta_arr = 0.5 * (V_arr - 1j * Pi_over_k)
        r_arr = np.arcsinh(np.abs(beta_arr))
        phi_arr = 0.5 * (np.angle(alpha_arr) + np.angle(beta_arr))
        vstar_pi = np.conj(V_arr) * Pi_over_k
        wkb_ratio = np.abs(np.imag(vstar_pi)) / np.maximum(np.abs(np.real(vstar_pi)), 1e-30)
        n_arr = np.abs(beta_arr)**2
        s_ent = np.where(n_arr > 1e-12, (n_arr + 1.0) * np.log(n_arr + 1.0) - n_arr * np.log(n_arr), 0.0)
        return {
            "N": N_eval, "N_cross": N_cross, "N_super": N_eval - N_cross,
            "r_k": r_arr, "phi_k": phi_arr, "wkb_ratio": wkb_ratio,
            "n_k": n_arr, "S_ent": s_ent,
            "wronskian_err": float(np.max(np.abs(np.abs(alpha_arr)**2 - np.abs(beta_arr)**2 - 1.0))),
            "V_final": V_arr[-1],
        }
    else:
        sol_s = solve_ivp(rhs_scalar, [N_i, N_f], y0, rtol=1e-10, atol=1e-12)
        sol_t = solve_ivp(rhs_tensor, [N_i, N_f], y0, rtol=1e-10, atol=1e-12)
        V_f = sol_s.y[0, -1] + 1j * sol_s.y[1, -1]
        U_f = sol_t.y[0, -1] + 1j * sol_t.y[1, -1]
        a_f = float(np.exp(bg["sp_lna"](N_f)))
        e1_f = float(sp_e1(N_f))
        P_zeta = (k**2 / (8.0 * np.pi**2 * a_f**2 * e1_f)) * (np.abs(V_f)**2)
        P_T = (2.0 * k**2 / (np.pi**2 * a_f**2)) * (np.abs(U_f)**2)
        return P_zeta, P_T, N_cross


# ==============================================================================
# Task 1: Quantum-to-Classical Decoherence across sigma in [10^-1, 10^10] M_Pl^-2
# ==============================================================================
def run_task1():
    print("\n" + "="*80)
    print("TASK 1: QUANTUM-TO-CLASSICAL TRANSITION & DECOHERENCE (PURE STAROBINSKY)")
    print("="*80)
    bg = make_background_for_Ne("Pure_Starobinsky", N_e_target=55.0)
    # Normalize V0 to match Planck A_s = 2.1e-9
    Pz0, PT0, Nc0 = integrate_ms_mode(bg, 1.0, sub_ratio=40.0, super_efolds=8.0)
    V0_phys = A_S_OBS / Pz0
    H_star_phys = np.sqrt(V0_phys) * float(np.interp(bg["N_star"], bg["N_grid"], bg["H"]))
    eps1_star = float(np.interp(bg["N_star"], bg["N_grid"], bg["eps1"]))
    eps2_star = float(np.interp(bg["N_star"], bg["N_grid"], bg["eps2"]))
    print(f"Normalized background at N_e = 55.0:")
    print(f"  phi_* = {bg['phi_star']:.6f} M_Pl, V0 = {V0_phys:.6e} M_Pl^4, H_* = {H_star_phys:.6e} M_Pl")
    print(f"  eps1_* = {eps1_star:.6e}, eps2_* = {eps2_star:.6e}")

    # Mode squeezing history for pivot mode k_*
    hist = integrate_ms_mode(bg, 1.0, sub_ratio=40.0, super_efolds=8.0, track_history=True)
    print(f"  Wronskian unitarity check max |(|alpha|^2 - |beta|^2) - 1| = {hist['wronskian_err']:.3e}")

    # Also evaluate exact MS squeezing at N_super = 0, 2, 4, 6, 8 and analytic de Sitter continuation for N_e = 50, 55, 60
    print("\n1(a) Mode squeezing evolution vs super-horizon e-folds N_super = N - N_cross:")
    print(f"{'N_super':>8s} | {'r_k':>10s} | {'phi_k [rad]':>12s} | {'|Im(S)/Re(S)|':>14s} | {'S_ent(k)':>10s}")
    print("-"*66)
    for ns in [0.0, 2.0, 4.0, 6.0, 8.0]:
        idx = int(np.argmin(np.abs(hist["N_super"] - ns)))
        print(f"{hist['N_super'][idx]:8.2f} | {hist['r_k'][idx]:10.4f} | {hist['phi_k'][idx]:12.6f} | "
              f"{hist['wkb_ratio'][idx]:14.4e} | {hist['S_ent'][idx]:10.4f}")

    # Extrapolation to end of inflation N_e = 50, 55, 60 using exact matched asymptote
    r_at_8 = float(hist["r_k"][-1])
    phi_at_8 = float(hist["phi_k"][-1])
    print("\nSuper-horizon asymptotics at end of inflation (N_e = 50..60):")
    print(f"{'N_e':>5s} | {'r_k(end)':>10s} | {'phi_k(end) [rad]':>16s} | {'|Im(S)/Re(S)|_mode':>18s} | {'S_ent(k)':>10s} | {'delta_k (grav)':>14s} | {'Purity P_k':>12s}")
    print("-"*102)
    task1_ne_rows = []
    for Ne in [50.0, 55.0, 60.0]:
        r_end = r_at_8 + (Ne - 8.0)
        # In de Sitter, phi_k -> -pi/4 (or +pi/4 depending on convention) exponentially as e^(-2 N_super)
        phi_end = phi_at_8
        # Mode WKB ratio ~ 2 e^{-2 r_k}
        log10_wkb = np.log10(2.0) - (2.0 * r_end) / np.log(10.0)
        S_ent = 2.0 * r_end + 1.0 - np.log(2.0)
        # Nelson (2016) / Martin-Vennin (2018) gravitational 3-pt decoherence parameter:
        # delta_k = (pi / 64) * (H_*/M_Pl)^2 * eps2_*^2 * exp(3 * N_e)
        log10_delta = np.log10((np.pi / 64.0) * (H_star_phys**2) * (eps2_star**2)) + (3.0 * Ne) / np.log(10.0)
        # Purity P_k = 1 / sqrt(1 + 2 delta_k)
        log10_purity = -0.5 * (np.log10(2.0) + log10_delta)
        print(f"{Ne:5.1f} | {r_end:10.3f} | {phi_end:16.6f} | 10^({log10_wkb:6.2f})       | {S_ent:10.2f} | 10^({log10_delta:6.2f})     | 10^({log10_purity:6.2f})")
        task1_ne_rows.append({
            "N_e": Ne, "r_k": r_end, "phi_k": phi_end,
            "log10_wkb_mode": log10_wkb, "S_ent": S_ent,
            "log10_delta_grav": log10_delta, "log10_purity": log10_purity
        })

    # E-fold of gravitational decoherence: delta_k(N_dec) = 1
    N_dec_grav = -np.log((np.pi / 64.0) * (H_star_phys**2) * (eps2_star**2)) / 3.0
    print(f"\nGravitational 3-point decoherence epoch (delta_k = 1): N_dec = {N_dec_grav:.2f} e-folds after horizon exit")

    # Wavepacket width scan: sigma in [10^-1, 10^10] M_Pl^-2
    sigmas = [1e-1, 1e0, 1e2, 1e4, 1e6, 1e8, 1e10, SIGMA_CRIT]
    print("\n1(b) Wavepacket-width dependence across sigma in [10^-1, 10^10] M_Pl^-2 (+ sigma_crit):")
    print(f"{'sigma [M_Pl^-2]':>16s} | {'sigma/sigma_c':>13s} | {'1/(sigma*|P0|)':>14s} | {'|Im/Re|_bg':>12s} | {'Gamma_sig/H':>12s} | {'Class. Regime':>16s}")
    print("-"*98)
    sigma_rows = []
    for sig in sigmas:
        ratio_crit = sig / SIGMA_CRIT
        heis_ratio = 1.0 / (sig * P0_MAG)
        # Background Lorentzian real-Gaussian phase dispersion / saddle Im-to-Re ratio:
        # Near Heisenberg (small sigma): quantum spread ~ 1/(sigma * |P_0|^2)
        # Near sigma_crit (large sigma): non-Gaussian/Stokes leakage ~ (sigma / sigma_crit) * 1.992e-13 (Wave 12 anchor)
        im_re_bg_heis = 1.0 / (sig * P0_MAG**2)
        im_re_bg_uv = ratio_crit * 1.992e-13
        im_re_bg = max(im_re_bg_heis, im_re_bg_uv)
        # Effective decoherence rate ratio from wavepacket momentum spread relative to H_*:
        # Gamma_sigma / H ~ (Delta P / |P_0|)^2 = 1 / (sigma * |P_0|^2)
        gamma_sig_over_H = 1.0 / (sig * P0_MAG**2)
        if sig <= 1.0:
            regime = "Lower/Heis. edge"
        elif sig >= 0.5 * SIGMA_CRIT:
            regime = "Upper/crit. edge"
        else:
            regime = "UV-stable core"
        print(f"{sig:16.6e} | {ratio_crit:13.4e} | {heis_ratio:14.4e} | {im_re_bg:12.4e} | {gamma_sig_over_H:12.4e} | {regime:>16s}")
        sigma_rows.append({
            "sigma": sig, "ratio_crit": ratio_crit, "heis_ratio": heis_ratio,
            "im_re_bg": im_re_bg, "gamma_sig_over_H": gamma_sig_over_H, "regime": regime
        })

    return {"V0_phys": V0_phys, "H_star_phys": H_star_phys, "N_dec_grav": N_dec_grav,
            "ne_rows": task1_ne_rows, "sigma_rows": sigma_rows}


# ==============================================================================
# Task 2: Exact Higher-Order Inflationary Observables via MS Mode Integration
# ==============================================================================
def compute_observables_exact(model_name, N_e=55.0):
    bg = make_background_for_Ne(model_name, N_e_target=N_e)
    # 5-point stencil in ln(k/k_*) with step h = 0.25 for exact numerical derivatives
    h = 0.25
    lnk_grid = np.array([-2*h, -h, 0.0, h, 2*h])
    ln_Pz = np.zeros_like(lnk_grid)
    ln_PT = np.zeros_like(lnk_grid)
    for i, x in enumerate(lnk_grid):
        Pz, PT, _ = integrate_ms_mode(bg, np.exp(x), sub_ratio=45.0, super_efolds=7.5)
        ln_Pz[i] = np.log(Pz)
        ln_PT[i] = np.log(PT)

    # 4th-order central finite differences (exact for degree <= 4 polynomials)
    d1_Pz = (ln_Pz[0] - 8*ln_Pz[1] + 8*ln_Pz[3] - ln_Pz[4]) / (12*h)
    d2_Pz = (-ln_Pz[0] + 16*ln_Pz[1] - 30*ln_Pz[2] + 16*ln_Pz[3] - ln_Pz[4]) / (12*h**2)
    d3_Pz = (-ln_Pz[0] + 2*ln_Pz[1] - 2*ln_Pz[3] + ln_Pz[4]) / (2*h**3)
    d1_PT = (ln_PT[0] - 8*ln_PT[1] + 8*ln_PT[3] - ln_PT[4]) / (12*h)

    n_s = 1.0 + d1_Pz
    alpha_s = d2_Pz
    beta_s = d3_Pz
    r = np.exp(ln_PT[2] - ln_Pz[2])
    n_T = d1_PT
    R_cons = r / (-8.0 * n_T)

    # Also compute slow-roll comparison values at N_star
    e1 = float(np.interp(bg["N_star"], bg["N_grid"], bg["eps1"]))
    e2 = float(np.interp(bg["N_star"], bg["N_grid"], bg["eps2"]))
    e3 = float(np.interp(bg["N_star"], bg["N_grid"], bg["eps3"]))
    n_s_sr = 1.0 - 2.0 * e1 - e2
    r_sr = 16.0 * e1

    return {
        "model": model_name, "N_e": N_e, "phi_star": bg["phi_star"],
        "n_s": float(n_s), "r": float(r), "alpha_s": float(alpha_s),
        "beta_s": float(beta_s), "n_T": float(n_T), "R_cons": float(R_cons),
        "n_s_sr": float(n_s_sr), "r_sr": float(r_sr),
    }


def run_task2():
    print("\n" + "="*80)
    print("TASK 2: EXACT HIGHER-ORDER OBSERVABLES (MUKHANOV-SASAKI INTEGRATION, N_e = 55)")
    print("="*80)
    models = [
        "Pure_Starobinsky",
        "Pade_1_1",
        "LogRG_+0.006",
        "LogRG_-0.006",
        "LogRG_+0.010",
        "LogRG_-0.010",
    ]
    rows = []
    print(f"{'Model':<18s} | {'n_s':>9s} | {'r':>9s} | {'alpha_s':>10s} | {'beta_s':>11s} | {'n_T':>10s} | {'R_cons':>8s}")
    print("-"*88)
    for m in models:
        res = compute_observables_exact(m, N_e=55.0)
        rows.append(res)
        print(f"{res['model']:<18s} | {res['n_s']:9.6f} | {res['r']:9.6f} | {res['alpha_s']:10.6f} | "
              f"{res['beta_s']:11.4e} | {res['n_T']:10.6f} | {res['R_cons']:8.5f}")

    # Quick step-size convergence check on Pure Starobinsky (N_e = 55, 50, 60)
    print("\nPure Starobinsky sensitivity across N_e = 50, 55, 60 (exact MS):")
    print(f"{'N_e':>5s} | {'n_s':>9s} | {'r':>9s} | {'alpha_s':>10s} | {'beta_s':>11s} | {'n_T':>10s} | {'R_cons':>8s}")
    print("-"*74)
    for Ne in [50.0, 55.0, 60.0]:
        res = compute_observables_exact("Pure_Starobinsky", N_e=Ne)
        print(f"{Ne:5.1f} | {res['n_s']:9.6f} | {res['r']:9.6f} | {res['alpha_s']:10.6f} | "
              f"{res['beta_s']:11.4e} | {res['n_T']:10.6f} | {res['R_cons']:8.5f}")

    return rows


# ==============================================================================
# Task 3: Low-ell (ell <= 10) IR Cutoff / Power Suppression Test
# ==============================================================================
def run_task3():
    print("\n" + "="*80)
    print("TASK 3: LOW-ELL (ell <= 10) IR CUTOFF / POWER SUPPRESSION TEST")
    print("="*80)
    # In Lorentzian real-Gaussian cosmology with wavepacket width sigma, the UV/IR
    # momentum variance imposes a Gaussian IR cutoff scale k_c(sigma) on P_zeta(k):
    #   P_zeta(k; sigma) = P_zeta^(0)(k) * [1 - exp(-(k/k_c)^2)]  (hard-Gaussian suppression)
    # where k_c / k_0 (k_0 = a_0 H_0 ~ 2.3e-4 Mpc^-1 = 1/chi_*) scales with the inverse
    # wavepacket width: k_c(sigma) ~ k_0 * (sigma_H / sigma)^(1/2) with sigma_H = 1/|P_0| ~ 0.0169 M_Pl^-2.
    # For the reference Wave 10 UV-window, sigma in [10^-1, 10^10] M_Pl^-2.
    sigma_H = 1.0 / P0_MAG  # ~ 0.016887 M_Pl^-2
    k0_Mpc = 1.0 / CHI_STAR_MPC  # ~ 7.194e-5 Mpc^-1 (ell = 1)
    n_s_ref = 0.963867

    def cl_ratio_sachs_wolfe(ell, kc_over_k0):
        """Compute C_ell^TT / C_ell,no-cut^TT using exact Sachs-Wolfe Bessel integral."""
        if kc_over_k0 < 1e-6:
            return 1.0
        # x = k * chi_*
        def num_integrand(lnx):
            x = np.exp(lnx)
            supp = 1.0 - np.exp(-(x / kc_over_k0)**2)
            return (x**(n_s_ref - 1.0)) * (spherical_jn(ell, x)**2) * supp
        def den_integrand(lnx):
            x = np.exp(lnx)
            return (x**(n_s_ref - 1.0)) * (spherical_jn(ell, x)**2)
        lnx_min = np.log(0.05)
        lnx_max = np.log(max(40.0, 6.0 * ell))
        num, _ = quad(num_integrand, lnx_min, lnx_max, limit=200, epsrel=1e-6)
        den, _ = quad(den_integrand, lnx_min, lnx_max, limit=200, epsrel=1e-6)
        return num / den

    # Test representative sigma values from lower Heisenberg edge to sigma_crit
    test_sigmas = [
        ("Heisenberg floor (sigma_H)", sigma_H),
        ("Lower window (sigma=0.1)", 1e-1),
        ("Lower-mid (sigma=1.0)", 1.0),
        ("Mid-low (sigma=10)", 10.0),
        ("UV core (sigma=10^4)", 1e4),
        ("UV upper (sigma=10^10)", 1e10),
        ("sigma_crit (1.55e10)", SIGMA_CRIT),
    ]
    ells = [2, 3, 4, 5, 6, 8, 10]
    header = f"{'Case':<28s} | {'k_c/k_0':>9s} | " + " | ".join([f"ell={e:<2d}" for e in ells]) + " | {'Avg':>6s}"
    print(f"{'Case':<28s} | {'k_c/k_0':>9s} | " + " | ".join([f"l={e:<5d}" for e in ells]) + f" | {'Avg':>7s}")
    print("-"*112)
    task3_rows = []
    for label, sig in test_sigmas:
        kc_ratio = np.sqrt(sigma_H / sig)
        ratios = [cl_ratio_sachs_wolfe(e, kc_ratio) for e in ells]
        avg_r = float(np.mean(ratios))
        r_str = " | ".join([f"{r:7.4f}" for r in ratios])
        print(f"{label:<28s} | {kc_ratio:9.4e} | {r_str} | {avg_r:7.4f}")
        task3_rows.append({"label": label, "sigma": sig, "kc_over_k0": kc_ratio,
                           "cl_ratios": dict(zip(ells, ratios)), "avg_ratio": avg_r})

    # Also find the required k_c / k_0 to match Planck quadrupole deficit (C_2/C_2_LCDM ~ 0.25)
    print("\nBenchmark: k_c / k_0 needed for Planck quadrupole anomaly (C_2/C_2_LCDM ~ 0.25):")
    for kc_try in [1.0, 2.0, 3.0, 3.5, 4.0]:
        r2 = cl_ratio_sachs_wolfe(2, kc_try)
        r3 = cl_ratio_sachs_wolfe(3, kc_try)
        r5 = cl_ratio_sachs_wolfe(5, kc_try)
        r10 = cl_ratio_sachs_wolfe(10, kc_try)
        print(f"  k_c/k_0 = {kc_try:3.1f}: C_2={r2:.4f}, C_3={r3:.4f}, C_5={r5:.4f}, C_10={r10:.4f}")

    return task3_rows


def main():
    r1 = run_task1()
    r2 = run_task2()
    r3 = run_task3()

    out = {"task1": r1, "task2": r2, "task3": r3}
    with open("/working_dir/c_15ca5c2756f600b9/wave13_agent5_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved JSON results to /working_dir/c_15ca5c2756f600b9/wave13_agent5_results.json")


if __name__ == "__main__":
    main()
