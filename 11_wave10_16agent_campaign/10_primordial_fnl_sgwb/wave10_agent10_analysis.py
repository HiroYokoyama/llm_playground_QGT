"""
Wave 10 Agent 10: Primordial Non-Gaussianity & Tensor-Tilt Analyst
Starobinsky + gamma_3 R^3 inflation:
    S = (M_Pl^2 / 2) int d^4x sqrt(-g) [ R + R^2 / (6 M_St^2) + gamma_3 R^3 / M_St^4 ]
Parameters:
    M_St = 1.2391e-5 M_Pl (reduced Planck mass M_Pl = 2.435e18 GeV)
    N_e  = 55
    FRG sign: gamma_3 <= 0
    Planck 2-sigma bound (from n_s <= 0.9649 + 2*0.0042 = 0.9733): |gamma_3| <= 3.075e-6
"""

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

# ==============================================================================
# Constants (Natural units M_Pl = 1 for inflation, explicit GeV for GW/reheating)
# ==============================================================================
M_PL_GEV = 2.435e18          # Reduced Planck mass [GeV]
M_ST = 1.2391e-5             # Starobinsky mass in units of M_Pl
N_E_TARGET = 55.0            # e-folds before end of inflation

# Cosmological parameters for primordial SGWB transfer function (Planck 2018)
H0_KM_S_MPC = 67.36
H0_HZ = H0_KM_S_MPC * 1e3 / (3.085677581e22)   # [s^-1] = 2.183e-18 Hz
h_HUBBLE = H0_KM_S_MPC / 100.0
OMEGA_R_H2 = 4.183e-5        # Photons + 3 massless neutrinos (g_* = 3.38)
G_STAR_S0 = 3.938            # Effective entropy d.o.f. today
G_STAR_S_RH = 106.75         # SM d.o.f. at T_reh >= 1 TeV
G_STAR_RH = 106.75           # SM energy density d.o.f. at T_reh >= 1 TeV
A_S_OBS = 2.1e-9             # Planck 2018 scalar amplitude A_s at k_pivot
K_PIVOT_MPC = 0.05           # [Mpc^-1]
F_PIVOT_HZ = K_PIVOT_MPC * 2.99792458e8 / (3.085677581e22)  # ~ 4.86e-17 Hz (CMB)

# Grid of gamma_3 values in [0, -3.075e-6]
GAMMA3_GRID = np.array([
    0.0,
    -5.0e-7,
    -1.0e-6,
    -1.5e-6,
    -2.0e-6,
    -2.5e-6,
    -3.075e-6,
])

# ==============================================================================
# 1. Einstein-Frame Potential and Derivatives (Exact in y = R / (3 M_St^2))
# ==============================================================================
def make_model(gamma3):
    """
    For f(R) = R + R^2/(6 M^2) + gamma3 * R^3 / M^4:
    Let y = R / (3 M^2), alpha = 27 * gamma3.
    F(y) = f'(R) = 1 + y + alpha * y^2 = exp(sqrt(2/3) * phi)
    F'(y) = dF/dy = 1 + 2 * alpha * y
    V(y) = M^2 * v(y), where v(y) = 0.5 * (1.5 y^2 + 2 alpha y^3) / F(y)^2
    dphi/dy = sqrt(3/2) * F'(y) / F(y)
    """
    alpha = 27.0 * gamma3

    def F(y):
        return 1.0 + y + alpha * y**2

    def Fp(y):
        return 1.0 + 2.0 * alpha * y

    def v(y):
        # V / M_St^2 in units M_Pl = 1
        return 0.5 * (1.5 * y**2 + 2.0 * alpha * y**3) / F(y)**2

    def dphi_dy(y):
        return np.sqrt(1.5) * Fp(y) / F(y)

    def dv_dphi(y):
        # Exact analytical cancellation of F'(y) factor:
        return 0.5 * np.sqrt(2.0 / 3.0) * y * (3.0 - alpha * y**2) / F(y)**2

    def vpv(y):
        # V'(phi) / V(phi)
        return dv_dphi(y) / v(y)

    def phi_of_y(y):
        return np.sqrt(1.5) * np.log(F(y))

    def y_of_phi(phi):
        # Exact quadratic inversion of 1 + y + alpha * y^2 = exp(sqrt(2/3)*phi)
        F_val = np.exp(np.sqrt(2.0 / 3.0) * phi)
        if abs(alpha) < 1e-18:
            return F_val - 1.0
        # Physical branch connected to y=0 at F=1:
        disc = 1.0 - 4.0 * alpha * (1.0 - F_val)
        return (-1.0 + np.sqrt(disc)) / (2.0 * alpha)

    def V_of_phi(phi):
        return (M_ST**2) * v(y_of_phi(phi))

    def dV_dphi_of_phi(phi):
        return (M_ST**2) * dv_dphi(y_of_phi(phi))

    def Vp_V_of_phi(phi):
        return vpv(y_of_phi(phi))

    def eps_V_of_y(y):
        return 0.5 * vpv(y)**2

    def slow_roll_params_y(y):
        """High-accuracy central finite differences in phi for eta_V, xi_V^2, varpi_V^3."""
        # Use step in y mapped cleanly to phi
        phi0 = phi_of_y(y)
        dphi = 1e-4

        def vp_v(phi):
            return vpv(y_of_phi(phi))

        def v_phi(phi):
            return v(y_of_phi(phi))

        # Exact v'/v at phi0
        r0 = vp_v(phi0)
        eps_V = 0.5 * r0**2

        # Compute v(phi), v'(phi), v''(phi), v'''(phi), v''''(phi) / v(phi0) via 8th-order stencil
        v0 = v_phi(phi0)
        pts = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=float)
        # Use larger step for 3rd and 4th derivatives to minimize roundoff
        h1 = 1e-4
        h2 = 1e-3
        h3 = 4e-3
        h4 = 1e-2

        # f' / f (already exact)
        # f'' / f via 4th-order central diff on v
        vp2 = (-v_phi(phi0 + 2*h2) + 16*v_phi(phi0 + h2) - 30*v0 + 16*v_phi(phi0 - h2) - v_phi(phi0 - 2*h2)) / (12 * h2**2)
        eta_V = vp2 / v0

        # f''' / f via 4th-order central diff on v
        vp3 = (v_phi(phi0 + 2*h3) - 2*v_phi(phi0 + h3) + 2*v_phi(phi0 - h3) - v_phi(phi0 - 2*h3)) / (2 * h3**3)
        xi_V2 = r0 * (vp3 / v0)

        # f'''' / f via 2nd-order central diff on v
        vp4 = (v_phi(phi0 + 2*h4) - 4*v_phi(phi0 + h4) + 6*v0 - 4*v_phi(phi0 - h4) + v_phi(phi0 - 2*h4)) / (h4**4)
        varpi_V3 = (r0**2) * (vp4 / v0)

        return eps_V, eta_V, xi_V2, varpi_V3

    return {
        "alpha": alpha, "F": F, "Fp": Fp, "v": v, "dphi_dy": dphi_dy,
        "dv_dphi": dv_dphi, "vpv": vpv, "phi_of_y": phi_of_y, "y_of_phi": y_of_phi,
        "V_of_phi": V_of_phi, "dV_dphi_of_phi": dV_dphi_of_phi, "Vp_V_of_phi": Vp_V_of_phi,
        "eps_V_of_y": eps_V_of_y, "slow_roll_params_y": slow_roll_params_y,
    }


# ==============================================================================
# 2. Exact Numerical Background Evolution (Klein-Gordon in e-folds N)
# ==============================================================================
def solve_exact_background(model, N_e=55.0):
    """
    Integrates the exact Einstein-frame background equations in e-folds N:
        dphi/dN = pi_phi
        dpi_phi/dN = -(3 - 0.5*pi_phi^2) * (pi_phi + V'/V)
    where eps_H = 0.5 * pi_phi^2 and H^2 = V / (3 - 0.5 * pi_phi^2).
    """
    # Slow-roll end & horizon exit for initial guess
    y_end_sr = brentq(lambda y: model["eps_V_of_y"](y) - 1.0, 0.1, 3.0)
    def dN_dy(y):
        return model["dphi_dy"](y) / model["vpv"](y)
    y_hi = -1.0 / (2.0 * model["alpha"]) * 0.999 if model["alpha"] < 0 else 500.0
    y_star_sr = brentq(lambda y: quad(dN_dy, y_end_sr, y, epsabs=1e-12, epsrel=1e-12)[0] - N_e,
                       y_end_sr + 1e-4, y_hi)

    # Start 15 e-folds before slow-roll horizon exit so trajectory is on exact attractor
    N_start_approx = N_e + 15.0
    def N_sr(y):
        return quad(dN_dy, y_end_sr, y, epsabs=1e-11, epsrel=1e-11)[0]
    y_init = brentq(lambda y: N_sr(y) - N_start_approx, y_star_sr, min(y_hi, 300.0))
    phi_init = model["phi_of_y"](y_init)
    pi_init = -model["vpv"](y_init)  # slow-roll initial velocity

    def rhs(N, state):
        phi, pi = state
        eps_H = 0.5 * pi**2
        vp_v = model["Vp_V_of_phi"](phi)
        return [pi, -(3.0 - eps_H) * (pi + vp_v)]

    def end_event(N, state):
        return 0.5 * state[1]**2 - 1.0  # eps_H = 1
    end_event.terminal = True
    end_event.direction = 1

    sol = solve_ivp(rhs, (0.0, 120.0), [phi_init, pi_init],
                    method="DOP853", events=end_event,
                    rtol=1e-11, atol=1e-13, dense_output=True)
    assert len(sol.t_events[0]) == 1, "Failed to reach eps_H = 1!"
    N_end = sol.t_events[0][0]
    N_star = N_end - N_e

    # Extract state & Hubble-flow parameters around N_star
    def state_at(N):
        return sol.sol(N)

    def eps_H_at(N):
        _, pi = state_at(N)
        return 0.5 * pi**2

    # Compute Hubble-flow hierarchy eps_1 = eps_H, eps_2 = d ln eps_1 / dN, eps_3 = d ln eps_2 / dN, eps_4 = d ln eps_3 / dN
    hN = 1e-3
    def ln_eps1(N): return np.log(eps_H_at(N))
    def eps2_at(N):
        return (ln_eps1(N + hN) - ln_eps1(N - hN)) / (2.0 * hN)
    def eps3_at(N):
        return (np.log(eps2_at(N + hN)) - np.log(eps2_at(N - hN))) / (2.0 * hN)
    def eps4_at(N):
        return (np.log(abs(eps3_at(N + hN))) - np.log(abs(eps3_at(N - hN)))) / (2.0 * hN)

    phi_star, pi_star = state_at(N_star)
    y_star = model["y_of_phi"](phi_star)
    eps1 = eps_H_at(N_star)
    eps2 = eps2_at(N_star)
    eps3 = eps3_at(N_star)
    eps4 = eps4_at(N_star)

    # First-order and second-order slow-roll / Hubble-flow observables
    # Exact 1st-order Hubble-flow:
    #   n_s = 1 - 2*eps1 - eps2
    #   r   = 16*eps1
    #   n_t = -2*eps1
    # Exact 2nd-order Stewart-Lyth / Hubble-flow (C = gamma_E + ln(2) - 2 ~ -0.729637):
    C_SL = 0.5772156649015329 + np.log(2.0) - 2.0
    ns_hf1 = 1.0 - 2.0 * eps1 - eps2
    ns_hf2 = 1.0 - 2.0 * eps1 - eps2 - 2.0 * eps1**2 - (2.0 * C_SL + 3.0) * eps1 * eps2 - C_SL * eps2 * eps3
    nt_hf1 = -2.0 * eps1
    nt_hf2 = -2.0 * eps1 - 2.0 * eps1**2 - 2.0 * (C_SL + 1.0) * eps1 * eps2
    r_hf1 = 16.0 * eps1
    # P_t / P_s at 2nd order: r = 16*eps1 * (1 - C_SL * eps2)
    # Wait: P_s ~ 1 - 2(C+1)eps1 - C*eps2, P_t ~ 1 - 2(C+1)eps1 => P_t/P_s ~ 1 + C*eps2
    r_hf2 = 16.0 * eps1 * (1.0 + C_SL * eps2)

    # Running alpha_s = dn_s / dln k = (dn_s / dN) / (1 - eps1)
    def ns_hf2_at(N):
        e1 = eps_H_at(N)
        e2 = eps2_at(N)
        e3 = eps3_at(N)
        return 1.0 - 2.0 * e1 - e2 - 2.0 * e1**2 - (2.0 * C_SL + 3.0) * e1 * e2 - C_SL * e2 * e3

    def ns_hf1_at(N):
        return 1.0 - 2.0 * eps_H_at(N) - eps2_at(N)

    # dN = (1 - eps1) dln k  =>  d/dln k = (1 - eps1)^{-1} d/dN
    alpha_s_hf = ((ns_hf1_at(N_star + hN) - ns_hf1_at(N_star - hN)) / (2.0 * hN)) / (1.0 - eps1)
    def alpha_s_at(N):
        e1 = eps_H_at(N)
        return ((ns_hf1_at(N + hN) - ns_hf1_at(N - hN)) / (2.0 * hN)) / (1.0 - e1)
    beta_s_hf = ((alpha_s_at(N_star + 2*hN) - alpha_s_at(N_star - 2*hN)) / (4.0 * hN)) / (1.0 - eps1)

    # Analytic potential slow-roll values at y_star (and y_star_sr)
    eps_V, eta_V, xi_V2, varpi_V3 = model["slow_roll_params_y"](y_star_sr)
    ns_sr = 1.0 - 6.0 * eps_V + 2.0 * eta_V
    r_sr = 16.0 * eps_V
    nt_sr = -2.0 * eps_V
    alpha_s_sr = -24.0 * eps_V**2 + 16.0 * eps_V * eta_V - 2.0 * xi_V2
    beta_s_sr = (-192.0 * eps_V**3 + 192.0 * eps_V**2 * eta_V
                 - 32.0 * eps_V * eta_V**2 - 24.0 * eps_V * xi_V2
                 + 2.0 * eta_V * xi_V2 + 2.0 * varpi_V3)

    # Energy scale & scalar amplitude A_s
    V_star = model["V_of_phi"](phi_star)
    H_star = np.sqrt(V_star / (3.0 - eps1))
    A_s_pred = H_star**2 / (8.0 * np.pi**2 * eps1)
    H_star_gev = H_star * M_PL_GEV
    V_star_quarter_gev = (V_star**0.25) * M_PL_GEV

    # Non-Gaussianity (Einstein frame metric f(R) is strictly canonical: c_s = 1)
    fNL_local = -(5.0 / 12.0) * (ns_hf1 - 1.0)
    # Exact canonical single-field equilateral limit (Maldacena 2003, astro-ph/0210603):
    # f_NL^equil = (5/12) * (eps2 + (17/6) * eps1)
    fNL_equil = (5.0 / 12.0) * (eps2 + (17.0 / 6.0) * eps1)

    return {
        "y_star_sr": y_star_sr,
        "y_star_num": y_star,
        "phi_star": phi_star,
        "eps_V": eps_V, "eta_V": eta_V, "xi_V2": xi_V2, "varpi_V3": varpi_V3,
        "eps1": eps1, "eps2": eps2, "eps3": eps3, "eps4": eps4,
        "ns_sr": ns_sr, "ns_hf1": ns_hf1, "ns_hf2": ns_hf2,
        "r_sr": r_sr, "r_hf1": r_hf1, "r_hf2": r_hf2,
        "nt_sr": nt_sr, "nt_hf1": nt_hf1, "nt_hf2": nt_hf2,
        "alpha_s_sr": alpha_s_sr, "alpha_s_hf": alpha_s_hf,
        "beta_s_sr": beta_s_sr, "beta_s_hf": beta_s_hf,
        "cons_sr": r_sr + 8.0 * nt_sr,
        "cons_hf1": r_hf1 + 8.0 * nt_hf1,
        "cons_hf2": r_hf2 + 8.0 * nt_hf2,
        "A_s_pred": A_s_pred,
        "H_star_gev": H_star_gev,
        "V_star_quarter_gev": V_star_quarter_gev,
        "fNL_local": fNL_local,
        "fNL_equil": fNL_equil,
    }


# ==============================================================================
# 3. Primordial Stochastic Gravitational-Wave Background Omega_GW(f) h^2
# ==============================================================================
def f_reheating_hz(T_reh_gev):
    """Frequency today of the mode re-entering the horizon at reheating T_reh [GeV]."""
    # Standard formula (e.g. Nakayama et al. 2008, Caprini & Figueroa 2018):
    # f_reh = (a_reh / a_0) * H_reh / (2 pi)
    # T_0 = 2.348e-13 GeV (2.7255 K)
    T0_gev = 2.348e-13
    a_ratio = (G_STAR_S0 / G_STAR_S_RH)**(1.0 / 3.0) * (T0_gev / T_reh_gev)
    H_reh_gev = np.sqrt(np.pi**2 * G_STAR_RH / 90.0) * (T_reh_gev**2) / M_PL_GEV
    # Convert GeV to Hz: 1 GeV / hbar = 1.519267e24 s^-1
    gev_to_hz = 1.519267447e24
    return a_ratio * (H_reh_gev / (2.0 * np.pi)) * gev_to_hz


def omega_gw_h2(f_hz, r, nt, alpha_t, T_reh_gev):
    """
    Primordial inflationary SGWB Omega_GW(f) h^2 with standard radiation transfer
    function and matter-dominated reheating suppression for f > f_reh(T_reh):
      - For f_eq << f < f_reh:
          Omega_GW(f) h^2 = (Omega_r h^2 / 24) * (g_*(T_hc)/g_*0) * (g_*s0/g_*s(T_hc))^(4/3) * P_t(f)
        With standard SM high-T factor (106.75 / 3.38) * (3.938 / 106.75)^(4/3) = 0.391
      - For f > f_reh: multiplied by (f_reh / f)^2 (for w_reh = 0 matter-like scalaron reheating)
        smoothed via Nakayama et al. (2008) transfer function T_2(f/f_reh).
      - For CMB (f = 1e-17 Hz ~ f_eq ~ 1.6e-17 Hz): include matter-domination enhancement T_1(f/f_eq).
    """
    # Primordial tensor power spectrum P_t(f) = r * A_s * (f/f_pivot)^(n_t + 0.5*alpha_t*ln(f/f_pivot))
    ln_ratio = np.log(f_hz / F_PIVOT_HZ)
    P_t = r * A_S_OBS * np.exp((nt + 0.5 * alpha_t * ln_ratio) * ln_ratio)

    # Radiation-era plateau prefactor
    g_ratio = (G_STAR_RH / 3.38) * (G_STAR_S0 / G_STAR_S_RH)**(4.0 / 3.0)
    # Wait: at CMB (10^-17 Hz), horizon re-entry is near matter-radiation equality (g_* ~ 3.38)
    f_eq_hz = 1.6e-17
    # Transfer function from Turner, White, Lidsey (1993) / Kuroyanagi et al. (2015)
    # T_eq(x) = 1 + 1.57 x + 3.42 x^2 where x = f_eq / f (gives ~ (f_eq/f)^2 for f < f_eq)
    x_eq = f_eq_hz / f_hz
    # Smooth g_* transition (1 for f >> f_eq, ~1/0.391 at f <= f_eq)
    g_eff = 1.0 if f_hz < 1e-10 else g_ratio
    T_eq = 1.0 + 1.57 * x_eq + 3.42 * x_eq**2

    # Reheating suppression (w_reh = 0, scalaron coherent oscillation)
    f_reh = f_reheating_hz(T_reh_gev)
    x_r = f_hz / f_reh
    # Nakayama et al. (2008) / Kuroyanagi et al. (2015):
    T_reh = 1.0 / (1.0 - 0.32 * x_r**1.5 + 1.08 * x_r**2) if x_r < 1e3 else 1.0 / (1.08 * x_r**2)

    return (OMEGA_R_H2 / 24.0) * g_eff * P_t * T_eq * T_reh


# ==============================================================================
# 4. Run full analysis and print structured tables
# ==============================================================================
def main():
    print("=" * 110)
    print("WAVE 10 AGENT 10: STAROBINSKY + gamma_3 R^3 MULTI-OBSERVABLE SIGNATURE MATRIX")
    print(f"M_St = {M_ST:.4e} M_Pl | N_e = {N_E_TARGET:.1f} | M_Pl = {M_PL_GEV:.3e} GeV | A_s(obs) = {A_S_OBS:.2e}")
    print(f"Action: f(R) = R + R^2/(6 M_St^2) + (gamma_3 / M_St^4) R^3  [c_s = 1 in Einstein frame]")
    print("=" * 110)

    results = []
    for g3 in GAMMA3_GRID:
        model = make_model(g3)
        res = solve_exact_background(model, N_E_TARGET)
        res["gamma3"] = g3
        results.append(res)

    # Table 1: Slow-roll & Exact Numerical Background Observables
    print("\n[TABLE 1] EXACT NUMERICAL HUBBLE-FLOW OBSERVABLES (N_e = 55, c_s = 1)")
    hdr1 = f"{'gamma_3':>11s} | {'y*_num':>7s} | {'n_s(HF1)':>9s} | {'n_s(HF2)':>9s} | {'r(HF1)':>9s} | {'r(HF2)':>9s} | {'alpha_s':>10s} | {'beta_s':>10s} | {'n_t(HF1)':>10s} | {'r+8nt(HF2)':>10s}"
    print(hdr1)
    print("-" * len(hdr1))
    for r in results:
        print(f"{r['gamma3']:+11.3e} | {r['y_star_num']:7.3f} | {r['ns_hf1']:9.6f} | {r['ns_hf2']:9.6f} | "
              f"{r['r_hf1']:9.6f} | {r['r_hf2']:9.6f} | {r['alpha_s_hf']:+10.3e} | {r['beta_s_hf']:+10.3e} | "
              f"{r['nt_hf1']:+10.3e} | {r['cons_hf2']:+10.3e}")

    print("\n[TABLE 1b] ANALYTIC SLOW-ROLL (POTENTIAL) VS. NUMERICAL CHECK (gamma_3 = 0 and -3.075e-6)")
    hdr1b = f"{'gamma_3':>11s} | {'n_s(SR)':>9s} | {'r(SR)':>9s} | {'alpha_s(SR)':>11s} | {'beta_s(SR)':>11s} | {'n_t(SR)':>10s} | {'r+8nt(SR)':>10s} | {'A_s(pred)':>10s} | {'H*(GeV)':>10s}"
    print(hdr1b)
    print("-" * len(hdr1b))
    for r in results:
        print(f"{r['gamma3']:+11.3e} | {r['ns_sr']:9.6f} | {r['r_sr']:9.6f} | {r['alpha_s_sr']:+11.3e} | "
              f"{r['beta_s_sr']:+11.3e} | {r['nt_sr']:+10.3e} | {r['cons_sr']:+10.3e} | {r['A_s_pred']:10.3e} | {r['H_star_gev']:10.3e}")

    # Table 2: Shifts relative to pure Starobinsky (gamma_3 = 0)
    r0 = results[0]
    r_max = results[-1]
    print("\n[TABLE 2] SHIFTS RELATIVE TO PURE STAROBINSKY (gamma_3 = 0 -> -3.075e-6)")
    print(f"  Delta n_s (HF1)    = {r_max['ns_hf1'] - r0['ns_hf1']:+.6f}  (SR: {r_max['ns_sr'] - r0['ns_sr']:+.6f})")
    print(f"  Delta r   (HF1)    = {r_max['r_hf1'] - r0['r_hf1']:+.6f}  (SR: {r_max['r_sr'] - r0['r_sr']:+.6f}, frac: {(r_max['r_hf1']/r0['r_hf1']-1)*100:+.2f}%)")
    print(f"  Delta alpha_s (HF) = {r_max['alpha_s_hf'] - r0['alpha_s_hf']:+.3e}  (SR: {r_max['alpha_s_sr'] - r0['alpha_s_sr']:+.3e})")
    print(f"  Delta beta_s  (HF) = {r_max['beta_s_hf'] - r0['beta_s_hf']:+.3e}  (SR: {r_max['beta_s_sr'] - r0['beta_s_sr']:+.3e})")
    print(f"  Delta n_t (HF1)    = {r_max['nt_hf1'] - r0['nt_hf1']:+.3e}  (SR: {r_max['nt_sr'] - r0['nt_sr']:+.3e})")
    print(f"  r + 8 n_t (HF1)    = {r_max['cons_hf1']:+.3e}  (exact 0 at leading SR)")
    print(f"  r + 8 n_t (HF2)    = {r_max['cons_hf2']:+.3e}  (pure 2nd-order Stewart-Lyth)")

    # Table 3: Primordial Non-Gaussianity
    print("\n[TABLE 3] PRIMORDIAL NON-GAUSSIANITY (EINSTEIN FRAME: c_s = 1 IDENTICALLY)")
    hdr3 = f"{'gamma_3':>11s} | {'c_s':>5s} | {'f_NL^local':>11s} | {'Delta f_NL^loc':>14s} | {'f_NL^equil(SR)':>14s} | {'Delta f_NL^eq':>13s}"
    print(hdr3)
    print("-" * len(hdr3))
    for r in results:
        print(f"{r['gamma3']:+11.3e} | {1.0:5.2f} | {r['fNL_local']:+11.6f} | {r['fNL_local'] - r0['fNL_local']:+14.6f} | "
              f"{r['fNL_equil']:+14.6f} | {r['fNL_equil'] - r0['fNL_equil']:+13.6f}")

    # Table 4: Stochastic GW Background Omega_GW(f) h^2
    freqs = [
        ("CMB",   1.0e-17),
        ("PTA",   1.0e-8),
        ("LISA",  1.0e-3),
        ("DECIGO", 0.1),
        ("ET",    10.0),
    ]
    print("\n[TABLE 4] INFLATIONARY SGWB Omega_GW(f) h^2 FOR T_reh = 10^9 GeV vs 10^13 GeV")
    print(f"  f_reh(10^9 GeV)  = {f_reheating_hz(1e9):.3e} Hz")
    print(f"  f_reh(10^13 GeV) = {f_reheating_hz(1e13):.3e} Hz")
    for T_reh in [1e9, 1e13]:
        print(f"\n  --- T_reh = {T_reh:.0e} GeV ---")
        hdr4 = f"  {'gamma_3':>11s} | " + " | ".join(f"{name:>10s}" for name, _ in freqs)
        print(hdr4)
        print("  " + "-" * (len(hdr4) - 2))
        for r in [results[0], results[3], results[-1]]:
            # alpha_t = dn_t/dln k = -2 * eps1 * eps2 / (1 - eps1)
            alpha_t = -2.0 * r["eps1"] * r["eps2"] / (1.0 - r["eps1"])
            vals = [omega_gw_h2(f, r["r_hf1"], r["nt_hf1"], alpha_t, T_reh) for _, f in freqs]
            print(f"  {r['gamma3']:+11.3e} | " + " | ".join(f"{v:10.3e}" for v in vals))

    # Ratio / fractional shift at each frequency between g3 = -3.075e-6 and g3 = 0
    print("\n  --- Relative Enhancement Omega_GW(g3=-3.075e-6) / Omega_GW(0) ---")
    for T_reh in [1e9, 1e13]:
        alpha_t0 = -2.0 * r0["eps1"] * r0["eps2"] / (1.0 - r0["eps1"])
        alpha_tm = -2.0 * r_max["eps1"] * r_max["eps2"] / (1.0 - r_max["eps1"])
        ratios = [omega_gw_h2(f, r_max["r_hf1"], r_max["nt_hf1"], alpha_t0 if False else alpha_tm, T_reh) /
                  omega_gw_h2(f, r0["r_hf1"], r0["nt_hf1"], alpha_t0, T_reh) for _, f in freqs]
        print(f"  T_reh={T_reh:.0e} GeV | " + " | ".join(f"{name}:{rat:.4f}x" for (name, _), rat in zip(freqs, ratios)))

if __name__ == "__main__":
    main()
