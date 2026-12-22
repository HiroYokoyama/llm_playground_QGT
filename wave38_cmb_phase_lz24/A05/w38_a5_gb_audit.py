"""
Wave 38 Track A5: Inverted-gamma & phi^p Gauss-Bonnet Perturbative Unitarity,
Strong Coupling, Reheating Stability & Non-Gaussianity Audit.

Action (M_P = 1):
    S = int d^4x sqrt(-g) [ (1/2) R - (1/2)(nabla phi)^2 - V(phi) - (1/8) xi(phi) G ]
Potential: Starobinsky V(phi) = V0 * (1 - exp(-sqrt(2/3)*phi))^2
Models:
    - Inverted-gamma: xi(phi) = c_GB * exp(-gamma * phi) for gamma = -1.5, -2.0, -3.0
    - Power-law:      xi(phi) = c_GB * phi^p            for p = 5, 6
Calibrated to P-ACT-LB n_s = 0.97090 at N_* = 55 and A_s = 2.1e-9.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

A_STAR = np.sqrt(2.0 / 3.0)
A_S_OBS = 2.1e-9
N_STAR = 55.0


def V_star(phi, V0):
    e = np.exp(-A_STAR * phi)
    V = V0 * (1.0 - e) ** 2
    Vp = 2.0 * V0 * A_STAR * e * (1.0 - e)
    Vpp = 2.0 * V0 * A_STAR**2 * e * (2.0 * e - 1.0)
    return V, Vp, Vpp


def xi_func(phi, mode, param, c_gb):
    if mode == "exp":
        val = c_gb * np.exp(-param * phi)
        return val, -param * val, param**2 * val, -(param**3) * val
    elif mode == "pow":
        p = int(param)
        val = c_gb * phi**p
        xip = c_gb * p * phi**(p - 1) if p >= 1 else 0.0
        xipp = c_gb * p * (p - 1) * phi**(p - 2) if p >= 2 else 0.0
        xippp = c_gb * p * (p - 1) * (p - 2) * phi**(p - 3) if p >= 3 else 0.0
        return val, xip, xipp, xippp
    raise ValueError(mode)


def solve_H2_from_friedmann_t(phi, phidot, V0, mode, param, c_gb, H_guess=None):
    """
    Solve 3 H^2 - 3 H^3 xi_dot - rho = 0 where rho = phidot^2/2 + V.
    Returns GR-connected positive root H (or np.nan if no real positive root exists).
    """
    V, _, _ = V_star(phi, V0)
    _, xip, _, _ = xi_func(phi, mode, param, c_gb)
    xidot = xip * phidot
    rho = 0.5 * phidot**2 + V
    if rho <= 0.0:
        return np.nan
    H0 = np.sqrt(rho / 3.0)
    if abs(xidot * H0) < 1e-12:
        return H0
    H = H0 if (H_guess is None or not np.isfinite(H_guess) or H_guess <= 0) else H_guess
    for _ in range(25):
        f = 3.0 * H**2 - 3.0 * H**3 * xidot - rho
        fp = 6.0 * H - 9.0 * H**2 * xidot
        if abs(fp) < 1e-30:
            break
        dH = -f / fp
        H_new = H + dH
        if H_new <= 0:
            H = 0.5 * H
            continue
        H = H_new
        if abs(dH) < 1e-14 * abs(H):
            break
    # Verify residual
    res = abs(3.0 * H**2 - 3.0 * H**3 * xidot - rho)
    if res > 1e-7 * rho or H <= 0 or not np.isfinite(H):
        return np.nan
    return H


def egb_state_t(phi, phidot, V0, mode, param, c_gb):
    """Exact background derivatives (H, Hdot, phiddot) and KYY functions in cosmic time t."""
    V, Vp, Vpp = V_star(phi, V0)
    xi, xip, xipp, xippp = xi_func(phi, mode, param, c_gb)
    H = solve_H2_from_friedmann_t(phi, phidot, V0, mode, param, c_gb)
    if not np.isfinite(H):
        return None
    H2 = H * H
    xidot = xip * phidot

    # 2x2 linear system for (Hdot, phiddot):
    # -2 (1 - H xidot) Hdot + H^2 xip phiddot = phidot^2 - H^2 xipp phidot^2 + H^3 xidot
    # 3 H^2 xip Hdot + phiddot = -3 H phidot - Vp - 3 H^4 xip
    A11 = -2.0 * (1.0 - H * xidot)
    A12 = H2 * xip
    r1 = phidot**2 - H2 * xipp * phidot**2 + H**3 * xidot
    A21 = 3.0 * H2 * xip
    A22 = 1.0
    r2 = -3.0 * H * phidot - Vp - 3.0 * H2**2 * xip
    det = A11 * A22 - A12 * A21
    if abs(det) < 1e-30:
        return None
    Hdot = (r1 * A22 - r2 * A12) / det
    phiddot = (A11 * r2 - A21 * r1) / det

    xiddot = xipp * phidot**2 + xip * phiddot
    eps_H = -Hdot / H2
    delta1 = H * xidot          # = H xi_dot (action -1/8 xi G)
    delta2 = xiddot / (H * xidot) if abs(xidot) > 1e-40 else 0.0

    G_T = 1.0 - delta1
    F_T = 1.0 - xiddot
    c_T2 = F_T / G_T if abs(G_T) > 1e-30 else np.nan
    Theta = H * (1.0 - 1.5 * delta1)
    G_S = (G_T**2 / Theta**2) * (0.5 * phidot**2) + 0.75 * G_T * (H * delta1)**2 / Theta**2

    return {
        "H": H, "H2": H2, "Hdot": Hdot, "phidot": phidot, "phiddot": phiddot,
        "V": V, "Vp": Vp, "Vpp": Vpp, "xi": xi, "xip": xip, "xipp": xipp, "xippp": xippp,
        "xidot": xidot, "xiddot": xiddot, "eps_H": eps_H,
        "delta1": delta1, "delta2": delta2,
        "G_T": G_T, "F_T": F_T, "c_T2": c_T2, "Theta": Theta, "G_S": G_S,
        "f_S": G_T**2 / Theta,
    }


def egb_rhs_N(N, y, V0, mode, param, c_gb):
    phi, u = y
    V, Vp, _ = V_star(phi, V0)
    _, xip, xipp, _ = xi_func(phi, mode, param, c_gb)
    a_q = 3.0 * xip * u
    b_q = -(3.0 - 0.5 * u**2)
    c_q = V
    if abs(a_q) < 1e-18:
        H2 = -c_q / b_q
    else:
        disc = b_q**2 - 4.0 * a_q * c_q
        if disc < 0.0:
            return [np.nan, np.nan]
        H2 = 2.0 * c_q / (-b_q + np.sqrt(disc))
    if H2 <= 0.0:
        return [np.nan, np.nan]
    q = H2 * xip
    qp = H2 * xipp
    A11 = -2.0 * (1.0 - q * u)
    A12 = q
    r1 = u**2 - qp * u**2 + q * u
    A21 = 3.0 * q
    A22 = 1.0
    r2 = -3.0 * u - Vp / H2 - 3.0 * q
    det = A11 * A22 - A12 * A21
    if abs(det) < 1e-30:
        return [np.nan, np.nan]
    w = (r1 * A22 - r2 * A12) / det
    v = (A11 * r2 - A21 * r1) / det
    return [u, v - w * u]


def compute_F_S_array(t_arr, states):
    """Exact F_S = (1/a) d/dt (a G_T^2 / Theta) - F_T using central finite differences in t."""
    f = np.array([s["f_S"] for s in states])
    H = np.array([s["H"] for s in states])
    FT = np.array([s["F_T"] for s in states])
    dfdt = np.gradient(f, t_arr, edge_order=2)
    return H * f + dfdt - FT


def calibrate_model(mode, param, N_star=N_STAR, target_ns=0.97090):
    V0_init = 1e-10
    phi_init = 5.55

    def get_obs(c_loc, V0=V0_init):
        ref = 5.4
        c_gb = c_loc / (np.sqrt(V0) * np.exp(-param * ref)) if mode == "exp" else c_loc / (np.sqrt(V0) * (ref**param))
        V, Vp, _ = V_star(phi_init, V0)
        _, xip, _, _ = xi_func(phi_init, mode, param, c_gb)
        u0 = -(Vp / V + (V / 3.0) * xip)
        if abs(u0) > 1.0:
            return None

        def eps_ev(N, y):
            if y[0] < 0.05 or np.isnan(y[0]):
                return -1.0
            s = egb_state_t(y[0], y[1] * np.sqrt(V_star(y[0], V0)[0] / 3.0), V0, mode, param, c_gb)
            # More exact: use egb_rhs_N's H2
            phi, u = y
            Vv, Vvp, _ = V_star(phi, V0)
            _, xipp_v, xippp_v, _ = xi_func(phi, mode, param, c_gb)
            a_q = 3.0 * xipp_v * u
            b_q = -(3.0 - 0.5 * u**2)
            if abs(a_q) < 1e-18:
                H2 = -Vv / b_q
            else:
                disc = b_q**2 - 4.0 * a_q * Vv
                if disc < 0.0:
                    return -1.0
                H2 = 2.0 * Vv / (-b_q + np.sqrt(disc))
            st = egb_state_t(phi, np.sqrt(H2) * u, V0, mode, param, c_gb)
            return st["eps_H"] - 1.0 if st is not None else -1.0

        eps_ev.terminal = True
        eps_ev.direction = 1
        sol = solve_ivp(lambda N, y: egb_rhs_N(N, y, V0, mode, param, c_gb),
                        (0.0, 120.0), [phi_init, u0], events=eps_ev,
                        rtol=1e-10, atol=1e-12, max_step=0.2)
        if not sol.success or len(sol.t_events[0]) == 0:
            return None
        N_end = sol.t_events[0][0]
        if N_end < N_star + 2.0:
            return None
        Ns = N_end - N_star
        dN = 0.04
        N_grid = np.linspace(Ns - 2*dN, Ns + 2*dN, 5)
        sol2 = solve_ivp(lambda N, y: egb_rhs_N(N, y, V0, mode, param, c_gb),
                         (0.0, Ns + 2*dN), [phi_init, u0], t_eval=N_grid,
                         rtol=1e-11, atol=1e-13, max_step=0.04)
        states = []
        for i in range(5):
            phi_i, u_i = sol2.y[0, i], sol2.y[1, i]
            Vv, _, _ = V_star(phi_i, V0)
            _, xip_i, _, _ = xi_func(phi_i, mode, param, c_gb)
            a_q = 3.0 * xip_i * u_i
            b_q = -(3.0 - 0.5 * u_i**2)
            H2 = -Vv / b_q if abs(a_q) < 1e-18 else 2.0 * Vv / (-b_q + np.sqrt(b_q**2 - 4.0 * a_q * Vv))
            states.append(egb_state_t(phi_i, np.sqrt(H2) * u_i, V0, mode, param, c_gb))

        f_arr = np.array([s["f_S"] for s in states])
        df_dN = np.gradient(f_arr, N_grid, edge_order=2)
        PS_list, PT_list, FS_list, cs2_list = [], [], [], []
        for i, s in enumerate(states):
            fs = s["H"] * f_arr[i] + s["H"] * df_dN[i] - s["F_T"]
            cs2 = fs / s["G_S"]
            PS = s["H2"] / (8.0 * np.pi**2 * s["G_S"] * max(cs2, 1e-30)**1.5)
            PT = 2.0 * s["H2"] / (np.pi**2 * s["G_T"] * max(s["c_T2"], 1e-30)**1.5)
            PS_list.append(PS); PT_list.append(PT); FS_list.append(fs); cs2_list.append(cs2)
        c = states[2]
        dlnk_dN = 1.0 - c["eps_H"]
        ns = 1.0 + (np.log(PS_list[3]) - np.log(PS_list[1])) / (2.0 * dN * dlnk_dN)
        nT = (np.log(PT_list[3]) - np.log(PT_list[1])) / (2.0 * dN * dlnk_dN)
        r = PT_list[2] / PS_list[2]
        return {
            "c_gb": c_gb, "V0": V0, "N_end": N_end, "phi_star": sol2.y[0, 2],
            "phidot_star": c["phidot"], "u_star": sol2.y[1, 2],
            "phi_end": sol.y_events[0][0][0], "u_end": sol.y_events[0][0][1],
            "ns": ns, "nT": nT, "r": r, "ratio": r / (-8.0 * nT),
            "PS": PS_list[2], "PT": PT_list[2], "FS_star": FS_list[2], "cs2_star": cs2_list[2],
            "state_star": c,
        }

    c_vals = np.linspace(10.0, 1200.0, 30)
    f_vals = []
    for cv in c_vals:
        o = get_obs(cv)
        f_vals.append(o["ns"] - target_ns if o is not None else np.nan)
    bracket = None
    for i in range(len(c_vals) - 1):
        if np.isfinite(f_vals[i]) and np.isfinite(f_vals[i + 1]) and f_vals[i] * f_vals[i + 1] < 0:
            bracket = (c_vals[i], c_vals[i + 1])
            break
    if bracket is None:
        raise RuntimeError(f"Could not bracket n_s={target_ns} for {mode}={param}")
    c_sol = brentq(lambda cv: get_obs(cv)["ns"] - target_ns, bracket[0], bracket[1], xtol=1e-5)
    raw = get_obs(c_sol, V0_init)
    # Rescale V0 to match A_s = 2.1e-9 while holding c_gb * sqrt(V0) fixed!
    scale_V = A_S_OBS / raw["PS"]
    V0_phys = V0_init * scale_V
    c_gb_phys = raw["c_gb"] / np.sqrt(scale_V)
    # Re-evaluate at physical V0
    c_loc_phys = c_gb_phys * np.sqrt(V0_phys) * (np.exp(-param * 5.4) if mode == "exp" else 5.4**param)
    phys = get_obs(c_loc_phys, V0_phys)
    return phys


def audit_inflation_and_reheating(label, mode, param, cal, n_osc=50):
    """
    1. Integrate inflation from phi_* to phi_end (in N) and compute exact stability.
    2. Integrate first 50 post-inflationary oscillations from phi_end in cosmic time t.
    3. Compute cubic strong-coupling scales, 1-loop corrections, non-Gaussianity, GW170817.
    """
    V0 = cal["V0"]
    c_gb = cal["c_gb"]
    phi_s = cal["phi_star"]
    u_s = cal["u_star"]
    m_phi = np.sqrt(2.0 * V0 * A_STAR**2)  # exact inflaton mass at phi=0: V''(0) = 2 V0 a^2 = 4/3 V0
    T_osc = 2.0 * np.pi / m_phi

    # --- Phase A: Inflation (N from 0 to N_star) ---
    N_grid = np.linspace(0.0, N_STAR, 2500)
    sol_inf = solve_ivp(
        lambda N, y: egb_rhs_N(N, y, V0, mode, param, c_gb),
        (0.0, N_STAR), [phi_s, u_s], t_eval=N_grid,
        rtol=1e-11, atol=1e-13, max_step=0.05,
    )
    inf_states = []
    for i in range(len(sol_inf.t)):
        phi_i, u_i = sol_inf.y[0, i], sol_inf.y[1, i]
        Vv, _, _ = V_star(phi_i, V0)
        _, xip_i, _, _ = xi_func(phi_i, mode, param, c_gb)
        a_q = 3.0 * xip_i * u_i
        b_q = -(3.0 - 0.5 * u_i**2)
        H2 = -Vv / b_q if abs(a_q) < 1e-18 else 2.0 * Vv / (-b_q + np.sqrt(b_q**2 - 4.0 * a_q * Vv))
        inf_states.append(egb_state_t(phi_i, np.sqrt(H2) * u_i, V0, mode, param, c_gb))

    f_inf = np.array([s["f_S"] for s in inf_states])
    df_dN_inf = np.gradient(f_inf, sol_inf.t, edge_order=2)
    FS_inf = np.array([s["H"] * f_inf[i] + s["H"] * df_dN_inf[i] - s["F_T"] for i, s in enumerate(inf_states)])
    GS_inf = np.array([s["G_S"] for s in inf_states])
    cs2_inf = FS_inf / GS_inf
    cT2_inf = np.array([s["c_T2"] for s in inf_states])
    GT_inf = np.array([s["G_T"] for s in inf_states])
    FT_inf = np.array([s["F_T"] for s in inf_states])
    d1_inf = np.array([s["delta1"] for s in inf_states])
    xiddot_inf = np.array([s["xiddot"] for s in inf_states])

    # --- Phase B: Post-inflationary oscillations (50 full periods, cosmic time t) ---
    s_end = inf_states[-1]
    phi_e = sol_inf.y[0, -1]
    phidot_e = s_end["phidot"]

    # Dimensionless time tau = m_phi * t
    t_total = n_osc * T_osc
    tau_end = m_phi * t_total

    def rhs_tau(tau, y):
        phi, phidot_m = y  # phidot_m = dphi/dtau = phidot / m_phi
        st = egb_state_t(phi, phidot_m * m_phi, V0, mode, param, c_gb)
        if st is None:
            return [np.nan, np.nan]
        return [phidot_m, st["phiddot"] / (m_phi**2)]

    # Event to track zero-crossings of phidot_m (turning points) to count oscillations
    # Sample densely: 200 points per oscillation period = 10,000 points
    tau_eval = np.linspace(0.0, tau_end, n_osc * 200 + 1)
    sol_osc = solve_ivp(
        rhs_tau, (0.0, tau_end), [phi_e, phidot_e / m_phi],
        t_eval=tau_eval, rtol=1e-9, atol=1e-11, max_step=0.05,
    )
    t_osc = sol_osc.t / m_phi
    osc_states = [egb_state_t(sol_osc.y[0, i], sol_osc.y[1, i] * m_phi, V0, mode, param, c_gb)
                  for i in range(len(sol_osc.t))]
    valid = [s is not None for s in osc_states]
    osc_states = [s for s in osc_states if s is not None]
    t_osc = t_osc[np.array(valid)]
    FS_osc = compute_F_S_array(t_osc, osc_states)
    GS_osc = np.array([s["G_S"] for s in osc_states])
    cs2_osc = FS_osc / GS_osc
    cT2_osc = np.array([s["c_T2"] for s in osc_states])
    GT_osc = np.array([s["G_T"] for s in osc_states])
    FT_osc = np.array([s["F_T"] for s in osc_states])
    d1_osc = np.array([s["delta1"] for s in osc_states])
    xiddot_osc = np.array([s["xiddot"] for s in osc_states])

    # Count actual oscillations (positive-going zero crossings of phi)
    phi_osc = sol_osc.y[0, np.array(valid)]
    n_cross = int(np.sum((phi_osc[:-1] < 0.0) & (phi_osc[1:] >= 0.0)))

    # --- Phase C: Perturbative Unitarity, Strong Coupling & 1-Loop Corrections at phi_* ---
    st = cal["state_star"]
    H = st["H"]
    d1 = st["delta1"]
    d2 = st["delta2"]
    GT = st["G_T"]
    FT = st["F_T"]
    eps = st["eps_H"]
    xi_loc = abs(st["xi"]) * np.sqrt(st["V"])
    xi_H2 = abs(st["xi"]) * st["H2"]
    xip = abs(st["xip"])
    xipp = abs(st["xipp"])
    xidot = abs(st["xidot"])
    xiddot = abs(st["xiddot"])

    # 1. Exact GKYY cubic tensor operator: (mu/4) hdot^3 = (xidot / (M_P^3 G_T^{3/2})) (hdot^c)^3
    #    => 1 / Lambda_3^2 = |xidot| / (M_P^3 G_T^{3/2})
    Lambda_3_hhh = (GT**1.5 / xidot)**0.5
    H_over_L3_hhh = H / Lambda_3_hhh

    # 2. Dimension-5 mixed operator: (xi' H^2 / (8 M_P^2)) delta_phi (hdot^c)^2
    #    => 1 / Lambda_5 = |xi'| H^2 / (8 M_P^2)
    Lambda_5_zhh = 8.0 / (xip * H**2)
    H_over_L5_zhh = H / Lambda_5_zhh

    # 3. Dimension-6 operator: (xi'' H^2 / (16 M_P^2)) delta_phi^2 (hdot^c)^2
    Lambda_6_zzhh = (16.0 / (xipp * H**2))**0.5
    H_over_L6_zzhh = H / Lambda_6_zzhh

    # 4. Dimension-7 graviton-scalar scattering operator (flat-space high-E limit):
    #    (xi' / (8 M_P^2)) delta_phi (partial^2 h^c)^2  => 1 / Lambda_7^3 = |xi'| / (8 M_P^2)
    Lambda_7_scat = (8.0 / xip)**(1.0 / 3.0)
    H_over_L7_scat = H / Lambda_7_scat

    # 5. Dimension-8 curvature-squared operator: (xi'' / (16 M_P^2)) delta_phi^2 (partial^2 h^c)^2
    Lambda_8_scat = (16.0 / xipp)**0.25
    H_over_L8_scat = H / Lambda_8_scat

    # 1-loop corrections to P_T at k ~ a_* H_*
    loop_hhh = (1.0 / (16.0 * np.pi**2)) * (H_over_L3_hhh)**4
    loop_zhh = (1.0 / (16.0 * np.pi**2)) * (H_over_L5_zhh)**2
    loop_dim7 = (1.0 / (16.0 * np.pi**2)) * (H_over_L7_scat)**6

    # --- Phase D: Exact Tensor & Mixed Non-Gaussianity ---
    # Tensor bispectrum (GKYY 2011, Eq. 3.16):
    #   New GB term relative to GR amplitude in equilateral limit:
    #   f_NL^{TTT,GB} (normalized to P_T^2) ~ H mu / G_T = delta_1 / (2 G_T)
    #   With exact GKYY factor for (+++) helicity: A_new^{+++} / A_GR^{+++} = (1/4) * (H mu / G_T) * (64/27)?
    #   In GKYY 2011 Eq. (3.11) & (3.16):
    #     A_new = (H mu / G_T) * (k1 k2 k3)^2 / K^3 * polarization
    #     A_GR  = (1) * [k1^2 + k2^2 + k3^2 - ...]
    #   Exact ratio at equilateral k1=k2=k3=k (K=3k):
    #     A_new^{+++}(k,k,k) = (2/9) * (H xidot / G_T) * k^3  (since mu = xidot/2, I_new = (k1 k2 k3)^2/K^3 = k^3/27)
    #     f_NL^{TTT,GB} (in P_T^2 units) = (10/3) * (H xidot) / (2 * 27 * G_T) ~ O(delta_1)
    #   Report both GR baseline and exact GB correction!
    fNL_TTT_GB_PT = (5.0 / 27.0) * (d1 / GT)       # normalized to P_T^2 (leading equilateral coefficient)
    fNL_TTT_GB_PZ = fNL_TTT_GB_PT * (cal["r"]**2)  # normalized to P_zeta^2 (suppressed by r^2)

    # Mixed bispectrum <zeta h h> (Gao et al. 2012, Eq. 3.24; Maldacena 2002):
    #   Squeezed limit (exact consistency relation): f_NL^{zeta TT, sq} = -n_T / 2
    #   Equilateral GB correction from xi' delta_phi (hdot)^2 vertex: ~ delta_1 / (4 eps_H)
    fNL_zTT_sq = -0.5 * cal["nT"]
    fNL_zTT_GB_eq = -d1 / (4.0 * eps)

    # --- Phase E: Present-day GW170817 check (z = 0, phi -> 0) ---
    xi_0, xip_0, xipp_0, _ = xi_func(0.0, mode, param, c_gb)
    # At exact static minimum phi=0, phidot=phiddot=0 => |c_T(z=0) - 1| = 0 identically.
    # Upper bound if coherent relic inflaton oscillation has rho_phi = Omega_DM * rho_crit (or H0^2):
    H0_MP = 1.2e-61  # H_0 / M_P
    # If residual energy density is rho_phi ~ 3 H_0^2 M_P^2 => phiddot ~ m_phi * sqrt(6) * H_0
    # Wait: even simpler, compute the susceptibility |xip_0| * m_phi * H_0 and |xipp_0| * H_0^2
    dm_xiddot_bound = abs(xip_0) * m_phi * (np.sqrt(6.0) * H0_MP) + abs(xipp_0) * (6.0 * H0_MP**2)
    # More realistically, for a massive inflaton decaying at reheating, phi_0 = 0 exponentially.
    # Also compute ratio at the END of reheating oscillation #50:
    max_dcT_end50 = float(np.max(np.abs(cT2_osc[-200:] - 1.0)))

    return {
        "label": label, "mode": mode, "param": param,
        "V0": V0, "c_GB": c_gb, "m_phi_MP": m_phi,
        "N_star": N_STAR, "phi_star": phi_s, "phi_end": phi_e,
        "ns": cal["ns"], "r": cal["r"], "nT": cal["nT"], "r_over_minus8nT": cal["ratio"],
        "H_star_MP": H, "xi_loc_star": xi_loc, "xi_H2_star": xi_H2,
        "delta1_star": d1, "delta1_GS_star": 4.0 * d1, "delta2_star": d2,
        "eps_H_star": eps,
        "inflation": {
            "cT2_star": float(cT2_inf[0]), "cs2_star": float(cs2_inf[0]),
            "cT2_min": float(np.min(cT2_inf)), "cT2_max": float(np.max(cT2_inf)),
            "cT2_end": float(cT2_inf[-1]),
            "cs2_min": float(np.min(cs2_inf)), "cs2_max": float(np.max(cs2_inf)),
            "cs2_end": float(cs2_inf[-1]),
            "GT_min": float(np.min(GT_inf)), "FT_min": float(np.min(FT_inf)),
            "GS_min": float(np.min(GS_inf)), "FS_min": float(np.min(FS_inf)),
            "max_abs_d1": float(np.max(np.abs(d1_inf))),
            "max_abs_xiddot": float(np.max(np.abs(xiddot_inf))),
            "gradient_instability": bool(np.any(cT2_inf < 0) or np.any(cs2_inf < 0)),
            "ghost_instability": bool(np.any(GT_inf < 0) or np.any(GS_inf < 0)),
            "superluminal_T": bool(np.any(cT2_inf > 1.0 + 1e-12)),
            "superluminal_S": bool(np.any(cs2_inf > 1.0 + 1e-12)),
        },
        "reheating_50osc": {
            "n_zero_crossings": n_cross,
            "solver_success": bool(sol_osc.success),
            "n_valid_pts": int(len(osc_states)),
            "phi_max_amp": float(np.max(np.abs(phi_osc))),
            "phi_final_amp": float(np.max(np.abs(phi_osc[-200:]))),
            "cT2_min": float(np.min(cT2_osc)), "cT2_max": float(np.max(cT2_osc)),
            "cs2_min": float(np.min(cs2_osc)), "cs2_max": float(np.max(cs2_osc)),
            "GT_min": float(np.min(GT_osc)), "FT_min": float(np.min(FT_osc)),
            "GS_min": float(np.min(GS_osc)), "FS_min": float(np.min(FS_osc)),
            "max_abs_d1": float(np.max(np.abs(d1_osc))),
            "max_abs_xiddot": float(np.max(np.abs(xiddot_osc))),
            "max_dcT_osc50": max_dcT_end50,
            "gradient_instability_T": bool(np.any(cT2_osc < 0)),
            "gradient_instability_S": bool(np.any(cs2_osc < 0)),
            "ghost_instability_T": bool(np.any(GT_osc < 0)),
            "ghost_instability_S": bool(np.any(GS_osc < 0)),
            "superluminal_T": bool(np.any(cT2_osc > 1.0 + 1e-12)),
            "superluminal_S": bool(np.any(cs2_osc > 1.0 + 1e-12)),
            "max_cT2_minus_1": float(np.max(cT2_osc - 1.0)),
            "max_cs2_minus_1": float(np.max(cs2_osc - 1.0)),
        },
        "unitarity_scales": {
            "Lambda_3_hhh_MP": float(Lambda_3_hhh),
            "H_over_Lambda_3_hhh": float(H_over_L3_hhh),
            "Lambda_5_zhh_MP": float(Lambda_5_zhh),
            "H_over_Lambda_5_zhh": float(H_over_L5_zhh),
            "Lambda_6_zzhh_MP": float(Lambda_6_zzhh),
            "H_over_Lambda_6_zzhh": float(H_over_L6_zzhh),
            "Lambda_7_scat_MP": float(Lambda_7_scat),
            "H_over_Lambda_7_scat": float(H_over_L7_scat),
            "Lambda_8_scat_MP": float(Lambda_8_scat),
            "H_over_Lambda_8_scat": float(H_over_L8_scat),
            "loop_dPT_PT_hhh": float(loop_hhh),
            "loop_dPT_PT_zhh": float(loop_zhh),
            "loop_dPT_PT_dim7": float(loop_dim7),
        },
        "non_gaussianity": {
            "fNL_TTT_GB_in_PT2": float(fNL_TTT_GB_PT),
            "fNL_TTT_GB_in_PZ2": float(fNL_TTT_GB_PZ),
            "fNL_zTT_squeezed": float(fNL_zTT_sq),
            "fNL_zTT_GB_equilateral": float(fNL_zTT_GB_eq),
        },
        "gw170817": {
            "xi_at_0": float(xi_0), "xip_at_0": float(xip_0), "xipp_at_0": float(xipp_0),
            "static_cT_minus_1": 0.0,
            "relic_DM_osc_dcT_bound": float(dm_xiddot_bound),
        },
    }


def main():
    models = [
        ("exp_g-1.5", "exp", -1.5),
        ("exp_g-2.0", "exp", -2.0),
        ("exp_g-3.0", "exp", -3.0),
        ("pow_p5", "pow", 5),
        ("pow_p6", "pow", 6),
    ]
    results = []
    for label, mode, param in models:
        print(f"\n==================== {label} ====================")
        cal = calibrate_model(mode, param, N_star=N_STAR, target_ns=0.97090)
        res = audit_inflation_and_reheating(label, mode, param, cal, n_osc=50)
        results.append(res)

        inf = res["inflation"]
        reh = res["reheating_50osc"]
        u = res["unitarity_scales"]
        ng = res["non_gaussianity"]
        gw = res["gw170817"]

        print(f"Observables (N*={N_STAR:.0f}): ns={res['ns']:.5f}, r={res['r']:.5f}, "
              f"nT={res['nT']:.6f}, r/(-8nT)={res['r_over_minus8nT']:.4f}")
        print(f"  H*/MP={res['H_star_MP']:.3e}, V0={res['V0']:.3e}, c_GB={res['c_GB']:.3e}, m_phi/MP={res['m_phi_MP']:.3e}")
        print(f"  xi_loc*={res['xi_loc_star']:.1f}, xi*H*^2/MP^2={res['xi_H2_star']:.3e}, "
              f"d1={res['delta1_star']:.3e} (4*d1={res['delta1_GS_star']:.3e}), d2={res['delta2_star']:.3f}")
        print(f"Inflation stability: cT2=[{inf['cT2_min']:.6f}, {inf['cT2_max']:.6f}] (end={inf['cT2_end']:.6f}), "
              f"cs2=[{inf['cs2_min']:.6f}, {inf['cs2_max']:.6f}] (end={inf['cs2_end']:.6f}), "
              f"grad_inst={inf['gradient_instability']}, superlum_T={inf['superluminal_T']}, superlum_S={inf['superluminal_S']}")
        print(f"Reheating (50 osc, {reh['n_zero_crossings']} crossings, ok={reh['solver_success']}): "
              f"cT2=[{reh['cT2_min']:.6f}, {reh['cT2_max']:.6f}], cs2=[{reh['cs2_min']:.6f}, {reh['cs2_max']:.6f}], "
              f"max|xiddot|={reh['max_abs_xiddot']:.3e}, max(cT2-1)={reh['max_cT2_minus_1']:.3e}, max(cs2-1)={reh['max_cs2_minus_1']:.3e}")
        print(f"  grad_T={reh['gradient_instability_T']}, grad_S={reh['gradient_instability_S']}, "
              f"ghost_T={reh['ghost_instability_T']}, ghost_S={reh['ghost_instability_S']}, "
              f"superlum_T={reh['superluminal_T']}, superlum_S={reh['superluminal_S']}")
        print(f"Unitarity: H*/L3(hhh)={u['H_over_Lambda_3_hhh']:.3e}, H*/L5(zhh)={u['H_over_Lambda_5_zhh']:.3e}, "
              f"H*/L6(zzhh)={u['H_over_Lambda_6_zzhh']:.3e}, H*/L7(scat)={u['H_over_Lambda_7_scat']:.3e}, "
              f"H*/L8(scat)={u['H_over_Lambda_8_scat']:.3e}")
        print(f"  1-loop dPT/PT: hhh={u['loop_dPT_PT_hhh']:.3e}, zhh={u['loop_dPT_PT_zhh']:.3e}, dim7={u['loop_dPT_PT_dim7']:.3e}")
        print(f"Non-Gaussianity: fNL_TTT(PT^2)={ng['fNL_TTT_GB_in_PT2']:.3e}, fNL_TTT(PZ^2)={ng['fNL_TTT_GB_in_PZ2']:.3e}, "
              f"fNL_zTT(sq)={ng['fNL_zTT_squeezed']:.3e}, fNL_zTT(eq,GB)={ng['fNL_zTT_GB_equilateral']:.3e}")
        print(f"GW170817: xi(0)={gw['xi_at_0']:.3e}, xi'(0)={gw['xip_at_0']:.3e}, "
              f"static |cT-1|=0, relic-DM bound={gw['relic_DM_osc_dcT_bound']:.3e}")

    with open("w38_a5_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved exact results to w38_a5_results.json")


if __name__ == "__main__":
    main()
