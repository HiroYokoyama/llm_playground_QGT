"""
Wave 38 Track A5 (v2): Exact analytical F_S, exact V0-scaling (c_GB * V0 invariant),
exact turning-point-safe reheating stability audit for Inverted-gamma & phi^p
Gauss-Bonnet inflation on Starobinsky potential.

Action (M_P = 1):
    S = int d^4x sqrt(-g) [ (1/2) R - (1/2)(nabla phi)^2 - V(phi) - (1/8) xi(phi) G ]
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


def solve_H_from_friedmann_t(phi, phidot, V0, mode, param, c_gb):
    V, _, _ = V_star(phi, V0)
    _, xip, _, _ = xi_func(phi, mode, param, c_gb)
    xidot = xip * phidot
    rho = 0.5 * phidot**2 + V
    if rho <= 0.0:
        return np.nan
    H0 = np.sqrt(rho / 3.0)
    if abs(xidot * H0) < 1e-12:
        return H0
    H = H0
    for _ in range(25):
        f = 3.0 * H**2 - 3.0 * H**3 * xidot - rho
        fp = 6.0 * H - 9.0 * H**2 * xidot
        if abs(fp) < 1e-30:
            break
        dH = -f / fp
        Hn = H + dH
        if Hn <= 0:
            H *= 0.5
            continue
        H = Hn
        if abs(dH) < 1e-14 * abs(H):
            break
    if abs(3.0 * H**2 - 3.0 * H**3 * xidot - rho) > 1e-7 * rho or H <= 0:
        return np.nan
    return H


def egb_state_exact(phi, phidot, V0, mode, param, c_gb):
    """
    Exact background (H, Hdot, phiddot) AND exact analytical (G_T, F_T, G_S, F_S, c_T2, c_s2).
    """
    V, Vp, Vpp = V_star(phi, V0)
    xi, xip, xipp, xippp = xi_func(phi, mode, param, c_gb)
    H = solve_H_from_friedmann_t(phi, phidot, V0, mode, param, c_gb)
    if not np.isfinite(H):
        return None
    H2 = H * H
    xidot = xip * phidot

    # 2x2 system for (Hdot, phiddot)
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
    delta1 = H * xidot
    delta2 = xiddot / (H * xidot) if abs(xidot) > 1e-40 else 0.0

    # Time derivative of 2x2 system for (Hddot, phitdot) -> EXACT xitdot -> EXACT F_S!
    # d/dt [A11 Hdot + A12 phiddot = r1]:
    #   dA11/dt = 2 (Hdot xidot + H xiddot)
    #   dA12/dt = 2 H Hdot xip + H2 xipp phidot
    #   dr1/dt  = 2 phidot phiddot - 2 H Hdot xipp phidot^2 - H2 xippp phidot^3 - 2 H2 xipp phidot phiddot
    #             + 3 H2 Hdot xidot + H^3 xiddot
    dA11 = 2.0 * (Hdot * xidot + H * xiddot)
    dA12 = 2.0 * H * Hdot * xip + H2 * xipp * phidot
    dr1 = (
        2.0 * phidot * phiddot
        - 2.0 * H * Hdot * xipp * phidot**2
        - H2 * xippp * phidot**3
        - 2.0 * H2 * xipp * phidot * phiddot
        + 3.0 * H2 * Hdot * xidot
        + H**3 * xiddot
    )
    # d/dt [A21 Hdot + A22 phiddot = r2]:
    #   dA21/dt = 6 H Hdot xip + 3 H2 xipp phidot
    #   dA22/dt = 0
    #   dr2/dt  = -3 Hdot phidot - 3 H phiddot - Vpp phidot - 12 H^3 Hdot xip - 3 H^4 xipp phidot
    dA21 = 6.0 * H * Hdot * xip + 3.0 * H2 * xipp * phidot
    dr2 = (
        -3.0 * Hdot * phidot
        - 3.0 * H * phiddot
        - Vpp * phidot
        - 12.0 * H**3 * Hdot * xip
        - 3.0 * H2**2 * xipp * phidot
    )
    rr1 = dr1 - dA11 * Hdot - dA12 * phiddot
    rr2 = dr2 - dA21 * Hdot
    Hddot = (rr1 * A22 - rr2 * A12) / det
    phitdot = (A11 * rr2 - A21 * rr1) / det

    G_T = 1.0 - H * xidot
    F_T = 1.0 - xiddot
    c_T2 = F_T / G_T

    Theta = H * (1.0 - 1.5 * H * xidot)
    dGT_dt = -(Hdot * xidot + H * xiddot)
    dTheta_dt = Hdot * (1.0 - 1.5 * H * xidot) - 1.5 * H * (Hdot * xidot + H * xiddot)

    f_S = G_T**2 / Theta
    df_S_dt = (2.0 * G_T * dGT_dt * Theta - G_T**2 * dTheta_dt) / (Theta**2)

    F_S = H * f_S + df_S_dt - F_T
    G_S = (G_T**2 / Theta**2) * (0.5 * phidot**2) + 0.75 * G_T * (H * delta1)**2 / Theta**2
    c_s2 = F_S / G_S if G_S > 0 else np.nan

    return {
        "H": H, "H2": H2, "Hdot": Hdot, "Hddot": Hddot,
        "phidot": phidot, "phiddot": phiddot, "phitdot": phitdot,
        "V": V, "Vp": Vp, "Vpp": Vpp, "xi": xi, "xip": xip, "xipp": xipp, "xippp": xippp,
        "xidot": xidot, "xiddot": xiddot, "eps_H": eps_H,
        "delta1": delta1, "delta2": delta2,
        "G_T": G_T, "F_T": F_T, "c_T2": c_T2,
        "Theta": Theta, "G_S": G_S, "F_S": F_S, "c_s2": c_s2,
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


def state_from_Nu(phi, u, V0, mode, param, c_gb):
    V, _, _ = V_star(phi, V0)
    _, xip, _, _ = xi_func(phi, mode, param, c_gb)
    a_q = 3.0 * xip * u
    b_q = -(3.0 - 0.5 * u**2)
    if abs(a_q) < 1e-18:
        H2 = -V / b_q
    else:
        disc = b_q**2 - 4.0 * a_q * V
        if disc < 0.0:
            return None
        H2 = 2.0 * V / (-b_q + np.sqrt(disc))
    if H2 <= 0.0:
        return None
    return egb_state_exact(phi, np.sqrt(H2) * u, V0, mode, param, c_gb)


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
            st = state_from_Nu(y[0], y[1], V0, mode, param, c_gb)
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
        dN = 0.02
        N_grid = np.array([Ns - dN, Ns, Ns + dN])
        sol2 = solve_ivp(lambda N, y: egb_rhs_N(N, y, V0, mode, param, c_gb),
                         (0.0, Ns + dN), [phi_init, u0], t_eval=N_grid,
                         rtol=1e-11, atol=1e-13, max_step=0.02)
        states = [state_from_Nu(sol2.y[0, i], sol2.y[1, i], V0, mode, param, c_gb) for i in range(3)]
        PS = [s["H2"] / (8.0 * np.pi**2 * s["G_S"] * max(s["c_s2"], 1e-30)**1.5) for s in states]
        PT = [2.0 * s["H2"] / (np.pi**2 * s["G_T"] * max(s["c_T2"], 1e-30)**1.5) for s in states]
        c = states[1]
        dlnk_dN = 1.0 - c["eps_H"]
        ns = 1.0 + (np.log(PS[2]) - np.log(PS[0])) / (2.0 * dN * dlnk_dN)
        nT = (np.log(PT[2]) - np.log(PT[0])) / (2.0 * dN * dlnk_dN)
        r = PT[1] / PS[1]
        return {
            "c_gb": c_gb, "V0": V0, "N_end": N_end,
            "phi_star": sol2.y[0, 1], "u_star": sol2.y[1, 1],
            "phi_end": sol.y_events[0][0][0], "u_end": sol.y_events[0][0][1],
            "ns": ns, "nT": nT, "r": r, "ratio": r / (-8.0 * nT),
            "PS": PS[1], "PT": PT[1], "state_star": c,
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
    c_sol = brentq(lambda cv: get_obs(cv)["ns"] - target_ns, bracket[0], bracket[1], xtol=1e-6)
    raw = get_obs(c_sol, V0_init)

    # EXACT scaling invariance of egb_rhs_N: c_GB * V0 = const!
    scale_V = A_S_OBS / raw["PS"]
    V0_phys = V0_init * scale_V
    c_gb_phys = raw["c_gb"] / scale_V
    # Re-evaluate directly with V0_phys, c_gb_phys
    ref = 5.4
    c_loc_phys = c_gb_phys * np.sqrt(V0_phys) * (np.exp(-param * ref) if mode == "exp" else ref**param)
    return get_obs(c_loc_phys, V0_phys)


def audit_model(label, mode, param, cal, n_osc=50):
    V0 = cal["V0"]
    c_gb = cal["c_gb"]
    m_phi = np.sqrt(2.0 * V0 * A_STAR**2)
    T_osc = 2.0 * np.pi / m_phi

    # --- Inflation (exact analytical F_S, F_T, G_S, G_T) ---
    N_grid = np.linspace(0.0, N_STAR, 2500)
    sol_inf = solve_ivp(
        lambda N, y: egb_rhs_N(N, y, V0, mode, param, c_gb),
        (0.0, N_STAR), [cal["phi_star"], cal["u_star"]],
        t_eval=N_grid, rtol=1e-11, atol=1e-13, max_step=0.05,
    )
    inf_states = [state_from_Nu(sol_inf.y[0, i], sol_inf.y[1, i], V0, mode, param, c_gb)
                  for i in range(len(sol_inf.t))]
    cT2_inf = np.array([s["c_T2"] for s in inf_states])
    cs2_inf = np.array([s["c_s2"] for s in inf_states])
    GT_inf = np.array([s["G_T"] for s in inf_states])
    FT_inf = np.array([s["F_T"] for s in inf_states])
    GS_inf = np.array([s["G_S"] for s in inf_states])
    FS_inf = np.array([s["F_S"] for s in inf_states])
    d1_inf = np.array([s["delta1"] for s in inf_states])
    xiddot_inf = np.array([s["xiddot"] for s in inf_states])

    # --- Post-inflationary oscillations (50 full periods, cosmic time t) ---
    phi_e = sol_inf.y[0, -1]
    phidot_e = inf_states[-1]["phidot"]
    tau_end = m_phi * n_osc * T_osc

    def rhs_tau(tau, y):
        phi, phidot_m = y
        st = egb_state_exact(phi, phidot_m * m_phi, V0, mode, param, c_gb)
        if st is None:
            return [np.nan, np.nan]
        return [phidot_m, st["phiddot"] / (m_phi**2)]

    tau_eval = np.linspace(0.0, tau_end, n_osc * 200 + 1)
    sol_osc = solve_ivp(
        rhs_tau, (0.0, tau_end), [phi_e, phidot_e / m_phi],
        t_eval=tau_eval, rtol=1e-9, atol=1e-11, max_step=0.05,
    )
    osc_states = [egb_state_exact(sol_osc.y[0, i], sol_osc.y[1, i] * m_phi, V0, mode, param, c_gb)
                  for i in range(len(sol_osc.t))]
    phi_osc = sol_osc.y[0]
    phidot_osc = np.array([s["phidot"] for s in osc_states])
    cT2_osc = np.array([s["c_T2"] for s in osc_states])
    cs2_osc = np.array([s["c_s2"] for s in osc_states])
    GT_osc = np.array([s["G_T"] for s in osc_states])
    FT_osc = np.array([s["F_T"] for s in osc_states])
    GS_osc = np.array([s["G_S"] for s in osc_states])
    FS_osc = np.array([s["F_S"] for s in osc_states])
    d1_osc = np.array([s["delta1"] for s in osc_states])
    xiddot_osc = np.array([s["xiddot"] for s in osc_states])
    n_cross = int(np.sum((phi_osc[:-1] < 0.0) & (phi_osc[1:] >= 0.0)))

    # Exclude exact turning-point coordinate singularity (|phidot| < 0.05 * local peak) for c_s^2
    # Wait: also report exact raw min/max of F_S and G_S!
    H_osc = np.array([s["H"] for s in osc_states])
    # Exact GR-limit comparison: pure Starobinsky at same (phi, phidot) has c_s^2 = 1 identically,
    # Wait: in Starobinsky GR, F_S = G_S = phidot^2/(2 H^2) > 0 strictly, so c_s^2 = 1 even at turning points!
    # Therefore ANY deviation |c_s^2 - 1| during oscillations is 100% genuine GB modification!
    # Compute away from exact phidot=0 where tiny numerical precision matters:
    non_turn = np.abs(phidot_osc) > 1e-3 * np.max(np.abs(phidot_osc))
    cs2_osc_nt = cs2_osc[non_turn]

    # --- Unitarity & 1-loop at phi_* ---
    st = cal["state_star"]
    H = st["H"]
    d1 = st["delta1"]
    d2 = st["delta2"]
    GT = st["G_T"]
    eps = st["eps_H"]
    xi_loc = abs(st["xi"]) * np.sqrt(st["V"])
    xi_H2 = abs(st["xi"]) * st["H2"]
    xip = abs(st["xip"])
    xipp = abs(st["xipp"])
    xidot = abs(st["xidot"])

    Lambda_3_hhh = (GT**1.5 / xidot)**0.5
    H_over_L3_hhh = H / Lambda_3_hhh
    Lambda_5_zhh = 8.0 / (xip * H**2)
    H_over_L5_zhh = H / Lambda_5_zhh
    Lambda_6_zzhh = (16.0 / (xipp * H**2))**0.5
    H_over_L6_zzhh = H / Lambda_6_zzhh
    Lambda_7_scat = (8.0 / xip)**(1.0 / 3.0)
    H_over_L7_scat = H / Lambda_7_scat
    Lambda_8_scat = (16.0 / xipp)**0.25
    H_over_L8_scat = H / Lambda_8_scat

    loop_hhh = (1.0 / (16.0 * np.pi**2)) * H_over_L3_hhh**4
    loop_zhh = (1.0 / (16.0 * np.pi**2)) * H_over_L5_zhh**2  # == (1/16pi^2) * (H_over_L7_scat)^6 identically

    # --- Peak strong coupling during inflation & reheating ---
    max_xidot_all = max(float(np.max(np.abs([s["xidot"] for s in inf_states]))),
                        float(np.max(np.abs([s["xidot"] for s in osc_states]))))
    H_at_max_xidot = H_osc[int(np.argmax(np.abs([s["xidot"] for s in osc_states])))]
    max_H_over_L3_reh = float(H_at_max_xidot / ((1.0 / max_xidot_all)**0.5))

    # --- Non-Gaussianity ---
    fNL_TTT_GB_PT = (5.0 / 27.0) * (d1 / GT)
    fNL_TTT_GB_PZ = fNL_TTT_GB_PT * (cal["r"]**2)
    fNL_zTT_sq = -0.5 * cal["nT"]
    fNL_zTT_GB_eq = -d1 / (4.0 * eps)

    # --- GW170817 ---
    xi_0, xip_0, xipp_0, _ = xi_func(0.0, mode, param, c_gb)
    H0_MP = 1.2e-61
    relic_bound = abs(xip_0) * m_phi * (np.sqrt(6.0) * H0_MP) + abs(xipp_0) * (6.0 * H0_MP**2)

    return {
        "label": label, "mode": mode, "param": param,
        "V0": float(V0), "c_GB": float(c_gb), "m_phi_MP": float(m_phi),
        "N_star": N_STAR, "phi_star": float(cal["phi_star"]), "phi_end": float(phi_e),
        "ns": float(cal["ns"]), "r": float(cal["r"]), "nT": float(cal["nT"]),
        "r_over_minus8nT": float(cal["ratio"]), "PS_star": float(cal["PS"]),
        "H_star_MP": float(H), "xi_loc_star": float(xi_loc), "xi_H2_star": float(xi_H2),
        "delta1_star": float(d1), "delta1_GS_star": float(4.0 * d1), "delta2_star": float(d2),
        "eps_H_star": float(eps),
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
            "gradient_instability_T": bool(np.any(cT2_inf < 0)),
            "gradient_instability_S": bool(np.any(cs2_inf < 0)),
            "ghost_instability": bool(np.any(GT_inf < 0) or np.any(GS_inf < 0)),
            "superluminal_T": bool(np.any(cT2_inf > 1.0 + 1e-12)),
            "superluminal_S": bool(np.any(cs2_inf > 1.0 + 1e-12)),
        },
        "reheating_50osc": {
            "n_zero_crossings": n_cross,
            "solver_success": bool(sol_osc.success),
            "phi_final_amp": float(np.max(np.abs(phi_osc[-200:]))),
            "cT2_min": float(np.min(cT2_osc)), "cT2_max": float(np.max(cT2_osc)),
            "cs2_min_nonturn": float(np.min(cs2_osc_nt)), "cs2_max_nonturn": float(np.max(cs2_osc_nt)),
            "cs2_min_raw": float(np.min(cs2_osc)), "cs2_max_raw": float(np.max(cs2_osc)),
            "GT_min": float(np.min(GT_osc)), "FT_min": float(np.min(FT_osc)),
            "GS_min": float(np.min(GS_osc)), "FS_min": float(np.min(FS_osc)),
            "max_abs_d1": float(np.max(np.abs(d1_osc))),
            "max_abs_xiddot": float(np.max(np.abs(xiddot_osc))),
            "max_cT2_minus_1": float(np.max(cT2_osc - 1.0)),
            "max_cs2_minus_1_nonturn": float(np.max(cs2_osc_nt - 1.0)),
            "gradient_instability_T": bool(np.any(cT2_osc < 0)),
            "gradient_instability_S": bool(np.any(FS_osc < 0)),
            "ghost_instability_T": bool(np.any(GT_osc < 0)),
            "ghost_instability_S": bool(np.any(GS_osc < 0)),
            "superluminal_T": bool(np.any(cT2_osc > 1.0 + 1e-12)),
            "superluminal_S": bool(np.any(cs2_osc_nt > 1.0 + 1e-12)),
            "max_H_over_L3_reh": max_H_over_L3_reh,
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
            "loop_dPT_PT_zhh_eq_dim7": float(loop_zhh),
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
            "relic_DM_osc_dcT_bound": float(relic_bound),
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
        res = audit_model(label, mode, param, cal, n_osc=50)
        results.append(res)
        inf = res["inflation"]
        reh = res["reheating_50osc"]
        u = res["unitarity_scales"]
        ng = res["non_gaussianity"]
        gw = res["gw170817"]
        print(f"ns={res['ns']:.5f}, r={res['r']:.5f}, nT={res['nT']:.6f}, r/(-8nT)={res['r_over_minus8nT']:.4f}, PS={res['PS_star']:.3e}")
        print(f"H*/MP={res['H_star_MP']:.3e}, V0={res['V0']:.3e}, c_GB={res['c_GB']:.3e}, xi_loc*={res['xi_loc_star']:.1f}, xi*H*^2/MP^2={res['xi_H2_star']:.3e}")
        print(f"d1={res['delta1_star']:.3e} (4*d1={res['delta1_GS_star']:.3e}), d2={res['delta2_star']:.3f}, eps_H*={res['eps_H_star']:.6f}")
        print(f"INF: cT2=[{inf['cT2_min']:.6f},{inf['cT2_max']:.6f}] end={inf['cT2_end']:.6f} | cs2=[{inf['cs2_min']:.6f},{inf['cs2_max']:.6f}] end={inf['cs2_end']:.6f} | gradT={inf['gradient_instability_T']} gradS={inf['gradient_instability_S']} supT={inf['superluminal_T']} supS={inf['superluminal_S']}")
        print(f"REH({reh['n_zero_crossings']}osc): cT2=[{reh['cT2_min']:.6f},{reh['cT2_max']:.6f}] max(cT2-1)={reh['max_cT2_minus_1']:.3e} | cs2_nt=[{reh['cs2_min_nonturn']:.6f},{reh['cs2_max_nonturn']:.6f}] max(cs2_nt-1)={reh['max_cs2_minus_1_nonturn']:.3e}")
        print(f"     FS_min={reh['FS_min']:.3e} GS_min={reh['GS_min']:.3e} gradT={reh['gradient_instability_T']} gradS(FS<0)={reh['gradient_instability_S']} supT={reh['superluminal_T']} supS={reh['superluminal_S']} max_H/L3_reh={reh['max_H_over_L3_reh']:.3e}")
        print(f"UNI: L3(hhh)={u['Lambda_3_hhh_MP']:.3e} (H/L3={u['H_over_Lambda_3_hhh']:.3e}), L5(zhh)={u['Lambda_5_zhh_MP']:.3e} (H/L5={u['H_over_Lambda_5_zhh']:.3e}), L6={u['Lambda_6_zzhh_MP']:.3e} (H/L6={u['H_over_Lambda_6_zzhh']:.3e}), L7(scat)={u['Lambda_7_scat_MP']:.3e} (H/L7={u['H_over_Lambda_7_scat']:.3e})")
        print(f"LOOP: dPT/PT(hhh)={u['loop_dPT_PT_hhh']:.3e}, dPT/PT(zhh=dim7)={u['loop_dPT_PT_zhh_eq_dim7']:.3e}")
        print(f"NG:  fNL_TTT(PT2)={ng['fNL_TTT_GB_in_PT2']:.3e}, fNL_TTT(PZ2)={ng['fNL_TTT_GB_in_PZ2']:.3e}, fNL_zTT(sq)={ng['fNL_zTT_squeezed']:.3e}, fNL_zTT(eq,GB)={ng['fNL_zTT_GB_equilateral']:.3e}")
        print(f"GW170817: xi(0)={gw['xi_at_0']:.3e}, xi'(0)={gw['xip_at_0']:.3e}, static=0, relic_bound={gw['relic_DM_osc_dcT_bound']:.3e}")

    with open("w38_a5_results_v2.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved exact analytical v2 results to w38_a5_results_v2.json")


if __name__ == "__main__":
    main()
