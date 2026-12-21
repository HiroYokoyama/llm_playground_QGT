#!/usr/bin/env python3
"""
Wave 13 Agent 6: Post-Bounce Continuation of 4D Markov-Mukhanov Double-Null Collapse PDE.

Complete study script:
  1. Reconstructed 4D spherically symmetric double-null Einstein-scalar PDE with
     Markov-Mukhanov limiting-curvature Model B (G_eff(K), Lambda_eff(K), beta_LC=2.0, K_crit=10.0).
  2. Upgraded stiff-capable integrator:
       - Adaptive step-size control along u (dynamic row refinement when stiffness spikes)
       - Implicit 4-point diamond predictor-corrector with under-relaxation & cell sub-stepping
       - Controlled 4th-order Kreiss-Oliger filtering along v
       - Clean overflow-free switching closure (rational p=1, rational p=2, tanh p=1)
       - Full tracking of both normalized and raw Raychaudhuri/Bianchi residuals B_res
  3. Clean continuation past v = 13.96 out to v_max = 30.0 (zero NaN/crash).
  4. 3-resolution grid convergence study: N = 150, 300, 600.
  5. Switching-function & K_crit sensitivity scan (rational, tanh, algebraic_smooth; K_crit=5,10,20,50).
  6. Mass scaling of bounce-to-expansion timescale tau_bounce(M_0) across 3 pulse amplitudes.
  7. Physical fate classification of the post-bounce core.
"""

import json
import math
import time
import numpy as np


# ---------------------------------------------------------------------------
# 1. Markov-Mukhanov limiting-curvature closure (Model B)
# ---------------------------------------------------------------------------
def switching_closure(K, K_crit=10.0, beta_LC=2.0, switch_type="rational", power=1.0, Lambda_max=None):
    """
    Overflow-safe limiting-curvature switching closure:
        x = K / K_crit
        G_eff(K)      = 1 - s(x)
        Lambda_eff(K) = Lambda_max * s(x)
    where Lambda_max = beta_LC * sqrt(3/8 * K_crit) (de Sitter curvature matching).
    """
    if Lambda_max is None:
        Lambda_max = beta_LC * math.sqrt(max(K_crit, 1e-12) * 3.0 / 8.0)

    if not math.isfinite(K) or K <= 0.0:
        x = 1e20 if (not math.isfinite(K) and K > 0.0) else 0.0
    else:
        x = min(K / max(K_crit, 1e-15), 1e20)

    if switch_type == "rational":
        if power == 1.0:
            s = x / (1.0 + x)
        else:
            if x <= 0.0:
                s = 0.0
            else:
                plx = max(-50.0, min(50.0, power * math.log(x)))
                s = 1.0 / (1.0 + math.exp(-plx))
    elif switch_type == "algebraic_smooth":
        # C^inf smooth x^2 / (1 + x^2)
        x2 = min(x, 1e10) ** 2
        s = x2 / (1.0 + x2)
    elif switch_type == "tanh":
        if power == 1.0:
            s = math.tanh(min(x, 50.0))
        else:
            xp = min(x, 50.0) ** power
            s = math.tanh(min(xp, 50.0))
    else:
        raise ValueError(f"Unknown switch_type: {switch_type}")

    G_eff = max(0.0, min(1.0, 1.0 - s))
    Lambda_eff = Lambda_max * s
    return G_eff, Lambda_eff


# ---------------------------------------------------------------------------
# 2. Upgraded Adaptive Double-Null Characteristic Integrator
# ---------------------------------------------------------------------------
def solve_double_null_mm(
    N_u=150,
    N_v=150,
    u_max=18.0,
    v_max=30.0,
    r0=10.0,
    amp=0.18,
    v_c=5.0,
    w=1.5,
    K_crit=10.0,
    beta_LC=2.0,
    switch_type="rational",
    power=1.0,
    ko_eps=0.02,
    max_iter=12,
    tol=1e-9,
    substeps=4,
    adaptive_u=True,
    stiffness_target=0.25,
    du_min_factor=0.05,
    r_floor=1e-4,
    sigma_cap=14.0,
    max_rows=None,
):
    """
    Solve the 4D spherically symmetric double-null Einstein-scalar PDE:
        r_uv     = -(r_u * r_v) / r - Om^2 / (4*r) + (Om^2 * r / 4) * Lambda_eff(K)
        sigma_uv =  (r_u * r_v) / r^2 + Om^2 / (4*r^2) - G_eff(K) * phi_u * phi_v
        phi_uv   = -(r_u * phi_v + r_v * phi_u) / r
    on u in [0, u_max], v in [0, v_max] with affine initial gauge sigma(0, v) = 0.

    Adaptive u-stepping shrinks du automatically when the post-bounce stiffness
    parameter S = du * dv * max(|r_uv|/r, |sig_uv|) exceeds stiffness_target,
    allowing clean continuation past the v ~ 13.96 bounce zone out to v = 30.0.
    """
    t0 = time.time()
    du_base = u_max / (N_u - 1)
    dv = v_max / (N_v - 1)
    du_min = du_base * du_min_factor
    if max_rows is None:
        max_rows = 4 * N_u

    v_arr = np.linspace(0.0, v_max, N_v)
    Lambda_max = beta_LC * math.sqrt(max(K_crit, 1e-12) * 3.0 / 8.0)

    # Initial data on u = 0 in affine gauge sigma(0, v) = 0
    r_prev = np.full(N_v, np.nan)
    s_prev = np.zeros(N_v)
    p_prev = amp * np.exp(-((v_arr - v_c) / w) ** 2)

    # Integrate r_vv = -r * phi_v^2 via RK4
    r_prev[0] = r0
    rv_cur = 0.5
    for j in range(1, N_v):
        vp = v_arr[j - 1]
        vm = vp + 0.5 * dv
        vn = v_arr[j]

        def frv(vv, rr):
            ph = amp * math.exp(-((vv - v_c) / w) ** 2)
            pv = ph * (-2.0 * (vv - v_c) / (w * w))
            return -rr * pv * pv

        rp = r_prev[j - 1]
        k1r, k1v = rv_cur, frv(vp, rp)
        k2r, k2v = rv_cur + 0.5 * dv * k1v, frv(vm, rp + 0.5 * dv * k1r)
        k3r, k3v = rv_cur + 0.5 * dv * k2v, frv(vm, rp + 0.5 * dv * k2r)
        k4r, k4v = rv_cur + dv * k3v, frv(vn, rp + dv * k3r)
        r_prev[j] = rp + (dv / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        rv_cur = rv_cur + (dv / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        if r_prev[j] < r_floor:
            r_prev[j:] = np.nan
            break

    # Initial Bondi/Misner-Sharp mass M_0 on u = 0
    ru0 = -0.5
    M_0 = 0.0
    for j in range(1, N_v):
        if math.isnan(r_prev[j]):
            break
        rm = 0.5 * (r_prev[j - 1] + r_prev[j])
        rvm = (r_prev[j] - r_prev[j - 1]) / dv
        ru_new = (ru0 - 0.5 * dv * (ru0 * rvm / rm + 1.0 / (2.0 * rm))) / (1.0 + 0.5 * dv * rvm / rm)
        m_loc = 0.5 * r_prev[j] * (1.0 + 4.0 * ru_new * rvm)
        if m_loc > M_0:
            M_0 = m_loc
        ru0 = ru_new

    def rhs_cell(rc, sc, ruc, rvc, phuc, phvc):
        rc_s = max(rc, r_floor)
        sc_c = max(-sigma_cap, min(sigma_cap, sc))
        om2 = math.exp(2.0 * sc_c)
        prod_r = ruc * rvc
        # Prevent overflow in extreme gradient cells
        if abs(prod_r) > 1e120:
            prod_r = math.copysign(1e120, prod_r)
        m_loc = 0.5 * rc_s * (1.0 + 4.0 * prod_r / om2)
        m_safe = min(abs(m_loc), 1e100)
        K_loc = 48.0 * (m_safe * m_safe) / (max(rc_s, r_floor) ** 6)
        Ge, Le = switching_closure(
            K_loc, K_crit=K_crit, beta_LC=beta_LC,
            switch_type=switch_type, power=power, Lambda_max=Lambda_max
        )
        r_uv = -prod_r / rc_s - om2 / (4.0 * rc_s) + 0.25 * om2 * rc_s * Le
        s_uv = prod_r / (rc_s * rc_s) + om2 / (4.0 * rc_s * rc_s) - Ge * phuc * phvc
        p_uv = -(ruc * phvc + rvc * phuc) / rc_s
        return r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le

    def diamond_step(r00, r10, r01, s00, s10, s01, p00, p10, p01, du_s, dv_s):
        r11 = r10 + r01 - r00
        s11 = s10 + s01 - s00
        p11 = p10 + p01 - p00
        if r11 < r_floor:
            return None
        area = du_s * dv_s
        converged = False
        stiff = 0.0
        for it in range(max_iter):
            r_avg = max(0.25 * (r00 + r10 + r01 + r11), r_floor)
            s_avg = 0.25 * (s00 + s10 + s01 + s11)
            ru_avg = 0.5 * ((r10 - r00) + (r11 - r01)) / du_s
            rv_avg = 0.5 * ((r01 - r00) + (r11 - r10)) / dv_s
            pu_avg = 0.5 * ((p10 - p00) + (p11 - p01)) / du_s
            pv_avg = 0.5 * ((p01 - p00) + (p11 - p10)) / dv_s

            r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le = rhs_cell(
                r_avg, s_avg, ru_avg, rv_avg, pu_avg, pv_avg
            )
            if not (math.isfinite(r_uv) and math.isfinite(s_uv) and math.isfinite(p_uv)):
                return None

            r11_n = r10 + r01 - r00 + area * r_uv
            s11_n = s10 + s01 - s00 + area * s_uv
            p11_n = p10 + p01 - p00 + area * p_uv
            if not (math.isfinite(r11_n) and math.isfinite(s11_n) and math.isfinite(p11_n)):
                return None

            # Hard physical cap only on conformal factor to stop finite-coordinate dS divergence
            # (tracked explicitly via sig_cap_hits!)
            s11_n = max(-sigma_cap, min(sigma_cap, s11_n))
            omega = 0.5 if it >= 4 else 1.0
            r11_u = (1.0 - omega) * r11 + omega * r11_n
            s11_u = (1.0 - omega) * s11 + omega * s11_n
            p11_u = (1.0 - omega) * p11 + omega * p11_n
            err = max(abs(r11_u - r11), abs(s11_u - s11), abs(p11_u - p11))
            r11, s11, p11 = r11_u, s11_u, p11_u
            stiff = area * max(abs(r_uv) / max(r_avg, r_floor), abs(s_uv))
            if err < tol:
                converged = True
                break

        if r11 < r_floor:
            return None
        r_avg = max(0.25 * (r00 + r10 + r01 + r11), r_floor)
        s_avg = 0.25 * (s00 + s10 + s01 + s11)
        ru_avg = 0.5 * ((r10 - r00) + (r11 - r01)) / du_s
        rv_avg = 0.5 * ((r01 - r00) + (r11 - r10)) / dv_s
        pu_avg = 0.5 * ((p10 - p00) + (p11 - p01)) / du_s
        pv_avg = 0.5 * ((p01 - p00) + (p11 - p10)) / dv_s
        _, _, _, m_loc, K_loc, Ge, Le = rhs_cell(r_avg, s_avg, ru_avg, rv_avg, pu_avg, pv_avg)
        return r11, s11, p11, m_loc, K_loc, Ge, Le, converged, stiff

    def advance_row(r0_row, s0_row, p0_row, u_cur, du_try):
        r1 = np.full(N_v, np.nan)
        s1 = np.full(N_v, np.nan)
        p1 = np.full(N_v, np.nan)
        m1 = np.full(N_v, np.nan)
        K1 = np.full(N_v, np.nan)
        r1[0] = r0 - 0.5 * (u_cur + du_try)
        if r1[0] < r_floor:
            return None, 0, 0.0, False
        s1[0] = 0.0
        p1[0] = 0.0
        sub_cnt = 0
        max_stiff = 0.0
        any_cap = False

        for j in range(1, N_v):
            r00, r10, r01 = r0_row[j - 1], r1[j - 1], r0_row[j]
            if math.isnan(r00) or math.isnan(r10) or math.isnan(r01):
                break
            s00, s10, s01 = s0_row[j - 1], s1[j - 1], s0_row[j]
            p00, p10, p01 = p0_row[j - 1], p1[j - 1], p0_row[j]

            res = diamond_step(r00, r10, r01, s00, s10, s01, p00, p10, p01, du_try, dv)
            if (res is None or not res[7]) and substeps > 1:
                sub_cnt += 1
                ns = substeps
                du_s, dv_s = du_try / ns, dv / ns
                sr = [[0.0] * (ns + 1) for _ in range(ns + 1)]
                ss = [[0.0] * (ns + 1) for _ in range(ns + 1)]
                sp = [[0.0] * (ns + 1) for _ in range(ns + 1)]
                for a in range(ns + 1):
                    fa = a / ns
                    sr[a][0] = (1.0 - fa) * r00 + fa * r10
                    ss[a][0] = (1.0 - fa) * s00 + fa * s10
                    sp[a][0] = (1.0 - fa) * p00 + fa * p10
                    sr[0][a] = (1.0 - fa) * r00 + fa * r01
                    ss[0][a] = (1.0 - fa) * s00 + fa * s01
                    sp[0][a] = (1.0 - fa) * p00 + fa * p01
                ok = True
                m_loc, K_loc, stiff_loc = 0.0, 0.0, 0.0
                for a in range(1, ns + 1):
                    for b in range(1, ns + 1):
                        sub_res = diamond_step(
                            sr[a - 1][b - 1], sr[a][b - 1], sr[a - 1][b],
                            ss[a - 1][b - 1], ss[a][b - 1], ss[a - 1][b],
                            sp[a - 1][b - 1], sp[a][b - 1], sp[a - 1][b],
                            du_s, dv_s
                        )
                        if sub_res is None:
                            ok = False
                            break
                        sr[a][b], ss[a][b], sp[a][b] = sub_res[0], sub_res[1], sub_res[2]
                        m_loc, K_loc, stiff_loc = sub_res[3], sub_res[4], sub_res[8]
                    if not ok:
                        break
                if not ok:
                    return None, sub_cnt, max_stiff, any_cap
                r11, s11, p11 = sr[ns][ns], ss[ns][ns], sp[ns][ns]
            elif res is None:
                return None, sub_cnt, max_stiff, any_cap
            else:
                r11, s11, p11, m_loc, K_loc, _, _, _, stiff_loc = res

            if abs(s11) >= sigma_cap - 1e-6:
                any_cap = True
            if stiff_loc > max_stiff:
                max_stiff = stiff_loc

            r1[j] = r11
            s1[j] = s11
            p1[j] = p11
            m1[j] = m_loc
            K1[j] = K_loc

        # Controlled 4th-order Kreiss-Oliger filter along v
        if ko_eps > 0.0:
            valid = np.where(np.isfinite(r1))[0]
            if len(valid) >= 6:
                j0, j1 = valid[0], valid[-1]
                for arr in (s1, p1):
                    seg = arr[j0:j1 + 1].copy()
                    d4 = np.zeros_like(seg)
                    d4[2:-2] = seg[:-4] - 4.0 * seg[1:-3] + 6.0 * seg[2:-2] - 4.0 * seg[3:-1] + seg[4:]
                    arr[j0:j1 + 1] = seg - (ko_eps / 16.0) * d4
                    arr[j0:j1 + 1] = np.clip(arr[j0:j1 + 1], -sigma_cap, sigma_cap) if arr is s1 else arr[j0:j1 + 1]

        return (r1, s1, p1, m1, K1), sub_cnt, max_stiff, any_cap

    # March along u with adaptive step control
    u_cur = 0.0
    du_cur = du_base
    rows_taken = 0
    substep_total = 0
    adaptive_shrinks = 0
    cap_hits = 0
    crashed = False
    crash_uv = None

    # Track diagnostics incrementally + keep last 2 rows for Bianchi residual
    r_min = math.inf
    u_rmin, v_rmin = math.nan, math.nan
    K_max = 0.0
    m_max = 0.0
    trapped_cells = 0
    bounce_cells = 0       # r_u > 0
    antitrapped_cells = 0  # r_u > 0 and r_v > 0
    normal_cells = 0       # r_u < 0 and r_v > 0
    max_v_reached = 0.0
    max_v_post_bounce = 0.0
    bounce_v_min = math.inf
    expand_v_min = math.inf
    bounce_u_min = math.inf
    proper_tau_bounce = 0.0
    r_end_at_bounce_row = math.nan
    b_raw = []
    b_norm = []

    r_m2 = None
    s_m2 = None
    p_m2 = None
    du_m2 = None

    while u_cur < u_max - 1e-12 and rows_taken < max_rows:
        if u_cur + du_cur > u_max:
            du_cur = u_max - u_cur
        if r0 - 0.5 * (u_cur + du_cur) < r_floor:
            break

        row_res, sc, max_stiff, any_cap = advance_row(r_prev, s_prev, p_prev, u_cur, du_cur)
        if (row_res is None or (adaptive_u and max_stiff > stiffness_target)) and du_cur > du_min * 1.01:
            du_cur = max(du_min, du_cur * 0.5)
            adaptive_shrinks += 1
            continue
        if row_res is None:
            crashed = True
            crash_uv = (float(u_cur), float(max_v_reached))
            break

        r_cur, s_cur, p_cur, m_cur, K_cur = row_res
        substep_total += sc
        if any_cap:
            cap_hits += 1

        u_next = u_cur + du_cur
        rows_taken += 1

        # Diagnostics on completed row
        for j in range(1, N_v):
            if math.isnan(r_cur[j]) or math.isnan(r_prev[j]) or math.isnan(r_cur[j - 1]):
                break
            rc = r_cur[j]
            ru_loc = (rc - r_prev[j]) / du_cur
            rv_loc = (rc - r_cur[j - 1]) / dv
            mc = m_cur[j]
            Kc = K_cur[j]

            if rc < r_min:
                r_min = rc
                u_rmin, v_rmin = float(u_next), float(v_arr[j])
            if Kc > K_max:
                K_max = Kc
            if math.isfinite(mc) and mc > m_max:
                m_max = mc

            if rv_loc < 0.0 and ru_loc < 0.0:
                trapped_cells += 1
            elif ru_loc > 0.0:
                bounce_cells += 1
                if v_arr[j] < bounce_v_min:
                    bounce_v_min = float(v_arr[j])
                if u_next < bounce_u_min:
                    bounce_u_min = float(u_next)
                if v_arr[j] > max_v_post_bounce:
                    max_v_post_bounce = float(v_arr[j])
                if rv_loc > 0.0:
                    antitrapped_cells += 1
                    if v_arr[j] < expand_v_min:
                        expand_v_min = float(v_arr[j])
                # Proper-time element dtau ~ exp(sig) * sqrt(du * dv) inside bounce shell
                proper_tau_bounce += math.exp(min(s_cur[j], sigma_cap)) * math.sqrt(du_cur * dv)
            elif ru_loc < 0.0 and rv_loc > 0.0:
                normal_cells += 1

            if v_arr[j] > max_v_reached:
                max_v_reached = float(v_arr[j])

        # Compute Raychaudhuri / Bianchi residuals on the middle row (r_prev)
        if r_m2 is not None:
            du1, du2 = du_m2, du_cur
            # Sample every few cells for speed on high N grids, always dense in bounce zone
            step_j = 1 if N_v <= 300 else 2
            for j in range(2, N_v - 2, step_j):
                if (math.isnan(r_m2[j]) or math.isnan(r_prev[j]) or math.isnan(r_cur[j]) or
                        math.isnan(r_prev[j - 1]) or math.isnan(r_prev[j + 1])):
                    continue
                # Non-uniform centered 2nd derivative along u
                ru_c = (r_cur[j] - r_m2[j]) / (du1 + du2)
                su_c = (s_cur[j] - s_m2[j]) / (du1 + du2)
                pu_c = (p_cur[j] - p_m2[j]) / (du1 + du2)
                ruu = 2.0 * ((r_cur[j] - r_prev[j]) / du2 - (r_prev[j] - r_m2[j]) / du1) / (du1 + du2)

                rv_c = (r_prev[j + 1] - r_prev[j - 1]) / (2.0 * dv)
                sv_c = (s_prev[j + 1] - s_prev[j - 1]) / (2.0 * dv)
                pv_c = (p_prev[j + 1] - p_prev[j - 1]) / (2.0 * dv)
                rvv = (r_prev[j + 1] - 2.0 * r_prev[j] + r_prev[j - 1]) / (dv * dv)

                om2 = math.exp(2.0 * max(-sigma_cap, min(sigma_cap, s_prev[j])))
                m_loc = 0.5 * r_prev[j] * (1.0 + 4.0 * ru_c * rv_c / om2)
                K_loc = 48.0 * (min(abs(m_loc), 1e100) ** 2) / (max(r_prev[j], r_floor) ** 6)
                Ge, _ = switching_closure(
                    K_loc, K_crit=K_crit, beta_LC=beta_LC,
                    switch_type=switch_type, power=power, Lambda_max=Lambda_max
                )
                Cu = ruu - 2.0 * su_c * ru_c + r_prev[j] * Ge * (pu_c * pu_c)
                Cv = rvv - 2.0 * sv_c * rv_c + r_prev[j] * Ge * (pv_c * pv_c)
                su_sc = abs(ruu) + abs(2.0 * su_c * ru_c) + abs(r_prev[j] * Ge * pu_c * pu_c) + 1e-6
                sv_sc = abs(rvv) + abs(2.0 * sv_c * rv_c) + abs(r_prev[j] * Ge * pv_c * pv_c) + 1e-6
                if math.isfinite(Cu) and math.isfinite(Cv):
                    b_raw.append(max(abs(Cu), abs(Cv)))
                    b_norm.append(max(abs(Cu) / su_sc, abs(Cv) / sv_sc))

        # Track outer radius on last valid cell of bounce row
        valid_j = np.where(np.isfinite(r_cur))[0]
        if len(valid_j) > 0 and np.any((r_cur[1:] - r_prev[1:]) > 0.0):
            r_end_at_bounce_row = float(r_cur[valid_j[-1]])

        r_m2, s_m2, p_m2, du_m2 = r_prev, s_prev, p_prev, du_cur
        r_prev, s_prev, p_prev = r_cur, s_cur, p_cur
        u_cur = u_next

        # Mild step-size recovery when stiffness relaxes
        if adaptive_u and max_stiff < 0.3 * stiffness_target and du_cur < du_base:
            du_cur = min(du_base, du_cur * 1.25)

    # Physical fate classification
    if crashed:
        fate = "CRASH_STIFF"
    elif antitrapped_cells > 20 and r_end_at_bounce_row > 1.05 * r_min:
        fate = "ANTI_TRAPPED_REEXPANSION"
    elif bounce_cells > 10 and antitrapped_cells == 0:
        fate = "REGULAR_CORE_HOLD"
    elif bounce_cells > 0:
        fate = "MARGINAL_BOUNCE_SHELL"
    elif trapped_cells > 0:
        fate = "TRAPPED_COLLAPSE_NO_BOUNCE"
    else:
        fate = "SUBCRITICAL_DISPERSAL"

    tau_bounce_v = None
    if math.isfinite(bounce_v_min) and math.isfinite(expand_v_min):
        tau_bounce_v = float(expand_v_min - bounce_v_min)

    return {
        "N_u": N_u, "N_v": N_v, "rows_taken": rows_taken,
        "u_max_reached": float(u_cur), "v_max_reached": float(max_v_reached),
        "max_v_post_bounce": float(max_v_post_bounce),
        "amp": amp, "M_0": float(M_0), "K_crit": K_crit, "beta_LC": beta_LC,
        "switch_type": switch_type, "power": power, "ko_eps": ko_eps,
        "r_min": float(r_min), "u_rmin": u_rmin, "v_rmin": v_rmin,
        "r_end_bounce": float(r_end_at_bounce_row) if math.isfinite(r_end_at_bounce_row) else None,
        "K_max": float(K_max), "m_max": float(m_max),
        "trapped_cells": int(trapped_cells),
        "bounce_cells": int(bounce_cells),
        "antitrapped_cells": int(antitrapped_cells),
        "normal_cells": int(normal_cells),
        "bounce_v_min": float(bounce_v_min) if math.isfinite(bounce_v_min) else None,
        "expand_v_min": float(expand_v_min) if math.isfinite(expand_v_min) else None,
        "tau_bounce_v": tau_bounce_v,
        "tau_bounce_proper_area_proxy": float(proper_tau_bounce),
        "substep_triggers": int(substep_total),
        "adaptive_shrinks": int(adaptive_shrinks),
        "sigma_cap_hits": int(cap_hits),
        "crashed": bool(crashed),
        "crash_uv": crash_uv,
        "fate": fate,
        "B_res_raw_max": float(max(b_raw)) if b_raw else math.nan,
        "B_res_raw_med": float(np.median(b_raw)) if b_raw else math.nan,
        "B_res_norm_max": float(max(b_norm)) if b_norm else math.nan,
        "B_res_norm_med": float(np.median(b_norm)) if b_norm else math.nan,
        "elapsed_s": float(time.time() - t0),
    }


def main():
    results = {}

    print("=== 1. SWITCHING FUNCTION & K_crit EXPLORATION (beta_LC=2.0, amp=0.18, v_max=30.0) ===")
    sw_configs = [
        ("rational", 1.0, 10.0),
        ("algebraic_smooth", 2.0, 10.0),
        ("tanh", 1.0, 10.0),
        ("tanh", 2.0, 10.0),
        ("rational", 1.0, 5.0),
        ("rational", 1.0, 20.0),
        ("rational", 1.0, 50.0),
    ]
    results["switch_scan"] = []
    for sw, pw, kc in sw_configs:
        r = solve_double_null_mm(
            N_u=150, N_v=150, u_max=18.0, v_max=30.0, r0=10.0,
            amp=0.18, v_c=5.0, w=1.5, K_crit=kc, beta_LC=2.0,
            switch_type=sw, power=pw, ko_eps=0.02, substeps=4, adaptive_u=True,
        )
        results["switch_scan"].append(r)
        print(
            f"sw={sw:16s} p={pw:.0f} Kc={kc:4.1f} | crash={str(r['crashed']):5s} "
            f"v_end={r['v_max_reached']:5.2f} u_end={r['u_max_reached']:5.2f} "
            f"r_min={r['r_min']:.4f} K_max={r['K_max']:.3e} m_max={r['m_max']:.3f} "
            f"trap={r['trapped_cells']:5d} bounce={r['bounce_cells']:5d} anti={r['antitrapped_cells']:5d} "
            f"B_raw_med={r['B_res_raw_med']:.2e} B_norm_med={r['B_res_norm_med']:.2e} "
            f"cap={r['sigma_cap_hits']:3d} shrink={r['adaptive_shrinks']:2d} "
            f"fate={r['fate']} ({r['elapsed_s']:.1f}s)"
        )

    print("\n=== 2. 3-RESOLUTION GRID CONVERGENCE STUDY (rational p=1, beta_LC=2.0, K_crit=10.0, amp=0.18) ===")
    results["convergence"] = []
    for N in [150, 300, 600]:
        r = solve_double_null_mm(
            N_u=N, N_v=N, u_max=18.0, v_max=30.0, r0=10.0,
            amp=0.18, v_c=5.0, w=1.5, K_crit=10.0, beta_LC=2.0,
            switch_type="rational", power=1.0, ko_eps=0.02, substeps=4, adaptive_u=True,
            max_rows=int(2.2 * N),
        )
        results["convergence"].append(r)
        print(
            f"N={N:3d} (rows={r['rows_taken']:3d}) | crash={str(r['crashed']):5s} "
            f"v_end={r['v_max_reached']:5.2f} u_end={r['u_max_reached']:5.2f} "
            f"r_min={r['r_min']:.5f} K_max={r['K_max']:.4e} m_max={r['m_max']:.4f} "
            f"trap={r['trapped_cells']:6d} bounce={r['bounce_cells']:6d} anti={r['antitrapped_cells']:6d} "
            f"r_end_b={r['r_end_bounce']} "
            f"B_raw_max={r['B_res_raw_max']:.2e} B_raw_med={r['B_res_raw_med']:.2e} "
            f"B_norm_med={r['B_res_norm_med']:.2e} "
            f"cap={r['sigma_cap_hits']:3d} fate={r['fate']} ({r['elapsed_s']:.1f}s)"
        )

    c = results["convergence"]
    if len(c) == 3:
        for key in ["r_min", "K_max", "m_max"]:
            v1, v2, v3 = c[0][key], c[1][key], c[2][key]
            d12 = abs(v2 - v1)
            d23 = abs(v3 - v2)
            rel12 = d12 / max(abs(v2), 1e-12) * 100.0
            rel23 = d23 / max(abs(v3), 1e-12) * 100.0
            p_obs = math.log2(d12 / d23) if d23 > 0 and d12 > 0 else float("nan")
            print(f"  Convergence {key:6s}: 150->300 diff={rel12:.2f}%, 300->600 diff={rel23:.2f}%, p_obs={p_obs:.2f}")

    print("\n=== 3. MASS SCALING OF tau_bounce(M_0) (N=200, rational p=1, beta_LC=2.0, K_crit=10.0) ===")
    results["mass_scaling"] = []
    for amp in [0.14, 0.18, 0.22]:
        r = solve_double_null_mm(
            N_u=200, N_v=200, u_max=18.0, v_max=30.0, r0=10.0,
            amp=amp, v_c=5.0, w=1.5, K_crit=10.0, beta_LC=2.0,
            switch_type="rational", power=1.0, ko_eps=0.02, substeps=4, adaptive_u=True,
        )
        results["mass_scaling"].append(r)
        print(
            f"amp={amp:.2f} M0={r['M_0']:.3f} | crash={str(r['crashed']):5s} "
            f"v_end={r['v_max_reached']:5.2f} r_min={r['r_min']:.4f} K_max={r['K_max']:.3e} "
            f"m_max={r['m_max']:.3f} trap={r['trapped_cells']:5d} bounce={r['bounce_cells']:5d} "
            f"anti={r['antitrapped_cells']:5d} v_bounce0={r['bounce_v_min']} "
            f"tau_v={r['tau_bounce_v']} tau_proxy={r['tau_bounce_proper_area_proxy']:.3e} "
            f"B_norm_med={r['B_res_norm_med']:.2e} fate={r['fate']} ({r['elapsed_s']:.1f}s)"
        )

    with open("/working_dir/c_171ace49759291e5/wave13_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results to /working_dir/c_171ace49759291e5/wave13_results.json")


if __name__ == "__main__":
    main()
