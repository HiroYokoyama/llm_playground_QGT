#!/usr/bin/env python3
"""
Wave 14 Agent 6: Conformally Compactified / Adaptive-Gauge 4D Markov-Mukhanov Bounce PDE
Past the de Sitter Conformal Infinity Boundary to Asymptotic Fate.

Model B closure (p=2 algebraic_smooth switching, beta_LC=2.0, K_crit=10.0):
  Lambda_max = beta_LC * sqrt((3/8) * K_crit)
  x = K / K_crit,  s(K) = x^2 / (1 + x^2)
  G_eff = 1 - s,   Lambda_eff = Lambda_max * s

Dynamic Kruskal/conformal outgoing-null gauge:
  d(u_tilde) = exp(2 * c(u)) * du,  c_i = smooth(max_v sigma(u_{i-1}, v))
  sigma_tilde = sigma - c_i  ==>  exp(2 * sigma_tilde) <= O(1) everywhere.
All evolution equations (r_uv, sigma_uv, phi_uv) and constraints (C_u, C_v)
are strictly invariant under monotonic null reparametrizations u -> u_tilde(u).
"""

import json
import math
import time
import numpy as np


def switching_closure(K, K_crit=10.0, beta_LC=2.0):
    """C^inf p=2 algebraic_smooth Markov-Mukhanov Model B switching."""
    Lambda_max = beta_LC * math.sqrt(max(K_crit, 1e-12) * 3.0 / 8.0)
    x = max(0.0, float(K)) / max(K_crit, 1e-15)
    if x > 1e10:
        x = 1e10
    x2 = x * x
    s = x2 / (1.0 + x2)
    return 1.0 - s, Lambda_max * s


def solve_compact_mm(
    N_u_equiv=160,
    N_v=200,
    du_tilde_0=0.088,
    v_max=45.0,
    r0=8.0,
    amp=0.18,
    v_c=3.0,
    w=1.2,
    K_crit=10.0,
    beta_LC=2.0,
    max_iter=12,
    tol=1e-9,
    ko_eps=0.02,
    substeps=4,
    r_floor=1e-4,
    r_ceil=1e4,
    sigma_clip=40.0,
    gauge_mode="kruskal_max",   # "affine" or "kruskal_max"
    max_rows=500,
    c_rate_limit=1.0,
    c_mode="max",               # "max" or "p98"
    return_fields=False,
):
    """
    Solve the 4D double-null Markov-Mukhanov Model B PDE using dynamic
    outgoing-null gauge reparametrization d(u_tilde) = exp(2*c_i) * du.
    """
    t0 = time.time()
    dv = v_max / (N_v - 1)
    v_arr = np.linspace(0.0, v_max, N_v)

    # Initial data on u = 0 in affine gauge sigma(0, v) = 0
    s0 = np.zeros(N_v)
    p0 = amp * np.exp(-((v_arr - v_c) / w) ** 2)
    r_init = np.full(N_v, np.nan)
    r_init[0] = r0
    rv_cur = 0.5
    inv_w2 = 1.0 / (w * w)

    def f_rv(vv, rr):
        d = vv - v_c
        ph = amp * math.exp(-(d * d) * inv_w2)
        pv = ph * (-2.0 * d * inv_w2)
        return -rr * (pv * pv)

    for j in range(1, N_v):
        v_prev = v_arr[j - 1]
        v_mid = v_prev + 0.5 * dv
        v_next = v_arr[j]
        r_prev = r_init[j - 1]
        k1r, k1v = rv_cur, f_rv(v_prev, r_prev)
        k2r, k2v = rv_cur + 0.5 * dv * k1v, f_rv(v_mid, r_prev + 0.5 * dv * k1r)
        k3r, k3v = rv_cur + 0.5 * dv * k2v, f_rv(v_mid, r_prev + 0.5 * dv * k2r)
        k4r, k4v = rv_cur + dv * k3v, f_rv(v_next, r_prev + dv * k3r)
        r_init[j] = r_prev + (dv / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        rv_cur = rv_cur + (dv / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        if r_init[j] < r_floor:
            r_init[j:] = np.nan
            break

    # Initial Misner-Sharp mass M_0 along u=0
    ru0 = np.full(N_v, np.nan)
    ru0[0] = -0.5
    M_0 = 0.0
    for j in range(1, N_v):
        if np.isnan(r_init[j]):
            break
        r_m = 0.5 * (r_init[j - 1] + r_init[j])
        rv_m = (r_init[j] - r_init[j - 1]) / dv
        ru_prev = ru0[j - 1]
        ru0[j] = (ru_prev - 0.5 * dv * (ru_prev * rv_m / r_m + 1.0 / (2.0 * r_m))) / (
            1.0 + 0.5 * dv * rv_m / r_m
        )
        m_loc = 0.5 * r_init[j] * (1.0 + 4.0 * ru0[j] * rv_m)
        if m_loc > M_0:
            M_0 = float(m_loc)

    Lambda_max = beta_LC * math.sqrt(max(K_crit, 1e-12) * 3.0 / 8.0)
    inv_Kc = 1.0 / max(K_crit, 1e-15)
    exp_lo, exp_hi = -2.0 * sigma_clip, 2.0 * sigma_clip

    def rhs_cell(rc, stc, ruc, rvc, phuc, phvc):
        rc_safe = rc if rc > r_floor else r_floor
        two_s = 2.0 * stc
        if two_s > exp_hi:
            two_s = exp_hi
        elif two_s < exp_lo:
            two_s = exp_lo
        om2 = math.exp(two_s)
        m_loc = 0.5 * rc_safe * (1.0 + 4.0 * ruc * rvc / om2)
        if abs(m_loc) > 1e100:
            return None
        r6 = rc_safe ** 6
        K_loc = 48.0 * (m_loc * m_loc) / r6
        x = K_loc * inv_Kc
        if x > 1e10:
            x = 1e10
        x2 = x * x
        s = x2 / (1.0 + x2)
        Ge = 1.0 - s
        Le = Lambda_max * s

        inv_r = 1.0 / rc_safe
        r_uv = -(ruc * rvc) * inv_r - 0.25 * om2 * inv_r + 0.25 * om2 * rc_safe * Le
        s_uv = (ruc * rvc + 0.25 * om2) * (inv_r * inv_r) - Ge * phuc * phvc
        p_uv = -(ruc * phvc + rvc * phuc) * inv_r
        return r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le

    def diamond_step(r00, r10, r01, st00, st10, st01, p00, p10, p01, du_s, dv_s):
        r11 = r10 + r01 - r00
        st11 = st10 + st01 - st00
        p11 = p10 + p01 - p00
        if r11 < r_floor or r11 > r_ceil:
            return None
        area = du_s * dv_s
        inv_du = 1.0 / du_s
        inv_dv = 1.0 / dv_s
        base_r = r10 + r01 - r00
        base_s = st10 + st01 - st00
        base_p = p10 + p01 - p00
        r_d = r10 - r00
        r_v0 = r01 - r00
        p_d = p10 - p00
        p_v0 = p01 - p00
        r_sum3 = r00 + r10 + r01
        s_sum3 = st00 + st10 + st01

        converged = False
        for it in range(max_iter):
            r_avg = 0.25 * (r_sum3 + r11)
            if r_avg < r_floor:
                r_avg = r_floor
            st_avg = 0.25 * (s_sum3 + st11)
            ru_avg = 0.5 * (r_d + (r11 - r01)) * inv_du
            rv_avg = 0.5 * (r_v0 + (r11 - r10)) * inv_dv
            pu_avg = 0.5 * (p_d + (p11 - p01)) * inv_du
            pv_avg = 0.5 * (p_v0 + (p11 - p10)) * inv_dv

            out = rhs_cell(r_avg, st_avg, ru_avg, rv_avg, pu_avg, pv_avg)
            if out is None:
                return None
            r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le = out
            r11_new = base_r + area * r_uv
            st11_new = base_s + area * s_uv
            p11_new = base_p + area * p_uv
            if not (math.isfinite(r11_new) and math.isfinite(st11_new) and math.isfinite(p11_new)):
                return None
            if st11_new > sigma_clip:
                st11_new = sigma_clip
            elif st11_new < -sigma_clip:
                st11_new = -sigma_clip
            om = 0.5 if it >= 4 else 1.0
            r11_u = (1.0 - om) * r11 + om * r11_new
            st11_u = (1.0 - om) * st11 + om * st11_new
            p11_u = (1.0 - om) * p11 + om * p11_new
            err = max(abs(r11_u - r11), abs(st11_u - st11), abs(p11_u - p11))
            r11, st11, p11 = r11_u, st11_u, p11_u
            if err < tol:
                converged = True
                break
        if r11 < r_floor or r11 > r_ceil:
            return None
        r_avg = 0.25 * (r_sum3 + r11)
        if r_avg < r_floor:
            r_avg = r_floor
        st_avg = 0.25 * (s_sum3 + st11)
        ru_avg = 0.5 * (r_d + (r11 - r01)) * inv_du
        rv_avg = 0.5 * (r_v0 + (r11 - r10)) * inv_dv
        pu_avg = 0.5 * (p_d + (p11 - p01)) * inv_du
        pv_avg = 0.5 * (p_v0 + (p11 - p10)) * inv_dv
        out = rhs_cell(r_avg, st_avg, ru_avg, rv_avg, pu_avg, pv_avg)
        if out is None:
            return None
        _, _, _, m_loc, K_loc, Ge, Le = out
        return r11, st11, p11, m_loc, K_loc, Ge, Le, converged

    # Dynamic row storage
    r_rows = [r_init]
    sig_rows = [s0]   # affine-gauge sigma(u, v)
    phi_rows = [p0]
    u_phys = [0.0]
    u_tilde = [0.0]
    c_gauge = [0.0]
    du_phys_list = [du_tilde_0]
    du_tilde_list = [du_tilde_0]

    # Diagnostics
    crashed = False
    crash_uv = None
    r_min = float("inf")
    u_rmin = ut_rmin = v_rmin = float("nan")
    r_max_anti = 0.0
    K_max = 0.0
    m_max = 0.0
    max_sig_orig = 0.0
    max_sig_tilde = float("-inf")
    substep_triggers = 0
    sigma_cap_hits = 0
    r_ceil_hits = 0

    for i in range(1, max_rows):
        r_prev = r_rows[-1]
        s_prev = sig_rows[-1]
        p_prev = phi_rows[-1]
        valid_prev = np.where(np.isfinite(r_prev) & np.isfinite(s_prev))[0]
        if len(valid_prev) < 2:
            break

        if gauge_mode == "kruskal_max":
            if c_mode == "p98":
                c_target = float(np.percentile(s_prev[valid_prev], 98.0))
            else:
                c_target = float(np.max(s_prev[valid_prev]))
            c_prev = c_gauge[-1]
            c_i = c_prev + max(-c_rate_limit, min(c_rate_limit, c_target - c_prev))
            c_i = max(c_i, 0.0)
        else:
            c_i = 0.0

        du_t = du_tilde_0
        du_i = du_t * math.exp(-2.0 * min(c_i, 300.0))
        u_next = u_phys[-1] + du_i
        ut_next = u_tilde[-1] + du_t
        if r0 - 0.5 * u_next < r_floor:
            break

        st_prev = s_prev - c_i
        r_cur = np.full(N_v, np.nan)
        st_cur = np.full(N_v, np.nan)
        p_cur = np.full(N_v, np.nan)
        r_cur[0] = r0 - 0.5 * u_next
        st_cur[0] = -c_i
        p_cur[0] = 0.0

        row_hit_ceil = False
        for j in range(1, N_v):
            r00, r10, r01 = r_prev[j - 1], r_cur[j - 1], r_prev[j]
            if np.isnan(r00) or np.isnan(r10) or np.isnan(r01):
                break
            st00, st10, st01 = st_prev[j - 1], st_cur[j - 1], st_prev[j]
            p00, p10, p01 = p_prev[j - 1], p_cur[j - 1], p_prev[j]

            res = diamond_step(r00, r10, r01, st00, st10, st01, p00, p10, p01, du_t, dv)
            if (res is None or not res[7]) and substeps > 1:
                substep_triggers += 1
                ns = substeps
                du_s, dv_s = du_t / ns, dv / ns
                sr = np.zeros((ns + 1, ns + 1))
                ss = np.zeros((ns + 1, ns + 1))
                sp = np.zeros((ns + 1, ns + 1))
                for a in range(ns + 1):
                    fa = a / ns
                    sr[a, 0] = (1.0 - fa) * r00 + fa * r10
                    ss[a, 0] = (1.0 - fa) * st00 + fa * st10
                    sp[a, 0] = (1.0 - fa) * p00 + fa * p10
                    sr[0, a] = (1.0 - fa) * r00 + fa * r01
                    ss[0, a] = (1.0 - fa) * st00 + fa * st01
                    sp[0, a] = (1.0 - fa) * p00 + fa * p01
                ok = True
                m_loc = K_loc = 0.0
                for a in range(1, ns + 1):
                    for b in range(1, ns + 1):
                        sub_res = diamond_step(
                            sr[a - 1, b - 1], sr[a, b - 1], sr[a - 1, b],
                            ss[a - 1, b - 1], ss[a, b - 1], ss[a - 1, b],
                            sp[a - 1, b - 1], sp[a, b - 1], sp[a - 1, b],
                            du_s, dv_s,
                        )
                        if sub_res is None:
                            ok = False
                            break
                        sr[a, b], ss[a, b], sp[a, b] = sub_res[0], sub_res[1], sub_res[2]
                        m_loc, K_loc = sub_res[3], sub_res[4]
                    if not ok:
                        break
                if not ok:
                    if r10 > 0.5 * r_ceil or r01 > 0.5 * r_ceil:
                        r_ceil_hits += 1
                        row_hit_ceil = True
                        break
                    crashed = True
                    crash_uv = (float(u_next), float(v_arr[j]), float(ut_next))
                    break
                r11, st11, p11 = sr[ns, ns], ss[ns, ns], sp[ns, ns]
            elif res is None:
                if r10 > 0.5 * r_ceil or r01 > 0.5 * r_ceil:
                    r_ceil_hits += 1
                    row_hit_ceil = True
                    break
                crashed = True
                crash_uv = (float(u_next), float(v_arr[j]), float(ut_next))
                break
            else:
                r11, st11, p11, m_loc, K_loc, Ge, Le, _ = res

            if abs(st11) >= sigma_clip - 1e-6:
                sigma_cap_hits += 1
            r_cur[j] = r11
            st_cur[j] = st11
            p_cur[j] = p11
            if st11 > max_sig_tilde:
                max_sig_tilde = float(st11)
            if st11 + c_i > max_sig_orig:
                max_sig_orig = float(st11 + c_i)
            if r11 < r_min:
                r_min = float(r11)
                u_rmin, ut_rmin, v_rmin = float(u_next), float(ut_next), float(v_arr[j])
            if K_loc > K_max:
                K_max = float(K_loc)
            if m_loc > m_max:
                m_max = float(m_loc)

        if crashed:
            break

        if ko_eps > 0.0:
            valid = np.where(np.isfinite(r_cur))[0]
            if len(valid) >= 5:
                j0, j1 = valid[0], valid[-1]
                for arr in (st_cur, p_cur):
                    row = arr[j0:j1 + 1].copy()
                    d4 = np.zeros_like(row)
                    d4[2:-2] = row[:-4] - 4.0 * row[1:-3] + 6.0 * row[2:-2] - 4.0 * row[3:-1] + row[4:]
                    arr[j0:j1 + 1] = row - (ko_eps / 16.0) * d4

        r_rows.append(r_cur)
        sig_rows.append(st_cur + c_i)
        phi_rows.append(p_cur)
        u_phys.append(u_next)
        u_tilde.append(ut_next)
        c_gauge.append(c_i)
        du_phys_list.append(du_i)
        du_tilde_list.append(du_t)

        if row_hit_ceil:
            # We hit r_ceil inside the anti-trapped expanding region: cleanly stop if too few cols remain
            if np.sum(np.isfinite(r_cur)) < 10:
                break

    r_arr = np.array(r_rows)
    s_arr = np.array(sig_rows)
    p_arr = np.array(phi_rows)
    u_phys_arr = np.array(u_phys)
    u_tilde_arr = np.array(u_tilde)
    c_arr = np.array(c_gauge)
    n_rows = r_arr.shape[0]

    # Classify Penrose regions:
    # 0=normal (ru<0, rv>0), 1=trapped (ru<0, rv<0), 2=bounce (ru>=0, rv<=0),
    # 3=anti-trapped (ru>0, rv>0), 4=post-WH exterior (ru<0, rv>0 AFTER seeing ru>=0 along same v)
    region = np.full((n_rows, N_v), -1, dtype=np.int8)
    normal_cells = trapped_cells = bounce_cells = antitrapped_cells = post_wh_cells = 0
    seen_bounce_col = np.zeros(N_v, dtype=bool)
    bounce_ut_min = float("inf")
    expand_ut_min = float("inf")
    bounce_v_min = float("inf")
    expand_v_min = float("inf")

    for i in range(1, n_rows):
        dt = u_tilde_arr[i] - u_tilde_arr[i - 1]
        for j in range(1, N_v):
            if np.isnan(r_arr[i, j]) or np.isnan(r_arr[i - 1, j]) or np.isnan(r_arr[i, j - 1]):
                continue
            ru = (r_arr[i, j] - r_arr[i - 1, j]) / dt
            rv = (r_arr[i, j] - r_arr[i, j - 1]) / dv
            if ru < 0.0 and rv < 0.0:
                region[i, j] = 1
                trapped_cells += 1
            elif ru >= 0.0 and rv <= 0.0:
                region[i, j] = 2
                bounce_cells += 1
                seen_bounce_col[j] = True
                if u_tilde_arr[i] < bounce_ut_min:
                    bounce_ut_min = float(u_tilde_arr[i])
                if v_arr[j] < bounce_v_min:
                    bounce_v_min = float(v_arr[j])
            elif ru > 0.0 and rv > 0.0:
                region[i, j] = 3
                antitrapped_cells += 1
                bounce_cells += 1
                seen_bounce_col[j] = True
                if r_arr[i, j] > r_max_anti:
                    r_max_anti = float(r_arr[i, j])
                if u_tilde_arr[i] < bounce_ut_min:
                    bounce_ut_min = float(u_tilde_arr[i])
                if u_tilde_arr[i] < expand_ut_min:
                    expand_ut_min = float(u_tilde_arr[i])
                if v_arr[j] < bounce_v_min:
                    bounce_v_min = float(v_arr[j])
                if v_arr[j] < expand_v_min:
                    expand_v_min = float(v_arr[j])
            else:  # ru < 0 and rv > 0
                if seen_bounce_col[j]:
                    region[i, j] = 4
                    post_wh_cells += 1
                else:
                    region[i, j] = 0
                    normal_cells += 1

    # Proper time tau_bounce along the minimal-r / bounce transition using metric sqrt(e^{2 sigma} du dv)
    # Specifically, along the first column j where bounce occurs (or nearest bounce trajectory),
    # integrate dtau = sqrt(exp(2*sig) * du_phys * dv) ~ exp(sig) * du_phys^{1/2} * dv^{1/2}
    # And also measure the exact proper time dtau along timelike curve u_tilde(s), v(s) between
    # the trapping horizon (r_v = 0) and the bounce/re-expansion onset (r_u = 0, r_v = 0).
    tau_bounce_proper = None
    tau_bounce_ut = None
    tau_bounce_v = None
    if math.isfinite(bounce_ut_min) and math.isfinite(expand_ut_min):
        tau_bounce_ut = float(expand_ut_min - bounce_ut_min)
    if math.isfinite(bounce_v_min) and math.isfinite(expand_v_min):
        tau_bounce_v = float(expand_v_min - bounce_v_min)

    # Proper time from first trapped horizon (r_v = 0) to bounce (r_u = 0) along constant-u_tilde slice at u_rmin
    # Better: along a constant-v slice just after the bounce onset, integrate proper time in the trapped region
    # from r_v = 0 (BH horizon) to r_u = 0 (bounce).
    # In metric ds^2 = -e^{2 sigma} du dv, along constant v, du is null (ds^2 = 0).
    # Along the diagonal timelike path du = dv, dtau = e^{sigma} sqrt(du_phys * dv).
    # We compute the exact timelike proper time from the outer BH apparent horizon (r_v=0)
    # to the bounce surface (r_u=0) along the steepest-descent diagonal through r_min!
    # Also compute the coordinate-invariant trapped-region proper-time width:
    #   tau_core = min_v { integral over trapped region along diagonal of exp(sigma) sqrt(du dv) }
    tau_trap_to_bounce = None
    # Locate the bounce point (i_b, j_b) with smallest v on the r_u = 0 contour
    b_idx = np.argwhere((region == 2) | (region == 3))
    if len(b_idx) > 0:
        # Pick the first bounce cell in v that is well inside the domain
        j_target = int(np.min(b_idx[:, 1]))
        # Walk backwards diagonally (i-1, j-1) until exiting the trapped region (region != 1)
        candidates = b_idx[b_idx[:, 1] == j_target]
        i_b = int(candidates[0, 0])
        j_b = j_target
        # Also compute at the slice passing through r_min
        # Use diagonal integration from (i_start, j_start) where r_v turns negative up to r_min
        i_cur = int(np.argmin(np.abs(u_tilde_arr - ut_rmin))) if math.isfinite(ut_rmin) else i_b
        j_cur = int(np.argmin(np.abs(v_arr - v_rmin))) if math.isfinite(v_rmin) else j_b
        tau_acc = 0.0
        steps = 0
        while i_cur > 1 and j_cur > 1:
            if region[i_cur, j_cur] == 0:  # exited back into normal exterior across BH AH
                break
            du_step = u_phys_arr[i_cur] - u_phys_arr[i_cur - 1]
            s_mid = 0.5 * (s_arr[i_cur, j_cur] + s_arr[i_cur - 1, j_cur - 1])
            s_mid_c = min(max(s_mid, -sigma_clip), sigma_clip)
            dtau = math.exp(s_mid_c) * math.sqrt(max(du_step, 0.0) * dv)
            tau_acc += dtau
            i_cur -= 1
            j_cur -= 1
            steps += 1
        if steps > 0:
            tau_trap_to_bounce = float(tau_acc)

    # Also compute exact invariant proper time along the r_u = 0 contour from (u_b, v_b) to (u_last, v_last)
    # and the invariant proper time from v_c (pulse center) to r_min along the diagonal
    tau_pulse_to_bounce = None
    if math.isfinite(ut_rmin) and math.isfinite(v_rmin):
        i_cur = int(np.argmin(np.abs(u_tilde_arr - ut_rmin)))
        j_cur = int(np.argmin(np.abs(v_arr - v_rmin)))
        tau_acc = 0.0
        while i_cur > 1 and j_cur > 1 and v_arr[j_cur] > v_c:
            du_step = u_phys_arr[i_cur] - u_phys_arr[i_cur - 1]
            s_mid = 0.5 * (s_arr[i_cur, j_cur] + s_arr[i_cur - 1, j_cur - 1])
            s_mid_c = min(max(s_mid, -sigma_clip), sigma_clip)
            tau_acc += math.exp(s_mid_c) * math.sqrt(max(du_step, 0.0) * dv)
            i_cur -= 1
            j_cur -= 1
        tau_pulse_to_bounce = float(tau_acc)

    # Evaluate EXACT Raychaudhuri / Bianchi residuals (C_u and C_v)
    # using the continuous non-uniform 3-point stencil in physical affine u
    # (and uniform 3-point stencil in v)
    b_raw = []
    b_norm = []
    b_norm_v = []
    b_norm_u = []
    for i in range(1, n_rows - 1):
        hm = u_phys_arr[i] - u_phys_arr[i - 1]
        hp = u_phys_arr[i + 1] - u_phys_arr[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        denom_u = hm * hp * (hm + hp)
        # Scale factor to express C_u in O(1) rescaled gauge u_tilde_i = exp(2 c_i) u
        scale_u = math.exp(-2.0 * min(c_arr[i], 300.0))
        for j in range(1, N_v - 1):
            if (np.isnan(r_arr[i - 1, j]) or np.isnan(r_arr[i, j]) or np.isnan(r_arr[i + 1, j]) or
                    np.isnan(r_arr[i, j - 1]) or np.isnan(r_arr[i, j + 1])):
                continue
            # Non-uniform affine-u derivatives (exact O(h^2) for smooth spacing)
            r_u = (hm * hm * r_arr[i + 1, j] + (hp * hp - hm * hm) * r_arr[i, j] - hp * hp * r_arr[i - 1, j]) / denom_u
            r_uu = 2.0 * (hm * r_arr[i + 1, j] - (hm + hp) * r_arr[i, j] + hp * r_arr[i - 1, j]) / denom_u
            s_u = (hm * hm * s_arr[i + 1, j] + (hp * hp - hm * hm) * s_arr[i, j] - hp * hp * s_arr[i - 1, j]) / denom_u
            p_u = (hm * hm * p_arr[i + 1, j] + (hp * hp - hm * hm) * p_arr[i, j] - hp * hp * p_arr[i - 1, j]) / denom_u

            # Uniform v derivatives
            r_v = (r_arr[i, j + 1] - r_arr[i, j - 1]) / (2.0 * dv)
            r_vv = (r_arr[i, j + 1] - 2.0 * r_arr[i, j] + r_arr[i, j - 1]) / (dv * dv)
            s_v = (s_arr[i, j + 1] - s_arr[i, j - 1]) / (2.0 * dv)
            p_v = (p_arr[i, j + 1] - p_arr[i, j - 1]) / (2.0 * dv)

            om2 = math.exp(max(exp_lo, min(exp_hi, 2.0 * s_arr[i, j])))
            rc_safe = max(r_arr[i, j], r_floor)
            m_loc = 0.5 * rc_safe * (1.0 + 4.0 * r_u * r_v / om2)
            K_loc = 48.0 * (m_loc * m_loc) / (rc_safe ** 6)
            Ge, _ = switching_closure(K_loc, K_crit=K_crit, beta_LC=beta_LC)

            Cu = (r_uu - 2.0 * s_u * r_u + rc_safe * Ge * p_u * p_u) * (scale_u * scale_u)
            su = (abs(r_uu) + abs(2.0 * s_u * r_u) + abs(rc_safe * Ge * p_u * p_u)) * (scale_u * scale_u) + 1e-6

            Cv = r_vv - 2.0 * s_v * r_v + rc_safe * Ge * p_v * p_v
            sv = abs(r_vv) + abs(2.0 * s_v * r_v) + abs(rc_safe * Ge * p_v * p_v) + 1e-6

            b_raw.append(max(abs(Cu), abs(Cv)))
            nu = abs(Cu) / su
            nv = abs(Cv) / sv
            b_norm_u.append(nu)
            b_norm_v.append(nv)
            b_norm.append(max(nu, nv))

    # Determine asymptotic fate classification
    last_anti_fraction = 0.0
    if antitrapped_cells > 0:
        anti_rows = np.where(np.any(region == 3, axis=1))[0]
        if len(anti_rows) > 0:
            last_ar = anti_rows[-1]
            valid_last = np.sum(region[last_ar, :] >= 0)
            if valid_last > 0:
                last_anti_fraction = float(np.sum(region[last_ar, :] == 3) / valid_last)

    if crashed:
        fate = "CRASH_STIFF"
    elif post_wh_cells > 50:
        fate = "WH_EXIT_TO_FLAT_EXTERIOR"
    elif antitrapped_cells > 0 and r_max_anti > 2.0 * r_min:
        fate = "ANTI_TRAPPED_DS_EXPANSION_THROAT"
    elif antitrapped_cells > 0:
        fate = "ANTI_TRAPPED_ONSET_GROWING"
    elif bounce_cells > 0:
        fate = "BOUNCE_TURNAROUND_ONLY"
    else:
        fate = "TRAPPED_ONLY"

    res_out = {
        "N_v": int(N_v),
        "rows_taken": int(n_rows),
        "du_tilde_0": float(du_tilde_0),
        "v_max": float(v_max),
        "r0": float(r0),
        "amp": float(amp),
        "M_0": float(M_0),
        "K_crit": float(K_crit),
        "beta_LC": float(beta_LC),
        "gauge_mode": gauge_mode,
        "c_mode": c_mode,
        "u_phys_end": float(u_phys_arr[-1]),
        "u_tilde_end": float(u_tilde_arr[-1]),
        "v_max_reached": float(v_arr[np.where(np.isfinite(r_arr[-1]))[0][-1]]) if np.any(np.isfinite(r_arr[-1])) else 0.0,
        "c_gauge_max": float(np.max(c_arr)),
        "sig_orig_max": float(max_sig_orig),
        "sig_tilde_max": float(max_sig_tilde),
        "r_min": float(r_min),
        "u_rmin": float(u_rmin),
        "ut_rmin": float(ut_rmin),
        "v_rmin": float(v_rmin),
        "r_max_anti": float(r_max_anti),
        "K_max": float(K_max),
        "m_max": float(m_max),
        "normal_cells": int(normal_cells),
        "trapped_cells": int(trapped_cells),
        "bounce_cells": int(bounce_cells),
        "antitrapped_cells": int(antitrapped_cells),
        "post_wh_cells": int(post_wh_cells),
        "bounce_ut_min": float(bounce_ut_min) if math.isfinite(bounce_ut_min) else None,
        "expand_ut_min": float(expand_ut_min) if math.isfinite(expand_ut_min) else None,
        "tau_bounce_ut": tau_bounce_ut,
        "tau_bounce_v": tau_bounce_v,
        "tau_trap_to_bounce": tau_trap_to_bounce,
        "tau_pulse_to_bounce": tau_pulse_to_bounce,
        "substep_triggers": int(substep_triggers),
        "sigma_cap_hits": int(sigma_cap_hits),
        "r_ceil_hits": int(r_ceil_hits),
        "crashed": bool(crashed),
        "crash_uv": crash_uv,
        "fate": fate,
        "last_anti_fraction": float(last_anti_fraction),
        "B_res_raw_max": float(max(b_raw)) if b_raw else float("nan"),
        "B_res_raw_med": float(np.median(b_raw)) if b_raw else float("nan"),
        "B_res_norm_max": float(max(b_norm)) if b_norm else float("nan"),
        "B_res_norm_med": float(np.median(b_norm)) if b_norm else float("nan"),
        "B_u_norm_med": float(np.median(b_norm_u)) if b_norm_u else float("nan"),
        "B_v_norm_med": float(np.median(b_norm_v)) if b_norm_v else float("nan"),
        "elapsed_s": float(time.time() - t0),
    }

    if return_fields:
        res_out["fields"] = {
            "u_phys": u_phys_arr,
            "u_tilde": u_tilde_arr,
            "v": v_arr,
            "c_gauge": c_arr,
            "r": r_arr,
            "sig": s_arr,
            "phi": p_arr,
            "region": region,
        }
    return res_out


if __name__ == "__main__":
    print("=== QUICK ASYMPTOTIC FATE PROBE (Kruskal-rescaled d(u_tilde) = exp(2*c)*du) ===")
    for vmax, mr, dut in [(30.0, 420, 0.088), (40.0, 400, 0.14), (50.0, 450, 0.16)]:
        r = solve_compact_mm(
            N_v=200, du_tilde_0=dut, v_max=vmax, r0=8.0,
            amp=0.18, v_c=3.0, w=1.2, K_crit=10.0, beta_LC=2.0,
            ko_eps=0.02, substeps=4, gauge_mode="kruskal_max",
            max_rows=mr, c_rate_limit=1.0, r_ceil=1e4,
        )
        print(
            f"v_max={vmax:4.1f} dut={dut:.3f} rows={r['rows_taken']:3d} crash={str(r['crashed']):5s} | "
            f"u_end={r['u_phys_end']:.4f} ut_end={r['u_tilde_end']:.2f} "
            f"sig_max={r['sig_orig_max']:.2f} st_max={r['sig_tilde_max']:.3f} | "
            f"r_min={r['r_min']:.4f} r_max_anti={r['r_max_anti']:.4f} K_max={r['K_max']:.3f} | "
            f"trap={r['trapped_cells']:5d} anti={r['antitrapped_cells']:5d} pWH={r['post_wh_cells']:4d} | "
            f"Bu_med={r['B_u_norm_med']:.2e} Bv_med={r['B_v_norm_med']:.2e} Bn_med={r['B_res_norm_med']:.2e} | "
            f"fate={r['fate']} ({r['elapsed_s']:.1f}s)"
        )
