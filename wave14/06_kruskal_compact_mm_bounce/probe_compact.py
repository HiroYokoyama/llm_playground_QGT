#!/usr/bin/env python3
"""
Quick diagnostic probe for Wave 14 Agent 6:
Compare the Wave 13 affine-u wall behavior with the dynamic Kruskal/conformal
outgoing-null gauge d(u_tilde) = exp(2 * c(u)) * du, where c(u) = max_v sigma(u, v).
"""
import numpy as np
import time

def switching_closure(K, K_crit=10.0, beta_LC=2.0):
    Lambda_max = beta_LC * np.sqrt(max(K_crit, 1e-12) * 3.0 / 8.0)
    x = np.maximum(np.nan_to_num(K, nan=0.0, posinf=1e30, neginf=0.0), 0.0) / max(K_crit, 1e-15)
    x2 = np.minimum(x, 1e10) ** 2
    s = x2 / (1.0 + x2)
    return np.clip(1.0 - s, 0.0, 1.0), Lambda_max * s

def solve_adaptive_gauge(
    N_u=160,
    N_v=200,
    du_tilde_0=0.088,
    v_max=36.0,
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
    sigma_clip=40.0,
    gauge_mode="kruskal_max",  # "affine" or "kruskal_max"
    max_rows=300,
    c_rate_limit=0.5,
):
    t0 = time.time()
    dv = v_max / (N_v - 1)
    v_arr = np.linspace(0.0, v_max, N_v)

    # Dynamic storage for rows
    r_rows = []
    sig_rows = []   # affine-gauge sigma(u, v) = sig_tilde + c_i
    phi_rows = []
    u_phys = [0.0]
    u_tilde = [0.0]
    c_gauge = [0.0] # c_i such that d(u_tilde) = exp(2*c_i) * du

    # Initial data on u = 0 in affine gauge sigma(0, v) = 0
    s0 = np.zeros(N_v)
    p0 = amp * np.exp(-((v_arr - v_c) / w) ** 2)
    r_init = np.full(N_v, np.nan)
    r_init[0] = r0
    rv_cur = 0.5
    for j in range(1, N_v):
        v_prev = v_arr[j - 1]
        v_mid = v_prev + 0.5 * dv
        v_next = v_arr[j]
        def f_rv(vv, rr):
            ph = amp * np.exp(-((vv - v_c) / w) ** 2)
            pv = ph * (-2.0 * (vv - v_c) / (w * w))
            return -rr * (pv * pv)
        r_prev = r_init[j - 1]
        k1r, k1v = rv_cur, f_rv(v_prev, r_prev)
        k2r, k2v = rv_cur + 0.5 * dv * k1v, f_rv(v_mid, r_prev + 0.5 * dv * k1r)
        k3r, k3v = rv_cur + 0.5 * dv * k2v, f_rv(v_mid, r_prev + 0.5 * dv * k2r)
        k4r, k4v = rv_cur + dv * k3v, f_rv(v_next, r_prev + dv * k3r)
        r_init[j] = r_prev + (dv / 6.0) * (k1r + 2 * k2r + 2 * k3r + k4r)
        rv_cur = rv_cur + (dv / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        if r_init[j] < r_floor:
            r_init[j:] = np.nan
            break

    # M_0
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

    r_rows.append(r_init)
    sig_rows.append(s0)
    phi_rows.append(p0)

    def rhs_cell(rc, stc, ruc, rvc, phuc, phvc):
        rc_safe = max(rc, r_floor)
        om2 = np.exp(np.clip(2.0 * stc, -2.0 * sigma_clip, 2.0 * sigma_clip))
        m_loc = 0.5 * rc_safe * (1.0 + 4.0 * ruc * rvc / om2)
        K_loc = 48.0 * (m_loc * m_loc) / (rc_safe ** 6)
        Ge, Le = switching_closure(K_loc, K_crit=K_crit, beta_LC=beta_LC)
        r_uv = -(ruc * rvc) / rc_safe - om2 / (4.0 * rc_safe) + 0.25 * om2 * rc_safe * Le
        s_uv = (ruc * rvc) / (rc_safe * rc_safe) + om2 / (4.0 * rc_safe * rc_safe) - Ge * phuc * phvc
        p_uv = -(ruc * phvc + rvc * phuc) / rc_safe
        return r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le

    def diamond_step(r00, r10, r01, st00, st10, st01, p00, p10, p01, du_s, dv_s):
        r11 = r10 + r01 - r00
        st11 = st10 + st01 - st00
        p11 = p10 + p01 - p00
        if r11 < r_floor:
            return None
        area = du_s * dv_s
        converged = False
        for it in range(max_iter):
            r_avg = max(0.25 * (r00 + r10 + r01 + r11), r_floor)
            st_avg = 0.25 * (st00 + st10 + st01 + st11)
            ru_avg = 0.5 * ((r10 - r00) + (r11 - r01)) / du_s
            rv_avg = 0.5 * ((r01 - r00) + (r11 - r10)) / dv_s
            pu_avg = 0.5 * ((p10 - p00) + (p11 - p01)) / du_s
            pv_avg = 0.5 * ((p01 - p00) + (p11 - p10)) / dv_s

            r_uv, s_uv, p_uv, m_loc, K_loc, Ge, Le = rhs_cell(
                r_avg, st_avg, ru_avg, rv_avg, pu_avg, pv_avg
            )
            r11_new = r10 + r01 - r00 + area * r_uv
            st11_new = st10 + st01 - st00 + area * s_uv
            p11_new = p10 + p01 - p00 + area * p_uv
            if not (np.isfinite(r11_new) and np.isfinite(st11_new) and np.isfinite(p11_new)):
                return None
            st11_new = np.clip(st11_new, -sigma_clip, sigma_clip)
            om = 0.5 if it >= 4 else 1.0
            r11_u = (1.0 - om) * r11 + om * r11_new
            st11_u = (1.0 - om) * st11 + om * st11_new
            p11_u = (1.0 - om) * p11 + om * p11_new
            err = max(abs(r11_u - r11), abs(st11_u - st11), abs(p11_u - p11))
            r11, st11, p11 = r11_u, st11_u, p11_u
            if err < tol:
                converged = True
                break
        if r11 < r_floor:
            return None
        r_avg = max(0.25 * (r00 + r10 + r01 + r11), r_floor)
        st_avg = 0.25 * (st00 + st10 + st01 + st11)
        ru_avg = 0.5 * ((r10 - r00) + (r11 - r01)) / du_s
        rv_avg = 0.5 * ((r01 - r00) + (r11 - r10)) / dv_s
        pu_avg = 0.5 * ((p10 - p00) + (p11 - p01)) / du_s
        pv_avg = 0.5 * ((p01 - p00) + (p11 - p10)) / dv_s
        _, _, _, m_loc, K_loc, Ge, Le = rhs_cell(r_avg, st_avg, ru_avg, rv_avg, pu_avg, pv_avg)
        return r11, st11, p11, m_loc, K_loc, Ge, Le, converged

    crashed = False
    crash_uv = None
    r_min = np.inf
    r_max_anti = 0.0
    K_max = 0.0
    m_max = 0.0
    trapped = bounce = antitrapped = post_wh = normal = 0
    substep_triggers = 0
    max_sig_tilde = -np.inf
    max_sig_orig = 0.0

    for i in range(1, max_rows):
        r_prev = r_rows[-1]
        s_prev = sig_rows[-1]
        p_prev = phi_rows[-1]

        valid_prev = np.where(np.isfinite(r_prev) & np.isfinite(s_prev))[0]
        if len(valid_prev) < 2:
            break

        if gauge_mode == "kruskal_max":
            c_target = float(np.max(s_prev[valid_prev]))
            c_prev = c_gauge[-1]
            # Smoothly track sigma_max(u)
            c_i = c_prev + np.clip(c_target - c_prev, -c_rate_limit, c_rate_limit)
            c_i = max(c_i, 0.0)
        else:
            c_i = 0.0

        # Physical step for this strip
        du_i = du_tilde_0 * np.exp(-2.0 * c_i)
        u_next = u_phys[-1] + du_i
        ut_next = u_tilde[-1] + du_tilde_0
        if r0 - 0.5 * u_next < r_floor:
            break

        # Shifted sigma on previous row so exp(2 * st_prev) <= 1 everywhere
        st_prev = s_prev - c_i

        r_cur = np.full(N_v, np.nan)
        st_cur = np.full(N_v, np.nan)
        p_cur = np.full(N_v, np.nan)
        r_cur[0] = r0 - 0.5 * u_next
        st_cur[0] = -c_i   # affine boundary condition sigma(u, 0) = 0
        p_cur[0] = 0.0

        for j in range(1, N_v):
            r00, r10, r01 = r_prev[j - 1], r_cur[j - 1], r_prev[j]
            if np.isnan(r00) or np.isnan(r10) or np.isnan(r01):
                break
            st00, st10, st01 = st_prev[j - 1], st_cur[j - 1], st_prev[j]
            p00, p10, p01 = p_prev[j - 1], p_cur[j - 1], p_prev[j]

            res = diamond_step(r00, r10, r01, st00, st10, st01, p00, p10, p01, du_tilde_0, dv)
            if (res is None or not res[7]) and substeps > 1:
                substep_triggers += 1
                ns = substeps
                du_s, dv_s = du_tilde_0 / ns, dv / ns
                sr = np.zeros((ns + 1, ns + 1))
                ss = np.zeros((ns + 1, ns + 1))
                sp = np.zeros((ns + 1, ns + 1))
                for a in range(ns + 1):
                    fa = a / ns
                    sr[a, 0] = (1 - fa) * r00 + fa * r10
                    ss[a, 0] = (1 - fa) * st00 + fa * st10
                    sp[a, 0] = (1 - fa) * p00 + fa * p10
                    sr[0, a] = (1 - fa) * r00 + fa * r01
                    ss[0, a] = (1 - fa) * st00 + fa * st01
                    sp[0, a] = (1 - fa) * p00 + fa * p01
                ok = True
                m_loc = K_loc = 0.0
                for a in range(1, ns + 1):
                    for b in range(1, ns + 1):
                        sub_res = diamond_step(
                            sr[a - 1, b - 1], sr[a, b - 1], sr[a - 1, b],
                            ss[a - 1, b - 1], ss[a, b - 1], ss[a - 1, b],
                            sp[a - 1, b - 1], sp[a, b - 1], sp[a - 1, b],
                            du_s, dv_s
                        )
                        if sub_res is None:
                            ok = False
                            break
                        sr[a, b], ss[a, b], sp[a, b] = sub_res[0], sub_res[1], sub_res[2]
                        m_loc, K_loc = sub_res[3], sub_res[4]
                    if not ok:
                        break
                if not ok:
                    crashed = True
                    crash_uv = (float(u_next), float(v_arr[j]), float(ut_next))
                    break
                r11, st11, p11 = sr[ns, ns], ss[ns, ns], sp[ns, ns]
            elif res is None:
                crashed = True
                crash_uv = (float(u_next), float(v_arr[j]), float(ut_next))
                break
            else:
                r11, st11, p11, m_loc, K_loc, Ge, Le, _ = res

            r_cur[j] = r11
            st_cur[j] = st11
            p_cur[j] = p11
            if st11 > max_sig_tilde:
                max_sig_tilde = float(st11)
            if st11 + c_i > max_sig_orig:
                max_sig_orig = float(st11 + c_i)
            if r11 < r_min:
                r_min = float(r11)
            if K_loc > K_max:
                K_max = float(K_loc)
            if m_loc > m_max:
                m_max = float(m_loc)

            ru_loc = (r11 - r01) / du_tilde_0
            rv_loc = (r11 - r10) / dv
            if ru_loc < 0 and rv_loc < 0:
                trapped += 1
            elif ru_loc > 0 and rv_loc > 0:
                antitrapped += 1
                bounce += 1
                if r11 > r_max_anti:
                    r_max_anti = float(r11)
            elif ru_loc > 0 and rv_loc <= 0:
                bounce += 1
            else:
                normal += 1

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

    elapsed = time.time() - t0
    print(
        f"mode={gauge_mode:12s} rows={len(r_rows):3d} crash={str(crashed):5s} "
        f"u_end={u_phys[-1]:7.4f} ut_end={u_tilde[-1]:6.2f} "
        f"sig_max={max_sig_orig:6.2f} st_max={max_sig_tilde:6.2f} "
        f"r_min={r_min:.4f} r_max_anti={r_max_anti:.4f} K_max={K_max:.3f} m_max={m_max:.4f} "
        f"trap={trapped:5d} anti={antitrapped:5d} sub={substep_triggers:3d} t={elapsed:.2f}s"
    )
    if crashed:
        print(f"  crash at u={crash_uv[0]:.4f}, v={crash_uv[1]:.2f}, u_tilde={crash_uv[2]:.2f}")

if __name__ == "__main__":
    solve_adaptive_gauge(gauge_mode="affine", max_rows=200, v_max=30.0)
    solve_adaptive_gauge(gauge_mode="kruskal_max", max_rows=200, v_max=30.0, c_rate_limit=1.0)
    solve_adaptive_gauge(gauge_mode="kruskal_max", max_rows=300, v_max=30.0, c_rate_limit=1.0)
