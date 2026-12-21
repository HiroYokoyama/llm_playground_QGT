#!/usr/bin/env python3
"""
Wave 15 Agent 6: Evaporating 4D Kruskal-Compactified Markov-Mukhanov (MM) Regular Core PDE

Couples a self-consistent semiclassical Hawking negative-energy influx T_vv^Hawking < 0
to the Wave 14 Kruskal-compactified 4D double-null MM Model B solver:
  d(u_tilde) = exp(2 * c_i) * du,  c_i = smooth(max_v sigma(u_{i-1}, v))

Exact Covariant Conservation (Bianchi identity) for pure ingoing null dust:
  For ds^2 = -exp(2*sigma) du dv + r^2 dOmega^2, a purely ingoing flux T_vv^H(u,v)
  satisfies nabla^mu T_{mu v}^H = 0 iff  d_u(r^2 T_vv^H) = 0.
  Hence F_H(v) := -4*pi*r^2*T_vv^H(v) >= 0 is strictly conserved along each v = const ray.
  It enters the initial-data Raychaudhuri equation along u = 0:
    r_vv - 2*sigma_v*r_v + r*G_eff*(phi_v)^2 - F_H(v)/r = 0,
  and leaves r_uv, sigma_uv, phi_uv unaltered (since T_uv^H = T_theta_theta^H = 0).

Hawking flux law with smooth curvature-limiting (MM-like p=2) switching:
  F_H(v) = alpha_H * (M_ref / M_eff(v))^2 * W_on(v) * S_lim(M_eff(v))
  where:
    W_on(v) = 0.5 * (1 + tanh((v - v_on) / dv_on))
    S_lim(M) = (M / M_scale)^4 / (1 + (M / M_scale)^4)  for M > 0, else 0
    M_eff(v) evolves self-consistently along u=0 via dM_eff/dv = -F_H(v) (after pulse).
    As M_eff -> 0, S_lim -> 0 faster than M_eff^2 so F_H -> 0 smoothly (remnant-safe).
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


def hawking_flux_F(v, M_eff, alpha_H, M_ref=3.0, M_scale=0.5, v_on=8.0, dv_on=2.0):
    """
    Returns F_H(v) = -4*pi*r^2*T_vv^Hawking >= 0.
    Uses smooth turn-on after the collapse pulse (v_on=8.0, dv_on=2.0) and
    p=2 algebraic curvature-limiting suppression as M_eff -> M_scale.
    """
    if alpha_H <= 0.0 or M_eff <= 0.0:
        return 0.0
    w_on = 0.5 * (1.0 + math.tanh((v - v_on) / dv_on))
    # Smooth suppression S_lim = (M/M_scale)^4 / (1 + (M/M_scale)^4)
    # Combined with 1/M^2: F_H ~ alpha_H * (M_ref/M_scale)^2 * (M/M_scale)^2 / (1 + (M/M_scale)^4)
    # Peak flux occurs at M_eff = M_scale, then smoothly vanishes as M_eff -> 0!
    u = M_eff / max(M_scale, 1e-12)
    u2 = u * u
    u4 = u2 * u2
    ratio_ref = M_ref / max(M_scale, 1e-12)
    return float(alpha_H * (ratio_ref * ratio_ref) * (u2 / (1.0 + u4)) * w_on)


def solve_evap_mm(
    N_v=200,
    du_tilde_0=0.16,
    v_max=50.0,
    r0=8.0,
    amp=0.18,
    v_c=3.0,
    w=1.2,
    K_crit=10.0,
    beta_LC=2.0,
    alpha_H=0.0,
    M_scale=0.5,
    v_on=8.0,
    dv_on=2.0,
    max_iter=12,
    tol=1e-9,
    ko_eps=0.02,
    substeps=4,
    r_floor=1e-4,
    r_ceil=1e4,
    sigma_clip=40.0,
    gauge_mode="kruskal_max",
    max_rows=500,
    c_rate_limit=1.0,
    c_mode="max",
    return_fields=False,
):
    """
    Solve the 4D evaporating double-null Markov-Mukhanov Model B PDE using
    dynamic Kruskal outgoing-null gauge reparametrization d(u_tilde) = exp(2*c_i)*du.
    """
    t0 = time.time()
    dv = v_max / (N_v - 1)
    v_arr = np.linspace(0.0, v_max, N_v)

    # First pass along u=0 to get classical peak Misner-Sharp mass M_0_ref (for scaling F_H)
    inv_w2 = 1.0 / (w * w)
    s0 = np.zeros(N_v)
    p0 = amp * np.exp(-((v_arr - v_c) / w) ** 2)

    def phi_v_at(vv):
        d = vv - v_c
        ph = amp * math.exp(-(d * d) * inv_w2)
        return ph * (-2.0 * d * inv_w2)

    # Reference classical mass integration along u=0 (for M_ref normalization)
    r_ref = r0
    rv_ref = 0.5
    ru_ref = -0.5
    M_0_ref = 0.0
    for j in range(1, N_v):
        v_prev = v_arr[j - 1]
        v_mid = v_prev + 0.5 * dv
        v_next = v_arr[j]

        def f_rv0(vv, rr):
            pv = phi_v_at(vv)
            return -rr * (pv * pv)

        k1r, k1v = rv_ref, f_rv0(v_prev, r_ref)
        k2r, k2v = rv_ref + 0.5 * dv * k1v, f_rv0(v_mid, r_ref + 0.5 * dv * k1r)
        k3r, k3v = rv_ref + 0.5 * dv * k2v, f_rv0(v_mid, r_ref + 0.5 * dv * k2r)
        k4r, k4v = rv_ref + dv * k3v, f_rv0(v_next, r_ref + dv * k3r)
        r_new = r_ref + (dv / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        rv_new = rv_ref + (dv / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        r_m = 0.5 * (r_ref + r_new)
        rv_m = (r_new - r_ref) / dv
        ru_new = (ru_ref - 0.5 * dv * (ru_ref * rv_m / r_m + 1.0 / (2.0 * r_m))) / (
            1.0 + 0.5 * dv * rv_m / r_m
        )
        m_loc = 0.5 * r_new * (1.0 + 4.0 * ru_new * rv_m)
        if m_loc > M_0_ref:
            M_0_ref = float(m_loc)
        r_ref, rv_ref, ru_ref = r_new, rv_new, ru_new
        if r_ref < r_floor:
            break

    # Self-consistent initial data on u = 0 with Hawking flux F_H(v)
    r_init = np.full(N_v, np.nan)
    F_H_arr = np.zeros(N_v)
    M_eff_arr = np.zeros(N_v)
    ru0 = np.full(N_v, np.nan)

    r_init[0] = r0
    rv_cur = 0.5
    ru0[0] = -0.5
    M_eff_cur = 0.0
    M_0 = 0.0

    for j in range(1, N_v):
        v_prev = v_arr[j - 1]
        v_mid = v_prev + 0.5 * dv
        v_next = v_arr[j]
        r_prev = r_init[j - 1]

        def f_rv_evap(vv, rr, meff):
            pv = phi_v_at(vv)
            fh = hawking_flux_F(vv, meff, alpha_H, M_ref=M_0_ref, M_scale=M_scale, v_on=v_on, dv_on=dv_on)
            return -rr * (pv * pv) + fh / max(rr, r_floor)

        def f_meff(vv, meff):
            fh = hawking_flux_F(vv, meff, alpha_H, M_ref=M_0_ref, M_scale=M_scale, v_on=v_on, dv_on=dv_on)
            return -fh

        # Joint RK4 for (r, r_v, M_eff)
        # Note: during the scalar pulse (v < v_on - 2*dv_on), F_H ~ 0 and M_eff tracks m_loc.
        k1r = rv_cur
        k1v = f_rv_evap(v_prev, r_prev, M_eff_cur)
        k1m = f_meff(v_prev, M_eff_cur)

        r2 = r_prev + 0.5 * dv * k1r
        m2 = max(0.0, M_eff_cur + 0.5 * dv * k1m)
        k2r = rv_cur + 0.5 * dv * k1v
        k2v = f_rv_evap(v_mid, r2, m2)
        k2m = f_meff(v_mid, m2)

        r3 = r_prev + 0.5 * dv * k2r
        m3 = max(0.0, M_eff_cur + 0.5 * dv * k2m)
        k3r = rv_cur + 0.5 * dv * k2v
        k3v = f_rv_evap(v_mid, r3, m3)
        k3m = f_meff(v_mid, m3)

        r4 = r_prev + dv * k3r
        m4 = max(0.0, M_eff_cur + dv * k3m)
        k4r = rv_cur + dv * k3v
        k4v = f_rv_evap(v_next, r4, m4)
        k4m = f_meff(v_next, m4)

        r_new = r_prev + (dv / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        rv_new = rv_cur + (dv / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        r_init[j] = r_new
        rv_cur = rv_new

        if r_init[j] < r_floor:
            r_init[j:] = np.nan
            break

        r_m = 0.5 * (r_prev + r_new)
        rv_m = (r_new - r_prev) / dv
        ru_prev = ru0[j - 1]
        ru0[j] = (ru_prev - 0.5 * dv * (ru_prev * rv_m / r_m + 1.0 / (2.0 * r_m))) / (
            1.0 + 0.5 * dv * rv_m / r_m
        )
        m_loc = 0.5 * r_new * (1.0 + 4.0 * ru0[j] * rv_m)
        if m_loc > M_0:
            M_0 = float(m_loc)

        # Track M_eff: take exact local Misner-Sharp mass on u=0 (which includes both scalar & Hawking!)
        M_eff_cur = max(0.0, float(m_loc))
        M_eff_arr[j] = M_eff_cur
        F_H_arr[j] = hawking_flux_F(
            v_next, M_eff_cur, alpha_H, M_ref=M_0_ref, M_scale=M_scale, v_on=v_on, dv_on=dv_on
        )

    M_init_final = float(M_eff_arr[np.where(np.isfinite(r_init))[0][-1]]) if np.any(np.isfinite(r_init)) else 0.0
    F_H_max = float(np.max(F_H_arr))
    F_H_end = float(F_H_arr[-1])
    delta_M_evap = float(M_init_final - M_0)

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
    sig_rows = [s0]
    phi_rows = [p0]
    u_phys = [0.0]
    u_tilde = [0.0]
    c_gauge = [0.0]

    # Diagnostics
    crashed = False
    crash_uv = None
    r_min = float("inf")
    u_rmin = ut_rmin = v_rmin = float("nan")
    r_max_anti = 0.0
    K_max = 0.0
    m_max = 0.0
    m_min_core = float("inf")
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
            if r11 < 2.0 and m_loc < m_min_core:
                m_min_core = float(m_loc)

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

        if row_hit_ceil and np.sum(np.isfinite(r_cur)) < 10:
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
            else:
                if seen_bounce_col[j]:
                    region[i, j] = 4
                    post_wh_cells += 1
                else:
                    region[i, j] = 0
                    normal_cells += 1

    # Phase-space trajectory along the late-time ingoing slice j_probe = N_v - 3
    j_probe = N_v - 3
    phase_traj = []
    r_turnarounds = 0
    prev_sign = 0
    core_r_vals = []
    core_m_vals = []
    core_K_vals = []
    reg_seq = []
    last_reg = -99
    for i in range(1, n_rows - 1):
        if np.isnan(r_arr[i - 1, j_probe]) or np.isnan(r_arr[i, j_probe]) or np.isnan(r_arr[i + 1, j_probe]):
            continue
        if np.isnan(r_arr[i, j_probe - 1]) or np.isnan(r_arr[i, j_probe + 1]):
            continue
        hm = u_phys_arr[i] - u_phys_arr[i - 1]
        hp = u_phys_arr[i + 1] - u_phys_arr[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        r_u = (r_arr[i + 1, j_probe] - r_arr[i - 1, j_probe]) / (hm + hp)
        r_v = (r_arr[i, j_probe + 1] - r_arr[i, j_probe - 1]) / (2.0 * dv)
        om2 = math.exp(max(exp_lo, min(exp_hi, 2.0 * s_arr[i, j_probe])))
        rc_safe = max(r_arr[i, j_probe], r_floor)
        m_loc = 0.5 * rc_safe * (1.0 + 4.0 * r_u * r_v / om2)
        K_loc = 48.0 * (m_loc * m_loc) / (rc_safe ** 6)

        sgn = 1 if r_u > 0.0 else (-1 if r_u < 0.0 else 0)
        if prev_sign != 0 and sgn != 0 and sgn != prev_sign:
            r_turnarounds += 1
        if sgn != 0:
            prev_sign = sgn

        rg = int(region[i, j_probe])
        if rg != last_reg and rg >= 0:
            reg_seq.append(rg)
            last_reg = rg

        if rc_safe < 2.0:
            core_r_vals.append(float(rc_safe))
            core_m_vals.append(float(m_loc))
            core_K_vals.append(float(K_loc))

        if i % max(1, n_rows // 25) == 0 or rg in (2, 3, 4):
            phase_traj.append({
                "ut": round(float(u_tilde_arr[i]), 3),
                "u_phys": float(u_phys_arr[i]),
                "r": round(float(rc_safe), 5),
                "m": round(float(m_loc), 5),
                "K": round(float(K_loc), 5),
                "reg": rg,
            })

    reg_names = {0: "N", 1: "T", 2: "B", 3: "A", 4: "W"}
    reg_seq_str = "->".join(reg_names.get(x, "?") for x in reg_seq)

    # Oscillation amplitude in the core along j_probe
    r_core_min = float(min(core_r_vals)) if core_r_vals else float("nan")
    r_core_max = float(max(core_r_vals)) if core_r_vals else float("nan")
    r_core_amp = (r_core_max - r_core_min) if core_r_vals else float("nan")
    m_core_end = float(core_m_vals[-1]) if core_m_vals else float("nan")
    K_core_end = float(core_K_vals[-1]) if core_K_vals else float("nan")

    # EXACT Raychaudhuri / Bianchi residuals (C_u and C_v with conserved Hawking flux F_H(v))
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
        scale_u = math.exp(-2.0 * min(c_arr[i], 300.0))
        for j in range(1, N_v - 1):
            if (np.isnan(r_arr[i - 1, j]) or np.isnan(r_arr[i, j]) or np.isnan(r_arr[i + 1, j]) or
                    np.isnan(r_arr[i, j - 1]) or np.isnan(r_arr[i, j + 1])):
                continue
            r_u = (hm * hm * r_arr[i + 1, j] + (hp * hp - hm * hm) * r_arr[i, j] - hp * hp * r_arr[i - 1, j]) / denom_u
            r_uu = 2.0 * (hm * r_arr[i + 1, j] - (hm + hp) * r_arr[i, j] + hp * r_arr[i - 1, j]) / denom_u
            s_u = (hm * hm * s_arr[i + 1, j] + (hp * hp - hm * hm) * s_arr[i, j] - hp * hp * s_arr[i - 1, j]) / denom_u
            p_u = (hm * hm * p_arr[i + 1, j] + (hp * hp - hm * hm) * p_arr[i, j] - hp * hp * p_arr[i - 1, j]) / denom_u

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

            fh_term = F_H_arr[j] / rc_safe
            Cv = r_vv - 2.0 * s_v * r_v + rc_safe * Ge * p_v * p_v - fh_term
            sv = abs(r_vv) + abs(2.0 * s_v * r_v) + abs(rc_safe * Ge * p_v * p_v) + abs(fh_term) + 1e-6

            b_raw.append(max(abs(Cu), abs(Cv)))
            nu = abs(Cu) / su
            nv = abs(Cv) / sv
            b_norm_u.append(nu)
            b_norm_v.append(nv)
            b_norm.append(max(nu, nv))

    # Asymptotic fate classification
    if crashed:
        fate = "CRASH_STIFF"
    elif K_max > 1.5 * K_crit or m_max > 1.5 * M_0:
        fate = "MASS_INFLATION_OR_K_VIOLATION"
    elif post_wh_cells > 50 and r_max_anti > 2.0 * r_min:
        fate = "BH_TO_WH_EXIT_EXPANDING"
    elif post_wh_cells > 0:
        fate = "BOUNDED_OSCILLATING_CORE_W_CORRIDOR"
    elif antitrapped_cells > 0:
        fate = "ANTI_TRAPPED_DS_CORE"
    elif bounce_cells > 0:
        fate = "BOUNCE_TURNAROUND_ONLY"
    else:
        fate = "TRAPPED_ONLY"

    res_out = {
        "N_v": int(N_v),
        "rows_taken": int(n_rows),
        "du_tilde_0": float(du_tilde_0),
        "v_max": float(v_max),
        "alpha_H": float(alpha_H),
        "M_scale": float(M_scale),
        "M_0_ref": float(M_0_ref),
        "M_0": float(M_0),
        "M_init_final": float(M_init_final),
        "delta_M_evap": float(delta_M_evap),
        "frac_M_evap": float(-delta_M_evap / M_0) if M_0 > 0 else 0.0,
        "F_H_max": float(F_H_max),
        "F_H_end": float(F_H_end),
        "K_crit": float(K_crit),
        "beta_LC": float(beta_LC),
        "u_phys_end": float(u_phys_arr[-1]),
        "u_tilde_end": float(u_tilde_arr[-1]),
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
        "m_min_core": float(m_min_core) if math.isfinite(m_min_core) else None,
        "normal_cells": int(normal_cells),
        "trapped_cells": int(trapped_cells),
        "bounce_cells": int(bounce_cells),
        "antitrapped_cells": int(antitrapped_cells),
        "post_wh_cells": int(post_wh_cells),
        "r_turnarounds_probe": int(r_turnarounds),
        "reg_seq_probe": reg_seq_str,
        "r_core_min_probe": r_core_min if math.isfinite(r_core_min) else None,
        "r_core_max_probe": r_core_max if math.isfinite(r_core_max) else None,
        "r_core_amp_probe": r_core_amp if math.isfinite(r_core_amp) else None,
        "m_core_end_probe": m_core_end if math.isfinite(m_core_end) else None,
        "K_core_end_probe": K_core_end if math.isfinite(K_core_end) else None,
        "substep_triggers": int(substep_triggers),
        "sigma_cap_hits": int(sigma_cap_hits),
        "r_ceil_hits": int(r_ceil_hits),
        "crashed": bool(crashed),
        "crash_uv": crash_uv,
        "fate": fate,
        "B_res_raw_max": float(max(b_raw)) if b_raw else float("nan"),
        "B_res_raw_med": float(np.median(b_raw)) if b_raw else float("nan"),
        "B_res_norm_max": float(max(b_norm)) if b_norm else float("nan"),
        "B_res_norm_med": float(np.median(b_norm)) if b_norm else float("nan"),
        "B_u_norm_med": float(np.median(b_norm_u)) if b_norm_u else float("nan"),
        "B_v_norm_med": float(np.median(b_norm_v)) if b_norm_v else float("nan"),
        "elapsed_s": float(time.time() - t0),
        "phase_traj_len": len(phase_traj),
    }

    if return_fields:
        res_out["phase_traj"] = phase_traj
        res_out["fields"] = {
            "u_phys": u_phys_arr,
            "u_tilde": u_tilde_arr,
            "v": v_arr,
            "c_gauge": c_arr,
            "F_H": F_H_arr,
            "M_eff_u0": M_eff_arr,
            "r": r_arr,
            "sig": s_arr,
            "phi": p_arr,
            "region": region,
        }
    return res_out


if __name__ == "__main__":
    print("=== QUICK EVAPORATION SANITY PROBE (N_v=150, v_max=50) ===")
    for aH in [0.0, 1e-4, 5e-4, 2e-3, 1e-2]:
        r = solve_evap_mm(
            N_v=150, du_tilde_0=0.2133, v_max=50.0, max_rows=375,
            alpha_H=aH, M_scale=0.5, v_on=8.0, dv_on=2.0,
        )
        print(
            f"aH={aH:7.1e} dM/M={r['frac_M_evap']*100:5.2f}% | "
            f"r_min={r['r_min']:.4f} m_max={r['m_max']:.4f} K_max={r['K_max']:.4f} | "
            f"T={r['trapped_cells']:5d} B={r['bounce_cells']:4d} A={r['antitrapped_cells']:4d} W={r['post_wh_cells']:4d} | "
            f"Bu={r['B_u_norm_med']:.2e} Bv={r['B_v_norm_med']:.2e} seq={r['reg_seq_probe']} | "
            f"fate={r['fate']} ({r['elapsed_s']:.1f}s)"
        )
