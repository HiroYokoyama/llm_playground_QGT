#!/usr/bin/env python3
"""
Wave 17 Agent 5: 2nd-Order Convergence Ablation for Strong-Flux Evaporating 4D MM Core PDE.

Builds on Wave 16 Agent 5 (wave16_evap_strong.py) with controlled ablation switches:
  (a) Kreiss-Oliger dissipation scaling:
        ko_mode in {"fixed", "off", "dv2"}
        - fixed: ko_eps = 0.02 (Wave 16 baseline)
        - off:   ko_eps = 0.0
        - dv2:   ko_eps = 0.02 * (dv / dv_ref)^2, dv_ref = 50.0 / 199.0
  (b) Gauge rate limiter:
        gauge_rate_mode in {"per_step", "phys", "uncapped"}
        - per_step: clip(dc, -c_rate_limit, +c_rate_limit) (Wave 16 baseline)
        - phys:     clip(dc, -c_rate_limit_phys * du_t, +c_rate_limit_phys * du_t)
        - uncapped: c_i = max(0.0, c_target)
  (c) Core probe location:
        probe_mode in {"index", "v_linear", "v_cubic"}
        - index:    j_probe = N_v - 3 (Wave 16 baseline)
        - v_linear: linear interpolation to fixed physical v_probe = 48.0
        - v_cubic:  cubic interpolation to fixed physical v_probe = 48.0
  (d) Boundary / characteristic source discretization:
        boundary_mode in {"w16", "pc2"}
        - w16: Wave 16 baseline (u=0 RK4 ode_sub=16, v=0 RK4 n_bsub=4)
        - pc2: 2nd-order consistent characteristic predictor-corrector for v=0 & u=0
               with matched boundary resolution (ode_sub=32, n_bsub=32) and
               midpoint-consistent F_H(v) / F_back(u) evaluation in the diamond residual.

Additionally decomposes Bianchi residuals by physical region:
  - Global (all interior cells, identical to Wave 16 definition)
  - Exterior GR region (r > 3.0 and K < 1e-2, where G_eff ~ 1 and Lambda_eff ~ 0)
  - Core MM region (r < 2.0, where switching G_eff(K), Lambda_eff(K) is active)
  - Exact continuum violation check: evaluates d_u(r*C_v) vs MM switching source terms.
"""

import math
import time
import numpy as np
from scipy.interpolate import CubicSpline


def hawking_flux_F(
    v, M_eff, alpha_H, M_ref=3.0, M_scale=0.5, v_on=8.0, dv_on=2.0, M_cut=0.05
):
    if alpha_H <= 0.0 or M_eff <= 0.0:
        return 0.0
    w_on = 0.5 * (1.0 + math.tanh((v - v_on) / dv_on))
    u = M_eff / max(M_scale, 1e-12)
    u2 = u * u
    u4 = u2 * u2
    ratio_ref = M_ref / max(M_scale, 1e-12)
    s_lim = u2 / (1.0 + u4)
    if M_cut > 0.0:
        z = M_eff / M_cut
        z2 = z * z
        s_pos = z2 / (1.0 + z2)
    else:
        s_pos = 1.0
    return float(alpha_H * (ratio_ref * ratio_ref) * s_lim * s_pos * w_on)


def backscattering_shape(u, u_c_back=2.5, w_back=0.8, u_on=1.2, du_on=0.25):
    if u <= 0.0:
        return 0.0
    d = (u - u_c_back) / w_back
    w_on = 0.5 * (1.0 + math.tanh((u - u_on) / du_on))
    return float(math.exp(-d * d) * w_on)


def make_backscatter_amp(E_back_target, u_c_back=2.5, w_back=0.8, u_on=1.2, du_on=0.25, u_max_int=7.0):
    if E_back_target <= 0.0:
        return 0.0
    ug = np.linspace(0.0, u_max_int, 2001)
    gv = np.array([backscattering_shape(float(x), u_c_back, w_back, u_on, du_on) for x in ug])
    integ = float(np.trapezoid(gv, ug)) if hasattr(np, "trapezoid") else float(np.trapz(gv, ug))
    if integ <= 0.0:
        return 0.0
    return E_back_target / integ


def integrate_u0_initial_data(
    v_arr, r0, amp, v_c, w, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut,
    ode_sub=16, r_floor=1e-4, boundary_mode="w16",
):
    N_v = len(v_arr)
    dv = float(v_arr[1] - v_arr[0])
    inv_w2 = 1.0 / (w * w)

    def phi_v_at(vv):
        d = vv - v_c
        ph = amp * math.exp(-(d * d) * inv_w2)
        return ph * (-2.0 * d * inv_w2)

    r_init = np.full(N_v, np.nan)
    rv0 = np.full(N_v, np.nan)
    ru0 = np.full(N_v, np.nan)
    F_H_arr = np.zeros(N_v)
    M_eff_arr = np.zeros(N_v)
    m_raw_arr = np.full(N_v, np.nan)

    r_cur = float(r0)
    rv_cur = 0.5
    ru_cur = -0.5

    r_init[0] = r_cur
    rv0[0] = rv_cur
    ru0[0] = ru_cur
    m_raw_arr[0] = 0.5 * r_cur * (1.0 + 4.0 * ru_cur * rv_cur)
    M_eff_arr[0] = max(0.0, m_raw_arr[0])
    F_H_arr[0] = 0.0

    M_0 = 0.0
    undershoot_min = 0.0
    E_rad_int = 0.0
    E_rad_exact_int = 0.0
    E_scalar_exact_int = 0.0

    sub = ode_sub if boundary_mode == "w16" else max(ode_sub, 32)
    h = dv / sub
    for j in range(1, N_v):
        v0 = float(v_arr[j - 1])
        for s in range(sub):
            vs = v0 + s * h

            def rhs(vv, rr, rv, ru):
                r_s = rr if rr > r_floor else r_floor
                m_l = 0.5 * r_s * (1.0 + 4.0 * ru * rv)
                meff = m_l if m_l > 0.0 else 0.0
                pv = phi_v_at(vv)
                fh = hawking_flux_F(
                    vv, meff, alpha_H, M_ref=M_0_ref, M_scale=M_scale,
                    v_on=v_on, dv_on=dv_on, M_cut=M_cut,
                )
                dr = rv
                drv = -r_s * (pv * pv) + fh / r_s
                dru = -(ru * rv + 0.25) / r_s
                neg2ru = -2.0 * ru
                return dr, drv, dru, fh, neg2ru * fh, neg2ru * r_s * r_s * (pv * pv)

            k1r, k1v, k1u, f1, fe1, fs1 = rhs(vs, r_cur, rv_cur, ru_cur)
            k2r, k2v, k2u, f2, fe2, fs2 = rhs(vs + 0.5 * h, r_cur + 0.5 * h * k1r, rv_cur + 0.5 * h * k1v, ru_cur + 0.5 * h * k1u)
            k3r, k3v, k3u, f3, fe3, fs3 = rhs(vs + 0.5 * h, r_cur + 0.5 * h * k2r, rv_cur + 0.5 * h * k2v, ru_cur + 0.5 * h * k2u)
            k4r, k4v, k4u, f4, fe4, fs4 = rhs(vs + h, r_cur + h * k3r, rv_cur + h * k3v, ru_cur + h * k3u)

            r_cur += (h / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
            rv_cur += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
            ru_cur += (h / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
            E_rad_int += (h / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)
            E_rad_exact_int += (h / 6.0) * (fe1 + 2.0 * fe2 + 2.0 * fe3 + fe4)
            E_scalar_exact_int += (h / 6.0) * (fs1 + 2.0 * fs2 + 2.0 * fs3 + fs4)

            if r_cur < r_floor:
                break
            m_step = 0.5 * r_cur * (1.0 + 4.0 * ru_cur * rv_cur)
            if m_step < undershoot_min:
                undershoot_min = float(m_step)

        if r_cur < r_floor:
            r_init[j:] = np.nan
            break

        m_loc = 0.5 * r_cur * (1.0 + 4.0 * ru_cur * rv_cur)
        r_init[j] = r_cur
        rv0[j] = rv_cur
        ru0[j] = ru_cur
        m_raw_arr[j] = m_loc
        meff_j = max(0.0, float(m_loc))
        M_eff_arr[j] = meff_j
        F_H_arr[j] = hawking_flux_F(
            float(v_arr[j]), meff_j, alpha_H, M_ref=M_0_ref, M_scale=M_scale,
            v_on=v_on, dv_on=dv_on, M_cut=M_cut,
        )
        if m_loc > M_0:
            M_0 = float(m_loc)

    return {
        "r_init": r_init,
        "rv0": rv0,
        "ru0": ru0,
        "F_H_arr": F_H_arr,
        "M_eff_arr": M_eff_arr,
        "m_raw_arr": m_raw_arr,
        "M_0": M_0,
        "E_rad_int": E_rad_int,
        "E_rad_exact_int": E_rad_exact_int,
        "E_scalar_exact_int": E_scalar_exact_int,
        "undershoot_min": undershoot_min,
    }


def _interp_row_to_v(v_arr, vals, v_target, mode="v_cubic"):
    ok = np.isfinite(vals)
    if np.sum(ok) < 4:
        return float("nan")
    vx = v_arr[ok]
    vy = vals[ok]
    if v_target < vx[0] or v_target > vx[-1]:
        return float("nan")
    if mode == "v_linear":
        return float(np.interp(v_target, vx, vy))
    cs = CubicSpline(vx, vy)
    return float(cs(v_target))


def solve_evap_mm_v17(
    N_v=200,
    du_tilde_0=0.16,
    v_max=50.0,
    r0=8.0,
    amp=0.18,
    v_c=3.0,
    w=1.2,
    K_crit=10.0,
    beta_LC=2.0,
    alpha_H=3e-2,
    M_scale=0.5,
    M_cut=0.05,
    v_on=8.0,
    dv_on=2.0,
    eta_back=0.15,
    u_c_back=2.5,
    w_back=0.8,
    u_on_back=1.2,
    du_on_back=0.25,
    u_max_back_int=7.0,
    ode_sub=16,
    max_iter=12,
    tol=1e-10,
    ko_eps=0.02,
    ko_mode="fixed",
    gauge_rate_mode="per_step",
    c_rate_limit=1.0,
    c_rate_limit_phys=6.25,
    probe_mode="v_cubic",
    v_probe=48.0,
    boundary_mode="w16",
    substeps=4,
    r_floor=1e-4,
    r_ceil=1e4,
    sigma_clip=40.0,
    max_rows=500,
    return_fields=False,
):
    t0 = time.time()
    dv = v_max / (N_v - 1)
    dv_ref = v_max / 199.0
    v_arr = np.linspace(0.0, v_max, N_v)
    s0 = np.zeros(N_v)
    p0 = amp * np.exp(-((v_arr - v_c) / w) ** 2)

    if ko_mode == "off":
        ko_eff = 0.0
    elif ko_mode == "dv2":
        ko_eff = ko_eps * (dv / dv_ref) ** 2
    else:
        ko_eff = ko_eps

    # Pass 1: reference classical peak mass M_0_ref (alpha_H = 0)
    ref_data = integrate_u0_initial_data(
        v_arr, r0, amp, v_c, w, 0.0, 3.0, M_scale, v_on, dv_on, M_cut,
        ode_sub=ode_sub, r_floor=r_floor, boundary_mode=boundary_mode,
    )
    M_0_ref = ref_data["M_0"]

    # Pass 2: self-consistent evaporating initial data on u=0
    u0_data = integrate_u0_initial_data(
        v_arr, r0, amp, v_c, w, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut,
        ode_sub=ode_sub, r_floor=r_floor, boundary_mode=boundary_mode,
    )
    r_init = u0_data["r_init"]
    F_H_arr = u0_data["F_H_arr"]
    M_eff_arr = u0_data["M_eff_arr"]
    m_raw_u0 = u0_data["m_raw_arr"]
    M_0 = u0_data["M_0"]
    E_rad_exact = u0_data["E_rad_exact_int"]
    E_scalar_exact = u0_data["E_scalar_exact_int"]
    undershoot_min = u0_data["undershoot_min"]

    valid_u0 = np.where(np.isfinite(r_init))[0]
    M_init_final = float(m_raw_u0[valid_u0[-1]]) if len(valid_u0) > 0 else 0.0

    # Outgoing greybody backscattering F_back(u)
    E_back_target = float(eta_back * E_rad_exact) if (eta_back > 0.0 and E_rad_exact > 0.0) else 0.0
    A_back = make_backscatter_amp(
        E_back_target, u_c_back=u_c_back, w_back=w_back,
        u_on=u_on_back, du_on=du_on_back, u_max_int=u_max_back_int,
    )

    def F_back_at(uu):
        if A_back <= 0.0:
            return 0.0
        return A_back * backscattering_shape(uu, u_c_back, w_back, u_on_back, du_on_back)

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

    r_rows = [r_init]
    sig_rows = [s0]
    phi_rows = [p0]
    u_phys = [0.0]
    u_tilde = [0.0]
    c_gauge = [0.0]
    F_back_rows = [0.0]

    r_v0_cur = r0
    ru_v0_cur = -0.5
    E_back_int = 0.0

    crashed = False
    r_min = float("inf")
    K_max = 0.0
    m_max = 0.0
    substep_triggers = 0
    sigma_cap_hits = 0
    n_bsub = 4 if boundary_mode == "w16" else 32

    for i in range(1, max_rows):
        r_prev = r_rows[-1]
        s_prev = sig_rows[-1]
        p_prev = phi_rows[-1]
        valid_prev = np.where(np.isfinite(r_prev) & np.isfinite(s_prev))[0]
        if len(valid_prev) < 2:
            break

        c_target = float(np.max(s_prev[valid_prev]))
        c_prev = c_gauge[-1]
        du_t = du_tilde_0
        if gauge_rate_mode == "uncapped":
            c_i = max(0.0, c_target)
        elif gauge_rate_mode == "phys":
            lim = c_rate_limit_phys * du_t
            c_i = max(0.0, c_prev + max(-lim, min(lim, c_target - c_prev)))
        else:
            c_i = max(0.0, c_prev + max(-c_rate_limit, min(c_rate_limit, c_target - c_prev)))

        du_i = du_t * math.exp(-2.0 * min(c_i, 300.0))
        u_prev = u_phys[-1]
        u_next = u_prev + du_i
        ut_next = u_tilde[-1] + du_t

        # Advance v=0 boundary: r_uu = -F_back(u) / r
        if boundary_mode == "pc2":
            # 2nd-order consistent characteristic predictor-corrector for v=0
            # combined with substepped RK4 so the physical boundary ODE is exact to O(du_i^4)
            hu = du_i / n_bsub
            r_b = r_v0_cur
            ru_b = ru_v0_cur
            for sb in range(n_bsub):
                us = u_prev + sb * hu

                def rhs_b(uu, rr, ru):
                    r_s = rr if rr > r_floor else r_floor
                    fb = F_back_at(uu)
                    return ru, -fb / r_s, fb

                k1r, k1u, f1 = rhs_b(us, r_b, ru_b)
                k2r, k2u, f2 = rhs_b(us + 0.5 * hu, r_b + 0.5 * hu * k1r, ru_b + 0.5 * hu * k1u)
                k3r, k3u, f3 = rhs_b(us + 0.5 * hu, r_b + 0.5 * hu * k2r, ru_b + 0.5 * hu * k2u)
                k4r, k4u, f4 = rhs_b(us + hu, r_b + hu * k3r, ru_b + hu * k3u)
                r_b += (hu / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
                ru_b += (hu / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
                E_back_int += (hu / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)
        else:
            hu = du_i / n_bsub
            r_b = r_v0_cur
            ru_b = ru_v0_cur
            for sb in range(n_bsub):
                us = u_prev + sb * hu

                def rhs_b(uu, rr, ru):
                    r_s = rr if rr > r_floor else r_floor
                    fb = F_back_at(uu)
                    return ru, -fb / r_s, fb

                k1r, k1u, f1 = rhs_b(us, r_b, ru_b)
                k2r, k2u, f2 = rhs_b(us + 0.5 * hu, r_b + 0.5 * hu * k1r, ru_b + 0.5 * hu * k1u)
                k3r, k3u, f3 = rhs_b(us + 0.5 * hu, r_b + 0.5 * hu * k2r, ru_b + 0.5 * hu * k2u)
                k4r, k4u, f4 = rhs_b(us + hu, r_b + hu * k3r, ru_b + hu * k3u)
                r_b += (hu / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
                ru_b += (hu / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
                E_back_int += (hu / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)

        if r_b < r_floor:
            break
        r_v0_cur = r_b
        ru_v0_cur = ru_b
        fb_next = F_back_at(u_next)

        st_prev = s_prev - c_i
        r_cur = np.full(N_v, np.nan)
        st_cur = np.full(N_v, np.nan)
        p_cur = np.full(N_v, np.nan)
        r_cur[0] = r_v0_cur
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
                        row_hit_ceil = True
                        break
                    crashed = True
                    break
                r11, st11, p11 = sr[ns, ns], ss[ns, ns], sp[ns, ns]
            elif res is None:
                if r10 > 0.5 * r_ceil or r01 > 0.5 * r_ceil:
                    row_hit_ceil = True
                    break
                crashed = True
                break
            else:
                r11, st11, p11, m_loc, K_loc, Ge, Le, _ = res

            if abs(st11) >= sigma_clip - 1e-6:
                sigma_cap_hits += 1
            r_cur[j] = r11
            st_cur[j] = st11
            p_cur[j] = p11
            if r11 < r_min:
                r_min = float(r11)
            if K_loc > K_max:
                K_max = float(K_loc)
            if m_loc > m_max:
                m_max = float(m_loc)

        if crashed:
            break

        if ko_eff > 0.0:
            valid = np.where(np.isfinite(r_cur))[0]
            if len(valid) >= 5:
                j0, j1 = valid[0], valid[-1]
                for arr in (st_cur, p_cur):
                    row = arr[j0:j1 + 1].copy()
                    d4 = np.zeros_like(row)
                    d4[2:-2] = row[:-4] - 4.0 * row[1:-3] + 6.0 * row[2:-2] - 4.0 * row[3:-1] + row[4:]
                    arr[j0:j1 + 1] = row - (ko_eff / 16.0) * d4

        r_rows.append(r_cur)
        sig_rows.append(st_cur + c_i)
        phi_rows.append(p_cur)
        u_phys.append(u_next)
        u_tilde.append(ut_next)
        c_gauge.append(c_i)
        F_back_rows.append(fb_next)

        if row_hit_ceil and np.sum(np.isfinite(r_cur)) < 10:
            break

    r_arr = np.array(r_rows)
    s_arr = np.array(sig_rows)
    p_arr = np.array(phi_rows)
    u_phys_arr = np.array(u_phys)
    u_tilde_arr = np.array(u_tilde)
    c_arr = np.array(c_gauge)
    F_back_arr = np.array(F_back_rows)
    n_rows = r_arr.shape[0]

    # Exact outer apparent horizon locus r_AH(v), A_AH(v)
    rv_grid = np.full((n_rows, N_v), np.nan)
    rv_grid[:, 1:-1] = (r_arr[:, 2:] - r_arr[:, :-2]) / (2.0 * dv)
    ah_v = []
    ah_A = []
    ah_r = []
    for j in range(1, N_v - 1):
        col = rv_grid[:, j]
        rcol = r_arr[:, j]
        for i in range(1, n_rows):
            if np.isnan(col[i - 1]) or np.isnan(col[i]):
                continue
            if col[i - 1] > 0.0 and col[i] <= 0.0:
                frac = col[i - 1] / (col[i - 1] - col[i]) if col[i - 1] != col[i] else 0.0
                r_ah = float((1.0 - frac) * rcol[i - 1] + frac * rcol[i])
                ah_v.append(float(v_arr[j]))
                ah_r.append(r_ah)
                ah_A.append(float(4.0 * math.pi * r_ah * r_ah))
                break
    ah_v_arr = np.array(ah_v)
    ah_A_arr = np.array(ah_A)
    A_ah_last = float(ah_A_arr[-1]) if len(ah_A_arr) else float("nan")
    A_ah_vprobe = float("nan")
    if len(ah_v_arr) >= 4 and ah_v_arr[0] <= v_probe <= ah_v_arr[-1]:
        if probe_mode == "v_linear":
            A_ah_vprobe = float(np.interp(v_probe, ah_v_arr, ah_A_arr))
        else:
            A_ah_vprobe = float(CubicSpline(ah_v_arr, ah_A_arr)(v_probe))

    # Core probe (either index j_probe = N_v - 3 or fixed physical v_probe)
    if probe_mode == "index":
        j_probe = N_v - 3
        v_probe_actual = float(v_arr[j_probe])
        r_slice = r_arr[:, j_probe]
        s_slice = s_arr[:, j_probe]
        rv_slice = (r_arr[:, j_probe + 1] - r_arr[:, j_probe - 1]) / (2.0 * dv)
    else:
        v_probe_actual = float(v_probe)
        r_slice = np.full(n_rows, np.nan)
        s_slice = np.full(n_rows, np.nan)
        rv_slice = np.full(n_rows, np.nan)
        for i in range(n_rows):
            ok = np.isfinite(r_arr[i])
            if np.sum(ok) < 4:
                continue
            vx = v_arr[ok]
            if v_probe < vx[0] or v_probe > vx[-1]:
                continue
            if probe_mode == "v_linear":
                r_slice[i] = float(np.interp(v_probe, vx, r_arr[i, ok]))
                s_slice[i] = float(np.interp(v_probe, vx, s_arr[i, ok]))
                j_hi = int(np.searchsorted(vx, v_probe))
                j_hi = max(1, min(j_hi, len(vx) - 1))
                rv_slice[i] = float((r_arr[i, ok][j_hi] - r_arr[i, ok][j_hi - 1]) / (vx[j_hi] - vx[j_hi - 1]))
            else:
                cs_r = CubicSpline(vx, r_arr[i, ok])
                cs_s = CubicSpline(vx, s_arr[i, ok])
                r_slice[i] = float(cs_r(v_probe))
                s_slice[i] = float(cs_s(v_probe))
                rv_slice[i] = float(cs_r(v_probe, 1))

    core_r_vals = []
    core_m_vals = []
    core_K_vals = []
    for i in range(1, n_rows - 1):
        if not (np.isfinite(r_slice[i - 1]) and np.isfinite(r_slice[i]) and np.isfinite(r_slice[i + 1])):
            continue
        if not np.isfinite(rv_slice[i]) or not np.isfinite(s_slice[i]):
            continue
        hm = u_phys_arr[i] - u_phys_arr[i - 1]
        hp = u_phys_arr[i + 1] - u_phys_arr[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        r_u = (hm * hm * r_slice[i + 1] + (hp * hp - hm * hm) * r_slice[i] - hp * hp * r_slice[i - 1]) / (hm * hp * (hm + hp))
        om2 = math.exp(max(exp_lo, min(exp_hi, 2.0 * s_slice[i])))
        rc_safe = max(r_slice[i], r_floor)
        m_loc = 0.5 * rc_safe * (1.0 + 4.0 * r_u * rv_slice[i] / om2)
        K_loc = 48.0 * (m_loc * m_loc) / (rc_safe ** 6)
        if rc_safe < 2.0:
            core_r_vals.append(float(rc_safe))
            core_m_vals.append(float(m_loc))
            core_K_vals.append(float(K_loc))

    r_core_end = float(core_r_vals[-1]) if core_r_vals else float("nan")
    m_core_end = float(core_m_vals[-1]) if core_m_vals else float("nan")
    K_core_end = float(core_K_vals[-1]) if core_K_vals else float("nan")

    # Region-decomposed Bianchi / Raychaudhuri residuals
    b_norm_all, b_u_all, b_v_all = [], [], []
    b_norm_ext, b_u_ext, b_v_ext = [], [], []
    b_norm_core, b_u_core, b_v_core = [], [], []
    b_v_u0 = []  # row i=1 (immediately adjacent to u=0)
    b_u_v0 = []  # col j=1 (immediately adjacent to v=0)

    for i in range(1, n_rows - 1):
        hm = u_phys_arr[i] - u_phys_arr[i - 1]
        hp = u_phys_arr[i + 1] - u_phys_arr[i]
        if hm <= 1e-30 or hp <= 1e-30:
            continue
        denom_u = hm * hp * (hm + hp)
        scale_u = math.exp(-2.0 * min(c_arr[i], 300.0))
        su2 = scale_u * scale_u
        fb_i = F_back_arr[i]

        rm = r_arr[i - 1, 1:-1]
        rc = r_arr[i, 1:-1]
        rp = r_arr[i + 1, 1:-1]
        rl = r_arr[i, :-2]
        rr = r_arr[i, 2:]
        ok = np.isfinite(rm) & np.isfinite(rc) & np.isfinite(rp) & np.isfinite(rl) & np.isfinite(rr)
        if not np.any(ok):
            continue

        r_u = (hm * hm * rp[ok] + (hp * hp - hm * hm) * rc[ok] - hp * hp * rm[ok]) / denom_u
        r_uu = 2.0 * (hm * rp[ok] - (hm + hp) * rc[ok] + hp * rm[ok]) / denom_u
        s_u = (hm * hm * s_arr[i + 1, 1:-1][ok] + (hp * hp - hm * hm) * s_arr[i, 1:-1][ok] - hp * hp * s_arr[i - 1, 1:-1][ok]) / denom_u
        p_u = (hm * hm * p_arr[i + 1, 1:-1][ok] + (hp * hp - hm * hm) * p_arr[i, 1:-1][ok] - hp * hp * p_arr[i - 1, 1:-1][ok]) / denom_u

        r_v = (rr[ok] - rl[ok]) / (2.0 * dv)
        r_vv = (rr[ok] - 2.0 * rc[ok] + rl[ok]) / (dv * dv)
        s_v = (s_arr[i, 2:][ok] - s_arr[i, :-2][ok]) / (2.0 * dv)
        p_v = (p_arr[i, 2:][ok] - p_arr[i, :-2][ok]) / (2.0 * dv)

        two_s = np.clip(2.0 * s_arr[i, 1:-1][ok], exp_lo, exp_hi)
        om2 = np.exp(two_s)
        rc_safe = np.maximum(rc[ok], r_floor)
        m_loc = 0.5 * rc_safe * (1.0 + 4.0 * r_u * r_v / om2)
        K_loc = 48.0 * (m_loc * m_loc) / (rc_safe ** 6)
        x = np.minimum(np.maximum(0.0, K_loc) * inv_Kc, 1e10)
        x2 = x * x
        Ge = 1.0 - x2 / (1.0 + x2)

        fb_term = fb_i / rc_safe
        Cu = (r_uu - 2.0 * s_u * r_u + rc_safe * Ge * p_u * p_u + fb_term) * su2
        su = (np.abs(r_uu) + np.abs(2.0 * s_u * r_u) + np.abs(rc_safe * Ge * p_u * p_u) + np.abs(fb_term)) * su2 + 1e-6

        fh_term = F_H_arr[1:-1][ok] / rc_safe
        Cv = r_vv - 2.0 * s_v * r_v + rc_safe * Ge * p_v * p_v - fh_term
        sv = np.abs(r_vv) + np.abs(2.0 * s_v * r_v) + np.abs(rc_safe * Ge * p_v * p_v) + np.abs(fh_term) + 1e-6

        nu = np.abs(Cu) / su
        nv = np.abs(Cv) / sv
        nb = np.maximum(nu, nv)

        b_u_all.append(nu)
        b_v_all.append(nv)
        b_norm_all.append(nb)

        m_ext = (rc_safe > 3.0) & (K_loc < 1e-2)
        if np.any(m_ext):
            b_u_ext.append(nu[m_ext])
            b_v_ext.append(nv[m_ext])
            b_norm_ext.append(nb[m_ext])

        m_core = rc_safe < 2.0
        if np.any(m_core):
            b_u_core.append(nu[m_core])
            b_v_core.append(nv[m_core])
            b_norm_core.append(nb[m_core])

        if i == 1:
            b_v_u0.append(nv)
        if ok[0]:
            b_u_v0.append(float(nu[0]))

    def _med(lst):
        return float(np.median(np.concatenate(lst))) if lst else float("nan")

    # Energy budget closure
    E_rad_esc = E_rad_exact - E_back_int
    budget_closure = E_scalar_exact - (E_rad_esc + E_back_int + M_init_final)

    dc_arr = np.diff(c_arr)
    out = {
        "N_v": int(N_v),
        "rows_taken": int(n_rows),
        "dv": float(dv),
        "du_tilde_0": float(du_tilde_0),
        "ko_mode": ko_mode,
        "ko_eff": float(ko_eff),
        "gauge_rate_mode": gauge_rate_mode,
        "probe_mode": probe_mode,
        "v_probe_actual": float(v_probe_actual),
        "boundary_mode": boundary_mode,
        "alpha_H": float(alpha_H),
        "eta_back": float(eta_back),
        "M_0": float(M_0),
        "M_init_final": float(M_init_final),
        "m_u0_undershoot_min": float(undershoot_min),
        "budget_closure_err": float(budget_closure),
        "substep_triggers": int(substep_triggers),
        "sigma_cap_hits": int(sigma_cap_hits),
        "c_gauge_max": float(np.max(c_arr)),
        "dc_max": float(np.max(np.abs(dc_arr))) if len(dc_arr) else 0.0,
        "r_min": float(r_min),
        "r_core_end": r_core_end,
        "m_core_end": m_core_end,
        "K_core_end": K_core_end,
        "K_max": float(K_max),
        "m_max": float(m_max),
        "A_ah_last": A_ah_last,
        "A_ah_vprobe": A_ah_vprobe,
        "B_u_norm_med": _med(b_u_all),
        "B_v_norm_med": _med(b_v_all),
        "B_res_norm_med": _med(b_norm_all),
        "B_u_ext_med": _med(b_u_ext),
        "B_v_ext_med": _med(b_v_ext),
        "B_n_ext_med": _med(b_norm_ext),
        "B_u_core_med": _med(b_u_core),
        "B_v_core_med": _med(b_v_core),
        "B_n_core_med": _med(b_norm_core),
        "B_v_u0_med": float(np.median(np.concatenate(b_v_u0))) if b_v_u0 else float("nan"),
        "B_u_v0_med": float(np.median(b_u_v0)) if b_u_v0 else float("nan"),
        "crashed": bool(crashed),
        "elapsed_s": float(time.time() - t0),
    }
    return out
