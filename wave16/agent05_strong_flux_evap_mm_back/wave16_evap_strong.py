#!/usr/bin/env python3
"""
Wave 16 Agent 5: High-Resolution Strong-Flux Evaporating 4D Kruskal-Compactified MM Core Solver

Upgrades over Wave 15 Agent 6 (wave15_evap_mm.py):
  (a) Smooth, strictly positive-mass-preserving Hawking cutoff with substepped RK4
      initial-data integration along u=0 (eliminates the -0.0040 undershoot at alpha_H=5e-2).
  (b) Outgoing greybody backscattering component T_uu^back > 0 parameterized by
      eta_back in {0.0, 0.05, 0.15}, strictly Bianchi-conserved along outgoing null rays:
        d_v(r^2 T_uu^back) = 0  ==>  F_back(u) := +4*pi*r^2*T_uu^back(u) >= 0.
      Enters the v=0 initial-data Raychaudhuri ODE:
        r_uu(u,0) = -F_back(u) / r(u,0)
      and the u-constraint residual:
        Cu = r_uu - 2*sigma_u*r_u + r*G_eff*phi_u^2 + F_back(u)/r = 0,
      while leaving interior evolution PDEs (r_uv, sigma_uv, phi_uv) unaltered.
  (c) Exact apparent-horizon area tracker A_AH(v) = 4*pi*r_AH(v)^2 via linear root-finding
      of r_v(u, v) = 0 (N -> T crossing) along every v=const ray.
  (d) Exact global energy budget tracking:
        M_ADM(0) = E_rad_esc + E_back + M_rem,   E_rad_total = E_rad_esc + E_back.
  (e) High-resolution 3-grid convergence support (N_v = 200, 400, 800) with fixed aspect ratio.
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


def hawking_flux_F(
    v, M_eff, alpha_H, M_ref=3.0, M_scale=0.5, v_on=8.0, dv_on=2.0, M_cut=0.05
):
    """
    Smooth, strictly positive-mass-preserving Hawking flux F_H(v) = -4*pi*r^2*T_vv^H >= 0.
    Uses:
      - Smooth turn-on W_on(v) = 0.5*(1 + tanh((v - v_on)/dv_on))
      - MM-like curvature-limiting factor u^2/(1+u^4), u = M_eff/M_scale
      - Extra smooth positivity barrier S_pos(M) = z^2/(1+z^2), z = M_eff/M_cut
        (if M_cut > 0), guaranteeing F_H ~ M_eff^4 -> 0 smoothly as M_eff -> 0+.
    """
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
    """
    Smooth C^inf pulse shape g(u) >= 0 for outgoing greybody backscattering F_back(u)
    along v=0, strictly separated from the Minkowski corner u=0.
    """
    if u <= 0.0:
        return 0.0
    d = (u - u_c_back) / w_back
    w_on = 0.5 * (1.0 + math.tanh((u - u_on) / du_on))
    return float(math.exp(-d * d) * w_on)


def make_backscatter_amp(E_back_target, u_c_back=2.5, w_back=0.8, u_on=1.2, du_on=0.25, u_max_int=7.0):
    """Normalize g(u) on [0, u_max_int] so integral_0^{u_max_int} F_back(u) du = E_back_target."""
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
    ode_sub=16, r_floor=1e-4,
):
    """
    High-accuracy substepped RK4 integration of the u=0 initial data ODE:
      r_vv = -r * (phi_v)^2 + F_H(v, M_eff) / r
      d(ru0)/dv = -(ru0*r_v + 1/2) / r   (exact Misner-Sharp constraint along u=0, sigma=0)
      m_loc = 0.5 * r * (1 + 4 * ru0 * r_v)
    Jointly integrating (r, r_v, ru0) with M_eff = max(0, m_loc) ensures:
      - Exact consistency between F_H(v) and m_loc(v),
      - Strict positivity M_eff(v) >= 0 with zero RK4 undershoot,
      - High-order ODE accuracy independent of PDE grid resolution N_v.
    """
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
    m_min_after_peak = float("inf")
    seen_peak = False
    undershoot_min = 0.0
    E_rad_int = 0.0
    E_rad_exact_int = 0.0
    E_scalar_exact_int = 0.0

    h = dv / ode_sub
    for j in range(1, N_v):
        v0 = float(v_arr[j - 1])
        for s in range(ode_sub):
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
        if float(v_arr[j]) > v_c + 2.0 * w:
            seen_peak = True
        if seen_peak and m_loc < m_min_after_peak:
            m_min_after_peak = float(m_loc)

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
        "m_min_after_peak": m_min_after_peak if math.isfinite(m_min_after_peak) else 0.0,
    }


def solve_evap_mm_v16(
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
    M_cut=0.05,
    v_on=8.0,
    dv_on=2.0,
    eta_back=0.0,
    u_c_back=2.5,
    w_back=0.8,
    u_on_back=1.2,
    du_on_back=0.25,
    u_max_back_int=7.0,
    ode_sub=16,
    max_iter=12,
    tol=1e-10,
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
    Solve the 4D evaporating double-null MM Model B PDE with:
      - Smooth strictly positive-mass-preserving Hawking influx F_H(v) along u=0,
      - Bianchi-conserved outgoing greybody backscattering F_back(u) along v=0.
    """
    t0 = time.time()
    dv = v_max / (N_v - 1)
    v_arr = np.linspace(0.0, v_max, N_v)
    s0 = np.zeros(N_v)
    p0 = amp * np.exp(-((v_arr - v_c) / w) ** 2)

    # Pass 1: reference classical peak mass M_0_ref (alpha_H = 0)
    ref_data = integrate_u0_initial_data(
        v_arr, r0, amp, v_c, w, 0.0, 3.0, M_scale, v_on, dv_on, M_cut,
        ode_sub=ode_sub, r_floor=r_floor,
    )
    M_0_ref = ref_data["M_0"]

    # Pass 2: self-consistent evaporating initial data on u=0
    u0_data = integrate_u0_initial_data(
        v_arr, r0, amp, v_c, w, alpha_H, M_0_ref, M_scale, v_on, dv_on, M_cut,
        ode_sub=ode_sub, r_floor=r_floor,
    )
    r_init = u0_data["r_init"]
    F_H_arr = u0_data["F_H_arr"]
    M_eff_arr = u0_data["M_eff_arr"]
    m_raw_u0 = u0_data["m_raw_arr"]
    M_0 = u0_data["M_0"]
    E_rad_bare = u0_data["E_rad_int"]
    E_rad_exact = u0_data["E_rad_exact_int"]
    E_scalar_exact = u0_data["E_scalar_exact_int"]
    undershoot_min = u0_data["undershoot_min"]

    valid_u0 = np.where(np.isfinite(r_init))[0]
    M_init_final = float(m_raw_u0[valid_u0[-1]]) if len(valid_u0) > 0 else 0.0
    F_H_max = float(np.max(F_H_arr))
    F_H_end = float(F_H_arr[-1])
    delta_M_evap = float(M_init_final - M_0)

    # Outgoing greybody backscattering F_back(u) normalization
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

    # Dynamic row storage
    r_rows = [r_init]
    sig_rows = [s0]
    phi_rows = [p0]
    u_phys = [0.0]
    u_tilde = [0.0]
    c_gauge = [0.0]
    F_back_rows = [0.0]

    # v=0 boundary state (r, r_u) for exact RK4 integration of r_uu = -F_back(u)/r
    r_v0_cur = r0
    ru_v0_cur = -0.5
    E_back_int = 0.0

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
        u_prev = u_phys[-1]
        u_next = u_prev + du_i
        ut_next = u_tilde[-1] + du_t

        # Advance v=0 boundary with substepped RK4: r_uu = -F_back(u) / r
        n_bsub = 4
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

    # Classify Penrose regions
    region = np.full((n_rows, N_v), -1, dtype=np.int8)
    normal_cells = trapped_cells = bounce_cells = antitrapped_cells = post_wh_cells = 0
    seen_bounce_col = np.zeros(N_v, dtype=bool)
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
            elif ru > 0.0 and rv > 0.0:
                region[i, j] = 3
                antitrapped_cells += 1
                bounce_cells += 1
                seen_bounce_col[j] = True
                if r_arr[i, j] > r_max_anti:
                    r_max_anti = float(r_arr[i, j])
            else:
                if seen_bounce_col[j]:
                    region[i, j] = 4
                    post_wh_cells += 1
                else:
                    region[i, j] = 0
                    normal_cells += 1

    # Exact outer apparent horizon locus r_AH(v) & A_AH(v) = 4*pi*r_AH(v)^2
    # Root of r_v(u, v) = 0 crossing from + to - as u increases.
    rv_grid = np.full((n_rows, N_v), np.nan)
    rv_grid[:, 1:-1] = (r_arr[:, 2:] - r_arr[:, :-2]) / (2.0 * dv)
    ah_samples = []
    for j in range(1, N_v - 1):
        col = rv_grid[:, j]
        rcol = r_arr[:, j]
        found = False
        for i in range(1, n_rows):
            if np.isnan(col[i - 1]) or np.isnan(col[i]):
                continue
            if col[i - 1] > 0.0 and col[i] <= 0.0:
                frac = col[i - 1] / (col[i - 1] - col[i]) if col[i - 1] != col[i] else 0.0
                r_ah = float((1.0 - frac) * rcol[i - 1] + frac * rcol[i])
                u_ah = float((1.0 - frac) * u_phys_arr[i - 1] + frac * u_phys_arr[i])
                ut_ah = float((1.0 - frac) * u_tilde_arr[i - 1] + frac * u_tilde_arr[i])
                A_ah = float(4.0 * math.pi * r_ah * r_ah)
                ah_samples.append({
                    "v": float(v_arr[j]),
                    "u_ah": u_ah,
                    "ut_ah": ut_ah,
                    "r_ah": r_ah,
                    "A_ah": A_ah,
                    "M_eff_u0": float(M_eff_arr[j]),
                })
                found = True
                break
        if not found:
            continue

    # Core probe along late-time ingoing slice j_probe = N_v - 3
    j_probe = N_v - 3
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
        rg = int(region[i, j_probe])
        if rg != last_reg and rg >= 0:
            reg_seq.append(rg)
            last_reg = rg
        if rc_safe < 2.0:
            core_r_vals.append(float(rc_safe))
            core_m_vals.append(float(m_loc))
            core_K_vals.append(float(K_loc))

    reg_names = {0: "N", 1: "T", 2: "B", 3: "A", 4: "W"}
    reg_seq_str = "->".join(reg_names.get(x, "?") for x in reg_seq)
    r_core_min = float(min(core_r_vals)) if core_r_vals else float("nan")
    r_core_max = float(max(core_r_vals)) if core_r_vals else float("nan")
    r_core_end = float(core_r_vals[-1]) if core_r_vals else float("nan")
    m_core_end = float(core_m_vals[-1]) if core_m_vals else float("nan")
    K_core_end = float(core_K_vals[-1]) if core_K_vals else float("nan")

    # Vectorized exact Raychaudhuri / Bianchi residuals (C_u with F_back(u) and C_v with F_H(v))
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
        b_raw.append(np.maximum(np.abs(Cu), np.abs(Cv)))
        b_norm_u.append(nu)
        b_norm_v.append(nv)
        b_norm.append(np.maximum(nu, nv))

    if b_raw:
        all_raw = np.concatenate(b_raw)
        all_nu = np.concatenate(b_norm_u)
        all_nv = np.concatenate(b_norm_v)
        all_nb = np.concatenate(b_norm)
        B_raw_max = float(np.max(all_raw))
        B_raw_med = float(np.median(all_raw))
        B_norm_max = float(np.max(all_nb))
        B_norm_med = float(np.median(all_nb))
        B_u_med = float(np.median(all_nu))
        B_v_med = float(np.median(all_nv))
    else:
        B_raw_max = B_raw_med = B_norm_max = B_norm_med = B_u_med = B_v_med = float("nan")

    # Exact covariant energy budget along u=0:
    #   dm/dv|_{u=0} = (-2*r_u) * (r^2 * phi_v^2 - F_H(v))
    #   E_scalar_exact = int (-2*r_u)*r^2*phi_v^2 dv  (total scalar mass formed)
    #   E_rad_exact    = int (-2*r_u)*F_H(v) dv        (total Hawking energy removed)
    #   M_rem          = M_init_final                  (remaining exterior mass at u=0, v=v_max)
    #   Exact identity: E_scalar_exact - (E_rad_exact + M_rem) = 0 (to ODE precision!)
    # With outgoing greybody backscattering fraction eta_back:
    #   E_back    = int F_back(u) du = eta_back * E_rad_exact
    #   E_rad_esc = E_rad_exact - E_back
    #   Closure:    E_scalar_exact - (E_rad_esc + E_back + M_rem)
    E_rad_esc = E_rad_exact - E_back_int
    budget_closure = E_scalar_exact - (E_rad_esc + E_back_int + M_init_final)

    # Check v=0 boundary mass drop vs E_back_int
    m_v0_end = 0.5 * r_v0_cur * (1.0 + 4.0 * ru_v0_cur * 0.5)  # flat-space rv=+1/2 at v=0 corner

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

    res = {
        "N_v": int(N_v),
        "rows_taken": int(n_rows),
        "du_tilde_0": float(du_tilde_0),
        "dv": float(dv),
        "v_max": float(v_max),
        "alpha_H": float(alpha_H),
        "M_scale": float(M_scale),
        "M_cut": float(M_cut),
        "eta_back": float(eta_back),
        "A_back": float(A_back),
        "M_0_ref": float(M_0_ref),
        "M_0": float(M_0),
        "M_init_final": float(M_init_final),
        "m_u0_undershoot_min": float(undershoot_min),
        "E_scalar_exact": float(E_scalar_exact),
        "E_rad_bare": float(E_rad_bare),
        "E_rad_total": float(E_rad_exact),
        "E_rad_esc": float(E_rad_esc),
        "E_back": float(E_back_int),
        "E_back_target": float(E_back_target),
        "m_v0_end_approx": float(m_v0_end),
        "budget_closure_err": float(budget_closure),
        "delta_M_evap": float(delta_M_evap),
        "frac_M_evap": float(-delta_M_evap / M_0) if M_0 > 0 else 0.0,
        "F_H_max": float(F_H_max),
        "F_H_end": float(F_H_end),
        "F_back_max": float(np.max(F_back_arr)),
        "u_phys_end": float(u_phys_arr[-1]),
        "u_tilde_end": float(u_tilde_arr[-1]),
        "c_gauge_max": float(np.max(c_arr)),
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
        "reg_seq_probe": reg_seq_str,
        "r_core_min_probe": r_core_min if math.isfinite(r_core_min) else None,
        "r_core_max_probe": r_core_max if math.isfinite(r_core_max) else None,
        "r_core_end_probe": r_core_end if math.isfinite(r_core_end) else None,
        "m_core_end_probe": m_core_end if math.isfinite(m_core_end) else None,
        "K_core_end_probe": K_core_end if math.isfinite(K_core_end) else None,
        "ah_count": len(ah_samples),
        "r_ah_first": ah_samples[0]["r_ah"] if ah_samples else None,
        "A_ah_first": ah_samples[0]["A_ah"] if ah_samples else None,
        "r_ah_max": max(x["r_ah"] for x in ah_samples) if ah_samples else None,
        "A_ah_max": max(x["A_ah"] for x in ah_samples) if ah_samples else None,
        "r_ah_last": ah_samples[-1]["r_ah"] if ah_samples else None,
        "A_ah_last": ah_samples[-1]["A_ah"] if ah_samples else None,
        "substep_triggers": int(substep_triggers),
        "sigma_cap_hits": int(sigma_cap_hits),
        "r_ceil_hits": int(r_ceil_hits),
        "crashed": bool(crashed),
        "crash_uv": crash_uv,
        "fate": fate,
        "B_res_raw_max": B_raw_max,
        "B_res_raw_med": B_raw_med,
        "B_res_norm_max": B_norm_max,
        "B_res_norm_med": B_norm_med,
        "B_u_norm_med": B_u_med,
        "B_v_norm_med": B_v_med,
        "elapsed_s": float(time.time() - t0),
    }

    if return_fields:
        res["ah_samples"] = ah_samples
        res["fields"] = {
            "u_phys": u_phys_arr,
            "u_tilde": u_tilde_arr,
            "v": v_arr,
            "c_gauge": c_arr,
            "F_H": F_H_arr,
            "F_back": F_back_arr,
            "M_eff_u0": M_eff_arr,
            "r": r_arr,
            "sig": s_arr,
            "phi": p_arr,
            "region": region,
        }
    return res


if __name__ == "__main__":
    print("=== WAVE 16 QUICK SANITY CHECK (N_v=200) ===")
    for aH in [0.0, 2e-2, 3e-2, 5e-2]:
        for eb in [0.0, 0.15]:
            if aH == 0.0 and eb > 0.0:
                continue
            r = solve_evap_mm_v16(
                N_v=200, du_tilde_0=0.16, max_rows=500,
                alpha_H=aH, M_scale=0.5, M_cut=0.05, eta_back=eb,
            )
            print(
                f"aH={aH:6.1e} eta={eb:.2f} | dM/M={r['frac_M_evap']*100:6.2f}% "
                f"undershoot={r['m_u0_undershoot_min']:.3e} | "
                f"Erad={r['E_rad_total']:.4f} Eback={r['E_back']:.4f} Mrem={r['M_init_final']:.4f} err={r['budget_closure_err']:.2e} | "
                f"r_min={r['r_min']:.4f} mc={r['m_core_end_probe']:.4f} Kc={r['K_core_end_probe']:.4f} | "
                f"Bu={r['B_u_norm_med']:.2e} Bv={r['B_v_norm_med']:.2e} ({r['elapsed_s']:.1f}s)"
            )
